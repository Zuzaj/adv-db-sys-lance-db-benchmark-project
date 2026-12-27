"""`db test <dataset>`: the full measured cycle, run from the client.

1. `db load <dataset>`                       (measured; throughput = rows loaded per second)
2. every selected query of the dataset's test plan, executed once and measured (results are not printed)
3. `db clean`                                (measured; records final pre-clean disk_mb right before dropping the table)

The test plan is `<dataset folder>/test_plan.txt`, shared by all teams: one query per line, written exactly as the parameters
of `db exec` (query number, then its parameters); paths are relative to the dataset folder; `#` starts a comment.
Only the performance is reported: a summary table on stdout and a CSV file in RESULTS_DIR. The query output itself is not
printed or stored, but the `result` column says how much came back (e.g. "22 vectors"), to check that the parameters make sense.

Measures (CPU time and optional RAM peak come from the db container, see measure.py):
  time_ms        latency on the client clock around the query only (input files are read before the timer starts)
  cpu_ms         CPU time used by the db container during the step, summed over all cores (same unit as latency)
  cores          cpu_ms / time_ms: average number of busy cores
  disk_mb        live size of the database on disk (after load and at the very end right before clean; empty on exec rows)
  ram_peak_mb    optional peak memory of the db container (omitted unless MEASURE_RAM=1)
  throughput     bulk steps only: load = rows loaded per second, Q1 = test vectors answered per second (empty for Q2-Q12 and clean)
"""
import csv
import re
import time
from pathlib import Path

from lancedb_bench.client import Client, InvalidParameters
from lancedb_bench.config import RESULTS_DIR, Dataset
from lancedb_bench.spec import GOALS

PLAN_FILE = "test_plan.txt"
COLUMNS = ["timestamp", "profile", "dataset", "step", "query", "params", "time_ms", "cpu_ms", "cores", "disk_mb", "throughput", "status", "result"]
COLUMNS_WITH_RAM = ["timestamp", "profile", "dataset", "step", "query", "params", "time_ms", "cpu_ms", "cores", "disk_mb", "ram_peak_mb", "throughput", "status", "result"]


def resolve_path(token: str, bases: list[Path]) -> str:
    """A plan parameter that names an existing file (relative to the plan's or the dataset's folder) becomes its full path."""
    for base in bases:
        if (base / token).is_file():
            return str(base / token)
    return token


def read_plan(plan: Path, ds: Dataset) -> list[tuple[int, str, list[str]]]:
    """[(query number, parameter text as written in the plan, parameters with resolved paths), ...]"""
    if not plan.is_file():
        raise InvalidParameters(f"no test plan: {plan} (one `db exec` parameter line per query)")
    steps = []
    for n, line in enumerate(plan.read_text(encoding="utf-8").splitlines(), start=1):
        tokens = line.split("#", 1)[0].split()
        if not tokens:
            continue
        if not tokens[0].isdigit() or int(tokens[0]) not in GOALS:
            raise InvalidParameters(f"{plan}:{n}: '{tokens[0]}' is not a query number (active: {', '.join(map(str, GOALS))})")
        steps.append((int(tokens[0]), " ".join(tokens[1:]), [resolve_path(t, [plan.parent, ds.dir]) for t in tokens[1:]]))
    if not steps:
        raise InvalidParameters(f"{plan}: no queries in the plan")
    return steps


def parse_query_filter(spec: str) -> set[int]:
    """Parse a comma-separated list of query numbers (e.g. '2,4,8,11') into a validated set."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts or any(not p.isdigit() for p in parts):
        raise InvalidParameters(f"--queries must be comma-separated query numbers (e.g. 2,4,8,11), got {spec!r}")
    nums = {int(p) for p in parts}
    unknown = sorted(nums - set(GOALS))
    if unknown:
        raise InvalidParameters(f"unknown query number(s) in --queries: {unknown} (active: {', '.join(map(str, GOALS))})")
    return nums


def describe(number: int, out: dict) -> str:
    """One short phrase on what a query returned, without the vectors themselves."""
    lines = [line for line in out.get("lines", []) if line != ""]
    if number == 1:
        return lines[0][:150] if lines else ""
    if number == 6:  # first line: the count of each sphere, then the vectors
        return f"counts {lines[0]}; {len(lines) - 1} vectors" if lines else "no output"
    if number == 8:  # one `mean,median,stdev,variance` line per input vector
        empty = sum(1 for line in lines if set(line) <= {","})
        return f"{len(lines)} stat lines" + (f", {empty} empty sphere(s)" if empty else "")
    return f"{len(lines)} vector{'' if len(lines) == 1 else 's'}"


def row(
    ts: str,
    profile: str,
    ds: Dataset,
    step: str,
    query,
    params: str,
    m: dict,
    throughput,
    status: str,
    result: str = "",
    disk_mb: float | None = None,
) -> dict:
    out = {
        "timestamp": ts, "profile": profile, "dataset": ds.name, "step": step, "query": query, "params": params,
        "time_ms": round(m["time_ms"], 3), "cpu_ms": m["cpu_ms"], "cores": round(m["cores"], 2),
        "disk_mb": "" if disk_mb is None else disk_mb,
        "throughput": "" if throughput is None else round(throughput, 1 if throughput >= 1 else 4), "status": status, "result": result,
    }
    if m.get("ram_peak_mb") is not None:
        out["ram_peak_mb"] = m["ram_peak_mb"]
    return out


def run_test(
    client: Client,
    ds: Dataset,
    plan: Path | None = None,
    keep: bool = False,
    skip_q1: bool = False,
    queries: set[int] | None = None,
    tag: str | None = None,
    log=print,
) -> tuple[Path, list[dict]]:
    """Run the cycle for one dataset. Returns (path of the results CSV, its rows)."""
    plan = plan or ds.dir / PLAN_FILE
    steps = read_plan(plan, ds)
    if queries is not None:
        steps = [s for s in steps if s[0] in queries]
    if skip_q1:
        steps = [s for s in steps if s[0] != 1]
    if not steps:
        raise InvalidParameters(f"{plan}: no queries left after filtering")

    raw_profile = tag if tag else client.limits().get("profile", "unrestricted")
    profile = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_profile).strip("_") or "unrestricted"
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    rows: list[dict] = []

    notes = [profile]
    if queries is not None:
        notes.append("queries=" + ",".join(str(q) for q in sorted(queries)))
    elif skip_q1:
        notes.append("Q1 skipped")
    log(f"===== db test {ds.name} ({', '.join(notes)}): {len(steps)} queries from {plan} =====")
    log("load ...")
    info, m = client.measured(lambda: client.load(ds.name, reset=True))
    rows.append(row(ts, profile, ds, "load", "", "train.csv", m, info["rows"] / (m["time_ms"] / 1000), "ok", disk_mb=info.get("disk_mb")))

    for number, text, params in steps:
        log(f"Q{number} {text} ...")
        try:
            run, n_vectors = client.prepare(number, params)  # reads the input files: not measured
            out, m = client.measured(run)
            status = "FAILED" if out.get("failed") else "ok"
            throughput = n_vectors / (m["time_ms"] / 1000) if number == 1 else None
            rows.append(row(ts, profile, ds, "exec", number, text, m, throughput, status, describe(number, out)))
        except (InvalidParameters, ValueError, RuntimeError) as exc:
            rows.append(row(ts, profile, ds, "exec", number, text, {"time_ms": 0, "cpu_ms": 0, "cores": 0, "ram_peak_mb": None}, None,
                            f"error: {str(exc)[:120]}".replace("\n", " ")))

    if not keep:
        log("clean ...")
        clean_info, m = client.measured(client.clean)
        rows.append(row(ts, profile, ds, "clean", "", "", m, None, "ok", disk_mb=clean_info.get("disk_mb")))
    else:
        final_disk = client.disk_mb()
        rows.append(row(ts, profile, ds, "disk", "", "", {"time_ms": 0, "cpu_ms": 0, "cores": 0, "ram_peak_mb": None}, None, "ok", disk_mb=final_disk))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"test_{ds.name}_{profile}_{ts}.csv"
    has_ram = any("ram_peak_mb" in r for r in rows)
    columns = COLUMNS_WITH_RAM if has_ram else COLUMNS
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path, rows


def print_summary(ds: Dataset, rows: list[dict], path: Path) -> None:
    has_ram = any("ram_peak_mb" in r for r in rows)
    profile = rows[0].get("profile", "unrestricted") if rows else "unrestricted"
    print(f"\n{ds.name} [{profile}]")
    if has_ram:
        print(f"{'step':<6}{'query':<7}{'time ms':>12}{'cpu ms':>12}{'cores':>7}{'disk MB':>10}{'ram MB':>9}{'per s':>10}  status   result{'':<22} params")
        for r in rows:
            disk = f"{r['disk_mb']:>10,.1f}" if r.get("disk_mb") not in (None, "") else f"{'':>10}"
            ram = f"{r['ram_peak_mb']:>9,.0f}" if r.get("ram_peak_mb") is not None else f"{'':>9}"
            print(f"{r['step']:<6}{str(r['query']):<7}{r['time_ms']:>12,.1f}{r['cpu_ms']:>12,.1f}{r['cores']:>7}"
                  f"{disk}{ram}{str(r['throughput']):>10}  {r['status']:<8} {r['result']:<28} {r['params']}")
    else:
        print(f"{'step':<6}{'query':<7}{'time ms':>12}{'cpu ms':>12}{'cores':>7}{'disk MB':>10}{'per s':>10}  status   result{'':<22} params")
        for r in rows:
            disk = f"{r['disk_mb']:>10,.1f}" if r.get("disk_mb") not in (None, "") else f"{'':>10}"
            print(f"{r['step']:<6}{str(r['query']):<7}{r['time_ms']:>12,.1f}{r['cpu_ms']:>12,.1f}{r['cores']:>7}"
                  f"{disk}{str(r['throughput']):>10}  {r['status']:<8} {r['result']:<28} {r['params']}")
    print(f"results: {path}")
