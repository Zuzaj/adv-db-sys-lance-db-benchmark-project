"""HTTP client for the db container's wrapper (server.py).

For goals 2-12 it reads the input vector files, then sends one request to POST /goal/{n}.
Goal 1 (`db 1 <test.csv> <ground_truth.csv>`) is the ground truth check: every test vector is searched through POST
/search (k = neighbors per query in the ground truth) and compared with the ground truth.
`run_benchmark` (scripts/bench.py) is the per-setting latency/recall benchmark: it sends each query individually to
POST /search to record end-to-end client latency alongside DB-internal search latency and appends rows to
RESULTS_DIR/search.csv.
"""
import json
import sys
import time

import httpx
import numpy as np

from lancedb_bench import results
from lancedb_bench.config import (
    DEFAULT_NPROBES,
    NPROBES_SETTINGS,
    PASSES,
    REFINE_FACTOR,
    SERVER_URL,
    WARMUP,
    get_dataset,
)
from lancedb_bench.data import read_ground_truth, read_queries, stream_vectors
from lancedb_bench.metrics import latency_percentiles, recall_at_k
from lancedb_bench.spec import parse_params, to_wire

MAX_RESULTS = 100
RECALL_TARGET = 0.95
TIE_TOL = 1e-5  # a returned id outside the ground truth with a distance within this of the k-th one is a tie, not an error


class InvalidParameters(ValueError):
    """The server or client rejected the parameters of a goal (HTTP 422 / CLI exit code 2)."""


class Client:
    def __init__(self, base_url: str = SERVER_URL, http_client: httpx.Client | None = None):
        self.http = http_client or httpx.Client(base_url=base_url, timeout=None)

    @staticmethod
    def _check(resp: httpx.Response) -> dict:
        if resp.status_code == 200:
            return resp.json()
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        if resp.status_code == 422:
            raise InvalidParameters(detail)
        raise RuntimeError(f"{resp.request.method} {resp.request.url.path} failed ({resp.status_code}): {detail}")

    def health(self) -> dict:
        return self._check(self.http.get("/health"))

    def info(self) -> dict:
        return self._check(self.http.get("/info"))

    def datasets(self) -> list[dict]:
        return self._check(self.http.get("/datasets"))

    def reload(self) -> dict:
        return self._check(self.http.post("/reload"))

    def loaded(self) -> str | None:
        return self._check(self.http.get("/loaded"))["dataset"]

    def load(self, dataset: str, reset: bool = False) -> dict:
        """`db load`: the db container creates the table and fills it with the dataset's train.csv."""
        return self._check(self.http.post("/load", json={"dataset": dataset, "reset": reset}))

    def clean(self) -> dict:
        """`db clean`: empty the table and drop it."""
        return self._check(self.http.post("/clean"))

    def measured(self, fn):
        """Run fn() and return (result, {"time_ms", "cpu_ms", "cores", "ram_peak_mb"}). The time is taken on this client's
        clock around fn() only; CPU time and peak RAM are those of the db container during that window."""
        self._check(self.http.post("/measure/start"))
        t0 = time.perf_counter_ns()
        try:
            result = fn()
        finally:
            time_ms = (time.perf_counter_ns() - t0) / 1e6
            stats = self._check(self.http.post("/measure/stop"))
        cores = stats["cpu_ms"] / time_ms if time_ms > 0 else 0.0
        return result, {"time_ms": time_ms, "cpu_ms": stats["cpu_ms"], "cores": cores, "ram_peak_mb": stats["ram_peak_mb"]}

    def search_vector(self, dataset: str | None, vec_bytes: bytes, k: int, nprobes: int) -> dict:
        """Send one query vector (raw float32 bytes) to POST /search; returns {"ids", "distances", "db_ms"}.
        `dataset` (optional) makes the server check that this dataset is the loaded one."""
        resp = self.http.post(
            "/search",
            params={**({"dataset": dataset} if dataset else {}), "k": k, "nprobes": nprobes},
            content=vec_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        return self._check(resp)

    def run_benchmark(self, dataset: str, n_queries: int, k: int) -> dict:
        """Goal 1: warm up, run 3 passes over the first n_queries test queries (one at a time, single-threaded),
        measure client end-to-end latency and DB-internal latency, compute recall@k, and append to search.csv."""
        ds = get_dataset(dataset)
        manifest = json.loads(ds.manifest_path.read_text()) if ds.manifest_path.exists() else {}
        max_k = min(MAX_RESULTS, manifest.get("neighbors_per_query", MAX_RESULTS))
        test_queries = manifest.get("queries")
        if not 1 <= k <= max_k:
            raise InvalidParameters(f"k must be from 1 to {max_k} for {ds.name}, got {k}")
        if n_queries < 1 or (test_queries and n_queries > test_queries):
            raise InvalidParameters(f"n_queries must be from 1 to {test_queries or 'the number of test queries'}, got {n_queries}")
        if not ds.test_path.exists() or not ds.truth_path.exists():
            raise RuntimeError(f"missing test.csv or ground_truth.csv in {ds.dir}")

        queries = read_queries(ds.test_path, n_queries)[1]
        truth = read_ground_truth(ds.truth_path, len(queries))[0]
        query_payloads = [np.ascontiguousarray(v, dtype=np.float32).tobytes() for v in queries]
        db_version = self.info().get("lancedb", "unknown")

        rows, lines = [], []
        db_peak_rss = 0.0
        for nprobes in NPROBES_SETTINGS:
            for i in range(WARMUP):
                self.search_vector(ds.name, query_payloads[i % len(query_payloads)], k, nprobes)

            client_latencies, db_latencies, predicted = [], [], []
            for p in range(PASSES):
                for payload in query_payloads:
                    t0 = time.perf_counter_ns()
                    res = self.search_vector(ds.name, payload, k, nprobes)
                    client_latencies.append((time.perf_counter_ns() - t0) / 1e6)
                    db_latencies.append(float(res["db_ms"]))
                    if p == 0:
                        predicted.append(res["ids"])

            db_peak_rss = max(db_peak_rss, float(self.info().get("rss_mb", 0.0)))
            recall = recall_at_k(predicted, truth, k)
            c_stats = latency_percentiles(client_latencies)
            d_stats = latency_percentiles(db_latencies)
            row = {
                **results.identity(ds.name, db_version=db_version),
                "k": k,
                "setting_name": "nprobes",
                "setting_value": nprobes,
                "recall": recall,
                "p50_ms": c_stats["p50_ms"],
                "p95_ms": c_stats["p95_ms"],
                "p99_ms": c_stats["p99_ms"],
                "db_p50_ms": d_stats["p50_ms"],
                "db_p95_ms": d_stats["p95_ms"],
                "db_p99_ms": d_stats["p99_ms"],
            }
            rows.append(row)
            lines.append(
                f"nprobes={nprobes} recall@{k}={recall} "
                f"p50={row['p50_ms']} ms p95={row['p95_ms']} ms p99={row['p99_ms']} ms "
                f"(db p50={row['db_p50_ms']} ms p95={row['db_p95_ms']} ms p99={row['db_p99_ms']} ms)"
            )

        results.append_rows("search.csv", results.SEARCH_COLUMNS, rows)
        note = (
            f"{len(queries)} queries x {PASSES} passes per setting after {WARMUP} warm-up queries, "
            f"refine_factor={REFINE_FACTOR}; db rss ~{db_peak_rss:.0f} MB; rows appended to search.csv"
        )
        if k == 10:
            reaching = [r for r in rows if r["recall"] >= RECALL_TARGET]
            note += (
                f"; headline: p50 {reaching[0]['p50_ms']} ms (db {reaching[0]['db_p50_ms']} ms) "
                f"at nprobes={reaching[0]['setting_value']} (lowest setting with recall@10 >= {RECALL_TARGET})"
                if reaching
                else f"; no setting reaches recall@10 >= {RECALL_TARGET}"
            )
        return {"lines": lines, "note": note}

    @staticmethod
    def read_ground_truth_inputs(test_path: str, truth_path: str):
        """Read test.csv and ground_truth.csv (not timed). Returns (queries float32[n, dim], truth ids, truth distances)."""
        parts = list(stream_vectors(test_path))
        ids = np.concatenate([p[0] for p in parts])
        queries = np.concatenate([p[1] for p in parts])
        if not np.array_equal(ids, np.arange(len(ids))):
            raise InvalidParameters(f"{test_path}: expected query ids 0..{len(ids) - 1} in order")
        truth, truth_d = read_ground_truth(truth_path, len(queries))
        return queries, truth, truth_d

    def ground_truth_check(self, queries: np.ndarray, truth: np.ndarray, truth_d: np.ndarray) -> dict:
        """Goal 1: for EVERY test vector run a kNN search (k = neighbors per query in ground_truth.csv, default
        nprobes) and compare it with the ground truth. Reports recall@k, exact-match queries, ties and the largest distance
        error. The IVF_PQ index is approximate, so the check passes when recall@k >= RECALL_TARGET (exact would need the
        flat scan). Test queries with empty ground-truth distances (zero vectors) are skipped and counted as undefined."""
        k = truth.shape[1]
        has_dist = not np.isnan(truth_d).all()
        t0 = time.perf_counter()
        ok = undefined = ties = matched_total = 0
        max_err, failed = 0.0, []
        step = max(1, len(queries) // 10)
        for q, vec in enumerate(queries):
            res = self.search_vector(None, np.ascontiguousarray(vec, dtype=np.float32).tobytes(), k, DEFAULT_NPROBES)
            got = np.asarray(res["ids"], dtype=np.int64)
            dist = np.asarray(res["distances"], dtype=np.float64)
            g_ids, g_d = truth[q], truth_d[q]
            if has_dist and np.isnan(g_d).all():
                undefined += 1
                continue
            in_gt = np.isin(got, g_ids)
            matched = int(in_gt.sum())
            matched_total += matched
            extra_ok = has_dist and bool((dist[~in_gt] <= np.nanmax(g_d) + TIE_TOL).all())
            ties += len(got) - matched if extra_ok else 0
            err = float(np.nanmax(np.abs(np.sort(dist) - g_d))) if has_dist and len(got) == k else (0.0 if not has_dist else float("inf"))
            max_err = max(max_err, err)
            if len(got) == k and (matched == k or extra_ok) and err <= TIE_TOL:
                ok += 1
            else:
                failed.append(q)
            if (q + 1) % step == 0:
                print(f"    ... {q + 1}/{len(queries)}", file=sys.stderr, flush=True)
        checked = len(queries) - undefined
        recall = matched_total / (checked * k) if checked else float("nan")
        summary = (f"{ok}/{checked} queries match exactly, recall@{k}={recall:.6f}, ties={ties}, "
                   f"max_dist_err={max_err:.1e}, undefined={undefined}")
        passed = checked > 0 and recall >= RECALL_TARGET
        line = f"passed ({summary})" if passed else f"FAILED ({summary}; recall < {RECALL_TARGET}; e.g. query_id {failed[:10]})"
        note = f"{len(queries)} queries, nprobes={DEFAULT_NPROBES}, refine_factor={REFINE_FACTOR}, {time.perf_counter() - t0:.1f} s"
        return {"lines": [line], "note": note, "failed": not passed}

    def prepare(self, goal: int, params: list):
        """Read and validate the input files (not timed). Returns (run, n_vectors): run() executes the goal and returns
        {"lines": [...], "note": ...}; n_vectors = query vectors handled (for the throughput measure)."""
        values = parse_params(goal, params)
        if goal == 1:
            queries, truth, truth_d = self.read_ground_truth_inputs(*values)
            return (lambda: self.ground_truth_check(queries, truth, truth_d)), len(queries)
        n_vectors = next((len(v) for v in values if isinstance(v, np.ndarray)), 1)
        wire = to_wire(values)
        return (lambda: self._check(self.http.post(f"/goal/{goal}", json={"params": wire}))), n_vectors

    def goal(self, goal: int, params: list) -> dict:
        """Run one goal on the loaded dataset: goal 1 is the client-driven ground truth check over POST /search; goals
        2-12 read their input files here and call POST /goal/{n} with the parsed vectors."""
        return self.prepare(goal, params)[0]()
