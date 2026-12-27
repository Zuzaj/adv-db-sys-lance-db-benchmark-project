"""HTTP client for the db container's wrapper (server.py).

For queries 2-12 it reads the input vector files, then sends one request to POST /goal/{n}.
Query 1 (`db exec 1 <test.csv> <ground_truth.csv>`) is the ground truth check: every test vector is searched through POST
/search (k = neighbors per query in the ground truth) and compared with the ground truth.
`load`, `clean` and `measured` serve `db load`, `db clean` and `db test` (runner.py).
"""
import sys
import time

import httpx
import numpy as np

from lancedb_bench.config import SERVER_URL
from lancedb_bench.data import read_ground_truth, stream_vectors
from lancedb_bench.spec import parse_params, to_wire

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

    def loaded(self) -> str | None:
        return self._check(self.http.get("/loaded"))["dataset"]

    def limits(self) -> dict:
        return self._check(self.http.get("/health")).get("limits", {"cpus": None, "mem_gb": None, "profile": "unrestricted"})

    def disk_mb(self) -> float:
        return float(self._check(self.http.get("/disk"))["disk_mb"])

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

    def search_vector(self, vec_bytes: bytes, k: int) -> dict:
        """Send one query vector (raw float32 bytes) to POST /search; returns {"ids", "distances", "db_ms"}."""
        resp = self.http.post(
            "/search",
            params={"k": k},
            content=vec_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        return self._check(resp)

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
        """Goal 1: for EVERY test vector run an exact kNN search (k = neighbors per query in ground_truth.csv; there is no
        index) and compare it with the ground truth. This checks that the whole dataset was loaded. Reports recall@k,
        exact-match queries, ties and the largest distance error; passes at recall@k >= RECALL_TARGET (0.95, the agreed
        threshold; exact search gives ~1.0, the rest are distance ties). Test queries with empty ground-truth distances
        (zero vectors) are skipped and counted as undefined."""
        k = truth.shape[1]
        has_dist = not np.isnan(truth_d).all()
        t0 = time.perf_counter()
        ok = undefined = ties = matched_total = 0
        max_err, failed = 0.0, []
        step = max(1, len(queries) // 10)
        for q, vec in enumerate(queries):
            res = self.search_vector(np.ascontiguousarray(vec, dtype=np.float32).tobytes(), k)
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
        note = f"{len(queries)} queries, exact flat scan (no index), {time.perf_counter() - t0:.1f} s"
        return {"lines": [line], "note": note, "failed": not passed}

    def prepare(self, goal: int, params: list):
        """Read and validate the input files (not timed). Returns (run, n_vectors): run() executes the goal and returns
        {"lines": [...], "note": ...}; n_vectors = query vectors handled (for the throughput measure)."""
        values = parse_params(goal, params)
        if goal == 1:
            queries, truth, truth_d = self.read_ground_truth_inputs(*values)
            return (lambda: self.ground_truth_check(queries, truth, truth_d)), len(queries)
        # throughput counts query vectors: a set (vectors_file) query handles len(set); the single-vector queries and the
        # pair query (9: one midpoint) count 1, as agreed ("a set.csv query: 5, otherwise 1")
        n_vectors = 1 if goal == 9 else next((len(v) for v in values if isinstance(v, np.ndarray) and len(v) > 1), 1)
        wire = to_wire(values)
        return (lambda: self._check(self.http.post(f"/goal/{goal}", json={"params": wire}))), n_vectors

    def goal(self, goal: int, params: list) -> dict:
        """Run one goal on the loaded dataset: goal 1 is the client-driven ground truth check over POST /search; goals
        2-12 read their input files here and call POST /goal/{n} with the parsed vectors."""
        return self.prepare(goal, params)[0]()
