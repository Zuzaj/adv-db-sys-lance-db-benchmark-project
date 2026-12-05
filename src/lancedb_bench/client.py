"""HTTP client for the db container's wrapper (server.py).

For goals 2-17 it sends one request to POST /goal/{n}.
For goal 1 (the benchmark) it reads test.csv and ground_truth.csv from DATA_DIR (/data, read-only), sends each query
vector individually to POST /search to record end-to-end client latency alongside DB-internal search latency, computes
recall@k, and appends rows to RESULTS_DIR/search.csv.
"""
import json
import time

import httpx
import numpy as np

from lancedb_bench import results
from lancedb_bench.config import (
    NPROBES_SETTINGS,
    PASSES,
    REFINE_FACTOR,
    SERVER_URL,
    WARMUP,
    get_dataset,
)
from lancedb_bench.data import read_ground_truth, read_queries
from lancedb_bench.metrics import latency_percentiles, recall_at_k

MAX_RESULTS = 100
RECALL_TARGET = 0.95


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

    def search_vector(self, dataset: str, vec_bytes: bytes, k: int, nprobes: int) -> dict:
        """Send one query vector (raw float32 bytes) to POST /search; returns {"ids": [...], "db_ms": float}."""
        resp = self.http.post(
            "/search",
            params={"dataset": dataset, "k": k, "nprobes": nprobes},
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

    def goal(self, goal: int, dataset: str, params: list) -> dict:
        """Run one goal. Goal 1 runs the client-timed benchmark over POST /search; other goals call POST /goal/{n}."""
        if goal == 1:
            return self.run_benchmark(dataset, int(params[0]), int(params[1]))
        return self._check(self.http.post(f"/goal/{goal}", json={"dataset": dataset, "params": params}))
