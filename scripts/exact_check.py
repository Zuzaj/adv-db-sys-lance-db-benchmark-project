"""Compare exact LanceDB search with the file's ground truth (ids and distance convention)."""
import argparse

import h5py
import lancedb
import numpy as np

from lancedb_bench.config import DB_URI, add_dataset_arg, get_dataset, read_info

N_QUERIES = 20


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_arg(parser)
    ds = get_dataset(parser.parse_args().dataset)
    info = read_info(ds)
    k = min(100, info["n_neighbors"])

    table = lancedb.connect(DB_URI).open_table(ds.table)
    with h5py.File(ds.path, "r") as f:
        queries = f["test"][:N_QUERIES].astype(np.float32)
        true_ids = f["neighbors"][:N_QUERIES]
        true_dists = f["distances"][:N_QUERIES]

    overlaps, dist_diffs, id_orders = [], [], []
    for i, q in enumerate(queries):
        res = (
            table.search(q).distance_type(info["metric"]).bypass_vector_index()
            .limit(k).select(["id", "_distance"]).to_arrow()
        )
        ids = res["id"].to_numpy()
        dists = res["_distance"].to_numpy()
        overlaps.append(len(set(ids.tolist()) & set(true_ids[i, :k].tolist())) / k)
        id_orders.append(float((ids == true_ids[i, :k]).mean()))
        dist_diffs.append(np.abs(dists - true_dists[i, :k]).max())

    print(f"{ds.name} (metric {info['metric']})")
    print(f"exact recall@{k} over {N_QUERIES} queries: mean={np.mean(overlaps):.4f} min={np.min(overlaps):.4f}")
    print(f"same id at same rank: mean={np.mean(id_orders):.4f}")
    print(f"max |_distance - file distance|: worst={np.max(dist_diffs):.2e}  (large = different distance convention)")
    print(f"example, last query, first 3: lancedb={dists[:3]} file={true_dists[-1][:3]}")


if __name__ == "__main__":
    main()
