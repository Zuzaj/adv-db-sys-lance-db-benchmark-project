"""Print attributes/shapes of a dataset, check its assumptions, write <results>/<dataset>/dataset_check.md."""
import argparse

import h5py
import numpy as np

from lancedb_bench.config import add_dataset_arg, get_dataset

CHUNK = 100_000


def norm_stats(ds) -> dict:
    mins, maxs, total, n = np.inf, -np.inf, 0.0, 0
    for s in range(0, ds.shape[0], CHUNK):
        norms = np.linalg.norm(ds[s:s + CHUNK].astype(np.float32), axis=1)
        mins, maxs = min(mins, norms.min()), max(maxs, norms.max())
        total += float(norms.sum())
        n += len(norms)
    return {"min": float(mins), "mean": total / n, "max": float(maxs)}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_arg(parser)
    dataset = get_dataset(parser.parse_args().dataset)
    lines: list[str] = [f"# Dataset check: {dataset.name}", ""]

    def out(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    with h5py.File(dataset.path, "r") as f:
        out("## Attributes")
        for k, v in f.attrs.items():
            out(f"- {k}: {v!r}")
        out("")
        out("## Datasets")
        for k, ds in f.items():
            out(f"- {k}: shape={ds.shape} dtype={ds.dtype}")
        out("")

        train, test, neighbors = f["train"], f["test"], f["neighbors"]
        n_train, dim = train.shape

        out("## Vector norms")
        for name, ds in (("train", train), ("test", test)):
            s = norm_stats(ds)
            out(f"- {name}: min={s['min']:.4f} mean={s['mean']:.4f} max={s['max']:.4f}")
        out("")

        nb = neighbors[:]
        out("## neighbors ids")
        valid = bool(((nb >= 0) & (nb < n_train)).all())
        out(f"- all ids within 0 <= id < n_train ({n_train}): {valid}")
        counts, _ = np.histogram(nb, bins=10, range=(0, n_train))
        share = counts / counts.sum() * 100
        out("- share of ids per 10% bin of the id range: " + ", ".join(f"{x:.1f}%" for x in share))
        out(f"- distinct ids used: {len(np.unique(nb))}")

        if not valid:
            raise SystemExit("neighbors contains ids outside the train range: assumption violated")

    dataset.results_dir.mkdir(parents=True, exist_ok=True)
    (dataset.results_dir / "dataset_check.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {dataset.results_dir / 'dataset_check.md'}")


if __name__ == "__main__":
    main()
