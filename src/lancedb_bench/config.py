"""Paths and per-dataset settings.

A dataset is identified by the name of its VIBE file without the extension, e.g. `glove-200-cosine`
(`data/glove-200-cosine.hdf5`). Everything else (dimension, metric, table name) is derived from the file,
so adding a dataset needs no code change. Select one with `--dataset <name>` or the DATASET env variable.
"""
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import h5py

DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
DB_URI = os.getenv("DB_URI", "./db")
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "./results"))

DEFAULT_DATASET = "glove-200-cosine"

# VIBE `distance` attribute -> LanceDB distance type
METRICS = {"cosine": "cosine", "angular": "cosine", "euclidean": "l2", "l2": "l2", "dot": "dot", "ip": "dot"}


@dataclass(frozen=True)
class Dataset:
    name: str

    @property
    def path(self) -> Path:
        return DATA_DIR / f"{self.name}.hdf5"

    @property
    def table(self) -> str:
        return re.sub(r"\W", "_", self.name)

    @property
    def results_dir(self) -> Path:
        return RESULTS_DIR / self.name


def get_dataset(name: str | None = None) -> Dataset:
    return Dataset(name or os.getenv("DATASET", DEFAULT_DATASET))


def read_info(ds: Dataset) -> dict:
    """Shape and metric of a dataset, read from its HDF5 file. Fails loudly on anything unsupported."""
    with h5py.File(ds.path, "r") as f:
        n, dim = f["train"].shape
        raw_metric = f.attrs.get("distance")
        point_type = f.attrs.get("point_type", "float")
        n_test, n_neighbors = f["neighbors"].shape
    raw_metric = raw_metric.decode() if isinstance(raw_metric, bytes) else str(raw_metric)
    point_type = point_type.decode() if isinstance(point_type, bytes) else str(point_type)
    if raw_metric.lower() not in METRICS:
        raise SystemExit(f"{ds.name}: unsupported distance attribute {raw_metric!r}; add it to METRICS in config.py")
    if point_type == "binary":
        raise SystemExit(f"{ds.name}: binary vectors are not supported")
    return {"n": n, "dim": dim, "metric": METRICS[raw_metric.lower()], "n_test": n_test, "n_neighbors": n_neighbors}


def index_defaults(n: int, dim: int) -> tuple[int, int]:
    """Starting IVF_PQ parameters: about 2300 vectors per partition (power of two), dim/8 sub-vectors
    (reduced until it divides dim). Gives 512 partitions and 25 sub-vectors for glove-200. Override on the CLI."""
    partitions = 2 ** max(0, round(math.log2(max(n / 2300, 1))))
    sub_vectors = max(1, dim // 8)
    while dim % sub_vectors:
        sub_vectors -= 1
    return partitions, sub_vectors


def add_dataset_arg(parser) -> None:
    parser.add_argument("--dataset", default=None, help=f"dataset name (default: $DATASET or {DEFAULT_DATASET})")
