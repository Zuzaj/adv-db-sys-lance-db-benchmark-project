"""Paths and per-dataset settings.

The db container mounts a read-only `/data` (DATA_DIR) with one folder per dataset, exactly as in the Hugging Face
repo HF_REPO: `<dataset>/{train.csv, test.csv, ground_truth.csv, manifest.json}` (scripts/download.py fetches them
into ./data). The scripts and the benchmark run in the db container; the client container only sends goals
(`db <goal> <params...>`) to it over HTTP and has no data.
"""
import os
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
DB_URI = os.getenv("DB_URI", "./lancedb_data")
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "./results"))
SERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000")
HF_REPO = os.getenv("HF_REPO", "zuzaj/ADB")

# Dataset name (= folder name in the Hugging Face repo) -> LanceDB distance type. To add a dataset, add a line here.
# The CSVs carry no metric, so this is the single place that decides it (scripts/check_setup.py verifies it).
BASELINE_DATASETS = {
    "cohere-small-100k": "cosine",
    "nytimes-256-angular": "cosine",  # angular = cosine
    "glove-200-angular": "cosine",  # angular = cosine
    "ccnews-nomic-768-normalized": "cosine",  # normalized vectors: cosine, dot and L2 rank alike
}
EXTRA_DATASETS = {
    "pubmed-arxiv": "cosine",  # not in the shared 4-dataset server repo; still runnable explicitly
    "uform-wiki-1m": "cosine",  # skipped in main baseline (only 10 ground-truth neighbors); still runnable explicitly
}
DATASETS = {**BASELINE_DATASETS, **EXTRA_DATASETS}
# Short names agreed in class for `db load` / `db test` (the full folder names work too)
ALIASES = {
    "cohere": "cohere-small-100k",
    "nytimes": "nytimes-256-angular",
    "ccnews": "ccnews-nomic-768-normalized",
    "glove": "glove-200-angular",
    "pubmed": "pubmed-arxiv",
    "uform": "uform-wiki-1m",
}
TABLE_NAME = "vectors"  # one table name for every dataset; `db exec` always reads this table


def resolve_dataset_name(name: str) -> str:
    key = name.strip().lower()
    return ALIASES.get(key, key)


def loaded_path() -> Path:
    return Path(DB_URI) / "loaded_dataset.txt"


def loaded_dataset() -> str | None:
    """Name of the dataset the table currently holds (written when a load finishes), or None."""
    try:
        return loaded_path().read_text().strip() or None
    except OSError:
        return None


def set_loaded(name: str) -> None:
    loaded_path().parent.mkdir(parents=True, exist_ok=True)
    loaded_path().write_text(name)


def clear_loaded() -> None:
    loaded_path().unlink(missing_ok=True)

DEFAULT_DATASET = "glove-200-angular"  # default of the helper scripts (the `db` commands always name the dataset)

DATASET_FILES = ["train.csv", "test.csv", "ground_truth.csv", "manifest.json"]
LOAD_BATCH_ROWS = int(os.getenv("LOAD_BATCH_ROWS", 50_000))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))

# No vector index (agreed rule: no index if the technology can run without one): every search is an exact flat scan.


@dataclass(frozen=True)
class Dataset:
    name: str

    @property
    def metric(self) -> str:
        if self.name not in DATASETS:
            raise SystemExit(f"unknown dataset {self.name!r}; known: {', '.join(DATASETS)} (add new ones to config.DATASETS)")
        return DATASETS[self.name]

    @property
    def dir(self) -> Path:
        return DATA_DIR / self.name

    @property
    def train_path(self) -> Path:
        return self.dir / "train.csv"

    @property
    def test_path(self) -> Path:
        return self.dir / "test.csv"

    @property
    def truth_path(self) -> Path:
        return self.dir / "ground_truth.csv"

    @property
    def manifest_path(self) -> Path:
        return self.dir / "manifest.json"

    @property
    def table(self) -> str:
        return TABLE_NAME

    @property
    def table_dir(self) -> Path:
        return Path(DB_URI) / f"{self.table}.lance"  # local DB_URI only



def get_dataset(name: str | None = None) -> Dataset:
    ds = Dataset(resolve_dataset_name(name or os.getenv("DATASET", DEFAULT_DATASET)))
    ds.metric  # fail early on unknown names
    return ds


def select_datasets(name: str | None) -> list[Dataset]:
    """`all` selects the 4 baseline datasets; otherwise the named one (default: $DATASET or DEFAULT_DATASET)."""
    if (name or os.getenv("DATASET")) == "all":  # loaded one after another: the single table holds the last one
        return [Dataset(n) for n in BASELINE_DATASETS]
    return [get_dataset(name)]


def add_dataset_arg(parser) -> None:
    parser.add_argument(
        "--dataset", default=None,
        help=f"dataset name or 'all' (baseline 4; default: $DATASET or {DEFAULT_DATASET}); known: {', '.join(DATASETS)}",
    )
