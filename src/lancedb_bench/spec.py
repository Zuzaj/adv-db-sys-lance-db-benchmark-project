"""The goals of the class baseline (section 8) and their parameters: shared by the CLI, the client and the server.

The query set and its parameters follow the agreed common list (queries 1-12). Input vectors are passed as text files
(one vector per line, comma-separated numbers); the client reads them and sends the numbers to the server, so every
converter here accepts both a raw command-line string (a file path / a number) and an already parsed value.
"""
import math
from pathlib import Path

import numpy as np


def _vector_matrix(raw, where: str = "vectors") -> np.ndarray:
    """File path / text lines / list of lists -> float64 array (n, dim). Brackets, quotes, spaces and a trailing comma are
    tolerated; empty lines are skipped; nan/inf and zero vectors (cosine undefined) are rejected."""
    if isinstance(raw, str):
        path = Path(raw)
        if not path.is_file():
            raise ValueError(f"file not found: {raw}")
        rows, where = [], raw
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            cells = [c.strip() for c in line.strip().strip('"').strip().lstrip("[").rstrip("]").split(",")]
            cells = [c for c in cells if c]
            if not cells:
                continue
            try:
                rows.append([float(c) for c in cells])
            except ValueError:
                raise ValueError(f"{where}:{n}: not a comma-separated list of numbers") from None
    else:
        rows = [list(map(float, r)) for r in raw]
    if not rows:
        raise ValueError(f"{where}: no vectors")
    if len({len(r) for r in rows}) != 1:
        raise ValueError(f"{where}: vectors have different lengths")
    arr = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{where}: contains nan or inf")
    if (~arr.any(axis=1)).any():
        raise ValueError(f"{where}: zero vector, cosine distance is undefined")
    return arr


def vectors_file(raw) -> np.ndarray:
    """A file with one or more vectors, one per line -> (n, dim)."""
    return _vector_matrix(raw)


def vector_file(raw) -> np.ndarray:
    """A file with exactly one vector -> (1, dim)."""
    arr = _vector_matrix(raw)
    if len(arr) != 1:
        raise ValueError(f"{raw if isinstance(raw, str) else 'input'}: expected exactly 1 vector, found {len(arr)}")
    return arr


def existing_file(raw) -> str:
    if not Path(raw).is_file():
        raise ValueError(f"file not found: {raw}")
    return str(raw)


def positive_int(raw) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"not an integer: {raw!r}")
    value = int(raw)
    if value < 1:
        raise ValueError(f"{raw} must be >= 1")
    return value


def nonneg_int(raw) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"not an integer: {raw!r}")
    value = int(raw)
    if value < 0:
        raise ValueError(f"{raw} must be >= 0")
    return value


def positive_int_list(raw) -> list[int]:
    """'2,3' -> [2, 3] (one k per input vector); a single number applies to every vector."""
    parts = raw.split(",") if isinstance(raw, str) else list(raw)
    values = [positive_int(p.strip() if isinstance(p, str) else p) for p in parts if p != ""]
    if not values:
        raise ValueError("empty list")
    return values


def nonneg_float(raw) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"not a number: {raw!r}")
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{raw} must be a finite number >= 0")
    return value


# Active goals: goal -> (description, [(parameter name, converter), ...])
GOALS = {
    1: ("ground truth check: kNN of every test vector compared with ground_truth.csv (recall@k)",
        [("test_csv", existing_file), ("ground_truth_csv", existing_file)]),
    2: ("k nearest neighbors of one vector",
        [("vector_file", vector_file), ("k", positive_int)]),
    3: ("k_i nearest neighbors for each vector of a set (k_list: one k per vector, or one k for all)",
        [("vectors_file", vectors_file), ("k_list", positive_int_list)]),
    4: ("k nearest neighbors of a set in total (distance to the set = distance to its nearest member)",
        [("vectors_file", vectors_file), ("k", positive_int)]),
    5: ("sphere of influence: all vectors within cosine distance <= distance of a vector",
        [("vector_file", vector_file), ("distance", nonneg_float)]),
    6: ("sphere for each vector of a set: line of counts, then the vectors of each sphere",
        [("vectors_file", vectors_file), ("distance", nonneg_float)]),
    7: ("donut: all vectors with r_min <= cosine distance <= r_max from a vector",
        [("vector_file", vector_file), ("r_min", nonneg_float), ("r_max", nonneg_float)]),
    8: ("batch analytics per vector: mean,median,stdev,variance of the distances within the sphere",
        [("vectors_file", vectors_file), ("distance", nonneg_float)]),
    9: ("nearest neighbor of the midpoint of two vectors (A/|A| + B/|B|)",
        [("vectors_file", vectors_file)]),
    10: ("range of vectors by id: begin <= id <= end (inclusive)",
         [("begin", nonneg_int), ("end", nonneg_int)]),
    11: ("reverse kNN: vectors among the m nearest of a vector that have it among their k nearest",
         [("k", positive_int), ("vector_file", vector_file), ("m", positive_int)]),
    12: ("outlier: the input vector with the largest distance to its k-th nearest neighbor",
         [("vectors_file", vectors_file), ("k", positive_int)]),
}

UNAVAILABLE_GOALS = {
    13: "not in the agreed query list (removed)",
    14: "not in the agreed query list (removed)",
    17: "not in the agreed query list (removed)",
}

_KIND_LABEL = {
    vector_file: "a file with exactly one vector",
    vectors_file: "a file with vectors, one per line",
    existing_file: "an existing file",
    positive_int: "an integer >= 1",
    nonneg_int: "an integer >= 0",
    positive_int_list: "comma-separated integers >= 1 without spaces",
    nonneg_float: "a number >= 0",
}

USAGE = (
    "Usage: db <goal> <params...>   (dataset from $DATASET, default glove-200-angular)\n"
    + "\n".join(
        f"  db {goal:<2} {' '.join(f'<{name}>' for name, _ in params):<40} {text}"
        for goal, (text, params) in GOALS.items()
    )
)


def parse_params(goal: int, raw: list) -> list:
    """Convert the raw parameters of a goal to their types (reading input files). Raises ValueError with a message."""
    if goal in UNAVAILABLE_GOALS:
        raise ValueError(f"goal {goal} is unavailable: {UNAVAILABLE_GOALS[goal]}")
    if goal not in GOALS:
        raise ValueError(f"goal {goal} does not exist (active goals: {', '.join(map(str, GOALS))})")
    params = GOALS[goal][1]
    if len(raw) != len(params):
        raise ValueError(f"goal {goal} takes {len(params)} parameters ({', '.join(n for n, _ in params)}), got {len(raw)}")
    values = []
    for (name, kind), value in zip(params, raw):
        try:
            values.append(kind(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"parameter {name} must be {_KIND_LABEL.get(kind, 'valid')}: {exc}") from None
    return values


def to_wire(values: list) -> list:
    """Parsed parameters -> JSON-serializable list (vector matrices become lists of lists)."""
    return [v.tolist() if isinstance(v, np.ndarray) else v for v in values]
