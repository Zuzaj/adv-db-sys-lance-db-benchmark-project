"""The goals of the class baseline (section 8) and their parameters: shared by the CLI and the server."""


def parse_ids(raw) -> list[int]:
    """Parse a comma-separated list of integer row positions without spaces (e.g. '0,10000,20000')."""
    if isinstance(raw, list):
        if not raw:
            raise ValueError("empty id list")
        out = []
        for item in raw:
            if isinstance(item, bool):
                raise ValueError(f"not an integer: {item!r}")
            out.append(int(item))
        return out
    if not isinstance(raw, str) or not raw or any(ch.isspace() for ch in raw):
        raise ValueError(f"expected comma-separated integers without spaces, got {raw!r}")
    parts = raw.split(",")
    if any(p == "" for p in parts):
        raise ValueError(f"empty entry in id list: {raw!r}")
    return [int(p) for p in parts]


# Active goals: goal -> (description, [(parameter name, converter), ...])
GOALS = {
    1: ("benchmark: first n test queries at every accuracy setting, recall@k and client+db latency",
        [("n_queries", int), ("k", int)]),
    2: ("k nearest neighbors of a stored vector (excluding itself)",
        [("id", int), ("k", int)]),
    3: ("k nearest neighbors of each vector in <ids> (members excluded)",
        [("ids", parse_ids), ("k", int)]),
    4: ("k nearest neighbors of a set <ids>, k in total deduplicated (members excluded)",
        [("ids", parse_ids), ("k", int)]),
    5: ("all vectors within cosine distance radius of a stored vector (at most 100)",
        [("id", int), ("radius", float)]),
    6: ("count of distinct vectors within cosine distance radius of any vector in <ids> (members excluded)",
        [("ids", parse_ids), ("radius", float)]),
    7: ("k nearest neighbors of the normalized midpoint of two stored vectors (both excluded)",
        [("id_a", int), ("id_b", int), ("k", int)]),
    10: ("all vectors in the donut [r_min, r_max] around a stored vector (at most 100)",
         [("id", int), ("r_min", float), ("r_max", float)]),
    11: ("batch analytics: count, mean, median, population stddev and variance of pooled distances within radius",
         [("ids", parse_ids), ("radius", float)]),
    13: ("select: print the stored vector with this id",
         [("id", int)]),
    14: ("count: number of vectors with id from id_from to id_to (inclusive)",
         [("id_from", int), ("id_to", int)]),
    17: ("cosine distance between two stored vectors",
         [("id_a", int), ("id_b", int)]),
}

UNAVAILABLE_GOALS = {
    8: "dropped in class (clustering)",
    9: "dropped in class (HNSW 0.95)",
    12: "not defined yet (Monte Carlo)",
    15: "TBD (insert)",
    16: "TBD (delete)",
}

_KIND_LABEL = {
    int: "an integer",
    float: "a number",
    parse_ids: "a comma-separated list of integers without spaces",
}

USAGE = (
    "Usage: db <goal> <params...>   (dataset from $DATASET, default glove-200-angular)\n"
    + "\n".join(
        f"  db {goal:<2} {' '.join(f'<{name}>' for name, _ in params):<28} {text}"
        for goal, (text, params) in GOALS.items()
    )
)


def parse_params(goal: int, raw: list) -> list:
    """Convert the raw parameters of a goal to their types. Raises ValueError (with a message) if they do not fit."""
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
        except (TypeError, ValueError):
            raise ValueError(f"parameter {name} must be {_KIND_LABEL.get(kind, 'valid')}, got {value!r}") from None
    return values
