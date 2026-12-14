"""Directory size, used by the load scripts."""
from pathlib import Path


def dir_size_mb(path) -> float:
    p = Path(path)
    if not p.exists():
        return 0.0
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 * 1024), 2)
