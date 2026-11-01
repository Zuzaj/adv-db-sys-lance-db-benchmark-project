"""Fetch a VIBE dataset into DATA_DIR and print its size and SHA-256."""
import argparse
import hashlib

from huggingface_hub import hf_hub_download

from lancedb_bench.config import DATA_DIR, add_dataset_arg, get_dataset


def sha256(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset name = VIBE file name without .hdf5")
    add_dataset_arg(parser)
    ds = get_dataset(parser.parse_args().dataset)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ds.path.exists():
        print(f"{ds.path} already present, skipping download")
    else:
        print(f"Downloading {ds.name}.hdf5 from vector-index-bench/vibe ...")
        hf_hub_download(repo_id="vector-index-bench/vibe", filename=f"{ds.name}.hdf5", repo_type="dataset", local_dir=DATA_DIR)
    print(f"path:   {ds.path}")
    print(f"size:   {ds.path.stat().st_size / 1e6:.1f} MB")
    print(f"sha256: {sha256(ds.path)}")


if __name__ == "__main__":
    main()
