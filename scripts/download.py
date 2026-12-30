"""Download the prepared datasets from Hugging Face into one folder per dataset, the layout mounted as /data:

  <dest>/<dataset>/{train.csv, test.csv, ground_truth.csv, test_plan.txt, inputs/{vector,pair,set}.csv}

Files that already exist are not downloaded again. Prints file size and SHA-256 checksum for every file.
Run via `podman compose --profile download run --rm download` or on the host with `uv run python scripts/download.py`.
On the test server the files are already in its filesystem, so this step is only needed elsewhere.
"""
import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

from lancedb_bench.config import DATA_DIR, DATASET_FILES, HF_REPO, add_dataset_arg, select_datasets


def file_sha256(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(parser)
    parser.add_argument("--dest", default=str(DATA_DIR), help=f"creates <dest>/<dataset>/ (default $DATA_DIR = {DATA_DIR})")
    args = parser.parse_args()

    for ds in select_datasets(args.dataset):
        for name in DATASET_FILES:
            target = Path(args.dest) / ds.name / name
            if target.exists():
                status = "already there"
            else:
                hf_hub_download(repo_id=HF_REPO, filename=f"{ds.name}/{name}", repo_type="dataset", local_dir=args.dest)
                status = "downloaded"
            size = target.stat().st_size
            digest = file_sha256(target)
            print(f"{target}: {status} ({size / (1024 * 1024):.2f} MB, {size} bytes, sha256={digest})")


if __name__ == "__main__":
    main()
