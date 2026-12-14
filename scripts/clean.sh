#!/usr/bin/env bash
# Stop the containers and delete everything the benchmark generated: db/ and results/*.csv.
# Never touches data/ (the downloaded datasets).
# Usage: scripts/clean.sh        (needs podman)
set -euo pipefail
cd "$(dirname "$0")/.."

podman compose down
du -sh db 2>/dev/null || true
rm -rf db/* db/.[!.]* 2>/dev/null || true
rm -f results/*.csv
echo "cleaned: db/ and results/*.csv (data/ kept)"
