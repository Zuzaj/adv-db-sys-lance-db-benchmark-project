#!/usr/bin/env bash
# Stop the containers and delete everything the benchmark generated: db/ and results/*.csv.
# Never touches data/ (the downloaded datasets) or results/legacy/ (committed old results).
# Usage: scripts/clean.sh        (podman compose, falls back to docker compose)
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v podman >/dev/null 2>&1; then
  COMPOSE=(podman compose)
elif command -v docker >/dev/null 2>&1; then
  COMPOSE=(docker compose)
else
  COMPOSE=()
  echo "no podman or docker found: skipping container shutdown" >&2
fi

if [ ${#COMPOSE[@]} -gt 0 ]; then
  "${COMPOSE[@]}" down
fi

du -sh db 2>/dev/null || true
rm -rf db/* db/.[!.]* 2>/dev/null || true
rm -f results/*.csv
echo "cleaned: db/ and results/*.csv (data/ and results/legacy/ kept)"
