#!/usr/bin/env bash
# Stop the containers and delete the LanceDB directory (lancedb_data/).
# Never touches data/ (the downloaded datasets) or results/ (the reported CSVs).
# Usage: scripts/clean.sh        (needs podman)
set -euo pipefail
cd "$(dirname "$0")/.."
export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-lancedb07}"   # same default as ./db

podman compose down
du -sh lancedb_data 2>/dev/null || true
rm -rf lancedb_data
echo "cleaned: lancedb_data/ (data/ and results/ kept)"
