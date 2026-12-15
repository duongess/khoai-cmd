#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${KHOAI_PYTHON:-python3}
if [[ ${1:-} == --help ]]; then
  echo "Usage: scripts/distill_graph.sh [--input SEEDS.json] [--output GRAPH.json] [--state PROGRESS.json] [--limit N]"
  echo "Defaults: data/raw/seeds.json -> data/graph.json. Configure DISTILL_* in .env."
  exit 0
fi
exec "$python_bin" "$repo_root/trainer/distill/distill_graph.py" \
  --input "$repo_root/data/raw/seeds.json" --output "$repo_root/data/graph.json" "$@"
