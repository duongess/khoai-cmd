#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${KHOAI_PYTHON:-python3}
if [[ ${1:-} == --help ]]; then
  echo "Usage: scripts/distill_qa.sh [--input GRAPH.json] [--output INSTRUCTIONS.jsonl] [--training-system TEXT] [--limit N]"
  echo "Defaults: data/graph.json -> data/raw/instructions.jsonl. Configure DISTILL_* in .env."
  exit 0
fi
exec "$python_bin" "$repo_root/trainer/distill/distill_qa.py" \
  --input "$repo_root/data/graph.json" --output "$repo_root/data/raw/instructions.jsonl" "$@"
