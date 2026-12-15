#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${KHOAI_PYTHON:-python3}
if [[ ${1:-} == --help ]]; then
  echo "Usage: scripts/run_graph_editor.sh"
  echo "Starts the graph editor at http://127.0.0.1:8080."
  exit 0
fi
if (( $# != 0 )); then
  echo "Unknown argument: $1 (try --help)" >&2
  exit 2
fi
cd "$repo_root"
exec "$python_bin" -m trainer.data.graph_editor.server
