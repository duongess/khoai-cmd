#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${KHOAI_PYTHON:-python3}
input=$repo_root/data/graph.json
output=$repo_root/data/graph.kgraph
while (( $# )); do
  case $1 in
    --help)
      echo "Usage: scripts/compile_graph.sh [--input GRAPH.json] [--output GRAPH.kgraph]"
      echo "Defaults: data/graph.json -> data/graph.kgraph; inspects the compiled graph."
      exit 0 ;;
    --input) input=${2:?--input needs a path}; shift 2 ;;
    --output) output=${2:?--output needs a path}; shift 2 ;;
    *) echo "Unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done
"$python_bin" "$repo_root/trainer/data/graph_editor/graph_tool.py" compile "$input" "$output"
"$python_bin" "$repo_root/trainer/data/graph_editor/graph_tool.py" inspect "$output"
