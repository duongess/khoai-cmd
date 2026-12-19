#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${KHOAI_PYTHON:-python3}
input=$repo_root/data/graph.json
output=$repo_root/data/graph.kgraph
seeds=
lexicon=$repo_root/data/lexicon/synonyms.json
while (( $# )); do
  case $1 in
    --help)
      echo "Usage: scripts/compile_graph.sh [--input GRAPH.json] [--output GRAPH.kgraph] [--seeds SEEDS.jsonl] [--lexicon SYNONYMS.json]"
      echo "Defaults: data/graph.json with index seeds and bilingual synonyms -> data/graph.kgraph."
      exit 0 ;;
    --input) input=${2:?--input needs a path}; shift 2 ;;
    --output) output=${2:?--output needs a path}; shift 2 ;;
    --seeds) seeds=${2:?--seeds needs a path}; shift 2 ;;
    --lexicon) lexicon=${2:?--lexicon needs a path}; shift 2 ;;
    *) echo "Unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done
input=$(realpath "$input")
if [[ -z $seeds && $input == "$repo_root/data/graph.json" ]]; then
  seeds=$repo_root/data/seeds/index_seeds.jsonl
fi
compile_args=(compile "$input" "$output" --lexicon "$lexicon")
if [[ -n $seeds ]]; then compile_args+=(--seeds "$seeds"); fi
"$python_bin" "$repo_root/trainer/data/graph_editor/graph_tool.py" "${compile_args[@]}"
"$python_bin" "$repo_root/trainer/data/graph_editor/graph_tool.py" inspect "$output"
