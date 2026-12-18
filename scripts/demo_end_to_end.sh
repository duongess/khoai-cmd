#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
work_dir=$(mktemp -d "${TMPDIR:-/tmp}/khoai_demo.XXXXXX")
trap 'rm -rf "$work_dir"' EXIT
python_bin=${KHOAI_PYTHON:-python3}
steps=${KHOAI_DEMO_STEPS:-30}
profile=dev
if (( $# )); then
  if [[ $# == 2 && $1 == --profile ]]; then
    profile=$2
  else
    echo "Usage: scripts/demo_end_to_end.sh [--profile dev|mid|plus|prod|cmd|cmd-s|cmd-m]" >&2
    exit 2
  fi
fi

mkdir -p "$work_dir/trainer/data/graph_editor" "$work_dir/trainer/model" "$work_dir/trainer/tokenizer"
cp "$repo_root"/trainer/*.py "$work_dir/trainer/"
cp "$repo_root"/trainer/data/*.py "$work_dir/trainer/data/"
cp "$repo_root"/trainer/data/graph_editor/*.py "$work_dir/trainer/data/graph_editor/"
cp "$repo_root"/trainer/model/*.py "$work_dir/trainer/model/"
cp "$repo_root"/trainer/tokenizer/*.py "$work_dir/trainer/tokenizer/"

cmake -S "$repo_root" -B "$work_dir/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work_dir/build" --target khoaillm khoai_query -j 2

"$python_bin" "$work_dir/trainer/data/prepare_corpus.py" \
  "$repo_root/data/sample/sample_corpus.jsonl" --profile "$profile"
"$python_bin" "$work_dir/trainer/train.py" --profile "$profile" --mode sft --steps "$steps"
cp "$work_dir/data/model/khoai_${profile}.bin" "$work_dir/model.bin"
cp "$work_dir/data/model/vocab.bin" "$work_dir/vocab.bin"

"$python_bin" "$work_dir/trainer/data/graph_editor/graph_tool.py" compile \
  "$repo_root/data/sample/sample_graph.json" "$work_dir/graph.kgraph"
"$python_bin" "$work_dir/trainer/data/graph_editor/graph_tool.py" inspect \
  "$work_dir/graph.kgraph"
"$work_dir/build/khoai_query" "$work_dir/model.bin" "$work_dir/vocab.bin" \
  "$work_dir/graph.kgraph" "git status" "Answer briefly."
