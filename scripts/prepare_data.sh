#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n ${KHOAI_PYTHON:-} ]]; then
  python_bin=$KHOAI_PYTHON
elif [[ -x "$repo_root/trainer/.venv/bin/python" ]]; then
  python_bin=$repo_root/trainer/.venv/bin/python
else
  python_bin=python3
fi
input=
profile=cmd-s
keep_tokenizer=false
data_dir=${DATA_DIR:-$repo_root/data/processed}
model_dir=${MODEL_DIR:-$repo_root/data/model}
tokenizer_json=${TOKENIZER_JSON:-$repo_root/trainer/tokenizer/khoai_tokenizer.json}
run_name=${RUN_NAME:-}
jsonl_only=false
while (( $# )); do
  case $1 in
    --help)
      echo "Usage: scripts/prepare_data.sh [--profile PROFILE] [--input INSTRUCTIONS.jsonl] [--keep-tokenizer] [--jsonl-only] [--data-dir DIR] [--model-dir DIR] [--tokenizer-json FILE] [--run-name NAME]"
      echo "Prepares tokenizer and SFT arrays from DATA_DIR/train.jsonl and val.jsonl by default (cmd-s)."
      echo "--input accepts a legacy instruction JSONL file and splits its token stream 90/10."
      exit 0 ;;
    --profile) profile=${2:?--profile needs a value}; shift 2 ;;
    --input) input=${2:?--input needs a path}; shift 2 ;;
    --keep-tokenizer) keep_tokenizer=true; shift ;;
    --jsonl-only) jsonl_only=true; shift ;;
    --data-dir) data_dir=${2:?--data-dir needs a path}; shift 2 ;;
    --model-dir) model_dir=${2:?--model-dir needs a path}; shift 2 ;;
    --tokenizer-json) tokenizer_json=${2:?--tokenizer-json needs a path}; shift 2 ;;
    --run-name) run_name=${2:?--run-name needs a name}; shift 2 ;;
    *) echo "Unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done
if [[ -n $input ]]; then
  args=("$input" --profile "$profile")
else
  args=("$data_dir/train.jsonl" "$data_dir/val.jsonl"
        --preserve-splits --profile "$profile")
fi
args+=(--data-dir "$data_dir" --model-dir "$model_dir" --tokenizer-json "$tokenizer_json")
if [[ $keep_tokenizer == true ]]; then args+=(--keep-tokenizer); fi
if [[ $jsonl_only == true ]]; then args+=(--jsonl-only); fi
RUN_NAME=$run_name exec "$python_bin" "$repo_root/trainer/data/prepare_corpus.py" "${args[@]}"
