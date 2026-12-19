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
while (( $# )); do
  case $1 in
    --help)
      echo "Usage: scripts/prepare_data.sh [--profile dev|mid|plus|prod|cmd|cmd-s|cmd-m] [--input INSTRUCTIONS.jsonl] [--keep-tokenizer]"
      echo "Prepares tokenizer and SFT arrays from data/processed/train.jsonl and val.jsonl by default (cmd-s)."
      echo "--input accepts a legacy instruction JSONL file and splits its token stream 90/10."
      exit 0 ;;
    --profile) profile=${2:?--profile needs a value}; shift 2 ;;
    --input) input=${2:?--input needs a path}; shift 2 ;;
    --keep-tokenizer) keep_tokenizer=true; shift ;;
    *) echo "Unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done
if [[ -n $input ]]; then
  args=("$input" --profile "$profile")
else
  args=("$repo_root/data/processed/train.jsonl" "$repo_root/data/processed/val.jsonl"
        --preserve-splits --profile "$profile")
fi
if [[ $keep_tokenizer == true ]]; then args+=(--keep-tokenizer); fi
exec "$python_bin" "$repo_root/trainer/data/prepare_corpus.py" "${args[@]}"
