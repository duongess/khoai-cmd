#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${KHOAI_PYTHON:-python3}
input=$repo_root/data/raw/instructions.jsonl
profile=dev
keep_tokenizer=false
while (( $# )); do
  case $1 in
    --help)
      echo "Usage: scripts/prepare_data.sh [--profile dev|mid|plus|prod|cmd|cmd-s|cmd-m] [--input INSTRUCTIONS.jsonl] [--keep-tokenizer]"
      echo "Prepares tokenizer and SFT arrays from data/raw/instructions.jsonl by default."
      exit 0 ;;
    --profile) profile=${2:?--profile needs a value}; shift 2 ;;
    --input) input=${2:?--input needs a path}; shift 2 ;;
    --keep-tokenizer) keep_tokenizer=true; shift ;;
    *) echo "Unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done
args=("$input" --profile "$profile")
if [[ $keep_tokenizer == true ]]; then args+=(--keep-tokenizer); fi
exec "$python_bin" "$repo_root/trainer/data/prepare_corpus.py" "${args[@]}"
