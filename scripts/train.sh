#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${KHOAI_PYTHON:-python3}
if [[ ${1:-} == --help ]]; then
  echo "Usage: scripts/train.sh [--profile PROFILE] [--mode sft|pretrain] [--steps N] [--batch-size N] [--grad-accum N] [--lr RATE] [--gradient-checkpointing] [--data INSTRUCTIONS.jsonl] [--resume] [--data-dir DIR] [--model-dir DIR] [--tokenizer-json FILE] [--run-name NAME]"
  echo "Legacy form: scripts/train.sh DATASET.jsonl [PROFILE] [MODE] [STEPS]"
  echo "Uses prepared data by default, then exports data/model/model.bin and matching vocab.bin."
  exit 0
fi
profile=dev
mode=sft
steps=1500
dataset=
resume=false
batch_size=
grad_accum=
lr=
gradient_checkpointing=false
data_dir=${DATA_DIR:-$repo_root/data/processed}
model_dir=${MODEL_DIR:-$repo_root/data/model}
tokenizer_json=${TOKENIZER_JSON:-$repo_root/trainer/tokenizer/khoai_tokenizer.json}
run_name=${RUN_NAME:-}
if (( $# )) && [[ $1 != -* ]]; then
  if (( $# > 4 )); then echo "Too many positional arguments (try --help)" >&2; exit 2; fi
  dataset=$1
  profile=${2:-dev}
  mode=${3:-sft}
  steps=${4:-1500}
else
  while (( $# )); do
    case $1 in
      --profile) profile=${2:?--profile needs a value}; shift 2 ;;
      --mode) mode=${2:?--mode needs a value}; shift 2 ;;
      --steps) steps=${2:?--steps needs a value}; shift 2 ;;
      --batch-size) batch_size=${2:?--batch-size needs a value}; shift 2 ;;
      --grad-accum) grad_accum=${2:?--grad-accum needs a value}; shift 2 ;;
      --lr) lr=${2:?--lr needs a value}; shift 2 ;;
      --gradient-checkpointing) gradient_checkpointing=true; shift ;;
      --data) dataset=${2:?--data needs a path}; shift 2 ;;
      --resume) resume=true; shift ;;
      --data-dir) data_dir=${2:?--data-dir needs a path}; shift 2 ;;
      --model-dir) model_dir=${2:?--model-dir needs a path}; shift 2 ;;
      --tokenizer-json) tokenizer_json=${2:?--tokenizer-json needs a path}; shift 2 ;;
      --run-name) run_name=${2:?--run-name needs a name}; shift 2 ;;
      *) echo "Unknown argument: $1 (try --help)" >&2; exit 2 ;;
    esac
  done
fi
args=(--profile "$profile" --mode "$mode" --steps "$steps")
args+=(--data-dir "$data_dir" --model-dir "$model_dir" --tokenizer-json "$tokenizer_json")
if [[ -n $run_name ]]; then args+=(--run-name "$run_name"); fi
if [[ -n $dataset ]]; then args+=(--data "$dataset"); fi
if [[ $resume == true ]]; then args+=(--resume); fi
if [[ -n $batch_size ]]; then args+=(--batch-size "$batch_size"); fi
if [[ -n $grad_accum ]]; then args+=(--grad-accum "$grad_accum"); fi
if [[ -n $lr ]]; then args+=(--lr "$lr"); fi
if [[ $gradient_checkpointing == true ]]; then args+=(--gradient-checkpointing); fi
"$python_bin" "$repo_root/trainer/train.py" "${args[@]}"
checkpoint_dir=$model_dir
if [[ -n $run_name ]]; then checkpoint_dir=$model_dir/$run_name; fi
model=$checkpoint_dir/khoai_${profile}.bin
vocab=$model_dir/vocab.bin
"$python_bin" - "$repo_root" "$profile" "$data_dir" "$model" "$vocab" <<'PY'
from pathlib import Path
import sys
root, profile, data_dir, model, vocab = sys.argv[1:]
sys.path.insert(0, str(Path(root) / "trainer"))
from config import KhoaiConfig
config = KhoaiConfig.load_metadata(Path(data_dir) / "config.json", profile)
config.validate_vocab_file(Path(vocab))
config.validate_model_file(Path(model))
PY
cp "$model" "$checkpoint_dir/model.bin"
echo "Exported $checkpoint_dir/model.bin with matching $vocab"
