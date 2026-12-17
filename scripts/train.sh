#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${KHOAI_PYTHON:-python3}
if [[ ${1:-} == --help ]]; then
  echo "Usage: scripts/train.sh [--profile dev|mid|plus|prod|cmd] [--mode sft|pretrain] [--steps N] [--batch-size N] [--grad-accum N] [--lr RATE] [--gradient-checkpointing] [--data INSTRUCTIONS.jsonl] [--resume]"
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
      *) echo "Unknown argument: $1 (try --help)" >&2; exit 2 ;;
    esac
  done
fi
args=(--profile "$profile" --mode "$mode" --steps "$steps")
if [[ -n $dataset ]]; then args+=(--data "$dataset"); fi
if [[ $resume == true ]]; then args+=(--resume); fi
if [[ -n $batch_size ]]; then args+=(--batch-size "$batch_size"); fi
if [[ -n $grad_accum ]]; then args+=(--grad-accum "$grad_accum"); fi
if [[ -n $lr ]]; then args+=(--lr "$lr"); fi
if [[ $gradient_checkpointing == true ]]; then args+=(--gradient-checkpointing); fi
"$python_bin" "$repo_root/trainer/train.py" "${args[@]}"
model=$repo_root/data/model/khoai_${profile}.bin
vocab=$repo_root/data/model/vocab.bin
"$python_bin" - "$model" "$vocab" <<'PY'
from pathlib import Path
import struct
import sys
model, vocab = (Path(path) for path in sys.argv[1:])
with model.open("rb") as stream:
    header = stream.read(40)
    magic, version, model_size = struct.unpack_from("<III", header)
    quantization = struct.unpack_from("<I", header, 36)[0]
with vocab.open("rb") as stream:
    vocab_magic, vocab_size = struct.unpack("<II", stream.read(8))
if (magic != 0x4B484F41 or version != 1 or quantization != 1 or
        vocab_magic != 0x4B564F43 or model_size != vocab_size):
    raise SystemExit("Q4_0 model and vocabulary headers do not match")
PY
cp "$model" "$repo_root/data/model/model.bin"
echo "Exported data/model/model.bin with matching data/model/vocab.bin"
