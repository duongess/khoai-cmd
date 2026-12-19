#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export DATA_DIR=${DATA_DIR:-$repo_root/data/processed_v3}
export MODEL_DIR=${MODEL_DIR:-$repo_root/data/model_v3}
export TOKENIZER_JSON=${TOKENIZER_JSON:-$repo_root/data/processed_v3/tokenizer.json}
export RUN_NAME=${RUN_NAME:-run2_real_drills}
export LR_SFT=${LR_SFT:-3e-4}

exec bash "$repo_root/scripts/full_train.sh" cmd-s --keep-tokenizer "$@"
