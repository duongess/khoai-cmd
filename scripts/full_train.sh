#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
profile=cmd-s
pretrain_steps=${PRETRAIN_STEPS:-0}
sft_epochs=${SFT_EPOCHS:-12}
batch_size=${BATCH_SIZE:-16}
grad_accum=${GRAD_ACCUM:-4}
lr_pretrain=${LR_PRETRAIN:-3e-4}
lr_sft=${LR_SFT:-5e-4}
data_dir=${DATA_DIR:-$repo_root/data/processed}
model_dir=${MODEL_DIR:-$repo_root/data/model}
tokenizer_json=${TOKENIZER_JSON:-$repo_root/trainer/tokenizer/khoai_tokenizer.json}
run_name=${RUN_NAME:-}
keep_tokenizer=false
skip_prepare=false

if (( $# )) && [[ $1 != -* ]]; then profile=$1; shift; fi
while (( $# )); do
  case $1 in
    --help)
      echo "Usage: scripts/full_train.sh [cmd-s|cmd-m|cmd] [--data-dir DIR] [--model-dir DIR] [--tokenizer-json FILE] [--run-name NAME] [--keep-tokenizer] [--skip-prepare] [--pretrain-steps N] [--sft-epochs N]"
      exit 0 ;;
    --data-dir) data_dir=${2:?--data-dir needs a path}; shift 2 ;;
    --model-dir) model_dir=${2:?--model-dir needs a path}; shift 2 ;;
    --tokenizer-json) tokenizer_json=${2:?--tokenizer-json needs a path}; shift 2 ;;
    --run-name) run_name=${2:?--run-name needs a name}; shift 2 ;;
    --keep-tokenizer) keep_tokenizer=true; shift ;;
    --skip-prepare) skip_prepare=true; shift ;;
    --pretrain-steps) pretrain_steps=${2:?--pretrain-steps needs a value}; shift 2 ;;
    --sft-epochs) sft_epochs=${2:?--sft-epochs needs a value}; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
case $profile in cmd-s|cmd-m|cmd) ;; *) echo "Unknown profile: $profile" >&2; exit 2 ;; esac
for value in "$pretrain_steps" "$sft_epochs" "$batch_size" "$grad_accum"; do
  [[ $value =~ ^[0-9]+$ ]] || { echo "Step, epoch, and batch counts must be integers" >&2; exit 2; }
done
(( sft_epochs > 0 && batch_size > 0 && grad_accum > 0 )) || { echo "Epoch and batch counts must be positive" >&2; exit 2; }
[[ $data_dir = /* ]] || data_dir=$PWD/$data_dir
[[ $model_dir = /* ]] || model_dir=$PWD/$model_dir
[[ $tokenizer_json = /* ]] || tokenizer_json=$PWD/$tokenizer_json

prepare_args=(--profile "$profile" --data-dir "$data_dir" --model-dir "$model_dir"
              --tokenizer-json "$tokenizer_json" --jsonl-only)
if [[ -n $run_name ]]; then prepare_args+=(--run-name "$run_name"); fi
if [[ $keep_tokenizer == true ]]; then prepare_args+=(--keep-tokenizer); fi
if [[ $skip_prepare == false ]]; then
  bash "$repo_root/scripts/prepare_data.sh" "${prepare_args[@]}"
fi

train_args=(--profile "$profile" --data-dir "$data_dir" --model-dir "$model_dir"
            --tokenizer-json "$tokenizer_json" --batch-size "$batch_size" --grad-accum "$grad_accum")
if [[ -n $run_name ]]; then train_args+=(--run-name "$run_name"); fi
if (( pretrain_steps > 0 )); then
  bash "$repo_root/scripts/train.sh" "${train_args[@]}" --mode pretrain --steps "$pretrain_steps" --lr "$lr_pretrain"
fi

samples=$(wc -l < "$data_dir/train.jsonl")
eff_batch=$(( batch_size * grad_accum ))
steps_per_epoch=$(( (samples + eff_batch - 1) / eff_batch ))
total_sft_steps=$(( steps_per_epoch * sft_epochs ))
echo "Samples: $samples | Effective batch: $eff_batch | Steps/epoch: $steps_per_epoch | Epochs: $sft_epochs | SFT steps: $total_sft_steps"
sft_args=("${train_args[@]}" --mode sft --steps "$total_sft_steps" --lr "$lr_sft")
if (( pretrain_steps > 0 )); then sft_args+=(--resume); fi
bash "$repo_root/scripts/train.sh" "${sft_args[@]}"

checkpoint_dir=$model_dir
if [[ -n $run_name ]]; then checkpoint_dir=$model_dir/$run_name; fi
tar -C "$checkpoint_dir" -czf "$checkpoint_dir/khoai_${profile}_output.tar.gz" \
  "khoai_${profile}.bin" model.bin \
  -C "$model_dir" vocab.bin \
  -C "$(dirname "$tokenizer_json")" "$(basename "$tokenizer_json")"
ls -lh "$checkpoint_dir/khoai_${profile}_output.tar.gz"
