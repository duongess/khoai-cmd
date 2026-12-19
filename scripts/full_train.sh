# Tao file full_train.sh trong /workspace
cat <<'EOF' > /workspace/full_train.sh
#!/usr/bin/env bash
set -euo pipefail

profile=${1:-cmd-s}
if (( $# > 1 )); then
  echo "Usage: full_train.sh [cmd-s|cmd-m|cmd]" >&2
  exit 2
fi
case "$profile" in
  cmd-s|cmd-m|cmd) ;;
  *) echo "Unknown profile: $profile (expected cmd-s, cmd-m, or cmd)" >&2; exit 2 ;;
esac

# Cau hinh huan luyen (bo qua pretrain, ghi de bang bien moi truong neu can)
pretrain_steps=${PRETRAIN_STEPS:-0}
sft_epochs=${SFT_EPOCHS:-12}
batch_size=${BATCH_SIZE:-16}
grad_accum=${GRAD_ACCUM:-4}
lr_pretrain=${LR_PRETRAIN:-3e-4}
lr_sft=${LR_SFT:-5e-4}
eff_batch=$(( batch_size * grad_accum ))

# Clone repo neu chua co
cd /workspace
if [ ! -d "khoai-cmd" ]; then
  git clone https://github.com/duongess/khoai-cmd.git
fi

# Cai thu vien bang Poetry
cd /workspace/khoai-cmd/trainer
pip install poetry
poetry config virtualenvs.create false
poetry install --no-root

# Chuan bi du lieu tu data/processed/ va build tokenizer
cd /workspace/khoai-cmd
if [ ! -f "data/processed/train.jsonl" ] || [ ! -f "data/processed/val.jsonl" ]; then
  echo "Loi: Thieu data/processed/train.jsonl hoac val.jsonl" >&2
  exit 1
fi
bash scripts/prepare_data.sh --profile "$profile"

# Pretrain (tuy chon)
if (( pretrain_steps > 0 )); then
  echo "Bat dau pretrain: $pretrain_steps steps (eff_batch=$eff_batch)"
  bash scripts/train.sh \
    --profile "$profile" --mode pretrain \
    --steps "$pretrain_steps" \
    --batch-size "$batch_size" --grad-accum "$grad_accum" --lr "$lr_pretrain"
fi

# Tinh so step SFT (mot lan goi duy nhat de giu lich LR lien tuc)
samples=$(wc -l < data/processed/train.jsonl)
steps_per_epoch=$(( (samples + eff_batch - 1) / eff_batch ))
total_sft_steps=$(( steps_per_epoch * sft_epochs ))
echo "Samples: $samples | Eff batch: $eff_batch | Steps/epoch: $steps_per_epoch | Epochs: $sft_epochs | Total SFT steps: $total_sft_steps"

# Chay SFT
sft_args=(--profile "$profile" --mode sft
          --steps "$total_sft_steps"
          --batch-size "$batch_size" --grad-accum "$grad_accum" --lr "$lr_sft")
if (( pretrain_steps > 0 )); then
  sft_args+=(--resume)
fi
bash scripts/train.sh "${sft_args[@]}"

# Nen cac file .bin va tokenizer
tar -czvf "khoai_${profile}_output.tar.gz" \
  "data/model/khoai_${profile}.bin" \
  data/model/model.bin \
  data/model/vocab.bin \
  trainer/tokenizer/khoai_tokenizer.json
ls -lh "khoai_${profile}_output.tar.gz"
EOF

# Cap quyen thuc thi
chmod +x /workspace/full_train.sh
bash /workspace/full_train.sh cmd-s