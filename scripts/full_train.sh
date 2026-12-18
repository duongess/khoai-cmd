#!/usr/bin/env bash
set -e

profile=${1:-cmd-s}
if (( $# > 1 )); then
  echo "Usage: scripts/full_train.sh [cmd-s|cmd-m|cmd]" >&2
  exit 2
fi
case "$profile" in
  cmd-s|cmd-m|cmd) ;;
  *) echo "Unknown profile: $profile (expected cmd-s, cmd-m, or cmd)" >&2; exit 2 ;;
esac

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

# Chuan bi du lieu va build tokenizer moi
cd /workspace/khoai-cmd
bash scripts/prepare_data.sh --profile "$profile"

# Pretrain 150 step tu dau
bash scripts/train.sh \
  --profile "$profile" --mode pretrain \
  --steps 150 \
  --batch-size 1 --grad-accum 8 --lr 3e-4

# Tinh so step SFT cho 1 epoch (grad-accum = 8)
samples=$(wc -l < data/raw/instructions.jsonl)
steps_per_epoch=$(( (samples + 7) / 8 ))
echo "Samples: $samples | Steps per epoch: $steps_per_epoch"

# SFT 3 epoch noi tiep tu checkpoint pretrain
for epoch in 1 2 3; do
  bash scripts/train.sh \
    --profile "$profile" --mode sft --resume \
    --steps "$steps_per_epoch" \
    --batch-size 1 --grad-accum 8 --lr 1e-4
done

# Nen cac file .bin va tokenizer (tranh tran o 2.1G)
tar -czvf "khoai_${profile}_output.tar.gz" \
  "data/model/khoai_${profile}.bin" \
  data/model/model.bin \
  data/model/vocab.bin \
  trainer/tokenizer/khoai_tokenizer.json
ls -lh "khoai_${profile}_output.tar.gz"
