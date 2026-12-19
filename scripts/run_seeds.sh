#!/usr/bin/env bash
set -euo pipefail

PROMPT_FILE="data/seeds/prompt_seeds.txt"
CACHE_DIR="data/seeds/.cache"
TARGET_NODES=1100 # Tong so node muc tieu can cache
TURNS_PER_CHAT=3  # So luot moi chat truoc khi mo chat moi
MAX_CHATS=20      # Gioi han so chat tranh chay vo tan
SLEEP_SEC=5       # Nghi giua cac luot tranh dinh rate limit

if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "Khong tim thay $PROMPT_FILE"
  exit 1
fi

PROMPT="$(cat "$PROMPT_FILE")"

for chat in $(seq 1 "$MAX_CHATS"); do
  echo "=== Chat $chat/$MAX_CHATS ==="

  for turn in $(seq 1 "$TURNS_PER_CHAT"); do
    echo "--- Chat $chat | Luot $turn/$TURNS_PER_CHAT ---"

    # Luot 1 tao session moi, cac luot sau resume session gan nhat
    if [[ "$turn" -eq 1 ]]; then
      out="$(codex exec "$PROMPT" | tee /dev/stderr)"
    else
      out="$(codex exec resume --last "$PROMPT" | tee /dev/stderr)"
    fi

    # Dem so file json da cache sau moi luot
    cached_count=$(find "$CACHE_DIR" -maxdepth 1 -name "*.json" 2>/dev/null | wc -l)
    echo ">>> Tien do: $cached_count / $TARGET_NODES node"

    # Dung han khi du so luong hoac khi het node chua cache
    if [[ "$cached_count" -ge "$TARGET_NODES" ]] || grep -q "DONE" <<< "$out"; then
      echo "Hoan tat tat ca node."
      exit 0
    fi

    sleep "$SLEEP_SEC"
  done
done

echo "Da chay xong $MAX_CHATS chat."