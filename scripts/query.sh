#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model_path="${KHOAI_MODEL:-$repo_root/data/model/model.bin}"
vocab_path="${KHOAI_VOCAB:-$repo_root/data/model/vocab.bin}"
graph_path="${KHOAI_GRAPH:-$repo_root/data/graph.kgraph}"
system_prompt=${KHOAI_SYSTEM_PROMPT-"Chỉ gợi ý lệnh, không tự thực thi. Trả lời ngắn bằng tiếng Việt."}

if [[ ${1:-} == --help ]]; then
  echo "Usage: scripts/query.sh QUERY [SYSTEM_PROMPT]"
  echo "Env: KHOAI_MODEL, KHOAI_VOCAB, KHOAI_GRAPH, KHOAI_SYSTEM_PROMPT"
  echo "Debug: KHOAI_QUERY_DEBUG=1; overrides: KHOAI_ADD_BOS=1, KHOAI_TEMPERATURE=FLOAT, KHOAI_MAX_TOKENS=N, KHOAI_CONTEXT_NODES=N"
  exit 0
fi
if (( $# < 1 || $# > 2 )); then
  echo "Usage: scripts/query.sh QUERY [SYSTEM_PROMPT]" >&2
  exit 2
fi
exec "$repo_root/build/khoai_query" "$model_path" "$vocab_path" "$graph_path" "$1" "${2-$system_prompt}"
