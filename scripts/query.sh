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
  echo "Debug: KHOAI_QUERY_DEBUG=1, KHOAI_DEBUG_RAG=1; overrides: KHOAI_ADD_BOS=1, KHOAI_TEMPERATURE=FLOAT, KHOAI_MAX_TOKENS=N, KHOAI_CONTEXT_NODES=N, KHOAI_MIN_SCORE=FLOAT"
  echo "Optional: KHOAI_ARENA_MB=1..1920, KHOAI_REPEAT_PENALTY=FLOAT, KHOAI_STOP_REPEAT_LINES=1"
  echo "CWD context: KHOAI_CWD_CONTEXT=1 to enable, KHOAI_NO_CWD=1 to disable"
  exit 0
fi
if (( $# < 1 || $# > 2 )); then
  echo "Usage: scripts/query.sh QUERY [SYSTEM_PROMPT]" >&2
  exit 2
fi
query=$1
if [[ ${KHOAI_CWD_CONTEXT:-0} == 1 && ${KHOAI_NO_CWD:-0} != 1 ]]; then
  markers=()
  for marker in .git Cargo.toml package.json pyproject.toml go.mod CMakeLists.txt Dockerfile docker-compose.yml; do
    if [[ -e $marker ]]; then markers+=("$marker"); fi
  done
  files=none
  if (( ${#markers[@]} )); then
    files=$(IFS=,; echo "${markers[*]}")
  fi
  query="CWD: $(pwd -P) | Files: $files"$'\n'"$query"
fi
exec "$repo_root/build/khoai_query" "$model_path" "$vocab_path" "$graph_path" "$query" "${2-$system_prompt}"
