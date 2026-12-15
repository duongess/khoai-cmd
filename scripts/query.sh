#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help ]]; then
  echo "Usage: scripts/query.sh QUERY [SYSTEM_PROMPT]"
  echo "Uses data/model/model.bin, data/model/vocab.bin, and data/graph.kgraph."
  exit 0
fi
if (( $# < 1 || $# > 2 )); then
  echo "Usage: scripts/query.sh QUERY [SYSTEM_PROMPT]" >&2
  exit 2
fi
exec "$repo_root/build/khoai_query" "$repo_root/data/model/model.bin" \
  "$repo_root/data/model/vocab.bin" "$repo_root/data/graph.kgraph" "$1" "${2:-}"
