#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
run_tests=false
if [[ ${1:-} == --help ]]; then
  echo "Usage: scripts/build.sh [--test]"
  echo "Builds build/libkhoaillm.so and build/khoai_query in Release mode."
  exit 0
fi
if (( $# )); then
  if [[ $1 == --test && $# == 1 ]]; then
    run_tests=true
  else
    echo "Unknown argument (try --help)" >&2
    exit 2
  fi
fi
cmake -S "$repo_root" -B "$repo_root/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$repo_root/build" --target khoaillm khoai_query -j "${KHOAI_BUILD_JOBS:-2}"
if [[ $run_tests == true ]]; then
  cmake --build "$repo_root/build" -j "${KHOAI_BUILD_JOBS:-2}"
  ctest --test-dir "$repo_root/build" --output-on-failure
fi
