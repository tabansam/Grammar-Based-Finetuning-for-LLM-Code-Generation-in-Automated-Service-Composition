#!/usr/bin/env bash
set -euo pipefail
SOCBENCH=$(realpath "${1:-../SOCBench}")
RUN=$(realpath "${2:-models/gemma4-code}")
cd "$(dirname "$0")/../../src/finetuning"
for benchmark in socbenchd restbench; do
  python benchmark.py --socbench "$SOCBENCH" --benchmark "$benchmark" --run "$RUN"
  python benchmark.py --socbench "$SOCBENCH" --benchmark "$benchmark" --run "$RUN" --instruct google/gemma-4-E4B-it
done
