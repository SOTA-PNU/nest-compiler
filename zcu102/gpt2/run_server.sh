#!/bin/bash
# 서버(x86)에서 CPU 층 번들(float 또는 q8)로 실행기를 빌드·실행하고 HF 와 비교한다.
#   ./run_server.sh out/float     ./run_server.sh out/q8
set -euo pipefail
cd "$(dirname "$0")"
B=$1; IMG=${IMG:-onesai1/nest-compiler-sdk:1.0.0}; PY=${PY:-$HOME/gpt2/venv/bin/python}
INC=$(for d in $B/*/; do printf -- '-I%s ' "$d"; done); OBJ=$(ls $B/*/*.o | tr '\n' ' ')
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/w -w /w "$IMG" \
  bash -c "g++ -O3 -march=native -fopenmp -std=c++14 $INC out/glue/gpt2_run.cpp $OBJ -o $B/gpt2_run -lm"
rm -f out/inputs/*.logits
$B/gpt2_run $B out/glue out/inputs/x_*.bin | tail -1
"$PY" compare.py out/inputs 1e9
