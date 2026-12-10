#!/bin/bash
# 층 ONNX 48개를 번들로 컴파일한다. prep_vta.py 를 먼저 돌린다.
#   ./compile_layers.sh vta    out/vta    VTA int8 (보드용, 프로파일 해시는 오류 메시지에서 받음)
#   ./compile_layers.sh q8     out/q8     CPU int8 (서버에서 정확도 미리 보기, vta 의 프로파일 사용)
#   ./compile_layers.sh float  out/float  CPU float (실행기 논리 검증)
# 환경: UP=컴파일러 트리(기본 ~/nestc-sota), IMG=도커 이미지, JOBS=동시 실행 수
set -uo pipefail
MODE=$1; OUT=$2
cd "$(dirname "$0")"
UP=${UP:-$HOME/nestc-sota}; IMG=${IMG:-onesai1/nest-compiler-sdk:1.0.0}; JOBS=${JOBS:-6}
PY=${PY:-$HOME/gpt2/venv/bin/python}
mkdir -p "$OUT"

mc() {  # mc <층> <backend> <출력> [옵션...]
  local n=$1 b=$2 o=$3; shift 3
  local sh; sh=$("$PY" -c "import onnx;d=onnx.load('out/layers/$n.onnx').graph.input[0].type.tensor_type.shape.dim;print('[%d,%d]'%(d[0].dim_value,d[1].dim_value))")
  mkdir -p "$o"
  docker run --rm --user "$(id -u):$(id -g)" -v "$UP":/src:ro -v "$PWD":/work -w /work "$IMG" \
    /src/build/glow/bin/model-compiler -backend=$b -model=out/layers/$n.onnx -emit-bundle=$o \
    -network-name=$n -model-input=x,float,$sh -bundle-api=dynamic "$@" 2>&1
}

one() {
  local n=$1 o=$OUT/$1
  case $MODE in
    float) mc $n CPU $o >/dev/null || { echo "$n 실패"; return 1; } ;;
    q8)    mc $n CPU $o -load-profile=out/vta/$n/profile.yaml -quantization-schema=symmetric_with_power2_scale \
             -assert-all-nodes-quantized >/dev/null || { echo "$n 실패"; return 1; } ;;
    vta)
      local Q=(-load-profile=$o/profile.yaml -quantization-schema=symmetric_with_power2_scale -assert-all-nodes-quantized)
      mkdir -p $o
      "$PY" gen_profile.py out/layers/$n 0x0 $o/profile.yaml
      local h; h=$(mc $n VTA $o "${Q[@]}" | sed -n 's/.*Current graph hash: \(0x[0-9A-F]*\).*/\1/p' | head -1)
      [ -n "$h" ] || { echo "$n 해시 없음"; return 1; }
      "$PY" gen_profile.py out/layers/$n $h $o/profile.yaml
      mc $n VTA $o "${Q[@]}" >/dev/null || { echo "$n 실패"; return 1; }
      grep -q 'convolution_wo_tr(' $o/$n.cpp || { echo "$n VTA conv 아님"; return 1; } ;;
  esac
  rm -f $o/*.weights.txt
  echo "$n ok"
}
export -f mc one; export MODE OUT UP IMG PY
xargs -P "$JOBS" -I{} bash -c 'one {}' < out/layers/list.txt | grep -v ' ok$' || true
ok=0; for n in $(cat out/layers/list.txt); do [ -s $OUT/$n/$n.weights.bin ] && ok=$((ok+1)); done
echo "$MODE: $ok / $(wc -l < out/layers/list.txt) 층 완료"
[ "$ok" = "$(wc -l < out/layers/list.txt)" ]
