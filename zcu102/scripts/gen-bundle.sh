#!/usr/bin/env bash
# 모델 기술서(models/*.conf)를 읽어 VTA 번들을 생성한다.
#
# PC(또는 SDK 컨테이너)에서 실행한다. model-compiler 와 image-classifier 가
# 필요하며, 둘 다 상류를 빌드해야 생긴다. 도커 이미지에는 들어 있지 않다.
#
#   scripts/gen-bundle.sh \
#     --conf models/resnet18.conf \
#     --tools ~/nestc-sota/build/glow/bin \
#     --upstream ~/nestc-sota \
#     --out /tmp/bundle-resnet18
#
# 산출물: <out>/ 에 <model>.cpp, <model>.h, <model>.weights.bin,
#         VTARuntime.h, Main.cpp, bundle.conf
set -euo pipefail

CONF=; TOOLS=; UPSTREAM=; OUT=
while [ $# -gt 0 ]; do
  case "$1" in
    --conf)     CONF=$2; shift 2 ;;
    --tools)    TOOLS=$2; shift 2 ;;
    --upstream) UPSTREAM=$2; shift 2 ;;
    --out)      OUT=$2; shift 2 ;;
    *) echo "모르는 인자: $1" >&2; exit 2 ;;
  esac
done
[ -n "$CONF" ] && [ -n "$TOOLS" ] && [ -n "$UPSTREAM" ] && [ -n "$OUT" ] || {
  sed -n '2,14p' "$0" >&2; exit 2; }

REPO=$(cd "$(dirname "$0")/.." && pwd)
UPSTREAM=$(cd "$UPSTREAM" && pwd)
TOOLS=$(cd "$TOOLS" && pwd)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)

# shellcheck disable=SC1090
. "$CONF"

: "${MODEL_NAME:?conf 에 MODEL_NAME 이 없다}"
: "${MODEL_ONNX:?conf 에 MODEL_ONNX 가 없다}"
: "${INPUT_NAME:?conf 에 INPUT_NAME 이 없다}"
: "${INPUT_SHAPE:?conf 에 INPUT_SHAPE 가 없다}"
: "${IMAGE_LAYOUT:=NCHW}"
: "${IMAGE_MODE:=0to1}"
: "${USE_IMAGENET_NORMALIZATION:=1}"
: "${CALIB_IMAGES:?conf 에 CALIB_IMAGES 가 없다}"
# MAIN_CPP 는 선택이다. 없으면 틀에서 생성한다(OUTPUT_NAME 필요).
: "${MAIN_CPP:=__template__}"

# upstream: / repo: / http(s): 접두사를 실제 경로로 바꾼다.
resolve() {
  case "$1" in
    upstream:*) echo "$UPSTREAM/${1#upstream:}" ;;
    repo:*)     echo "$REPO/${1#repo:}" ;;
    http://*|https://*)
      local dst="$OUT/$(basename "${1%%\?*}")"
      curl -fL "$1" -o "$dst" >&2
      echo "$dst" ;;
    *) echo "$1" ;;
  esac
}

ONNX=$(resolve "$MODEL_ONNX")
if [ "$MAIN_CPP" = "__template__" ]; then MAIN=__template__; else MAIN=$(resolve "$MAIN_CPP"); fi
IMG_GLOB=$(resolve "$CALIB_IMAGES")

[ -f "$ONNX" ] || { echo "ONNX 없음: $ONNX" >&2; exit 1; }
[ "$MAIN" = "__template__" ] || [ -f "$MAIN" ] || { echo "Main.cpp 없음: $MAIN" >&2; exit 1; }

# 글롭을 펼친다. 따옴표를 쓰면 안 되는 유일한 자리다.
# shellcheck disable=SC2206
IMAGES=( $IMG_GLOB )
[ ${#IMAGES[@]} -gt 0 ] || { echo "보정 이미지 없음: $IMG_GLOB" >&2; exit 1; }

MC="$TOOLS/model-compiler"
IC="$TOOLS/image-classifier"
for t in "$MC" "$IC"; do
  [ -x "$t" ] || { echo "실행 파일 없음: $t
컴파일러를 먼저 빌드해야 한다(서버 ~/nestc-sota/build)." >&2; exit 1; }
done

echo "== 모델 $MODEL_NAME"
echo "   ONNX   $ONNX"
echo "   이미지 ${#IMAGES[@]}장"
echo "   출력   $OUT"

# ── 1단계 보정 프로파일 ────────────────────────────────────────────────
# 레이어별 활성값 분포를 수집한다. VTAInterpreter 는 FPGA 없이
# VTA 동작을 흉내 내는 백엔드라 PC 에서 돌아간다.
OPTS=()
[ "$USE_IMAGENET_NORMALIZATION" = "1" ] && OPTS+=(-use-imagenet-normalization)
# CALIB_EXTRA 는 공백으로 나뉜 추가 옵션이다(-compute-softmax -topk=5 등).
# shellcheck disable=SC2206
[ -n "${CALIB_EXTRA:-}" ] && OPTS+=( ${CALIB_EXTRA} )

# ── ONNX 자르기 (이분 탐색용) ─────────────────────────────────────────
# conf 에 ONNX_CUT_AT 이 있으면 그 텐서에서 모델을 끊는다. 그 지점이 모델의
# 출력이 되므로, 같은 입력으로 인터프리터와 보드를 각각 끝까지 돌려 답을
# 비교하면 어디서부터 갈라지는지 알 수 있다.
if [ -n "${ONNX_CUT_AT:-}" ]; then
  CUT="$(cd "$(dirname "$0")/.." && pwd)/ci/cut_onnx.py"
  [ -f "$CUT" ] || { echo "cut_onnx.py 를 찾지 못했다: $CUT" >&2; exit 1; }
  echo "== 0단계 ONNX 자르기 ($ONNX_CUT_AT)"
  python3 "$CUT" "$ONNX" "$OUT/cut.onnx" "$INPUT_NAME" "$ONNX_CUT_AT"
  ONNX="$OUT/cut.onnx"
  # 잘린 모델의 출력은 4차원 특징맵이라 softmax/topk 가 맞지 않는다.
  OPTS=()
fi

echo "== 1단계 보정 프로파일"
"$IC" "${IMAGES[@]}" \
  -m="$ONNX" \
  -model-input-name="$INPUT_NAME" \
  -backend=VTAInterpreter \
  -image-layout="$IMAGE_LAYOUT" \
  -image-mode="$IMAGE_MODE" \
  "${OPTS[@]}" \
  -dump-profile="$OUT/calib.yaml" \
  -quantization-schema=symmetric_with_power2_scale

[ -s "$OUT/calib.yaml" ] || { echo "calib.yaml 이 비었다" >&2; exit 1; }
echo "   calib.yaml $(wc -l < "$OUT/calib.yaml") 줄"

# 자른 모델이면 양자화된 인터프리터로 한 번 더 돌려 기준값을 남긴다.
# 보드 결과와 이 값을 비교해 갈라지는 지점을 찾는다.
if [ -n "${ONNX_CUT_AT:-}" ]; then
  echo "== 1-b단계 인터프리터 기준값 (양자화)"
  for img in "${IMAGES[@]}"; do
    echo "   -- $(basename "$img") --"
    "$IC" "$img" \
      -m="$ONNX" \
      -model-input-name="$INPUT_NAME" \
      -backend=VTAInterpreter \
      -image-layout="$IMAGE_LAYOUT" \
      -image-mode="$IMAGE_MODE" \
      "${OPTS[@]}" \
      -load-profile="$OUT/calib.yaml" \
      -quantization-schema=symmetric_with_power2_scale 2>&1 | grep -E "Label-K1|Result" || true
  done
fi

# ── 2단계 번들 생성 ───────────────────────────────────────────────────
# 양자화 스케일이 이 시점에 코드로 박힌다. 실행 시점에 바꿀 수 없다.
echo "== 2단계 번들 생성"
"$MC" -g \
  -model="$ONNX" \
  -backend=VTA \
  -emit-bundle="$OUT" \
  -bundle-api=dynamic \
  -model-input="$INPUT_NAME,float,$INPUT_SHAPE" \
  -load-profile="$OUT/calib.yaml" \
  -quantization-schema=symmetric_with_power2_scale

NET=$(ls "$OUT"/*.cpp 2>/dev/null | grep -v '/Main\.cpp$' | head -1)
[ -n "$NET" ] || { echo "번들 소스를 찾지 못했다" >&2; exit 1; }
BASE=$(basename "$NET" .cpp)

# ── 2-b 단계 멀티 EVTA 번들 ───────────────────────────────────────────
# 비트스트림은 EVTA 코어 네 개(VTA_DEVICE_NUM=4)를 담고 있는데 번들 하나는
# 코어 하나에 묶인다. 네 코어를 쓰려면 같은 모델을 네 번 컴파일해 각각 다른
# 코어에 할당하고, 네 스레드가 동시에 각자 한 장씩 처리한다.
# 한 장의 지연시간은 그대로이고 처리량이 늘어나는 구조다.
#
#   -index-multi-evta  코어 비트마스크. 1=코어0, 2=코어1, 4=코어2, 8=코어3
#   -network-name      생성되는 파일·심볼의 접두사
#   -main-entry-name   진입 함수 이름
#
# 보정 프로파일은 1단계의 것을 그대로 쓴다. 같은 모델이므로 같은 스케일이다.
if [ "${MULTI_EVTA:-0}" = "1" ]; then
  CORES=${MULTI_CORES:-4}
  case "$CORES" in 1|2|3|4) ;; *) echo "MULTI_CORES 는 1..4" >&2; exit 2 ;; esac
  echo "== 2-b단계 멀티 EVTA 번들 (코어 $CORES개)"
  i=1
  for mask in 2 4 8; do
    [ "$i" -lt "$CORES" ] || break
    "$MC" -g \
      -model="$ONNX" \
      -backend=VTA \
      -emit-bundle="$OUT" \
      -bundle-api=dynamic \
      -model-input="$INPUT_NAME,float,$INPUT_SHAPE" \
      -load-profile="$OUT/calib.yaml" \
      -quantization-schema=symmetric_with_power2_scale \
      -index-multi-evta="$mask" \
      -network-name="${BASE}_${i}" \
      -main-entry-name="${BASE}_${i}"
    [ -f "$OUT/${BASE}_${i}.cpp" ] || { echo "코어 $i 번들 생성 실패" >&2; exit 1; }
    echo "   코어 $i  ${BASE}_${i}.cpp  (마스크 $mask)"
    i=$((i+1))
  done
fi

# INSTRUMENT_DEBUG=1 이면 생성된 번들 소스에 층별 덤프 호출을 끼워 넣는다.
# 상류의 -instrument-debug 는 LLVM 백엔드 전용이라 VTA 경로에서는 아무 명령도
# 삽입되지 않는다(2026-10-30 확인 — 파일이 하나도 생기지 않았다). 그래서
# 컴파일러 대신 생성된 C++ 소스를 후처리한다.
if [ "${INSTRUMENT_DEBUG:-0}" = "1" ]; then
  INJ="$(cd "$(dirname "$0")/.." && pwd)/ci/inject_layer_dump.py"
  [ -f "$INJ" ] || { echo "inject_layer_dump.py 를 찾지 못했다: $INJ" >&2; exit 1; }
  python3 "$INJ" "$OUT"
fi

# ── Main.cpp ──────────────────────────────────────────────────────────
# 상류는 번들마다 전용 main 을 두지만, 실제로 모델에 종속된 식별자는
# 접두사 하나에서 파생되는 여섯 군데뿐이다.
#   <접두사>.h  <접두사>_config  <접두사>()  <접두사>_load_module
#   <접두사>_destroy_module  "<접두사>.weights.bin"
# 나머지는 BundleConfig 와 symbolTable 로 실행 시점에 심볼을 찾는 범용 코드다.
# 그래서 ResNet-18 의 main 을 틀로 삼아 접두사만 바꾸면 다른 분류 모델에도 쓸 수 있다.
#
# 접두사에서 파생되지 않는 것이 하나 있다 — 출력 텐서 이름이다.
# conf 의 OUTPUT_NAME 으로 받는다.

if [ "$MAIN" != "__template__" ]; then
  # conf 가 전용 main 을 지정했다. 그대로 쓴다.
  cp "$MAIN" "$OUT/Main.cpp"
  echo "   main   $MAIN (그대로)"
else
  : "${OUTPUT_NAME:?전용 main 을 쓰지 않으려면 conf 에 OUTPUT_NAME 이 필요하다}"
  TMPL=$(resolve "${MAIN_TEMPLATE:-upstream:vta/bundles/Resnet18Test/mxnet_exported_resnet18BundleMain.cpp}")
  [ -f "$TMPL" ] || { echo "틀 main 없음: $TMPL" >&2; exit 1; }

  # 전처리는 두 곳에 있다. 보정할 때 image-classifier 가 쓰는 것과,
  # 보드에서 Main.cpp 가 직접 하는 것. 둘이 어긋나면 양자화 스케일과 실제
  # 입력이 맞지 않아 조용히 틀린 답이 나온다. 그래서 여기서 맞춰 준다.
  #
  # 틀(ResNet-18 용)은 0~255 범위에 정규화가 없고, 네트워크에 RGB 로 넣는다.
  # (PNG 를 읽을 때 BGR 로 담았다가 2 - z 로 다시 뒤집으므로 결과는 RGB.
  #  2026-11-04 까지 이 주석과 CHANNEL_ORDER 의 뜻이 거꾸로 적혀 있었다.)
  RANGE_MAX=255.0
  [ "$IMAGE_MODE" = "0to1" ] && RANGE_MAX=1.0

  MAIN_PY_BASE="$BASE" MAIN_PY_OUT="$OUTPUT_NAME" \
  MAIN_PY_RANGE="$RANGE_MAX" MAIN_PY_ORDER="${CHANNEL_ORDER:-RGB}" \
  MAIN_PY_NORM="$USE_IMAGENET_NORMALIZATION" \
  MAIN_PY_LAYOUT="$IMAGE_LAYOUT" MAIN_PY_INPUT="$INPUT_NAME" \
  MAIN_PY_EXPECT="${MULTI_EXPECT:-}" \
  python3 - "$TMPL" "$OUT/Main.cpp" <<'PYEOF'
import os, re, sys
src, dst = sys.argv[1], sys.argv[2]
base  = os.environ["MAIN_PY_BASE"]
out   = os.environ["MAIN_PY_OUT"]
rng   = os.environ["MAIN_PY_RANGE"]
order = os.environ["MAIN_PY_ORDER"]
norm  = os.environ["MAIN_PY_NORM"] == "1"

t = open(src, encoding="utf-8").read()
t = t.replace("mxnet_exported_resnet18", base)
t = t.replace("resnetv10_dense0_fwd__1", out)

# 입력 심볼. 틀은 ResNet-18 의 "data" 를 박아 두었다. 번들 심볼 표는 ONNX
# 입력 이름의 '/' 등을 '_' 로 바꾼 것이다(gpu_0/data_0 -> gpu_0_data_0).
# 이름이 틀리면 getMutableWeightVar 가 실패해 추론 전에 죽고, 죽으면서
# CMA 를 반납하지 않는다(2026-11-04 ResNet-50 첫 실행에서 98MB 샜다).
insym = re.sub(r"[^A-Za-z0-9_]", "_", os.environ["MAIN_PY_INPUT"])
t = re.sub(r'(initMutableWeightVars\([A-Za-z0-9_]+_config, )"data"\)', r'\1"%s")' % insym, t)

# 멀티 EVTA 틀은 기대 라벨 281 이 네 군데 박혀 있다. conf 값으로 바꾼다.
exp = os.environ.get("MAIN_PY_EXPECT", "")
if exp and "!= 281" in t:
    t = t.replace("!= 281", "!= " + exp)
    t = t.replace("should be 281", "should be " + exp)

# 1) 픽셀 범위
old = "std::pair<float, float> range = std::make_pair(0., 255.0);"
if old not in t:
    sys.exit("틀에서 range 를 찾지 못했다")
t = t.replace(old, "std::pair<float, float> range = std::make_pair(0., %s);" % rng)

# 2) 채널 순서 = 네트워크에 실제로 들어가는 순서. 틀은 RGB 를 넣는다.
#    BGR 이면 마지막 뒤집기(2 - z)를 없앤다. image-classifier 의 기본값이
#    BGR 이라 Caffe2 계열(ResNet-50)은 BGR 이어야 보정과 맞는다.
if order.upper() == "BGR":
    old = "resultT[getXYZW(resultDims, n, 2 - z, x, y)] ="
    if old not in t:
        sys.exit("틀에서 채널 변환을 찾지 못했다")
    t = t.replace(old, "resultT[getXYZW(resultDims, n, z, x, y)] =")

# 3) ImageNet 정규화. 틀에는 없으므로 넣는다.
if norm:
    anchor = '  printf("Loaded images size in bytes is: %lu\\n", resultSizeInBytes);'
    if anchor not in t:
        sys.exit("틀에서 정규화를 넣을 자리를 찾지 못했다")
    block = """  // ImageNet 정규화. 보정 단계의 -use-imagenet-normalization 과 맞춘다.
  {
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};
    for (unsigned nn = 0; nn < numImages; nn++)
      for (unsigned c = 0; c < 3; c++)
        for (unsigned y = 0; y < DEFAULT_HEIGHT; y++)
          for (unsigned x = 0; x < DEFAULT_WIDTH; x++) {
            float *p = &resultT[getXYZW(resultDims, nn, c, x, y)];
            *p = (*p - mean[c]) / stdv[c];
          }
  }
"""
    t = t.replace(anchor, block + anchor)

# 4) 입력 레이아웃. 틀은 NCHW 로 읽은 뒤 `#define NHWC 1` 로 NHWC 로 바꿔
#    넣는다(ResNet-18 은 입력이 NHWC). 입력이 NCHW 인 모델(ResNet-50 등)은
#    번들이 안에서 직접 전치하므로 main 이 바꾸면 이미지가 뒤섞인다.
if os.environ.get("MAIN_PY_LAYOUT", "NHWC").upper() == "NCHW":
    old = "#define NHWC 1"
    if old in t:
        t = t.replace(old, "#define NHWC 0")
    elif "transpose(inputT" in t:
        sys.exit("틀이 입력을 전치하는데 NHWC 정의를 찾지 못했다")

open(dst, "w", encoding="utf-8").write(t)
PYEOF

  echo "   main   틀에서 생성 (접두사 $BASE, 출력 $OUTPUT_NAME)"
  echo "          범위 0~$RANGE_MAX, 채널 ${CHANNEL_ORDER:-RGB}, 정규화 $USE_IMAGENET_NORMALIZATION, 레이아웃 $IMAGE_LAYOUT"
fi

# OUTPUT_NAME 을 잘못 적으면 추론은 되는데 결과를 못 읽는다.
# 번들이 내보내는 심볼 이름을 보여 주어 확인할 수 있게 한다.
# 멀티 모드에서 코어 수가 4 보다 적으면 틀의 스레드를 줄인다.
# 버퍼 초기화까지 지워야 한다 — 그것이 FPGA 연속 메모리를 잡는 자리다.
if [ "${MULTI_EVTA:-0}" = "1" ] && [ "${MULTI_CORES:-4}" != "4" ]; then
  RED="$(cd "$(dirname "$0")/.." && pwd)/ci/make_multi_main.py"
  [ -f "$RED" ] || { echo "make_multi_main.py 를 찾지 못했다: $RED" >&2; exit 1; }
  python3 "$RED" "$OUT/Main.cpp" "$OUT/Main.cpp.tmp" "${MULTI_CORES}"
  mv "$OUT/Main.cpp.tmp" "$OUT/Main.cpp"
fi

echo "== 번들이 내보내는 심볼 (OUTPUT_NAME 후보)"
grep -oE '"[A-Za-z0-9_]+__[0-9]+"' "$NET" | sort -u | head -20 || true

# 보드 쪽 스크립트가 읽을 요약본. conf 전체를 넘기지 않기 위함이다.
cat > "$OUT/bundle.conf" <<EOF
MODEL_NAME=$MODEL_NAME
EXPECT="${EXPECT:-}"
EOF

echo "== 완료"
ls -la "$OUT"

# weights.bin 이 없으면 번들 생성이 조용히 실패한 것이다.
ls "$OUT"/*.weights.bin >/dev/null 2>&1 || {
  echo "weights.bin 이 없다. 번들 생성이 실패했다." >&2; exit 1; }
