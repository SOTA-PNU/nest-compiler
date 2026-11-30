#!/usr/bin/env bash
# 멀티 EVTA 번들을 보드에서 빌드하고 돌려 처리량을 잰다.
#
# gen-bundle.sh 를 MULTI_EVTA=1 로 돌려 만든 디렉터리를 받는다.
# 그 안에는 번들이 네 벌 들어 있다 — <base>.cpp 와 <base>_1..3.cpp.
# 각각 EVTA 코어 0~3 에 묶여 있고, Main.cpp 가 네 스레드로 동시에 돌린다.
#
#   scripts/board-multi-run.sh \
#     --bundle ~/bundles/resnet18-multi \
#     --src ~/nest-compiler-sota \
#     --build ~/nest-compiler-sota/build_aarch64
#
# 단일 코어와 비교하려면 같은 모델을 board-build-run.sh 로도 돌려
# 한 장당 시간을 재 두면 된다.
set -euo pipefail

BUNDLE=; SRC=; BUILD=
while [ $# -gt 0 ]; do
  case "$1" in
    --bundle) BUNDLE=$2; shift 2 ;;
    --src)    SRC=$2;    shift 2 ;;
    --build)  BUILD=$2;  shift 2 ;;
    *) echo "모르는 인자: $1" >&2; exit 2 ;;
  esac
done
[ -n "$BUNDLE" ] && [ -n "$SRC" ] && [ -n "$BUILD" ] || { sed -n '2,13p' "$0" >&2; exit 2; }

BUNDLE=$(cd "$BUNDLE" && pwd)
SRC=$(cd "$SRC" && pwd)
BUILD=$(cd "$BUILD" && pwd)

# shellcheck disable=SC1091
. "$BUNDLE/bundle.conf"
: "${MODEL_NAME:?bundle.conf 에 MODEL_NAME 이 없다}"

NETS=()
while IFS= read -r f; do NETS+=("$f"); done < <(ls "$BUNDLE"/*.cpp | grep -v '/Main\.cpp$' | sort)
CORES=${#NETS[@]}
[ "$CORES" -ge 1 ] && [ "$CORES" -le 4 ] || {
  echo "번들 소스가 1~4개가 아니다 ($CORES개). MULTI_EVTA=1 로 생성했는지 확인한다." >&2
  printf '   %s\n' "${NETS[@]}" >&2
  exit 1; }
echo "== 멀티 EVTA 번들 $MODEL_NAME  (코어 $CORES개)"
for n in "${NETS[@]}"; do echo "   $(basename "$n")"; done

findone() {
  local f
  f=$(find "$BUILD" -name "$1" -type f 2>/dev/null | head -1)
  [ -n "$f" ] || { echo "찾지 못함: $1 (아래에서) $BUILD" >&2; return 1; }
  echo "$f"
}
LIB_BUNDLE=$(findone libVTABundle.a)
LIB_RT=$(findone libvta_runtime.a)

ACL=()
for l in libarm_compute-static.a libarm_compute_core-static.a libarm_compute_graph-static.a; do
  p=$(find "$SRC" "$BUILD" -name "$l" -type f 2>/dev/null | head -1) || true
  [ -n "${p:-}" ] && ACL+=("$p")
done

V=$SRC/vta/vtalib
INC=(
  -I"$BUNDLE"
  -I"$V/include"
  -I"$V/include/zcu102"
  -I"$V/include/zcu102/vta"
  -I"$V/include/Bundle"
  -I"$SRC/vta/3rdparty/dlpack/include"
  -I"$SRC/vta/3rdparty/dmlc-core/include"
)
CXXFLAGS=(-Wall -Wno-psabi -O3 -DNDEBUG -march=native -std=c++14)


# ── CMA 여유 확인 ─────────────────────────────────────────────────────
# FPGA 는 연속 물리 메모리(CMA)를 쓴다. 추론이 비정상 종료되면 드라이버가
# 반납하지 못하고 남는데, 그 상태로 실행하면 스택 트레이스만 남고 원인이
# 보이지 않는다. 먼저 재고 모자라면 분명하게 멈춘다.
cma_free_kb() {
  grep -i '^CmaFree' /proc/meminfo 2>/dev/null | awk '{print $2}' | head -1
}
require_cma() {  # $1 = 필요한 kB, $2 = 설명
  local need=$1 what=$2 free
  free=$(cma_free_kb)
  if [ -z "$free" ]; then
    echo "   (경고) CmaFree 를 읽지 못했다. 그냥 진행한다."
    return 0
  fi
  echo "   CMA 여유 ${free} kB (필요 추정 ${need} kB, $what)"
  if [ "$free" -lt "$need" ]; then
    echo ""
    echo "== 중단  CMA 가 모자란다"
    echo "   추론이 비정상 종료되면 FPGA 메모리가 반납되지 않는다."
    echo "   GitHub Actions 의 board-recover 워크플로를 reboot 로 돌린 뒤 다시 시도한다."
    exit 1
  fi
}

# 코어마다 얼마나 쓰는지는 2026-11-02 에 실행 중 CmaFree 를 재서 알아냈다.
# 77,616 kB 였는데 그중 번들이 요구하는 것은 12.6MB(가중치 12,003,168 +
# 활성 606,112)뿐이었다. 나머지 64MB 는 VTA 컨텍스트마다 잡히는 명령 큐
# 둘이다(VTA_MAX_XFER 32MB x 2). ci/patch_vta_max_xfer.py 가 그것을 16MB
# 로 낮추므로 코어당 32 + 12.6 = 44.6MB 가 된다. 여유를 조금 두어 50MB.
#
#   패치 전  코어당 76.6MB  x4 = 306MB  CMA 256MB 에 안 들어감
#   패치 후  코어당 44.6MB  x4 = 178MB  들어감
#
# 모자라면 아예 시작하지 않는다 — 중간에 죽으면 CMA 가 새어 다음 실행까지
# 막힌다(2026-10-30 에 겪었다).
#
# 2026-11-04: 고정 50MB 는 ResNet-50(가중치 25.6MB)에 맞지 않는다. 코어당
# 명령 큐 32MB + 그 번들의 가중치로 계산한다. ResNet-50 4코어는 실측 최저
# 여유가 2.8MB 였다 — 이 계산(약 231MB)보다 적게 남아 있으면 시작하지 않는다.
#   ResNet-18  4 x (32768 + 11722) + 4000 = 182 MB
#   ResNet-50  4 x (32768 + 25013) + 4000 = 235 MB
W_KB=$(( $(stat -c %s "$(ls "$BUNDLE"/*.weights.bin | head -1)") / 1024 ))
require_cma $(( CORES * (32768 + W_KB) + 4000 )) "코어 ${CORES}개, 가중치 ${W_KB} kB"

echo "== 컴파일 (번들 네 벌이라 단일보다 오래 걸린다)"
cd "$BUNDLE"
OBJS=()
c++ "${CXXFLAGS[@]}" "${INC[@]}" -c Main.cpp -o main.o
OBJS+=(main.o)
k=0
for n in "${NETS[@]}"; do
  c++ "${CXXFLAGS[@]}" "${INC[@]}" -c "$n" -o "net$k.o"
  OBJS+=("net$k.o")
  k=$((k+1))
done

echo "== 링크"
c++ "${CXXFLAGS[@]}" "${OBJS[@]}" -o "${MODEL_NAME}_multi" \
  "$LIB_BUNDLE" -lpng "$LIB_RT" \
  "${ACL[@]}" \
  /usr/lib/llvm-8.0/lib/libLLVMSupport.a -lz -lrt -ldl -ltinfo -lm \
  /usr/lib/llvm-8.0/lib/libLLVMDemangle.a -lpthread -lglog \
  -lgflags -lpthread -lgomp -lcma

echo "== 실행 (네 코어 동시)"
# 네 스레드가 합쳐 100장을 처리할 때까지 돌고 전체 벽시계 시간을 찍는다.
# 중단하면 FPGA 가 정리되지 않으니 끝까지 둔다.
IMGDIR=$SRC/glow/tests/images/imagenet
IMG=${MULTI_IMAGE:-cat_285}
[ -f "$IMGDIR/$IMG.png" ] || { echo "이미지 없음 $IMGDIR/$IMG.png" >&2; exit 1; }

# FPGA 는 연속 물리 메모리(CMA)를 쓴다. 코어마다 가중치·활성 버퍼를 따로
# 잡으므로 네 배가 필요하다. 모자라면 dat_queue.h 의
# "Check failed: fpga_buff_ != nullptr" 로 죽는다. 먼저 재 둔다.
CMA_START=$(cma_free_kb)
echo "-- CMA 현황 --"
grep -i cma /proc/meminfo || echo "(meminfo 에 CMA 항목 없음)"
[ -r /sys/class/xlnk/xlnk/xlnk_bufpool_size ] && cat /sys/class/xlnk/xlnk/xlnk_bufpool_size || true
echo "-- 번들당 요구량 --"
for h in "$BUNDLE"/*.h; do
  case "$(basename "$h")" in VTARuntime.h) continue ;; esac
  printf '   %-40s ' "$(basename "$h")"
  grep -h "Total data size" "$h" | head -1 | tr -d '\n'
  echo
done
ls -l "$BUNDLE"/*.weights.bin | awk '{printf "   %-40s %s bytes\n", $NF, $5}'

# 실행 중 CMA 를 샘플링한다. 코어당 실제 소요를 알아야 4코어가 들어가는지
# 계산할 수 있다. 가드의 60MB/코어 는 어림값이다.
( for i in $(seq 1 40); do
    grep -i '^CmaFree' /proc/meminfo | awk '{print $2}'
    sleep 3
  done ) > /tmp/cma_samples.txt 2>/dev/null &
SAMPLER=$!

# 커널 oops 수를 실행 전후로 센다. 2026-11-03 에 코어 1~3 스레드가 매번
# SError(버스 오류)로 죽었는데, 네 스레드가 공유 카운터로 100회를 나눠
# 가지므로 살아남은 코어 0 하나가 전부 처리해 "전부 통과" 로 찍혔다.
# 시간 줄과 오답 0건만으로는 이 착시를 못 잡는다.
oops_count() { sudo dmesg | grep -c 'Internal error: Oops' || true; }
OOPS_BEFORE=$(oops_count)

# 스레드가 죽으면 프로세스가 남은 스레드를 기다리며 영원히 매달린다.
# 정상이면 10초 안에 끝나므로 5분에서 끊는다. 끊으면 CMA 가 반납되지
# 않지만, 그 상태의 보드는 어차피 재부팅해야 한다.
out=$(sudo -E env PATH="$PATH" timeout -s KILL 300 "./${MODEL_NAME}_multi" "$IMGDIR/$IMG.png" 2>&1 || true)

kill "$SAMPLER" 2>/dev/null || true
OOPS_AFTER=$(oops_count)
if [ -s /tmp/cma_samples.txt ]; then
  CMA_MIN=$(sort -n /tmp/cma_samples.txt | head -1)
  CMA_BEFORE=$(cma_free_kb)
  echo "-- CMA 실측 --"
  echo "   실행 중 최저 여유 ${CMA_MIN} kB"
  USED=$(( ${CMA_START:-0} - CMA_MIN ))
  [ "$USED" -gt 0 ] && echo "   사용량 ${USED} kB  (코어당 약 $(( USED / CORES )) kB)"
  rm -f /tmp/cma_samples.txt
fi
echo "$out" | tail -8

total=$(echo "$out" | sed -n 's/^Inference time: *//p' | tail -1 | tr -d 'ms')
wrong=$(echo "$out" | grep -c "should be" || true)

if [ "$OOPS_AFTER" -gt "$OOPS_BEFORE" ]; then
  echo "== 실패  실행 중 커널 oops $(( OOPS_AFTER - OOPS_BEFORE ))건 (SError 면 코어 접근 실패)"
  sudo dmesg | grep -E 'SError|Comm:' | tail -8
  echo "   보드를 재부팅해야 한다. CMA 와 VTA 상태가 정리되지 않는다."
  exit 1
fi
if [ -z "$total" ]; then
  echo "== 실패  시간 줄을 찾지 못했다"
  exit 1
fi
if [ "$wrong" != "0" ]; then
  echo "== 실패  틀린 추론 $wrong 건"
  exit 1
fi

# 상류 틀은 네 스레드가 공유 카운터로 100 회를 나눠 처리한다.
N=${MULTI_ITERS:-100}
per=$(awk -v t="$total" -v n="$N" 'BEGIN{printf "%.1f", t/n}')
tput=$(awk -v t="$total" -v n="$N" 'BEGIN{printf "%.2f", n*1000/t}')
echo "== 전부 통과"
echo "   총 ${total}ms / ${N}장"
echo "   장당 ${per}ms (벽시계 기준)"
echo "   처리량 ${tput} img/s"
