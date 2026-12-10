# GPT-2 small on ZCU102 VTA

GPT-2 small(124M)을 NEST-C 로 컴파일해 ZCU102 보드 VTA 에서 돌리는 실험이다.
`.github/workflows/gpt2-board.yml` 이 udonghun fork 의 `nest-gpt2` 브랜치에서 돌린다.

**전체 정리(결과, 사양, 변형 규칙, 단계별 수치, 남은 문제)는 [REPORT.md](REPORT.md) 에 있다.**

## 구조

- **VTA int8 (번들 48개)**: Linear 층. 블록마다 qkv 768→2304, proj 768→768, fc 768→3072, fc2 3072→768. 각 층을 1x1 Conv ONNX 로 바꿔 층마다 번들 하나로 만든다.
- **ARM float (실행기 `gpt2_run`)**: LayerNorm, 어텐션(softmax, 인과 마스크), GELU, 잔차 덧셈, lm_head.
  - lm_head 는 wte 이고 마지막 위치 하나만 계산한다.
  - 임베딩 `wte[ids] + wpe` 는 호스트가 미리 계산해 입력 `x[32,768]` 으로 넣는다.

VTA 번들들은 전역 명령 큐 `vtaCmdH` 하나를 같이 쓴다. 그래서 한 프로세스에 48개를 함께 올릴 수 있다.

## 변형 규칙

| 규칙 | 내용 |
|---|---|
| R1 | opset 12, 길이 32 고정, KV 캐시 없음, eager 어텐션 |
| R2 | 인과 마스크를 상수로 바꾼다 (실행기 안에서 처리) |
| R3 | 임베딩은 호스트에서 계산한다. Gather 와 int64 입력이 사라진다 |
| R4 | c_attn 을 q, k, v 로 나눠 2D Linear 로 만든다. 번들에서는 qkv 하나로 다시 합친다 |
| R5 | Linear 를 1x1 Conv 로 바꾼다 (`[1,1,S,K]` NHWC). VTA 는 Conv 만 하드웨어로 돌린다 |
| R8 | 채널별 스케일 이동. 텐서당 2의 거듭제곱 int8 의 한계를 넘기 위한 것이다 (아래) |

**R8 식.** `x' = x/s`, `W' = W·s/t`, `b' = b/t`, `y = y'·t` 이다.

- `s_k = max|x_k|^0.8 / max|W_:k|^0.2`
- `t` 는 출력 채널 범위와 가중치 행 범위를 반씩 맞춘다.

나누기와 곱하기는 실행기가 양자화 앞뒤에서 한다. 이 규칙이 없으면 int8 정확도가 0/20 이다(서버 CPU int8 실측). 적용하면 17/20 이다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `prep_vta.py` | 보정(GPT-2 가 생성한 문장 64창), R8, 층 ONNX, 실행기 파라미터, 시험 입력 |
| `gen_profile.py` | PyTorch 통계로 Glow 양자화 프로파일 YAML 을 직접 쓴다 (해시는 컴파일 오류 메시지에서 받는다) |
| `compile_layers.sh` | 층 48개를 `vta`, `q8`(CPU int8), `float` 번들로 만든다 |
| `gen_glue.py` | 실행기 소스 `gpt2_run.cpp` 를 생성한다 |
| `run_server.sh` | 서버에서 CPU 번들로 실행기를 검증한다 |
| `board-gpt2.sh` | 보드에서 빌드·실행하고, CMA 와 커널 oops 를 확인한다 |
| `compare.py` | HF fp32 와 비교한다 |
| `export_gpt2.py`, `check_onnx.py` | 전체 모델 ONNX 를 만들고 검증한다 (CPU 단일 번들 시험용) |
| `sim_smooth.py` | int8 양자화 시뮬레이션 |

## float 로 남기는 층 (R9)

int8 로 두었을 때 정확도를 가장 많이 떨어뜨리는 층 2개(`l4_fc`, `l7_fc2`)는 VTA 대신 ARM float 로 계산한다.
`sim_float.py` 의 시뮬레이션으로 골랐다. workflow 의 `FLOAT_LAYERS` 로 바꿀 수 있다.

| 구성 (시뮬레이션, 120창) | top-1 |
|---|---|
| 전부 int8 | 108/120 |
| `l4_fc`, `l7_fc2` 만 float | 113/120 |
| float 층을 12~24개로 늘림 | 110~113/120 (늘려도 좋아지지 않음) |

## 문장 이어 쓰기 (보드)

`gpt2_chat.py` 는 GPT-2 BPE 토크나이저를 표준 라이브러리만으로 구현한 것이다(보드는 Python 3.6).
`check_gen.py` 로 서버에서 HF 토크나이저와 같은지 확인했다(7/7). 실행기는 `--gen` 모드로 토큰을 하나씩 만든다.
창은 최근 32토큰이다.

```sh
# 보드에서 (workflow 가 ~/gpt2-vta 에 빌드해 둔 뒤, CI 가 돌지 않을 때만)
cd ~/gpt2-vta
sudo python3 gpt2_chat.py "The meaning of life is" -n 30            # top-k 40, temp 0.8
sudo python3 gpt2_chat.py "The meaning of life is" -n 30 --greedy
sudo python3 gpt2_chat.py                                            # 대화형
```

생성 중에는 Ctrl+C 를 누르지 않는다.

## 지금까지의 결과 (2026-12-11, 서버)

| 구성 | top-1 (20창) | 창당 시간 (x86) |
|---|---|---|
| 전체 모델 CPU 단일 번들 (float) | 20/20 | 3.75 s |
| 같은 번들을 보드 aarch64 에서 | 2/2 | 170 s |
| 층 번들 + 실행기, CPU float | 20/20 | 87 ms |
| 층 번들 + 실행기, CPU int8, R8 | 17/20 | 148 ms |
| 같은 구성, 보드 VTA (run 48601954616) | 15/20 | 0.99 s (CPU 단일 번들 170 s) |
| float 층 2개, 서버 CPU int8 (120창) | 110/120 | 137 ms |
| float 층 2개, 서버 CPU float (120창) | 120/120 | - |
| 서버 CPU float, `--gen` greedy 40토큰 | HF 와 40/40 같음 | 77 ms/토큰 |
| float 층 2개, **보드 VTA** (120창) | 102/120 | 0.81 s, 생성 0.80 s/토큰 |
