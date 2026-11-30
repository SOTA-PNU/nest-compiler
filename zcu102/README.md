# ZCU102 보드 시험 (test-board)

`.github/workflows/build.yml` 의 `test-board` job 이 이 폴더를 쓴다. 커밋 하나를
연구실 서버에서 컴파일하고, ZCU102 보드의 VTA(FPGA NPU)에서 ResNet-18/50 을 실제로
돌려 정답·시간·처리량·CMA 를 잰다.

## 1. 기계 셋과 하는 일

```
 GitHub ◀── 러너가 먼저 접속해 일을 받아 감(HTTPS, 나가는 방향) ──┐
                                                                   │
 ┌──────────────── 연구실 공유기 192.168.1.1 (DHCP) ─────────────────┤
 │                                                                 │
 │  연구실 서버 sota-AIP  192.168.1.150 ──SSH 22──▶ ZCU102 보드  192.168.1.40
 │  러너·컴파일·번들 생성                         런타임 빌드·FPGA 추론
 │        ▲ USB 시리얼(보드 J83) /dev/ttyUSB0 ───────────┘
 └─────────────────────────────────────────────────────────────────┘
```

| 기계 | 주소 | 하는 일 | 하지 않는 일 |
|---|---|---|---|
| **연구실 서버** sota-AIP (Ubuntu 24.04, 24코어, 공용) | 192.168.1.150 | GitHub 러너, 컴파일러 증분 빌드, 번들 생성(도커), 보드에 SSH 로 지시, 보드 시리얼 콘솔 | — |
| **ZCU102 보드** (PYNQ 2.4 / Ubuntu 18.04, 커널 4.14, 사용자 `xilinx`) | 192.168.1.40 | vtalib 런타임 빌드, 번들 빌드, FPGA 추론 | 컴파일러 빌드. 러너도 못 올린다(glibc 2.27) |
| **개인 PC** | 교내망 | 코드 수정·푸시, 서버 접속 | CI 실행. 꺼져 있어도 CI 는 돈다 |

- 들어오는 포트를 열 필요가 없다. 러너가 GitHub 에 먼저 붙는다.
- GitHub 클라우드 러너는 교내망 안의 보드에 닿지 않는다. 그래서 self-hosted 다.
- 두 주소는 공유기 DHCP 가 준 값이다. 바뀌면 `build.yml` 의 `HostName` 을 고친다.
- 바깥에서 서버·보드로 들어오는 경로(포트포워딩)는 공개 저장소라 여기 적지 않는다.

### 서버에 준비된 것 (계정 `ehdgns`)

| 경로 / 이름 | 내용 |
|---|---|
| `~/actions-runner-nc` | 러너 `sota-aip-zcu102` → SOTA-PNU/nest-compiler (systemd 서비스) |
| `~/actions-runner-fork` | 러너 `sota-aip-fork` → udonghun/nest-compiler (systemd 서비스) |
| `~/nestc-sota` | 이 저장소의 클론 + `build/`. 커밋만 바꿔 증분 빌드한다(약 2분) |
| `leejaymin/nestc-ssh:latest` | 컴파일 도구가 든 도커 이미지(30 GB). 빌드와 번들 생성에 쓴다 |
| `~/.ssh/zcu102_key` | 보드 접속 키 |
| `/dev/ttyUSB0` | 보드 콘솔(ttyPS0, 115200, sudo 필요). `ttyUSB3~5` 도 보드 것, `ttyUSB1·2` 는 다른 보드(VCU118) 것 |
| `~/zcu102-console/` | 시리얼 도구 — `stopboot.py`(U-Boot 멈추기), `ser.py`(한 줄 보내고 받기), `rec.py`(기록) |

공용 서버다. 내 계정과 docker 밖은 건드리지 않는다.

### 보드에 준비된 것 (`/home/xilinx`)

| 경로 | 내용 |
|---|---|
| `nest-compiler-sota/` | 이 저장소의 클론. CI 는 `build_aarch64_multi`(4코어 회로용 런타임)만 짓는다. `build_aarch64`(단일 회로용)는 손으로 실험할 때만 |
| `bundles/nc-*` | 서버가 보낸 번들 |
| `board-*.sh`, `patch_*.py` | 실행마다 서버가 복사해 넣는다 |
| `/root/bitstream/vta4.bit` | **4코어 EVTA 비트스트림. 부팅 때 `rc.local` 이 올린다**(2026-11-30~). 원래 쓰던 단일 VTA 는 `vta.bit`, 원래 rc.local 은 `/etc/rc.local.single-20261130` |

- FPGA 는 연속 메모리 **CMA 256 MB** 를 `/dev/xlnk`(root 전용)로 쓴다.
- 부팅: SD `BOOT.BIN`(FSBL → ATF → PMUFW → U-Boot) → `image.ub` → 루트 `/dev/mmcblk0p2`.

## 2. 한 번 도는 순서

| 단계 | 어디서 | 하는 일 |
|---|---|---|
| 조건 | GitHub | `build` 가 실패하지 않았고, 포크에서 온 PR 이 아니다(남의 코드가 서버에서 돌지 않게) |
| ① checkout | 서버 | 이 저장소의 `zcu102/` 만 받는다 |
| ② 보드 접속 준비 | 서버 | job 전용 ssh 설정(`~/.ssh/config` 안 건드림), 보드 `CmaFree` 출력 |
| ③ 컴파일러 빌드 | 서버 `~/nestc-sota` | 그 커밋으로 checkout → `patch_tiling` → 도커에서 `ninja model-compiler image-classifier` |
| ④ 보드 런타임 빌드 | 보드 | 같은 커밋을 GitHub 에서 받음(DNS 늦으면 30초×5회 재시도) → vtalib 이 서버와 같은지 확인 → 보드 패치 3개 → `build_aarch64_multi` 에서 `make` |
| ⑤ 코어 1개 | 서버 → 보드 | 4코어 회로를 한 번 더 올림(이미 올라가 있음). 모델마다 번들 생성(도커) → scp → 보드 빌드·추론 |
| ⑥ multi-EVTA | 서버 → 보드 | 같은 회로. ResNet-18 4코어, ResNet-50 3코어 |
| ⑦ 요약 | GitHub | Actions 요약 표 + `logs/` 14일 보관. 하나라도 실패면 job 실패 |

판정: 고양이·개·얼룩말 세 장이 `281 / 207 / 340` 이면 통과(285 를 281 로 내는 것은
int8 양자화의 정상 혼동). 멀티코어는 정답 + 커널 oops 0건.

## 3. 이 폴더

| 경로 | 내용 |
|---|---|
| `models/*.conf` | 코어 1개 모델 기술서. 입력 모양, 전처리, 보정 이미지, 기대 정답 |
| `models-multi/*.conf` | 멀티 EVTA 기술서. CI 는 `resnet18-4core`, `resnet50-3core` 를 돌린다 |
| `scripts/gen-bundle.sh` | 기술서 → 번들(.cpp/.h/.bin + Main.cpp). 서버 도커 안에서 |
| `scripts/board-build-run.sh` | 보드: 번들 빌드 → CMA 관문 → 추론 → 정답 대조 |
| `scripts/board-multi-run.sh` | 보드: 멀티 EVTA 실행, 처리량·CMA·oops 판정 |
| `scripts/board-bitstream.sh` | 보드: `multi`(기본) / `single` 비트스트림 교체(VTA 사용 중이면 거부) |
| `scripts/board-setup-multi.sh` | 보드: `build_aarch64_multi` 를 처음 만들 때 |
| `ci/patch_*.py` | 매 실행 얹는 패치(멱등). 컴파일러 본체에 들어가면 여기서 뺀다 |
| `ci/make_multi_main.py` 등 | `gen-bundle.sh` 가 부르는 도우미 |

| 패치 | 어디 | 왜 |
|---|---|---|
| `patch_tiling.py` | 서버 | VTA 타일링: 폭은 나누지 않고 높이만 |
| `patch_transpose.py` | 보드 | aarch64 CPU 번들의 transpose 미구현 |
| `patch_relu_rescale.py` | 보드 | 독립 ReLU 재양자화의 int8 포화 |
| `patch_vta_max_xfer.py` | 보드 | 명령 큐 32→16 MB. 이것으로 4코어가 CMA 256 MB 에 들어간다 |

## 4. 두 저장소와 고치는 순서

| | SOTA-PNU/nest-compiler (공식) | udonghun/nest-compiler (포크) |
|---|---|---|
| 도는 때 | main 푸시, 같은 저장소 브랜치의 PR | 아무 브랜치 푸시, PR |
| `build` | 돈다 (러너 compute-nestc) | 건너뜀(러너 없음) |
| 새 푸시 때 이전 실행 | main 이 아니면 취소 | 취소 안 함 |

1. 포크에 브랜치를 푸시한다 → 포크 Actions 에서 보드 시험.
2. **성과가 있을 때만** 고친 커밋을 공식 main 위로 cherry-pick 해 공식 저장소에 브랜치로
   올리고 PR. 포크→공식 PR 은 공식 보드 CI 가 돌지 않으므로 쓰지 않는다.
3. 포크 전용 커밋 "Run test-board directly in the fork" 는 옮기지 않는다.

성과 = 정확도(세 장의 확신도)가 그대로이면서 장당 시간·처리량·CMA·정확도 중 하나가
±2% 밖으로 나아짐. 기준값(공식 `214c04b`, 2026-11-06):

| ResNet-18 | ResNet-50 | R18 4코어 | R50 3코어 | R50 4코어 |
|---|---|---|---|---|
| 91.5 ms (확신도 0.478113) | 418~420 ms | 24.00 img/s | 5.59 img/s | 6.71 img/s |

이 기준값의 코어 1개 수치는 단일 VTA 회로에서 쟀다. 2026-11-30 에 4코어 회로의 코어 0 으로
같은 번들을 돌려 같은 결과를 얻었으므로(확신도 동일, R18 91.3~91.6 ms, R50 420 ms)
회로를 4코어로 고정한 뒤에도 그대로 쓴다.

## 5. 운영에서 지킬 것

- **VTA 추론 중에 실행을 취소하지 않는다.** FPGA·xlnk 가 정리되지 않아 CMA 가 새고,
  재부팅 전까지 보드를 못 쓴다. ③④ 빌드 단계는 취소해도 안전하다.
- **공식과 포크가 동시에 돌면 부딪힌다.** 보드 순서(`zcu102-board`)는 저장소마다 따로이고
  서버·보드 트리도 같은 것을 쓴다. 한쪽이 도는 동안 다른 쪽에 푸시하지 않는다.
- **CMA**: `Check failed: fpga_buff_ != nullptr` 는 정확도 문제가 아니라 CMA 부족이다.
  비정상 종료 한 번에 64 MB 씩 샌다. 고치는 길은 재부팅뿐. 정상은 `CmaFree` 25만 kB 근처.
- **재부팅은 한 번만 보내고 기다린다.** 2026-11 현재 소프트 재부팅이 FSBL 직후에 멈추는
  일이 있다. 90초 안에 안 돌아오면 전원을 껐다 켠다.
- **부팅이 안 되면 서버의 시리얼 콘솔을 본다**(`/dev/ttyUSB0`). 2026-11-11 에는 SD 루트
  파일시스템이 깨져 커널이 루트를 못 올렸다. U-Boot 를 멈추고 읽기 전용·`init=/bin/sh`
  로 띄워 `e2fsck -fy /dev/mmcblk0p2` 로 고쳤다(부팅 인자는 저장하지 않음).
- 보드 CMA 부팅 인자는 바꾸지 않는다. 잘못 넣으면 SD 를 뽑아야 한다.
