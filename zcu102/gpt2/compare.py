"""번들 출력(x_*.bin.logits)과 HF 기준(ref_*.npy) 비교.
창 이름이 t 로 시작하면 고정 문장 시험, h 로 시작하면 보류(보정에 안 쓴 생성 문장).
사용: compare.py <폴더> [허용오차]"""
import glob, os, sys
import numpy as np

d = sys.argv[1]; tol = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
res = {}
for f in sorted(glob.glob(f"{d}/x_*.bin.logits")):
    name = os.path.basename(f)[2:-len(".bin.logits")]
    ref = f"{d}/ref_{name}.npy"
    if not os.path.exists(ref):
        continue
    got = np.fromfile(f, np.float32); r = np.load(ref)
    res[name] = (float(np.abs(got - r).max()), int(got.argmax() == r.argmax()))
n = len(res); same = sum(v[1] for v in res.values()); worst = max([v[0] for v in res.values()] or [0])
parts = []
for p, label in (("t", "시험"), ("h", "보류")):
    sub = [v[1] for k, v in res.items() if k.startswith(p)]
    if sub:
        parts.append(f"{label} {sum(sub)}/{len(sub)}")
print(f"[결과] {n}개, 최대오차 {worst:.3e}, top-1 일치 {same}/{n} ({', '.join(parts)})",
      "PASS" if n and same == n and worst <= tol else "FAIL")
