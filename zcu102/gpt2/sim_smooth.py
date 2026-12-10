"""채널별 스케일 이동(SmoothQuant 식)으로 텐서당 int8 의 한계를 넘을 수 있는지 시뮬레이션한다.

층 y = x W^T + b 를 수학적으로 같게 바꾼다.
  입력:  x' = x / s     (s 는 입력 채널별, 실행기가 양자화 전에 나눈다)
  가중치: W' = W * s / t (행은 출력 채널, 열은 입력 채널)
  출력:  y  = y' * t     (t 는 출력 채널별, 실행기가 역양자화 뒤에 곱한다)
  편향:  b' = b / t
VTA 는 x', W', y' 를 텐서당 int8(2의 거듭제곱 스케일)로 계산한다.

s_k = max|x_k|^a / max|W_:k|^(1-a)          (a = 입력 쪽 이동 비율)
t_n = (max|y'_n| / median_n max|y'_n|)^c    (c = 출력 채널 평탄화 비율, 0 이면 끔)

사용: python sim_smooth.py --out out
"""
import argparse, math
import numpy as np, torch
from transformers import GPT2LMHeadModel
from export_gpt2 import GPT2Nest
from make_layers import layers_of


def p2(r):
    return 2.0 ** math.ceil(math.log2(max(r, 1e-8) / 127.0))


def fq(t, s):
    return torch.clamp(torch.round(t / s), -128, 127) * s


def forward(m, Q, x):
    for i, blk in enumerate(m.blocks):
        S = x.shape[0]
        qkv = Q[f"l{i}_qkv"](blk.ln1(x)); q, k, v = qkv.split(768, -1)
        q = q.reshape(S, 12, 64).transpose(0, 1); k = k.reshape(S, 12, 64).permute(1, 2, 0)
        v = v.reshape(S, 12, 64).transpose(0, 1)
        o = (torch.softmax(q @ k / 8.0 + m.mask, -1) @ v).transpose(0, 1).reshape(S, 768)
        x = x + Q[f"l{i}_proj"](o)
        f = Q[f"l{i}_fc"](blk.ln2(x))
        f = 0.5 * f * (1 + torch.tanh(0.7978845608028654 * (f + 0.044715 * f ** 3)))
        x = x + Q[f"l{i}_fc2"](f)
    return Q["head"](m.ln_f(x[-1:]))[0, :50257]


class Rec(torch.nn.Module):  # 보정용: 입력/출력 채널별 최대 절댓값을 모은다
    def __init__(self, W, b):
        super().__init__(); self.W, self.b = W, b
        self.xa = torch.zeros(W.shape[1]); self.ya = torch.zeros(W.shape[0])

    def forward(self, x):
        y = x @ self.W.t() + self.b
        self.xa = torch.maximum(self.xa, x.abs().amax(0)); self.ya = torch.maximum(self.ya, y.abs().amax(0))
        return y


class QL(torch.nn.Module):
    def __init__(self, W, b, s, t, xr, yr, on, qw=True, qx=True, qy=True):
        super().__init__()
        self.s, self.t, self.on, self.qx, self.qy = s, t, on, qx, qy
        Wp = W * s[None, :] / t[:, None]
        self.W = fq(Wp, p2(Wp.abs().max().item())) if on and qw else Wp
        self.b = b / t; self.xs, self.ys = p2(xr), p2(yr)

    def forward(self, x):
        x = x / self.s
        if self.on and self.qx:
            x = fq(x, self.xs)
        y = x @ self.W.t() + self.b
        if self.on and self.qy:
            y = fq(y, self.ys)
        return y * self.t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out"); a = ap.parse_args()
    hf = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    m = GPT2Nest(hf, 32).eval(); tr = hf.transformer
    L = {n: (W.detach(), b.detach()) for n, W, b in layers_of(m)}
    cal = np.load(f"{a.out}/calib_ids.npy"); test = np.load(f"{a.out}/test_ids.npy")
    emb = lambda w: tr.wte.weight[w].detach() + tr.wpe.weight[:32].detach()
    with torch.no_grad():
        R = {n: Rec(*L[n]) for n in L}
        for w in cal:
            forward(m, R, emb(w))
        ref = [hf(torch.tensor([w])).logits[0, -1] for w in test]
    X = [emb(w) for w in test]

    def build(alpha, c, skip=(), d=0.0, **kw):
        Q = {}
        for n, (W, b) in L.items():
            xa, ya = R[n].xa.clamp(min=1e-5), R[n].ya.clamp(min=1e-5)
            wa = W.abs().amax(0).clamp(min=1e-5)
            s = (xa ** alpha / wa ** (1 - alpha)).clamp(min=1e-3) if alpha > 0 else torch.ones_like(xa)
            # 스케일 뒤 출력 채널 범위 추정: y' = y/t 이므로 ya 로 계산
            t = (ya / ya.median()).clamp(min=1.0) ** c if c > 0 else torch.ones_like(ya)
            if d > 0:  # 가중치 행 범위도 맞춘다: 큰 행은 t 를 키워 W' 행을 줄인다
                rw = (W * s[None, :]).abs().amax(1).clamp(min=1e-5)
                t = t ** (1 - d) * (rw / rw.median()) ** d
            Q[n] = QL(W, b, s, t, float((xa / s).max()), float((ya / t).max()), n not in skip, **kw)
        return Q

    def score(Q):
        same, err = 0, 0.0
        with torch.no_grad():
            for x, r in zip(X, ref):
                lg = forward(m, Q, x); same += int(lg.argmax() == r.argmax()); err = max(err, float((lg - r).abs().max()))
        return same, err

    best = None
    for alpha in (0.8, 0.85, 0.9):
        for d in (0.0, 0.3, 0.5):
            for sk in (("head",), ()):
                sc, e = score(build(alpha, 1.0, skip=sk, d=d))
                print(f"a={alpha:.2f} c=1.0 d={d:.1f} {'head float' if sk else '전부 int8 '}  top-1 {sc:2d}/20  최대오차 {e:7.2f}")

if __name__ == "__main__":
    main()
