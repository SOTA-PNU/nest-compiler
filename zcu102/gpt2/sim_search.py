"""R8 스케일 이동 값을 층마다 따로 고른다 (int8 정확도 개선).

층마다 보정 입력에서 int8 출력 오차(MSE)가 가장 작은 조합을 찾는다.
  a  입력 쪽 이동 비율        {0.5, 0.6, 0.7, 0.8, 0.9}
  d  가중치 행 맞춤 비율      {0, 0.25, 0.5, 0.75}
  g  입력 전체 배율 2^(j/4)   (2의 거듭제곱 스케일의 남는 칸을 채운다)
  h  출력 전체 배율 2^(j/4)
결과를 out/r8_params.npz 에 저장한다 (prep_vta.py --params 로 쓴다).

평가: 시험 20창(TEXT) + 보정에 쓰지 않은 생성 문장 100창, 다음 토큰 top-1 일치율.
사용: python sim_search.py --out out
"""
import argparse, itertools, math
import numpy as np, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from export_gpt2 import GPT2Nest
from make_layers import layers_of, calib_windows
from sim_smooth import forward, Rec, fq, p2

torch.set_num_threads(8)


class Cap(Rec):  # 보정 입력도 모은다
    def __init__(self, W, b):
        super().__init__(W, b); self.xs = []

    def forward(self, x):
        self.xs.append(x.detach()); return super().forward(x)


def make_st(W, xa, ya, a, d, c=1.0):
    wa = W.abs().amax(0).clamp(min=1e-5)
    s = (xa ** a / wa ** (1 - a)).clamp(min=1e-3)
    t = (ya / ya.median()).clamp(min=1.0) ** c
    rw = (W * s[None, :]).abs().amax(1).clamp(min=1e-5)
    return s, t ** (1 - d) * (rw / rw.median()) ** d


class QL(torch.nn.Module):
    def __init__(self, W, b, s, t, xr, yr, float_=False):
        super().__init__()
        self.s, self.t, self.f = s, t, float_
        Wp = W * s[None, :] / t[:, None]
        self.Wf, self.bf = W, b
        self.W = fq(Wp, p2(Wp.abs().max().item())); self.b = b / t
        self.xs, self.ys = p2(xr), p2(yr)

    def forward(self, x):
        if self.f:
            return x @ self.Wf.t() + self.bf
        y = fq(x / self.s, self.xs) @ self.W.t() + self.b
        return fq(y, self.ys) * self.t


def build_q(W, b, xa, ya, a, d, g, h):
    s, t = make_st(W, xa, ya, a, d)
    s, t = s * g, t * h
    return QL(W, b, s, t, float((xa / s).max()), float((ya / t).max())), s, t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out")
    ap.add_argument("--ncal", type=int, default=32); ap.add_argument("--nheld", type=int, default=100)
    a_ = ap.parse_args()
    hf = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    m = GPT2Nest(hf, 32).eval(); tr = hf.transformer
    L = {n: (W.detach(), b.detach()) for n, W, b in layers_of(m)}
    names = [n for n in L if n != "head"]
    emb = lambda w: tr.wte.weight[w].detach() + tr.wpe.weight[:32].detach()

    cal = np.load(f"{a_.out}/calib_ids.npy")
    C = {n: Cap(*L[n]) for n in L}
    with torch.no_grad():
        for w in cal[: a_.ncal]:
            forward(m, C, emb(w))
        torch.manual_seed(999)  # 보정과 다른 시드로 평가용 문장
        held = []
        while len(held) < a_.nheld:
            x = tok("The", return_tensors="pt")["input_ids"]
            g = hf.generate(x, do_sample=True, top_k=40, max_length=32 * 10, min_length=32 * 10,
                            pad_token_id=tok.eos_token_id)[0].tolist()
            held += [g[i * 32:(i + 1) * 32] for i in range(10)]
        held = held[: a_.nheld]
        test = list(np.load(f"{a_.out}/test_ids.npy")) + held
        ref = [hf(torch.tensor([list(w)])).logits[0, -1].argmax().item() for w in test]
    X = [emb(list(w)) for w in test]

    def score(Q):
        with torch.no_grad():
            hit = [int(forward(m, Q, x)[:50257].argmax().item() == r) for x, r in zip(X, ref)]
        return sum(hit[:20]), sum(hit[20:])

    F = {"head": QL(*L["head"], torch.ones(768), torch.ones(50272), 1, 1, float_=True)}
    grid_a, grid_d = (0.5, 0.6, 0.7, 0.8, 0.9), (0.0, 0.25, 0.5, 0.75)
    grid_g = [2 ** (j / 4) for j in range(-3, 1)]
    base, best, P = dict(F), dict(F), {}
    for n in names:
        W, b = L[n]; xa, ya = C[n].xa.clamp(min=1e-5), C[n].ya.clamp(min=1e-5)
        xin = torch.cat(C[n].xs)[::4]; yref = xin @ W.t() + b
        q0, _, _ = build_q(W, b, xa, ya, 0.8, 0.5, 1, 1); base[n] = q0
        cand = []
        for a, d in itertools.product(grid_a, grid_d):
            q, _, _ = build_q(W, b, xa, ya, a, d, 1, 1)
            with torch.no_grad():
                cand.append((float(((q(xin) - yref) ** 2).mean()), a, d))
        cand.sort(); _, a, d = cand[0]
        bm = None
        for g, h in itertools.product(grid_g, grid_g):
            q, s, t = build_q(W, b, xa, ya, a, d, g, h)
            with torch.no_grad():
                e = float(((q(xin) - yref) ** 2).mean())
            if bm is None or e < bm[0]:
                bm = (e, q, s, t, g, h)
        e, q, s, t, g, h = bm; best[n] = q
        with torch.no_grad():
            e0 = float(((q0(xin) - yref) ** 2).mean())
        P[n] = dict(a=a, d=d, g=g, h=h)
        print(f"{n:9s} a={a:.1f} d={d:.2f} g={g:.3f} h={h:.3f}  MSE {e0:.3e} -> {e:.3e} ({e0 / max(e, 1e-12):.1f}배)", flush=True)
    s0 = score(base); s1 = score(best)
    print(f"[기존 a=0.8 d=0.5]  시험 {s0[0]}/20  보류 {s0[1]}/{a_.nheld}")
    print(f"[층별 탐색]        시험 {s1[0]}/20  보류 {s1[1]}/{a_.nheld}")
    np.savez(f"{a_.out}/r8_params.npz", **{f"{n}_{k}": v for n, p in P.items() for k, v in p.items()})
    np.save(f"{a_.out}/held_ids.npy", np.array(held))


if __name__ == "__main__":
    main()
