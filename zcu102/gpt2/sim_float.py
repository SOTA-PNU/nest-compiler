"""int8(R8) 에서 어떤 층을 float(ARM CPU)로 남기면 정확도가 가장 오르는지 찾는다.

평가: 시험 20창 + 보류 100창(held_ids.npy, 보정에 안 쓴 생성 문장) = 120창 다음 토큰 top-1 일치.
1) 층 하나씩만 float 로 했을 때의 이득을 잰다.
2) 이득 순서대로 k 개(1..8)를 float 로 했을 때를 잰다.
보드 시간 추정: float 층 하나당 S*K*N MAC 을 약 230 MMAC/s (보드 head 실측) 로 계산.

사용: python sim_float.py --out out
"""
import argparse
import numpy as np, torch
from transformers import GPT2LMHeadModel
from export_gpt2 import GPT2Nest
from make_layers import layers_of
from sim_smooth import forward, Rec
from sim_search import QL, make_st

torch.set_num_threads(12)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out"); a = ap.parse_args()
    hf = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    m = GPT2Nest(hf, 32).eval(); tr = hf.transformer
    L = {n: (W.detach(), b.detach()) for n, W, b in layers_of(m)}
    names = [n for n in L if n != "head"]
    emb = lambda w: tr.wte.weight[list(w)].detach() + tr.wpe.weight[:32].detach()
    R = {n: Rec(*L[n]) for n in L}
    with torch.no_grad():
        for w in np.load(f"{a.out}/calib_ids.npy"):
            forward(m, R, emb(w))
    test = list(np.load(f"{a.out}/test_ids.npy")) + list(np.load(f"{a.out}/held_ids.npy"))
    with torch.no_grad():
        ref = [hf(torch.tensor([list(w)])).logits[0, -1].argmax().item() for w in test]
    X = [emb(w) for w in test]

    Qi, Qf = {}, {}
    for n in names:
        W, b = L[n]; xa, ya = R[n].xa.clamp(min=1e-5), R[n].ya.clamp(min=1e-5)
        s, t = make_st(W, xa, ya, 0.8, 0.5)
        Qi[n] = QL(W, b, s, t, float((xa / s).max()), float((ya / t).max()))
        Qf[n] = QL(W, b, s, t, 1, 1, float_=True)
    head = QL(*L["head"], torch.ones(768), torch.ones(50272), 1, 1, float_=True)

    def score(fl):
        Q = {n: (Qf[n] if n in fl else Qi[n]) for n in names}; Q["head"] = head
        with torch.no_grad():
            hit = [int(forward(m, Q, x)[:50257].argmax().item() == r) for x, r in zip(X, ref)]
        return sum(hit[:20]), sum(hit[20:])

    def cost(fl):  # 보드 추가 시간(ms) 추정
        return sum(32 * L[n][0].shape[0] * L[n][0].shape[1] for n in fl) / 230e6 * 1e3

    b0 = score(set())
    print(f"전부 int8: 시험 {b0[0]}/20 보류 {b0[1]}/100", flush=True)
    gain = []
    for n in names:
        s = score({n}); gain.append((s[0] + s[1] - b0[0] - b0[1], n, s))
    gain.sort(reverse=True)
    print("층 하나만 float 일 때 이득 상위:", ", ".join(f"{n}(+{g})" for g, n, _ in gain[:12]), flush=True)
    order = [n for g, n, _ in gain]
    for k in range(1, 9):
        fl = set(order[:k]); s = score(fl)
        print(f"float {k}개 {sorted(fl)}: 시험 {s[0]}/20 보류 {s[1]}/100  보드 +{cost(fl):.0f} ms", flush=True)
    for grp in (("fc2",), ("fc2", "proj")):
        fl = {n for n in names if n.split("_")[1] in grp}; s = score(fl)
        print(f"{'+'.join(grp)} 전부 float ({len(fl)}개): 시험 {s[0]}/20 보류 {s[1]}/100  보드 +{cost(fl):.0f} ms", flush=True)
    fl = set(names); s = score(fl)
    print(f"전부 float: 시험 {s[0]}/20 보류 {s[1]}/100", flush=True)


if __name__ == "__main__":
    main()
