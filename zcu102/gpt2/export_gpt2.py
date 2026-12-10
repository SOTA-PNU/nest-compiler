"""GPT-2 small 을 NEST-C 용 ONNX 로 내보낸다 (docs/16-gpt2-plan.md 의 R1-R4).

- R1 opset 12, 길이 S 고정, KV 캐시 없음, 동적 축 없음
- R2 인과 마스크는 [S,S] 상수 덧셈
- R3 임베딩(wte[ids] + wpe)은 호스트에서 계산, 입력은 float [S,768]
- R4 Linear 는 2D Gemm, c_attn 은 q/k/v 셋으로 나눔
출력은 마지막 위치의 logits [1,50257] 하나 (생성에는 그것만 필요).

사용: python export_gpt2.py --seq 32 --out out/
"""
import argparse, math, os
import numpy as np
import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel

D, H, HD = 768, 12, 64


class Block(nn.Module):
    def __init__(self, hb):
        super().__init__()
        w = hb.attn.c_attn.weight.detach()  # [768, 2304], HF Conv1D 는 [in, out]
        b = hb.attn.c_attn.bias.detach()
        self.q = nn.Linear(D, D); self.k = nn.Linear(D, D); self.v = nn.Linear(D, D)
        for i, lin in enumerate((self.q, self.k, self.v)):
            lin.weight.data = w[:, i * D:(i + 1) * D].t().contiguous()
            lin.bias.data = b[i * D:(i + 1) * D].clone()
        self.proj = self._lin(hb.attn.c_proj)
        self.fc = self._lin(hb.mlp.c_fc)
        self.fc2 = self._lin(hb.mlp.c_proj)
        self.ln1, self.ln2 = hb.ln_1, hb.ln_2

    @staticmethod
    def _lin(conv1d):
        i, o = conv1d.weight.shape
        lin = nn.Linear(i, o)
        lin.weight.data = conv1d.weight.detach().t().contiguous()
        lin.bias.data = conv1d.bias.detach().clone()
        return lin

    def forward(self, x, mask):  # x [S,768], mask [S,S]
        S = x.shape[0]
        h = self.ln1(x)
        q = self.q(h).reshape(S, H, HD).transpose(0, 1)          # [12,S,64]
        k = self.k(h).reshape(S, H, HD).permute(1, 2, 0)         # [12,64,S]
        v = self.v(h).reshape(S, H, HD).transpose(0, 1)          # [12,S,64]
        a = torch.matmul(q, k) * (1.0 / math.sqrt(HD)) + mask    # [12,S,S]
        a = torch.softmax(a, dim=-1)
        o = torch.matmul(a, v).transpose(0, 1).reshape(S, D)     # [S,768]
        x = x + self.proj(o)
        h = self.fc(self.ln2(x))
        h = 0.5 * h * (1.0 + torch.tanh(0.7978845608028654 * (h + 0.044715 * h * h * h)))
        return x + self.fc2(h)


class GPT2Nest(nn.Module):
    def __init__(self, hf, seq):
        super().__init__()
        t = hf.transformer
        self.blocks = nn.ModuleList(Block(b) for b in t.h)
        self.ln_f = t.ln_f
        self.lm_head = nn.Linear(D, t.wte.weight.shape[0], bias=False)
        self.lm_head.weight.data = t.wte.weight.detach().clone()
        m = torch.triu(torch.full((seq, seq), -1e4), diagonal=1)
        self.register_buffer("mask", m)

    def forward(self, x):  # x [S,768] = wte[ids] + wpe[:S]
        for b in self.blocks:
            x = b(x, self.mask)
        x = self.ln_f(x[-1:, :])                                 # 마지막 위치만
        return self.lm_head(x)                                   # [1,50257]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)

    hf = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    hf.config.use_cache = False
    m = GPT2Nest(hf, a.seq).eval()

    t = hf.transformer
    np.save(os.path.join(a.out, "wte.npy"), t.wte.weight.detach().numpy())
    np.save(os.path.join(a.out, "wpe.npy"), t.wpe.weight.detach().numpy())

    ids = torch.randint(0, 50257, (1, a.seq))
    x = t.wte(ids)[0] + t.wpe.weight[: a.seq]
    with torch.no_grad():
        ref = hf(ids).logits[0, -1]
        got = m(x)[0]
    print(f"[torch] 재구성 vs HF  최대오차 {float((ref - got).abs().max()):.3e}  "
          f"top1 {int(ref.argmax())} / {int(got.argmax())}")

    path = os.path.join(a.out, f"gpt2_s{a.seq}.onnx")
    torch.onnx.export(m, (x,), path, opset_version=12, do_constant_folding=True,
                      input_names=["x"], output_names=["logits"], dynamo=False)
    print("[export]", path, os.path.getsize(path) // (1 << 20), "MB")


if __name__ == "__main__":
    main()
