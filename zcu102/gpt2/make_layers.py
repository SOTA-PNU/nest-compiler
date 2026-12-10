"""GPT-2 의 Linear 층을 VTA 용 1x1 Conv ONNX 로 하나씩 뽑고(R5), 보정 범위를 잰다.

층 하나 = ONNX 하나 = VTA 번들 하나. 블록마다 4개 + lm_head 1개 = 49개.
  qkv  768 -> 2304   (c_attn)
  proj 768 -> 768    (attn.c_proj)
  fc   768 -> 3072   (mlp.c_fc)
  fc2  3072 -> 768   (mlp.c_proj)
  head 768 -> 50272  (wte 전치, 16 배수로 0 패딩. 원래 50257)

ONNX 모양: x[S,K] -> Reshape[1,1,S,K] -> Transpose(NCHW) -> Conv1x1 -> Transpose(NHWC) -> Reshape[S,N]
Glow 가 앞뒤 Transpose 를 지우므로 VTA 에는 NHWC [1,1,S,K] 1x1 Conv 하나만 남는다.

보정: GPT-2 로 생성한 문장 창들을 PyTorch 로 흘려 층마다 입력·출력 min/max/히스토그램을 모은다.
결과: out/layers/<name>.onnx, out/layers/<name>.stats.npz, out/layers/list.txt

사용: python make_layers.py --seq 32 --out out --calib 64 [--only l0_fc]
"""
import argparse, os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from export_gpt2 import GPT2Nest

PAD_VOCAB = 50272


def layer_onnx(name, W, b, S):
    """W [N,K] (y = x W^T + b), b [N] -> 1x1 Conv ONNX."""
    N, K = W.shape
    p = name + "_"
    nodes = [
        helper.make_node("Reshape", ["x", p + "s4"], [p + "x4"], name=p + "reshape_in"),
        helper.make_node("Transpose", [p + "x4"], [p + "xn"], perm=[0, 3, 1, 2], name=p + "to_nchw"),
        helper.make_node("Conv", [p + "xn", p + "w", p + "b"], [p + "yn"], kernel_shape=[1, 1], name=p + "conv"),
        helper.make_node("Transpose", [p + "yn"], [p + "y4"], perm=[0, 2, 3, 1], name=p + "to_nhwc"),
        helper.make_node("Reshape", [p + "y4", p + "s2"], ["y"], name=p + "reshape_out"),
    ]
    inits = [
        numpy_helper.from_array(np.array([1, 1, S, K], np.int64), p + "s4"),
        numpy_helper.from_array(np.array([S, N], np.int64), p + "s2"),
        numpy_helper.from_array(W.reshape(N, K, 1, 1).astype(np.float32), p + "w"),
        numpy_helper.from_array(b.astype(np.float32), p + "b"),
    ]
    g = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [S, K])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [S, N])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 12)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    return m


def layers_of(m):
    out = []
    for i, b in enumerate(m.blocks):
        qkv_w = torch.cat([b.q.weight, b.k.weight, b.v.weight], 0)
        qkv_b = torch.cat([b.q.bias, b.k.bias, b.v.bias], 0)
        out += [(f"l{i}_qkv", qkv_w, qkv_b), (f"l{i}_proj", b.proj.weight, b.proj.bias),
                (f"l{i}_fc", b.fc.weight, b.fc.bias), (f"l{i}_fc2", b.fc2.weight, b.fc2.bias)]
    W = m.lm_head.weight
    Wp = torch.zeros(PAD_VOCAB, W.shape[1]); Wp[: W.shape[0]] = W
    out.append(("head", Wp, torch.zeros(PAD_VOCAB)))
    return out


def calib_windows(seq, n, tok, hf):
    """GPT-2 가 직접 만든 문장으로 보정 창을 만든다(재현 가능하게 시드 고정)."""
    torch.manual_seed(1234)
    prompts = ["The", "In the beginning", "Scientists have discovered", "My favorite food is",
               "The history of computers", "Once upon a time", "The president said", "Deep learning"]
    ids, k = [], 0
    while len(ids) < seq * n:
        x = tok(prompts[k % len(prompts)], return_tensors="pt")["input_ids"]; k += 1
        L = seq * (n // len(prompts) + 1)
        with torch.no_grad():
            g = hf.generate(x, do_sample=True, top_k=40, max_length=L, min_length=L,
                            pad_token_id=tok.eos_token_id)
        ids += g[0].tolist()
    return [ids[i * seq:(i + 1) * seq] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--out", default="out")
    ap.add_argument("--calib", type=int, default=64)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    d = os.path.join(a.out, "layers"); os.makedirs(d, exist_ok=True)

    hf = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    m = GPT2Nest(hf, a.seq).eval()
    L = layers_of(m)
    names = [n for n, _, _ in L if not a.only or n in a.only.split(",")]

    # 층마다 입력/출력을 훅으로 모은다.
    acts = {n: ([], []) for n in names}
    def hook(n, which):
        def f(mod, inp, out):  # 반환값이 None 이어야 출력이 바뀌지 않는다
            acts[n][which].append((inp[0] if which == 0 else out).detach().numpy())
        return f
    for i, b in enumerate(m.blocks):
        for kind, lin_in, lin_outs in (("qkv", b.q, (b.q, b.k, b.v)), ("proj", b.proj, (b.proj,)),
                                       ("fc", b.fc, (b.fc,)), ("fc2", b.fc2, (b.fc2,))):
            n = f"l{i}_{kind}"
            if n in acts:
                lin_in.register_forward_hook(hook(n, 0))
                for lo in lin_outs:
                    lo.register_forward_hook(hook(n, 1))
    if "head" in acts:
        m.lm_head.register_forward_hook(hook("head", 0)); m.lm_head.register_forward_hook(hook("head", 1))

    t = hf.transformer
    wins = calib_windows(a.seq, a.calib, tok, hf)
    with torch.no_grad():
        for ids in wins:
            m(t.wte.weight[ids] + t.wpe.weight[: a.seq])
    np.save(os.path.join(a.out, "calib_ids.npy"), np.array(wins))

    for n, W, b in L:
        if n not in names:
            continue
        onnx.save(layer_onnx(n, W.detach().numpy(), b.detach().numpy(), 1 if n == "head" else a.seq), os.path.join(d, n + ".onnx"))
        xi = np.concatenate([v.reshape(-1) for v in acts[n][0]])
        yo = np.concatenate([v.reshape(-1) for v in acts[n][1]])
        np.savez(os.path.join(d, n + ".stats.npz"), xmin=xi.min(), xmax=xi.max(), ymin=yo.min(), ymax=yo.max(),
                 xhist=np.histogram(xi, 10)[0], yhist=np.histogram(yo, 10)[0],
                 wmin=W.min().item(), wmax=W.max().item(), bmin=b.min().item(), bmax=b.max().item(),
                 xabs999=np.quantile(np.abs(xi), 0.999), yabs999=np.quantile(np.abs(yo), 0.999))
        print(f"{n:9s} x[{xi.min():8.2f},{xi.max():8.2f}] y[{yo.min():8.2f},{yo.max():8.2f}] "
              f"w[{W.min().item():.2f},{W.max().item():.2f}]")
    with open(os.path.join(d, "list.txt"), "w") as f:
        f.write("\n".join(names) + "\n")


if __name__ == "__main__":
    main()
