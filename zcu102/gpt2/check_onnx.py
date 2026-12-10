"""내보낸 GPT-2 ONNX 를 onnxsim 으로 접고, 연산 목록을 찍고, HF PyTorch 와 비교한다.

판정: 실제 문장에서 자른 길이 S 창 N 개에 대해
  - 마지막 위치 logits 최대 오차 <= 1e-3
  - 다음 토큰 top-1 이 HF 와 전부 같음
사용: python check_onnx.py --seq 32 --out out/ --n 20
"""
import argparse, collections, os
import numpy as np
import onnx, onnxruntime as ort, torch
from onnxsim import simplify
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

TEXT = (
    "The quick brown fox jumps over the lazy dog. Machine learning compilers translate "
    "high level neural network graphs into efficient code for specific hardware targets. "
    "Field programmable gate arrays can be configured after manufacturing, which makes them "
    "useful for prototyping deep learning accelerators. In the early morning the city was "
    "quiet, and only the sound of the trains could be heard across the river. Researchers at "
    "the university presented a new method for quantizing transformer models to eight bit "
    "integers without losing much accuracy. The weather today is expected to be sunny with "
    "a light breeze from the west, and temperatures will rise in the afternoon. She opened "
    "the old book and found a letter that had been hidden between the pages for decades."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--out", default="out")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    src = os.path.join(a.out, f"gpt2_s{a.seq}.onnx")
    dst = os.path.join(a.out, f"gpt2_s{a.seq}_sim.onnx")

    m, ok = simplify(onnx.load(src))
    assert ok, "onnxsim 검증 실패"
    onnx.save(m, dst)
    ops = collections.Counter(n.op_type for n in m.graph.node)
    print("[ops]", dict(sorted(ops.items())))
    print("[io]", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input],
          [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    hf = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    wte = np.load(os.path.join(a.out, "wte.npy")); wpe = np.load(os.path.join(a.out, "wpe.npy"))
    sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])

    ids_all = tok(TEXT)["input_ids"]
    step = max(1, (len(ids_all) - a.seq) // max(1, a.n - 1))
    worst, same, rows = 0.0, 0, []
    for i in range(a.n):
        ids = ids_all[i * step: i * step + a.seq]
        if len(ids) < a.seq:
            break
        x = (wte[ids] + wpe[: a.seq]).astype(np.float32)
        got = sess.run(None, {"x": x})[0][0]
        with torch.no_grad():
            ref = hf(torch.tensor([ids])).logits[0, -1].numpy()
        err = float(np.abs(got - ref).max()); worst = max(worst, err)
        t1, r1 = int(got.argmax()), int(ref.argmax()); same += t1 == r1
        rows.append((i, err, r1, t1, tok.decode(ids[-6:]), tok.decode([r1])))
    for i, err, r1, t1, ctx, nxt in rows:
        print(f"  #{i:02d} 오차 {err:.2e}  HF {r1:5d} ONNX {t1:5d}  ...{ctx!r} -> {nxt!r}")
    n = len(rows)
    print(f"[결과] 창 {n}개, 최대오차 {worst:.3e}, top-1 일치 {same}/{n}",
          "PASS" if worst <= 1e-3 and same == n else "FAIL")
    np.save(os.path.join(a.out, "test_ids.npy"), np.array([ids_all[i * step: i * step + a.seq] for i in range(n)]))


if __name__ == "__main__":
    main()
