"""층 ONNX 하나에 대한 Glow 양자화 프로파일(YAML)을 PyTorch 보정 통계로 직접 쓴다.

image-classifier 로 프로파일을 뜰 수 없는(이미지 입력이 아닌) 모델용이다.
노드 이름은 make_layers.py 가 정한 이름을 Glow 가 그대로 쓰는 것을 확인했다
(model-compiler -dump-graph-DAG-before-compile).

사용: python gen_profile.py <out/layers/NAME> <hash 16진수> <출력 yaml> [--clip 분위]
  --clip q : 활성값 범위를 |x| 의 q 분위로 자른다(기본 0 = 자르지 않음, 최대값 사용)
"""
import sys
import numpy as np


def ent(name, lo, hi, hist=None):
    lo, hi = float(min(lo, 0.0)), float(max(hi, 0.0))
    if hist is None:
        hist = [1] * 10
    h = ", ".join(str(int(v)) for v in hist)
    return f"- NodeOutputName:  '{name}:0'\n  Min:             {lo!r}\n  Max:             {hi!r}\n  Histogram:       [ {h} ]\n"


def main():
    base, hsh, out = sys.argv[1], sys.argv[2], sys.argv[3]
    clip = float(sys.argv[sys.argv.index("--clip") + 1]) if "--clip" in sys.argv else 0.0
    n = base.rsplit("/", 1)[-1]
    s = np.load(base + ".stats.npz")
    xlo, xhi = float(s["xmin"]), float(s["xmax"])
    ylo, yhi = float(s["ymin"]), float(s["ymax"])
    if clip:
        xa, ya = float(s["xabs999"]), float(s["yabs999"])
        xlo, xhi = max(xlo, -xa), min(xhi, xa)
        ylo, yhi = max(ylo, -ya), min(yhi, ya)
    X = [("x", xlo, xhi, s["xhist"]), (f"{n}_reshape_in", xlo, xhi, s["xhist"]),
         (f"{n}_to_nchw", xlo, xhi, s["xhist"]), (f"{n}_conv__1", xlo, xhi, s["xhist"])]
    Y = [(f"{n}_conv__2", ylo, yhi, s["yhist"]), (f"{n}_conv__3", ylo, yhi, s["yhist"]),
         (f"{n}_to_nhwc", ylo, yhi, s["yhist"]), (f"{n}_reshape_out", ylo, yhi, s["yhist"]),
         ("y", ylo, yhi, s["yhist"])]
    # 필터 Transpose 는 상수로 접히며 이름에 __1, __2 가 붙는다.
    w, bb = (float(s["wmin"]), float(s["wmax"])), (float(s["bmin"]), float(s["bmax"]))
    C = [(f"{n}_conv", *w, None)]
    for suf in ("", "__1", "__2", "__3"):
        C += [(f"{n}_w{suf}", *w, None), (f"{n}_b{suf}", *bb, None)]
    with open(out, "w") as f:
        f.write("---\nGlowToolsVersion: '2026-11-30 (19e6d30) ()'\n...\n")
        f.write(f"---\nGraphPreLowerHash: {hsh}\n...\n---\n")
        for e in X + Y + C:
            f.write(ent(*e))
        f.write("...\n")


if __name__ == "__main__":
    main()
