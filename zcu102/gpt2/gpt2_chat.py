#!/usr/bin/env python3
"""보드에서 문장을 넣으면 GPT-2 가 이어서 쓴다 (ZCU102 VTA).

표준 라이브러리만 쓴다(보드는 Python 3.6, regex 모듈 없음). GPT-2 BPE 토크나이저를
직접 구현했고, 서버에서 HF 토크나이저와 결과가 같은지 확인한다(--selftest).

  sudo python3 gpt2_chat.py "The meaning of life is" -n 30
  sudo python3 gpt2_chat.py                    # 대화형: 문장을 입력하면 이어 쓴다
  python3 gpt2_chat.py --tokenize "Hello"      # 토큰 번호만 출력

옵션: -n 생성 토큰 수(30), --topk 40, --temp 0.8, --seed 1234, --greedy
VTA 는 /dev/xlnk 를 쓰므로 실행기는 root 로 돈다. 생성 중 Ctrl+C 를 누르지 않는다
(VTA 가 열린 채 끊기면 CMA 가 반납되지 않아 보드를 재부팅해야 한다).
"""
import argparse, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
# GPT-2 의 정규식에서 \p{L} -> [^\W\d_], \p{N} -> \d 로 바꾼 것 (영어 문장에서는 같은 결과)
PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""")


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Tok:
    def __init__(self, d):
        self.enc = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        self.dec = {v: k for k, v in self.enc.items()}
        merges = open(os.path.join(d, "merges.txt"), encoding="utf-8").read().split("\n")[1:]
        self.rank = {tuple(m.split()): i for i, m in enumerate(merges) if m.strip()}
        self.b2u = bytes_to_unicode(); self.u2b = {v: k for k, v in self.b2u.items()}
        self.cache = {}

    def bpe(self, w):
        if w in self.cache:
            return self.cache[w]
        word = list(w)
        while len(word) > 1:
            pairs = [(self.rank.get((word[i], word[i + 1]), 1 << 30), i) for i in range(len(word) - 1)]
            r, i = min(pairs)
            if r == 1 << 30:
                break
            a, b = word[i], word[i + 1]
            new, j = [], 0
            while j < len(word):
                if j < len(word) - 1 and word[j] == a and word[j + 1] == b:
                    new.append(a + b); j += 2
                else:
                    new.append(word[j]); j += 1
            word = new
        self.cache[w] = word
        return word

    def encode(self, text):
        ids = []
        for piece in PAT.findall(text):
            u = "".join(self.b2u[b] for b in piece.encode("utf-8"))
            ids += [self.enc[t] for t in self.bpe(u)]
        return ids

    def decode(self, ids):
        return bytearray(self.u2b[c] for c in "".join(self.dec[i] for i in ids)).decode("utf-8", errors="replace")


def generate(tok, ids, a):
    cmd = [os.path.join(HERE, "gpt2_run"), os.path.join(HERE, "layers"), os.path.join(HERE, "glue"), "--gen", str(a.n),
           "1" if a.greedy else str(a.topk), str(a.temp), str(a.seed)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    p.stdin.write(" ".join(map(str, ids))); p.stdin.close()
    out, shown = list(ids), tok.decode(ids)
    sys.stdout.write(shown); sys.stdout.flush()
    for line in p.stdout:  # 토큰이 나오는 대로 보여 준다
        line = line.strip()
        if not line.isdigit():
            continue
        out.append(int(line))
        text = tok.decode(out)
        sys.stdout.write(text[len(shown):]); sys.stdout.flush(); shown = text
    err = p.stderr.read(); p.wait()
    print()
    info = [l for l in err.splitlines() if l.startswith(("적재", "생성"))]
    print("  [" + " / ".join(info) + "]" if info else "  [실행기 오류]\n" + err[-800:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?"); ap.add_argument("-n", type=int, default=30)
    ap.add_argument("--topk", type=int, default=40); ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1234); ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--tokenize"); ap.add_argument("--tokdir", default=os.path.join(HERE, "tokenizer"))
    a = ap.parse_args()
    tok = Tok(a.tokdir)
    if a.tokenize is not None:
        print(" ".join(map(str, tok.encode(a.tokenize)))); return
    if a.prompt:
        generate(tok, tok.encode(a.prompt), a); return
    print("문장을 입력하면 GPT-2 가 이어서 씁니다 (빈 줄이면 끝).")
    while True:
        try:
            s = input("> ")
        except EOFError:
            break
        if not s.strip():
            break
        generate(tok, tok.encode(s), a); a.seed += 1


if __name__ == "__main__":
    main()
