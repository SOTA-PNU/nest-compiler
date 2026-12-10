"""서버 검증: (1) gpt2_chat.py 토크나이저 == HF 토크나이저, (2) 실행기 --gen greedy == HF greedy.
사용: python check_gen.py <실행기 번들 폴더, 예: out/float> [생성 토큰 수]
"""
import glob, os, subprocess, sys
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from gpt2_chat import Tok

B = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
tokdir = os.path.dirname(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--gpt2/snapshots/*/vocab.json"))[0])
mine, hf_tok = Tok(tokdir), GPT2TokenizerFast.from_pretrained("gpt2")
texts = ["Hello, world!", "The meaning of life is", "I don't think it's 3.14 or 42...",
         "  Two  spaces\tand\nnewline", "Seoul is the capital of South Korea.", "café naïve résumé", "e-mail: a_b@c.com #tag"]
bad = [t for t in texts if mine.encode(t) != hf_tok(t)["input_ids"] or mine.decode(mine.encode(t)) != t]
print(f"[토크나이저] {len(texts) - len(bad)}/{len(texts)} 일치", ("불일치: " + repr(bad)) if bad else "")

hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
for prompt in ["The meaning of life is", "Machine learning compilers"]:
    ids = hf_tok(prompt)["input_ids"]
    with torch.no_grad():
        ref = hf.generate(torch.tensor([ids]), do_sample=False, max_new_tokens=N, pad_token_id=50256)[0].tolist()[len(ids):]
    p = subprocess.run([f"{B}/gpt2_run", B, "out/glue", "--gen", str(N), "1"], input=" ".join(map(str, ids)),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    got = [int(x) for x in p.stdout.split()]
    same = sum(a == b for a, b in zip(got, ref))
    print(f"[생성 {B}] {prompt!r}: 앞에서부터 {next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), len(ref))}/{N} 토큰 일치 (전체 {same}/{N})")
    print("   HF  :", hf_tok.decode(ref)[:120].replace("\n", " "))
    print("   번들:", hf_tok.decode(got)[:120].replace("\n", " "))
    print("  ", [l for l in p.stderr.splitlines() if l.startswith("생성")])
