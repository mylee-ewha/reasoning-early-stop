#!/usr/bin/env python3
"""AIME 풀이 원문이 몇 문제나 온전히 남아 있는지 확인한다. 읽기만 하고 아무것도 바꾸지 않는다.
  python src/aime_text_check.py <AIME 폴더>
A그룹: a_post_all.jsonl 의 full_think. 비어 있으면 pre + post 를 이어 붙인다.
B그룹: b_traces/*.txt. 설명 줄이 섞여 있어 형식을 먼저 출력한다.
온전한지는 다시 토큰으로 바꾼 길이가 저장된 think_len 과 같은지로 판단한다."""
import glob, json, os, sys
from collections import Counter

d = sys.argv[1]
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
G = {r["ex_id"]: r for r in jl(f"{d}/aime_greedy.jsonl")}
A = {r["item_id"]: r for r in jl(f"{d}/a_post_all.jsonl")}
kind = lambda v: "없음" if v is None else ("글" if v else "빈 글") if isinstance(v, str) else type(v).__name__
print("[1] A그룹", len(A), "개")
for k in ("full_think", "pre", "post", "final"):
    print(f"  {k}: {dict(Counter(kind(r.get(k)) for r in A.values()))}")
both = [r for r in A.values() if all(isinstance(r.get(k), str) for k in ("full_think", "pre", "post"))]
print(f"  셋 다 있는 문제 중 pre + post == full_think: {sum(r['pre'] + r['post'] == r['full_think'] for r in both)}/{len(both)}")
T, src = {}, {}
for i, r in A.items():
    if isinstance(r.get("full_think"), str) and r["full_think"]:
        T[i], src[i] = r["full_think"], "full_think"
    elif isinstance(r.get("pre"), str) and isinstance(r.get("post"), str):
        T[i], src[i] = r["pre"] + r["post"], "pre+post"
print(f"  글이 있는 문제 {len(T)}: {dict(Counter(src.values()))}")

fs = sorted(f for f in glob.glob(f"{d}/b_traces/*") if os.path.isfile(f))
nm = [f for f in fs if os.path.splitext(os.path.basename(f))[0] not in G]
print(f"\n[2] B그룹 파일 {len(fs)}개, 문제 이름이 아닌 파일: {[os.path.basename(f) for f in nm]}")
bf = [f for f in fs if f not in nm]
if bf:
    s = open(bf[0], encoding="utf-8", errors="replace").read(); m = len(s) // 2
    print(f"  {os.path.basename(bf[0])} 처음 1200자\n" + "-" * 60 + f"\n{s[:1200]}\n" + "-" * 60)
    print(f"  가운데 700자\n" + "-" * 60 + f"\n{s[m:m + 700]}\n" + "-" * 60)

print("\n[3] 토큰 길이 확인 (A그룹)")
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
except Exception as e:
    print("  토크나이저를 못 불러 건너뜀:", type(e).__name__); sys.exit()
for kd in ("full_think", "pre+post"):
    df = {i: len(tok(T[i], add_special_tokens=False)["input_ids"]) - G[i]["think_len"] for i in T if src[i] == kd and i in G}
    v = sorted(df.values())
    if v:
        print(f"  {kd}: {len(v)}문제, 차이 0 {sum(x == 0 for x in v)}, |차이| 1~5 {sum(0 < abs(x) <= 5 for x in v)}, 그보다 큼 {sum(abs(x) > 5 for x in v)}, 최소 {v[0]} 중앙 {v[len(v) // 2]} 최대 {v[-1]}")
        print("    크게 다른 문제:", {i: x for i, x in df.items() if abs(x) > 5} or "없음")
print("\n[4] 글이 어디에도 없는 문제:", [i for i in G if i not in T and not os.path.exists(f"{d}/b_traces/{i}.txt")])
