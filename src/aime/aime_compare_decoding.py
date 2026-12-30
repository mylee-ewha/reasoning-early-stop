#!/usr/bin/env python3
"""aime_compare_decoding.py — greedy 와 sampling 결과를 같은 문항끼리 짝지어 비교한다 (CPU, 몇 초).

sampling 이 아직 다 안 끝났어도, 끝난 문항만 골라 greedy 의 같은 문항과 비교한다.
  - 베이스 정답률, 자연 종료 수, 32k 도달(B) 수, 정착 상태(A/B/C) 수, 생각 길이
  - 짝 비교: greedy 에서 32k 까지 갔던 문항이 sampling 에서는 끝났나 (반복 때문이었나)
            정답이 바뀐 문항 수 (greedy 정답 → sampling 오답, 그 반대)

사용
  python /home/yejin/reasoning-early-stop/src/aime/aime_compare_decoding.py \\
      --greedy /home2/yejin/aime_l36_transfer32k_001/results,/home2/yejin/aime_ext32k_001/results \\
      --sample /home2/yejin/aime_sample_s0/results
"""
import argparse
import glob
import json
import os
import re
from collections import Counter

CAP = "32768"


def load(dirs):
    out = {}
    for d in dirs.split(","):
        for f in glob.glob(os.path.join(os.path.expanduser(d.strip()), "*.json")):
            r = json.load(open(f))
            ev = r["evaluation"][CAP]
            b = ev["policies"]["baseline"]
            out[r["item_id"]] = dict(ok=bool(b.get("gt_correct")), natural=b["termination"] == "eos",
                                     L=b["reasoning_tokens"], status=ev["commit_timing"]["status"],
                                     same_as=r["generated_ids"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--greedy", required=True)
    ap.add_argument("--sample", required=True)
    a = ap.parse_args()
    G, S = load(a.greedy), load(a.sample)
    ids = sorted(set(G) & set(S))
    print(f"[짝] 두 쪽 모두 있는 문항 {len(ids)}개 (greedy {len(G)}, sampling {len(S)})")
    years = Counter(re.match(r"aime_(\d{4})_", i)[1] for i in ids)
    print("      연도별 " + "  ".join(f"{y}:{n}" for y, n in sorted(years.items())))
    diff = sum(G[i]["same_as"] != S[i]["same_as"] for i in ids)
    print(f"[체인] greedy 와 토큰이 다른 문항 {diff}/{len(ids)}\n")

    def row(name, f, fmt="{:d}"):
        g, s = f(G), f(S)
        print(f"  {name:<24}{fmt.format(g):>10}{fmt.format(s):>12}")

    print(f"  {'':<24}{'greedy':>10}{'sampling':>12}")
    row("베이스 정답", lambda X: sum(X[i]["ok"] for i in ids))
    row("자연 종료", lambda X: sum(X[i]["natural"] for i in ids))
    row("32k 도달 (B)", lambda X: sum(not X[i]["natural"] for i in ids))
    for st in ("commit_observed", "commit_not_observed", "natural_final_unparsed"):
        row(st, lambda X, st=st: sum(X[i]["status"] == st for i in ids))
    row("생각 길이 평균", lambda X: round(sum(X[i]["L"] for i in ids) / len(ids)), "{:,}")
    row("생각 길이 중앙", lambda X: sorted(X[i]["L"] for i in ids)[len(ids) // 2], "{:,}")

    gb = [i for i in ids if not G[i]["natural"]]
    fin = [i for i in gb if S[i]["natural"]]
    print(f"\n[반복 가설] greedy 에서 32k 까지 간 {len(gb)}문항 중 sampling 에서 끝난 문항 {len(fin)}개"
          + (f" (그중 정답 {sum(S[i]['ok'] for i in fin)}개)" if fin else ""))
    sb = [i for i in ids if not S[i]["natural"] and G[i]["natural"]]
    print(f"            반대로 greedy 에선 끝났는데 sampling 에서 32k 까지 간 문항 {len(sb)}개")
    up = sum(S[i]["ok"] and not G[i]["ok"] for i in ids)
    down = sum(G[i]["ok"] and not S[i]["ok"] for i in ids)
    print(f"[정답 변화] greedy 오답 → sampling 정답 {up}개, greedy 정답 → sampling 오답 {down}개 (순변화 {up - down:+d})")


if __name__ == "__main__":
    main()