#!/usr/bin/env python3
"""aime_seed_summary.py — sampling seed 여러 개를 greedy 와 한 표로 묶는다 (CPU, 1분 안쪽).

  [1] 실행마다(greedy, seed 0, 1, 2 …): 베이스 정답, 자연 종료, 32k 도달(B), 정착 관측, 생각 길이
      + (선택) 팀 group_subdivide 결과: A/B/C 수, oracle 절감(A만 / + B 꼬리)
      → seed 평균 ± 표준편차
  [2] greedy 와 짝 비교: 문항마다 (seed 평균 정답) − (greedy 정답) 의 평균, 부호 뒤집기 검정으로 p
  [3] greedy 에서 32k 까지 갔던(B) 문항들이 seed 마다 어떻게 됐나 (끝까지 풂 / 정답)

oracle 절감은 group_subdivide json 의 records(think_len, t_c, group)로 다시 계산한다.
  seed 0 값이 group_subdivide 화면 출력(A만 23.5%, +B 24.8%)과 같으면 계산 방식이 맞는 것.

사용
  python /home/yejin/reasoning-early-stop/src/aime/aime_seed_summary.py \\
      --greedy /home2/yejin/aime_l36_transfer32k_001/results,/home2/yejin/aime_ext32k_001/results \\
      --samples /home2/yejin/aime_sample_s0/results,/home2/yejin/aime_sample_s1/results,/home2/yejin/aime_sample_s2/results \\
      --subdivide /home2/yejin/aime150/subdivide_aime_sample_s0.json,/home2/yejin/aime150/subdivide_aime_sample_s1.json,/home2/yejin/aime150/subdivide_aime_sample_s2.json
  (--greedy-subdivide 에 greedy 의 group_subdivide json 을 주면 greedy 열도 채운다)
"""
import argparse
import glob
import json
import os

import numpy as np

CAP = "32768"


def load(dirs):
    out = {}
    for d in dirs.split(","):
        for f in glob.glob(os.path.join(os.path.expanduser(d.strip()), "*.json")):
            r = json.load(open(f))
            ev = r["evaluation"][CAP]
            b = ev["policies"]["baseline"]
            out[r["item_id"]] = dict(ok=bool(b.get("gt_correct")), natural=b["termination"] == "eos",
                                     L=b["reasoning_tokens"], status=ev["commit_timing"]["status"])
    return out


def groups(path):
    """group_subdivide json → (A, B, C 수, oracle A만, oracle +B)"""
    if not path:
        return None
    G = json.load(open(os.path.expanduser(path)))
    recs = G["records"]
    n = {g: sum(x["group"] == g for x in recs) for g in "ABC"}
    tot = sum(x["think_len"] for x in recs)
    cut = lambda g: sum(x["think_len"] - x["t_c"] for x in recs if x["group"] == g and x.get("t_c") is not None)
    return dict(n, oa=cut("A") / tot, oab=(cut("A") + cut("B")) / tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--greedy", required=True)
    ap.add_argument("--samples", required=True, help="seed 마다 결과 폴더 하나, 쉼표로")
    ap.add_argument("--subdivide", default="", help="seed 마다 group_subdivide json, --samples 와 같은 순서")
    ap.add_argument("--greedy-subdivide", default="")
    ap.add_argument("--perms", type=int, default=20000)
    a = ap.parse_args()

    G = load(a.greedy)
    sdirs = [x.strip() for x in a.samples.split(",") if x.strip()]
    S = [load(d) for d in sdirs]
    subs = [x.strip() for x in a.subdivide.split(",")] if a.subdivide else [""] * len(S)
    if len(subs) != len(S):
        raise SystemExit("--subdivide 개수가 --samples 와 다름")
    ids = sorted(set(G).intersection(*S))
    print(f"[짝] greedy {len(G)}, seed 별 {[len(s) for s in S]} → 모두에 있는 문항 {len(ids)}개")
    if len(ids) < len(G):
        print(f"      (빠진 문항 {sorted(set(G) - set(ids))[:10]} …)")

    def stats(X):
        return dict(acc=sum(X[i]["ok"] for i in ids), nat=sum(X[i]["natural"] for i in ids),
                    B=sum(not X[i]["natural"] for i in ids),
                    com=sum(X[i]["status"] == "commit_observed" for i in ids),
                    Lmean=np.mean([X[i]["L"] for i in ids]), Lmed=float(np.median([X[i]["L"] for i in ids])))

    runs = [("greedy", stats(G), groups(a.greedy_subdivide))]
    for k, (X, sp) in enumerate(zip(S, subs)):
        runs.append((f"seed {k}", stats(X), groups(sp)))

    rows = [("베이스 정답", "acc", "{:.0f}"), ("자연 종료", "nat", "{:.0f}"), ("32k 도달 (잘림)", "B", "{:.0f}"),
            ("정착 관측", "com", "{:.0f}"), ("생각 길이 평균", "Lmean", "{:,.0f}"), ("생각 길이 중앙", "Lmed", "{:,.0f}")]
    grow = [("팀 그룹 A", "A", "{:.0f}"), ("팀 그룹 B", "B", "{:.0f}"), ("팀 그룹 C", "C", "{:.0f}"),
            ("oracle 절감 A만", "oa", "{:.1%}"), ("oracle 절감 +B 꼬리", "oab", "{:.1%}")]
    head = f"  {'':<22}" + "".join(f"{n:>10}" for n, _, _ in runs) + f"{'seed 평균 ± 표준편차':>24}"
    print("\n" + "=" * len(head))
    print("[1] 실행별 요약")
    print("=" * len(head))
    print(head)

    def line(lab, vals, fmt):
        cells = "".join(f"{('-' if v is None else fmt.format(v)):>10}" for v in vals)
        sv = [v for v in vals[1:] if v is not None]
        tail = ""
        if len(sv) >= 2:
            m, s = np.mean(sv), np.std(sv, ddof=1)
            tail = (f"{m:.1%} ± {s:.1%}" if "%" in fmt else f"{m:,.1f} ± {s:,.1f}")
        print(f"  {lab:<22}{cells}{tail:>24}")

    for lab, k, fmt in rows:
        line(lab, [st[k] for _, st, _ in runs], fmt)
    if any(g for _, _, g in runs):
        for lab, k, fmt in grow:
            line(lab, [None if g is None else g[k] for _, _, g in runs], fmt)
    acc = [st["acc"] / len(ids) for _, st, _ in runs]
    print(f"\n  정답률: greedy {acc[0]:.1%} / sampling seed 평균 {np.mean(acc[1:]):.1%} ± {np.std(acc[1:], ddof=1) if len(acc) > 2 else 0:.1%}")

    # [2] 짝 비교
    g = np.array([G[i]["ok"] for i in ids], float)
    s = np.array([[X[i]["ok"] for i in ids] for X in S], float).mean(0)
    d = s - g
    rng = np.random.default_rng(0)
    flips = rng.choice([-1.0, 1.0], size=(a.perms, len(d)))
    null = np.abs((flips * d).mean(1))
    p = (1 + np.sum(null >= abs(d.mean()) - 1e-12)) / (1 + a.perms)
    print("\n" + "=" * len(head))
    print("[2] greedy 와 짝 비교 (문항마다 seed 평균 정답 − greedy 정답)")
    print("=" * len(head))
    print(f"  평균 차이 {d.mean():+.3f} (= {d.mean() * len(ids):+.1f}문항)  부호 뒤집기 검정 p = {p:.3f}")
    print(f"  sampling 이 더 자주 맞힌 문항 {np.sum(d > 0)}개 / greedy 가 더 자주 맞힌 문항 {np.sum(d < 0)}개 / 같음 {np.sum(d == 0)}개")
    k = len(S)
    print(f"  seed {k}개 모두 정답 {int(np.sum(s == 1))}문항 / 모두 오답 {int(np.sum(s == 0))}문항 / 갈림 {int(np.sum((s > 0) & (s < 1)))}문항")

    # [3] greedy B 의 운명
    gb = [i for i in ids if not G[i]["natural"]]
    fin = np.array([[X[i]["natural"] for i in gb] for X in S]).sum(0)
    cor = np.array([[X[i]["ok"] for i in gb] for X in S]).sum(0)
    print("\n" + "=" * len(head))
    print(f"[3] greedy 에서 32k 까지 갔던 {len(gb)}문항이 sampling seed {k}개에서")
    print("=" * len(head))
    for c in range(k, -1, -1):
        sel = fin == c
        print(f"  {c}개 seed 에서 끝까지 풂: {int(sel.sum()):>3}문항  (그중 한 번이라도 정답 {int(np.sum(cor[sel] > 0))})")
    print(f"  한 번이라도 정답을 낸 문항 {int(np.sum(cor > 0))}/{len(gb)}  (greedy 에서 정답 {sum(G[i]['ok'] for i in gb)})")
    nb = [[i for i in ids if G[i]["natural"] and not X[i]["natural"]] for X in S]
    print(f"  반대로 greedy 에선 끝났는데 sampling 에서 32k 까지 간 문항: seed 별 {[len(x) for x in nb]}")


if __name__ == "__main__":
    main()