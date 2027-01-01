#!/usr/bin/env python3
"""aime_subgroups.py — AIME 문항을 A/B1/B2/C1/C2/C3 으로 나누고,
"끝까지 이어지는 답 구간" 길이 분포를 본다 (CPU).

정의 (예산 --cap 안에서, Arm A probe 답 순서 a_1 … a_n 기준)
  끝 구간(tail run) = 마지막 probe 답 S 와 같은 답이 끝에서부터 연속으로 이어진 probe 개수
                       (마지막 probe 가 파싱 실패면 0, 중간의 파싱 실패는 구간을 끊음)
  안정 = 끝 구간 길이 ≥ --min-run (기본 2: 길이 1 은 마지막 probe 하나뿐인 '가짜 정착')
  F = 자연 종료 후 최종 답, G = 정답

  A  : 자연 종료, S = F (commit_observed)        → A 안에서 끝 구간 1 인 '가짜 정착' 수를 따로 셈
  B1 : 예산 도달(자연 종료 없음), 안정            → 답은 정해졌는데 생성이 안 끝남
  B2 : 예산 도달, 불안정                           → 끝까지 답이 바뀜
  C1 : 자연 종료, S ≠ F, 안정, S = G, F ≠ G       → 정착한 답은 맞았는데 최종 답에서 틀림
  C2 : 자연 종료, S ≠ F, 안정, S ≠ G, F = G       → 진짜 자기수정
  C3 : 자연 종료, S ≠ F, 불안정                    → 계속 흔들리다 끝남
  C? : 자연 종료, S ≠ F, 안정인데 위 둘에 안 맞음 (둘 다 틀림 / 둘 다 맞음 등)
  U  : 최종 답 파싱 실패 등 판정 불가

출력
  - 기준 길이 --min-run 에서 그룹 수 (연도별 포함) + 기준 2/3/5 일 때 그룹 수 비교
  - 그룹별 끝 구간 길이 분포 (probe 개수, 토큰 길이)
  - --csv 를 주면 문항별 표 저장 (그림 그릴 때)

사용
  python /home/yejin/reasoning-early-stop/src/aime/aime_subgroups.py \\
      /home2/yejin/aime_l36_transfer32k_001/results /home2/yejin/aime_ext32k_001/results \\
      --csv /home2/yejin/aime150/subgroups.csv
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

BINS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 10**9)]
ORDER = ["A", "B1", "B2", "C1", "C2", "C3", "C?", "U"]


def year_of(d):
    m = re.match(r"aime_(\d{4})_", d["item_id"])
    return d.get("year") or (int(m[1]) if m else None)


def gold_of(d):
    try:
        return int(str(d["gold"]).strip())
    except (TypeError, ValueError):
        return None


def tail_run(probes):
    if not probes or probes[-1]["parsed"]["number"] is None:
        return 0, None, None
    s = probes[-1]["parsed"]["number"]
    n, start = 0, None
    for p in reversed(probes):
        if p["parsed"]["number"] != s:
            break
        n, start = n + 1, p["t"]
    return n, s, start


def classify(d, cap, k):
    ev = d["evaluation"][cap]
    base = ev["policies"]["baseline"]
    L = base["reasoning_tokens"]
    probes = [p for p in d["probes"] if p["t"] <= int(cap) and p["t"] <= L]
    run, S, start = tail_run(probes)
    G = gold_of(d)
    natural = base["termination"] == "eos"
    F = base["answer"]["number"] if natural else None
    switches = sum(1 for a, b in zip(probes, probes[1:]) if a["parsed"]["number"] != b["parsed"]["number"])
    stable = run >= k
    if not natural:
        g = "B1" if stable else "B2"
    elif F is None:
        g = "U"
    elif S is not None and S == F:
        g = "A"
    elif not stable:
        g = "C3"
    elif S == G and F != G:
        g = "C1"
    elif S != G and F == G:
        g = "C2"
    else:
        g = "C?"
    return {"item_id": d["item_id"], "year": year_of(d), "group": g, "tail_run": run,
            "tail_tokens": (L - start) if start is not None else 0, "n_probes": len(probes),
            "switches": switches, "settled": S, "final": F, "gold": G, "reasoning_tokens": L,
            "status": ev["commit_timing"]["status"], "base_correct": base.get("gt_correct")}


def hist(vals):
    c = Counter()
    for v in vals:
        for lo, hi in BINS:
            if lo <= v <= hi:
                c[(lo, hi)] += 1
    zero = sum(v == 0 for v in vals)
    lab = ["0"] + [f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f"{lo}+") for lo, hi in BINS]
    return lab, [zero] + [c[b] for b in BINS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--cap", default="32768")
    ap.add_argument("--min-run", type=int, default=2)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    files = sorted(f for d in a.dirs for f in glob.glob(os.path.join(os.path.expanduser(d), "*.json")))
    items = [json.load(open(f)) for f in files]
    rows = [classify(d, a.cap, a.min_run) for d in items]
    print(f"문항 {len(rows)}개, 예산 {int(a.cap):,}, 안정 기준 = 끝 구간 probe {a.min_run}개 이상\n")

    years = sorted({r["year"] for r in rows}, key=str)
    print(f"{'그룹':<5}{'전체':>6}" + "".join(f"{y:>7}" for y in years) + f"{'베이스 정답':>10}{'끝구간 중앙':>11}")
    for g in ORDER:
        R = [r for r in rows if r["group"] == g]
        if not R and g in ("C?", "U"):
            continue
        runs = sorted(r["tail_run"] for r in R)
        med = runs[len(runs) // 2] if runs else "-"
        ok = sum(bool(r["base_correct"]) for r in R)
        print(f"{g:<5}{len(R):>6}" + "".join(f"{sum(r['year'] == y for r in R):>7}" for y in years)
              + f"{ok:>10}{med:>11}")
    A = [r for r in rows if r["group"] == "A"]
    print(f"\nA 중 끝 구간 1 (마지막 probe 하나에서만 최종 답과 같음 = 가짜 정착): {sum(r['tail_run'] == 1 for r in A)}/{len(A)}")

    print("\n기준 길이에 따른 그룹 수 (A 는 기준과 무관)")
    print(f"{'기준':<6}" + "".join(f"{g:>6}" for g in ORDER))
    for k in (1, 2, 3, 5):
        c = Counter(classify(d, a.cap, k)["group"] for d in items)
        print(f"{'≥' + str(k):<6}" + "".join(f"{c[g]:>6}" for g in ORDER))

    print("\n끝 구간 길이 분포 (probe 개수)")
    lab, _ = hist([])
    print(f"{'그룹':<6}" + "".join(f"{x:>7}" for x in lab))
    for name, R in [("A", A), ("B", [r for r in rows if r["group"] in ("B1", "B2")]),
                    ("C", [r for r in rows if r["group"].startswith("C")])]:
        _, h = hist([r["tail_run"] for r in R])
        print(f"{name:<6}" + "".join(f"{x:>7}" for x in h))

    print("\n끝 구간 길이 (토큰, 구간 시작 probe ~ reasoning 끝) 사분위")
    for name, R in [("A", A), ("B", [r for r in rows if r["group"] in ("B1", "B2")]),
                    ("C", [r for r in rows if r["group"].startswith("C")])]:
        v = sorted(r["tail_tokens"] for r in R)
        if v:
            q = [v[int(p * (len(v) - 1))] for p in (0.25, 0.5, 0.75)]
            print(f"  {name}: n={len(v)}  25% {q[0]:,}  중앙 {q[1]:,}  75% {q[2]:,}")

    other = Counter(r["status"] for r in rows if r["group"] in ("C?", "U"))
    if other:
        print(f"\n판정 애매 문항의 상태: {dict(other)}")
    if a.csv:
        os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[저장] {a.csv}")


if __name__ == "__main__":
    main()