#!/usr/bin/env python3
"""
지점별 라벨로 오라클 절감 상한을 다시 잰다. GPU·h 덤프 불필요 (jsonl 만).

지점별 라벨 safe(t) = [t 시점 probe 답 ≡ 기준 답 R]
  R = 최종 답(완주) / 캡에서 닫은 답(절단, quartile_paired.evaluate 와 같은 ans_at)
  safe 인 지점에서 멈추면 답이 R 과 같으므로 정확도는 베이스와 같다.
  지금의 commit 라벨(끝까지 R 이 유지되는 구간)은 safe 의 부분집합(보수적).

오라클 (모두 quartile_paired.evaluate 로 같은 방식 채점·절감 계산)
  O1  commit (A 만)                    — 논문 오라클 (43.3%)
  O2  commit + B 꼬리 시작              — group_subdivide 의 63.5%
  O3  처음 safe 인 지점 (arm A)         — 지점별 라벨의 상한. A·B·C 모두 정의됨
  O3u 처음 "어느 팔이든" R 과 같은 지점  — 진단용. O3 와의 차이 = arm A 판독 한계
      (배포는 arm A 로 읽으므로 O3u 는 배포 가능한 상한이 아니다)
  O4  처음 정답인 지점, 없으면 O3       — 과사고까지 살리는 상한(정답 정보 사용)

진단
  · O3 가 commit 보다 앞선 예제 수와 앞선 토큰
  · 라벨이 꼬리 모양(처음 safe 이후 계속 safe)이 아닌 예제 수 — 지점별 라벨이
    "처음 넘으면 멈춤" 규칙과 얼마나 안 맞는지
  · 그룹별 O3

사용:
  CAVES_GRADER=eq_math3 python -u src/oracle_pointwise.py data/sig_para500.jsonl \
      | tee results/groups/oracle_pointwise_math500.log
"""
import argparse, json, os, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import _eq, GRADER, ans_at, commit_of, evaluate  # noqa: E402


def eq(a, b):
    return a is not None and b is not None and bool(_eq(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", default="results/groups/oracle_pointwise_math500.json")
    a = ap.parse_args()
    print(f"[채점] {GRADER}")

    rows = [json.loads(l) for l in open(a.jsonl) if l.strip()]
    rows = [r for r in rows if r.get("probes")]
    C = commit_of(rows)
    EX, recs = [], []
    for r in rows:
        ps = sorted(r["probes"], key=lambda p: p["t"])
        L = r["think_len"]
        R = r["pred"] if r.get("fin", True) else ans_at(ps, L)
        cm = C.get(r["ex_id"])
        grp = "A" if cm is not None else ("B" if not r.get("fin", True) else "C")
        safe = [eq(p["ans"], R) for p in ps]
        arms = {k: {p["t"]: p["ans"] for p in v} for k, v in (r.get("probes_arms") or {}).items()}
        safe_u = [s or any(eq(arms[k].get(p["t"]), R) for k in arms) for p, s in zip(ps, safe)]
        corr = [eq(p["ans"], r["gold"]) for p in ps]
        # B 꼬리 시작: 끝에서부터 R 과 같은 연속 구간
        j = len(ps)
        while j > 0 and safe[j - 1]:
            j -= 1
        tail = ps[j]["t"] if j < len(ps) else None
        first = lambda m: next((p["t"] for p, s in zip(ps, m) if s), None)
        o3, o3u, oc = first(safe), first(safe_u), first(corr)
        k3 = next((i for i, s in enumerate(safe) if s), None)
        nonsuffix = k3 is not None and not all(safe[k3:])
        flips = sum(1 for x, y in zip(safe, safe[1:]) if x != y)
        EX.append(dict(ex_id=r["ex_id"], think_len=L, fin=r.get("fin", True), pred=r.get("pred"),
                       gold=r["gold"], probes=ps))
        recs.append(dict(ex_id=r["ex_id"], group=grp, think_len=L, commit=cm, tail=tail,
                         o3=o3, o3u=o3u, ocorr=oc, nonsuffix=nonsuffix, flips=flips,
                         n_probes=len(ps), n_safe=int(sum(safe))))

    N = len(EX)
    base_s, base_ok = evaluate(EX, [None] * N)
    rule = {
        "O1  commit (A 만)": [x["commit"] for x in recs],
        "O2  commit + B 꼬리": [x["commit"] if x["group"] == "A" else (x["tail"] if x["group"] == "B" else None)
                               for x in recs],
        "O3  처음 safe (arm A)": [x["o3"] for x in recs],
        "O3u 처음 safe (어느 팔이든, 진단)": [x["o3u"] for x in recs],
        "O4  처음 정답, 없으면 O3": [x["ocorr"] if x["ocorr"] is not None else x["o3"] for x in recs],
    }
    print(f"\n예제 {N}개  그룹 {dict(Counter(x['group'] for x in recs))}  베이스 정확도 {base_ok.mean():.1%}")
    print(f"\n{'오라클':<34}{'절감':>8}{'정확도':>9}{'망침':>6}{'고침':>6}")
    res = {}
    for name, st in rule.items():
        s, ok = evaluate(EX, st)
        res[name] = dict(save=float(s), acc=float(ok.mean()))
        print(f"{name:<34}{s:8.1%}{ok.mean():9.1%}{int(np.sum(base_ok & ~ok)):6d}{int(np.sum(~base_ok & ok)):6d}")
    print("  (O1~O3 은 정의상 망침·고침 0 이어야 한다. 아니면 채점 비이행성)")

    print("\n그룹별 O3 (처음 safe, arm A)")
    for g in "ABC":
        ix = [i for i, x in enumerate(recs) if x["group"] == g]
        if not ix:
            continue
        sub = [EX[i] for i in ix]
        s1, _ = evaluate(sub, [recs[i]["commit"] if g == "A" else None for i in ix])
        s3, _ = evaluate(sub, [recs[i]["o3"] for i in ix])
        tok = sum(EX[i]["think_len"] for i in ix)
        print(f"  {g}: n={len(ix):>3}  그룹 내 절감 commit {s1:6.1%} → O3 {s3:6.1%}   "
              f"(전체 토큰의 {tok / sum(e['think_len'] for e in EX):.1%})")

    A = [x for x in recs if x["group"] == "A"]
    early = [x for x in A if x["o3"] is not None and x["o3"] < x["commit"]]
    gap = [x["commit"] - x["o3"] for x in early]
    print("\n진단")
    print(f"  A 중 처음 safe 가 commit 보다 앞선 예제 {len(early)}/{len(A)}"
          + (f", 앞선 토큰 중앙 {int(np.median(gap)):,} (상대 {np.median([g / x['think_len'] for g, x in zip(gap, early)]):.2f})"
             if early else ""))
    ns = Counter(x["group"] for x in recs if x["nonsuffix"])
    print(f"  처음 safe 이후에도 unsafe 가 다시 나오는 예제(꼬리 모양 아님): {sum(ns.values())}  {dict(ns)}")
    fl = [x["flips"] for x in recs]
    print(f"  예제당 라벨 뒤집힘 수: 중앙 {np.median(fl):.0f}, 평균 {np.mean(fl):.2f}, 최대 {max(fl)}")
    nos = Counter(x["group"] for x in recs if x["o3"] is None)
    print(f"  safe 지점이 하나도 없는 예제: {sum(nos.values())}  {dict(nos)}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(grader=GRADER, oracles=res, records=recs), open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()