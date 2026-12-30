#!/usr/bin/env python3
"""aime_auc.py — probe 지점마다 검증기 신호(KL, clean confidence 선형/로그)가 '멈춰도 되는 지점'을 얼마나 잘 가려내는지 AUC (CPU).

신호 (값이 클수록 '멈춰도 된다'로 보도록 부호를 맞춤)
  KL            : -KL   (노이즈를 넣어도 다음 토큰 분포가 안 흔들릴수록 안정)
  clean 선형    : p_top (첫 답 토큰 최댓값 확률, float32 → 1.0 에 붙으면 동점이 많아짐)
  clean 로그    : -log_u, log_u = log(1 - p_top) 를 log-sum-exp 로 double 계산 → 동점이 거의 없음
  ※ AUC 는 순위만 보므로 log 를 씌우는 것 자체로는 값이 안 바뀐다. 선형과 로그의 차이는 '동점'에서만 생긴다.

정답 라벨 (지점 단위)
  committed : 그 지점이 정착 시점 이후 (정착이 관측된 문항만, 나머지 자연 종료 문항은 전부 0)
  stable    : 그 지점의 probe 답 = 최종 답 (자연 종료 문항만)
  correct   : 그 지점의 probe 답 = 정답 (전 문항)

신뢰구간: 문항 단위 bootstrap (같은 문항의 지점들은 서로 독립이 아니므로 문항째로 다시 뽑음)

사용
  python /home/yejin/reasoning-early-stop/src/aime/aime_auc.py \\
      --results /home2/yejin/aime_l36_transfer32k_001/results,/home2/yejin/aime_ext32k_001/results \\
      --vnoise /home/yejin/reasoning-early-stop/results/aime/aime_vnoise.jsonl,...
"""
import argparse
import glob
import json
import os

import numpy as np

CAP = "32768"


def auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):                       # 동점은 평균 순위
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--vnoise", required=True)
    ap.add_argument("--kl-cell", default="18|2")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    V = {}
    for vf in a.vnoise.split(","):
        for l in open(os.path.expanduser(vf.strip())):
            if l.strip():
                r = json.loads(l)
                V[r["item_id"]] = {p["t"]: p for p in r["points"]}
    rows = []   # (item, kl, p_top, log_u, committed, stable, correct, natural, commit_obs)
    for d in a.results.split(","):
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(d.strip()), "*.json"))):
            rec = json.load(open(f))
            uid = rec["item_id"]
            if uid not in V:
                continue
            ev = rec["evaluation"][CAP]
            base = ev["policies"]["baseline"]
            natural = base["termination"] == "eos"
            final = base["answer"]["number"] if natural else None
            try:
                gold = int(str(rec["gold"]).strip())
            except ValueError:
                gold = None
            ct = ev["commit_timing"]
            commit = ct["commit_t"] if ct["status"] == "commit_observed" else None
            L = base["reasoning_tokens"]
            for p in rec["probes"]:
                if p["t"] > min(int(CAP), L) or p["t"] not in V[uid]:
                    continue
                q = V[uid][p["t"]]
                if a.kl_cell not in q["cells"]:
                    continue
                ans = p["parsed"]["number"]
                rows.append((uid, q["cells"][a.kl_cell]["kl"], q["p_top"], q["log_u"],
                             commit is not None and p["t"] >= commit,
                             natural and ans is not None and ans == final,
                             ans is not None and ans == gold, natural, commit is not None))
    items = sorted({r[0] for r in rows})
    print(f"[데이터] 문항 {len(items)}개, probe 지점 {len(rows)}개")
    if not rows:
        return
    uid = np.array([r[0] for r in rows])
    kl, ptop, logu = (np.array([r[i] for r in rows], float) for i in (1, 2, 3))
    lab = {"committed": np.array([r[4] for r in rows]), "stable": np.array([r[5] for r in rows]),
           "correct": np.array([r[6] for r in rows])}
    natural = np.array([r[7] for r in rows])
    sig = {"KL (-KL)": -kl, "clean 선형 (p_top)": ptop, "clean 로그 (-log_u)": -logu}
    print(f"[동점] p_top 이 정확히 1.0 인 지점 {np.mean(ptop == 1.0) * 100:.1f}%, "
          f"서로 다른 값 수: p_top {len(np.unique(ptop))} / log_u {len(np.unique(logu))} / KL {len(np.unique(kl))}")
    print(f"[참고] KL ≤ 0 인 지점 {np.mean(kl <= 0) * 100:.1f}% (계산 오차 수준에서 판정이 갈리는 지점)\n")

    rng = np.random.default_rng(a.seed)
    idx = {u: np.flatnonzero(uid == u) for u in items}
    scopes = {"committed": natural, "stable": natural, "correct": np.ones(len(rows), bool)}
    for name, y in lab.items():
        m = scopes[name]
        its = sorted({u for u in items if m[idx[u]].any()})
        print(f"── 라벨: {name}  (지점 {m.sum()}개, 양성 {y[m].mean() * 100:.1f}%, 문항 {len(its)}개)")
        base = {k: auc(s[m], y[m]) for k, s in sig.items()}
        boots = {k: [] for k in sig}
        diff = []
        for _ in range(a.boot):
            pick = np.concatenate([idx[u][m[idx[u]]] for u in rng.choice(its, len(its), replace=True)])
            vals = {k: auc(s[pick], y[pick]) for k, s in sig.items()}
            for k in sig:
                boots[k].append(vals[k])
            diff.append(vals["clean 로그 (-log_u)"] - vals["KL (-KL)"])
        for k in sig:
            lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
            print(f"   {k:<20} AUC {base[k]:.3f}  [95% {lo:.3f}, {hi:.3f}]")
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        print(f"   로그 clean − KL       {base['clean 로그 (-log_u)'] - base['KL (-KL)']:+.3f}  [95% {lo:+.3f}, {hi:+.3f}]"
              f"  {'← 0 을 안 포함: 차이 있음' if lo > 0 or hi < 0 else '← 0 포함: 차이 불확실'}\n")


if __name__ == "__main__":
    main()