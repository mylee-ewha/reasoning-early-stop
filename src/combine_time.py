#!/usr/bin/env python3
"""
위치 불변 detector + 명시적 시간 사전확률 (오프라인, GPU 불필요).

질문: posbal 처럼 위치를 안 읽는 detector 가 단독으로는 초반에 너무 일찍 멈췄다.
      배포 때 알 수 있는 절대 위치 t 를 "드러내서" 정지 규칙에 넣으면 기존
      detector(s1, 진행도를 h 안에서 몰래 읽음) 수준을 회복하는가?

정지 규칙 (팔마다 같은 절차)
  1. 학습 폴드 행으로 로지스틱 회귀를 맞춘다: 특징 = 팔의 특징 집합, 라벨 = label3
     (최종 답이 끝까지 유지되는 구간 1 / 최종 답과 다른 답 0 / 스쳐 간 일치는 제외).
     예제마다 가중합을 같게(긴 체인이 지배하지 않게), 클래스 균형.
  2. 결합 점수 c 가 τ 를 처음 넘는 행 → 다음 probe 에서 정지.
  3. τ 는 학습 폴드에서: 절감 ≥ 목표 인 후보 중 정확도 최대.
  시험 폴드 문제는 로지스틱·τ 어디에도 안 쓴다. s1·s2 점수도 각자 그 문제를 학습에
  안 쓴 폴드 모델 값(같은 seed·폴드).

팔
  t        : log t 만 — 사실상 fixed T (모든 문제를 같은 토큰 수에서 자름). 기준선
  s1 / s2  : 점수 하나만 (로지스틱은 단조라 τ 하나와 같음)
  s1+t     : 기존 detector 에 시간을 드러내 더했을 때
  s2+t     : ★ 위치 불변 detector + 명시적 시간 사전확률
  s1+s2+t  : 셋 다
  (dump) 규칙 / +KL / +gold : 참고
읽는 법: s2+t 가 s1 과 같은 절감에서 손실이 같거나 적으면, "위치는 detector 밖에서
         명시적으로" 구조가 성립한다. 로지스틱 계수도 찍어 시간이 얼마나 기여하는지 본다.

사용:
  CAVES_GRADER=eq_math3 python -u src/combine_time.py \
      --s1 results/deploy/stops_L36_g3_{tgt}.json \
      --s2 results/deploy/stops_L36_g3_label3_posbal_w0_{tgt}.json \
      --targets 0.3,0.5 | tee results/deploy/combine_time.log
"""
import argparse, json, os, sys
from bisect import bisect_left

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import _eq, GRADER, ans_at, evaluate, sign_p  # noqa: E402

ARMS = {"t": ["t"], "s1": ["s1"], "s2": ["s2"], "s1+t": ["s1", "t"],
        "s2+t": ["s2", "t"], "s1+s2+t": ["s1", "s2", "t"]}


def eq(a, b):
    return a is not None and b is not None and bool(_eq(a, b))


def prep(r1, r2):
    assert r1["ex_id"] == r2["ex_id"] and r1["fold"] == r2["fold"], "두 dump 의 문제·폴드가 다름"
    assert r1["ts"] == r2["ts"], f"ex {r1['ex_id']}: 두 dump 의 행 격자가 다름"
    ps = r1["probes"]; pt = [p["t"] for p in ps]; L = r1["think_len"]
    R = r1["pred"] if r1["fin"] else ans_at(ps, L)
    safe = [eq(p["ans"], R) for p in ps]
    j = len(ps)
    while j > 0 and safe[j - 1]:
        j -= 1
    tail = pt[j] if j < len(ps) else None
    ok_p = [eq(p["ans"], r1["gold"]) for p in ps]
    n = len(r1["ts"])
    stop_t = np.full(n, np.inf); stop_ok = np.zeros(n, bool); lab = np.full(n, -1)
    for h, t in enumerate(r1["ts"]):
        k = bisect_left(pt, t)
        if k < len(ps) and pt[k] < L:
            stop_t[h] = pt[k]; stop_ok[h] = ok_p[k]
        if k < len(ps):
            if tail is not None and pt[k] >= tail:
                lab[h] = 1
            elif not safe[k]:
                lab[h] = 0
    F = {"s1": np.array(r1["score"]), "s2": np.array(r2["score"]),
         "t": np.log1p(np.array(r1["ts"], float))}
    return dict(ex_id=r1["ex_id"], fold=r1["fold"], group=r1["group"], L=L, F=F, lab=lab,
                stop_t=stop_t, stop_ok=stop_ok, base_ok=r1["base_ok"])


def first_stop(p, c, tau):
    m = (c > tau) & np.isfinite(p["stop_t"])
    return int(np.argmax(m)) if m.any() else -1


def run(P, idx, C, tau):
    used = tot = 0.0; ok = []; st = []
    for i in idx:
        p = P[i]; h = first_stop(p, C[i], tau); tot += p["L"]
        if h < 0:
            used += p["L"]; ok.append(p["base_ok"]); st.append(None)
        else:
            used += p["stop_t"][h]; ok.append(bool(p["stop_ok"][h])); st.append(int(p["stop_t"][h]))
    return 1 - used / tot, np.array(ok), st


def fit_score(P, tr, feats):
    X, y, w = [], [], []
    for i in tr:
        p = P[i]; m = p["lab"] >= 0
        if not m.any():
            continue
        X.append(np.stack([p["F"][f][m] for f in feats], 1)); y.append(p["lab"][m])
        w.append(np.full(m.sum(), 1.0 / m.sum()))
    X, y, w = np.concatenate(X), np.concatenate(y), np.concatenate(w)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(X), y, sample_weight=w * len(w))
    coef = lr.coef_.ravel()
    score = lambda p: lr.decision_function(sc.transform(np.stack([p["F"][f] for f in feats], 1)))
    return score, coef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--targets", default="0.3,0.5")
    ap.add_argument("--ntau", type=int, default=80)
    a = ap.parse_args()
    print(f"[채점] {GRADER}")

    for tg in [float(x) for x in a.targets.split(",")]:
        f1 = a.s1.replace("{tgt}", f"{int(round(tg * 100))}")
        f2 = a.s2.replace("{tgt}", f"{int(round(tg * 100))}")
        R1 = {r["ex_id"]: r for r in json.load(open(f1))["records"]}
        R2 = {r["ex_id"]: r for r in json.load(open(f2))["records"]}
        ids = sorted(R1)
        P = [prep(R1[e], R2[e]) for e in ids]
        N = len(P); folds = sorted({p["fold"] for p in P})
        stops = {k: [None] * N for k in ARMS}
        coefs = {k: [] for k in ARMS}
        for f in folds:
            tr = [i for i in range(N) if P[i]["fold"] != f]
            te = [i for i in range(N) if P[i]["fold"] == f]
            for k, feats in ARMS.items():
                score, coef = fit_score(P, tr, feats)
                coefs[k].append(coef)
                C = {i: score(P[i]) for i in range(N)}
                cand = np.unique(np.quantile(np.concatenate([C[i] for i in tr]), np.linspace(0.3, 0.999, a.ntau)))
                best = None
                for tau in cand:
                    s, ok, _ = run(P, tr, C, tau)
                    key = (s >= tg, ok.mean() if s >= tg else s, s)
                    if best is None or key > best[0]:
                        best = (key, tau)
                _, _, st = run(P, te, C, best[1])
                for i, s in zip(te, st):
                    stops[k][i] = s

        EX = [dict(think_len=R1[e]["think_len"], fin=R1[e]["fin"], pred=R1[e]["pred"],
                   gold=R1[e]["gold"], probes=R1[e]["probes"]) for e in ids]
        res = {k: evaluate(EX, st) for k, st in stops.items()}
        for k, key in (("(dump) 규칙", "stop_rule"), ("(dump) +KL", "stop_kl"), ("(dump) +gold", "stop_gold")):
            res[k] = evaluate(EX, [R1[e][key] for e in ids])
        base_ok = np.array([p["base_ok"] for p in P]); grp = np.array([p["group"] for p in P])
        print("\n" + "=" * 100)
        print(f"목표 {tg:.0%}   n={N}   베이스 {base_ok.mean():.1%}   s2 = {os.path.basename(f2)}")
        print("=" * 100)
        print(f"  {'팔':<14}{'정확도':>8}{'절감':>8}   손실 A·B·C   고침   vs s1 (짝)        vs t (짝)")
        ok_s1, ok_t = res["s1"][1], res["t"][1]
        for k, (s, ok) in res.items():
            loss = "·".join(str(int(np.sum(base_ok & ~ok & (grp == g)))) for g in "ABC")
            fix = int(np.sum(~base_ok & ok))
            a1, b1 = int(np.sum(ok & ~ok_s1)), int(np.sum(~ok & ok_s1))
            a2, b2 = int(np.sum(ok & ~ok_t)), int(np.sum(~ok & ok_t))
            print(f"  {k:<14}{ok.mean():8.1%}{s:8.1%}   {loss:<12} {fix:>3}   "
                  f"{a1:>3}:{b1:<3} p={sign_p(a1, b1):<9.3g} {a2:>3}:{b2:<3} p={sign_p(a2, b2):.3g}")
        print("  (dump) +KL 절감에는 거절 비용이 빠져 있음. 절감이 다른 팔끼리는 정확도만 비교하지 말 것")
        print("  로지스틱 계수(표준화 특징, 폴드 평균): " + "  ".join(
            f"{k}[" + ", ".join(f"{f}={np.mean([c[j] for c in coefs[k]]):+.2f}" for j, f in enumerate(ARMS[k])) + "]"
            for k in ("s1+t", "s2+t", "s1+s2+t")))


if __name__ == "__main__":
    main()