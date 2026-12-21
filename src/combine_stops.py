#!/usr/bin/env python3
"""
detector 정지 규칙 개선 — 두 점수 결합 (오프라인, GPU 불필요).

  s1 = 기존 detector 점수 (진행도를 읽어 초반 발화를 막음)
  s2 = 위치 균형(posbal) detector 점수 (위치와 무관하게 commit 여부를 가름)
  정지 = s1 > τ1 이고 s2 > τ2 인 첫 행 → 다음 probe 에서 답을 읽음.
  같은 h 에서 나온 두 선형 점수라 추가 forward 0, 거절 비용 0(닫기 전에 판단).

두 dump 는 같은 seed·같은 폴드라 문제마다 두 점수 모두 그 문제를 학습에 안 쓴
폴드 모델이 낸 값이다. τ 는 시험 폴드를 뺀 나머지 폴드에서 고른다:
  학습 폴드 절감 ≥ 목표 인 후보 중 학습 폴드 정확도 최대 (동률이면 절감 큰 쪽).
같은 규칙을 모든 팔에 쓴다.

팔
  s1        : s1 만 (τ1 재선택, 기존 규칙의 재현 확인용)
  s2        : s2 만
  s1∧s2     : τ1, τ2 둘 다 학습 폴드에서 선택
  s1∧s2>0   : τ2 = 0 고정(균형 가중치 ridge 의 결정경계), τ1 만 선택
  (dump) 규칙 / +KL / +gold : quartile_paired 결과 그대로 (비교용)

사용:
  CAVES_GRADER=eq_math3 python -u src/combine_stops.py \
      --s1 results/deploy/stops_L36_g3_{tgt}.json \
      --s2 results/deploy/stops_L36_g3_label3_posbal_w0_{tgt}.json \
      --targets 0.3,0.5 | tee results/deploy/combine_s1_posbal.log
"""
import argparse, json, os, sys
from bisect import bisect_left

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import _eq, GRADER, ans_at, evaluate, sign_p  # noqa: E402


def eq(a, b):
    return a is not None and b is not None and bool(_eq(a, b))


def prep(r1, r2):
    """문제 하나: 행마다 (멈추면 읽는 probe t, 그 답 정답 여부)."""
    assert r1["ex_id"] == r2["ex_id"] and r1["fold"] == r2["fold"], "두 dump 의 문제·폴드가 다름"
    assert r1["ts"] == r2["ts"], f"ex {r1['ex_id']}: 두 dump 의 행 격자가 다름"
    ps = r1["probes"]; pt = [p["t"] for p in ps]; L = r1["think_len"]
    ok_p = [eq(p["ans"], r1["gold"]) for p in ps]
    stop_t = np.full(len(r1["ts"]), np.inf); stop_ok = np.zeros(len(r1["ts"]), bool)
    for h, t in enumerate(r1["ts"]):
        k = bisect_left(pt, t)
        if k < len(ps) and pt[k] < L:
            stop_t[h] = pt[k]; stop_ok[h] = ok_p[k]
    return dict(ex_id=r1["ex_id"], fold=r1["fold"], group=r1["group"], L=L,
                s1=np.array(r1["score"]), s2=np.array(r2["score"]),
                stop_t=stop_t, stop_ok=stop_ok, base_ok=r1["base_ok"])


def run(P, idx, t1, t2):
    """idx 문제들에 (τ1, τ2) 를 적용 → (절감, 정확도 벡터, 정지 t 리스트)."""
    used = tot = 0.0; ok = []; st = []
    for i in idx:
        p = P[i]
        m = (p["s1"] > t1) & (p["s2"] > t2) & np.isfinite(p["stop_t"])
        h = int(np.argmax(m)) if m.any() else -1
        tot += p["L"]
        if h < 0:
            used += p["L"]; ok.append(p["base_ok"]); st.append(None)
        else:
            used += p["stop_t"][h]; ok.append(bool(p["stop_ok"][h])); st.append(int(p["stop_t"][h]))
    return 1 - used / tot, np.array(ok), st


def pick(P, tr, tgt, c1, c2):
    best = None
    for t1 in c1:
        for t2 in c2:
            s, ok, _ = run(P, tr, t1, t2)
            key = (s >= tgt, ok.mean() if s >= tgt else s, s)
            if best is None or key > best[0]:
                best = (key, t1, t2)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--targets", default="0.3,0.5")
    ap.add_argument("--n1", type=int, default=60, help="τ1 후보 수(학습 행 분위수)")
    ap.add_argument("--n2", type=int, default=20, help="τ2 후보 수")
    a = ap.parse_args()
    print(f"[채점] {GRADER}")

    for tg in [float(x) for x in a.targets.split(",")]:
        f1 = a.s1.replace("{tgt}", f"{int(round(tg * 100))}")
        f2 = a.s2.replace("{tgt}", f"{int(round(tg * 100))}")
        D1, D2 = json.load(open(f1)), json.load(open(f2))
        R1 = {r["ex_id"]: r for r in D1["records"]}; R2 = {r["ex_id"]: r for r in D2["records"]}
        ids = sorted(R1)
        P = [prep(R1[e], R2[e]) for e in ids]
        N = len(P); folds = sorted({p["fold"] for p in P})
        base_ok = np.array([p["base_ok"] for p in P])
        q = lambda key, idx, n: np.unique(np.quantile(np.concatenate([P[i][key] for i in idx]),
                                                      np.linspace(0.5, 0.999, n)))
        arms = {"s1": [None] * N, "s2": [None] * N, "s1∧s2": [None] * N, "s1∧s2>0": [None] * N}
        chosen = {k: [] for k in arms}
        for f in folds:
            tr = [i for i in range(N) if P[i]["fold"] != f]
            te = [i for i in range(N) if P[i]["fold"] == f]
            c1, c2 = q("s1", tr, a.n1), q("s2", tr, a.n2)
            cfg = {"s1": (c1, [-np.inf]), "s2": ([-np.inf], q("s2", tr, a.n1)),
                   "s1∧s2": (c1, np.r_[-np.inf, 0.0, c2]), "s1∧s2>0": (c1, [0.0])}
            for k, (C1, C2) in cfg.items():
                t1, t2 = pick(P, tr, tg, C1, C2)
                chosen[k].append((t1, t2))
                _, _, st = run(P, te, t1, t2)
                for i, s in zip(te, st):
                    arms[k][i] = s

        # 평가는 quartile_paired.evaluate 로 (dump 팔과 같은 채점·절감 계산)
        EX = [dict(think_len=R1[e]["think_len"], fin=R1[e]["fin"], pred=R1[e]["pred"],
                   gold=R1[e]["gold"], probes=R1[e]["probes"]) for e in ids]
        res = {}
        for k, st in arms.items():
            res[k] = evaluate(EX, st)
        for k, key in (("(dump) 규칙", "stop_rule"), ("(dump) +KL", "stop_kl"), ("(dump) +gold", "stop_gold")):
            res[k] = evaluate(EX, [R1[e][key] for e in ids])
        grp = np.array([p["group"] for p in P])
        print("\n" + "=" * 96)
        print(f"목표 {tg:.0%}   n={N}   베이스 {base_ok.mean():.1%}   (s2 = {os.path.basename(f2)})")
        print("=" * 96)
        print(f"  {'팔':<14}{'정확도':>8}{'절감':>8}   손실 A·B·C   고침   vs s1 (짝)          vs (dump)+KL (짝)")
        ok_s1, ok_kl = res["s1"][1], res["(dump) +KL"][1]
        for k, (s, ok) in res.items():
            loss = "·".join(str(int(np.sum(base_ok & ~ok & (grp == g)))) for g in "ABC")
            fix = int(np.sum(~base_ok & ok))
            a1, b1 = int(np.sum(ok & ~ok_s1)), int(np.sum(~ok & ok_s1))
            a2, b2 = int(np.sum(ok & ~ok_kl)), int(np.sum(~ok & ok_kl))
            print(f"  {k:<14}{ok.mean():8.1%}{s:8.1%}   {loss:<12} {fix:>3}   "
                  f"{a1:>3}:{b1:<3} p={sign_p(a1, b1):.3g}{'':<4} {a2:>3}:{b2:<3} p={sign_p(a2, b2):.3g}")
        print("  짝비교 a:b = 이 팔만 맞힘 : 상대만 맞힘. 절감이 다른 팔끼리의 정확도 비교는 절감 차이를 같이 볼 것")
        for k in ("s1∧s2", "s1∧s2>0"):
            print(f"  [{k}] 폴드별 (τ1, τ2): " + "  ".join(f"({t1:+.2f},{t2:+.2f})" for t1, t2 in chosen[k]))


if __name__ == "__main__":
    main()