#!/usr/bin/env python3
"""
절대 경계(> 0) 정지 규칙 (2026-12-29, CPU)

원칙: 임계값을 고르지 않는다. 절감 목표도, 확인 횟수 목표도 쓰지 않는다.
  detector 는 commit 전 = −1, 후 = +1 로 배우므로 두 상태의 한가운데가 0 이다. 항상 '> 0' 만 쓴다.
  절감과 확인 횟수는 결과로 나오는 값이고, 맞추지 않는다.

[A] 시간 방향으로 모으기 — 행 점수 하나가 튀어 > 0 이 되는 것을 막는다. 전부 과거 행만 쓴다
  지금      : 지금 행의 점수 > 0
  평균4 / 중앙4 / 최소4 : 최근 4행의 평균 / 중앙값 / 최솟값 > 0  (중앙 = 과반, 최소 = 전부 양수)
  중앙25%   : 지금까지 길이의 최근 25% 행의 중앙값 > 0.  창이 trace 길이에 비례해서 토큰 눈금이 없다

[B] 차원 방향으로 모으기 — L36 hidden state 의 속도 벡터 dh(4096차원, loss_velocity.py 와 같은 정의)
  원본 평균 / 중앙 / max : dh 의 4096개 값을 그대로 모아 > 0.  학습 없음
      주의: hidden state 의 각 차원은 부호에 뜻이 없다(+ 가 commit 쪽이라는 보장이 없음)
  정렬 평균 / 중앙      : 학습 폴드에서 차원마다 'commit 후에 커지나 작아지나' 부호 하나만 배워 방향을 맞춘 뒤
                          평균 / 중앙값 > 0.  중앙 > 0 은 '과반의 차원이 commit 쪽으로 움직인다'는 뜻
      값은 두 클래스 평균의 가운데를 0 으로, 표준편차를 1 로 맞춘다(학습 폴드에서만 계산)

[기준선] 4문단마다 / 길이가 1.5배 될 때마다 무조건 확인
[검증기] 발화한 지점의 KL ≤ 수치 바닥이면 멈추고, 아니면 계속 생성한다 (layer 18, c=2)

사전 판정 기준 (B 는 결과를 본 적 없음. A 는 저장된 점수로 먼저 돌려 봤으므로 확인용)
  B 의 팔이 detector 로 살아남으려면 +KL 에서
    ① 정확도가 두 기준선보다 1%p 넘게 낮지 않고
    ② 문제당 확인이 '길이 1.5배마다' 이하이면서 절감이 그보다 크다
  속도로 인정하려면 추가로 ③ 원 AUC − 위치 통제 AUC 가 0.05 이하(위치에 기대지 않음)

사용 (저장소 최상위)
  CAVES_GRADER=eq_math3 python -u src/zero_rule.py data/sig_para500.jsonl \\
      --scores results/diagnose/loss_velocity.npz | tee results/diagnose/zero_rule.log
  --scores 는 loss_velocity.py 의 산출물(학습한 dh, h+dh 점수). 아직 없으면 빼고 돌려도 된다
  hidden state 없이: --from-stops results/deploy/stops_L36_g3_50.json,...
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import GRADER, _eq, ans_at, evaluate, load_kl, load_layer, snap_up  # noqa: E402
from transfer_aime import build_EX, grp, pos_auc, row_labels  # noqa: E402
from loss_velocity import dh_matrix, load_from_stops, two_windows  # noqa: E402

PROBE_COST = 15.8


# ── 시간 방향 모으기 (인과) ──────────────────────────────────────────
def last_k(s, k, f):
    return np.array([f(s[max(0, i - k + 1):i + 1]) for i in range(len(s))])


def last_frac(s, q, f):
    return np.array([f(s[int((1 - q) * (i + 1)):i + 1]) for i in range(len(s))])


POOL = {"지금": lambda s: s, "평균4": lambda s: two_windows(s, 4)[0], "중앙4": lambda s: last_k(s, 4, np.median),
        "최소4": lambda s: last_k(s, 4, np.min), "중앙25%": lambda s: last_frac(s, .25, np.median)}


# ── 차원 방향 모으기 ─────────────────────────────────────────────────
def pooled_dh(EX, D, folds):
    raw = [D[e["rows"]].astype(np.float32) for e in EX]
    valid = [np.arange(len(e["ts"])) >= 4 for e in EX]          # 앞 창이 비어 속도를 못 재는 행은 발화 금지
    out = {nm: [np.where(v, f(x), -1.0) for x, v in zip(raw, valid)] for nm, f in
           (("dh 원본 평균", lambda x: x.mean(1)), ("dh 원본 중앙", lambda x: np.median(x, 1)), ("dh 원본 max", lambda x: x.max(1)))}
    lab = [row_labels(e) for e in EX]; A = [None] * len(EX); B = [None] * len(EX)
    for te in folds:
        tes = set(int(i) for i in te); n = [0., 0.]; m = [np.zeros(D.shape[1]) for _ in "01"]; q = [np.zeros(D.shape[1]) for _ in "01"]
        for i in range(len(EX)):
            if i in tes:
                continue
            for c in (0, 1):                                    # 문제마다 클래스별 가중합 1 (label3 와 같음)
                r = raw[i][(lab[i] == c) & valid[i]]
                if len(r):
                    n[c] += 1; m[c] += r.mean(0, dtype=np.float64); q[c] += (r.astype(np.float64) ** 2).mean(0)
        mu = [m[c] / n[c] for c in (0, 1)]; var = [q[c] / n[c] - mu[c] ** 2 for c in (0, 1)]
        mid = (mu[0] + mu[1]) / 2; sd = np.sqrt((var[0] + var[1]) / 2) + 1e-6; sg = np.sign(mu[1] - mu[0])
        for i in tes:
            z = (raw[i] - mid) / sd * sg
            A[i] = np.where(valid[i], z.mean(1), -1.0); B[i] = np.where(valid[i], np.median(z, 1), -1.0)
    out["dh 정렬 평균"], out["dh 정렬 중앙"] = A, B
    return out


# ── 정지 ─────────────────────────────────────────────────────────────
def fires_of(e, s):
    """점수 > 0 인 행을 다음 probe 지점으로 올린 목록(시간순, 중복 제거)."""
    out, seen = [], set()
    for h in np.where(s > 0)[0]:
        t = snap_up(e["probes"], int(e["ts"][h]))
        if t is not None and t < e["think_len"] and t not in seen:
            seen.add(t); out.append(t)
    return out


def every(n):
    return lambda pt: [t for i, t in enumerate(pt) if (i + 1) % n == 0]


def grow(g, t0=200):
    def f(pt):
        out, nxt = [], t0
        for t in pt:
            if t >= nxt:
                out.append(t); nxt = t * g
        return out
    return f


def play(EX, FIRE, KL, thr):
    st, ex, nc = [], [], []
    for e, fs in zip(EX, FIRE):
        km = KL.get(e["ex_id"], {}) if KL is not None else None
        ch, n = None, 0
        for t in fs:
            n += 1; k = km.get(t) if km is not None else 0.0
            if k is not None and k <= thr:
                ch = t; break
        st.append(ch); nc.append(n); ex.append(PROBE_COST * (n - (ch is not None)))
    return st, ex, np.array(nc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=None)
    ap.add_argument("--from-stops", default=None)
    ap.add_argument("--scores", default=None, help="loss_velocity.py 의 .npz")
    ap.add_argument("--kl", default="results/vnoise/vnoise_curve.jsonl")
    ap.add_argument("--kl-cell", default="18|2")
    ap.add_argument("--kl-thr", type=float, default=8.339333769905948e-08, help="수치 바닥. 배포 dump 와 같은 값")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", default="results/diagnose/zero_rule.npz")
    a = ap.parse_args()
    if (a.out is None) == (a.from_stops is None):
        ap.error("data/sig_para500.jsonl 과 --from-stops 중 하나만 준다")
    print(f"[채점] {GRADER}   임계값: 모든 팔에서 > 0 (고르지 않음)   KL ≤ {a.kl_thr:.3g}")
    if not GRADER.startswith("grade2"):
        sys.exit("grade2 를 못 불러왔다. 멈춘다")
    t0 = time.time(); SC = {}
    if a.from_stops:
        for f in a.from_stops.split(","):
            EX, S, folds = load_from_stops(f)
            SC[os.path.basename(f).replace("stops_L36_g3", "").replace("_50.json", "").strip("_") or "s1"] = S
    else:
        H, ex, tt = load_layer(a.out, 36); rows = [json.loads(l) for l in open(a.out) if l.strip()]
        ri = {int(e): np.where(ex == e)[0] for e in np.unique(ex)}
        EX = build_EX(rows, ri, {k: tt[v] for k, v in ri.items()})
        folds = np.array_split(np.random.default_rng(a.seed).permutation(len(EX)), a.folds)
        D = dh_matrix(EX, H, 4); del H
        SC.update(pooled_dh(EX, D, folds)); del D
        np.savez_compressed(a.dump, ex_id=np.concatenate([np.full(len(e["ts"]), e["ex_id"]) for e in EX]),
                            t=np.concatenate([e["ts"] for e in EX]),
                            **{"score_" + k.replace(" ", "_"): np.concatenate(v).astype(np.float32) for k, v in SC.items()})
        print(f"  dh 모으기 {time.time()-t0:.0f}s → {a.dump}")
    if a.scores:
        z = np.load(a.scores); by = {}
        for i, e in enumerate(z["ex_id"]):
            by.setdefault(int(e), []).append(i)
        for k in z.files:
            if k.startswith("score_"):
                SC["학습 " + k[6:]] = [z[k][by[int(e["ex_id"])]].astype(float) for e in EX]
        assert all(np.array_equal(z["t"][by[int(e["ex_id"])]], e["ts"]) for e in EX), "점수 파일의 행이 데이터와 다르다"

    KL = load_kl(a.kl, a.kl_cell); L = np.array([e["think_len"] for e in EX]); _, base = evaluate(EX, [None] * len(EX))
    qs = np.argsort(np.argsort(L)) * 4 // len(L)
    print(f"[데이터] 문제 {len(EX)}  A {sum(grp(e)=='A' for e in EX)}  베이스 {base.mean()*100:.1f}%  KL 있는 문제 {sum(e['ex_id'] in KL for e in EX)}")
    print("\n" + "=" * 132)
    print("임계값 = 0 고정.  확인 = 문제당 검증 횟수(짧은 1/4 → 긴 1/4),  AUC = 원 / 위치 통제")
    print("=" * 132)
    print(f"  {'점수':<16}{'모으기':<9}│ {'AUC':^13} │ 검증기 없음 정확도/절감 │ +KL 정확도/절감   확인(전체)  확인(길이 4등분)        절감(길이 4등분)")

    def line(nm, pool, FIRE, auc=""):
        s0, x0, _ = play(EX, FIRE, None, 1.0); q0, o0 = evaluate(EX, s0, x0)
        s1, x1, n = play(EX, FIRE, KL, a.kl_thr); q1, o1 = evaluate(EX, s1, x1)
        sv = [evaluate([EX[i] for i in np.where(qs == j)[0]], [s1[i] for i in np.where(qs == j)[0]], [x1[i] for i in np.where(qs == j)[0]])[0] for j in range(4)]
        print(f"  {nm:<16}{pool:<9}│ {auc:^13} │ {o0.mean()*100:9.1f}% / {q0*100:5.1f}%    │ {o1.mean()*100:5.1f}% / {q1*100:5.1f}%   {n.mean():6.1f}     "
              + " ".join(f"{n[qs==j].mean():5.1f}" for j in range(4)) + "    " + " ".join(f"{x*100:5.1f}%" for x in sv), flush=True)

    for nm, f in (("4문단마다", every(4)), ("길이 1.5배마다", grow(1.5))):
        line(nm, "기준선", [f([p["t"] for p in e["probes"] if p["t"] < e["think_len"]]) for e in EX])
    for nm, S in SC.items():
        for pn, pf in POOL.items():
            P = [pf(s) for s in S]; u = pos_auc(EX, P) if max(p.max() for p in P) > min(p.min() for p in P) else (np.nan,) * 3
            line(nm, pn, [fires_of(e, p) for e, p in zip(EX, P)], f"{u[0]:.3f}/{u[2]:.3f}")
    print(f"\n총 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
