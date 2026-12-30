#!/usr/bin/env python3
"""
위치 제거 detector 가 '문제 난이도(길이)'를 읽는 문제 고치기 (2026-12-30, CPU). vector_pool.py 의 후속.

vector_pool.py 에서 본 것
  조건부LEACE L36 의 commit 후 평균 점수는 긴 문제일수록 낮다 (MATH 길이와 순위상관 −0.72, 가장 긴 1/4 은 평균이 0 아래).
  그래서 긴 AIME 에서는 commit 후에도 점수 > 0 인 행이 37% 뿐이다.
  위치(= t / 전체 길이)를 지우면 '같은 진행률에서 이미 commit 한 문제 = 쉬운 문제'라는 지름길이 남기 때문으로 본다 (가설).

팔
  LEACE            상대위치를 모두 지움
  조건부           commit 전/후 각각 안에서의 상대위치만 지움
  조건부+길이      거기에 log(전체 길이)도 지움
  문제안+길이      위와 같이 지운 뒤, 학습 때 문제마다 (전 평균 + 후 평균)/2 를 빼서 문제끼리의 차이로는 배우지 못하게 함
                   전/후 행이 모두 있는 문제만 학습에 쓴다
전체 길이는 학습할 때만 쓴다. 배포할 때는 필요 없다. 0 은 안 본 문제에서 잰 commit 전/후 평균의 한가운데 (center).
층별 최소 > 0 = 저장된 모든 층의 detector 가 commit 이라고 볼 때만 확인 (4행 연속 없이).

사전 판정 (결과를 보기 전에 고정). 비교 상대 = 문단 간격 1~60 중 문제당 확인을 이 팔 이상 하는 것 가운데 가장 적게 확인하는 간격
  공통  : ⓛ commit 후 평균 점수와 길이의 순위상관 절댓값 ≤ 0.3   (지름길이 없어졌나)
  MATH  : '층별 최소 (조건부+길이) > 0' + KL 이 정확도 −1%p 이내, 절감 차의 95% 구간 아래쪽 > 0
          층별 최소는 MATH 를 보고 고른 것이라 MATH 통과만으로는 확인이 아니다
  AIME  : '조건부+길이 L36 > 0, 4행 연속' 이 이상적 검증기에서 비교 상대보다 절감이 1%p 넘게 낮지 않다
이상적 검증기 = 답이 끝까지 유지되는 지점만 받는 가상의 검증기. 확인 시점의 질만 재는 비교용이고 배포 성능이 아니다.

사용 (저장소 최상위)
  CAVES_GRADER=eq_math3 python -u src/vector_len.py data/sig_para500.jsonl \\
      --aime-dir <AIME 폴더> | tee results/diagnose/vector_len.log
"""
import argparse, json, os, sys, time

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeClassifierCV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import (GRADER, evaluate, label3_rows, leace_fit, load_kl, load_layer,  # noqa: E402
                             position_concept, sign_p)
from transfer_aime import build_EX, grp, pos_auc, row_labels  # noqa: E402
from diagnose_stop import ALPHAS, make_pre  # noqa: E402
from loss_velocity import tail_start  # noqa: E402
from zero_rule import POOL, every, fires_of, grow, play  # noqa: E402

INTERVALS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60)
POOLS = {"중앙": lambda x: np.median(x, 1), "최소": lambda x: x.min(1)}
ARMS = ("LEACE", "조건부", "조건부+길이", "문제안+길이")


def ridge(Z, y, w):
    return RidgeClassifierCV(alphas=ALPHAS).fit(Z, y, sample_weight=w)


def train(EX, tr, getX, idx, npc, seed):
    """한 폴드. 반환 {팔: 원시 X → 점수}"""
    R, ys, w, _, rp, ta = label3_rows(EX, tr, idx, None, 1, "example", 0)     # idx 를 넣어 행 번호만 받는다
    rows = np.concatenate(R)[:, 0].astype(np.int64); y = ys[0]
    own = {int(r): i for i in tr for r in EX[i]["rows"]}; pid = np.array([own[int(r)] for r in rows])
    pre, Z = make_pre(getX(rows), npc, seed)
    within = lambda C: C - np.stack([C[y == 0].mean(0), C[y == 1].mean(0)])[y.astype(int)]
    C = position_concept(rp); Lg = np.log([EX[i]["think_len"] for i in pid])[:, None]; Lg = (Lg - Lg.mean()) / Lg.std()
    out = {}

    def add(name, er, Zt, yt, wt):
        c = ridge(Zt, yt, wt); out[name] = lambda X: c.decision_function(er(pre(X)))
    e1 = leace_fit(Z, C)[0]; add("LEACE", e1, e1(Z), y, w)
    e2 = leace_fit(Z, within(C))[0]; add("조건부", e2, e2(Z), y, w)
    e3 = leace_fit(Z, within(np.concatenate([C, Lg], 1)))[0]; Z3 = e3(Z); add("조건부+길이", e3, Z3, y, w)
    keep = np.zeros(len(y), bool); D = Z3.copy()
    for i in np.unique(pid):
        m = pid == i; p, q = m & (y == 1), m & (y == 0)
        if p.any() and q.any():
            D[m] -= (Z3[p].mean(0) + Z3[q].mean(0)) / 2; keep |= m
    add("문제안+길이", e3, D[keep], y[keep], w[keep])
    return out


def center(EX, D, folds, DA=None):
    """0 을 '안 본 문제에서 commit 전 평균과 후 평균의 한가운데'로 맞춘다. 학습 문제에서의 한가운데는 행 수가 적은
    쪽을 외워서 어긋날 수 있다. 폴드마다 나머지 폴드의 점수로만 재고, AIME 에는 MATH 전체의 값을 그대로 쓴다."""
    lab = [row_labels(e) for e in EX]
    mean = lambda S, J, c: np.mean([S[i][lab[i] == c].mean(0) for i in J if (lab[i] == c).any()], 0)
    print("  [0 의 위치] 안 본 문제의 평균 점수: commit 전 / 후 → 한가운데 (이 값을 빼서 0 으로 맞춘다)")
    for k, S in D.items():
        J = range(len(EX)); a, b = mean(S, J, 0), mean(S, J, 1); f = lambda x: " ".join(f"{v:+.2f}" for v in np.atleast_1d(x))
        print(f"    {k:<20} {f(a)} / {f(b)} → {f((a+b)/2)}")
        if DA is not None and k in DA:
            DA[k] = [v - (a + b) / 2 for v in DA[k]]
        new = list(S)
        for te in folds:
            tes = set(te.tolist()); J = [i for i in range(len(EX)) if i not in tes]; m = (mean(S, J, 0) + mean(S, J, 1)) / 2
            for i in te:
                new[i] = S[i] - m
        D[k] = new


def len_corr(EX, S):
    """commit 후 평균 점수와 전체 길이의 순위상관, 길이 4등분별 commit 후 평균 점수."""
    lab = [row_labels(e) for e in EX]; J = [i for i in range(len(EX)) if (lab[i] == 1).any()]
    v = np.array([S[i][lab[i] == 1].mean() for i in J]); L = np.array([EX[i]["think_len"] for i in J]); q = np.argsort(np.argsort(L)) * 4 // len(J)
    return spearmanr(v, L)[0], [v[q == k].mean() for k in range(4)]


def pos_rate(EX, S):
    """A 문제에서 점수 > 0 인 행 비율: commit 전 / 후 (문제 평균)."""
    r = [((s[e["ts"] < e["commit"]] > 0).mean(), (s[e["ts"] >= e["commit"]] > 0).mean()) for e, s in zip(EX, S)
         if e["commit"] is not None and (e["ts"] < e["commit"]).any() and (e["ts"] >= e["commit"]).any()]
    return np.mean(r, 0)


def pooled(EX, SC, VEC):
    for nm, V in VEC.items():
        c = np.corrcoef(np.concatenate(V).T); n = len(c)
        print(f"  [{nm}] detector {n}개, 서로 간 점수 상관 평균 {(c.sum()-n)/(n*(n-1)):.2f} (낮을수록 pooling 이득이 크다)")
        r = [pos_rate(EX, [v[:, j] for v in V]) for j in range(n)]
        print("      하나씩 점수>0 비율(commit 전/후): " + "  ".join(f"{a*100:.0f}/{b*100:.0f}%" for a, b in r))
        for pn, f in POOLS.items():
            SC[f"{nm} {pn}"] = [f(v) for v in V]
    return SC


def drift(EX, S):
    r = []
    for e, s in zip(EX, S):
        if e["commit"] is not None:
            m = e["ts"] < e["commit"]
            if m.sum() >= 20 and np.ptp(s[m]) > 0:
                r.append(spearmanr(s[m], e["ts"][m])[0])
    return float(np.mean(r)) if r else float("nan")


def ideal_kl(EX):
    out = {}
    for e in EX:
        T = tail_start(e)
        out[e["ex_id"]] = {p["t"]: 0.0 if T is not None and p["t"] >= T else 1.0 for p in e["probes"]}
    return out


def report(name, EX, SC, KL, thr, crit=None):
    """KL=None 이면 이상적 검증기만."""
    N = len(EX); L = np.array([e["think_len"] for e in EX]); qs = np.argsort(np.argsort(L)) * 4 // N
    _, base = evaluate(EX, [None] * N); ID = ideal_kl(EX)
    pts = [[p["t"] for p in e["probes"] if p["t"] < e["think_len"]] for e in EX]
    F = {f"{k}문단마다": [every(k)(p) for p in pts] for k in INTERVALS}
    F["길이 1.5배마다"] = [grow(1.5)(p) for p in pts]; per = [f"{k}문단마다" for k in INTERVALS]
    for nm, S in SC.items():
        for pn, lab in (("지금", ">0"), ("최소4", ">0, 4행 연속")):
            F[f"{nm} {lab}"] = [fires_of(e, POOL[pn](s)) for e, s in zip(EX, S)]
    print("\n" + "=" * 140)
    print(f"[{name}] 문제 {N}  A {sum(grp(e)=='A' for e in EX)}  think_len 중앙 {int(np.median(L)):,}  베이스 {base.mean()*100:.1f}%   임계값 = 0 고정")
    print("=" * 140)
    for nm, S in SC.items():
        u = pos_auc(EX, S); r = pos_rate(EX, S)
        print(f"  {nm:<20} AUC 원 {u[0]:.3f} / 위치 통제 {u[2]:.3f}   위치 의존 {drift(EX, S):+.2f}   점수>0 비율: commit 전 {r[0]*100:.0f}% / 후 {r[1]*100:.0f}%", end="")
        c, v = len_corr(EX, S); print(f"   commit 후 점수: 길이와 상관 {c:+.2f}, 길이 4등분 " + " ".join(f"{x:+.2f}" for x in v))
    RES = {}
    for tag, K, th in [("검증기 없음", None, thr)] + ([("KL 검증기", KL, thr)] if KL is not None else []) + ([("이상적 검증기 (비교용)", ID, 0.5)] if crit == "AIME" else []):
        print(f"\n  ── {tag} ──   확인·절감의 네 값은 길이 4등분(짧음 → 긺)")
        print(f"  {'확인 시점':<28}{'정확도':>7}{'절감':>8}{'확인':>7}    {'확인(길이별)':<26}{'절감(길이별)'}")
        for k, f in F.items():
            if K is None and k in per + ["길이 1.5배마다"]:
                continue
            s, x, n = play(EX, f, K, th); q, ok = evaluate(EX, s, x)
            sv = [evaluate([EX[i] for i in J], [s[i] for i in J], [x[i] for i in J])[0] for J in (np.where(qs == j)[0] for j in range(4))]
            RES[tag[:2], k] = (s, q, ok, n, x)
            print(f"  {k:<28}{ok.mean()*100:6.1f}%{q*100:7.1f}%{n.mean():7.1f}    " + " ".join(f"{n[qs==j].mean():5.1f}" for j in range(4))
                  + "    " + " ".join(f"{v*100:5.1f}%" for v in sv), flush=True)
    tag = "KL" if KL is not None else "이상"
    rng = np.random.default_rng(0); B = rng.integers(0, N, (4000, N))
    used = lambda s, x: np.array([l if t is None else t for t, l in zip(s, L)]) + np.asarray(x, float)
    print(f"\n  ── 비슷한 확인 횟수의 간격 방식과 비교 ({'KL 검증기' if tag == 'KL' else '이상적 검증기'}) ──   ★ = 사전에 정한 주 비교")
    for nm, S in SC.items():
        for lab in (">0", ">0, 4행 연속"):
            s, q, ok, n, x = RES[tag, f"{nm} {lab}"]
            c = [k for k in per if RES[tag, k][3].mean() >= n.mean()]; c = min(c, key=lambda k: RES[tag, k][3].mean()) if c else per[0]
            s0, q0, ok0, n0, x0 = RES[tag, c]; d = used(s0, x0) - used(s, x); b = d[B].sum(1) / L[B].sum(1); lo, hi = np.quantile(b, [.025, .975])
            p1, p2 = int((ok & ~ok0).sum()), int((~ok & ok0).sum()); r = len_corr(EX, S)[0]
            star = (crit == "MATH" and nm == "층별(조건부+길이) 최소" and lab == ">0") or (crit == "AIME" and nm == "조건부+길이 L36" and lab != ">0")
            v = [abs(r) <= .3, ok.mean() >= ok0.mean() - .01, lo > 0 if crit == "MATH" else d.sum() / L.sum() >= -.01]
            print(f"  {'★' if star else ' '} {nm+' '+lab:<34} {n.mean():5.1f}회 vs {c}({n0.mean():.1f}회): ⓛ {r:+.2f} {'O' if v[0] else 'X'}  정확도 {ok.mean()*100:.1f} vs {ok0.mean()*100:.1f}% ({p1}:{p2} p={sign_p(p1,p2):.2g}) {'O' if v[1] else 'X'}"
                  f"  절감 차 {d.sum()/L.sum()*100:+.1f}%p [{lo*100:+.1f}, {hi*100:+.1f}] {'O' if v[2] else 'X'}" + (f"  → {'통과' if all(v) else '미통과'}" if star else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--aime-dir", default=None); ap.add_argument("--aime-kl", default=None)
    ap.add_argument("--kl", default="results/vnoise/vnoise_curve.jsonl"); ap.add_argument("--kl-cell", default="18|2")
    ap.add_argument("--kl-thr", type=float, default=8.339333769905948e-08)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", default="results/diagnose/vector_len.npz")
    a = ap.parse_args(); t0 = time.time()
    print(f"[채점] {GRADER}")
    if GRADER != "grade2.eq_math3":
        sys.exit("CAVES_GRADER=eq_math3 를 붙여서 실행할 것 (배포 결과와 같은 채점기)")
    q = a.out + ".dumpinfo.json"
    LAY = [l for l in (json.load(open(q))["dump_layers"] if os.path.exists(q) else (9, 18, 27, 31, 35, 36))]
    assert 36 in LAY, f"L36 이 필요하다. 덤프 층: {LAY}"
    H = {}; H[36], ex, tt = load_layer(a.out, 36)
    rows = [json.loads(l) for l in open(a.out) if l.strip()]
    ri = {int(e): np.where(ex == e)[0] for e in np.unique(ex)}
    EX = build_EX(rows, ri, {k: tt[v] for k, v in ri.items()}); N = len(EX)
    folds = np.array_split(np.random.default_rng(a.seed).permutation(N), a.folds)
    EXa = []
    if a.aime_dir:
        d = a.aime_dir; ra = [json.loads(l) for l in open(f"{d}/aime_greedy.jsonl") if l.strip()]; ix = json.load(open(f"{d}/hidden_index.json"))
        bl, r2, t2, off = [], {}, {}, 0
        for r in ra:
            k = r["ex_id"]; A = np.load(f"{d}/hidden/{k}.npy"); t = np.asarray(ix[k]["t"])
            assert A.shape == (len(t), 4096), f"{k}: npy {A.shape} vs t {len(t)}"
            bl.append(A); r2[k] = np.arange(off, off + len(A)); t2[k] = t; off += len(A)
        Ha = np.concatenate(bl); del bl; EXa = build_EX(ra, r2, t2)
    idx = np.arange(len(ex), dtype=np.float64)[:, None]
    # label3_rows 가 float32 로 바꾸므로 행 번호가 정확히 보존되는지 확인
    assert len(ex) < 2 ** 24
    PL, SA = {}, {}
    for l in [36] + [l for l in LAY if l != 36]:
        A = H[36] if l == 36 else load_layer(a.out, l)[0]; getX = lambda r: A[r].astype(np.float32)
        for fi, te in enumerate(folds):
            tes = set(te.tolist())
            for m, f in train(EX, [i for i in range(N) if i not in tes], getX, idx, 256, a.seed + fi).items():
                S = PL.setdefault(f"{m} L{l}", [None] * N)
                for i in te:
                    S[i] = np.asarray(f(getX(EX[i]["rows"])), float)
                if EXa and l == 36:
                    T = SA.setdefault(f"{m} L36", [0.0] * len(EXa))
                    for j, e in enumerate(EXa):
                        T[j] = T[j] + np.asarray(f(Ha[e["rows"]].astype(np.float32)), float) / a.folds
        print(f"  L{l} 완료 ({time.time()-t0:.0f}s)", flush=True)
    print()
    center(EX, PL, folds, SA)
    print("\n[층 하나씩] 위치 통제 AUC: " + " | ".join(f"{m}: " + " ".join(f"L{l} {pos_auc(EX, PL[f'{m} L{l}'])[2]:.3f}" for l in LAY) for m in ARMS))
    SC = {f"{m} L36": PL[f"{m} L36"] for m in ARMS}
    VEC = {f"층별({m})": [np.stack([PL[f"{m} L{l}"][i] for l in LAY], 1) for i in range(N)] for m in ARMS[1:]}
    pooled(EX, SC, VEC)
    os.makedirs(os.path.dirname(a.dump) or ".", exist_ok=True)
    pk = lambda E, S, p: {p + "ex_id": np.concatenate([np.full(len(e["ts"]), str(e["ex_id"])) for e in E]), p + "t": np.concatenate([e["ts"] for e in E]),
                          **{p + "score_" + k.replace(" ", "_"): np.concatenate(v).astype(np.float32) for k, v in S.items()}}
    np.savez_compressed(a.dump, **pk(EX, SC, ""), **(pk(EXa, SA, "aime_") if EXa else {}),
                        **{"vec_" + k: np.concatenate(v).astype(np.float32) for k, v in VEC.items()})
    report("MATH, 폴드 밖 점수", EX, SC, load_kl(a.kl, a.kl_cell), a.kl_thr, "MATH")
    if EXa:
        report("AIME, MATH 에서 배운 모델 그대로", EXa, SA, load_kl(a.aime_kl, a.kl_cell) if a.aime_kl else None, a.kl_thr, "AIME")
    print(f"\n[dump] {a.dump}\n총 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
