#!/usr/bin/env python3
"""
위치 제거 detector 벡터 + pooling > 0 + 4행 연속 + KL 검증기 (2026-12-29, CPU)

점수 하나 대신 detector 여러 개의 점수 벡터를 만들고, 모은 값이 > 0 인지 본다.
모든 detector 는 commit 전 = −1, 후 = +1 로 배운 ridge 라서 0 이 두 상태의 한가운데다. 고르는 임계값은 없다.
단, 학습 문제의 한가운데가 안 본 문제에서는 어긋날 수 있어 안 본 문제에서 잰 한가운데를 0 으로 맞춘다 (center).
절감·정확도·확인 횟수는 보지 않는다.

위치 지우기 두 종류
  LEACE       : 상대위치와 상관된 방향을 모두 지운다. commit 자체가 뒤쪽에 몰려 있어서 commit 신호도 함께 지워질 수 있다
  조건부LEACE : commit 전 행끼리, 후 행끼리 비교했을 때의 위치 차이만 지운다. commit 전/후 차이는 남긴다 (학습 라벨만 사용)
벡터 두 종류 (둘 다 조건부LEACE 로 위치를 지운 뒤)
  구간5 : 진행률(상대위치) 5구간마다 그 구간의 행만으로 배운 detector 5개 (L36). 한 구간 안에서는 위치 차이가 작다.
          쓸 때는 현재 진행률을 모르는 채 5개를 모두 적용한다
  층별  : 덤프에 있는 층마다 따로 배운 detector
모으는 법
  중앙 > 0 = 과반이 commit 이라고 봄 (주 비교)   최소 > 0 = 전부 동의
  평균 > 0 = 대조군. 같은 층의 선형 detector 를 평균내면 다시 선형 detector 하나가 된다.
             중앙이 평균과 같으면 '벡터'가 필요했다고 말할 수 없다
단일 detector 비교: L36 의 LEACE·조건부LEACE·posbal, L27+L36 의 LEACE·조건부LEACE

이상적 검증기 (AIME 에만 출력) = 답이 그 뒤로 끝까지 유지되는 지점(A 는 commit 이후, B 는 캡 답의 꼬리)만 받아 주는 가상의 검증기.
  '확인 시점을 얼마나 잘 고르나'만 따로 재려는 비교용이다. 배포할 수 없으므로 성능으로 보고하지 않는다

사전 판정 기준 (hidden state 결과를 보기 전에 고정). 나머지 줄은 탐색용
  주 비교 = MATH 는 '층별 중앙', AIME 는 '조건부LEACE L36' (AIME 는 L36 만 있다)   보조 = '구간5 중앙'
  비교 상대 = 문단 간격 1~8 중, 문제당 확인을 이 팔 이상 하는 것 가운데 가장 적게 확인하는 간격
  MATH 통과 = 4행 연속 + KL 에서 셋 모두
    ① 위치 의존(commit 전 점수와 t 의 순위상관) 절댓값 ≤ 0.15
    ② 정확도가 비교 상대보다 1%p 넘게 낮지 않다
    ③ 절감이 비교 상대보다 크다 (문제 단위 부트스트랩 95% 구간의 아래쪽 > 0)
  AIME 통과 = 이상적 검증기에서 '3문단마다'보다 확인이 적고 절감이 1%p 넘게 낮지 않다

사용 (저장소 최상위)
  CAVES_GRADER=eq_math3 python -u src/vector_pool.py data/sig_para500.jsonl \\
      --aime-dir <AIME 폴더> | tee results/diagnose/vector_pool.log
  AIME 덤프에는 L36 만 있어서 층별과 L27+L36 은 MATH 에서만 나온다. AIME KL 이 있으면 --aime-kl (vnoise_curve 와 같은 형식)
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

NB = 5                      # 진행률 구간 수
POOLS = {"평균": lambda x: x.mean(1), "중앙": lambda x: np.median(x, 1), "최소": lambda x: x.min(1)}


def ridge(Z, y, w):
    return RidgeClassifierCV(alphas=ALPHAS).fit(Z, y, sample_weight=w)


def train(EX, tr, getX, idx, npc, seed, full, note=False):
    """한 폴드. full 이면 LEACE·posbal·구간5, 아니면 LEACE 만. 반환 {이름: 원시 X → 점수(행) 또는 (행, detector 수)}"""
    R, y, w, _, rp, _ = label3_rows(EX, tr, idx, None, 1, "example", 0)      # idx 를 넣어 행 번호만 받는다
    rows = np.concatenate(R)[:, 0].astype(np.int64); y = y[0]
    pre, Z = make_pre(getX(rows), npc, seed)
    C = position_concept(rp); er, *_ = leace_fit(Z, C); c1 = ridge(er(Z), y, w)
    Cy = C - np.stack([C[y == 0].mean(0), C[y == 1].mean(0)])[y.astype(int)]   # commit 전/후 각각 안에서의 위치만
    ec, *_ = leace_fit(Z, Cy); Zc = ec(Z); c0 = ridge(Zc, y, w)
    out = {"LEACE": lambda X: c1.decision_function(er(pre(X))), "조건부LEACE": lambda X: c0.decision_function(ec(pre(X)))}
    if not full:
        return out
    R2, y2, w2, *_ = label3_rows(EX, tr, idx, None, 1, "posbal", 0)
    at = {int(r): j for j, r in enumerate(rows)}
    k = np.array([at[int(r)] for r in np.concatenate(R2)[:, 0]]); c2 = ridge(Z[k], y2[0], w2)
    out["posbal"] = lambda X: c2.decision_function(pre(X))
    b = np.minimum((rp * NB).astype(int), NB - 1); cs = []
    for q in range(NB):
        m = b == q; wq = w[m].copy(); yq = y[m]; n1, n0 = int((yq == 1).sum()), int((yq == 0).sum())
        if note:
            print(f"    진행률 {q*100//NB:>2}~{(q+1)*100//NB}%: 학습 행 commit 후 {n1:,} / 전 {n0:,}")
        assert min(n1, n0) >= 10, f"진행률 구간 {q}: commit 전/후 행이 {n0}/{n1}개뿐이라 배울 수 없다"
        wq[yq == 1] /= wq[yq == 1].sum(); wq[yq == 0] /= wq[yq == 0].sum(); wq *= m.sum() / wq.sum()
        cs.append(ridge(Zc[m], yq, wq))
    out["구간5"] = lambda X: (lambda z: np.stack([c.decision_function(z) for c in cs], 1))(ec(pre(X)))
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
    F = {f"{k}문단마다": [every(k)(p) for p in pts] for k in range(1, 9)}
    F["길이 1.5배마다"] = [grow(1.5)(p) for p in pts]; per = [f"{k}문단마다" for k in range(1, 9)]
    for nm, S in SC.items():
        for pn, lab in (("지금", ">0"), ("최소4", ">0, 4행 연속")):
            F[f"{nm} {lab}"] = [fires_of(e, POOL[pn](s)) for e, s in zip(EX, S)]
    print("\n" + "=" * 140)
    print(f"[{name}] 문제 {N}  A {sum(grp(e)=='A' for e in EX)}  think_len 중앙 {int(np.median(L)):,}  베이스 {base.mean()*100:.1f}%   임계값 = 0 고정")
    print("=" * 140)
    for nm, S in SC.items():
        u = pos_auc(EX, S); r = pos_rate(EX, S)
        print(f"  {nm:<20} AUC 원 {u[0]:.3f} / 위치 통제 {u[2]:.3f}   위치 의존 {drift(EX, S):+.2f}   점수>0 비율: commit 전 {r[0]*100:.0f}% / 후 {r[1]*100:.0f}%")
    RES = {}
    for tag, K, th in [("검증기 없음", None, thr)] + ([("KL 검증기", KL, thr)] if KL is not None else []) + ([("이상적 검증기 (비교용)", ID, 0.5)] if crit == "AIME" else []):
        print(f"\n  ── {tag} ──   확인·절감의 네 값은 길이 4등분(짧음 → 긺)")
        print(f"  {'확인 시점':<28}{'정확도':>7}{'절감':>8}{'확인':>7}    {'확인(길이별)':<26}{'절감(길이별)'}")
        for k, f in F.items():
            if K is None and k in per + ["길이 1.5배마다"]:
                continue
            s, x, n = play(EX, f, K, th); q, ok = evaluate(EX, s, x)
            sv = [evaluate([EX[i] for i in J], [s[i] for i in J], [x[i] for i in J])[0] for J in (np.where(qs == j)[0] for j in range(4))]
            RES[tag[:2], k] = (s, q, ok, n)
            print(f"  {k:<28}{ok.mean()*100:6.1f}%{q*100:7.1f}%{n.mean():7.1f}    " + " ".join(f"{n[qs==j].mean():5.1f}" for j in range(4))
                  + "    " + " ".join(f"{v*100:5.1f}%" for v in sv), flush=True)
    if crit == "MATH" and KL is not None:
        rng = np.random.default_rng(0); B = rng.integers(0, N, (4000, N)); used = lambda s: np.array([l if t is None else t for t, l in zip(s, L)])
        print("\n  ── 사전 판정 (KL 검증기, >0 + 4행 연속) ──")
        for nm, S in SC.items():
            s, q, ok, n = RES["KL", f"{nm} >0, 4행 연속"]
            c = [k for k in per if RES["KL", k][3].mean() >= n.mean()]; c = min(c, key=lambda k: RES["KL", k][3].mean()) if c else per[0]
            s0, q0, ok0, n0 = RES["KL", c]; d = used(s0) - used(s); b = d[B].sum(1) / L[B].sum(1); lo, hi = np.quantile(b, [.025, .975])
            p1, p2 = int((ok & ~ok0).sum()), int((~ok & ok0).sum()); r = drift(EX, S)
            v = [abs(r) <= .15, ok.mean() >= ok0.mean() - .01, lo > 0]
            print(f"  {nm:<20} vs {c}({n0.mean():.1f}회): ① 위치 의존 {r:+.2f} {'O' if v[0] else 'X'}  ② 정확도 {ok.mean()*100:.1f} vs {ok0.mean()*100:.1f}% ({p1}:{p2} p={sign_p(p1,p2):.2g}) {'O' if v[1] else 'X'}"
                  f"  ③ 절감 차 {d.sum()/L.sum()*100:+.1f}%p [{lo*100:+.1f}, {hi*100:+.1f}] {'O' if v[2] else 'X'}  → {'통과' if all(v) else '미통과'}")
    if crit == "AIME":
        print("\n  ── 사전 판정 (이상적 검증기, >0 + 4행 연속, 상대 = 3문단마다) ──")
        for nm in SC:
            s, q, ok, n = RES["이상", f"{nm} >0, 4행 연속"]; _, q0, _, n0 = RES["이상", "3문단마다"]
            v = [n.mean() < n0.mean(), q >= q0 - .01]
            print(f"  {nm:<20} 확인 {n.mean():.1f} vs {n0.mean():.1f} {'O' if v[0] else 'X'}   절감 {q*100:.1f}% vs {q0*100:.1f}% {'O' if v[1] else 'X'}  → {'통과' if all(v) else '미통과'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--aime-dir", default=None); ap.add_argument("--aime-kl", default=None)
    ap.add_argument("--kl", default="results/vnoise/vnoise_curve.jsonl"); ap.add_argument("--kl-cell", default="18|2")
    ap.add_argument("--kl-thr", type=float, default=8.339333769905948e-08)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", default="results/diagnose/vector_pool.npz")
    a = ap.parse_args(); t0 = time.time()
    print(f"[채점] {GRADER}")
    if GRADER != "grade2.eq_math3":
        sys.exit("CAVES_GRADER=eq_math3 를 붙여서 실행할 것 (배포 결과와 같은 채점기)")
    q = a.out + ".dumpinfo.json"
    LAY = [l for l in (json.load(open(q))["dump_layers"] if os.path.exists(q) else (9, 18, 27, 31, 35, 36))]
    assert 27 in LAY and 36 in LAY, f"L27, L36 이 필요하다. 덤프 층: {LAY}"
    H = {}; H[36], ex, tt = load_layer(a.out, 36); H[27], e27, _ = load_layer(a.out, 27); assert np.array_equal(ex, e27)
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
    SC, SA, VEC, VA, PL = {}, {}, {}, {}, {}
    jobs = [((36,), 256), ((27, 36), 512)] + [((l,), 256) for l in LAY if l != 36]
    for lay, npc in jobs:
        for l in lay:
            if l not in H:
                H[l] = load_layer(a.out, l)[0]
        fn = "+".join(f"L{l}" for l in lay); full = lay == (36,)
        getX = lambda r: np.concatenate([H[l][r].astype(np.float32) for l in lay], 1)
        for fi, te in enumerate(folds):
            tes = set(te.tolist())
            for m, f in train(EX, [i for i in range(N) if i not in tes], getX, idx, npc, a.seed + fi, full, fi == 0).items():
                S = VEC.setdefault(m, [None] * N) if m == "구간5" else (SC if len(lay) > 1 or full else PL).setdefault(f"{m} {fn}", [None] * N)
                for i in te:
                    S[i] = np.asarray(f(getX(EX[i]["rows"])), float)
                if EXa and full:
                    T = (VA if m == "구간5" else SA).setdefault(m if m == "구간5" else f"{m} {fn}", [0.0] * len(EXa))
                    for j, e in enumerate(EXa):
                        v = np.asarray(f(Ha[e["rows"]].astype(np.float32)), float)
                        T[j] = T[j] + v / a.folds
        print(f"  {fn} 완료 ({time.time()-t0:.0f}s)", flush=True)
        if len(lay) == 1 and lay[0] not in (27, 36):
            del H[lay[0]]                                       # 메모리 절약
    print()
    center(EX, SC, folds, SA); center(EX, PL, folds); center(EX, VEC, folds, VA); PL.update(SC)
    VEC["층별"] = [np.stack([PL[f"조건부LEACE L{l}"][i] for l in LAY], 1) for i in range(N)]
    print("\n[층 하나씩] 위치 통제 AUC (LEACE / 조건부LEACE): " + "  ".join(f"L{l} " + "/".join(f"{pos_auc(EX, PL[f'{m} L{l}'])[2]:.3f}" for m in ("LEACE", "조건부LEACE")) for l in LAY))
    pooled(EX, SC, VEC)
    if EXa:
        pooled(EXa, SA, VA)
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
