#!/usr/bin/env python3
"""
LEACE detector: PCA 를 없애거나 차원을 높이면 나아지나 (2026-12-30, CPU)

고정: ridge, commit 전 −1 / 후 +1, 임계값 0 (0 은 안 본 문제에서 잰 전/후 평균의 한가운데), MATH 5폴드, AIME 는 MATH 모델 그대로
바꾸는 것
  차원     : PCA 256 / 512 / 1024 / 2048 (성분마다 분산 1로 맞춤, 기존과 같음) / 없음(표준화한 4096차원 그대로)
  지우는 것: LEACE(상대위치 전부) / 조건부(commit 전끼리·후끼리의 상대위치만) / 조건부+길이(거기에 log 전체 길이도)
ridge 의 세기 alpha 는 학습 문제의 25% 를 떼어 '안 본 문제'의 오차로 고른다.
  기존 RidgeClassifierCV 는 행을 하나씩 빼서 고르는데, 같은 문제의 이웃 행이 남아 있어 차원이 높을수록 alpha 를 너무 작게 고를 수 있다.
  '기존 재현' 팔만 RidgeClassifierCV 를 쓴다. LEACE PCA256 의 예전 값(위치 통제 AUC 0.645)이 나와야 정상이다.

읽는 값
  신호비 d' = (commit 후 평균 − 전 평균) / 문제 안에서 점수가 흔들리는 폭. 점수에 어떤 수를 곱해도 변하지 않는다.
              1행 = 지금 점수, 8행·16행 = 최근 점수의 평균. 저장된 조건부 L36 PCA256 은 0.92 / 1.53 / 1.62 였다
  위치 통제 AUC, commit 후 점수와 길이의 순위상관(0 에 가까울수록 길이를 안 읽음), commit 전/후 점수 > 0 비율
  위치상관 = commit 전끼리·후끼리 잰 점수와 상대위치의 순위상관. MATH 에서 맞춘 LEACE 는 AIME 위치를 거의 못 지운다는 팀 결과(R² 0.36)가 있어서,
             차원을 바꿨을 때 AIME 에서 위치가 얼마나 되살아나는지 본다
확인 규칙 : '4행 연속' = 최근 4행이 모두 > 0,  '평균 8행' / '평균 16행' = 최근 평균 > 0 (최소 8행이 쌓인 뒤)

사전 판정 (결과를 보기 전에 고정). 주 비교 = 조건부 · PCA 없음 · 평균 8행. 나머지는 탐색용
  ① 차원 효과: 문제 안 AUC 가 조건부 PCA256 보다 높다 (문제 단위 부트스트랩 95% 구간의 아래쪽 > 0)
  ② MATH    : KL 검증기에서, 확인을 같은 수 이상 하는 간격 방식 중 가장 적게 확인하는 것보다
              정확도가 1%p 넘게 낮지 않고 절감 차의 95% 구간 아래쪽 > 0
  ③ AIME    : 이상적 검증기에서 같은 비교로 절감이 1%p 넘게 낮지 않다
  '평균 8행'은 MATH 의 저장된 점수를 보고 골랐다. 그래서 ② 만으로는 확인이 아니고 ③ 이 필요하다
이상적 검증기 = 답이 끝까지 유지되는 지점만 받는 가상의 검증기. 확인 시점의 질만 재는 비교용이다.

사용 (저장소 최상위)
  CAVES_GRADER=eq_math3 python -u src/leace_dim.py data/sig_para500.jsonl \\
      --aime-dir <AIME 폴더> | tee results/diagnose/leace_dim.log
  다른 층: --layer 18 --dump results/diagnose/leace_dim_L18.npz (AIME 는 L36 만 있어서 --aime-dir 를 뺀다)
"""
import argparse, json, os, sys, time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeClassifierCV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import GRADER, evaluate, label3_rows, load_kl, load_layer, position_concept, sign_p  # noqa: E402
from transfer_aime import build_EX, pos_auc, row_labels  # noqa: E402
from vector_len import center, ideal_kl, len_corr, pos_rate  # noqa: E402
from zero_rule import POOL, every, fires_of, play  # noqa: E402

ALPHAS = 10.0 ** np.arange(1, 8)
ERASE = ("LEACE", "조건부", "조건부+길이")
INTERVALS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60)


def gram(A, rows, mu, sd, w, C=None, chunk=8192):
    """표준화한 X 의 X'WX, X'Ww-합 등. w=None 이면 가중 없음. C 는 (행, q) 행렬 → X'WC."""
    d = A.shape[1]; G = np.zeros((d, d)); XC = np.zeros((d, C.shape[1]))
    for s in range(0, len(rows), chunk):
        X = (A[rows[s:s + chunk]].astype(np.float64) - mu) / sd; c = C[s:s + chunk]
        if w is not None:
            q = np.sqrt(w[s:s + chunk])[:, None]; X *= q; c = c * q
        G += X.T @ X; XC += X.T @ c
    return G, XC


def solve(T, G, g, m, W, sy, alpha):
    """가중 ridge (절편 포함). T: 표준화 X → 특징 (None 이면 그대로). 반환: 특징 공간의 beta, 절편"""
    K = G - np.outer(m, m) / W; K = K.copy(); K[np.diag_indices_from(K)] += alpha
    b = cho_solve(cho_factor(K, lower=True, overwrite_a=True, check_finite=False), g - m * sy / W, check_finite=False)
    return b, (sy - m @ b) / W


def train(EX, tr, A, idx, dims, seed, log, erase=ERASE, ref=True, errs=None):
    """한 폴드. 반환: 점수 함수(원시 X → (행, 팔)), 팔 이름"""
    R, ys, w, _, rp, _ = label3_rows(EX, tr, idx, None, 1, "example", 0)
    rows = np.concatenate(R)[:, 0].astype(np.int64); y01 = ys[0].astype(int); y = y01 * 2.0 - 1; n = len(y)
    own = {int(r): i for i in tr for r in EX[i]["rows"]}; pid = np.array([own[int(r)] for r in rows])
    mu, sq = np.zeros(A.shape[1]), np.zeros(A.shape[1])
    for s in range(0, n, 8192):
        mu += A[rows[s:s + 8192]].astype(np.float64).sum(0) / n
    for s in range(0, n, 8192):
        sq += ((A[rows[s:s + 8192]].astype(np.float64) - mu) ** 2).sum(0) / n
    sd = np.sqrt(sq); sd[sd == 0] = 1.0
    C = position_concept(rp); Lg = np.log([EX[i]["think_len"] for i in pid])[:, None]
    within = lambda M: M - np.stack([M[y01 == 0].mean(0), M[y01 == 1].mean(0)])[y01]
    con = [C - C.mean(0), within(C), within(np.concatenate([C, (Lg - Lg.mean()) / Lg.std()], 1))]
    S, ZC = gram(A, rows, mu, sd, None, np.concatenate(con, 1)); S /= n; ZC /= n
    ZC = np.split(ZC, np.cumsum([c.shape[1] for c in con])[:-1], 1)
    yy = np.stack([y, np.ones(n)], 1)
    Ga, ga = gram(A, rows, mu, sd, w, yy)
    pr = np.random.default_rng(seed + 100).permutation(sorted(set(pid.tolist()))); v = np.isin(pid, pr[:len(pr) // 4])
    Gv, gv = gram(A, rows[v], mu, sd, w[v], yy[v])
    Wa, Wv, sa, sv = w.sum(), w[v].sum(), w @ y, w[v] @ y[v]; yv2 = w[v] @ y[v] ** 2
    ev, V = eigh(S, check_finite=False); ev, V = ev[::-1], V[:, ::-1]
    B, b0, names = [], [], []
    for d in dims:
        for e, zc in zip(ERASE, ZC):
            if e not in erase:
                continue
            if d:                                                # PCA d, 성분마다 분산 1 → LEACE 는 직교 투영
                k = min(d, int((ev > 1e-10 * ev[0]).sum())); T = V[:, :k] / np.sqrt(ev[:k]); U, s, _ = np.linalg.svd(T.T @ zc, full_matrices=False)
                U = U[:, s > 1e-10 * s.max()]; T = T - (T @ U) @ U.T
            else:                                                # 표준화 공간에서 LEACE: r(x) = x − W⁺ P W x
                ok = ev > 1e-8 * ev[0]; Vo, r = V[:, ok], np.sqrt(ev[ok]); U, s, _ = np.linalg.svd((Vo / r) @ (Vo.T @ zc), full_matrices=False)
                U = U[:, s > 1e-10 * s.max()]; T = np.eye(len(ev)) - ((Vo / r) @ (Vo.T @ U)) @ ((Vo * r) @ (Vo.T @ U)).T
            P = lambda G, g: (T.T @ G @ T, T.T @ g)
            GA, gA = P(Ga, ga); GV, gV = P(Gv, gv); err = []
            for al in ALPHAS:
                b, c = solve(T, GA - GV, gA[:, 0] - gV[:, 0], gA[:, 1] - gV[:, 1], Wa - Wv, sa - sv, al)
                err.append((yv2 - 2 * (b @ gV[:, 0] + c * sv) + b @ GV @ b + 2 * c * (b @ gV[:, 1]) + c * c * Wv) / Wv)
            al = ALPHAS[int(np.argmin(err))]; b, c = solve(T, GA, gA[:, 0], gA[:, 1], Wa, sa, al)
            nm = f"{e} {'PCA' + str(d) if d else 'PCA없음'}"; names.append(nm); B.append(T @ b); b0.append(c); log.setdefault(nm, []).append(f"{al:.0e}({min(err):.3f})")
            if errs is not None:
                errs[nm] = float(min(err))
            if ref and d == dims[0] and e == "LEACE":
                Z = np.concatenate([((A[rows[s:s + 8192]].astype(np.float64) - mu) / sd @ T).astype(np.float32) for s in range(0, n, 8192)])
                m = RidgeClassifierCV(alphas=(1e1, 1e2, 1e3, 1e4, 1e5)).fit(Z, y01, sample_weight=w)
                names.append(f"기존 재현 LEACE PCA{d}"); B.append(T @ m.coef_.ravel()); b0.append(float(m.intercept_[0])); log.setdefault(names[-1], []).append(f"{m.alpha_:.0e}")
    B, b0 = np.stack(B, 1), np.array(b0)
    return (lambda X: (X.astype(np.float64) - mu) / sd @ B + b0), names


def trail(s, k):
    """최근 k행 평균. 8행이 쌓이기 전에는 발화하지 않는다."""
    c = np.cumsum(np.r_[0.0, s]); i = np.arange(len(s)); a = np.maximum(i - k + 1, 0)
    return np.where(i >= min(k, 8) - 1, (c[i + 1] - c[a]) / (i - a + 1), -1.0)


RULES = {"4행 연속": POOL["최소4"], "평균 8행": lambda s: trail(s, 8), "평균 16행": lambda s: trail(s, 16)}


def snr(S, lab, k):
    g, v = [], []
    for s, l in zip(S, lab):
        m = trail(s, k) if k > 1 else s; ok = np.arange(len(s)) >= (min(k, 8) - 1 if k > 1 else 0); a, b = m[(l == 0) & ok], m[(l == 1) & ok]
        if len(a) > 4 and len(b) > 4:
            g.append(b.mean() - a.mean()); v.append((a.var() + b.var()) / 2)
    return np.mean(g) / np.sqrt(np.mean(v)) if g else float("nan")


def own_auc(S, lab):
    """문제마다 commit 후 행 점수가 전 행보다 높을 확률. 전/후 행이 각각 5개 이상인 문제만, 아니면 nan."""
    out = []
    for s, l in zip(S, lab):
        a, b = np.sort(s[l == 0]), s[l == 1]
        out.append((np.searchsorted(a, b, "left") + np.searchsorted(a, b, "right")).mean() / 2 / len(a) if len(a) > 4 and len(b) > 4 else np.nan)
    return np.array(out)


def load_conf(path):
    """clean confidence: log(1 − 첫 토큰 확률). 작을수록(−12 → −14) 더 엄격하다."""
    C = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l); C[r["ex_id"]] = {p["t"]: float(np.log(max(1 - p["p_top"], 1e-12))) for p in r["points"]}
    return C


def cls_pos(EX, S, lab):
    """문제마다 commit 전/후 안에서 점수와 토큰 위치의 순위상관. (전 평균, 후 평균)"""
    out = [[], []]
    for e, s, l in zip(EX, S, lab):
        for g in (0, 1):
            m = l == g
            if m.sum() > 9:
                out[g].append(spearmanr(s[m], np.arange(m.sum()))[0])
    return [float(np.nanmean(o)) if o else float("nan") for o in out]


def report(name, EX, SC, KL, thr, main, ref, extra=()):
    N = len(EX); L = np.array([e["think_len"] for e in EX], float); lab = [row_labels(e) for e in EX]; q4 = np.argsort(np.argsort(L)) * 4 // N
    rng = np.random.default_rng(0); BI = rng.integers(0, N, (4000, N)); _, base = evaluate(EX, [None] * N)
    ideal = KL is None; K, th = (ideal_kl(EX), .5) if ideal else (KL, thr)
    print("\n" + "=" * 150 + f"\n[{name}] 문제 {N}  베이스 {base.mean()*100:.1f}%  임계값 0   검증기: {'이상적 (비교용)' if ideal else 'KL'}\n" + "=" * 150)
    print(f"  {'detector':<26}위치통제AUC  문제안AUC  {'기준('+ref+')과의 차 [95%]':<40}신호비 1/8/16행      >0 비율 전/후   위치상관 전/후   길이상관  commit 후 점수(길이 4등분)")
    OA = {k: own_auc(S, lab) for k, S in SC.items()}; first = None
    for k, S in SC.items():
        ok = ~np.isnan(OA[k]); d = OA[k][ok] - OA[ref][ok]; bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1); lo, hi = np.quantile(bs, [.025, .975])
        r = pos_rate(EX, S); c, v = len_corr(EX, S); g = cls_pos(EX, S, lab); first = lo > 0 if k == main else first
        print(f"  {k:<26}{pos_auc(EX, S)[2]:.3f}        {np.nanmean(OA[k]):.3f}      {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{'':<16}{snr(S, lab, 1):.2f} / {snr(S, lab, 8):.2f} / {snr(S, lab, 16):.2f}    "
              f"{r[0]*100:3.0f}% / {r[1]*100:3.0f}%    {g[0]:+.2f} / {g[1]:+.2f}    {c:+.2f}     " + " ".join(f"{x:+.2f}" for x in v), flush=True)
    pts = [[p["t"] for p in e["probes"] if p["t"] < e["think_len"]] for e in EX]
    used = lambda s, x: np.array([l if t is None else t for t, l in zip(s, L)]) + np.asarray(x, float)

    for vi, (vn, K, th) in enumerate([("이상적" if ideal else "KL", K, th)] + list(extra)):
        table(EX, SC, K, th, vn, main, ideal, first, vi == 0, pts, used, L, q4, BI)


def table(EX, SC, K, th, vn, main, ideal, first, judge, pts, used, L, q4, BI):
    def run(F):
        s, x, n = play(EX, F, K, th); q, ok = evaluate(EX, s, x); return used(s, x), ok, n, q
    PER = {k: run([every(k)(p) for p in pts]) for k in INTERVALS}
    print(f"\n  [검증기 {vn}] 간격 방식: " + "  ".join(f"{k}문단 {r[1].mean()*100:.1f}/{r[3]*100:.1f}/{r[2].mean():.1f}회" for k, r in PER.items()))
    print(f"\n  {'확인 시점 (점수 > 0)':<38}{'정확도':>7}{'절감':>8}{'확인':>8}   {'확인(길이 4등분)':<26}비슷한 확인 횟수의 간격 방식과 비교")
    for k, S in SC.items():
        for rn, f in RULES.items():
            u, ok, n, q = run([fires_of(e, f(s)) for e, s in zip(EX, S)])
            c = [j for j in PER if PER[j][2].mean() >= n.mean()]; c = min(c, key=lambda j: PER[j][2].mean()) if c else 1
            u0, ok0, n0, q0 = PER[c]; d = u0 - u; lo, hi = np.quantile(d[BI].sum(1) / L[BI].sum(1), [.025, .975]); p1, p2 = int((ok & ~ok0).sum()), int((~ok & ok0).sum())
            star = judge and k == main and rn == "평균 8행"; v = [ok.mean() >= ok0.mean() - .01, d.sum() / L.sum() >= -.01 if ideal else lo > 0]
            print(f"  {'★' if star else ' '} {k+' · '+rn:<36}{ok.mean()*100:6.1f}%{q*100:7.1f}%{n.mean():7.1f}   " + " ".join(f"{n[q4==j].mean():5.1f}" for j in range(4))
                  + f"   vs {c}문단({n0.mean():.1f}회) 정확도 {p1}:{p2} p={sign_p(p1,p2):.2g}, 절감 {d.sum()/L.sum()*100:+.1f}%p [{lo*100:+.1f}, {hi*100:+.1f}]"
                  + (f"  → {'통과' if all(v) else '미통과'}" + ("" if ideal else f" / 차원 효과 ① {'통과' if first else '미통과'}") if star else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--aime-dir", default=None); ap.add_argument("--aime-kl", default=None); ap.add_argument("--layer", type=int, default=36)
    ap.add_argument("--dims", default="256,512,1024,2048,0", help="0 = PCA 없음. 첫 값이 기준")
    ap.add_argument("--kl", default="results/vnoise/vnoise_curve.jsonl"); ap.add_argument("--kl-cell", default="18|2"); ap.add_argument("--kl-thr", type=float, default=8.339333769905948e-08)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--dump", default="results/diagnose/leace_dim.npz")
    a = ap.parse_args(); t0 = time.time(); dims = [int(x) for x in a.dims.split(",")]
    print(f"[채점] {GRADER}")
    if GRADER != "grade2.eq_math3":
        sys.exit("CAVES_GRADER=eq_math3 를 붙여서 실행할 것")
    if a.aime_dir and a.layer != 36:
        sys.exit("AIME 덤프는 L36 뿐이다. --aime-dir 를 빼고 실행할 것")
    H, ex, tt = load_layer(a.out, a.layer); rows = [json.loads(l) for l in open(a.out) if l.strip()]
    ri = {int(e): np.where(ex == e)[0] for e in np.unique(ex)}; EX = build_EX(rows, ri, {k: tt[v] for k, v in ri.items()}); N = len(EX)
    EXa, Ha = [], None
    if a.aime_dir:
        d = a.aime_dir; ra = [json.loads(l) for l in open(f"{d}/aime_greedy.jsonl") if l.strip()]; ix = json.load(open(f"{d}/hidden_index.json")); bl, r2, t2, off = [], {}, {}, 0
        for r in ra:
            k = r["ex_id"]; X = np.load(f"{d}/hidden/{k}.npy"); t = np.asarray(ix[k]["t"]); assert X.shape == (len(t), H.shape[1]), f"{k}: npy {X.shape} vs t {len(t)}"
            bl.append(X); r2[k] = np.arange(off, off + len(X)); t2[k] = t; off += len(X)
        Ha = np.concatenate(bl); del bl; EXa = build_EX(ra, r2, t2)
    idx = np.arange(len(ex), dtype=np.float64)[:, None]; assert len(ex) < 2 ** 24
    folds = np.array_split(np.random.default_rng(a.seed).permutation(N), a.folds); SC, SA, log = {}, {}, {}
    for fi, te in enumerate(folds):
        tes = set(te.tolist()); f, names = train(EX, [i for i in range(N) if i not in tes], H, idx, dims, a.seed + fi, log)
        for i in te:
            s = f(H[EX[i]["rows"]])
            for j, nm in enumerate(names):
                SC.setdefault(nm, [None] * N)[i] = s[:, j]
        for i, e in enumerate(EXa):
            s = f(Ha[e["rows"]]) / a.folds
            for j, nm in enumerate(names):
                SA.setdefault(nm, [0.0] * len(EXa))[i] = SA[nm][i] + s[:, j] if nm in SA else s[:, j]
        print(f"  fold {fi} 완료 ({time.time()-t0:.0f}s)", flush=True)
    print("\n  [alpha] 폴드별로 고른 값 (괄호 = 안 본 문제의 오차, 1.0 이면 못 배운 것)")
    for k, v in log.items():
        print(f"    {k:<26} " + "  ".join(v))
    center(EX, SC, folds, SA if EXa else None)
    os.makedirs(os.path.dirname(a.dump) or ".", exist_ok=True)
    pk = lambda E, S, p: {p + "ex_id": np.concatenate([np.full(len(e["ts"]), str(e["ex_id"])) for e in E]), p + "t": np.concatenate([e["ts"] for e in E]),
                          **{p + "score_" + k.replace(" ", "_"): np.concatenate(v).astype(np.float32) for k, v in S.items()}}
    np.savez_compressed(a.dump, **pk(EX, SC, ""), **(pk(EXa, SA, "aime_") if EXa else {}))
    big = "PCA없음" if 0 in dims else f"PCA{max(dims)}"; mn, rf = f"조건부 {big}", f"조건부 PCA{dims[0]}"
    report(f"MATH L{a.layer}, 폴드 밖 점수", EX, SC, load_kl(a.kl, a.kl_cell), a.kl_thr, mn, rf,
           [(f"clean confidence {x}, 참고용", load_conf(a.kl), x) for x in (-12, -8)])
    if EXa:
        report("AIME, MATH 에서 배운 모델 그대로", EXa, SA, load_kl(a.aime_kl, a.kl_cell) if a.aime_kl else None, a.kl_thr, mn, rf)
    print(f"\n[dump] {a.dump}\n총 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
