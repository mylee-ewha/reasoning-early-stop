#!/usr/bin/env python3
"""
MATH → AIME 전이 시험 (2026-12-22). GPU 불필요(CPU, 메모리 ~6GB).

질문
  MATH 에서 학습·τ 까지 고정한 detector 를 길이 분포가 다른 AIME(캡 32k)에 그대로 쓰면
  (1) 점수의 '순서'는 전이되는가  → 위치 통제 AUC (임계 불필요)
  (2) MATH 에서 고른 τ 가 AIME 에서도 목표 절감·정확도를 내는가  → 보정(calibration)
  그리고 위치를 지운 detector(+t) 가 s1(진행도를 h 에서 읽음)보다 (2)에서 덜 어긋나는가.

절차 (모든 MATH 쪽 숫자는 out-of-fold)
  1. MATH 5폴드. 폴드마다 detector 를 학습 → 그 폴드의 시험 문제 점수(OOF).
     AIME 점수 = 5개 폴드 모델 점수의 평균(어느 모델도 AIME 를 안 봄).
  2. +t 팔: MATH OOF 행에서 로지스틱([점수, log(1+t)] → label3) 을 맞춘다(combine_time 과 같은 방식).
  3. τ: MATH OOF 에서 목표 절감률에 가장 가까운 값(pick_best, quartile_paired 와 동일). 고정해서 AIME 에 적용.
  4. 참고 팔 'AIME τ': 같은 점수로 τ 만 AIME 에서 다시 고름(배포 불가, 보정 상한).
     MATH τ 와 AIME τ 의 차이 = 보정 실패분, AIME τ 와 오라클의 차이 = 순서(표현) 실패분.

detector
  s1      : commit ±K 행 0/1 (기존)
  l3      : label3 ridge (example 가중)
  rel     : label3 + LEACE(상대위치 10구간 one-hot + 상대위치) 후 ridge
  relabs  : rel 개념 + log t 까지 지운 뒤 ridge
  dimrel  : rel 소거 후 위치 균형 평균 차이(학습 없음)

사용 (저장소 최상위에서):
  CAVES_GRADER=eq_math3 python -u src/transfer_aime.py data/sig_para500.jsonl \
      --aime-dir /home2/yejin/aime150 --targets 0.3,0.5 \
      --dump results/transfer/transfer_aime.json | tee results/transfer/transfer_aime.log
"""
import argparse, json, os, sys

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import (_eq, GRADER, ans_at, commit_of, load_layer, label3_rows,  # noqa: E402
                             position_concept, leace_fit, diffmeans_posbal, rule_stops,
                             pick_best, evaluate, sign_p)

DETS = ["s1", "l3", "rel", "relabs", "dimrel"]


def grp(e):
    return "A" if e["commit"] is not None else ("B" if not e["fin"] else "C")


def build_EX(rows_j, row_index, ts_of):
    """rows_j: 문제 레코드 목록. row_index[ex_id] = H 의 행 번호 배열, ts_of[ex_id] = 그 행들의 t."""
    C = commit_of(rows_j)
    EX = []
    for r in rows_j:
        eid = r["ex_id"]
        if eid not in row_index or not r.get("probes"):
            continue
        EX.append(dict(ex_id=eid, rows=row_index[eid], ts=np.asarray(ts_of[eid]),
                       think_len=int(r["think_len"]), fin=bool(r.get("fin", True)),
                       pred=r.get("pred"), gold=r["gold"],
                       probes=sorted(r["probes"], key=lambda p: p["t"]), commit=C.get(eid)))
    return EX


def row_labels(e):
    """행별 label3 (1 꼬리 / 0 다른 답 / −1 무시). label3_rows 와 같은 정의."""
    from bisect import bisect_left
    ps = e["probes"]; pt = [p["t"] for p in ps]
    R = e["pred"] if e["fin"] else ans_at(ps, e["think_len"])
    safe = [R is not None and p["ans"] is not None and bool(_eq(p["ans"], R)) for p in ps]
    j = len(ps)
    while j > 0 and safe[j - 1]:
        j -= 1
    tail = pt[j] if j < len(ps) else None
    lab = np.full(len(e["ts"]), -1)
    for h, t in enumerate(e["ts"]):
        k = bisect_left(pt, int(t))
        if k >= len(ps):
            continue
        if tail is not None and pt[k] >= tail:
            lab[h] = 1
        elif not safe[k]:
            lab[h] = 0
    return lab


def s1_rows(EX, idx, H, K):
    Xs, ys = [], []
    for i in idx:
        e = EX[i]
        if e["commit"] is None:
            continue
        j = int(np.searchsorted(e["ts"], e["commit"]))
        if j < K or j + K > len(e["rows"]):
            continue
        lo, hi = e["rows"][j - K], e["rows"][j + K - 1] + 1
        if hi - lo != 2 * K:
            continue
        Xs.append(H[lo:hi].astype(np.float32)); ys.append(np.r_[np.zeros(K), np.ones(K)])
    return np.concatenate(Xs), np.concatenate(ys)


def fit_pre(X, npc, seed):
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    pc = PCA(int(min(npc, Z.shape[0] - 1, Z.shape[1])), random_state=seed).fit(Z)
    Z = pc.transform(Z)
    sc2 = StandardScaler().fit(Z)
    pre = lambda Xr: sc2.transform(pc.transform(sc.transform(Xr)))
    return pre, sc2.transform(Z)


def train_fold(EX, tr, H, a, seed):
    """한 폴드의 detector 들 → {이름: 행렬 X(raw) → 점수 함수}"""
    out = {}
    # s1
    X, y = s1_rows(EX, tr, H, a.K)
    pre, Z = fit_pre(X, a.pca, seed)
    clf = RidgeClassifierCV(alphas=(1e1, 1e2, 1e3, 1e4, 1e5)).fit(Z, y)
    out["s1"] = lambda Xr, p=pre, c=clf: c.decision_function(p(Xr))
    # label3 계열 (전처리 공유)
    Xs, ys, w, _, rp, ta = label3_rows(EX, tr, H, None, a.label3_stride, "example", 0)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    pre, Z = fit_pre(X, a.pca, seed)
    del X
    clf = RidgeClassifierCV(alphas=(1e1, 1e2, 1e3, 1e4, 1e5)).fit(Z, y, sample_weight=w)
    out["l3"] = lambda Xr, p=pre, c=clf: c.decision_function(p(Xr))
    for name, tabs in (("rel", None), ("relabs", ta)):
        er, *_ = leace_fit(Z, position_concept(rp, tabs))
        Ze = er(Z)
        c = RidgeClassifierCV(alphas=(1e1, 1e2, 1e3, 1e4, 1e5)).fit(Ze, y, sample_weight=w)
        out[name] = lambda Xr, p=pre, e_=er, c_=c: c_.decision_function(e_(p(Xr)))
        if name == "rel":
            d, _ = diffmeans_posbal(Ze, y, w, rp)
            out["dimrel"] = lambda Xr, p=pre, e_=er, d_=d: e_(p(Xr)) @ d_
    return out


def pos_auc(EX, S, nbins=10):
    """(원 AUC, 위치만 AUC, 위치 통제 AUC). 꼬리(1) vs 다른 답(0), 상대위치 nbins 구간 안 AUC 의 가중평균."""
    s, y, r = [], [], []
    for e, sc in zip(EX, S):
        lab = row_labels(e); m = lab >= 0
        s.append(sc[m]); y.append(lab[m]); r.append(e["ts"][m] / max(e["think_len"], 1))
    s, y, r = map(np.concatenate, (s, y, r))
    raw = roc_auc_score(y, s); posonly = roc_auc_score(y, r)
    b = np.minimum((r * nbins).astype(int), nbins - 1)
    num = den = 0.0
    for k in range(nbins):
        m = b == k
        if len(np.unique(y[m])) < 2:
            continue
        wk = min((y[m] == 1).sum(), (y[m] == 0).sum())
        num += wk * roc_auc_score(y[m], s[m]); den += wk
    return raw, posonly, num / den


def fit_time_logit(EX, S):
    """[점수, log(1+t)] → label3, 예제마다 가중합 1, 클래스 균형 (combine_time 과 같음)."""
    X, y, w = [], [], []
    for e, sc in zip(EX, S):
        lab = row_labels(e); m = lab >= 0
        if not m.any():
            continue
        X.append(np.stack([sc[m], np.log1p(e["ts"][m].astype(float))], 1))
        y.append(lab[m]); w.append(np.full(m.sum(), 1.0 / m.sum()))
    X, y, w = map(np.concatenate, (X, y, w))
    ss = StandardScaler().fit(X)
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(ss.transform(X), y, sample_weight=w * len(w))
    f = lambda e, sc: lr.decision_function(ss.transform(np.stack([sc, np.log1p(e["ts"].astype(float))], 1)))
    return f, lr.coef_.ravel()


def fit_t_only(EX):
    X, y, w = [], [], []
    for e in EX:
        lab = row_labels(e); m = lab >= 0
        if not m.any():
            continue
        X.append(np.log1p(e["ts"][m].astype(float))[:, None]); y.append(lab[m]); w.append(np.full(m.sum(), 1.0 / m.sum()))
    X, y, w = map(np.concatenate, (X, y, w))
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y, sample_weight=w * len(w))
    return lambda e: lr.decision_function(np.log1p(e["ts"].astype(float))[:, None])


def cands_of(S, n=160):
    v = np.concatenate([s for s in S if len(s)])
    return list(np.unique(np.quantile(v, np.linspace(0, 1, n)))) + [np.inf]


def losses(EX, ok, base):
    out = {"A": 0, "B": 0, "C": 0}
    for e, o, b in zip(EX, ok, base):
        if b and not o:
            out[grp(e)] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="MATH data/sig_para500.jsonl")
    ap.add_argument("--aime-dir", required=True)
    ap.add_argument("--layer", type=int, default=36)
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label3-stride", type=int, default=1)
    ap.add_argument("--targets", default="0.3,0.5")
    ap.add_argument("--dump", default=None)
    a = ap.parse_args()
    TG = [float(x) for x in a.targets.split(",")]
    print(f"[채점] {GRADER}")

    # ── MATH
    H, ex_all, tt_all = load_layer(a.out, a.layer)
    rows_m = [json.loads(l) for l in open(a.out)]
    ri = {int(e): np.where(ex_all == e)[0] for e in np.unique(ex_all)}
    EXm = build_EX(rows_m, ri, {k: tt_all[v] for k, v in ri.items()})

    # ── AIME: 문제별 npy 를 하나로 이어 붙인다(행 번호 오프셋)
    d = a.aime_dir
    rows_a = [json.loads(l) for l in open(f"{d}/aime_greedy.jsonl")]
    idx = json.load(open(f"{d}/hidden_index.json"))
    blocks, ria, tsa, off = [], {}, {}, len(H)
    for r in rows_a:
        k = r["ex_id"]
        arr = np.load(f"{d}/hidden/{k}.npy")
        t = np.asarray(idx[k]["t"])
        assert len(arr) == len(t) and arr.shape[1] == H.shape[1], f"{k}: npy {arr.shape} vs t {len(t)}"
        assert np.all(np.diff(t) >= 0), f"{k}: t 가 정렬 안 됨"
        blocks.append(arr); ria[k] = np.arange(off, off + len(arr)); tsa[k] = t; off += len(arr)
    Ha = np.concatenate(blocks)
    for k in ria:
        ria[k] = ria[k] - len(H)
    EXa = build_EX(rows_a, ria, tsa)

    def summary(EX, name, Hx):
        g = [grp(e) for e in EX]
        nrm = np.linalg.norm(Hx[np.concatenate([e["rows"][:: max(1, len(e["rows"]) // 20)] for e in EX])].astype(np.float32), axis=1)
        s, ok = evaluate(EX, [None] * len(EX))
        ors, _ = evaluate(EX, [e["commit"] for e in EX])
        print(f"[{name}] 문제 {len(EX)}  A{g.count('A')}/B{g.count('B')}/C{g.count('C')}  "
              f"think_len 중앙 {int(np.median([e['think_len'] for e in EX]))}  "
              f"베이스 {ok.mean()*100:.1f}%  오라클 절감 {ors*100:.1f}%  행 노름 중앙 {np.median(nrm):.1f}")
        return ok
    base_m = summary(EXm, "MATH", H)
    base_a = summary(EXa, "AIME", Ha)
    stored = np.array([bool(r["correct"]) for r in rows_a if r["ex_id"] in ria])
    fin_a = np.array([e["fin"] for e in EXa])
    print(f"  ↳ AIME 완주 문제에서 {GRADER} 와 저장된 correct 일치율 "
          f"{(base_a[fin_a] == stored[fin_a]).mean()*100:.1f}% (불일치는 채점기 차이 — 예: '73' vs '073')")

    # ── MATH 5폴드: OOF 점수 + AIME 점수(폴드 모델 평균)
    N = len(EXm)
    rg = np.random.default_rng(a.seed)
    folds = np.array_split(rg.permutation(N), a.folds)
    SM = {k: [None] * N for k in DETS}
    SA = {k: [np.zeros(len(e["rows"])) for e in EXa] for k in DETS}
    for fi, te in enumerate(folds):
        tes = set(te.tolist()); tr = [i for i in range(N) if i not in tes]
        fs = train_fold(EXm, tr, H, a, a.seed + fi)
        for k, f in fs.items():
            for i in te:
                SM[k][i] = f(H[EXm[i]["rows"]].astype(np.float32))
            for j, e in enumerate(EXa):
                SA[k][j] += f(Ha[e["rows"]].astype(np.float32)) / a.folds
        print(f"  fold {fi} 완료", flush=True)

    # ── (1) 순서 전이: 위치 통제 AUC
    print("\n" + "=" * 96)
    print("(1) 점수 순서 — 꼬리 vs 다른 답, 행 단위 AUC (원 / 위치만 / 위치 통제)")
    print("=" * 96)
    print(f"  {'detector':8s} │ {'MATH (OOF)':^26s} │ {'AIME (MATH 모델)':^26s}")
    for k in DETS:
        m = pos_auc(EXm, SM[k]); x = pos_auc(EXa, SA[k])
        print(f"  {k:8s} │ {m[0]:.3f}  {m[1]:.3f}  {m[2]:.3f}     │ {x[0]:.3f}  {x[1]:.3f}  {x[2]:.3f}")

    # ── (2) 배포: MATH τ 고정 vs AIME τ
    ARMS = [("t", None)] + [(k, k) for k in DETS] + [(k + "+t", k) for k in DETS]
    score_m, score_a, coefs = {}, {}, {}
    ft = fit_t_only(EXm)
    score_m["t"] = [ft(e) for e in EXm]; score_a["t"] = [ft(e) for e in EXa]
    for k in DETS:
        score_m[k], score_a[k] = SM[k], SA[k]
        f, c = fit_time_logit(EXm, SM[k]); coefs[k] = c
        score_m[k + "+t"] = [f(e, s) for e, s in zip(EXm, SM[k])]
        score_a[k + "+t"] = [f(e, s) for e, s in zip(EXa, SA[k])]
    print("\n  로지스틱 계수(표준화, MATH OOF): " +
          "  ".join(f"{k}+t[s={c[0]:+.2f}, t={c[1]:+.2f}]" for k, c in coefs.items()))

    dump = {"targets": {}}
    for tg in TG:
        print("\n" + "=" * 118)
        print(f"(2) 목표 {tg*100:.0f}%  — τ 는 MATH OOF 에서 고정 │ AIME 베이스 {base_a.mean()*100:.1f}%")
        print("=" * 118)
        print(f"  {'팔':10s} │ {'MATH OOF':^15s} │ {'AIME, MATH τ':^30s} │ {'AIME, AIME τ (참고)':^24s} │ vs s1 (AIME)   vs t (AIME)")
        res = {}
        for name, _ in ARMS:
            Sm, Sa = score_m[name], score_a[name]
            cm = cands_of(Sm)
            tau = pick_best(EXm, tg, cm, lambda E, c, S=Sm: rule_stops(E, S, c))
            sm, okm = evaluate(EXm, rule_stops(EXm, Sm, tau))
            st_a = rule_stops(EXa, Sa, tau)
            sa, oka = evaluate(EXa, st_a)
            tau2 = pick_best(EXa, tg, cands_of(Sa), lambda E, c, S=Sa: rule_stops(E, S, c))
            sa2, oka2 = evaluate(EXa, rule_stops(EXa, Sa, tau2))
            fired = np.mean([s is not None and s < e["think_len"] for s, e in zip(st_a, EXa)])
            res[name] = dict(tau=float(tau), math=(sm, okm.mean()), aime=(sa, oka), aime_tau=(sa2, oka2.mean()),
                             fired=fired, stops=st_a)
        for name, _ in ARMS:
            r = res[name]; sa, oka = r["aime"]; L = losses(EXa, oka, base_a)
            pair = lambda o: (int(np.sum(oka & ~o)), int(np.sum(~oka & o)))
            v1 = pair(res["s1"]["aime"][1]); vt = pair(res["t"]["aime"][1])
            print(f"  {name:10s} │ {r['math'][1]*100:5.1f}% / {r['math'][0]*100:4.1f}% │ "
                  f"{oka.mean()*100:5.1f}% / {sa*100:5.1f}%  발화 {r['fired']*100:3.0f}%  손실 {L['A']}·{L['B']}·{L['C']} │ "
                  f"{r['aime_tau'][1]*100:5.1f}% / {r['aime_tau'][0]*100:5.1f}% │ "
                  f"{v1[0]:3d}:{v1[1]:<3d} p={sign_p(*v1):<7.3g} {vt[0]:3d}:{vt[1]:<3d} p={sign_p(*vt):.3g}")
        dump["targets"][str(tg)] = {n: dict(tau=r["tau"], math_sav=r["math"][0], math_acc=r["math"][1],
                                            aime_sav=r["aime"][0], aime_acc=float(r["aime"][1].mean()),
                                            aime_tau_sav=r["aime_tau"][0], aime_tau_acc=r["aime_tau"][1],
                                            fired=r["fired"],
                                            stops={e["ex_id"]: s for e, s in zip(EXa, r["stops"])})
                                    for n, r in res.items()}
    print("\n읽는 법")
    print("  · (1) AIME 위치 통제 AUC 가 MATH 와 비슷하면 '순서'는 전이된다.")
    print("  · (2) MATH τ 의 AIME 절감이 목표에서 크게 벗어나면 보정 실패. AIME τ 열과의 정확도 차이가 보정 실패의 비용.")
    print("  · 소거 팔(+t)이 s1 보다 MATH τ 에서 덜 어긋나면 그게 위치 불변성의 기여. t 자체도 캡 8k→32k 로 분포가 바뀐다는 점에 유의.")
    print("  · 짝비교 a:b = 이 팔만 맞힘 : 상대만 맞힘 (AIME 150문제, 같은 문제끼리). 절감이 다른 팔끼리는 정확도만 비교하지 말 것.")
    if a.dump:
        os.makedirs(os.path.dirname(a.dump) or ".", exist_ok=True)
        json.dump(dump, open(a.dump, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(f"[dump] {a.dump}")


if __name__ == "__main__":
    main()