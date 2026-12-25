#!/usr/bin/env python3
"""
정지 성능이 왜 떨어지나: 노이즈 / 정보 부족 / 목표 불일치 진단 (2026-12-23, CPU)

세 가설과 검사 (모두 MATH-500, 예제 단위 5폴드 OOF, label3 라벨)
  [N] 노이즈   : 행 점수가 시간에 따라 출렁여서 '처음 넘는 순간'에 오경보가 난다.
                 → 같은 점수를 과거 k행 평균(인과적, 미래 안 봄)으로 누적. k 는 1,2,4,8,16 전부 보고(고르지 않음).
  [I] 정보 부족: L36 PCA256 선형으로는 정보가 모자란다.
                 → 특징을 늘림: PCA 128/512/없음, L27+L36 결합, 같은 특징에 비선형(GBM).
  [O] 목표 불일치: 행 분류로 학습했는데 판정은 '처음 넘는 시점'으로 한다.
                 → 이산시간 위험률(hazard) 학습: 각 체인에서 꼬리 첫 행 = 1, 그 이전의 '다른 답' 행 = 0,
                   꼬리 첫 행 이후는 학습에서 뺌("아직 안 멈췄다는 조건"). 특징·정지 규칙·τ 선택은 기준과 동일.

공통 평가
  · 위치 통제 AUC: 꼬리(1) vs 다른 답(0), 상대위치 10구간 안 AUC 의 가중평균(transfer_aime.pos_auc 와 같음)
  · 정지: 점수가 τ 를 처음 넘으면 다음 probe 에서 정지. τ 는 학습 폴드에서 목표 절감에 가장 가깝게(정답 미사용)
  · 기준(base) = L36 PCA256 ridge(label3). 짝비교는 base 대비(이 팔만 맞힘 : base 만 맞힘)

사전 판정 기준 (결과 보기 전에 고정)
  [N] 노이즈   : 어떤 k 에서든 위치 통제 AUC ≥ base + 0.05, 또는 50% 정확도 짝비교 p < 0.05 로 base 보다 나음
  [I] 정보 부족: 어떤 특징 세트든 위치 통제 AUC ≥ base + 0.02 이고 50% 정확도가 base 이상
  [O] 목표 불일치: hazard 가 위치 통제 AUC 는 base 보다 높지 않은데 50% 정확도 짝비교 p < 0.05 로 나음
  셋 다 아니면: "L36 에서 이 정지 규칙으로 얻을 수 있는 건 거의 다 얻었다"(→ 보정·검증기 쪽으로)

사용 (저장소 최상위):
  CAVES_GRADER=eq_math3 python -u src/diagnose_stop.py data/sig_para500.jsonl --targets 0.3,0.5 \
      | tee results/diagnose/diagnose_stop.log
  느린 팔 빼기: --skip gbm,nopca,l27
"""
import argparse, json, os, sys, time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import GRADER, load_layer, label3_rows, rule_stops, pick_best, evaluate, sign_p  # noqa: E402
from transfer_aime import build_EX, row_labels, pos_auc, cands_of  # noqa: E402

ALPHAS = (1e1, 1e2, 1e3, 1e4, 1e5)


def make_pre(X, npc, seed):
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    if not npc:
        return (lambda Xr: sc.transform(Xr)), Z
    pc = PCA(int(min(npc, Z.shape[0] - 1, Z.shape[1])), random_state=seed).fit(Z)
    Z = pc.transform(Z)
    sc2 = StandardScaler().fit(Z)
    return (lambda Xr: sc2.transform(pc.transform(sc.transform(Xr)))), sc2.transform(Z)


def hazard_rows(EX, idx, H):
    """꼬리 첫 행 = 1, 그 이전 '다른 답' 행 = 0, 이후 행 제외. 체인마다 양·음 가중합 각 1."""
    Xs, ys, ws = [], [], []
    for i in idx:
        e = EX[i]; lab = row_labels(e)
        # 사건 = 꼬리가 실제로 시작된 probe 시점 이후 첫 행. (꼬리 probe 직전 행들도 label3 로는 1 이지만
        #  그건 '다음 probe 로 올리면 안전'이라는 뜻일 뿐 h 에는 아직 commit 이 없다 → 사건으로 쓰지 않고 제외)
        pos = np.where(lab == 1)[0]
        has = len(pos) > 0
        if has:
            ps = e["probes"]; pt = np.array([p["t"] for p in ps])
            k = np.searchsorted(pt, e["ts"][pos[0]])          # 첫 양성 행이 올라가는 probe = 꼬리 시작 probe
            t_tail = pt[min(k, len(pt) - 1)]
            after = np.where(e["ts"] >= t_tail)[0]
            has = len(after) > 0
        ev = after[0] if has else len(lab)
        neg = np.where(lab[:ev] == 0)[0]
        rows, y = list(neg), [0] * len(neg)
        if has:
            rows.append(ev); y.append(1)
        if not rows:
            continue
        y = np.array(y); w = np.zeros(len(y))
        for c in (0, 1):
            m = y == c
            if m.any():
                w[m] = 1.0 / m.sum()
        Xs.append(H[e["rows"][rows]].astype(np.float32)); ys.append(y); ws.append(w)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)


def oof_scores(EX, folds, getX, kind, npc, seed, Hs, hazard=False):
    """kind: ridge | gbm. getX(rows_idx_list) → 원시 특징. 반환: 문제별 행 점수 리스트(OOF)."""
    N = len(EX); S = [None] * N
    for fi, te in enumerate(folds):
        tes = set(te.tolist()); tr = [i for i in range(N) if i not in tes]
        if hazard:
            X, y, w = hazard_rows(EX, tr, Hs)
        elif getX is None:
            Xs, ys, w, *_ = label3_rows(EX, tr, Hs, None, 1, "example", 0)
            X, y = np.concatenate(Xs), np.concatenate(ys); del Xs
        else:   # 다른 특징(결합 층)은 행 번호로 직접 뽑는다 (label3 와 같은 라벨·가중)
            rows = []; yy = []; ww = []
            for i in tr:
                e = EX[i]; lab = row_labels(e); m = lab >= 0
                if not m.any():
                    continue
                rows.append(e["rows"][m]); yy.append(lab[m])
                wi = np.zeros(m.sum())
                for c in (0, 1):
                    mc = lab[m] == c
                    if mc.any():
                        wi[mc] = 1.0 / mc.sum()
                ww.append(wi)
            X = getX(np.concatenate(rows)); y = np.concatenate(yy); w = np.concatenate(ww)
            wp, wn = w[y == 1].sum(), w[y == 0].sum()
            w[y == 1] *= (wp + wn) / (2 * wp); w[y == 0] *= (wp + wn) / (2 * wn)
        pre, Z = make_pre(X, npc, seed + fi)
        del X
        if kind == "ridge":
            clf = RidgeClassifierCV(alphas=ALPHAS).fit(Z, y, sample_weight=w)
            f = lambda Zr: clf.decision_function(Zr)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=True,
                                                 validation_fraction=0.1, random_state=seed + fi)
            clf.fit(Z, y, sample_weight=w * len(w) / w.sum())
            f = lambda Zr: clf.decision_function(Zr)
        for i in te:
            raw = (getX(EX[i]["rows"]) if getX is not None else Hs[EX[i]["rows"]].astype(np.float32))
            S[i] = f(pre(raw))
        print(f"    fold {fi} 완료", flush=True)
    return S


def causal_mean(S, k):
    out = []
    for s in S:
        c = np.cumsum(np.r_[0.0, s])
        n = np.arange(1, len(s) + 1)
        lo = np.maximum(n - k, 0)
        out.append((c[n] - c[lo]) / (n - lo))
    return out


def stop_eval(EX, S, folds, tg):
    N = len(EX); stops = [None] * N
    for te in folds:
        tes = set(te.tolist()); tr = [i for i in range(N) if i not in tes]
        Etr = [EX[i] for i in tr]; Str = [S[i] for i in tr]
        tau = pick_best(Etr, tg, cands_of(Str), lambda E, c, SS=Str: rule_stops(E, SS, c))
        st = rule_stops([EX[i] for i in te], [S[i] for i in te], tau)
        for i, s in zip(te, st):
            stops[i] = s
    sav, ok = evaluate(EX, stops)
    return sav, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--targets", default="0.3,0.5")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--windows", default="1,2,4,8,16")
    ap.add_argument("--skip", default="", help="쉼표 구분: pca128,pca512,nopca,l27,gbm,hazard")
    a = ap.parse_args()
    skip = set(x for x in a.skip.split(",") if x)
    TG = [float(x) for x in a.targets.split(",")]
    print(f"[채점] {GRADER}")

    H36, ex_all, tt_all = load_layer(a.out, 36)
    rows_m = [json.loads(l) for l in open(a.out)]
    ri = {int(e): np.where(ex_all == e)[0] for e in np.unique(ex_all)}
    EX = build_EX(rows_m, ri, {k: tt_all[v] for k, v in ri.items()})
    N = len(EX)
    folds = np.array_split(np.random.default_rng(a.seed).permutation(N), a.folds)
    _, base_ok = evaluate(EX, [None] * N)
    print(f"[데이터] 문제 {N}, 베이스 {base_ok.mean()*100:.1f}%")

    ARMS = {}   # 이름 → (설명, OOF 점수)
    t0 = time.time()
    print("\n[I] 특징 세트별 OOF 점수 계산")
    print("  base: L36 PCA256 ridge"); ARMS["base"] = ("L36 PCA256 ridge (기준)", oof_scores(EX, folds, None, "ridge", 256, a.seed, H36))
    for npc, nm in ((128, "pca128"), (512, "pca512"), (0, "nopca")):
        if nm in skip:
            continue
        print(f"  {nm}"); ARMS[nm] = (f"L36 {'PCA'+str(npc) if npc else 'PCA 없음(4096)'} ridge", oof_scores(EX, folds, None, "ridge", npc, a.seed, H36))
    if "l27" not in skip:
        H27, ex27, _ = load_layer(a.out, 27)
        assert np.array_equal(ex27, ex_all)
        getX = lambda r: np.concatenate([H27[r].astype(np.float32), H36[r].astype(np.float32)], 1)
        print("  l27+l36"); ARMS["l27+l36"] = ("L27+L36 결합 PCA512 ridge", oof_scores(EX, folds, getX, "ridge", 512, a.seed, H36))
    if "gbm" not in skip:
        print("  gbm"); ARMS["gbm"] = ("L36 PCA256 GBM(비선형)", oof_scores(EX, folds, None, "gbm", 256, a.seed, H36))
    if "hazard" not in skip:
        print("  hazard"); ARMS["hazard"] = ("[O] L36 PCA256 ridge, hazard 학습", oof_scores(EX, folds, None, "ridge", 256, a.seed, H36, hazard=True))
    for k in [int(x) for x in a.windows.split(",")]:
        if k > 1:
            ARMS[f"mean{k}"] = (f"[N] base 점수의 과거 {k}행 평균", causal_mean(ARMS["base"][1], k))
    print(f"  (계산 {time.time()-t0:.0f}s)")

    print("\n" + "=" * 132)
    print("결과 — 위치 통제 AUC 와 정지 성능 (MATH OOF)")
    print("=" * 132)
    hdr = "  ".join(f"{int(t*100)}%: 정확도/절감   vs base" for t in TG)
    print(f"  {'팔':9s} {'설명':34s} │ 원 AUC  위치통제 │ {hdr}")
    base_res = {tg: stop_eval(EX, ARMS["base"][1], folds, tg) for tg in TG}
    base_pa = pos_auc(EX, ARMS["base"][1])
    for nm, (desc, S) in ARMS.items():
        pa = base_pa if nm == "base" else pos_auc(EX, S)
        cells = []
        for tg in TG:
            sav, ok = base_res[tg] if nm == "base" else stop_eval(EX, S, folds, tg)
            bo = base_res[tg][1]
            v = (int(np.sum(ok & ~bo)), int(np.sum(~ok & bo)))
            cells.append(f"{ok.mean()*100:5.1f}% / {sav*100:4.1f}%   " + ("—" if nm == "base" else f"{v[0]}:{v[1]} p={sign_p(*v):.3g}"))
        d = pa[2] - base_pa[2]
        print(f"  {nm:9s} {desc:34s} │ {pa[0]:.3f}   {pa[2]:.3f}{'' if nm == 'base' else f' ({d:+.3f})'} │ " + "   ".join(f"{c:28s}" for c in cells))
    print("\n읽는 법")
    print("  · 위치통제 = 상대위치 10구간 안에서만 잰 AUC(괄호는 base 대비 차이). 원 AUC 는 위치 효과 포함.")
    print("  · vs base a:b = 이 팔만 맞힘 : base 만 맞힘 (같은 문제끼리). 절감이 다르면 정확도만 비교하지 말 것.")
    print("  · 판정 기준은 파일 맨 위 docstring 참고 (결과 보기 전에 고정함).")


if __name__ == "__main__":
    main()