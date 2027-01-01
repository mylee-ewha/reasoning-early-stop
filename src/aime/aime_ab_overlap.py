#!/usr/bin/env python3
"""aime_ab_overlap.py — AIME A vs B hidden-state 겹침 (CPU, 10~20분).

ac_overlap.py (MATH A vs C) 를 AIME A vs B 에 맞게 옮긴 것. 설계·측정·귀무는 그대로이고,
바뀐 것은 세 가지다.
  - hidden 을 AIME 문항별 npy(/home2/yejin/aime150/hidden) + 위치 목차(hidden_index.json) 에서 읽는다
  - 비교 대상이 C 대신 B. B 안에서 세 구간을 본다
      B-맴돎 : probe 답이 가장 길게 같은 답으로 이어진 구간 (B 가 한 답을 붙잡고 맴돈 곳)
      B-꼬리 : t ≥ t_c (group_subdivide 의 꼬리 시작 = 캡 답이 끝까지 이어진 구간). MATH 의 C-settled 에 해당
      B-전체 : B 의 모든 행
  - 회의 요청대로 B 를 문항별로 따로 본다. 맴돈 정도(최장 연속 구간이 풀이에서 차지하는 비율)와 함께 표로 낸다.
    임계로 둘로 자르지 않는다 (B 27건)

질문: B 의 hidden 이 A 의 정착 후(A-post) 분포와 구분되는가?
  구분이 안 되면 → detector 가 B 를 정착한 체인처럼 볼 위험, B 를 학습에 넣어도 가를 근거가 약함
  구분이 되면   → 지금 detector 가 B 에서 거의 안 멈추는 이유가 hidden 에도 있음

세 가지 측정 (ac_overlap.py 와 같음)
  (1) Mahalanobis (PCA256, A-fit post Ledoit-Wolf): A-ref post 의 95/99 분위를 넘는 비율. 감도 점검 = A-ref pre
  (2) 현 detector 점수 (A-fit 에서 commit ±K행 0/1 ridge): AUC(A-post vs A-pre) = 감도, AUC(A-post vs B-구간)
  (3) 분리 가능성: B-구간 vs A-ref post 선형 분류, B 문항 단위 leave-one-out. 귀무 = A-ref 에서 같은 수의 문항을
      가짜 B 로 놓고 같은 절차(--perms 회)
  참고: 상대위치(t/think_len)만으로의 AUC (위치 교란 점검)

사용 (greedy group_subdivide 저장 json 이 필요)
  python -u /home/yejin/reasoning-early-stop/src/aime/aime_ab_overlap.py --groups <greedy group_subdivide json> \\
      --save /home2/yejin/aime150/ab_overlap.json | tee /home2/yejin/aime150/ab_overlap.log
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

GREEDY_RESULTS = "/home2/yejin/aime_l36_transfer32k_001/results,/home2/yejin/aime_ext32k_001/results"


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return roc_auc_score(y, np.r_[pos, neg])


def parse_int(s):
    if s is None:
        return None
    m = re.fullmatch(r"\s*0*(\d{1,3})\s*", str(s))
    if m:
        return int(m.group(1))
    return 0 if re.fullmatch(r"\s*0+\s*", str(s)) else None


def longest_run(probes):
    """같은 답(None 제외)이 가장 길게 이어진 구간: (probe 수, 시작 t, 끝 t)"""
    best, cur = (0, None, None), (0, None, None, None)
    for p in probes:
        x = parse_int(p.get("answer")) if p.get("termination") == "boxed_close" else None
        if x is not None and x == cur[3]:
            cur = (cur[0] + 1, cur[1], p["t"], x)
        else:
            cur = (1, p["t"], p["t"], x) if x is not None else (0, None, None, None)
        if cur[0] > best[0]:
            best = cur[:3]
    return best


def loo(Z, pos_ex, neg_ex, rows_of, alpha):
    """ac_overlap.loo_auc 와 같은 절차 + 문항별 점수도 돌려준다."""
    neg_ex = list(neg_ex)
    neg_folds = [neg_ex[i::len(pos_ex)] for i in range(len(pos_ex))]
    s_pos, s_neg, per = [], [], {}
    for k, pe in enumerate(pos_ex):
        tr_p = np.concatenate([rows_of[e] for e in pos_ex if e != pe])
        te_n_ex = set(neg_folds[k])
        tr_n = np.concatenate([rows_of[e] for e in neg_ex if e not in te_n_ex])
        X = np.r_[Z[tr_p], Z[tr_n]]
        y = np.r_[np.ones(len(tr_p)), np.zeros(len(tr_n))]
        w = np.r_[np.full(len(tr_p), 0.5 / len(tr_p)), np.full(len(tr_n), 0.5 / len(tr_n))]
        m = Ridge(alpha=alpha).fit(X, y, sample_weight=w * len(y))
        sp = m.predict(Z[rows_of[pe]])
        te_n = [rows_of[e] for e in te_n_ex]
        sn = m.predict(Z[np.concatenate(te_n)]) if te_n else np.array([])
        s_pos.append(sp)
        if len(sn):
            s_neg.append(sn)
        per[pe] = auc(sp, sn)
    return auc(np.concatenate(s_pos), np.concatenate(s_neg)), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True, help="greedy AIME group_subdivide 저장 json")
    ap.add_argument("--hidden-dir", default="/home2/yejin/aime150/hidden")
    ap.add_argument("--index", default="/home2/yejin/aime150/hidden_index.json")
    ap.add_argument("--results", default=GREEDY_RESULTS, help="probe 답을 읽을 greedy 결과 폴더")
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=1000.0)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--region", choices=["run", "tail", "all"], default="run", help="(3) 에 쓸 B 구간")
    ap.add_argument("--pos-band", default="", help="위치 교란 점검용: 'lo,hi' 면 상대위치 lo~hi 안의 행만 비교 (예: 0.4,0.8)")
    ap.add_argument("--abs-band", default="", help="위치 교란 점검용: 'lo,hi' 면 토큰 위치 t 가 lo~hi 인 행만 비교 (예: 12000,24000)")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    G = json.load(open(a.groups))
    rec = {x["ex_id"]: x for x in G["records"]}
    idx = json.load(open(a.index))
    A = sorted(e for e, x in rec.items() if x["group"] == "A" and e in idx)
    B = sorted(e for e, x in rec.items() if x["group"] == "B" and e in idx)
    print(f"[그룹] {a.groups}  채점기 {G.get('grader')}")
    print(f"  A {len(A)}  B {len(B)}  (C {sum(x['group'] == 'C' for x in rec.values())}개는 제외)")

    probes = {}
    for d in a.results.split(","):
        for f in glob.glob(os.path.join(d.strip(), "*.json")):
            r = json.load(open(f))
            if r["item_id"] in B:
                probes[r["item_id"]] = sorted(r["probes"], key=lambda p: p["t"])
    if len(probes) != len(B):
        raise SystemExit(f"B 문항 probe 를 다 못 찾음: {sorted(set(B) - set(probes))}")

    # hidden 읽기
    H, ex, tt, rows = [], [], [], {}
    n = 0
    for e in A + B:
        h = np.load(os.path.join(a.hidden_dir, f"{e}.npy"))
        t = np.asarray(idx[e]["t"])
        if len(h) != len(t):
            raise SystemExit(f"{e}: hidden 행 수 {len(h)} ≠ 위치 수 {len(t)}")
        H.append(h)
        tt.append(t)
        ex += [e] * len(t)
        rows[e] = np.arange(n, n + len(t))
        n += len(t)
    H, tt, ex = np.concatenate(H), np.concatenate(tt), np.array(ex)
    L = {e: rec[e]["think_len"] for e in A + B}
    print(f"  hidden {len(H):,}행 읽음")

    def split_A(e):
        r = rows[e]
        c = rec[e]["t_c"]
        return r[tt[r] < c], r[tt[r] >= c]

    perm = list(rng.permutation(A))
    A_fit, A_ref = sorted(perm[: len(A) // 2]), sorted(perm[len(A) // 2:])
    fit_rows = np.concatenate([rows[e] for e in A_fit])
    sc = StandardScaler().fit(H[fit_rows].astype(np.float32))
    pca = PCA(a.pca, svd_solver="randomized", random_state=a.seed).fit(sc.transform(H[fit_rows].astype(np.float32)))
    print(f"  PCA {a.pca}: A-fit {len(A_fit)}문항 {len(fit_rows):,}행, 설명분산 {pca.explained_variance_ratio_.sum():.1%}")
    Z = np.zeros((len(H), a.pca), np.float32)
    for s in range(0, len(H), 5000):
        Z[s:s + 5000] = pca.transform(sc.transform(H[s:s + 5000].astype(np.float32)))
    del H

    _, post_f = zip(*[split_A(e) for e in A_fit])
    pre_r, post_r = zip(*[split_A(e) for e in A_ref])
    post_f, pre_r_all, post_r_all = np.concatenate(post_f), np.concatenate(pre_r), np.concatenate(post_r)

    # B 구간
    runinfo, reg = {}, {"run": {}, "tail": {}, "all": {}}
    for e in B:
        k, t0, t1 = longest_run(probes[e])
        r = rows[e]
        runinfo[e] = dict(run_probes=k, run_frac=((t1 - t0) / L[e]) if k else 0.0,
                          tail_frac=((L[e] - rec[e]["t_c"]) / L[e]) if rec[e].get("t_c") is not None else 0.0)
        reg["run"][e] = r[(tt[r] >= t0) & (tt[r] <= t1)] if k else r[:0]
        reg["tail"][e] = r[tt[r] >= rec[e]["t_c"]] if rec[e].get("t_c") is not None else r[:0]
        reg["all"][e] = r
    # 위치 맞추기: 비교하는 행(A-ref pre/post, B 구간)을 같은 상대위치 구간으로 제한. 학습(A-fit)은 그대로
    Lrow = np.array([L[x] for x in ex])
    band = np.ones(len(tt), bool)
    if a.pos_band:
        lo, hi = (float(x) for x in a.pos_band.split(","))
        band = (tt / Lrow >= lo) & (tt / Lrow < hi)
        pre_r_all, post_r_all = pre_r_all[band[pre_r_all]], post_r_all[band[post_r_all]]
        for k in reg:
            reg[k] = {e: v[band[v]] for e, v in reg[k].items()}
        print(f"  [위치 맞춤] 상대위치 {lo:.2f}~{hi:.2f} 안의 행만 비교")
    if a.abs_band:
        lo, hi = (float(x) for x in a.abs_band.split(","))
        band &= (tt >= lo) & (tt < hi)
        pre_r_all, post_r_all = pre_r_all[band[pre_r_all]], post_r_all[band[post_r_all]]
        for k in reg:
            reg[k] = {e: v[band[v]] for e, v in reg[k].items()}
        print(f"  [위치 맞춤] 토큰 위치 {lo:,.0f}~{hi:,.0f} 안의 행만 비교")
    cat = lambda name: np.concatenate([np.zeros(0, int)] + [v for v in reg[name].values() if len(v)])
    names = {"run": "B-맴돎", "tail": "B-꼬리", "all": "B-전체"}
    print(f"  행 수: A-ref pre {len(pre_r_all):,} / post {len(post_r_all):,}  "
          + "  ".join(f"{names[k]} {len(cat(k)):,}" for k in reg))
    if len(post_r_all) == 0 or len(pre_r_all) == 0:
        raise SystemExit("[멈춤] 이 위치 구간에는 비교 기준인 A-ref 정착 전/후 행이 없음 → 구간을 넓히거나 한쪽 기준만 쓰세요")

    # (1) Mahalanobis
    lw = LedoitWolf().fit(Z[post_f])
    d = lambda i: lw.mahalanobis(Z[i])
    ref = d(post_r_all)
    q95, q99 = np.percentile(ref, [95, 99])
    out = lambda v: f"{np.mean(v > q95):6.1%} / {np.mean(v > q99):6.1%}"
    print("\n(1) Mahalanobis — A-ref post 의 95/99 분위를 넘는 비율 (분포 안이면 5% / 1%)")
    print(f"  A-ref post (기준)   {out(ref)}")
    print(f"  A-ref pre  (감도)   {out(d(pre_r_all))}   ← 여기가 5%/1% 근처면 측정에 감도 없음")
    for k in reg:
        if len(cat(k)):
            print(f"  {names[k]:<18}{out(d(cat(k)))}")

    # (2) 현 detector 점수
    Xtr, ytr = [], []
    for e in A_fit:
        r = rows[e]
        k = int(np.searchsorted(tt[r], rec[e]["t_c"]))
        lo = r[max(0, k - a.K):k]
        hi = r[k:k + a.K]
        Xtr += [lo, hi]
        ytr += [np.zeros(len(lo)), np.ones(len(hi))]
    det = Ridge(alpha=a.alpha).fit(Z[np.concatenate(Xtr)], np.concatenate(ytr))
    s = lambda i: det.predict(Z[i])
    sp, sq = s(post_r_all), s(pre_r_all)
    print("\n(2) 현 detector 점수 AUC")
    print(f"  A-post vs A-pre        {auc(sp, sq):.3f}   (감도)")
    for k in reg:
        if not len(cat(k)):
            continue
        sb = s(cat(k))
        print(f"  A-post vs {names[k]:<10}{auc(sp, sb):.3f}   │ {names[k]} vs A-pre {auc(sb, sq):.3f}   │ 점수 중앙 {np.median(sb):+.3f}")
    print(f"  점수 중앙: A-pre {np.median(sq):+.3f}  A-post {np.median(sp):+.3f}")

    # (3) 분리 가능성 + 문항 단위 귀무
    R = a.region
    pos = [e for e in B if len(reg[R][e])]
    if len(pos) < 3:
        raise SystemExit(f"{names[R]} 행이 있는 B 문항이 {len(pos)}개뿐이라 (3) 을 못 함 (--pos-band 를 넓히거나 --region 을 바꾸세요)")
    rows_of = {e: split_A(e)[1] for e in A_ref}
    rows_of = {e: v[band[v]] for e, v in rows_of.items()}
    A_use = [e for e in A_ref if len(rows_of[e])]
    rows_of.update({e: reg[R][e] for e in pos})
    obs, per = loo(Z, pos, A_use, rows_of, a.alpha)
    null = []
    for i in range(a.perms):
        fake = list(rng.choice(A_use, len(pos), replace=False))
        rest = [e for e in A_use if e not in fake]
        null.append(loo(Z, fake, rest, rows_of, a.alpha)[0])
        if (i + 1) % 20 == 0:
            print(f"  귀무 {i + 1}/{a.perms}", end="\r", flush=True)
    null = np.array(null)
    p = (1 + np.sum(null >= obs)) / (1 + len(null))
    print(f"\n(3) {names[R]} vs A-ref post 분리 (B 문항 단위 leave-one-out, B {len(pos)}문항)")
    print(f"  관측 AUC {obs:.3f}  │ 귀무(가짜 B = A 문항 {len(pos)}개) 중앙 {np.median(null):.3f}, "
          f"95% {np.percentile(null, 95):.3f}  │ p = {p:.4f}  (하한 {1 / (1 + len(null)):.4f})")

    relpos = lambda i: tt[i] / np.array([L[x] for x in ex[i]])
    print(f"\n[위치 교란 점검] 상대위치만으로 AUC({names[R]} vs A-ref post) {auc(relpos(cat(R)), relpos(post_r_all)):.3f}"
          f"  (중앙 B {np.median(relpos(cat(R))):.2f} / A {np.median(relpos(post_r_all)):.2f})")
    print(f"                토큰 위치(t)만으로 AUC {auc(tt[cat(R)], tt[post_r_all]):.3f}"
          f"  (중앙 B {np.median(tt[cat(R)]):,.0f} / A {np.median(tt[post_r_all]):,.0f} 토큰)")

    # B 문항별
    print(f"\n[B 문항별] 맴돈 정도 순. 맴돎 = 같은 답 최장 구간이 풀이에서 차지하는 비율, 꼬리 = 캡 답이 끝까지 이어진 비율")
    print(f"  {'문항':<18}{'맴돎':>6}{'꼬리':>6}{'행':>6}{'Mahal>95%':>11}{'detector 중앙':>14}{'분리 AUC':>10}")
    table = []
    for e in sorted(B, key=lambda e: -runinfo[e]["run_frac"]):
        rr = reg[R][e]
        row = dict(id=e, **runinfo[e], rows=int(len(rr)),
                   mahal95=float(np.mean(d(rr) > q95)) if len(rr) else None,
                   det_median=float(np.median(s(rr))) if len(rr) else None, loo_auc=per.get(e))
        table.append(row)
        f = lambda v, fmt: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v)
        print(f"  {e:<18}{row['run_frac']:>6.0%}{row['tail_frac']:>6.0%}{row['rows']:>6}"
              f"{f(row['mahal95'], '{:.0%}'):>11}{f(row['det_median'], '{:+.3f}'):>14}{f(row['loo_auc'], '{:.2f}'):>10}")
    rf = np.array([x["run_frac"] for x in table])
    la = np.array([np.nan if x["loo_auc"] is None else x["loo_auc"] for x in table])
    ok = np.isfinite(la)
    if ok.sum() > 3:
        rho = np.corrcoef(np.argsort(np.argsort(rf[ok])), np.argsort(np.argsort(la[ok])))[0, 1]
        print(f"  맴돈 정도와 분리 AUC 의 순위 상관 {rho:+.2f}  (+ 면 오래 맴돈 B 일수록 A 와 잘 갈림)")

    if a.save:
        json.dump(dict(groups=a.groups, region=R, obs_auc=obs, null_median=float(np.median(null)),
                       null_95=float(np.percentile(null, 95)), p=float(p), B=table),
                  open(a.save, "w"), ensure_ascii=False, indent=1)
        print(f"\n[저장] {a.save}")


if __name__ == "__main__":
    main()