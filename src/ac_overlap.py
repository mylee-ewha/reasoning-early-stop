#!/usr/bin/env python3
"""
A vs C hidden-state 겹침 (L36 → StandardScaler → PCA256). GPU 불필요.

질문: C 의 "굳어 있던 구간"(마지막 probe 답 S 가 이어진 구간) h 가 A 의 commit 이후
      (A-post) 분포 안에 있는가? 안에 있으면 detector 학습을 바꿔도(노이즈 증강 등)
      C 를 가를 근거가 없다.

설계
  · A 예제를 반으로: A-fit(스케일러·PCA·공분산·detector 학습) / A-ref(기준 분포)
    → 기준 분포와 C 모두 학습에 안 쓴 행이라 같은 조건에서 비교된다
  · C = group_subdivide(eq_math3) 출력의 C 에서 --exclude(기본 14, commit_of 묶음 착시)
  · C-settled = t ≥ S 꼬리 시작 / C-all = C 전 행

세 가지 측정
  (1) Mahalanobis(PCA256, A-fit post 행 Ledoit-Wolf 공분산)
      A-ref post 의 95·99 분위를 넘는 C 행 비율. 분포 안이면 5%·1% 근처.
      감도 점검: A-ref pre 가 같은 기준으로 얼마나 넘는지 — pre 도 5% 근처면
      이 측정은 commit 전후조차 못 가르는 것이라 C 결과를 해석하지 말 것
  (2) 현 detector 점수(A-fit 에서 commit ±12행 0/1 ridge, 논문과 같은 구성)
      AUC(A-post vs A-pre) = 감도, AUC(A-post vs C-settled) = 0.5 면 detector 가 못 가름
  (3) 분리 가능성: C-settled vs A-ref post 선형 분류, C 예제 단위 leave-one-out.
      귀무 = A-ref 에서 같은 수의 예제를 뽑아 가짜 C 로 놓고 같은 절차(--perms 회).
      "C 가 아무 A 예제 묶음보다 더 잘 갈리는가" — 예제 고유성 효과를 귀무가 흡수한다
  참고: 상대위치(t/think_len)만으로의 AUC 를 같이 낸다. 이게 높으면 위치 교란

사용:
  python -u src/ac_overlap.py data/sig_para500.jsonl \
      --groups results/groups/subdivide_math500_g3.json \
      | tee results/groups/ac_overlap.log
"""
import argparse, json, os, sys

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import load_layer  # noqa: E402


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return roc_auc_score(y, np.r_[pos, neg])


def loo_auc(Z, pos_ex, neg_ex, rows_of, alpha, nfold_neg):
    """양성 예제마다 하나씩 빼고 학습. 음성 예제도 같은 수의 폴드로 나눠 같이 뺀다."""
    neg_ex = list(neg_ex)
    neg_folds = [neg_ex[i::len(pos_ex)] for i in range(len(pos_ex))]
    s_pos, s_neg = [], []
    for k, pe in enumerate(pos_ex):
        tr_p = np.concatenate([rows_of[e] for e in pos_ex if e != pe])
        te_n_ex = set(neg_folds[k])
        tr_n = np.concatenate([rows_of[e] for e in neg_ex if e not in te_n_ex])
        X = np.r_[Z[tr_p], Z[tr_n]]
        y = np.r_[np.ones(len(tr_p)), np.zeros(len(tr_n))]
        w = np.r_[np.full(len(tr_p), 0.5 / len(tr_p)), np.full(len(tr_n), 0.5 / len(tr_n))]
        m = Ridge(alpha=alpha).fit(X, y, sample_weight=w * len(y))
        s_pos.append(m.predict(Z[rows_of[pe]]))
        te_n = [rows_of[e] for e in te_n_ex]
        if te_n:
            s_neg.append(m.predict(Z[np.concatenate(te_n)]))
    return auc(np.concatenate(s_pos), np.concatenate(s_neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--groups", default="results/groups/subdivide_math500_g3.json")
    ap.add_argument("--layer", type=int, default=36)
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=1000.0)
    ap.add_argument("--K", type=int, default=12, help="detector 라벨 창(commit 전후 행 수)")
    ap.add_argument("--exclude", type=int, nargs="*", default=[14])
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    G = json.load(open(a.groups))
    print(f"[그룹] {a.groups}  채점기 {G.get('grader')}")
    rec = {x["ex_id"]: x for x in G["records"]}
    A = sorted(e for e, x in rec.items() if x["group"] == "A")
    C = sorted(e for e, x in rec.items() if x["group"] == "C" and e not in a.exclude)
    print(f"  A {len(A)}  C {len(C)} {C}  (제외 {a.exclude})")

    H, ex, tt = load_layer(a.jsonl, a.layer)
    order = np.lexsort((tt, ex))
    rows = {}
    for i in order:
        rows.setdefault(int(ex[i]), []).append(i)
    rows = {e: np.array(v) for e, v in rows.items()}
    L = {e: rec[e]["think_len"] for e in rec}

    def split_A(e):
        r = rows[e]; c = rec[e]["t_c"]
        return r[tt[r] < c], r[tt[r] >= c]

    perm = rng.permutation(A)
    A_fit, A_ref = sorted(perm[: len(A) // 2]), sorted(perm[len(A) // 2:])

    # 적합: 스케일러·PCA
    fit_rows = np.concatenate([rows[e] for e in A_fit])
    sc = StandardScaler().fit(H[fit_rows].astype(np.float32))
    pca = PCA(a.pca, svd_solver="randomized", random_state=a.seed).fit(
        sc.transform(H[fit_rows].astype(np.float32)))
    print(f"  PCA {a.pca}: A-fit {len(fit_rows):,}행, 설명분산 {pca.explained_variance_ratio_.sum():.1%}")
    use = np.concatenate([rows[e] for e in A + C])
    Z = np.zeros((len(H), a.pca), np.float32)
    for s in range(0, len(use), 5000):
        u = use[s:s + 5000]
        Z[u] = pca.transform(sc.transform(H[u].astype(np.float32)))

    pre_f, post_f = zip(*[split_A(e) for e in A_fit])
    pre_r, post_r = zip(*[split_A(e) for e in A_ref])
    post_f, pre_r_all, post_r_all = (np.concatenate(post_f), np.concatenate(pre_r),
                                     np.concatenate(post_r))
    C_set = {e: rows[e][tt[rows[e]] >= rec[e]["t_c"]] for e in C}
    C_all = {e: rows[e] for e in C}
    cs = np.concatenate(list(C_set.values()))
    ca = np.concatenate(list(C_all.values()))
    print(f"  행 수: A-ref pre {len(pre_r_all):,} / post {len(post_r_all):,}  "
          f"C-settled {len(cs):,}  C-all {len(ca):,}")

    # (1) Mahalanobis
    lw = LedoitWolf().fit(Z[post_f])
    d = lambda idx: lw.mahalanobis(Z[idx])
    ref = d(post_r_all)
    q95, q99 = np.percentile(ref, [95, 99])
    out = lambda v: f"{np.mean(v > q95):6.1%} / {np.mean(v > q99):6.1%}"
    print("\n(1) Mahalanobis — A-ref post 의 95/99 분위를 넘는 비율 (분포 안이면 5% / 1%)")
    print(f"  A-ref post (기준)   {out(ref)}")
    print(f"  A-ref pre  (감도)   {out(d(pre_r_all))}   ← 여기가 5%/1% 근처면 측정에 감도 없음")
    print(f"  C-settled           {out(d(cs))}")
    print(f"  C-all               {out(d(ca))}")
    for e in C:
        print(f"    ex {e:>3}  settled {len(C_set[e]):>3}행  {out(d(C_set[e]))}")

    # (2) 현 detector 점수
    Xtr, ytr = [], []
    for e in A_fit:
        r = rows[e]; k = int(np.searchsorted(tt[r], rec[e]["t_c"]))
        Xtr += [r[max(0, k - a.K):k], r[k:k + a.K]]
        ytr += [np.zeros(len(r[max(0, k - a.K):k])), np.ones(len(r[k:k + a.K]))]
    Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
    det = Ridge(alpha=a.alpha).fit(Z[Xtr], ytr)
    s = lambda idx: det.predict(Z[idx])
    sp, sq, sc_ = s(post_r_all), s(pre_r_all), s(cs)
    print("\n(2) 현 detector 점수 AUC")
    print(f"  A-post vs A-pre      {auc(sp, sq):.3f}   (감도)")
    print(f"  A-post vs C-settled  {auc(sp, sc_):.3f}   (0.5 = detector 가 C 를 A-post 와 못 가름)")
    print(f"  C-settled vs A-pre   {auc(sc_, sq):.3f}")
    print(f"  점수 중앙: A-pre {np.median(sq):+.3f}  A-post {np.median(sp):+.3f}  "
          f"C-settled {np.median(sc_):+.3f}")

    # (3) 분리 가능성 + 예제 단위 귀무
    rp = lambda e: rows[e][tt[rows[e]] >= rec[e]["t_c"]]
    rows_of = {e: rp(e) for e in A_ref}
    rows_of.update(C_set)
    obs = loo_auc(Z, C, A_ref, rows_of, a.alpha, len(C))
    null = []
    for i in range(a.perms):
        fake = list(rng.choice(A_ref, len(C), replace=False))
        rest = [e for e in A_ref if e not in fake]
        null.append(loo_auc(Z, fake, rest, rows_of, a.alpha, len(C)))
        if (i + 1) % 50 == 0:
            print(f"  귀무 {i + 1}/{a.perms}", end="\r", flush=True)
    null = np.array(null)
    p = (1 + np.sum(null >= obs)) / (1 + len(null))
    print(f"\n(3) C-settled vs A-ref post 분리 (C 예제 단위 leave-one-out)")
    print(f"  관측 AUC {obs:.3f}  │ 귀무(가짜 C = A 예제 {len(C)}개) 중앙 {np.median(null):.3f}, "
          f"95% {np.percentile(null, 95):.3f}  │ p = {p:.4f}  (하한 {1 / (1 + len(null)):.4f})")

    relpos = lambda idx: tt[idx] / np.array([L[int(x)] for x in ex[idx]])
    print(f"\n[위치 교란 점검] 상대위치만으로 AUC(C-settled vs A-ref post) "
          f"{auc(relpos(cs), relpos(post_r_all)):.3f}  "
          f"(중앙 C {np.median(relpos(cs)):.2f} / A {np.median(relpos(post_r_all)):.2f})")


if __name__ == "__main__":
    main()