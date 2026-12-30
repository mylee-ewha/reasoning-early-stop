#!/usr/bin/env python3
"""
잘린 풀이(B그룹)를 학습에서 빼면 긴 풀이에서 점수가 더 오르나 (2026-12-30, GPU 약 4GB)

배경
  commit 뒤의 점수는 풀이가 길수록 덜 오른다 (L20, commit 후 200~700토큰: 2,000토큰 미만 +0.67, 5,500 이상 +0.20).
  B그룹은 토큰 한도에서 잘린 풀이다. 답이 정해진 게 아니라 잘릴 때까지 안 바뀐 것뿐인데 그 끝 구간을 'commit 후'(+1)로 배운다.
  B 는 모두 긴 풀이라, detector 가 '긴 풀이의 푸는 중인 상태'를 commit 후로 배웠을 수 있다 (가설).

팔. 바뀌는 것은 학습에 쓰는 행뿐이다
  기준       A, B, C 모두 (leace_layers.npz 의 저장된 점수. 다시 학습하지 않는다)
  기준·0은A  기준과 같은 점수. 0 의 위치만 B 없이 잰다 (0 의 위치만 바뀐 효과를 가르는 비교용)
  B 제외     B 를 학습과 0 의 위치에서 모두 뺀다
  B 끝 제외  B 의 끝 구간(+1)만 뺀다. 답이 달랐던 앞 구간(−1)은 그대로 배운다
고정: 조건부 LEACE, PCA 없음, ridge, 36개 층을 따로 학습, 36층 모두 > 0 이면 확인, 시간 규칙 없음, 새 문구 log(1−p) ≤ −12, 같은 5폴드
채점은 어느 팔이든 498문제 전부로 한다

사전 판정 (결과를 보기 전에 고정). 주 비교 = B 제외, 보조 = B 끝 제외. 셋 다 '기준'과 비교
  ① 3,500토큰 이상인 A 문제에서, commit 후 행 중 36층 모두 > 0 인 비율이 높다 (문제 단위 부트스트랩 95% 구간의 아래쪽 > 0)
  ② + 검증기: 정확도가 1%p 넘게 낮지 않고, 절감 차의 95% 구간 아래쪽 > 0
  ③ + 검증기: commit 전에 멈춘 문제가 더 많지 않다
  MATH 는 절감이 거의 상한이라 ② 는 통과하기 어렵다. ① 과 ③ 이 통과하면 AIME 에서 확인할 값어치가 있다

사용 (저장소 최상위). results/diagnose/leace_layers.npz 가 있어야 한다. 층 하나가 끝날 때마다 저장. 끊기면 --resume
  CAVES_GRADER=eq_math3 python -u src/leace_groups.py data/sig_para500_boxed.jsonl | tee results/diagnose/leace_groups.log
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leace_dim import own_auc  # noqa: E402
from leace_layers import how_many, load_many, plan, train_gpu  # noqa: E402
from quartile_paired import GRADER, evaluate, label3_rows, position_concept, sign_p  # noqa: E402
from reread_boxed import load_boxed  # noqa: E402
from transfer_aime import build_EX, grp, row_labels  # noqa: E402
from zero_rule import every, fires_of, play  # noqa: E402

NEW = ("B 제외", "B 끝 제외"); LONG = 3500


def plan_without(EX, tr, idx, seed, arm):
    """leace_layers.plan 과 같은 계산을 뺄 것을 뺀 행으로 한다."""
    if arm == "기준":
        return plan(EX, tr, idx, seed)
    if arm == "B 제외":
        return plan(EX, [i for i in tr if grp(EX[i]) != "B"], idx, seed)
    R, ys, w, _, rp, _ = label3_rows(EX, tr, idx, None, 1, "example", 0)
    rows = np.concatenate(R)[:, 0].astype(np.int64); y = ys[0].astype(int); own = {int(r): i for i in tr for r in EX[i]["rows"]}; pid = np.array([own[int(r)] for r in rows])
    k = ~(np.array([grp(EX[i]) == "B" for i in pid]) & (y == 1)); rows, y, w, rp, pid = rows[k], y[k], np.asarray(w, float)[k], rp[k], pid[k]
    for c in (0, 1):                                              # 빠진 만큼 양·음 균형을 다시 맞춘다 (label3_rows 와 같은 규칙)
        w[y == c] /= w[y == c].sum()
    w *= len(w) / w.sum(); C = position_concept(rp); C = C - np.stack([C[y == 0].mean(0), C[y == 1].mean(0)])[y]
    pr = np.random.default_rng(seed + 100).permutation(sorted(set(pid.tolist())))
    return rows, y * 2.0 - 1, w, C, np.isin(pid, pr[:len(pr) // 4])


def zero_at_middle(S, lab, folds):
    """0 을 commit 전/후 평균의 한가운데로. 채점하는 폴드를 뺀 나머지 문제로만 잰다 (vector_len.center 와 같다)."""
    m = lambda J, c: np.mean([S[i][lab[i] == c].mean() for i in J if (lab[i] == c).any()]); out = list(S)
    for te in folds:
        t = set(te.tolist()); J = [i for i in range(len(S)) if i not in t]; z = (m(J, 0) + m(J, 1)) / 2
        for i in te:
            out[i] = S[i] - z
    return out


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--base", default="results/diagnose/leace_layers.npz"); ap.add_argument("--conf", default=None, help="기본: <out>.conf.jsonl")
    ap.add_argument("--dump", default="results/diagnose/leace_groups.npz"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args(); t0 = time.time(); print(f"[채점] {GRADER}")
    if GRADER != "grade2.eq_math3":
        sys.exit("CAVES_GRADER=eq_math3 를 붙여서 실행할 것")
    if a.device != "cpu" and not torch.cuda.is_available():
        sys.exit("GPU 가 보이지 않는다. CPU 로 돌리려면 --device cpu (매우 느림)")
    rows = [json.loads(l) for l in open(a.out) if l.strip()]; meta = [json.loads(l) for l in open(a.out + ".meta.jsonl") if l.strip()]
    ex = np.array([m["ex_id"] for m in meta]); tt = np.array([m["t"] for m in meta]); ri = {int(e): np.where(ex == e)[0] for e in np.unique(ex)}
    EX = build_EX(rows, ri, {k: tt[v] for k, v in ri.items()}); N = len(EX); cut = np.cumsum([len(e["ts"]) for e in EX])[:-1]
    folds = np.array_split(np.random.default_rng(a.seed).permutation(N), a.folds); idx = np.arange(len(ex), dtype=np.float64)[:, None]
    key = {"ex_id": np.concatenate([np.full(len(e["ts"]), e["ex_id"]) for e in EX]), "t": np.concatenate([e["ts"] for e in EX])}; same = lambda z: np.array_equal(z["ex_id"], key["ex_id"]) and np.array_equal(z["t"], key["t"])
    zb = np.load(a.base)
    if not same(zb):
        sys.exit(f"{a.base} 의 행이 지금 데이터와 다르다")
    RAW = {"기준": {int(k[5:]): zb[k].astype(float) for k in zb.files if k.startswith("raw_L")}, **{m: {} for m in NEW}}; LAY = sorted(RAW["기준"])
    if a.resume and os.path.exists(a.dump):
        z = np.load(a.dump)
        if not same(z):
            sys.exit("저장된 npz 의 행이 지금 데이터와 다르다")
        for k in z.files:
            if k.startswith("raw"):
                RAW[NEW[int(k[3])]][int(k.split("_L")[1])] = z[k].astype(float)
        print("이어서: " + ", ".join(f"{m} {len(RAW[m])}층" for m in NEW) + " 은 이미 계산됨")
    G = np.array([grp(e) for e in EX]); print(f"문제 {N}, 그룹 " + ", ".join(f"{g} {(G == g).sum()}" for g in "ABC") + f", 층 {len(LAY)}개, 장치 {torch.cuda.get_device_name(a.device) if a.device != 'cpu' else 'CPU'}", flush=True)
    os.makedirs(os.path.dirname(a.dump) or ".", exist_ok=True); tr = [[i for i in range(N) if i not in set(te.tolist())] for te in folds]
    PL = {m: [plan_without(EX, t, idx, a.seed + fi, m) for fi, t in enumerate(tr)] for m in ("기준",) + NEW}
    for m in PL:
        print(f"  학습 행 (폴드 평균) {m:<8} commit 후 {np.mean([(p[1] > 0).sum() for p in PL[m]]):,.0f}, 전 {np.mean([(p[1] < 0).sum() for p in PL[m]]):,.0f}")

    def one(At, m):
        S, er = [None] * N, []
        for fi, te in enumerate(folds):
            f, e, _ = train_gpu(At, PL[m][fi], a.device); n = [len(EX[i]["rows"]) for i in te]; er.append(e)
            for i, q in zip(te, np.split(f(np.concatenate([EX[i]["rows"] for i in te])), np.cumsum(n)[:-1])):
                S[i] = q
        return np.concatenate(S), np.mean(er)
    todo = [l for l in LAY if any(l not in RAW[m] for m in NEW)]; k = a.batch or how_many(12); first = True
    for s in range(0, len(todo), k):
        t1 = time.time(); B = load_many(a.out, todo[s:s + k], len(ex)); print(f"  L{todo[s]}~L{todo[s:s+k][-1]} 읽기 {time.time()-t1:.0f}s", flush=True)
        for l in todo[s:s + k]:
            t1 = time.time(); At = torch.from_numpy(B.pop(l)).to(a.device)
            if first:                                             # 같은 코드로 기준을 다시 학습하면 저장된 점수가 나와야 비교가 공정하다
                d = np.abs(one(At, "기준")[0] - RAW["기준"][l]).max() / RAW["기준"][l].std(); print(f"  확인: L{l} 기준을 다시 학습한 점수와 저장된 점수의 가장 큰 차이가 표준편차의 {d:.1e} 배", flush=True); first = False
                if d > .02:
                    sys.exit("저장된 기준과 다르다. 이 줄을 공유할 것")
            er = {}
            for m in NEW:
                if l not in RAW[m]:
                    RAW[m][l], er[m] = one(At, m)
            del At; print(f"  L{l:<3} " + ", ".join(f"{m} 오차 {v:.3f}" for m, v in er.items()) + f"  (이 층 {time.time()-t1:.0f}s, 전체 {time.time()-t0:.0f}s)", flush=True)
            np.savez_compressed(a.dump + ".tmp.npz", **key, **{f"raw{j}_L{q}": v.astype(np.float32) for j, m in enumerate(NEW) for q, v in RAW[m].items()}); os.replace(a.dump + ".tmp.npz", a.dump)

    lab = [row_labels(e) for e in EX]; noB = [np.full(len(x), -1) if g == "B" else x for x, g in zip(lab, G)]; noT = [np.where(x == 1, -1, x) if g == "B" else x for x, g in zip(lab, G)]
    ARM = {}
    for nm, src, lb in (("기준", "기준", lab), ("기준·0은A", "기준", noB), ("B 제외", "B 제외", noB), ("B 끝 제외", "B 끝 제외", noT)):
        M = [zero_at_middle(np.split(RAW[src][l], cut), lb, folds) for l in LAY]; ARM[nm] = ([np.min([m[i] for m in M], 0) for i in range(N)], M[LAY.index(20)] if 20 in LAY else M[-1])
    L = np.array([e["think_len"] for e in EX], float); BI = np.random.default_rng(0).integers(0, N, (4000, N)); CV = load_boxed(a.conf or a.out + ".conf.jsonl"); pts = [[p["t"] for p in e["probes"] if p["t"] < e["think_len"]] for e in EX]

    def run(F, C, th):
        s, x, n = play(EX, F, C, th); q, ok = evaluate(EX, s, x); u = np.array([l if t is None else t for t, l in zip(s, L)]) + np.asarray(x, float)
        return dict(u=u, ok=ok, n=n.mean(), q=q, pre=sum(t is not None and e["commit"] is not None and t < e["commit"] for e, t in zip(EX, s)))

    def paragraphs(S):
        """detector 단독용: 행마다 층 최솟값 → 문단 평균 > 0"""
        F = []
        for e, s, p in zip(EX, S, pts):
            b = np.searchsorted(e["ts"], p, "right"); F.append([t for t, i, j in zip(p, np.r_[0, b[:-1]], b) if j > i and s[i:j].mean() > 0])
        return F
    row = lambda r: f"{r['ok'].mean()*100:.1f} / {r['q']*100:.1f} / {r['pre']}"; base = evaluate(EX, [None] * N)[1]
    print(f"\n끝까지 생성한 정답률 {base.mean()*100:.1f}%. 임계값은 모두 0. 칸은 정답률 / 절감 / commit 전에 멈춘 문제 수")
    print("  간격 방식 + 검증기: " + ", ".join(f"{k}문단 {row(r)} (확인 {r['n']:.1f})" for k in (1, 3, 4) for r in [run([every(k)(p) for p in pts], CV, -12)]))
    print(f"\n  {'학습':<10}{'+ 검증기 −12':<24}{'확인':<7}{'detector만':<22}{'detector만, 문단 평균':<24}B 정답률(+검증기)"); RES = {}
    for nm, (S, _) in ARM.items():
        F = [fires_of(e, s) for e, s in zip(EX, S)]; r = RES[nm] = run(F, CV, -12)
        print(f"  {nm:<10}{row(r):<24}{r['n']:<7.1f}{row(run(F, None, 0.)):<22}{row(run(paragraphs(S), None, 0.)):<24}{r['ok'][G == 'B'].mean()*100:.1f} (끝까지 {base[G == 'B'].mean()*100:.1f})", flush=True)
    A = np.flatnonzero(G == "A"); rate = {nm: (np.array([(S[i][EX[i]["ts"] >= EX[i]["commit"]] > 0).mean() for i in A]), np.array([(S[i][EX[i]["ts"] < EX[i]["commit"]] > 0).mean() if (EX[i]["ts"] < EX[i]["commit"]).any() else np.nan for i in A])) for nm, (S, _) in ARM.items()}
    ed = (0, 2000, 3500, 5500, 1e9); print("\n  A그룹, 풀이 길이별. 36층 모두 > 0 인 행의 비율 commit 전 / 후 (L20 의 문제 안 AUC)\n  " + " " * 10 + "".join(f"{f'{a_:,}~{b_:,}' if b_ < 1e9 else f'{a_:,} 이상':<22}" for a_, b_ in zip(ed, ed[1:])))
    for nm, (S, s20) in ARM.items():
        w = own_auc(s20, lab)[A]; o = f"  {nm:<10}"
        for a_, b_ in zip(ed, ed[1:]):
            m = (L[A] >= a_) & (L[A] < b_); o += (f"{np.nanmean(rate[nm][1][m])*100:.0f}% / {rate[nm][0][m].mean()*100:.0f}% ({np.nanmean(w[m]):.3f})" if m.any() else "-").ljust(22)
        print(o)
    print("\n  판정 (기준과 비교)"); rng = np.random.default_rng(1); y = RES["기준"]; m = L[A] >= LONG
    for nm, st in (("B 제외", "★"), ("B 끝 제외", "☆"), ("기준·0은A", " ")):
        x = RES[nm]; d = (rate[nm][0] - rate["기준"][0])[m]; b1 = np.quantile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [.025, .975]); u = y["u"] - x["u"]; b2 = np.quantile(u[BI].sum(1) / L[BI].sum(1), [.025, .975])
        p1, p2 = int((x["ok"] & ~y["ok"]).sum()), int((~x["ok"] & y["ok"]).sum()); v = [b1[0] > 0, x["ok"].mean() >= y["ok"].mean() - .01 and b2[0] > 0, x["pre"] <= y["pre"]]; g = ["통과" if q else "미통과" for q in v] if st != " " else ["", "", ""]
        print(f"  {st} {nm}: ① 긴 A {m.sum()}문제의 commit 후 비율 차 {d.mean()*100:+.1f}%p [{b1[0]*100:+.1f}, {b1[1]*100:+.1f}] {g[0]}, ② 정확도 {p1}:{p2} p={sign_p(p1, p2):.2g}, 절감 {u.sum()/L.sum()*100:+.1f}%p [{b2[0]*100:+.1f}, {b2[1]*100:+.1f}] {g[1]}, ③ commit 전 정지 {x['pre']} 대 {y['pre']} {g[2]}")
    print(f"\n[dump] {a.dump}\n총 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
