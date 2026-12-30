#!/usr/bin/env python3
"""
LEACE 가 꼭 필요한가: 위치를 다루는 방법만 바꿔서 같은 조건으로 비교한다 (2026-12-30, GPU 약 4GB)

팔. 바뀌는 것은 위치를 다루는 방법뿐이다
  조건부 LEACE  commit 전끼리, 후끼리의 상대위치를 hidden state 에서 지운다. 우리 방법 (leace_layers 의 저장된 점수)
  LEACE 없음    아무것도 지우지 않는다. 흔히 쓰는 linear probe
  posbal        지우지 않고, 상대위치 10구간마다 commit 전/후의 가중치 합을 같게 해서 배운다
  일반 LEACE    commit 전후를 가리지 않고 상대위치를 모두 지운다 ('조건부'가 필요한지 보는 용도)
고정: 새 문구 라벨, 같은 문제와 5폴드, PCA 없음, ridge(alpha 는 학습 문제의 25% 를 떼어 고름), 36개 층을 따로 학습
      0 의 위치는 안 본 문제의 commit 전/후 평균의 한가운데, 36층 모두 > 0 이면 확인, 시간 규칙 없음, 검증기 log(1−p) ≤ −12

읽는 값
  위치상관      36층 최솟값과 상대위치의 순위상관. commit 전 행끼리 / 후 행끼리. 0 에 가까울수록 위치를 안 읽는다
  0 기준 정확도  A 문제마다 (commit 전 행 중 0 이하 비율 + commit 후 행 중 0 초과 비율) / 2. 50% 면 0 이 아무것도 가르지 못한다
  AIME 는 L36 만 있어서 L36 하나로 본다. MATH 전체로 배운 모델과 MATH 에서 잰 0 을 그대로 쓴다. 새 문구 라벨이 아니라 기존 라벨이다

사전 판정 (결과를 보기 전에 고정). 조건부 LEACE 를 ★ LEACE 없음, ☆ posbal 과 각각 비교
  ① 위치를 덜 읽는다: MATH 의 commit 전 행끼리 잰 위치상관의 절댓값이 작다
  ② MATH 에서 손해가 없다 (+ 검증기): 정확도가 1%p 넘게 낮지 않고, 절감 차의 95% 구간 아래쪽 > −1%p
  ③ 0 이 다른 벤치마크에서도 통한다: AIME L36 의 0 기준 정확도가 더 높다 (문제 단위 부트스트랩 95% 구간의 아래쪽 > 0)
  위치를 읽는 detector 는 MATH 안에서는 더 좋아 보일 수 있다. 그래서 MATH 절감이 더 높은지는 기준에 넣지 않았다. 핵심은 ③ 이다

만드는 파일
  results/diagnose/leace_compare.npz          안 본 문제의 점수. L36 은 AIME 점수도
  results/diagnose/leace_compare_weights.npz  MATH 전체로 배운 가중치와 0 의 위치 (네 방법 × 36층). AIME 전 층 덤프가 생기면 다시 배우지 않고 그대로 적용한다

사용 (저장소 최상위). 층 하나가 끝날 때마다 저장. 끊기면 --resume
  CAVES_GRADER=eq_math3 python -u src/leace_compare.py data/sig_para500_boxed.jsonl --base results/diagnose/leace_layers_500.npz \\
      --aime-dir <AIME 폴더> | tee results/diagnose/leace_compare.log
"""
import argparse, json, os, sys, time

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leace_dim import own_auc  # noqa: E402
from leace_groups import zero_at_middle  # noqa: E402
from leace_layers import how_many, load_many, plan, train_gpu  # noqa: E402
from quartile_paired import GRADER, evaluate, label3_rows, position_concept, sign_p  # noqa: E402
from reread_boxed import load_boxed  # noqa: E402
from transfer_aime import build_EX, grp, pos_auc, row_labels  # noqa: E402
from zero_rule import every, fires_of, play  # noqa: E402

OURS = "조건부 LEACE"; NEW = ("LEACE 없음", "posbal", "일반 LEACE"); ALL = (OURS,) + NEW


def plan_for(EX, tr, idx, seed, arm):
    """leace_layers.plan 과 같은 모양 (행, ±1, 가중치, 지울 것, alpha 용 문제). 지울 것이 모두 0 이면 train_gpu 는 아무것도 지우지 않는다."""
    if arm == OURS:
        return plan(EX, tr, idx, seed)
    R, ys, w, _, rp, _ = label3_rows(EX, tr, idx, None, 1, "posbal" if arm == "posbal" else "example", 0)
    rows = np.concatenate(R)[:, 0].astype(np.int64); own = {int(r): i for i in tr for r in EX[i]["rows"]}; pid = np.array([own[int(r)] for r in rows])
    C = position_concept(rp); C = C - C.mean(0) if arm == "일반 LEACE" else np.zeros_like(C)
    pr = np.random.default_rng(seed + 100).permutation(sorted(set(pid.tolist())))
    return rows, ys[0] * 2.0 - 1, np.asarray(w, float), C, np.isin(pid, pr[:len(pr) // 4])


def linear(f):
    """train_gpu 가 돌려준 함수에서 원래 hidden state 에 바로 곱할 가중치와 절편을 꺼낸다. 점수 = h @ 가중치 + 절편."""
    v = {k: c.cell_contents for k, c in zip(f.__code__.co_freevars, f.__closure__)}; b = v["b"] / v["sd"]
    return b.cpu().numpy(), float(v["c"] - v["mu"] @ b)


def load_aime(d):
    """AIME L36 덤프. leace_dim 과 같은 파일을 읽는다."""
    ra = [json.loads(l) for l in open(f"{d}/aime_greedy.jsonl") if l.strip()]; ix = json.load(open(f"{d}/hidden_index.json")); bl, r2, t2, off = [], {}, {}, 0
    for r in ra:
        k = r["ex_id"]; X = np.load(f"{d}/hidden/{k}.npy"); t = np.asarray(ix[k]["t"])
        if len(X) != len(t):
            sys.exit(f"AIME {k}: npy {len(X)}행, t {len(t)}개")
        bl.append(X.astype(np.float32)); r2[k] = np.arange(off, off + len(X)); t2[k] = t; off += len(X)
    return build_EX(ra, r2, t2), np.concatenate(bl)



def split_acc(EX, S):
    """A 문제마다 (commit 전 행의 점수 > 0 비율, 후 행의 비율). 전이나 후 행이 없는 문제는 뺀다."""
    J = [i for i, e in enumerate(EX) if e["commit"] is not None and (e["ts"] < e["commit"]).any() and (e["ts"] >= e["commit"]).any()]
    return np.array(J), np.array([[(S[i][EX[i]["ts"] < EX[i]["commit"]] > 0).mean(), (S[i][EX[i]["ts"] >= EX[i]["commit"]] > 0).mean()] for i in J])


def pos_corr(EX, S):
    """commit 전 행끼리, 후 행끼리 잰 점수와 상대위치의 순위상관."""
    lab = np.concatenate([row_labels(e) for e in EX]); r = np.concatenate([e["ts"] / max(e["think_len"], 1) for e in EX]); s = np.concatenate(S)
    return [float(spearmanr(s[lab == c], r[lab == c])[0]) for c in (0, 1)]


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--base", default="results/diagnose/leace_layers_500.npz"); ap.add_argument("--aime-dir", default=None); ap.add_argument("--conf", default=None, help="기본: <out>.conf.jsonl")
    ap.add_argument("--dump", default="results/diagnose/leace_compare.npz"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", type=int, default=0)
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
    RAW = {OURS: {int(k[5:]): zb[k].astype(float) for k in zb.files if k.startswith("raw_L")}, **{m: {} for m in NEW}}; LAY = sorted(RAW[OURS]); WT = {m: {} for m in ALL}; wf = a.dump.replace(".npz", "") + "_weights.npz"
    if a.resume and os.path.exists(a.dump) and os.path.exists(wf):
        z, w = np.load(a.dump), np.load(wf)
        if not same(z):
            sys.exit("저장된 npz 의 행이 지금 데이터와 다르다")
        for j, m in enumerate(ALL):
            WT[m] = {int(l): (w[f"w{j}"][i], float(w[f"c{j}"][i])) for i, l in enumerate(w["layers"])}
            if m != OURS:
                RAW[m] = {int(l): z[f"raw{j}_L{l}"].astype(float) for l in w["layers"]}
        print(f"이어서: {len(WT[OURS])}층은 이미 계산됨")
    EXa, Ha = load_aime(a.aime_dir) if a.aime_dir else ([], None)
    G = np.array([grp(e) for e in EX]); print(f"문제 {N}, 그룹 " + ", ".join(f"{g} {(G == g).sum()}" for g in "ABC") + (f", AIME {len(EXa)}문제 (L36)" if EXa else ", AIME 없음 (③ 은 판정하지 못한다)") + f", 층 {len(LAY)}개, 장치 {torch.cuda.get_device_name(a.device) if a.device != 'cpu' else 'CPU'}", flush=True)
    os.makedirs(os.path.dirname(a.dump) or ".", exist_ok=True); tr = [[i for i in range(N) if i not in set(te.tolist())] for te in folds]
    PL = {m: [plan_for(EX, t, idx, a.seed + fi, m) for fi, t in enumerate(tr + [list(range(N))])] for m in ALL}      # 마지막 하나는 MATH 전체
    for m in ALL:
        print(f"  학습 행 (폴드 평균) {m:<10} commit 후 {np.mean([(p[1] > 0).sum() for p in PL[m][:-1]]):,.0f}, 전 {np.mean([(p[1] < 0).sum() for p in PL[m][:-1]]):,.0f}")

    def one(At, m):
        S = [None] * N
        for fi, te in enumerate(folds):
            f = train_gpu(At, PL[m][fi], a.device)[0]; n = [len(EX[i]["rows"]) for i in te]
            for i, q in zip(te, np.split(f(np.concatenate([EX[i]["rows"] for i in te])), np.cumsum(n)[:-1])):
                S[i] = q
        return np.concatenate(S)

    def whole(At, m):
        """MATH 전체로 배운 가중치. 꺼낸 값으로 직접 곱해도 같은 점수가 나오는지 확인한다."""
        f = train_gpu(At, PL[m][-1], a.device)[0]; w, c = linear(f); k = np.linspace(0, len(ex) - 1, 200).astype(int); s = f(k); d = np.abs(At[torch.as_tensor(k, device=a.device)].double().cpu().numpy() @ w + c - s).max() / s.std()
        if d > 1e-6:
            sys.exit(f"가중치를 잘못 꺼냈다 (차이 {d:.1e})")
        return w.astype(np.float32), c
    todo = [l for l in LAY if l not in WT[NEW[-1]]]; k = a.batch or how_many(12); first = True
    for s in range(0, len(todo), k):
        t1 = time.time(); B = load_many(a.out, todo[s:s + k], len(ex)); print(f"  L{todo[s]}~L{todo[s:s+k][-1]} 읽기 {time.time()-t1:.0f}s", flush=True)
        for l in todo[s:s + k]:
            t1 = time.time(); At = torch.from_numpy(B.pop(l)).to(a.device)
            if first:                                             # 같은 코드로 우리 방법을 다시 학습하면 저장된 점수가 나와야 비교가 공정하다
                d = np.abs(one(At, OURS) - RAW[OURS][l]).max() / RAW[OURS][l].std(); print(f"  확인: L{l} {OURS} 를 다시 학습한 점수와 저장된 점수의 가장 큰 차이가 표준편차의 {d:.1e} 배", flush=True); first = False
                if d > .02:
                    sys.exit("저장된 점수와 다르다. 이 줄을 공유할 것")
            for m in ALL:
                if m != OURS:
                    RAW[m][l] = one(At, m)
                WT[m][l] = whole(At, m)
            del At; done = sorted(WT[OURS]); print(f"  L{l} 끝 (이 층 {time.time()-t1:.0f}s, 전체 {time.time()-t0:.0f}s)", flush=True)
            for p, D in ((a.dump, {**key, **{f"raw{j}_L{q}": RAW[m][q].astype(np.float32) for j, m in enumerate(ALL) if m != OURS for q in done}}),
                         (wf, {"arms": np.array(ALL), "layers": np.array(done), **{f"w{j}": np.stack([WT[m][q][0] for q in done]) for j, m in enumerate(ALL)}, **{f"c{j}": np.array([WT[m][q][1] for q in done]) for j, m in enumerate(ALL)}})):
                np.savez_compressed(p + ".tmp.npz", **D); os.replace(p + ".tmp.npz", p)

    # ── 0 의 위치: MATH 의 안 본 문제에서 잰 commit 전/후 평균의 한가운데
    lab = [row_labels(e) for e in EX]; mid = lambda S: sum(np.mean([S[i][lab[i] == c].mean() for i in range(N) if (lab[i] == c).any()]) for c in (0, 1)) / 2
    ONE = {m: {l: zero_at_middle(np.split(RAW[m][l], cut), lab, folds) for l in LAY} for m in ALL}; ARM = {m: [np.min([ONE[m][l][i] for l in LAY], 0) for i in range(N)] for m in ALL}
    ZERO = {m: np.array([mid(np.split(RAW[m][l], cut)) for l in LAY]) for m in ALL}; w = dict(np.load(wf)); w.update({f"zero{j}": ZERO[m] for j, m in enumerate(ALL)}); np.savez_compressed(wf + ".tmp.npz", **w); os.replace(wf + ".tmp.npz", wf)
    SA = {}
    if EXa and 36 in LAY:
        for m in ALL:
            v = Ha @ WT[m][36][0].astype(np.float64) + WT[m][36][1] - ZERO[m][LAY.index(36)]; SA[m] = np.split(v, np.cumsum([len(e["ts"]) for e in EXa])[:-1])
        z = dict(np.load(a.dump)); z.update({f"aime{j}_L36": np.concatenate(SA[m]).astype(np.float32) for j, m in enumerate(ALL)}, aime_ex_id=np.concatenate([np.full(len(e["ts"]), str(e["ex_id"])) for e in EXa]), aime_t=np.concatenate([e["ts"] for e in EXa])); np.savez_compressed(a.dump + ".tmp.npz", **z); os.replace(a.dump + ".tmp.npz", a.dump)

    L = np.array([e["think_len"] for e in EX], float); BI = np.random.default_rng(0).integers(0, N, (4000, N)); CV = load_boxed(a.conf or a.out + ".conf.jsonl"); pts = [[p["t"] for p in e["probes"] if p["t"] < e["think_len"]] for e in EX]

    def run(F, C, th):
        s, x, n = play(EX, F, C, th); q, ok = evaluate(EX, s, x); u = np.array([l if t is None else t for t, l in zip(s, L)]) + np.asarray(x, float)
        return dict(u=u, ok=ok, n=n.mean(), q=q, pre=sum(t is not None and e["commit"] is not None and t < e["commit"] for e, t in zip(EX, s)))
    row = lambda r: f"{r['ok'].mean()*100:.1f} / {r['q']*100:.1f} / {r['pre']}"; base = evaluate(EX, [None] * N)[1]
    print(f"\nMATH. 끝까지 생성한 정답률 {base.mean()*100:.1f}%. 임계값은 모두 0. 칸은 정답률 / 절감 / commit 전에 멈춘 문제 수")
    print("  간격 방식 + 검증기: " + ", ".join(f"{k}문단 {row(r)} (확인 {r['n']:.1f})" for k in (1, 3, 4) for r in [run([every(k)(p) for p in pts], CV, -12)]))
    print(f"\n  {'방법':<12}{'+ 검증기 −12':<22}{'확인':<7}{'detector만':<22}{'0 기준 정확도 (전/후 > 0)':<26}{'위치상관 전 / 후':<18}"); RES, ACC, PC = {}, {}, {}
    for m, S in ARM.items():
        F = [fires_of(e, s) for e, s in zip(EX, S)]; r = RES[m] = run(F, CV, -12); J, q = split_acc(EX, S); ACC[m] = (1 - q[:, 0] + q[:, 1]) / 2; PC[m] = pos_corr(EX, S)
        print(f"  {m:<12}{row(r):<24}{r['n']:<8.1f}{row(run(F, None, 0.)):<24}{f'{ACC[m].mean()*100:.1f}% ({q[:, 0].mean()*100:.0f} / {q[:, 1].mean()*100:.0f}%)':<28}{PC[m][0]:+.2f} / {PC[m][1]:+.2f}", flush=True)
    A = np.flatnonzero(G == "A"); ed = (0, 2000, 3500, 5500, 1e9); print("\n  A그룹, 풀이 길이별. 36층 모두 > 0 인 행의 비율 commit 전 / 후\n  " + " " * 12 + "".join(f"{f'{a_:,}~{b_:,}' if b_ < 1e9 else f'{a_:,} 이상':<16}" for a_, b_ in zip(ed, ed[1:])))
    for m, S in ARM.items():
        J, q = split_acc(EX, S); print(f"  {m:<12}" + "".join((f"{q[k, 0].mean()*100:.0f}% / {q[k, 1].mean()*100:.0f}%" if k.any() else "-").ljust(16) for a_, b_ in zip(ed, ed[1:]) for k in [(L[J] >= a_) & (L[J] < b_)]))
    AA = {}
    if SA:
        print(f"\nL36 하나로 본 MATH(안 본 문제) 와 AIME(MATH 모델과 MATH 의 0 그대로)\n  {'방법':<12}{'데이터':<8}{'0 기준 정확도 (전/후 > 0)':<28}{'문제 안 AUC':<12}{'위치 통제 AUC':<14}위치상관 전 / 후")
        for m in ALL:
            for nm, E, S in (("MATH", EX, ONE[m][36]), ("AIME", EXa, SA[m])):
                J, q = split_acc(E, S); v = (1 - q[:, 0] + q[:, 1]) / 2; c = pos_corr(E, S)
                if nm == "AIME":
                    AA[m] = v
                print(f"  {m:<12}{nm:<10}{f'{v.mean()*100:.1f}% ({q[:, 0].mean()*100:.0f} / {q[:, 1].mean()*100:.0f}%)':<30}{np.nanmean(own_auc(S, [row_labels(e) for e in E])):<14.3f}{pos_auc(E, S)[2]:<16.3f}{c[0]:+.2f} / {c[1]:+.2f}")
    print(f"\n  판정 ({OURS} 가 상대보다 나은가)"); rng = np.random.default_rng(1); x = RES[OURS]; ok_ = lambda v: "통과" if v else "미통과"
    for m, st in ((NEW[0], "★"), (NEW[1], "☆"), (NEW[2], " ")):
        y = RES[m]; u = y["u"] - x["u"]; b = np.quantile(u[BI].sum(1) / L[BI].sum(1), [.025, .975]); p1, p2 = int((x["ok"] & ~y["ok"]).sum()), int((~x["ok"] & y["ok"]).sum())
        if AA:
            d = AA[OURS] - AA[m]; c = np.quantile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [.025, .975])
        print(f"  {st} vs {m}: ① 위치상관(전) {PC[OURS][0]:+.2f} 대 {PC[m][0]:+.2f} {ok_(abs(PC[OURS][0]) < abs(PC[m][0]))}, ② 정확도 {p1}:{p2} p={sign_p(p1, p2):.2g}, 절감 {u.sum()/L.sum()*100:+.1f}%p [{b[0]*100:+.1f}, {b[1]*100:+.1f}] {ok_(x['ok'].mean() >= y['ok'].mean() - .01 and b[0] > -.01)}, "
              + (f"③ AIME 0 기준 정확도 차 {d.mean()*100:+.1f}%p [{c[0]*100:+.1f}, {c[1]*100:+.1f}] {ok_(c[0] > 0)}" if AA else "③ AIME 없음"))
    print(f"\n[dump] {a.dump}, {wf}\n총 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
