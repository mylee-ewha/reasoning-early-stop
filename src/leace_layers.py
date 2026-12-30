#!/usr/bin/env python3
"""
조건부 LEACE(PCA 없음)를 모든 층에서 비교 (2026-12-30, GPU 가 있으면 GPU)

reread_boxed.py 가 만든 데이터를 쓴다: 새 읽기 문구의 답으로 commit 라벨을 다시 매기고, 1~36층의 hidden state 를 읽는다.
고정: ridge, PCA 없음, commit 전끼리·후끼리의 상대위치를 지우는 조건부 LEACE, 임계값 0, 5폴드 (leace_dim.py 와 같은 코드)
검증기: 새 문구의 clean confidence. log(1−p) ≤ −12 (주), −10 (참고). \\frac 과 \\dfrac 의 갈림은 같은 답으로 본다

비교하는 detector
  L1 ~ L36        층 하나. 최근 8행 평균 > 0
  자동 선택 층    폴드마다 '학습 문제 안에서 떼어 둔 25%' 의 오차가 가장 작은 층. 채점하는 문제는 고를 때 보지 않는다
  4층 모두 > 0    전체 깊이의 1/4 마다 하나씩(9, 18, 27, 36). 층을 고르지 않는다. 지금 행의 네 점수가 모두 0 보다 크면 확인
  전 층 과반 > 0  모든 층 점수의 중앙값 > 0
  s1              저장된 점수, 4행 연속 > 0 (비교 기준. 라벨은 기존 문구로 배운 것)

사전 판정 (결과를 보기 전에 고정, 검증기 −12). 주 비교 = 자동 선택 층, 보조 = 4층 모두 > 0. 층별 표는 탐색용
  ① 문제 안 AUC 가 L36 보다 높다 (문제 단위 부트스트랩 95% 구간의 아래쪽 > 0)
  ② 확인을 같은 수 이상 하는 간격 방식 중 가장 적게 확인하는 것보다 정확도가 1%p 넘게 낮지 않고, 절감 차의 95% 구간 아래쪽 > 0
  ③ 정착 전에 멈춘 문제가 L36 보다 적다 (LEACE 의 약점. s1 이 이 수가 가장 적었다)
  모두 MATH 결과이므로 통과해도 AIME 나 HMMT 에서 확인해야 한다

사용 (저장소 최상위). 층 하나가 끝날 때마다 저장한다. 끊기면 --resume
  CAVES_GRADER=eq_math3 python -u src/leace_layers.py data/sig_para500_boxed.jsonl | tee results/diagnose/leace_layers.log
  GPU 메모리는 약 4GB. 쓸 GPU 는 CUDA_VISIBLE_DEVICES 로 고른다. CPU 로 돌리려면 --device cpu
  --resume 일 때 GPU 를 쓰면 저장된 층 하나를 GPU 로 다시 계산해 같은 값인지 먼저 확인하고, 다르면 멈춘다
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leace_dim import ALPHAS, RULES, own_auc, snr, train  # noqa: E402
from loss_velocity import load_from_stops  # noqa: E402
from quartile_paired import GRADER, evaluate, label3_rows, position_concept, sign_p  # noqa: E402
from reread_boxed import load_boxed  # noqa: E402
from transfer_aime import build_EX, grp, pos_auc, row_labels  # noqa: E402
from vector_len import center, len_corr, pos_rate  # noqa: E402
from zero_rule import every, fires_of, play  # noqa: E402

FOUR = (9, 18, 27, 36)
INTERVALS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)


def load_many(out, layers, n):
    """덤프를 앞에서 뒤로 한 번만 읽으면서 여러 층을 함께 올린다. 층마다 31GB 를 다시 훑지 않게 한다."""
    H = np.memmap(out + ".h.f16", np.float16, "r"); H = H.reshape(n, H.size // (n * 4096), 4096)
    dl = json.load(open(out + ".dumpinfo.json"))["dump_layers"]; at = [dl.index(l) for l in layers]; A = {l: np.empty((n, 4096), np.float16) for l in layers}
    for s in range(0, n, 256):
        b = np.array(H[s:s + 256])
        for l, j in zip(layers, at):
            A[l][s:s + 256] = b[:, j]
    return A


def how_many(k):
    """한 번에 올릴 층 수. 남은 메모리의 40% 까지만 쓴다."""
    try:
        kb = next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return 1
    return int(np.clip(kb * 1024 * .4 // (110000 * 8192), 1, k))


def plan(EX, tr, idx, seed):
    """한 폴드에서 층과 무관한 것들: 행, 가중치, 지울 위치 개념, alpha 를 고를 때 떼어 둘 문제 (leace_dim.train 과 같다)"""
    R, ys, w, _, rp, _ = label3_rows(EX, tr, idx, None, 1, "example", 0)
    rows = np.concatenate(R)[:, 0].astype(np.int64); y01 = ys[0].astype(int); own = {int(r): i for i in tr for r in EX[i]["rows"]}; pid = np.array([own[int(r)] for r in rows])
    C = position_concept(rp); C = C - np.stack([C[y01 == 0].mean(0), C[y01 == 1].mean(0)])[y01]
    pr = np.random.default_rng(seed + 100).permutation(sorted(set(pid.tolist())))
    return rows, y01 * 2.0 - 1, np.asarray(w, float), C, np.isin(pid, pr[:len(pr) // 4])


def train_gpu(A, pl, dev, chunk=8192):
    """leace_dim.train 의 '조건부 PCA없음' 과 같은 계산을 torch 로. A 는 GPU 에 있는 fp16. 곱은 float32, 합과 분해는 float64."""
    import torch
    F = torch.float64; rows, y, w, C, v = (torch.as_tensor(x, device=dev) for x in pl); y, w, C = y.to(F), w.to(F), C.to(F); n, d = len(y), A.shape[1]
    ch = [slice(s, min(s + chunk, n)) for s in range(0, n, chunk)]
    mu = sum(A[rows[c]].to(F).sum(0) for c in ch) / n; sd = (sum(((A[rows[c]].to(F) - mu) ** 2).sum(0) for c in ch) / n).sqrt(); sd[sd == 0] = 1.0
    S = torch.zeros(d, d, dtype=F, device=dev); GA, GV = S.clone(), S.clone(); Z = torch.zeros(d, C.shape[1], dtype=F, device=dev); gA = torch.zeros(d, 2, dtype=F, device=dev); gV = gA.clone(); Y = torch.stack([y, torch.ones_like(y)], 1)
    for c in ch:
        X = (A[rows[c]].to(F) - mu) / sd; x = X.float(); S += (x.T @ x).to(F); Z += X.T @ C[c]; q = w[c].sqrt()[:, None]; m = v[c]
        for G, g, k in ((GA, gA, ~m), (GV, gV, m)):                # 떼어 둔 문제(GV)와 나머지(GA)를 따로 모은다
            xq = (X[k] * q[k]).float(); G += (xq.T @ xq).to(F); g += (X[k] * w[c][k][:, None]).T @ Y[c][k]
    S /= n; Z /= n; ev, V = torch.linalg.eigh(S); ok = ev > 1e-8 * ev[-1]; Vo, r = V[:, ok], ev[ok].sqrt()
    U, s, _ = torch.linalg.svd((Vo / r) @ (Vo.T @ Z), full_matrices=False); U = U[:, s > 1e-10 * s.max()]
    T = torch.eye(d, dtype=F, device=dev) - ((Vo / r) @ (Vo.T @ U)) @ ((Vo * r) @ (Vo.T @ U)).T; del S, V, Vo
    GA, GV, gA, gV = T.T @ GA @ T, T.T @ GV @ T, T.T @ gA, T.T @ gV; wa, wv, sa, sv, yv2 = w[~v].sum(), w[v].sum(), (w * y)[~v].sum(), (w * y)[v].sum(), (w * y * y)[v].sum()

    def solve(G, g, W, sy, al):
        K = G - torch.outer(g[:, 1], g[:, 1]) / W; K.diagonal().add_(al); b = torch.cholesky_solve((g[:, 0] - g[:, 1] * sy / W)[:, None], torch.linalg.cholesky(K))[:, 0]
        return b, (sy - g[:, 1] @ b) / W
    er = []
    for al in ALPHAS:
        b, c = solve(GA, gA, wa, sa, al); er.append(float((yv2 - 2 * (b @ gV[:, 0] + c * sv) + b @ GV @ b + 2 * c * (b @ gV[:, 1]) + c * c * wv) / wv))
    al = ALPHAS[int(np.argmin(er))]; b, c = solve(GA + GV, gA + gV, wa + wv, sa + sv, al); b = T @ b
    return (lambda i: torch.cat([(A[torch.as_tensor(k, device=dev)].to(F) - mu) / sd @ b + c for k in np.array_split(i, len(i) // chunk + 1)]).cpu().numpy()), min(er), f"{al:.0e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--conf", default=None, help="기본: <out>.conf.jsonl"); ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--s1", default="results/deploy/stops_L36_g3_50.json"); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", default="results/diagnose/leace_layers.npz"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default=None, help="cuda, cuda:1, cpu. 기본은 GPU 가 있으면 cuda"); ap.add_argument("--batch", type=int, default=0, help="한 번에 메모리에 올릴 층 수 (한 층 0.9GB). 0 = 자동")
    a = ap.parse_args(); t0 = time.time(); print(f"[채점] {GRADER}")
    if GRADER != "grade2.eq_math3":
        sys.exit("CAVES_GRADER=eq_math3 를 붙여서 실행할 것")
    LAY = a.layers or [l for l in json.load(open(a.out + ".dumpinfo.json"))["dump_layers"] if l > 0]
    rows = [json.loads(l) for l in open(a.out) if l.strip()]; meta = [json.loads(l) for l in open(a.out + ".meta.jsonl") if l.strip()]
    ex = np.array([m["ex_id"] for m in meta]); tt = np.array([m["t"] for m in meta]); ri = {int(e): np.where(ex == e)[0] for e in np.unique(ex)}
    EX = build_EX(rows, ri, {k: tt[v] for k, v in ri.items()}); N = len(EX); cut = np.cumsum([len(e["ts"]) for e in EX])[:-1]
    folds = np.array_split(np.random.default_rng(a.seed).permutation(N), a.folds); idx = np.arange(len(ex), dtype=np.float64)[:, None]
    key = {"ex_id": np.concatenate([np.full(len(e["ts"]), e["ex_id"]) for e in EX]), "t": np.concatenate([e["ts"] for e in EX])}
    RAW, ERR = {}, {}
    if a.resume and os.path.exists(a.dump):
        z = np.load(a.dump)
        if not (np.array_equal(z["ex_id"], key["ex_id"]) and np.array_equal(z["t"], key["t"])):
            sys.exit("저장된 npz 의 행이 지금 데이터와 다르다")
        RAW = {int(k[5:]): z[k].astype(float) for k in z.files if k.startswith("raw_L")}; ERR = {int(k[5:]): z[k] for k in z.files if k.startswith("err_L")}
        print(f"이어서: {sorted(RAW)} 층은 이미 계산됨")
    print(f"문제 {N}, 그룹 " + ", ".join(f"{g} {[grp(e) for e in EX].count(g)}" for g in "ABC") + f", 층 {len(LAY)}개")
    os.makedirs(os.path.dirname(a.dump) or ".", exist_ok=True)
    try:
        import torch
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        torch, dev = None, "cpu"
    tr = [[i for i in range(N) if i not in set(te.tolist())] for te in folds]; gpu = dev != "cpu" or a.device == "torch-cpu"; dev = "cpu" if a.device == "torch-cpu" else dev
    pl = [plan(EX, t, idx, a.seed + fi) for fi, t in enumerate(tr)] if gpu else None; print("계산 장치: " + (torch.cuda.get_device_name(dev) if gpu and dev != "cpu" else "CPU"), flush=True)

    def one(H):
        S, er, al = [None] * N, [], []; At = torch.from_numpy(H).to(dev) if gpu else None
        for fi, te in enumerate(folds):
            if gpu:
                f, e, x = train_gpu(At, pl[fi], dev); z = f(np.concatenate([EX[i]["rows"] for i in te])); z = np.split(z, np.cumsum([len(EX[i]["rows"]) for i in te])[:-1])
            else:
                e1, log = {}, {}; f, nm = train(EX, tr[fi], H, idx, [0], a.seed + fi, log, erase=("조건부",), ref=False, errs=e1); e, x = e1[nm[0]], log[nm[0]][0].split("(")[0]; z = [f(H[EX[i]["rows"]])[:, 0] for i in te]
            er.append(e); al.append(x)
            for i, q in zip(te, z):
                S[i] = q
        return np.concatenate(S), np.array(er), al
    todo = [l for l in LAY if l not in RAW]
    if gpu and RAW and todo:
        l = min(RAW); z = one(load_many(a.out, [l], len(ex))[l])[0]; df = float(np.abs(z - RAW[l]).max() / RAW[l].std()); print(f"  확인: L{l} 을 다시 계산한 점수와 저장된 점수의 가장 큰 차이가 점수 표준편차의 {df:.1e} 배  ({time.time()-t0:.0f}s)", flush=True)
        if df > .02:
            sys.exit("저장된 값과 다르다. 이어서 쓰지 말고 이 줄을 공유할 것")
    k = a.batch or how_many(12)
    for s in range(0, len(todo), k):
        t1 = time.time(); B = load_many(a.out, todo[s:s + k], len(ex)); print(f"  L{todo[s]}~L{todo[s:s+k][-1]} 읽기 {time.time()-t1:.0f}s", flush=True)
        for l in todo[s:s + k]:
            t1 = time.time(); RAW[l], ERR[l], al = one(B.pop(l))
            print(f"  L{l:<3} 떼어 둔 문제의 오차 {ERR[l].mean():.3f}, alpha {' '.join(al)}  (이 층 {time.time()-t1:.0f}s, 전체 {time.time()-t0:.0f}s)", flush=True)
            np.savez_compressed(a.dump + ".tmp.npz", **key, **{f"raw_L{k_}": v.astype(np.float32) for k_, v in RAW.items()}, **{f"err_L{k_}": v for k_, v in ERR.items()}); os.replace(a.dump + ".tmp.npz", a.dump)

    SC = {f"L{l}": [s.copy() for s in np.split(RAW[l], cut)] for l in LAY}; center(EX, SC, folds)
    pick = [LAY[int(np.argmin([ERR[l][fi] for l in LAY]))] for fi in range(a.folds)]; auto = [None] * N
    for fi, te in enumerate(folds):
        for i in te:
            auto[i] = SC[f"L{pick[fi]}"][i]
    print(f"\n[자동 선택] 폴드별로 고른 층: {pick}")
    ref = "L36" if 36 in LAY else f"L{LAY[-1]}"; lab = [row_labels(e) for e in EX]; L = np.array([e["think_len"] for e in EX], float); BI = np.random.default_rng(0).integers(0, N, (4000, N)); a8 = RULES["평균 8행"]
    ARM = {f"L{l}": (SC[f"L{l}"], a8) for l in LAY}; ARM["자동 선택 층"] = (auto, a8); four = [l for l in FOUR if l in LAY]
    if len(four) > 1:
        ARM["4층 모두 > 0"] = ([np.min([SC[f"L{l}"][i] for l in four], 0) for i in range(N)], lambda s: s)
    ARM["전 층 과반 > 0"] = ([np.median([SC[f"L{l}"][i] for l in LAY], 0) for i in range(N)], a8)
    if os.path.exists(a.s1):
        E1, S1, _ = load_from_stops(a.s1); by = {e["ex_id"]: (e, s) for e, s in zip(E1, S1)}
        if all(e["ex_id"] in by and np.array_equal(by[e["ex_id"]][0]["ts"], e["ts"]) for e in EX):
            ARM["s1 (비교 기준)"] = ([by[e["ex_id"]][1] for e in EX], RULES["4행 연속"])
    CV = load_boxed(a.conf or a.out + ".conf.jsonl"); pts = [[p["t"] for p in e["probes"] if p["t"] < e["think_len"]] for e in EX]

    def run(F, th):
        s, x, n = play(EX, F, CV, th); q, ok = evaluate(EX, s, x); u = np.array([l if t is None else t for t, l in zip(s, L)]) + np.asarray(x, float)
        return dict(u=u, ok=ok, n=n.mean(), q=q, pre=sum(t is not None and e["commit"] is not None and t < e["commit"] for e, t in zip(EX, s)))
    PER = {th: {k: run([every(k)(p) for p in pts], th) for k in INTERVALS} for th in (-12, -10)}
    print(f"\n끝까지 생성한 정답률 {evaluate(EX, [None]*N)[1].mean()*100:.1f}%. 아래 칸은 정답률 / 절감 / 문제당 확인 횟수 / 정착 전에 멈춘 문제 수, 임계값은 모두 0")
    for th, P in PER.items():
        print(f"  간격 방식, 검증기 {th}: " + "  ".join(f"{k}문단 {r['ok'].mean()*100:.1f}/{r['q']*100:.1f}/{r['n']:.1f}/{r['pre']}" for k, r in P.items()))
    print(f"\n  {'detector':<16}문제안AUC  위치통제AUC  신호비(8행)  >0 비율 전/후   길이상관   {'검증기 −12':<26}{'검증기 −10':<26}")
    A0 = own_auc(ARM[ref][0], lab); RES = {}; rng = np.random.default_rng(1)
    for k, (S, f) in ARM.items():
        F = [fires_of(e, f(s)) for e, s in zip(EX, S)]; RES[k] = {th: run(F, th) for th in PER}; r = pos_rate(EX, S); w = own_auc(S, lab)
        print(f"  {k:<16}{np.nanmean(w):.3f}      {pos_auc(EX, S)[2]:.3f}        {snr(S, lab, 8):.2f}        {r[0]*100:3.0f}% / {r[1]*100:3.0f}%     {len_corr(EX, S)[0]:+.2f}      "
              + "".join(f"{x['ok'].mean()*100:.1f} / {x['q']*100:.1f} / {x['n']:.1f} / {x['pre']}".ljust(26) for x in RES[k].values()), flush=True)
    print("\n  비교 (검증기 −12)")
    for k in list(ARM)[len(LAY):] + [ref]:
        x = RES[k][-12]; c = [j for j in PER[-12] if PER[-12][j]["n"] >= x["n"]]; c = min(c, key=lambda j: PER[-12][j]["n"]) if c else 1
        for nm, y in ((f"{c}문단마다", PER[-12][c]),) + (((ref, RES[ref][-12]),) if k != ref else ()):
            d = y["u"] - x["u"]; lo, hi = np.quantile(d[BI].sum(1) / L[BI].sum(1), [.025, .975]); p1, p2 = int((x["ok"] & ~y["ok"]).sum()), int((~x["ok"] & y["ok"]).sum())
            print(f"    {k:<16} vs {nm:<8} 정확도 {p1}:{p2} p={sign_p(p1, p2):.2g}, 절감 {d.sum()/L.sum()*100:+.1f}%p [{lo*100:+.1f}, {hi*100:+.1f}]")
            if nm != ref and k in ("자동 선택 층", "4층 모두 > 0"):
                ok2 = x["ok"].mean() >= y["ok"].mean() - .01 and lo > 0
        if k in ("자동 선택 층", "4층 모두 > 0"):
            w = own_auc(ARM[k][0], lab) - A0; w = w[~np.isnan(w)]; bl, bh = np.quantile(w[rng.integers(0, len(w), (4000, len(w)))].mean(1), [.025, .975]); ok3 = x["pre"] < RES[ref][-12]["pre"]
            print(f"  {'★' if k[0] == '자' else '☆'} {k}: ① 문제 안 AUC 차 {w.mean():+.3f} [{bl:+.3f}, {bh:+.3f}] {'통과' if bl > 0 else '미통과'}, ② {'통과' if ok2 else '미통과'}, ③ 정착 전 정지 {x['pre']} 대 {RES[ref][-12]['pre']} {'통과' if ok3 else '미통과'}")
    print(f"\n[dump] {a.dump}\n총 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
