#!/usr/bin/env python3
"""
정지 손실 분해 + 속도 특징 (2026-12-29, CPU)

질문
  (1) 50% 목표에서 잃는 문제는 어디서 잃나? L27+L36, PCA 없음은 위치 통제 AUC 가 올랐는데
      왜 정확도는 그대로인가?
  (2) '점수가 지금 얼마나 빨리 움직이나'(속도)를 같이 보면 commit 전 정지가 줄어드나?

[1] 손실 분해 — 손실 = 끝까지 생성하면 맞는데(베이스 정답) 이 팔로 멈추면 틀린 문제
  A전  : A(commit 있음) 문제에서 commit 전에 멈춤
  B전  : B(캡 절단) 문제에서 캡 답이 굳기 전에 멈춤
  C    : C(완주했지만 probe 답이 최종 답으로 굳은 적 없음)
  A후·B후 : 정의상 0 이어야 한다. 0 이 아니면 채점기나 라벨이 어긋난 것이라 경고를 찍는다
  부분답 : 위 분류와 겹치는 별도 표시. 멈춘 probe 답이 정답의 '일부'인 경우
           (53 ⊂ \\sqrt{53}, 15 ⊂ (15,-29)). 답을 짧게 잘못 읽은 판독 문제로 본다
           → 규칙은 partial_of() 하나로 고정. 사람이 고르지 않는다
  원문   : --tok 를 줄 때만. 정지 지점까지의 원문에 정답 문자열이 이미 나온 경우.
           '0', '2' 같은 짧은 답은 우연히 걸리므로 판독 문제의 '상한'으로만 읽는다

[2] 꼬리 점검 — '처음 넘는 순간' 규칙이 보는 것은 commit 전 최고 점수 하나다
  전최고≥후중앙 : A 문제 중, commit 전 최고 점수가 같은 문제의 commit 후 점수 중앙값 이상인 비율.
                  AUC 가 올라도 이 값이 그대로면 이른 발화는 줄지 않는다. τ 와 무관한 값

[3] 속도 특징 — 모두 과거 행만 쓴다(배포 가능). k = 창 크기(행)
  detector 는 h 에 대해 선형이므로 commit 방향으로 투영한 h 의 속도 = 점수의 속도다
  v     : (최근 k행 평균 점수 − 그 앞 k행 평균 점수) / 두 창의 중심 시각 차이 × 100토큰
  r     : |v| / (지금까지의 |v| 평균).   토큰 단위가 약분된다(순간 속도 ÷ 평균 속도)
  hr    : h 전체(L36)의 이동 속도로 같은 비율을 계산.  hidden state 가 있을 때만
  m     : 최근 k행 평균 점수 (대조군. 속도가 아니라 단순 평활의 효과인지 가린다)
  [2026-12-29 추가] 속도 자체를 detector 로 쓰는 팔 (점수를 거치지 않음)
  dh    : 최근 k=4행 평균 h − 그 앞 4행 평균 h, 100토큰당 변화(4096차원 벡터) → PCA256 → ridge(label3).
          h 가 통째로 빠지므로 '어디에 있나'가 아니라 '어느 방향으로 움직이나'만 본다
  h+dh  : [h, dh] 를 이어 붙여 PCA512 → ridge(label3)
  v 는 점수(1차원)의 속도라 detector 가 못 본 방향의 움직임은 버린다. dh 는 그 방향도 새로 학습한다
  팔은 [점수 + 특징] 을 label3 로지스틱으로 합친 것. combine_time.py 와 같은 방식이고,
  학습 폴드의 OOF 점수로만 맞춘다. τ 도 학습 폴드에서 고른다(정답 미사용)

사전 판정 기준 (결과 보기 전에 고정)
  주 비교는 하나: base 대 base+v+r (k=4), 50% 목표. 나머지 팔은 참고
  통과 = 아래 세 가지 모두
    ① A 의 commit 전 정지 수가 base 보다 적고, 같은 문제끼리 짝 부호검정 p < 0.05
    ② 정확도가 base 이상 (절감 차이 2%p 이내에서만 비교)
    ③ A 의 commit 전 정지 수가 대조군 base+m (k=4) 보다도 적음
  추가 팔의 기준 (50% 목표, base 대비, 같은 ①②)
    dh   : 정확도가 base 이상이고 commit 전 정지가 적으면(짝 p < 0.05) 속도만으로 detector 가 된다
    h+dh : 같은 기준을 통과하면 dh 가 h 에 없는 정보를 준 것. 둘 다 미통과면 속도 축을 닫는다
  미통과면 속도 특징은 정지 성능에 기여하지 않는 것으로 정리한다
  주의: 기준을 적은 뒤, 깃에 저장된 label3 점수(base 와 설정이 거의 같음)로 먼저 돌려 봤고 미통과였다
        (commit 전 정지 24 → 20, 짝 3:7 p=0.34). 본 실행의 이 비교는 재확인이지 독립 검증이 아니다.
        본 실행에서 새로 나오는 것은 l27+l36·nopca 의 손실 분해, hr, l27+l36 위의 속도 특징이다

사용 (저장소 최상위)
  # 본 실행 (hidden state 필요)
  CAVES_GRADER=eq_math3 python -u src/loss_velocity.py data/sig_para500.jsonl \\
      --dump results/diagnose/loss_velocity | tee results/diagnose/loss_velocity.log
  # hidden state 없이, 저장된 점수로만 (hr 과 l27+l36·nopca 는 빠진다)
  CAVES_GRADER=eq_math3 python -u src/loss_velocity.py \\
      --from-stops results/deploy/stops_L36_g3_label3_50.json
"""
import argparse, json, os, re, sys, time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import _eq, GRADER, ans_at, evaluate, load_layer, pick_best, rule_stops, sign_p  # noqa: E402
from transfer_aime import build_EX, cands_of, grp, pos_auc, row_labels  # noqa: E402

PRIMARY_K = 4


# ── 라벨 보조 ────────────────────────────────────────────────────────
def tail_start(e):
    """기준 답이 끝까지 유지되는 구간의 시작. A 는 commit, B 는 캡 답의 꼬리, C 는 None."""
    if e["commit"] is not None:
        return e["commit"]
    if e["fin"]:
        return None
    ps = e["probes"]; R = ans_at(ps, e["think_len"]); j = len(ps)
    while j > 0 and R is not None and ps[j - 1]["ans"] is not None and _eq(ps[j - 1]["ans"], R):
        j -= 1
    return ps[j]["t"] if j < len(ps) else None


def _toks(s):
    s = str(s)
    for a, b in (("\\left", ""), ("\\right", ""), ("\\!", ""), ("$", ""), ("\\dfrac", "\\frac"),
                 ("\\tfrac", "\\frac"), ("π", "\\pi"), ("∞", "\\infty"), ("√", "\\sqrt"), ("−", "-")):
        s = s.replace(a, b)
    return re.findall(r"\\[a-zA-Z]+|\d+(?:\.\d+)?|\.\d+|[a-zA-Z]|[^\s]", s)


def partial_of(ans, gold):
    """멈춘 답이 정답의 일부인가(토큰열의 연속 부분열). 멈춘 답만 '식 = 값' 꼴이면 값만 본다.
    정답이 방정식이면(= 포함) 자르지 않는다. 숫자는 통째로 비교하므로 7 은 17 의 일부가 아니다."""
    if ans is None or gold is None:
        return False
    a, g = _toks(ans if "=" in str(gold) else str(ans).split("=")[-1]), _toks(gold)
    if not a or not any(re.match(r"[\w\\.]", x) for x in a):
        return False
    if a == g:                       # '2+1+6+0+5 = 14' vs '14' — 채점기만 놓친 표기 차이
        return True
    return len(a) < len(g) and any(g[i:i + len(a)] == a for i in range(len(g) - len(a) + 1))


def in_text(text_prefix, answers):
    """정지 지점까지의 원문에 정답 문자열이 단독으로 나오나(앞뒤가 숫자·글자가 아님)."""
    sq = lambda s: re.sub(r"\s+|\\left|\\right|\\!|\$", "", str(s)).replace("\\dfrac", "\\frac").replace("π", "\\pi")
    T = sq(text_prefix)
    for a in answers:
        if a is None or not sq(a):
            continue
        if re.search(r"(?<![\w.\\])" + re.escape(sq(a)) + r"(?![\w]|\.\d)", T):
            return True
    return False


# ── 속도 특징 (인과) ─────────────────────────────────────────────────
def two_windows(X, k):
    """행마다 (최근 k행 평균, 그 앞 k행 평균). 앞 창이 비면 NaN. X: (n,) 또는 (n,d)"""
    X = np.asarray(X, np.float64)
    one = X.ndim == 1
    if one:
        X = X[:, None]
    n = len(X); c = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(X, 0)])
    hi = np.arange(1, n + 1); mid = np.maximum(hi - k, 0); lo = np.maximum(hi - 2 * k, 0)
    m = (c[hi] - c[mid]) / (hi - mid)[:, None]
    w = (mid - lo)[:, None]
    p = np.where(w > 0, (c[mid] - c[lo]) / np.maximum(w, 1), np.nan)
    return (m[:, 0], p[:, 0]) if one else (m, p)


def inst_over_mean(u):
    """순간값 ÷ 지금까지의 평균. 아직 속도를 잴 수 없는 행은 1(평소와 같음)."""
    ok = np.isfinite(u); z = np.where(ok, u, 0.0)
    mean = np.cumsum(z) / np.maximum(np.cumsum(ok), 1)
    return np.where(ok & (mean > 0), z / np.where(mean > 0, mean, 1.0), 1.0)


def score_feats(ts, s, k):
    m, p = two_windows(s, k); tm, tp = two_windows(ts, k)
    v = (m - p) / (tm - tp) * 100.0
    return {"m": m, "v": np.where(np.isfinite(v), v, 0.0), "r": inst_over_mean(np.abs(v))}


def h_ratio(ts, Hrows, k):
    m, p = two_windows(Hrows, k); tm, tp = two_windows(ts, k)
    return inst_over_mean(np.sqrt(((m - p) ** 2).sum(1)) / (tm - tp))


def dh_matrix(EX, H, k):
    """행마다 h 의 속도 벡터(100토큰당). 앞 창이 비어 속도를 못 재는 첫 k행은 0."""
    D = np.zeros(H.shape, np.float16)
    for e in EX:
        m, p = two_windows(H[e["rows"]].astype(np.float32), k); tm, tp = two_windows(e["ts"], k)
        D[e["rows"]] = np.nan_to_num((m - p) / (tm - tp)[:, None] * 100.0)
    return D


# ── 결합·정지·분해 ───────────────────────────────────────────────────
def combine(EX, LAB, F, folds):
    """F[i] = (행, 특징) 행렬 → 학습 폴드에서 맞춘 로지스틱의 OOF 점수. 가중은 combine_time 과 같음."""
    N = len(EX); S = [None] * N; coef = []
    for te in folds:
        tes = set(int(i) for i in te); X, y, w = [], [], []
        for i in range(N):
            m = LAB[i] >= 0
            if i in tes or not m.any():
                continue
            X.append(F[i][m]); y.append(LAB[i][m]); w.append(np.full(m.sum(), 1.0 / m.sum()))
        X, y, w = map(np.concatenate, (X, y, w))
        sc = StandardScaler().fit(X)
        lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(X), y, sample_weight=w * len(w))
        coef.append(lr.coef_.ravel())
        for i in tes:
            S[i] = lr.decision_function(sc.transform(F[i]))
    return S, np.mean(coef, 0)


def choose_stops(EX, S, folds, tg):
    N = len(EX); stops = [None] * N
    for te in folds:
        tes = set(int(i) for i in te); tr = [i for i in range(N) if i not in tes]
        Str = [S[i] for i in tr]
        tau = pick_best([EX[i] for i in tr], tg, cands_of(Str), lambda E, c, SS=Str: rule_stops(E, SS, c))
        for i in tes:
            stops[i] = rule_stops([EX[i]], [S[i]], tau)[0]
    return [s if s is not None and s < e["think_len"] else None for e, s in zip(EX, stops)]


def decompose(EX, stops, TAIL, base_ok, texts=None):
    sav, ok = evaluate(EX, stops)
    recs = []
    for i, (e, s) in enumerate(zip(EX, stops)):
        g = grp(e); a = ans_at(e["probes"], s) if s is not None else None
        early = bool(s is not None and g != "C" and (TAIL[i] is None or s < TAIL[i]))
        loss = bool(base_ok[i] and not ok[i])
        r = dict(ex_id=e["ex_id"], group=g, stop=None if s is None else int(s), tail=TAIL[i],
                 think_len=e["think_len"], early=early, base_ok=bool(base_ok[i]), ok=bool(ok[i]), loss=loss,
                 kind=None if not loss else ("C" if g == "C" else g + ("전" if early else "후")),
                 stop_ans=a, gold=e["gold"], partial=bool(loss and partial_of(a, e["gold"])))
        if texts is not None:
            r["in_text"] = bool(loss and in_text(texts(e["ex_id"], s), [e["gold"], e["pred"] if e["fin"] else None]))
        recs.append(r)
    return dict(sav=float(sav), ok=ok, recs=recs)


def pre_max_share(EX, S):
    """A 문제 중 commit 전 최고 점수 ≥ commit 후 점수 중앙값 인 비율."""
    hit = n = 0
    for e, s in zip(EX, S):
        if e["commit"] is None:
            continue
        m = e["ts"] < e["commit"]
        if not m.any() or m.all():
            continue
        n += 1; hit += int(s[m].max() >= np.median(s[~m]))
    return hit / max(n, 1), n


# ── 입력 ─────────────────────────────────────────────────────────────
def load_from_stops(path):
    R = json.load(open(path))["records"]
    rows, ts, off = {}, {}, 0
    for r in R:
        n = len(r["ts"]); rows[r["ex_id"]] = np.arange(off, off + n); ts[r["ex_id"]] = np.array(r["ts"]); off += n
    EX = build_EX(R, rows, ts)
    by = {r["ex_id"]: r for r in R}
    S = [np.array(by[e["ex_id"]]["score"], float) for e in EX]
    fo = np.array([by[e["ex_id"]]["fold"] for e in EX])
    return EX, S, [np.where(fo == f)[0] for f in np.unique(fo)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=None, help="data/sig_para500.jsonl")
    ap.add_argument("--from-stops", default=None, help="hidden state 없이 dump-stops JSON 의 점수로만 돈다")
    ap.add_argument("--targets", default="0.3,0.5")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", default="4,8", help=f"속도 창 크기(행). 주 비교는 항상 k={PRIMARY_K}")
    ap.add_argument("--skip", default="", help="쉼표 구분: nopca,l27,dh")
    ap.add_argument("--tok", default=None, help="예: Qwen/Qwen3-8B. 주면 '원문' 열을 계산한다")
    ap.add_argument("--dump", default=None, help="저장 경로 앞부분. <dump>.json(문제별 결과) 과 <dump>.npz(행 점수)")
    a = ap.parse_args()
    if (a.out is None) == (a.from_stops is None):
        ap.error("data/sig_para500.jsonl 과 --from-stops 중 하나만 준다")
    skip = {x for x in a.skip.split(",") if x}
    TG = [float(x) for x in a.targets.split(",")]
    KS = sorted({int(x) for x in a.ks.split(",")} | {PRIMARY_K})
    print(f"[채점] {GRADER}")
    if not GRADER.startswith("grade2"):
        sys.exit("grade2 를 못 불러왔다. 폴백 채점으로는 집단이 틀어지므로 멈춘다")
    if GRADER != "grade2.eq_math3":
        print("  ** 경고: eq_math3 가 아니다. 앞선 배포 결과와 비교하려면 CAVES_GRADER=eq_math3 를 붙일 것")

    H36 = None; texts = None; t0 = time.time()
    if a.from_stops:
        EX, S0, folds = load_from_stops(a.from_stops)
        BASES = {"base": ("저장된 점수 " + os.path.basename(a.from_stops), S0)}
    else:
        from diagnose_stop import oof_scores
        H36, ex_all, tt_all = load_layer(a.out, 36)
        rows_m = [json.loads(l) for l in open(a.out) if l.strip()]
        ri = {int(e): np.where(ex_all == e)[0] for e in np.unique(ex_all)}
        EX = build_EX(rows_m, ri, {k: tt_all[v] for k, v in ri.items()})
        folds = np.array_split(np.random.default_rng(a.seed).permutation(len(EX)), a.folds)
        if a.tok:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.tok); raw = {r["ex_id"]: r.get("text") or "" for r in rows_m}
            texts = lambda eid, s: tok.decode(tok(raw[eid], add_special_tokens=False)["input_ids"][:s])
        print("\n[점수] OOF 계산 (diagnose_stop 과 같은 설정)")
        print("  base"); BASES = {"base": ("L36 PCA256 ridge", oof_scores(EX, folds, None, "ridge", 256, a.seed, H36))}
        if "l27" not in skip:
            H27, ex27, _ = load_layer(a.out, 27); assert np.array_equal(ex27, ex_all)
            getX = lambda r: np.concatenate([H27[r].astype(np.float32), H36[r].astype(np.float32)], 1)
            print("  l27+l36"); BASES["l27+l36"] = ("L27+L36 PCA512 ridge", oof_scores(EX, folds, getX, "ridge", 512, a.seed, H36))
            del H27
        if "dh" not in skip:
            D = dh_matrix(EX, H36, PRIMARY_K)
            print("  dh"); BASES["dh"] = ("L36 속도 벡터 PCA256 ridge", oof_scores(EX, folds, lambda r: D[r].astype(np.float32), "ridge", 256, a.seed, H36))
            getXd = lambda r: np.concatenate([H36[r].astype(np.float32), D[r].astype(np.float32)], 1)
            print("  h+dh"); BASES["h+dh"] = ("L36 h+속도 벡터 PCA512 ridge", oof_scores(EX, folds, getXd, "ridge", 512, a.seed, H36))
            del D
        if "nopca" not in skip:
            print("  nopca"); BASES["nopca"] = ("L36 PCA 없음(4096) ridge", oof_scores(EX, folds, None, "ridge", 0, a.seed, H36))
        print(f"  (점수 계산 {time.time()-t0:.0f}s)", flush=True)

    N = len(EX); LAB = [row_labels(e) for e in EX]; TAIL = [tail_start(e) for e in EX]
    _, base_ok = evaluate(EX, [None] * N)
    gs = [grp(e) for e in EX]
    print(f"[데이터] 문제 {N}  A {gs.count('A')} / B {gs.count('B')} / C {gs.count('C')}   베이스 {base_ok.mean()*100:.1f}%")

    HR = {}
    if H36 is not None:
        for k in KS:
            HR[k] = [h_ratio(e["ts"], H36[e["rows"]].astype(np.float32), k) for e in EX]
        print(f"  h 속도 계산 완료 ({time.time()-t0:.0f}s)", flush=True)

    # 팔 만들기: 이름 → (설명, 점수, 로지스틱 계수, 바탕 팔)
    ARMS = {nm: (d, S, None, nm if nm == "l27+l36" else "base") for nm, (d, S) in BASES.items()}
    for b in [x for x in ("base", "l27+l36") if x in BASES]:
        S = BASES[b][1]
        for k in KS:
            fk = [score_feats(e["ts"], s, k) for e, s in zip(EX, S)]
            combos = [["m"], ["v"], ["r"], ["v", "r"]] + ([["hr"], ["v", "r", "hr"]] if HR else [])
            for c in combos:
                F = [np.stack([S[i]] + [HR[k][i] if f == "hr" else fk[i][f] for f in c], 1) for i in range(N)]
                Sc, co = combine(EX, LAB, F, folds)
                ARMS[f"{b}+{'+'.join(c)}(k{k})"] = ("", Sc, dict(zip(["점수"] + c, co)), b)
    print(f"  팔 {len(ARMS)}개 준비 ({time.time()-t0:.0f}s)", flush=True)

    RES = {(nm, tg): decompose(EX, choose_stops(EX, A[1], folds, tg), TAIL, base_ok, texts)
           for nm, A in ARMS.items() for tg in TG}

    # [1] 손실 분해
    W = 150
    for tg in TG:
        print("\n" + "=" * W); print(f"[1] 손실 분해 — 목표 절감 {tg*100:.0f}%"); print("=" * W)
        print(f"  {'팔':<24}{'정확도':>7}{'절감':>7} │ 손실 합   A전  B전   C  (A후 B후) │ 부분답"
              + ("  원문" if texts else "") + " │ detector 로 줄일 수 있는 손실(A전+B전, 부분답 제외 시)")
        for nm in BASES:
            r = RES[nm, tg]; L = [x for x in r["recs"] if x["loss"]]
            c = {k: sum(x["kind"] == k for x in L) for k in ("A전", "B전", "C", "A후", "B후")}
            ab = [x for x in L if x["kind"] in ("A전", "B전")]
            print(f"  {nm:<24}{r['ok'].mean()*100:6.1f}%{r['sav']*100:6.1f}% │ {len(L):>5}  {c['A전']:>5}{c['B전']:>5}{c['C']:>5}"
                  f"  ({c['A후']:>2} {c['B후']:>3}) │ {sum(x['partial'] for x in L):>5}"
                  + (f"{sum(x['in_text'] for x in L):>6}" if texts else "")
                  + f" │ {len(ab)} ({sum(not x['partial'] for x in ab)})")
            if c["A후"] or c["B후"]:
                print("     ** 경고: 꼬리 뒤에서 멈췄는데 틀린 문제가 있다. 채점기·라벨 정합성을 볼 것")
        b = {x["ex_id"] for x in RES["base", tg]["recs"] if x["loss"]}
        for nm in BASES:
            if nm != "base":
                o = {x["ex_id"] for x in RES[nm, tg]["recs"] if x["loss"]}
                print(f"  base 와 {nm}: 둘 다 잃음 {len(b & o)}, base 만 {len(b - o)}, {nm} 만 {len(o - b)}")

    # [2] 꼬리 점검
    print("\n" + "=" * W); print("[2] 꼬리 점검 — commit 전 최고 점수가 commit 후 중앙값 이상인 A 문제의 비율 (낮을수록 좋음)"); print("=" * W)
    for nm in BASES:
        sh, n = pre_max_share(EX, ARMS[nm][1]); pa = pos_auc(EX, ARMS[nm][1])
        print(f"  {nm:<24} 원 AUC {pa[0]:.3f}  위치 통제 AUC {pa[2]:.3f}   전최고≥후중앙 {sh*100:5.1f}%  (commit 전 행이 있는 A {n}문제)")

    # [3] 속도
    def early(nm, tg):
        return np.array([x["early"] and x["group"] == "A" for x in RES[nm, tg]["recs"]])
    for tg in TG:
        print("\n" + "=" * W); print(f"[3] 속도 특징 — 목표 절감 {tg*100:.0f}%   (짝비교 상대 = 같은 바탕 점수만 쓴 팔. dh·h+dh·nopca 는 base)"); print("=" * W)
        print(f"  {'팔':<24}{'정확도':>7}{'절감':>7} │ A commit 전 정지   이 팔만:바탕만          │ 정확도 짝비교            │ 로지스틱 계수(표준화)")
        for nm, (_, _, co, b) in ARMS.items():
            r = RES[nm, tg]; e1, e0 = early(nm, tg), early(b, tg); o1, o0 = r["ok"], RES[b, tg]["ok"]
            if nm == b:
                x1 = x2 = "—"
            else:
                p, q = int((e1 & ~e0).sum()), int((~e1 & e0).sum()); x1 = f"{p}:{q} p={sign_p(p, q):.3g}"
                p, q = int((o1 & ~o0).sum()), int((~o1 & o0).sum()); x2 = f"{p}:{q} p={sign_p(p, q):.3g}"
            print(f"  {nm:<24}{o1.mean()*100:6.1f}%{r['sav']*100:6.1f}% │ {int(e1.sum()):>8}          {x1:<22} │ {x2:<22} │ "
                  + ("" if co is None else "  ".join(f"{f}={c:+.2f}" for f, c in co.items())))

    # 사전 판정
    tg = 0.5
    if tg in TG:
        P, M = f"base+v+r(k{PRIMARY_K})", f"base+m(k{PRIMARY_K})"
        e1, e0, em = early(P, tg), early("base", tg), early(M, tg)
        a1, b1 = int((e1 & ~e0).sum()), int((~e1 & e0).sum()); p = sign_p(a1, b1)
        r1, r0 = RES[P, tg], RES["base", tg]; dsav = r1["sav"] - r0["sav"]
        c1 = bool(e1.sum() < e0.sum() and p < 0.05)
        c2 = bool(r1["ok"].mean() >= r0["ok"].mean() and abs(dsav) <= 0.02)
        c3 = bool(e1.sum() < em.sum())
        yn = lambda c: "충족" if c else "미충족"
        print("\n" + "=" * W); print(f"[판정] {P} 대 base, 50% 목표 (기준은 파일 맨 위에 미리 고정)"); print("=" * W)
        print(f"  ① commit 전 정지 {int(e0.sum())} → {int(e1.sum())}, 짝 {a1}:{b1} p={p:.3g}   {yn(c1)}")
        print(f"  ② 정확도 {r0['ok'].mean()*100:.1f}% → {r1['ok'].mean()*100:.1f}%, 절감 차이 {dsav*100:+.1f}%p   {yn(c2)}")
        print(f"  ③ 대조군 {M} 의 commit 전 정지 {int(em.sum())} 보다 적음   {yn(c3)}")
        print(f"  → {'통과' if c1 and c2 and c3 else '미통과'}")

    if a.dump:
        os.makedirs(os.path.dirname(a.dump) or ".", exist_ok=True)
        json.dump(dict(grader=GRADER, folds=[[int(EX[i]["ex_id"]) for i in f] for f in folds],
                       arms={f"{nm}|{int(round(tg*100))}": dict(acc=float(r["ok"].mean()), sav=r["sav"],
                             recs=[x for x in r["recs"] if x["loss"] or x["early"]] if nm not in BASES else r["recs"])
                             for (nm, tg), r in RES.items()}),
                  open(a.dump + ".json", "w"), ensure_ascii=False)
        np.savez_compressed(a.dump + ".npz", ex_id=np.concatenate([np.full(len(e["ts"]), e["ex_id"]) for e in EX]),
                            t=np.concatenate([e["ts"] for e in EX]),
                            **{"score_" + nm: np.concatenate(S).astype(np.float32) for nm, (_, S) in BASES.items()},
                            **{f"hr_k{k}": np.concatenate(v).astype(np.float32) for k, v in HR.items()})
        print(f"\n[dump] {a.dump}.json  {a.dump}.npz")
    print(f"\n총 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
