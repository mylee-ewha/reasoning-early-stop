#!/usr/bin/env python3
"""aime_replay.py — AIME 32k 오프라인 replay: 목표 절감률별 fixed T / detector / detector+검증기 (CPU).

논문 AIME 재보정(aime_oof_calibration.json)과 같은 절차를 따른다.
  - fold: oof 파일의 train_ids / test_ids 를 그대로 사용 (5-fold, 학습 48 / 평가 12)
  - detector 점수: official_v6/cases.json 의 pca_scores (v6, PCA256)
  - τ 후보: 학습 문항 점수의 1%–99.9% 분위수 120개 / T 후보: 128토큰 간격
  - 학습 폴드에서 정답 없이 목표 절감률에 가장 가까운 τ·T 를 고르고 평가 폴드에 적용
  - detector: 처음 score > τ 인 지점 이후 첫 Arm A probe 에서 멈추고 그 답을 낸다
  - fixed T: T 에서 멈추고 T 이전 가장 최근 probe 답을 낸다
  - +검증기: detector 가 발화한 probe 에서 검증기가 승인해야 멈춘다. 거절하면 다음 발화로.
             τ 는 팔마다 학습 폴드에서 따로 고른다(MATH Table 17 과 같음). 거절 1회당 --cost 토큰
  - oracle: 관측된 정착(commit_t)에서 멈춘다 (상한)

먼저 30% 목표에서 고른 τ·T 가 oof 파일 값과 같은지, 결과가 논문(detector 51.7% / 25.1%,
fixed T 63.3%)과 같은지 확인한다. 같아야 다른 목표의 결과를 믿을 수 있다.

사용:
  python aime_replay.py \\
     --cases /home2/yejin/aime_l36_pca_complete_003/official_v6/cases.json \\
     --oof /home2/yejin/aime_l36_pca_complete_003/official_v6/aime_oof_calibration.json \\
     --results /home2/yejin/aime_l36_transfer32k_001/results \\
     --vnoise ~/reasoning-early-stop/results/aime/aime_vnoise.jsonl      # 없으면 검증기 팔 생략

150문항(확장 포함): --results 두 폴더를 쉼표로, --oof 시드 3개를 쉼표로 주면 평균±표준편차로 찍는다.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from collections import Counter


def parse_int(s):
    if s is None:
        return None
    m = re.fullmatch(r"\s*0*(\d{1,3})\s*", str(s))
    if m:
        return int(m.group(1))
    m = re.fullmatch(r"\s*0+\s*", str(s))
    return 0 if m else None


def load(a):
    cases = {c["item_id"]: c for c in json.load(open(a.cases))}
    E = {}
    files = sorted(f for d in a.results.split(",") for f in glob.glob(os.path.join(os.path.expanduser(d.strip()), "*.json")))
    for f in files:
        d = json.load(open(f))
        iid = d["item_id"]
        if iid not in cases:
            continue
        c = cases[iid]
        L = int(c["baseline"]["reasoning_tokens"])
        probes = sorted(({"t": p["t"], "ans": parse_int(p.get("answer"))}
                         for p in d.get("probes", []) if p["t"] <= L), key=lambda p: p["t"])
        sc = sorted((s for s in c["pca_scores"] if s["t"] < L), key=lambda s: s["t"])
        E[iid] = dict(id=iid, L=L, gold=parse_int(d.get("gold")), probes=probes,
                      ts=np.array([s["t"] for s in sc]), sc=np.array([s["score"] for s in sc]),
                      base_ok=bool(c["baseline"].get("gt_correct")),
                      commit=(c.get("pca_timing") or {}).get("commit_t"),
                      status=(c.get("pca_timing") or {}).get("status"))
        prepare(E[iid])
    return E


def prepare(e):
    """멈출 수 있는 probe 지점(U)마다, 그 지점으로 올림되는 detector 점수의 최댓값(m)을 미리 계산.
    det_stop / veto_stop 이 점수 위치를 하나씩 훑던 것과 결과는 같고 훨씬 빠르다:
    점수 위치를 probe 로 올림하면 시간 순서가 유지되므로, 'τ 를 넘는 점수 위치를 차례로 보며 처음 보는 probe'
    = 'm > τ 인 probe 를 시간 순서로'."""
    pt = np.array([p["t"] for p in e["probes"]], dtype=np.int64)
    U = np.unique(pt[pt < e["L"]])
    m = np.full(len(U), -np.inf)
    if len(U) and len(e["ts"]):
        k = np.searchsorted(pt, e["ts"], side="left")
        ok = k < len(pt)
        snapped = np.where(ok, pt[np.minimum(k, len(pt) - 1)], -1)
        ok &= (snapped >= 0) & (snapped < e["L"])
        u = np.searchsorted(U, snapped[ok])
        np.maximum.at(m, u, e["sc"][ok])
    e["U"], e["m"] = U, m
    e["ansU"] = [ans_at(e["probes"], int(t)) for t in U]
    e["vok"] = {}


def snap_up(probes, t, L):
    for p in probes:
        if p["t"] >= t:
            return p["t"] if p["t"] < L else None
    return None


def ans_at(probes, t):
    best = None
    for p in probes:
        if p["t"] <= t:
            best = p["ans"]
        else:
            break
    return best


# stop = None(끝까지) 또는 (쓴 토큰, 답)
def det_stop(e, tau):
    hit = np.flatnonzero(e["m"] > tau)
    if not len(hit):
        return None
    i = hit[0]
    return int(e["U"][i]), e["ansU"][i]


def fix_stop(e, T):
    return (T, ans_at(e["probes"], T)) if T < e["L"] else None


def veto_stop(e, tau, V, thr):
    """V: {t: 값} (KL 또는 log_u). 값 <= thr 이면 승인. 없는 지점은 거절로 센다."""
    key = (id(V), thr)
    if key not in e["vok"]:
        e["vok"][key] = np.array([(V.get(int(t)) is not None and V.get(int(t)) <= thr) for t in e["U"]], bool)
    hit = np.arange(len(e["U"])) if tau is None else np.flatnonzero(e["m"] > tau)   # None = 모든 probe
    okh = np.flatnonzero(e["vok"][key][hit])
    if not len(okh):
        return None, len(hit)
    i = hit[okh[0]]
    return (int(e["U"][i]), e["ansU"][i]), int(okh[0])


def evaluate(Es, stops, extra=None):
    tot = used = 0.0
    ok = []
    for i, (e, s) in enumerate(zip(Es, stops)):
        tot += e["L"]
        if s is None:
            used += e["L"]
            ok.append(e["base_ok"])
        else:
            used += s[0]
            ok.append(s[1] is not None and e["gold"] is not None and s[1] == e["gold"])
        if extra is not None:
            used += extra[i]
    return 1 - used / tot, np.array(ok, bool)


def odet_stop(e, V, thr):
    """정착 oracle detector + 실제 검증기: 정착 시점 이후의 probe 만 후보, 그중 검증기가 처음 승인한 곳에서 멈춤."""
    c = e["commit"]
    if c is None or c >= e["L"]:
        return None, 0
    key = (id(V), thr)
    if key not in e["vok"]:
        e["vok"][key] = np.array([(V.get(int(t)) is not None and V.get(int(t)) <= thr) for t in e["U"]], bool)
    hit = np.flatnonzero(e["U"] >= c)
    okh = np.flatnonzero(e["vok"][key][hit])
    if not len(okh):
        return None, len(hit)
    i = hit[okh[0]]
    return (int(e["U"][i]), e["ansU"][i]), int(okh[0])


def pick(Es, target, cands, mk):
    best, bd = cands[0], 9e9
    for c in cands:
        r = mk(Es, c)
        s, _ = evaluate(Es, *r) if isinstance(r, tuple) else evaluate(Es, r)
        if abs(s - target) < bd:
            best, bd = c, abs(s - target)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--oof", required=True, help="쉼표로 여러 개 → fold 시드별 평균±표준편차")
    ap.add_argument("--results", required=True, help="결과 폴더, 쉼표로 여러 개")
    ap.add_argument("--vnoise", default=None, help="검증기 측정 jsonl, 쉼표로 여러 개")
    ap.add_argument("--targets", default="0.1,0.15,0.2,0.3,0.5,0.7")
    ap.add_argument("--save", default=None, help="표 숫자를 json 으로 저장할 경로 (선택)")
    ap.add_argument("--kl-cell", default="18|2")
    ap.add_argument("--kl-thr", type=float, default=8.33933e-08, help="MATH 수치 0 기준")
    ap.add_argument("--log-thr", default="-12,-14", help="log clean 기준, 쉼표로 여러 개")
    ap.add_argument("--cost", type=float, default=12.0, help="거절 1회당 probe 비용(토큰)")
    ap.add_argument("--grid", choices=["quantile", "fine"], default="quantile",
                    help="τ 후보: quantile = 전체 점수 분위 120개(기존, 재현 확인용) / "
                         "fine = 거기에 학습 문항별 최고 점수 바로 아래 값을 더함 (절감이 계단처럼 건너뛰는지 볼 때)")
    ap.add_argument("--math-tau", type=float, default=None,
                    help="MATH 에서 정한 τ 를 그대로 쓰는 행 추가 (AIME 에서 다시 고르지 않음). 예: 0.9668964923705242")
    ap.add_argument("--ablation", action="store_true",
                    help="부품을 하나씩 oracle 로 바꾼 행 추가: detector + 정착 oracle 검증기 / 정착 oracle detector + 실제 검증기")
    ap.add_argument("--log-auto", action="store_true",
                    help="log clean 기준도 --log-thr 후보 중에서 학습 폴드로 고르는 행 추가 (시험 문항을 보고 기준을 고르지 않게)")
    ap.add_argument("--verifier-only", action="store_true",
                    help="detector 없이 검증기만으로 멈추는 행 추가 (모든 probe 에서 검증기 확인)")
    a = ap.parse_args()

    E = load(a)
    oofs = [x.strip() for x in a.oof.split(",") if x.strip()]
    fold_sets = [json.load(open(os.path.expanduser(x)))["folds"] for x in oofs]
    ids = sorted(E)
    print(f"[데이터] 문항 {len(E)}개, fold 파일 {len(oofs)}개 × {len(fold_sets[0])}-fold, "
          f"정답 파싱 실패 {sum(E[i]['gold'] is None for i in ids)}개")
    missing = sorted({i for fs in fold_sets for f in fs for i in f["test_ids"]} - set(E))
    if missing:
        print(f"[주의] fold 에는 있는데 결과/cases 에 없는 문항 {len(missing)}개: {missing[:5]}...")

    VK, VL = {}, {}
    for vf in [x.strip() for x in (a.vnoise or "").split(",") if x.strip()]:
        vf = os.path.expanduser(vf)
        if not os.path.exists(vf):
            print(f"[검증기] 파일 없음, 건너뜀: {vf}")
            continue
        for l in open(vf):
            if l.strip():
                r = json.loads(l)
                VK[r["item_id"]] = {p["t"]: p["cells"][a.kl_cell]["kl"] for p in r["points"] if a.kl_cell in p["cells"]}
                VL[r["item_id"]] = {p["t"]: p["log_u"] for p in r["points"]}
    if VK:
        neg = [-v for d in VK.values() for v in d.values() if v < 0]
        print(f"[검증기] {len(VK)}/{len(ids)}문항의 측정값 사용 (없는 문항은 매번 거절로 셈). KL 기준 {a.kl_thr:.3g} (MATH)."
              + (f" 참고: AIME 음수 KL |값| 99% 분위 = {np.quantile(neg, 0.99):.3g}" if neg else ""))
    else:
        print("[검증기] --vnoise 없음 → fixed T / detector 만")

    arms = [("fixed T", "fix"), ("detector", "det")]
    if a.math_tau is not None:
        arms.append(("[MATH τ] detector", ("mtau", None, None, a.math_tau)))
    if VK:
        arms.append(("detector + KL", ("veto", VK, a.kl_thr)))
        for thr in [float(x) for x in a.log_thr.split(",")]:
            arms.append((f"detector + log clean ≤ {thr:g}", ("veto", VL, thr)))
        if a.math_tau is not None:
            arms.append(("[MATH τ] detector + KL", ("mtau", VK, a.kl_thr, a.math_tau)))
            for thr in [float(x) for x in a.log_thr.split(",")]:
                arms.append((f"[MATH τ] detector + log ≤ {thr:g}", ("mtau", VL, thr, a.math_tau)))
        if a.ablation:
            VC = {i: {int(t): (0.0 if E[i]["commit"] is not None and t >= E[i]["commit"] else 1.0) for t in E[i]["U"]}
                  for i in E}
            arms.append(("[절제] detector + 정착 oracle 검증기", ("veto", VC, 0.5)))
            for thr in [float(x) for x in a.log_thr.split(",")]:
                arms.append((f"[절제] 정착 oracle detector + log ≤ {thr:g}", ("odet", VL, thr)))
        if a.log_auto:
            arms.append(("detector + log clean (기준 자동)", ("vauto", VL, [float(x) for x in a.log_thr.split(",")])))
        if a.verifier_only:
            arms.append(("검증기만 KL", ("vonly", VK, a.kl_thr)))
            for thr in [float(x) for x in a.log_thr.split(",")]:
                arms.append((f"검증기만 log clean ≤ {thr:g}", ("vonly", VL, thr)))

    oracle = [(E[i]["commit"], ans_at(E[i]["probes"], E[i]["commit"]))
              if E[i]["commit"] is not None and E[i]["commit"] < E[i]["L"] else None for i in ids]
    so, oo = evaluate([E[i] for i in ids], oracle)
    _, ob = evaluate([E[i] for i in ids], [None] * len(ids))
    print(f"[전체] 베이스 {ob.mean()*100:.1f}% ({ob.sum()}/{len(ids)})   oracle {oo.mean()*100:.1f}% / 절감 {so*100:.1f}%\n")

    def run(tgt, folds):
        res, chk = {}, []
        chosen = {}
        for name, kind in arms:
            stops, extra = {}, {}
            for fi, f in enumerate(folds):
                tr = [E[i] for i in f["train_ids"] if i in E]
                te = [E[i] for i in f["test_ids"] if i in E]
                if kind[0] == "mtau" and not isinstance(kind, str):
                    _, V, thr, tau_m = kind
                    for e in te:
                        if V is None:
                            stops[e["id"]], extra[e["id"]] = det_stop(e, tau_m), 0.0
                        else:
                            s_, n = veto_stop(e, tau_m, V.get(e["id"], {}), thr)
                            stops[e["id"]], extra[e["id"]] = s_, n * a.cost
                    continue
                if kind == "fix":
                    mx = max(e["L"] for e in tr)
                    c = pick(tr, tgt, list(range(128, mx + 128, 128)),
                             lambda Es, T: [fix_stop(e, T) for e in Es])
                    for e in te:
                        stops[e["id"]], extra[e["id"]] = fix_stop(e, c), 0.0
                    if abs(tgt - 0.3) < 1e-9 and "fixed_t" in f:
                        chk.append(("T", fi, c, f["fixed_t"]))
                else:
                    g = list(np.quantile(np.concatenate([e["sc"] for e in tr]), np.linspace(0.01, 0.999, 120)))
                    if a.grid == "fine":
                        tops = [float(e["m"][np.isfinite(e["m"])].max()) for e in tr if np.isfinite(e["m"]).any()]
                        g = sorted(set(g) | {x - 1e-9 for x in tops})
                    if kind[0] == "vauto":
                        _, V, thrs = kind
                        cand = []
                        for thr in thrs:
                            def mk(Es, tau, V=V, thr=thr):
                                r = [veto_stop(e, tau, V.get(e["id"], {}), thr) for e in Es]
                                return [x[0] for x in r], [x[1] * a.cost for x in r]
                            c = pick(tr, tgt, g, mk)
                            sv_tr, ok_tr = evaluate(tr, *mk(tr, c))
                            cand.append((thr, c, sv_tr, ok_tr.mean()))
                        # 학습 폴드에서: 목표 절감(-2%p 여유)에 닿는 기준 중 정확도가 가장 높은 것, 없으면 절감이 가장 큰 것
                        ok_c = [x for x in cand if x[2] >= tgt - 0.02]
                        thr, c, _, _ = max(ok_c, key=lambda x: (x[3], x[2])) if ok_c else max(cand, key=lambda x: x[2])
                        chosen.setdefault(name, []).append(thr)
                        for e in te:
                            s_, n = veto_stop(e, c, V.get(e["id"], {}), thr)
                            stops[e["id"]], extra[e["id"]] = s_, n * a.cost
                    elif kind[0] == "odet":
                        _, V, thr = kind
                        for e in te:
                            s_, n = odet_stop(e, V.get(e["id"], {}), thr)
                            stops[e["id"]], extra[e["id"]] = s_, n * a.cost
                    elif kind[0] == "vonly":
                        _, V, thr = kind
                        for e in te:
                            s_, n = veto_stop(e, None, V.get(e["id"], {}), thr)
                            stops[e["id"]], extra[e["id"]] = s_, n * a.cost
                    elif kind == "det":
                        c = pick(tr, tgt, g, lambda Es, tau: [det_stop(e, tau) for e in Es])
                        for e in te:
                            stops[e["id"]], extra[e["id"]] = det_stop(e, c), 0.0
                        if abs(tgt - 0.3) < 1e-9 and "pca_tau" in f:
                            chk.append(("τ", fi, c, f["pca_tau"]))
                    else:
                        _, V, thr = kind

                        def mk(Es, tau, V=V, thr=thr):
                            r = [veto_stop(e, tau, V.get(e["id"], {}), thr) for e in Es]
                            return [x[0] for x in r], [x[1] * a.cost for x in r]
                        c = pick(tr, tgt, g, mk)
                        for e in te:
                            s, n = veto_stop(e, c, V.get(e["id"], {}), thr)
                            stops[e["id"]], extra[e["id"]] = s, n * a.cost
            Es = [E[i] for i in ids]
            sv, ok = evaluate(Es, [stops.get(i) for i in ids], [extra.get(i, 0.0) for i in ids])
            ncal = sum(extra.get(i, 0.0) for i in ids) / a.cost / len(ids)
            res[name] = (ok, sv, ncal)
        res["_chosen"] = chosen
        return res, chk

    def ms(xs, pct=True):
        xs = np.array(xs) * (100 if pct else 1)
        return f"{xs.mean():.1f}" + (f"±{xs.std(ddof=1):.1f}" if len(xs) > 1 else "")

    rows = []
    for tgt in [float(x) for x in a.targets.split(",")]:
        runs = [run(tgt, fs) for fs in fold_sets]
        print("=" * 92)
        print(f"목표 {tgt*100:.0f}%" + ("   ← oracle 상한보다 높음" if tgt > so else "   (oracle 상한 이하)")
              + (f"   [fold 시드 {len(runs)}개: 평균±표준편차]" if len(runs) > 1 else ""))
        print("=" * 92)
        for k, (_, chk) in enumerate(runs):
            if chk:
                same = all(abs(x[2] - x[3]) < 1e-6 for x in chk)
                print(f"  [재현 확인 {os.path.basename(oofs[k])}] 학습 폴드에서 고른 값 vs oof 파일: "
                      + ("모두 같음" if same else "다름 → " + str(chk)))
        print(f"  {'정책':<32}{'정확도':>12}{'절감':>12}{'oracle 대비':>13}{'거절/문제':>11}   망침 고침(vs 베이스, 평균)")
        for name, _ in arms:
            R = [r[name] for r, _ in runs]
            acc = [ok.mean() for ok, _, _ in R]
            sv = [x for _, x, _ in R]
            nc = np.mean([x for _, _, x in R])
            lost = np.mean([np.sum(ob & ~ok) for ok, _, _ in R])
            gain = np.mean([np.sum(~ob & ok) for ok, _, _ in R])
            print(f"  {name:<32}{ms(acc):>11}%{ms(sv):>11}%{np.mean(sv)/so*100:11.0f}%{nc:10.2f}   {lost:>5.1f} {gain:>5.1f}")
            rows.append({"target": tgt, "policy": name, "acc": acc, "saving": sv, "rejections_per_item": nc,
                         "lost": lost, "gained": gain})
        ch = Counter(t for r, _ in runs for v in r["_chosen"].values() for t in v)
        if ch:
            print("  [기준 자동] 폴드마다 고른 log clean 기준: " + ", ".join(f"{k:g} ×{v}" for k, v in sorted(ch.items())))
        print()
    print(f"oracle: 베이스 {ob.mean()*100:.1f}%, 절감 {so*100:.1f}% (관측된 정착에서 멈춤). 정확도 분모는 {len(ids)}문항 전부(판정 불가는 오답).")
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.save))), exist_ok=True)
        json.dump({"n": len(ids), "oof_files": oofs, "base_acc": float(ob.mean()), "oracle_acc": float(oo.mean()),
                   "oracle_saving": float(so), "rows": rows}, open(os.path.expanduser(a.save), "w"), indent=1, default=float)
        print(f"[저장] {a.save}")


if __name__ == "__main__":
    main()