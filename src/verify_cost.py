#!/usr/bin/env python3
"""
detector + KL 검증기의 검증 비용 (2026-12-22, 오프라인, GPU 불필요).

질문: 위치를 지운 detector 는 일찍·자주 발화한다. 가역 정지에서는 이른 발화를 KL 검증기가
      거르므로 정확도는 회복되지만(30%: s1 93.0 vs ridge+rel 92.2), 그 대가는 검증 호출 수다.
      detector 마다 "문제당 검증 몇 번으로 그 정확도를 샀나"를 센다.

절차 (quartile_paired --dump-stops 의 KL 팔을 그대로 재현)
  각 문제에서 점수 > tau_kl 인 행을 시간순으로 보고, 다음 probe 점으로 올린다(같은 점은 1회).
  그 점의 KL ≤ thr 이면 수락(정지), 아니면 거절하고 계속. KL 이 없는 점은 통과 처리(원 코드와 동일).
  재현한 정지 지점이 dump 의 stop_kl 과 다르면 경고한다.

출력 (detector 마다)
  정확도 / 절감(거절 비용 제외, 포함) / 문제당 검증 호출(평균·중앙·최대) / 문제당 거절 /
  A 집단에서 commit 이전 호출 비율 / forward 수(검증 1회 = clean 1 + noisy 3) / vs 첫 dump 짝비교

사용:
  CAVES_GRADER=eq_math3 python src/verify_cost.py results/deploy/stops_L36_g3_{tgt}.json \
      results/deploy/stops_L36_g3_ridge_rel_{tgt}.json ... --targets 30,50
  ({tgt} 는 30, 50 으로 바뀐다. 첫 파일이 짝비교 기준)
"""
import argparse, json, os, sys
from bisect import bisect_left

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import _eq, GRADER, ans_at, sign_p  # noqa: E402

PROBE_COST = 15.8
PASSES_PER_CHECK = 4


def snap_up(pt, t):
    k = bisect_left(pt, t)
    return pt[k] if k < len(pt) else None


def replay(r, thr):
    pt = [p["t"] for p in r["probes"]]
    kl = {int(k): v for k, v in (r.get("kl") or {}).items()}
    if not kl:
        return None, 0, 0, 0          # KL 이 아예 없는 문제(500 중 1)는 원 코드처럼 KL 팔에서 제외
    s = np.asarray(r["score"]); ts = r["ts"]
    seen, checks, rej, pre, chosen = set(), 0, 0, 0, None
    for h in np.where(s > r["tau_kl"])[0]:
        t = snap_up(pt, int(ts[h]))
        if t is None or t in seen or t >= r["think_len"]:
            continue
        seen.add(t); checks += 1
        if r["commit"] is not None and t < r["commit"]:
            pre += 1
        v = kl.get(t)
        if v is None or v <= thr:
            chosen = t
            break
        rej += 1
    return chosen, checks, rej, pre


def analyze(path):
    d = json.load(open(path)); thr = d["thr"]
    R = sorted(d["records"], key=lambda r: r["ex_id"])
    used = tot = 0.0; ok, chk, rejs, mism = [], [], [], 0
    preA = totA = 0
    for r in R:
        c, n, rj, pre = replay(r, thr)
        if c != r["stop_kl"]:
            mism += 1
        L = r["think_len"]; tot += L
        if c is None:
            used += L; ok.append(r["base_ok"])
        else:
            used += c
            a = ans_at(r["probes"], c)
            ok.append(bool(a is not None and _eq(a, r["gold"])))
        chk.append(n); rejs.append(rj)
        if r["group"] == "A":
            preA += pre; totA += n
    chk, rejs, ok = np.array(chk), np.array(rejs), np.array(ok)
    sav = 1 - used / tot
    sav_c = 1 - (used + PROBE_COST * rejs.sum()) / tot
    return dict(ids=[r["ex_id"] for r in R], ok=ok, sav=sav, sav_c=sav_c, chk=chk, rej=rejs,
                preA=preA / max(totA, 1), mism=mism, n=len(R),
                stored_acc=np.mean([r["kl_ok"] for r in R]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--targets", default="30,50")
    a = ap.parse_args()
    print(f"[채점] {GRADER}   검증 1회 = forward {PASSES_PER_CHECK}회(clean 1 + noisy 3), 거절 1회 = {PROBE_COST} 토큰")
    for tg in a.targets.split(","):
        paths = [p.replace("{tgt}", tg) for p in a.dumps]
        print("\n" + "=" * 132)
        print(f"목표 {tg}%   (+KL 팔, 문제 단위)")
        print("=" * 132)
        print(f"  {'detector':30s} {'정확도':>6s} {'절감':>6s} {'절감*':>6s} │ {'검증/문제':>9s} {'중앙':>4s} {'최대':>4s} "
              f"{'거절/문제':>9s} {'A:commit전':>10s} {'forward/문제':>12s} │ vs 첫 dump")
        base = None
        for p in paths:
            if not os.path.exists(p):
                print(f"  {os.path.basename(p):30s} (없음)"); continue
            r = analyze(p)
            if base is None:
                base = r
            assert r["ids"] == base["ids"], "dump 들의 문제 집합이 다름"
            v = (int(np.sum(r["ok"] & ~base["ok"])), int(np.sum(~r["ok"] & base["ok"])))
            name = os.path.basename(p).replace("stops_L36_g3_", "").replace(f"_{tg}.json", "") or "s1"
            name = "s1 (기존)" if name in ("", f"{tg}.json") or p.endswith(f"stops_L36_g3_{tg}.json") else name
            warn = f"  ⚠ 재현 불일치 {r['mism']}" if r["mism"] else ""
            print(f"  {name:30s} {r['ok'].mean()*100:5.1f}% {r['sav']*100:5.1f}% {r['sav_c']*100:5.1f}% │ "
                  f"{r['chk'].mean():9.2f} {int(np.median(r['chk'])):4d} {r['chk'].max():4d} "
                  f"{r['rej'].mean():9.2f} {r['preA']*100:9.1f}% {r['chk'].mean()*PASSES_PER_CHECK:12.1f} │ "
                  f"{v[0]:3d}:{v[1]:<3d} p={sign_p(*v):.3g}{warn}")
    print("\n읽는 법")
    print("  · 절감 = 거절 비용 제외, 절감* = 거절 1회당 probe 토큰을 뺀 값. 검증 forward 비용은 어느 쪽에도 없음.")
    print("  · A:commit전 = A 집단의 검증 호출 중 commit 이전 지점에서 한 비율(=이른 발화를 검증기가 받아낸 몫).")
    print("  · 같은 정확도라면 검증/문제가 작을수록 detector 가 제 몫을 한 것.")


if __name__ == "__main__":
    main()