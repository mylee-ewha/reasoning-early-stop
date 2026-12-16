#!/usr/bin/env python3
"""
detector 점수의 위치 의존 진단. quartile_paired --dump-stops 출력을 여러 개 받아 나란히 비교.

행마다 (그 행에서 멈추면 읽게 되는 probe 기준) 세 종류로 나눈다
  꼬리   : 최종 답(완주) / 캡 답(절단)이 끝까지 유지되는 구간
  앞쪽 굳음: 최종 답과 다르고, 직전 probe 와 같은 답(다른 답으로 굳어 있던 중)
  흔들림 : 최종 답과 다르고, 직전 probe 와도 다른 답
그리고 꼬리 vs 앞쪽 굳음 / 꼬리 vs 흔들림 을 가르는 AUC 를 세 가지로 낸다
  점수      : detector 점수 그대로
  위치만    : 상대위치 t/think_len 만으로 (배포 불가 — 최종 길이를 앎. 교란의 크기 측정용)
  위치통제후: 상대위치 10구간 안에서만 AUC → 행 수 가중평균. 위치를 넘는 신호
점수만 오르고 위치통제후가 그대로면 위치를 더 배운 것이다.

사용:
  CAVES_GRADER=eq_math3 python src/pos_auc.py results/deploy/stops_L36_g3_30.json \
      results/deploy/stops_L36_g3_label3_30.json ...
"""
import json, os, sys
from bisect import bisect_left

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import _eq, ans_at  # noqa: E402


def eq(a, b):
    return a is not None and b is not None and bool(_eq(a, b))


def table(path, nb=10):
    R = json.load(open(path))["records"]
    out = {}
    for g in "AB":
        rows = []
        for r in R:
            if r["group"] != g:
                continue
            ps = r["probes"]; pt = [p["t"] for p in ps]
            ref = r["pred"] if r["fin"] else ans_at(ps, r["think_len"])
            safe = [eq(p["ans"], ref) for p in ps]
            j = len(ps)
            while j > 0 and safe[j - 1]:
                j -= 1
            t0 = pt[j] if j < len(ps) else None
            for t, s in zip(r["ts"], r["score"]):
                k = bisect_left(pt, t)
                if k >= len(ps):
                    continue
                rp = t / r["think_len"]
                if t0 is not None and pt[k] >= t0:
                    rows.append((s, rp, "tail"))
                elif not safe[k]:
                    rows.append((s, rp, "plateau" if k > 0 and eq(ps[k]["ans"], ps[k - 1]["ans"]) else "other"))
        S = np.array([x[0] for x in rows]); P = np.array([x[1] for x in rows]); K = np.array([x[2] for x in rows])
        bins = np.minimum((P * nb).astype(int), nb - 1)
        for neg in ("plateau", "other"):
            m = (K == "tail") | (K == neg); y = (K[m] == "tail").astype(int)
            num = den = 0
            for b in range(nb):
                mb = m & (bins == b); yb = (K[mb] == "tail").astype(int)
                if 0 < yb.sum() < len(yb):
                    num += roc_auc_score(yb, S[mb]) * mb.sum(); den += mb.sum()
            out[(g, neg)] = (roc_auc_score(y, S[m]), roc_auc_score(y, P[m]), num / den)
    return out


def main():
    paths = sys.argv[1:]
    T = [table(p) for p in paths]
    for p in paths:
        print(f"  [{paths.index(p) + 1}] {p}")
    print(f"{'':<24}" + "".join(f"│ [{i + 1}] {'점수':>6}{'위치만':>8}{'위치통제후':>11} " for i in range(len(paths))))
    for g in "AB":
        for neg, name in (("plateau", "앞쪽 굳음"), ("other", "흔들림")):
            print(f"{g} 꼬리 vs {name:<14}" + "".join(
                f"│ {t[(g, neg)][0]:10.3f}{t[(g, neg)][1]:8.3f}{t[(g, neg)][2]:11.3f} " for t in T))


if __name__ == "__main__":
    main()