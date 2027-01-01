#!/usr/bin/env python3
"""aime_first_cross.py — "타우를 처음 넘으면 멈춤"이 긴 풀이에서 손해인지 확인 (CPU, 몇 분).

가설 (예진, 2026-12-26): AIME 에서 풀이가 길수록 경보기가 잘못 울리는 횟수가 늘어난다.

  [0] 자체 점검: 목표 20% 의 멈춤 분류가 12/23 문서 3절 표와 같은지
  [1] A 문항을 길이로 3등분: 정착 전에 멈춘 비율
  [2] A 문항을 '정착 전 확인 횟수'로 3등분: 정착 전에 멈춘 비율 + 한 번 확인할 때 타우를 넘는 비율
  [3] (--rules 를 붙였을 때만) 멈춤 규칙 비교: 처음 넘으면 멈춤 / 연속 k번 넘으면 멈춤 / 최근 k번 평균이 넘으면 멈춤
      규칙마다 τ 는 학습 폴드에서 같은 목표 절감률로 다시 고른다. 미래 점수는 쓰지 않는다.

aime_replay.py, aime_followup.py 의 함수를 그대로 쓴다 → 같은 폴더(src)에 두고 실행.

1단계
  python /home/yejin/reasoning-early-stop/src/aime/aime_first_cross.py \\
     --cases /home2/yejin/aime150/cases150.json \\
     --oof /home2/yejin/aime150/oof150_seed42.json,/home2/yejin/aime150/oof150_seed43.json,/home2/yejin/aime150/oof150_seed44.json \\
     --results /home2/yejin/aime_l36_transfer32k_001/results,/home2/yejin/aime_ext32k_001/results \\
     --save /home2/yejin/aime150/first_cross.json
2단계: 위 명령 끝에 --rules 추가
"""
import argparse
import json
import os

import numpy as np

import aime_followup as F
import aime_replay as R

# 12/23 문서(v2) 3절, 목표 20%: 멈춘 곳별 문항 수 (fold 시드 3개 평균)
DOC20 = {"A 정착 전": 14.7, "A 정착 후": 70.3, "B": 5.0, "C": 1.0, "멈추지 않음": 59.0}


def roll(x, k, how):
    """최근 k개(현재 포함)의 평균 또는 최솟값. k개가 모이기 전에는 멈추지 않도록 -inf."""
    out = np.full(len(x), -np.inf)
    if len(x) >= k:
        w = np.lib.stride_tricks.sliding_window_view(x, k)
        out[k - 1:] = w.mean(1) if how == "mean" else w.min(1)
    return out


def with_rule(E, k, how):
    """점수를 바꾼 복사본. 최솟값 > τ 는 '연속 k번 모두 τ 를 넘음'과 같다."""
    out = {}
    for i, e in E.items():
        c = dict(e)
        c["sc"] = roll(e["sc"], k, how)
        R.prepare(c)
        out[i] = c
    return out


def grid(tr):
    s = np.concatenate([e["sc"] for e in tr])
    g = set(np.quantile(s[np.isfinite(s)], np.linspace(0.01, 0.999, 120)))
    g |= {float(e["m"][np.isfinite(e["m"])].max()) - 1e-9 for e in tr if np.isfinite(e["m"]).any()}
    return sorted(g)


def run_det(E, folds, tgt):
    """{id: (멈춤 또는 None, τ)}"""
    out = {}
    for f in folds:
        tr = [E[i] for i in f["train_ids"] if i in E]
        tau = R.pick(tr, tgt, grid(tr), lambda Es, c: [R.det_stop(e, c) for e in Es])
        for i in f["test_ids"]:
            if i in E:
                out[i] = (R.det_stop(E[i], tau), tau)
    return out


def where(e, s):
    if s is None:
        return "멈추지 않음"
    if e["grp"] == "A":
        return "A 정착 전" if s[0] < e["commit"] else "A 정착 후"
    return e["grp"]


def pre_rows(e):
    """정착 전 멈춤을 일으킬 수 있는 점수들 (다음 probe 로 올림한 위치가 정착보다 앞). B 는 전체."""
    pt = np.array([p["t"] for p in e["probes"]])
    if not len(pt) or not len(e["ts"]):
        return np.array([])
    k = np.searchsorted(pt, e["ts"], side="left")
    snapped = np.where(k < len(pt), pt[np.minimum(k, len(pt) - 1)], np.iinfo(np.int64).max)
    end = e["commit"] if e["grp"] == "A" else e["L"]
    return e["sc"][snapped < end]


def rank(x):
    x = np.asarray(x, float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    top = np.cumsum(cnt)
    return (top - (cnt - 1) / 2)[inv]


def spearman_perm(x, y, n=20000, seed=0):
    rx, ry = rank(x), rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if d == 0:
        return float("nan"), float("nan")
    r = (rx * ry).sum() / d
    rng = np.random.default_rng(seed)
    null = np.array([(rx * rng.permutation(ry)).sum() / d for _ in range(n)])
    return float(r), float((1 + (np.abs(null) >= abs(r) - 1e-12).sum()) / (n + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--targets", default="0.1,0.15,0.2")
    ap.add_argument("--rules", action="store_true", help="2단계: 멈춤 규칙 비교")
    ap.add_argument("--rule-target", type=float, default=0.2)
    ap.add_argument("--ks", default="2,4,8,16")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()

    E = R.load(a)
    F.load_extra(a, E)
    ids = sorted(E)
    fold_sets = [json.load(open(os.path.expanduser(x.strip())))["folds"] for x in a.oof.split(",") if x.strip()]
    ns = len(fold_sets)
    A = [i for i in ids if E[i]["grp"] == "A"]
    B = [i for i in ids if E[i]["grp"] == "B"]
    print(f"[데이터] {len(ids)}문항 (A {len(A)} / B {len(B)} / C {len(ids) - len(A) - len(B)}), fold 시드 {ns}개\n")
    save = {"n": len(ids)}

    rows = {i: pre_rows(E[i]) for i in ids}
    nchk = {i: len(rows[i]) for i in ids}
    targets = [float(x) for x in a.targets.split(",")]
    res = {t: [run_det(E, fs, t) for fs in fold_sets] for t in targets}

    # [0] 자체 점검
    if 0.2 in res:
        got = {k: sum(where(E[i], st[i][0]) == k for st in res[0.2] for i in st) / ns for k in DOC20}
        same = all(abs(got[k] - DOC20[k]) < 0.06 for k in DOC20)
        print("[0] 자체 점검 (목표 20%, 멈춘 곳별 문항 수)")
        print("    이번: " + " / ".join(f"{k} {v:.1f}" for k, v in got.items()))
        print("    문서: " + " / ".join(f"{k} {v:.1f}" for k, v in DOC20.items()))
        print("    → " + ("같음. 아래 결과를 믿어도 됨\n" if same else "다름! 아래를 해석하지 말고 먼저 이 줄을 공유할 것\n"))
        save["check"] = {"got": got, "same": same}

    def table(key, name, unit):
        order = sorted(A, key=lambda i: (key[i], i))
        groups = [("짧은" if name == "길이" else "적은", order[:len(A) // 3]),
                  ("중간", order[len(A) // 3: 2 * len(A) // 3]),
                  ("긴" if name == "길이" else "많은", order[2 * len(A) // 3:])]
        if B:
            groups.append(("(참고) B", B))
        out = {}
        for t in targets:
            print(f"  ── 목표 {t * 100:.0f}% ──")
            print(f"  {'묶음':<10}{'문항':>5}{name + ' 중앙값':>14}{'정착 전 멈춤':>12}{'망침':>8}{'한 번당 넘는 비율':>16}{'독립이면 예상':>12}")
            for lab, g in groups:
                early = lost = 0.0
                cross = tot = 0
                exp = 0.0
                for st in res[t]:
                    taus = {i: st[i][1] for i in g if i in st}
                    for i, tau in taus.items():
                        s = st[i][0]
                        bad = s is not None and (E[i]["grp"] != "A" or s[0] < E[i]["commit"])
                        early += bad
                        lost += bad and E[i]["base_ok"] and not F.stop_ok(E[i], s)
                        cross += int((rows[i] > tau).sum())
                        tot += len(rows[i])
                p = cross / tot if tot else 0.0
                exp = np.mean([1 - (1 - p) ** nchk[i] for i in g]) if g else 0.0
                n = len(g) * ns
                print(f"  {lab:<10}{len(g):>5}{np.median([key[i] for i in g]):>12.0f}{unit}"
                      f"{100 * early / n:>10.1f}%{lost / ns:>8.1f}{100 * p:>14.2f}%{100 * exp:>11.0f}%")
                out[f"{t}|{lab}"] = dict(n=len(g), median=float(np.median([key[i] for i in g])), early=early / n,
                                         lost=lost / ns, per_check=p, expected_if_independent=float(exp))
            y = [np.mean([st[i][0] is not None and st[i][0][0] < E[i]["commit"] for st in res[t]]) for i in A]
            r, pv = spearman_perm([key[i] for i in A], y)
            print(f"  A 문항에서 {name}와 '정착 전 멈춤'의 순위 상관 {r:+.2f} (순열 p = {pv:.3f})\n")
            out[f"{t}|spearman"] = dict(r=r, p=pv)
        return out

    print("=" * 86)
    print("[1] 풀이 길이로 3등분 (A 문항)")
    print("=" * 86)
    save["by_length"] = table({i: E[i]["L"] for i in ids}, "길이", "토큰")
    print("=" * 86)
    print("[2] 정착 전 확인 횟수로 3등분 (A 문항)")
    print("=" * 86)
    save["by_checks"] = table(nchk, "횟수", "번")
    print("  읽는 법")
    print("   · '정착 전 멈춤' = 그 묶음에서 정착 전에 멈춘 문항의 비율 (fold 시드 평균)")
    print("   · '한 번당 넘는 비율' = 정착 전 점수 하나가 τ 를 넘는 비율")
    print("   · '독립이면 예상' = 확인할 때마다 서로 상관없이 울린다고 가정하고 계산한 값\n")

    if a.rules:
        t = a.rule_target
        print("=" * 86)
        print(f"[3] 멈춤 규칙 비교 (탐지기만, 목표 절감 {t * 100:.0f}%, 규칙마다 τ 를 학습 폴드에서 다시 고름)")
        print("=" * 86)
        ks = [int(x) for x in a.ks.split(",")]
        rules = [("처음 넘으면 멈춤 (지금)", None)] + [(f"연속 {k}번 넘으면", (k, "min")) for k in ks] \
            + [(f"최근 {k}번 평균이 넘으면", (k, "mean")) for k in ks]
        print(f"  {'규칙':<22}{'정확도':>8}{'실제 절감':>9}{'망침':>7}{'정착 전 멈춤':>11}{'정착 후 멈춤':>11}{'시드별 망침':>16}")
        save["rules"] = {}
        for name, rule in rules:
            X = E if rule is None else with_rule(E, *rule)
            acc, sv, lost, pre, post = [], [], [], [], []
            for fs in fold_sets:
                st = run_det(X, fs, t)
                stops = [st[i][0] if i in st else None for i in ids]
                s, ok = R.evaluate([E[i] for i in ids], stops)
                acc.append(ok.mean())
                sv.append(s)
                lost.append(sum(E[i]["base_ok"] and not o for i, o in zip(ids, ok)))
                w = [where(E[i], x) for i, x in zip(ids, stops)]
                pre.append(w.count("A 정착 전"))
                post.append(w.count("A 정착 후"))
            print(f"  {name:<22}{100 * np.mean(acc):>7.1f}%{100 * np.mean(sv):>8.1f}%{np.mean(lost):>7.1f}"
                  f"{np.mean(pre):>11.1f}{np.mean(post):>11.1f}{'/'.join(str(int(x)) for x in lost):>16}")
            save["rules"][name] = dict(acc=float(np.mean(acc)), saving=float(np.mean(sv)), lost=[int(x) for x in lost],
                                       pre=float(np.mean(pre)), post=float(np.mean(post)))
        print("\n  읽는 법: 실제 절감이 비슷한 줄끼리만 '망침'을 비교한다. 절감이 줄어서 망침이 준 것은 개선이 아니다.")
        print("  주의: k 를 이 표를 보고 고르면 결과를 보고 고른 값이 된다. 한 k 만 좋으면 우연일 수 있다.\n")

    if a.save:
        json.dump(save, open(os.path.expanduser(a.save), "w"), ensure_ascii=False, indent=1)
        print(f"[저장] {a.save}")


if __name__ == "__main__":
    main()
