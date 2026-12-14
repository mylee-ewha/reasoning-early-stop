#!/usr/bin/env python3
"""
A/B/C 그룹 세분화 (MATH-500, arm A probe, grade2). GPU·h 덤프 불필요.

질문
  B (캡 절단): 답이 굳은 채로 캡까지 간 건가(B1), 계속 바뀌다 잘린 건가(B2)?
  C (완주, 마지막 probe 답 ≠ 최종 답):
      굳었다가 바뀐 건가, 계속 흔들린 건가? 바뀐 쪽이 정답이었나(자기 수정),
      굳었던 쪽이 정답이었나(과사고)?

정의 — 매직 임계 없이 A 의 commit 정의를 그대로 옮긴다
  기준 답 R : A·C 는 모델의 최종 답(pred), B 는 캡에서 강제로 닫은 답
              (= quartile_paired.evaluate 와 같은 ans_at(probes, think_len))
  꼬리 구간 : probe 답열의 끝에서부터 R 과 같은(grade2) 연속 구간.
              그 시작 t_c 가 commit 지점.
              C 는 R=pred 와 같은 꼬리가 정의상 없으므로, 대신 마지막 probe 답
              S 의 꼬리 구간을 본다("최종 답 직전까지 굳어 있던 답").
  B 의 절감 상한 : t_c 에서 멈추면 답이 캡 답과 같으므로 정확도 불변.
              Σ_B (think_len − t_c) / Σ_all think_len 이 B 에서 건질 수 있는 상한.
              B1/B2 를 임계로 가르지 않고, 이 상한과 꼬리 길이 분포를 그대로 낸다.
              (분포가 둘로 갈리면 그때 기준을 정한다)

격자 점검 (preferences: 측정 격자가 라벨 하한을 만들 수 있음)
  꼬리 길이(probe 개수) 히스토그램을 그룹별로 출력한다. 1(마지막 probe 하나)에
  쌓이면 "굳음"이 아니라 격자가 만든 가짜 commit 이다.

정합성 점검
  · 그룹 수가 labels_grade2.json 과 같은지 (A392 / B95 / C13)
  · A 만 commit 에서 멈춘 오라클 절감이 논문 값 42.9% 와 맞는지

사용 (저장소 최상위에서):
  python -u src/group_subdivide.py data/sig_para500.jsonl \
      --labels results/vnoise/labels_grade2.json \
      --out results/groups/subdivide_math500.json \
      | tee results/groups/subdivide_math500.log
"""
import argparse, json, os, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import commit_of, ans_at, _eq, GRADER  # noqa: E402


def eq(a, b):
    """None(파싱 실패)은 None 끼리만 같다고 본다."""
    if a is None or b is None:
        return a is None and b is None
    return bool(_eq(a, b))


def tail_run(probes, ref):
    """끝에서부터 ref 와 같은 연속 구간. (시작 인덱스, 길이). 길이 0 이면 없음."""
    j = len(probes)
    while j > 0 and eq(probes[j - 1]["ans"], ref):
        j -= 1
    return j, len(probes) - j


def n_classes_and_flips(probes):
    reps, cls = [], []
    for p in probes:
        for i, q in enumerate(reps):
            if eq(p["ans"], q):
                cls.append(i); break
        else:
            reps.append(p["ans"]); cls.append(len(reps) - 1)
    flips = sum(1 for a, b in zip(cls, cls[1:]) if a != b)
    return len(reps), flips


def hist_line(vals, bins):
    c = Counter(min(v, bins[-1]) for v in vals)
    return "  ".join(f"{b}{'+' if b == bins[-1] else ''}:{c.get(b, 0)}" for b in bins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--labels", default="results/vnoise/labels_grade2.json")
    ap.add_argument("--out", default="results/groups/subdivide_math500.json")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.jsonl) if l.strip()]
    rows = [r for r in rows if r.get("probes")]
    print(f"[채점] {GRADER}")
    if not GRADER.startswith("grade2"):
        sys.exit("grade2 가 아니면 A 가 C 로 샌다(21 vs 13). 서버 환경에서 실행할 것")

    co = commit_of(rows)
    tot = sum(r["think_len"] for r in rows)
    recs = []
    for r in rows:
        ps, L = r["probes"], r["think_len"]
        # 논문 정의: commit 이 있으면 절단 여부와 무관하게 A (절단+commit 3건 포함)
        if co[r["ex_id"]] is not None:
            g, ref = "A", r["pred"]
        elif not r["fin"]:
            g, ref = "B", ans_at(ps, L)
        else:
            g, ref = "C", ps[-1]["ans"]          # 마지막 probe 답 S
        j, run = tail_run(ps, ref)
        t_c = ps[j]["t"] if run > 0 else None
        nd, nf = n_classes_and_flips(ps)
        rec = dict(ex_id=r["ex_id"], group=g, think_len=L, n_probes=len(ps),
                   n_distinct=nd, n_flips=nf, tail_run=run, t_c=t_c,
                   tail_frac=(L - t_c) / L if t_c is not None else 0.0,
                   gap_last_probe=L - ps[-1]["t"],
                   gold_ok=None)
        if g == "A":
            assert t_c == co[r["ex_id"]], (r["ex_id"], t_c, co[r["ex_id"]])
            rec["final_ok"] = eq(r["pred"], r["gold"])
        elif g == "B":
            rec["cap_ok"] = eq(ref, r["gold"])
            rec["any_probe_gold"] = any(eq(p["ans"], r["gold"]) for p in ps)
        else:
            rec["S"], rec["pred"], rec["gold"] = ref, r["pred"], r["gold"]
            rec["S_ok"], rec["pred_ok"] = eq(ref, r["gold"]), eq(r["pred"], r["gold"])
        recs.append(rec)

    by = {g: [x for x in recs if x["group"] == g] for g in "ABC"}
    print(f"\n그룹 수  A {len(by['A'])} / B {len(by['B'])} / C {len(by['C'])}"
          f"  (기대 392 / 95 / 13)")

    # 라벨 파일과 대조
    if os.path.exists(args.labels):
        lab = json.load(open(args.labels))
        bad = []
        for x in recs:
            l = lab.get(str(x["ex_id"]))
            if l is None:
                continue
            lg = "A" if l["commit"] is not None else ("B" if not l["fin"] else "C")
            if lg != x["group"] or (lg == "A" and l["commit"] != x["t_c"]):
                bad.append((x["ex_id"], lg, x["group"], l["commit"], x["t_c"]))
        print(f"labels_grade2.json 대조: 불일치 {len(bad)}건" +
              (f" — 앞 5건 {bad[:5]}" if bad else ""))

    # 오라클 정합성
    saveA = sum(x["think_len"] - x["t_c"] for x in by["A"])
    saveB = sum(x["think_len"] - x["t_c"] for x in by["B"] if x["t_c"] is not None)
    print(f"\n오라클 절감 (분모 = 전체 think 토큰 {tot:,})")
    print(f"  A 만 commit 에서 정지   {saveA / tot:6.1%}   (논문 42.9% 와 맞아야 함)")
    print(f"  + B 를 꼬리 시작에서 정지 {(saveA + saveB) / tot:6.1%}   "
          f"(B 기여 {saveB / tot:+.1%}p, 정확도 불변)")
    tokB = sum(x["think_len"] for x in by["B"])
    print(f"  B 가 쓰는 토큰 {tokB / tot:.1%}, 그중 꼬리 구간 {saveB / max(tokB, 1):.1%}")

    # 꼬리 길이 분포 (격자 점검)
    bins = list(range(1, 11))
    print("\n꼬리 길이(probe 개수) 히스토그램 — 1 에 쌓이면 격자 착시")
    for g in "ABC":
        print(f"  {g}: {hist_line([x['tail_run'] for x in by[g]], bins)}")
    print("\n꼬리 토큰 비율 (think_len − t_c)/think_len — 분포가 둘로 갈리는지")
    qs = [0, 10, 25, 50, 75, 90, 100]
    for g in "AB":
        v = np.array([x["tail_frac"] for x in by[g]])
        print(f"  {g}: " + "  ".join(f"p{q}={np.percentile(v, q):.2f}" for q in qs))
    vb = np.array([x["tail_frac"] for x in by["B"]])
    h, e = np.histogram(vb, bins=10, range=(0, 1))
    print("  B 10구간: " + " ".join(f"{e[i]:.1f}-{e[i+1]:.1f}:{h[i]}" for i in range(10)))
    print(f"  (참고) 마지막 probe 와 캡 사이 간격 B 중앙 "
          f"{np.median([x['gap_last_probe'] for x in by['B']]):.0f} 토큰")

    # B 서술
    print("\nB 정답 여부")
    nb = len(by["B"])
    cap_ok = sum(x["cap_ok"] for x in by["B"])
    rescue = sum(1 for x in by["B"] if not x["cap_ok"] and x["any_probe_gold"])
    print(f"  캡 답 정답 {cap_ok}/{nb} ({cap_ok / max(nb, 1):.1%})"
          f"  · 캡 답은 틀렸지만 중간 probe 에 정답이 있던 것 {rescue}")

    # C 는 13건이라 전부 찍는다
    print("\nC 전수 (S = 마지막 probe 답, 꼬리 = S 가 이어진 probe 수)")
    print(f"  {'ex':>4} {'think':>6} {'probes':>6} {'distinct':>8} {'flips':>5} "
          f"{'tail':>4} {'tail_frac':>9}  S_ok pred_ok  유형")
    quad = Counter()
    for x in sorted(by["C"], key=lambda x: -x["tail_run"]):
        if x["S_ok"] and not x["pred_ok"]:
            k = "굳은 답이 정답 → 끝에 망침(과사고)"
        elif x["pred_ok"] and not x["S_ok"]:
            k = "바뀐 최종 답이 정답 → 자기 수정"
        elif x["S_ok"] and x["pred_ok"]:
            k = "둘 다 정답(채점기 비이행성 점검)"
        else:
            k = "둘 다 오답"
        quad[k] += 1
        print(f"  {x['ex_id']:>4} {x['think_len']:>6} {x['n_probes']:>6} {x['n_distinct']:>8} "
              f"{x['n_flips']:>5} {x['tail_run']:>4} {x['tail_frac']:>9.2f}  "
              f"{str(x['S_ok']):>4} {str(x['pred_ok']):>7}  {k}")
    print("  " + " / ".join(f"{k}: {v}" for k, v in quad.items()))
    print("  굳었다가 바뀜 vs 계속 흔들림은 tail·distinct·flips 를 보고 판단 "
          "(13건이라 임계로 자르지 않음)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(dict(grader=GRADER, total_think_tokens=tot,
                   oracle_save_A=saveA / tot, oracle_save_AB=(saveA + saveB) / tot,
                   records=recs), open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"\n저장: {args.out}")


if __name__ == "__main__":
    main()