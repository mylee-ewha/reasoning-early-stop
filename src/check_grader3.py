#!/usr/bin/env python3
"""
eq_math3(probe 표기 착시 보정) 도입 전 점검 + C 그룹 부분 답이 probe 문구 탓인지.

(1) eq_math2 → eq_math3 로 판정이 바뀌는 쌍을 센다
      · probe 답 vs 최종 답 (commit 정의에 들어가는 쌍)
      · 최종 답 vs 정답 (정확도에 들어가는 쌍)
    바뀐 쌍을 최대 --show 개 찍는다. 전부 눈으로 "같은 답"이어야 한다.
(2) 과허용 점검 hit_null: 다른 문제의 정답으로 채점했을 때 맞다고 나오는 비율.
    eq_math3 에서 eq_math2 보다 늘면 과허용이다. 0 근처여야 한다.
(3) C 그룹(eq_math2 기준) 예제마다 probe 문구 4팔(A~D)의 마지막 probe 답과
    끝 절반 probe 중 최종 답과 같은 비율. A 만 부분 답이고 다른 팔은 전체 답이면
    probe 형식 효과다.

사용 (저장소 최상위, GPU 불필요):
  python -u src/check_grader3.py data/sig_para500.jsonl | tee results/groups/check_grader3.log
"""
import argparse, json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grade2  # noqa: E402

e2, e3 = grade2.eq_math2, grade2.eq_math3


def safe(f, a, b):
    if a is None or b is None:
        return False
    try:
        return bool(f(a, b))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--show", type=int, default=40)
    ap.add_argument("--null-reps", type=int, default=5)
    ap.add_argument("--groups", default="results/groups/subdivide_math500.json",
                    help="eq_math2 기준 group_subdivide 출력 (C 목록)")
    a = ap.parse_args()

    if not (grade2.selftest(False) and grade2.selftest3(True)):
        sys.exit("selftest 실패 — 채점기부터 고칠 것")

    rows = [json.loads(l) for l in open(a.jsonl) if l.strip()]

    # (1) 판정 변화
    flips = Counter(); shown = []
    n_pp = 0
    for r in rows:
        pred = r.get("pred")
        for p in r.get("probes", []):
            n_pp += 1
            o, n = safe(e2, p["ans"], pred), safe(e3, p["ans"], pred)
            if o != n:
                flips[f"probe-pred {o}→{n}"] += 1
                if len(shown) < a.show:
                    shown.append((r["ex_id"], "probe", p["ans"], pred))
        if pred is not None:
            o, n = safe(e2, pred, r["gold"]), safe(e3, pred, r["gold"])
            if o != n:
                flips[f"pred-gold {o}→{n}"] += 1
                shown.append((r["ex_id"], "pred", pred, r["gold"]))
    print(f"\n(1) 판정 변화 (probe-pred 쌍 {n_pp:,}개)")
    for k, v in sorted(flips.items()):
        print(f"  {k}: {v}")
    print("  바뀐 쌍 (전부 같은 답이어야 함):")
    for ex, kind, x, y in shown:
        print(f"    ex {ex:>3} {kind:5}  {x!r:<45} vs {y!r}")

    # (2) hit_null
    golds = [r["gold"] for r in rows]
    preds = [r.get("pred") for r in rows]
    rng = random.Random(0)
    h2 = h3 = tot = 0
    for _ in range(a.null_reps):
        idx = list(range(len(rows)))
        while True:
            rng.shuffle(idx)
            if all(i != j for i, j in enumerate(idx)):
                break
        for i, j in enumerate(idx):
            if preds[i] is None:
                continue
            tot += 1
            h2 += safe(e2, preds[i], golds[j])
            h3 += safe(e3, preds[i], golds[j])
    print(f"\n(2) hit_null (다른 문제 정답과 우연 일치, {tot:,}쌍)")
    print(f"  eq_math2 {h2} ({h2 / max(tot, 1):.3%})   eq_math3 {h3} ({h3 / max(tot, 1):.3%})"
          f"   → 늘어난 {h3 - h2}건이 과허용 후보")

    # (3) C 그룹 팔 비교
    if not os.path.exists(a.groups):
        print(f"\n(3) {a.groups} 없음 — group_subdivide 를 eq_math2 로 먼저 돌릴 것")
        return
    C = [x["ex_id"] for x in json.load(open(a.groups))["records"] if x["group"] == "C"]
    byid = {r["ex_id"]: r for r in rows}
    print(f"\n(3) C {len(C)}건 — 팔별 마지막 probe 답 / 끝 절반 probe 중 최종 답과 같은 비율 (eq_math3)")
    for ex in C:
        r = byid[ex]
        print(f"  ex {ex}  최종 {r['pred']!r}  정답 {r['gold']!r}")
        for arm, ps in sorted(r.get("probes_arms", {}).items()):
            if not ps:
                continue
            half = ps[len(ps) // 2:]
            m = sum(safe(e3, p["ans"], r["pred"]) for p in half)
            print(f"    {arm}: 마지막 {str(ps[-1]['ans'])[:45]!r:<48} 끝절반 일치 {m}/{len(half)}")


if __name__ == "__main__":
    main()