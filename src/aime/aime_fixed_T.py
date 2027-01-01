#!/usr/bin/env python3
"""aime_fixed_T.py — "같은 길이에서 자르기"(fixed T)가 실제로 몇 토큰에서 잘랐는지 출력 (CPU, 1분 안팎).
 
  T 고르는 방법은 aime_replay.py 와 같다: 학습 폴드에서 128토큰 간격 후보 중 목표 절감률에 가장 가까운 것.
  정답은 쓰지 않는다. aime_replay.py, aime_followup.py 와 같은 폴더(src)에 두고 실행.
 
  python /home/yejin/reasoning-early-stop/src/aime/aime_fixed_T.py \\
     --cases /home2/yejin/aime150/cases150.json \\
     --oof /home2/yejin/aime150/oof150_seed42.json,/home2/yejin/aime150/oof150_seed43.json,/home2/yejin/aime150/oof150_seed44.json \\
     --results /home2/yejin/aime_l36_transfer32k_001/results,/home2/yejin/aime_ext32k_001/results
"""
import argparse
import json
import os
 
import numpy as np
 
import aime_followup as F
import aime_replay as R
 
# 12/16 문서 6-1절: 목표별 (실제 절감 %, 잃은 문항)
DOC = {0.1: (10.2, 4.0), 0.15: (15.2, 4.3), 0.2: (20.1, 6.7)}
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
 
    E = R.load(a)
    F.load_extra(a, E)
    ids = sorted(E)
    sets = [json.load(open(os.path.expanduser(x.strip())))["folds"] for x in a.oof.split(",") if x.strip()]
    grp = {g: sum(E[i]["grp"] == g for i in ids) for g in "ABC"}
    print(f"[데이터] {len(ids)}문항 (A {grp['A']} / B {grp['B']} / C {grp['C']}), fold 시드 {len(sets)}개")
    print(f"[풀이 길이] 평균 {np.mean([E[i]['L'] for i in ids]):,.0f}토큰, 중앙값 {np.median([E[i]['L'] for i in ids]):,.0f}토큰\n")
 
    for tgt, (dsv, dlost) in DOC.items():
        Ts, svs, losts = [], [], []
        cut = {g: 0 for g in "ABC"}
        for folds in sets:
            stops, seed_T = {}, []
            for f in folds:
                tr = [E[i] for i in f["train_ids"] if i in E]
                mx = max(e["L"] for e in tr)
                T = R.pick(tr, tgt, list(range(128, mx + 128, 128)), lambda Es, c: [R.fix_stop(e, c) for e in Es])
                seed_T.append(T)
                for i in f["test_ids"]:
                    if i in E:
                        stops[i] = R.fix_stop(E[i], T)
            Ts.append(seed_T)
            sv, ok = R.evaluate([E[i] for i in ids], [stops.get(i) for i in ids])
            svs.append(100 * sv)
            losts.append(sum(E[i]["base_ok"] and not o for i, o in zip(ids, ok)))
            for i in ids:
                cut[E[i]["grp"]] += stops.get(i) is not None
        flat = [t for s in Ts for t in s]
        n = len(sets)
        same = abs(np.mean(svs) - dsv) < 0.06 and abs(np.mean(losts) - dlost) < 0.06
        print(f"── 목표 절감 {tgt * 100:.0f}% ──")
        print(f"  자른 길이 T: 중앙값 {np.median(flat):,.0f}토큰 (가장 짧은 fold {min(flat):,} ~ 가장 긴 fold {max(flat):,})")
        for k, s in enumerate(Ts):
            print(f"    fold 시드 {k + 1}: " + ", ".join(f"{t:,}" for t in s))
        print(f"  실제로 잘린 문항: A {cut['A'] / n:.1f} / B {cut['B'] / n:.1f} / C {cut['C'] / n:.1f}")
        print(f"  실제 절감 {np.mean(svs):.1f}%, 잃은 문항 {np.mean(losts):.1f}"
              f"   [문서: {dsv}%, {dlost}] → " + ("같음" if same else "다름! 이 숫자는 쓰지 말고 먼저 공유할 것") + "\n")
 
 
if __name__ == "__main__":
    main()
 #!/usr/bin/env python3
"""aime_fixed_T.py — "같은 길이에서 자르기"(fixed T)가 실제로 몇 토큰에서 잘랐는지 출력 (CPU, 1분 안팎).
 
  T 고르는 방법은 aime_replay.py 와 같다: 학습 폴드에서 128토큰 간격 후보 중 목표 절감률에 가장 가까운 것.
  정답은 쓰지 않는다. aime_replay.py, aime_followup.py 와 같은 폴더(src)에 두고 실행.
 
  python /home/yejin/reasoning-early-stop/src/aime/aime_fixed_T.py \\
     --cases /home2/yejin/aime150/cases150.json \\
     --oof /home2/yejin/aime150/oof150_seed42.json,/home2/yejin/aime150/oof150_seed43.json,/home2/yejin/aime150/oof150_seed44.json \\
     --results /home2/yejin/aime_l36_transfer32k_001/results,/home2/yejin/aime_ext32k_001/results
"""
import argparse
import json
import os
 
import numpy as np
 
import aime_followup as F
import aime_replay as R
 
# 12/16 문서 6-1절: 목표별 (실제 절감 %, 잃은 문항)
DOC = {0.1: (10.2, 4.0), 0.15: (15.2, 4.3), 0.2: (20.1, 6.7)}
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
 
    E = R.load(a)
    F.load_extra(a, E)
    ids = sorted(E)
    sets = [json.load(open(os.path.expanduser(x.strip())))["folds"] for x in a.oof.split(",") if x.strip()]
    grp = {g: sum(E[i]["grp"] == g for i in ids) for g in "ABC"}
    print(f"[데이터] {len(ids)}문항 (A {grp['A']} / B {grp['B']} / C {grp['C']}), fold 시드 {len(sets)}개")
    print(f"[풀이 길이] 평균 {np.mean([E[i]['L'] for i in ids]):,.0f}토큰, 중앙값 {np.median([E[i]['L'] for i in ids]):,.0f}토큰\n")
 
    for tgt, (dsv, dlost) in DOC.items():
        Ts, svs, losts = [], [], []
        cut = {g: 0 for g in "ABC"}
        for folds in sets:
            stops, seed_T = {}, []
            for f in folds:
                tr = [E[i] for i in f["train_ids"] if i in E]
                mx = max(e["L"] for e in tr)
                T = R.pick(tr, tgt, list(range(128, mx + 128, 128)), lambda Es, c: [R.fix_stop(e, c) for e in Es])
                seed_T.append(T)
                for i in f["test_ids"]:
                    if i in E:
                        stops[i] = R.fix_stop(E[i], T)
            Ts.append(seed_T)
            sv, ok = R.evaluate([E[i] for i in ids], [stops.get(i) for i in ids])
            svs.append(100 * sv)
            losts.append(sum(E[i]["base_ok"] and not o for i, o in zip(ids, ok)))
            for i in ids:
                cut[E[i]["grp"]] += stops.get(i) is not None
        flat = [t for s in Ts for t in s]
        n = len(sets)
        same = abs(np.mean(svs) - dsv) < 0.06 and abs(np.mean(losts) - dlost) < 0.06
        print(f"── 목표 절감 {tgt * 100:.0f}% ──")
        print(f"  자른 길이 T: 중앙값 {np.median(flat):,.0f}토큰 (가장 짧은 fold {min(flat):,} ~ 가장 긴 fold {max(flat):,})")
        for k, s in enumerate(Ts):
            print(f"    fold 시드 {k + 1}: " + ", ".join(f"{t:,}" for t in s))
        print(f"  실제로 잘린 문항: A {cut['A'] / n:.1f} / B {cut['B'] / n:.1f} / C {cut['C'] / n:.1f}")
        print(f"  실제 절감 {np.mean(svs):.1f}%, 잃은 문항 {np.mean(losts):.1f}"
              f"   [문서: {dsv}%, {dlost}] → " + ("같음" if same else "다름! 이 숫자는 쓰지 말고 먼저 공유할 것") + "\n")
 
 
if __name__ == "__main__":
    main()
 