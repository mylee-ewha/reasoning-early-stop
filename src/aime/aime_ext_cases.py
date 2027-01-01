#!/usr/bin/env python3
"""aime_ext_cases.py — 확장 90문항에 v6 PCA256 점수를 입혀 기존 60문항과 합친 150문항 cases·fold 를 만든다 (CPU).

  1) 가중치 확인: 기존 60문항 중 hidden 이 있는 3문항에 이 가중치를 입힌 점수와 정착 판정이
     official_v6/cases.json 과 같은지 본다. 다르면 멈춘다 (= official_v6 에 쓴 가중치가 아님).
  2) 확장 문항: 저장된 hidden × v6 가중치 → pca_scores, 기록의 32k 채점 → baseline·pca_timing
  3) 합치기: official_v6 60문항(그대로) + 확장 90문항 → cases150.json
  4) fold: 5-fold, 연도별로 고르게(폴드당 연도마다 6문항), 시드별 파일 → oof150_seed<s>.json
     (aime_replay.py 의 --oof 형식: {"folds": [{"train_ids", "test_ids"}]})

가중치 파일은 두 형식을 받는다
  - 팀 v6 (quartile_paired 저장): w_std_0, mean, scale  — PCA 를 접어 넣음, 절편 없음
  - 고정 PCA (aime_l36_pca_replay 저장): pca_components, ridge_coef ...  — 1)에서 v6 와 같은지 확인됨

사용
  python /home/yejin/reasoning-early-stop/src/aime/aime_ext_cases.py --weights <w_v6_L36.npz 경로> --check-only
  python /home/yejin/reasoning-early-stop/src/aime/aime_ext_cases.py --weights <w_v6_L36.npz 경로>
  (생성이 덜 끝났을 때 중간 확인: --allow-partial)
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OLD_ROOT_DEFAULT = Path("/home2/yejin/aime_l36_transfer32k_001")
OLD_CASES = Path("/home2/yejin/aime_l36_pca_complete_003/official_v6/cases.json")
NEW_ROOT = Path("/home2/yejin/aime_ext32k_001")
OUT = Path("/home2/yejin/aime150")
PCA_TAU = 0.9668964923705242   # MATH fold 0 보정 (pca_complete_003/plan.json). 기록용 발화 시점에만 쓰임
CAP = "32768"


def require(cond, msg):
    if not cond:
        raise SystemExit(f"[멈춤] {msg}")


def load_scorer(path):
    z = np.load(path, allow_pickle=False)
    keys = set(z.files)
    if "w_std_0" in keys:
        w = z["w_std_0"].astype(np.float32)
        mean = (z["mean_0"] if "mean_0" in keys else z["mean"]).astype(np.float32)
        scale = (z["scale_0"] if "scale_0" in keys else z["scale"]).astype(np.float32)
        require(w.shape == mean.shape == scale.shape == (4096,), "v6 가중치 모양이 4096 이 아님")
        print(f"[가중치] 팀 v6 형식 (layer {z['layer'] if 'layer' in keys else '?'}, fold 0)")
        return lambda H: ((H.astype(np.float32) - mean) / scale) @ w
    if "pca_components" in keys:
        mu, sd = z["mean"].astype(np.float64), z["scale"].astype(np.float64)
        comp, pmu = z["pca_components"].astype(np.float64), z["pca_mean"].astype(np.float64)
        qmu, qsd = z["post_mean"].astype(np.float64), z["post_scale"].astype(np.float64)
        coef, b = z["ridge_coef"].astype(np.float64).ravel(), float(np.ravel(z["ridge_intercept"])[0])
        print("[가중치] 고정 PCA 형식 (aime_l36_pca_replay)")

        def f(H):
            P = ((H.astype(np.float64) - mu) / sd - pmu) @ comp.T
            return ((P - qmu) / qsd) @ coef + b
        return f
    raise SystemExit(f"[멈춤] 모르는 가중치 형식: {sorted(keys)}")


def timing(record, scores, tau=PCA_TAU):
    """기록의 32k 채점에서 정착(commit)은 그대로, 발화 시점만 v6 점수로 다시 잡는다."""
    ev = record["evaluation"][CAP]
    ct = dict(ev["commit_timing"])
    base = ev["policies"]["baseline"]
    think_len = base["reasoning_tokens"]
    cross = next((s["t"] for s in scores if s["t"] <= int(CAP) and s["score"] > tau), None)
    fire = next((p["t"] for p in record["probes"] if cross is not None and cross <= p["t"] < think_len), None)
    commit = ct["commit_t"]
    delay = fire - commit if fire is not None and commit is not None else None
    if commit is None:
        rel = "fired_without_observed_commit" if fire is not None else "no_observed_commit"
    elif fire is None:
        rel = "missed"
    else:
        rel = "at_commit" if delay == 0 else ("early" if delay < 0 else "late")
    return {"status": ct["status"], "commit_t": commit, "first_crossing_t": cross,
            "detector_fire_t": fire, "relation": rel, "delay_tokens": delay}


def build(record, root, scorer):
    H = np.load(root / record["hidden_file"])
    ts = [s["t"] for s in record["scores"]]
    require(len(ts) == len(H), f"{record['item_id']}: hidden 행 수 ≠ 점수 위치 수")
    pca = [{"t": t, "score": float(v)} for t, v in zip(ts, scorer(H))]
    base = record["evaluation"][CAP]["policies"]["baseline"]
    return {"item_id": record["item_id"], "year": record.get("year"), "source": "32k_ext",
            "baseline": base, "pca_scores": pca, "pca_timing": timing(record, pca)}


def check(scorer, official, old_root, n=3):
    done = 0
    for f in sorted((old_root / "results").glob("*.json")):
        d = json.loads(f.read_text())
        ref = official.get(d["item_id"])
        if not d.get("hidden_file") or ref is None:
            continue
        mine = build(d, old_root, scorer)
        r = {s["t"]: s["score"] for s in ref["pca_scores"]}
        m = {s["t"]: s["score"] for s in mine["pca_scores"]}
        common = sorted(set(r) & set(m))
        require(len(common) >= 0.9 * len(r), f"{d['item_id']}: 점수 위치가 거의 안 겹침 ({len(common)}/{len(r)})")
        diff = max(abs(r[t] - m[t]) for t in common)
        same = {k: (mine["baseline"][k], ref["baseline"].get(k)) for k in ("reasoning_tokens", "gt_correct")}
        same.update({k: (mine["pca_timing"][k], (ref.get("pca_timing") or {}).get(k)) for k in ("commit_t", "status")})
        bad = {k: v for k, v in same.items() if v[0] != v[1]}
        print(f"[확인] {d['item_id']}: 점수 위치 {len(common)}/{len(r)}, 최대 차이 {diff:.2e}"
              + (f", 다른 항목 {bad}" if bad else ", 베이스·정착 일치"))
        require(diff < 1e-3, "점수가 official_v6 와 다름 → 이 가중치는 official_v6 에 쓴 것이 아님")
        require(not bad, f"베이스·정착 필드가 official_v6 와 다름 (official 키: {sorted(ref)})")
        done += 1
        if done == n:
            break
    require(done == n, f"hidden 이 있는 기존 문항을 {n}개 못 찾음")
    print("[확인] 통과: 이 가중치로 만든 점수·정착 = official_v6\n")


def year_of(c):
    m = re.match(r"aime_(\d{4})_", c["item_id"])
    return c.get("year") or (int(m[1]) if m else None)


def folds(ids_by_year, seed, k=5):
    rng = random.Random(seed)
    bins = [[] for _ in range(k)]
    j = 0
    for y in sorted(ids_by_year):
        ids = sorted(ids_by_year[y])
        rng.shuffle(ids)
        for i in ids:
            bins[j % k].append(i)
            j += 1
    allids = sorted(i for b in bins for i in b)
    return [{"train_ids": [i for i in allids if i not in set(b)], "test_ids": sorted(b)} for b in bins]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--old-root", type=Path, default=OLD_ROOT_DEFAULT)
    ap.add_argument("--old-cases", type=Path, default=OLD_CASES)
    ap.add_argument("--new-root", type=Path, default=NEW_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fold-seeds", default="42,43,44")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--allow-partial", action="store_true", help="확장 문항이 90개 안 돼도 있는 만큼으로 만듦")
    a = ap.parse_args()

    scorer = load_scorer(a.weights)
    official_list = json.loads(a.old_cases.read_text())
    official = {c["item_id"]: c for c in official_list}
    require(len(official) == 60, f"official_v6 cases 가 60문항이 아님: {len(official)}")
    check(scorer, official, a.old_root)
    if a.check_only:
        return

    files = sorted((a.new_root / "results").glob("*.json"))
    require(files, f"확장 결과가 없음: {a.new_root / 'results'}")
    require(len(files) == 90 or a.allow_partial, f"확장 결과가 {len(files)}/90 개 → 다 끝난 뒤 실행 (중간 확인은 --allow-partial)")
    new = [build(json.loads(f.read_text()), a.new_root, scorer) for f in files]
    require(not (set(c["item_id"] for c in new) & set(official)), "기존 60문항과 ID 가 겹침")

    allc = official_list + new
    by_year = defaultdict(list)
    for c in allc:
        by_year[year_of(c)].append(c["item_id"])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cases150.json").write_text(json.dumps(allc, ensure_ascii=False))
    for s in [int(x) for x in a.fold_seeds.split(",")]:
        (a.out / f"oof150_seed{s}.json").write_text(json.dumps(
            {"seed": s, "k": 5, "stratify": "year", "n": len(allc), "folds": folds(by_year, s)}, indent=1))
    print(f"[저장] {a.out}/cases150.json ({len(allc)}문항), oof150_seed{{{a.fold_seeds}}}.json")

    print("\n연도별 문항·베이스 정답·정착 상태 (32k)")
    for y in sorted(by_year):
        cs = [c for c in allc if year_of(c) == y]
        st = Counter((c.get("pca_timing") or {}).get("status") for c in cs)
        ok = sum(bool(c["baseline"].get("gt_correct")) for c in cs)
        print(f"  {y}: {len(cs):3d}문항  베이스 정답 {ok:3d}  " + "  ".join(f"{k} {v}" for k, v in st.most_common()))


if __name__ == "__main__":
    main()