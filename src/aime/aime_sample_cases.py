#!/usr/bin/env python3
"""aime_sample_cases.py — sampling 체인(seed 0, 1, 2 …)에 팀 v6 detector 점수를 입혀 replay 용 cases 를 만든다 (CPU, 몇 분).

greedy 의 cases150.json 을 만든 aime_ext_cases.py 의 build() 를 그대로 쓴다.
  - 문항마다 sampling 체인의 hidden(L36)에 v6 가중치를 입혀 detector 점수를 만들고
  - 정착(commit) 정보는 sampling 결과 기록의 32k 채점에서 그대로 가져온다
fold 는 greedy 와 같은 oof150_seed{42,43,44}.json 을 그대로 쓰면 된다 (문항 ID 가 같음).

자체점검: 같은 가중치로 greedy 확장 문항 2개를 다시 만들어 cases150.json 의 점수와 같은지 확인
         → 다르면 cases150 을 만들 때와 다른 가중치를 준 것이므로 멈춤

출력: <out>/cases_sample_s{k}.json

사용 (--weights 는 cases150.json 을 만들 때 aime_ext_cases.py 에 준 것과 같은 파일)
  python /home/yejin/reasoning-early-stop/src/aime/aime_sample_cases.py --weights <w_v6_L36.npz 경로>
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from aime_ext_cases import build, load_scorer, require

GREEDY_EXT = Path("/home2/yejin/aime_ext32k_001")
CASES150 = Path("/home2/yejin/aime150/cases150.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--samples", default="/home2/yejin/aime_sample_s0,/home2/yejin/aime_sample_s1,/home2/yejin/aime_sample_s2",
                    help="seed 별 sampling 출력 폴더(results/, hidden/ 이 있는 곳), 쉼표로")
    ap.add_argument("--out", type=Path, default=Path("/home2/yejin/aime150"))
    a = ap.parse_args()

    scorer = load_scorer(a.weights)

    # 자체점검: greedy 확장 문항 2개
    ref = {c["item_id"]: c for c in json.loads(CASES150.read_text())}
    done = 0
    for f in sorted((GREEDY_EXT / "results").glob("*.json")):
        r = json.loads(f.read_text())
        if not r.get("hidden_file") or r["item_id"] not in ref:
            continue
        mine = build(r, GREEDY_EXT, scorer)
        rs = {s["t"]: s["score"] for s in ref[r["item_id"]]["pca_scores"]}
        diff = max(abs(rs[s["t"]] - s["score"]) for s in mine["pca_scores"] if s["t"] in rs)
        print(f"[확인] {r['item_id']}: cases150 점수와 최대 차이 {diff:.2e}")
        require(diff < 1e-4, "cases150 을 만들 때와 다른 가중치 → --weights 경로 확인")
        done += 1
        if done == 2:
            break
    require(done == 2, "점검할 greedy 확장 문항을 못 찾음")
    print("[확인] 통과: cases150 과 같은 가중치\n")

    for k, root in enumerate(Path(x.strip()) for x in a.samples.split(",") if x.strip()):
        files = sorted((root / "results").glob("*.json"))
        require(len(files) == 150, f"{root}: 결과가 {len(files)}/150")
        cases = []
        for f in files:
            r = json.loads(f.read_text())
            require(bool(r.get("hidden_file")) and (root / r["hidden_file"]).exists(), f"{r['item_id']}: hidden 없음")
            c = build(r, root, scorer)
            c["source"] = f"sample_s{k}"
            cases.append(c)
        out = a.out / f"cases_sample_s{k}.json"
        out.write_text(json.dumps(cases, ensure_ascii=False))
        st = Counter((c.get("pca_timing") or {}).get("status") for c in cases)
        ok = sum(bool(c["baseline"].get("gt_correct")) for c in cases)
        print(f"[저장] {out}  베이스 정답 {ok}/150  " + "  ".join(f"{s} {n}" for s, n in st.most_common()))


if __name__ == "__main__":
    main()