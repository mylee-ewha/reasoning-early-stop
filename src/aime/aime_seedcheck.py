#!/usr/bin/env python3
"""aime_seedcheck.py — greedy 생성에서 seed 를 바꿔도 체인이 같은지 확인한다 (GPU, 20분 안팎).

몇 문항을 seed 0·1·2 로 다시 생성(--cap 토큰까지)해서, 이미 저장된 32k 결과와 비교한다.
  - 생성 함수는 본 실험과 같은 collect_prefix (greedy = 매 토큰 argmax, probe·롤백 포함)
  - 매 실행 전 random / numpy / torch / CUDA seed 를 모두 그 seed 로 고정
  - 비교 규칙은 aime_l36_transfer.py 가 16k → 32k 재현을 검사한 규칙과 같다:
      저장된 토큰의 앞부분 = 새 토큰,  저장된 probe·점수 중 새 길이 이내 = 새 probe·점수
  → 세 seed 모두 "일치"면: seed 를 바꿔도 체인이 안 바뀌고, 본 실험과 따로 돌려도 똑같이 재현된다.

사용 (cot-quant 환경, 빈 GPU 하나)
  CUDA_VISIBLE_DEVICES=4 nohup python -u /home/yejin/reasoning-early-stop/src/aime/aime_seedcheck.py \\
      > /home2/yejin/aime150/seedcheck.log 2>&1 &
"""
import argparse
import json
import random
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np

SRC = Path("/home/yejin/reasoning-early-stop/src")
EVAL_ROOT = Path("/home/yejin/early_stopping")
RESULTS = Path("/home2/yejin/aime_ext32k_001/results")
ITEMS = "aime_2026_P01,aime_2023_II_01,aime_2022_II_01"   # 짧게 끝나는 문항: 4k 안에서 자연 종료까지 비교됨


def first_diff(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), None if len(a) == len(b) else n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--items", default=ITEMS)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cap", type=int, default=4096)
    ap.add_argument("--out", type=Path, default=Path("/home2/yejin/aime150/seedcheck.json"))
    a = ap.parse_args()

    sys.path.insert(0, str(EVAL_ROOT))
    sys.path.insert(0, str(SRC))
    legacy = import_module("diagnostics.aime_l36_eval")
    team = import_module("run_commit_math")
    require = legacy.require
    legacy.selfcheck(team)

    calibration = json.loads(legacy.MATH_CALIBRATION.read_text(encoding="utf-8"))
    weights = Path(calibration["weights_archive"])
    with np.load(weights, allow_pickle=False) as z:
        readout = tuple(z[f"{k}_0"] for k in ("w_std", "mean", "scale"))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "CUDA_VISIBLE_DEVICES 로 GPU 하나만 보이게 하세요")
    tok = AutoTokenizer.from_pretrained(legacy.MODEL, local_files_only=True)
    suffix = tok(team.PROBE_ARMS["A"], add_special_tokens=False).input_ids
    end_id = tok.convert_tokens_to_ids("</think>")
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
               tok.convert_tokens_to_ids("<|endoftext|>")}
    model = AutoModelForCausalLM.from_pretrained(
        legacy.MODEL, local_files_only=True, dtype=torch.bfloat16,
        device_map="cuda:0", attn_implementation="sdpa").eval()

    seeds = [int(s) for s in a.seeds.split(",")]
    rows, all_ok = [], True
    print(f"[시작] 문항 {a.items} × seed {seeds}, 최대 {a.cap}토큰", flush=True)
    for uid in a.items.split(","):
        stored = json.loads((a.results / f"{uid}.json").read_text())
        chains = {}
        for s in seeds:
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
            torch.cuda.manual_seed_all(s)
            t0 = time.perf_counter()
            with torch.inference_mode():
                rec = legacy.collect_prefix(torch, model, tok, team, stored["prompt_ids"], a.cap, suffix,
                                            eos_ids, end_id, readout)
            n = len(rec["generated_ids"])
            tok_ok = stored["generated_ids"][:n] == rec["generated_ids"]
            pr_ok = [p for p in stored["probes"] if p["t"] <= n] == [p for p in rec["probes"] if p["t"] <= n]
            sc_ok = [x for x in stored["scores"] if x["t"] <= n] == [x for x in rec["scores"] if x["t"] <= n]
            ok = tok_ok and pr_ok and sc_ok
            all_ok &= ok
            chains[s] = rec["generated_ids"]
            d = None if tok_ok else first_diff(stored["generated_ids"][:n], rec["generated_ids"])
            rows.append({"item_id": uid, "seed": s, "tokens": n, "ended": rec["think_end"] is not None,
                         "tokens_match": tok_ok, "probes_match": pr_ok, "scores_match": sc_ok,
                         "first_token_diff": d, "seconds": round(time.perf_counter() - t0, 1)})
            print(f"  {uid} seed {s}: {n}토큰{' (자연 종료)' if rec['think_end'] is not None else ''}  "
                  f"저장본과 토큰 {'일치' if tok_ok else f'다름(위치 {d})'} · probe {'일치' if pr_ok else '다름'}"
                  f" · 점수 {'일치' if sc_ok else '다름'}  {rows[-1]['seconds']:.0f}초", flush=True)
        same = all(chains[s] == chains[seeds[0]] for s in seeds)
        print(f"  → {uid}: seed {len(seeds)}개 체인 서로 {'모두 같음' if same else '다름'}\n", flush=True)
        all_ok &= same

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"cap": a.cap, "seeds": seeds, "all_match": all_ok, "rows": rows}, indent=1))
    print(("[결론] 모든 seed·문항에서 저장된 체인과 토큰·probe·점수까지 완전히 같음 "
           "→ greedy 에서는 seed 가 체인을 바꾸지 않음") if all_ok else
          "[결론] 다른 곳이 있음 → 위 '다름' 줄과 위치를 확인", flush=True)
    print(f"[저장] {a.out}")


if __name__ == "__main__":
    main()