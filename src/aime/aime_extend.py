#!/usr/bin/env python3
"""aime_extend.py — AIME 확장 문항(2022·2023·2026, 90개)을 기존 60문항과 똑같은 방식으로 32k 생성한다 (GPU).

기존 aime_l36_transfer.py 는 2024·2025 60문항에 묶여 있어서(문항 수·16k 기록·GPU 4번·원본 해시 검사)
생성·채점 함수는 그대로 가져다 쓰고 입력·출력 경로만 바꿨다.
  - 생성·probe·hidden 저장 : early_stopping/diagnostics/aime_l36_eval.py 의 collect_prefix
                             (greedy, Arm A, 문단 300~1200자 + 32토큰 격자, probe 40토큰)
  - 상한별 채점·정착 판정   : 같은 파일의 summarize_cap + aime_l36_transfer.commit_timing
  - 기록 속 "scores"       : 기존 60문항과 같은 raw L36 가중치(MATH 보정 파일에 적힌 것), τ·T 도 같은 값
  - v6 PCA256 점수         : 여기서 만들지 않는다. hidden 을 저장해 두고 aime_ext_cases.py 가 CPU 로 계산
                             (official_v6 도 저장된 hidden 에 v6 가중치를 입혀 만든 것과 같은 방식)

출력 (--out, 기본 /home2/yejin/aime_ext32k_001)
  results/<id>.json  기존 transfer32k 결과와 같은 키 + year, measurement_source="32k_ext"
  hidden/<id>.npy    L36 hidden (float16, scores 와 같은 순서)

중단돼도 같은 명령을 다시 실행하면 끝난 문항은 건너뛰고 이어서 한다.

사용 (GPU 여러 장이면 --shard 0..N-1 로 나눠서 각각 실행)
  CUDA_VISIBLE_DEVICES=5 nohup python -u /home/yejin/reasoning-early-stop/src/aime/aime_extend.py \\
      --shard 0 --num-shards 2 > /home2/yejin/aime_ext32k_001/shard0.log 2>&1 &
  시험: --limit 1 을 붙이면 조각의 첫 문항만
"""
import argparse
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np

SRC = Path("/home/yejin/reasoning-early-stop/src")
EVAL_ROOT = Path("/home/yejin/early_stopping")
ITEMS = Path("/home/yejin/project_gen_ai/manifests/aime/ext_2022_2023_2026.json")
OUT = Path("/home2/yejin/aime_ext32k_001")
CAPS = (32768, 16384, 8192)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=ITEMS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="이 조각에서 앞 n 문항만 (0 = 전부, 시험용)")
    a = ap.parse_args()

    sys.path.insert(0, str(EVAL_ROOT))
    sys.path.insert(0, str(SRC))
    legacy = import_module("diagnostics.aime_l36_eval")
    team = import_module("run_commit_math")
    transfer = import_module("aime_l36_transfer")
    require = legacy.require
    legacy.selfcheck(team)

    # 기존 60문항 생성 때와 같은 raw L36 가중치·τ·T (load_inputs 의 해당 부분만 옮김)
    calibration = json.loads(legacy.MATH_CALIBRATION.read_text(encoding="utf-8"))
    weights = Path(calibration["weights_archive"])
    require(legacy.sha_file(weights) == calibration["source_sha256"][str(weights)],
            "L36 가중치가 보정 파일과 다름")
    with np.load(weights, allow_pickle=False) as z:
        require(z["layer"].item() == 36, "L36 가중치가 아님")
        readout = tuple(z[f"{k}_0"] for k in ("w_std", "mean", "scale"))
    tau, fixed_t = calibration["tau"], calibration["fixed_t"]

    items = json.loads(a.items.read_text(encoding="utf-8"))["items"]
    require(len(items) == 90 and len({i["id"] for i in items}) == 90, "확장 문항 목록이 90개가 아님")
    require(0 <= a.shard < a.num_shards, "--shard 는 0 ~ num-shards-1")
    mine = items[a.shard::a.num_shards]
    if a.limit:
        mine = mine[:a.limit]

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "CUDA_VISIBLE_DEVICES 로 GPU 하나만 보이게 하세요")

    tok = AutoTokenizer.from_pretrained(legacy.MODEL, local_files_only=True)
    suffix = tok(team.PROBE_ARMS["A"], add_special_tokens=False).input_ids
    require(len(suffix) == 9, "Arm A 토큰 수가 기존(9)과 다름")
    end_id = tok.convert_tokens_to_ids("</think>")
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
               tok.convert_tokens_to_ids("<|endoftext|>")}
    require(all(isinstance(i, int) for i in eos_ids | {end_id}), "특수 토큰 ID 없음")
    prompts = {it["id"]: list(team.build_prompt(tok, it)) for it in mine}
    limit = json.loads((legacy.MODEL / "config.json").read_text())["max_position_embeddings"]
    need = max(map(len, prompts.values())) + CAPS[0] + len(suffix) + legacy.PROBE_TOKENS
    require(need <= limit, f"문맥 길이 초과: {need} > {limit}")

    (a.out / "results").mkdir(parents=True, exist_ok=True)
    (a.out / "hidden").mkdir(exist_ok=True)
    plan = {"items": str(a.items), "n_items": len(items), "caps": list(CAPS), "decoding": "greedy",
            "model": str(legacy.MODEL), "arm_a_token_ids": suffix,
            "raw_weights": str(weights), "tau": tau, "fixed_t": fixed_t, "readout_fold": 0,
            "para_min_chars": legacy.PARA_MIN, "para_max_chars": legacy.PARA_MAX,
            "signal_every": legacy.SIG_EVERY, "probe_tokens": legacy.PROBE_TOKENS,
            "hidden_storage": "float16 [score checkpoint, 4096]; row positions from record scores"}
    pf = a.out / "plan.json"
    if not pf.exists():  # 조각 여러 개가 동시에 시작해도 안전하게 (조각별 임시 파일 → 원자적 교체)
        tmp = a.out / f"plan.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(plan, ensure_ascii=False, indent=2))
        os.replace(tmp, pf)
    require(json.loads(pf.read_text()) == plan, "기존 plan.json 과 설정이 다름 → 다른 --out 을 쓰세요")

    model = None
    print(f"[시작] 조각 {a.shard}/{a.num_shards}: {len(mine)}문항, 문맥 최대 {need}", flush=True)
    for k, it in enumerate(mine, 1):
        uid = it["id"]
        path = a.out / "results" / f"{uid}.json"
        if path.is_file():
            print(f"[건너뜀] {k}/{len(mine)} {uid} (이미 있음)", flush=True)
            continue
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(
                legacy.MODEL, local_files_only=True, dtype=torch.bfloat16,
                device_map="cuda:0", attn_implementation="sdpa").eval()
        t0 = time.perf_counter()
        with torch.inference_mode():
            rec = legacy.collect_prefix(torch, model, tok, team, prompts[uid], CAPS[0], suffix,
                                        eos_ids, end_id, readout, retain_hidden=True)
        rows = transfer.save_hidden(np, a.out / "hidden" / f"{uid}.npy", rec.pop("hidden"), require)
        require(rows == len(rec["scores"]), "hidden 행 수와 점수 위치 수가 다름")
        rec.update(measurement_source="32k_ext", hidden_file=f"hidden/{uid}.npy", hidden_rows=rows,
                   wall_seconds=time.perf_counter() - t0, item_id=uid, gold=it["answer"],
                   prompt_ids=prompts[uid], year=it["year"])
        rec["evaluation"] = {}
        for cap in CAPS:
            ev = legacy.summarize_cap(tok, team, rec, cap, tau, fixed_t, end_id, eos_ids)
            ev["commit_timing"] = transfer.commit_timing(ev, rec["probes"])
            rec["evaluation"][str(cap)] = ev
        legacy.write_json(path, rec)
        ev = rec["evaluation"][str(CAPS[0])]
        print(f"[완료] {k}/{len(mine)} {uid}  토큰 {len(rec['generated_ids'])}  probe {len(rec['probes'])}"
              f"  베이스 정답 {ev['policies']['baseline']['gt_correct']}  정착 {ev['commit_timing']['status']}"
              f"  {rec['wall_seconds'] / 60:.1f}분", flush=True)
    print("[끝] 이 조각 완료", flush=True)


if __name__ == "__main__":
    main()