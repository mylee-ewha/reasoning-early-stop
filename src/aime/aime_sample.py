#!/usr/bin/env python3
"""aime_sample.py — AIME 150문항을 sampling 디코딩으로 seed 별 체인을 생성한다 (GPU).

greedy 본 실험(aime_extend.py / aime_l36_transfer.py)과 다른 점은 "풀이 토큰을 고르는 방식" 하나뿐이다.
  - 풀이 토큰: Qwen3 thinking 권장값 temperature 0.6, top-k 20, top-p 0.95 (min-p 0) 으로 sampling
  - 난수: 문항마다 (seed, 문항 ID) 로 정한 CUDA Generator → 조각을 어떻게 나눠도 같은 seed 면 같은 체인
  - probe 답(Arm A 강제 답 40토큰): greedy 그대로 → "지금 멈추면 뭐라고 답하나"를 재는 측정은 결정적으로 유지
  - 프롬프트: 저장된 greedy 결과의 prompt_ids 를 그대로 사용 (문항·프롬프트 동일 보장)
  - 문단/32토큰 격자, hidden 저장, 상한별 채점·정착 판정: 본 실험과 같은 함수·같은 값

시작할 때 자체점검: 이 파일에 옮겨 쓴 생성 루프를 greedy 로 돌려 저장된 체인 앞 1024토큰과 완전히 같은지 확인
  (같아야 "sampling 말고는 본 실험과 똑같다"가 보장됨. 40초 정도)

출력 (--out, 기본 /home2/yejin/aime_sample_s<seed>)
  results/<id>.json  본 실험과 같은 키 + seed, decoding, year
  hidden/<id>.npy

사용 (seed 하나를 GPU 3장에 나눠서, 한 줄씩 30초 간격)
  CUDA_VISIBLE_DEVICES=4 nohup python -u /home/yejin/reasoning-early-stop/src/aime/aime_sample.py --seed 0 \\
      --shard 0 --num-shards 3 > /home2/yejin/aime_sample_s0.shard0.log 2>&1 &
"""
import argparse
import json
import os
import re
import sys
import time
import zlib
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np

SRC = Path("/home/yejin/reasoning-early-stop/src")
EVAL_ROOT = Path("/home/yejin/early_stopping")
GREEDY_RESULTS = (Path("/home2/yejin/aime_l36_transfer32k_001/results"),
                  Path("/home2/yejin/aime_ext32k_001/results"))
ARCHIVE_PLAN = EVAL_ROOT / "outputs/aime_l36_sweep_001/plan.json"
CAPS = (32768, 16384, 8192)
TEMPERATURE, TOP_K, TOP_P = 0.6, 20, 0.95


def collect(torch, legacy, model, tokenizer, team, prompt, cap, suffix, eos_ids, end_id, readout, pick):
    """diagnostics.aime_l36_eval.collect_prefix 를 그대로 옮기고, 풀이 토큰 고르는 한 줄만 pick() 으로 바꾼 것."""
    require = legacy.require
    cache = team.DynamicCache()
    stats = Counter()

    def step(ids, hidden=False, probe=False):
        position = cache.get_seq_length()
        positions = torch.arange(position, position + len(ids), device="cuda")
        stats["probe_input" if probe else "main_input"] += len(ids)
        return model(input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache,
                     use_cache=True, position_ids=positions[None], cache_position=positions,
                     output_attentions=False, output_hidden_states=hidden)

    def probe_answer(t):
        prior = cache.get_seq_length()
        before = stats["probe_input"]
        out = step(suffix, probe=True)
        answer_ids, text = [], ""
        stop = "probe_budget"
        for _ in range(legacy.PROBE_TOKENS):
            token = int(out.logits[0, -1].argmax())          # probe 답은 greedy 유지
            if token in eos_ids or token == end_id:
                stop = "probe_special_stop"
                break
            answer_ids.append(token)
            text = tokenizer.decode(answer_ids, skip_special_tokens=True)
            if team.close_brace(text) is not None:
                stop = "boxed_close"
                break
            out = step([token], probe=True)
        answer = team.close_brace(text)
        raw = (text if answer is None else answer).strip()
        team.rollback(cache, prior)
        require(cache.get_seq_length() == prior, "Cache length changed after probe")
        return {"t": t, "answer": raw, "token_ids": answer_ids,
                "termination": stop, "processed_tokens": stats["probe_input"] - before,
                "parsed": legacy.numeric_answer(raw, stop)}

    out = step(prompt)
    ids, probes, positions, vectors = [], [], [], []
    think_end = None
    chars, previous = 0, ""
    for t in range(1, cap + 1):
        token = pick(out.logits[0, -1])                       # ← 본 실험과 다른 유일한 줄
        ids.append(token)
        if think_end is None and token == end_id:
            think_end = t - 1
        if token in eos_ids:
            break
        at_paragraph = grid = eligible_probe = False
        if think_end is None:
            piece = team.tokstr(tokenizer, token)
            chars += len(piece)
            at_paragraph = "\n\n" in piece or (previous.endswith("\n") and piece.startswith("\n"))
            previous = piece
            grid = t % legacy.SIG_EVERY == 0
            eligible_probe = (at_paragraph and chars >= legacy.PARA_MIN) or chars >= legacy.PARA_MAX
        hidden = bool(at_paragraph or grid)
        out = step([token], hidden=hidden)
        if hidden:
            positions.append(t)
            vectors.append(out.hidden_states[-1][0, -1].to(torch.float16).cpu().numpy())
        if eligible_probe:
            probes.append(probe_answer(t))
            chars = 0

    weight, mean, scale = readout
    scores = []
    for t, vector in zip(positions, vectors):
        feature = vector.astype(np.float32)
        feature -= mean
        feature /= scale
        score = float(feature @ weight)
        require(np.isfinite(score), "Nonfinite L36 score")
        scores.append({"t": t, "score": score})
    return {"generated_ids": ids, "probes": probes, "scores": scores, "think_end": think_end,
            "processed_tokens": dict(stats), "hidden": vectors}


def make_sampler(torch, gen):
    def pick(logits):
        x = logits.float() / TEMPERATURE
        v, i = torch.topk(x, TOP_K)                    # 내림차순
        p = torch.softmax(v, dim=-1)
        keep = (p.cumsum(0) - p) < TOP_P               # 누적이 top-p 에 닿는 토큰까지 포함
        p = p * keep
        p = p / p.sum()
        return int(i[torch.multinomial(p, 1, generator=gen)])
    return pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="이 조각에서 앞 n 문항만 (시험용)")
    a = ap.parse_args()
    out_dir = a.out or Path(f"/home2/yejin/aime_sample_s{a.seed}")

    from importlib.metadata import version
    packages = {p: version(p) for p in ("torch", "transformers")}
    if ARCHIVE_PLAN.is_file():
        ref = json.loads(ARCHIVE_PLAN.read_text())["packages"]
        diff = {p: f"지금 {packages[p]} / 기존 {ref.get(p)}" for p in packages if packages[p] != ref.get(p)}
        if diff:
            raise SystemExit(f"[멈춤] 본 실험 환경과 버전이 다름: {diff} (지금 python: {sys.executable})")

    sys.path.insert(0, str(EVAL_ROOT))
    sys.path.insert(0, str(SRC))
    legacy = import_module("diagnostics.aime_l36_eval")
    team = import_module("run_commit_math")
    transfer = import_module("aime_l36_transfer")
    require = legacy.require
    legacy.selfcheck(team)

    calibration = json.loads(legacy.MATH_CALIBRATION.read_text(encoding="utf-8"))
    weights = Path(calibration["weights_archive"])
    with np.load(weights, allow_pickle=False) as z:
        readout = tuple(z[f"{k}_0"] for k in ("w_std", "mean", "scale"))
    tau, fixed_t = calibration["tau"], calibration["fixed_t"]

    greedy = {}
    for d in GREEDY_RESULTS:
        for f in sorted(d.glob("*.json")):
            greedy[f.stem] = f
    require(len(greedy) == 150, f"greedy 결과가 150문항이 아님: {len(greedy)}")
    ids_all = sorted(greedy)
    mine = ids_all[a.shard::a.num_shards]
    if a.limit:
        mine = mine[:a.limit]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "CUDA_VISIBLE_DEVICES 로 GPU 하나만 보이게 하세요")
    tok = AutoTokenizer.from_pretrained(legacy.MODEL, local_files_only=True)
    suffix = tok(team.PROBE_ARMS["A"], add_special_tokens=False).input_ids
    require(len(suffix) == 9, "Arm A 토큰 수가 기존(9)과 다름")
    end_id = tok.convert_tokens_to_ids("</think>")
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
               tok.convert_tokens_to_ids("<|endoftext|>")}
    model = AutoModelForCausalLM.from_pretrained(
        legacy.MODEL, local_files_only=True, dtype=torch.bfloat16,
        device_map="cuda:0", attn_implementation="sdpa").eval()

    # 자체점검: 옮겨 쓴 루프를 greedy 로 → 저장된 체인과 같아야 함
    ref = json.loads(greedy["aime_2026_P01"].read_text())
    with torch.inference_mode():
        chk = collect(torch, legacy, model, tok, team, ref["prompt_ids"], 1024, suffix, eos_ids, end_id, readout,
                      lambda lg: int(lg.argmax()))
    n = len(chk["generated_ids"])
    require(chk["generated_ids"] == ref["generated_ids"][:n]
            and [p for p in chk["probes"] if p["t"] <= n] == [p for p in ref["probes"] if p["t"] <= n],
            "자체점검 실패: 옮겨 쓴 생성 루프가 본 실험과 다름 → 실행 중단")
    print(f"[자체점검] greedy 로 돌린 앞 {n}토큰·probe 가 저장본과 같음", flush=True)

    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    (out_dir / "hidden").mkdir(exist_ok=True)
    plan = {"seed": a.seed, "decoding": {"type": "sampling", "temperature": TEMPERATURE, "top_k": TOP_K,
                                         "top_p": TOP_P, "min_p": 0, "probe_answers": "greedy",
                                         "rng": "cuda Generator seeded by seed*1e6 + crc32(item_id) % 1e6"},
            "n_items": 150, "caps": list(CAPS), "model": str(legacy.MODEL), "packages": packages,
            "raw_weights": str(weights), "tau": tau, "fixed_t": fixed_t, "prompts": "greedy results' prompt_ids"}
    pf = out_dir / "plan.json"
    if pf.exists() and json.loads(pf.read_text()) != plan and not any((out_dir / "results").glob("*.json")):
        pf.unlink(missing_ok=True)
    if not pf.exists():
        tmp = out_dir / f"plan.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(plan, ensure_ascii=False, indent=2))
        os.replace(tmp, pf)
    require(json.loads(pf.read_text()) == plan, "기존 plan.json 과 설정이 다름 → 다른 --out 을 쓰세요")

    print(f"[시작] seed {a.seed}, 조각 {a.shard}/{a.num_shards}: {len(mine)}문항", flush=True)
    for k, uid in enumerate(mine, 1):
        path = out_dir / "results" / f"{uid}.json"
        if path.is_file():
            print(f"[건너뜀] {k}/{len(mine)} {uid}", flush=True)
            continue
        src = json.loads(greedy[uid].read_text())
        gen = torch.Generator(device="cuda").manual_seed(a.seed * 1_000_000 + zlib.crc32(uid.encode()) % 1_000_000)
        t0 = time.perf_counter()
        with torch.inference_mode():
            rec = collect(torch, legacy, model, tok, team, src["prompt_ids"], CAPS[0], suffix, eos_ids, end_id,
                          readout, make_sampler(torch, gen))
        rows = transfer.save_hidden(np, out_dir / "hidden" / f"{uid}.npy", rec.pop("hidden"), require)
        require(rows == len(rec["scores"]), "hidden 행 수와 점수 위치 수가 다름")
        m = re.match(r"aime_(\d{4})_", uid)
        rec.update(measurement_source="32k_sample", hidden_file=f"hidden/{uid}.npy", hidden_rows=rows,
                   wall_seconds=time.perf_counter() - t0, item_id=uid, gold=src["gold"],
                   prompt_ids=src["prompt_ids"], year=int(m[1]), seed=a.seed, decoding=plan["decoding"])
        rec["evaluation"] = {}
        for cap in CAPS:
            ev = legacy.summarize_cap(tok, team, rec, cap, tau, fixed_t, end_id, eos_ids)
            ev["commit_timing"] = transfer.commit_timing(ev, rec["probes"])
            rec["evaluation"][str(cap)] = ev
        legacy.write_json(path, rec)
        ev = rec["evaluation"][str(CAPS[0])]
        same = rec["generated_ids"] == src["generated_ids"]
        print(f"[완료] {k}/{len(mine)} {uid}  토큰 {len(rec['generated_ids'])}  probe {len(rec['probes'])}"
              f"  베이스 정답 {ev['policies']['baseline']['gt_correct']}  정착 {ev['commit_timing']['status']}"
              f"  greedy 와 {'같음' if same else '다름'}  {rec['wall_seconds'] / 60:.1f}분", flush=True)
    print("[끝] 이 조각 완료", flush=True)


if __name__ == "__main__":
    main()