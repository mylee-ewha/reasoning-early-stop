"""Evaluate the frozen MATH-500 L36 readout on AIME 2024/2025."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT.parent / "reasoning-early-stop"
PROJECT = ROOT.parent / "project_gen_ai"
MATH_CALIBRATION = ROOT / "outputs/aime_l36_math_calibration_001.json"
AIME_MANIFEST = PROJECT / "manifests/aime/pilot_seed42.json"
AIME_DATA = PROJECT / "data/raw/aime"
MODEL = (ROOT.parent / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots"
         / "b968826d9c46dd6066d109eabc6255188de91218")
OUTPUT = ROOT / "outputs/aime_l36_sweep_001"
CAPS = (16384, 8192)
SIG_EVERY = 32
PARA_MIN = 300
PARA_MAX = 1200
PROBE_TOKENS = 40
TEST_PREFIX = 768
SMOKE_IDS = ("aime_2025_I_09", "aime_2024_II_03")
BOX = re.compile(r"\\boxed(?![A-Za-z])\s*")
INTEGER = re.compile(r"[0-9]{1,3}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def load_inputs():
    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(TEAM / "src"))
    team = import_module("run_commit_math")
    source = import_module("inspect_aime")
    expected_hashes = import_module("prepare_aime_manifest").EXPECTED_SHA256
    manifest = json.loads(AIME_MANIFEST.read_text(encoding="utf-8"))
    for name, digest in expected_hashes.items():
        require(sha_file(AIME_DATA / name) == digest, f"AIME source differs: {name}")

    items = source.read_items(AIME_DATA)
    require(manifest["dataset"] == "aime" and manifest["selected_count"] == len(items) == 60
            and manifest["selection"]["seed"] == 42
            and manifest["selection"]["uses_generation_results"] is False,
            "Expected original AIME 60-case seed-42 manifest")
    random.Random(42).shuffle(items)
    for entry, item in zip(manifest["items"], items):
        expected = {"item_id": item["id"], **{key: value for key, value in item.items()
                    if key not in {"id", "problem", "answer", "answer_raw"}}}
        require(entry == expected, f"Manifest disagrees with local source at {item['id']}")
    require(len(manifest["items"]) == 60 and len({item["id"] for item in items}) == 60
            and tuple(item["id"] for item in items[:2]) == SMOKE_IDS,
            "Unexpected AIME item IDs or smoke order")

    calibration = json.loads(MATH_CALIBRATION.read_text(encoding="utf-8"))
    require(calibration["status"] == "math_holdout_calibrated"
            and calibration["calibration_problem_count"] == 100
            and calibration["readout_layer"] == 36 and calibration["readout_fold"] == 0
            and calibration["aime_primary_cap"] == CAPS[0], "Unexpected detector calibration")
    weights = Path(calibration["weights_archive"])
    require(sha_file(weights) == calibration["source_sha256"][str(weights)],
            "L36 weights differ from calibration")
    with np.load(weights, allow_pickle=False) as saved:
        require(saved["layer"].item() == 36, "Expected final layer weights")
        readout = tuple(saved[f"{name}_0"] for name in ("w_std", "mean", "scale"))
    require(all(x.shape == (4096,) and np.isfinite(x).all() for x in readout)
            and np.all(readout[2] > 0) and np.isfinite(calibration["tau"])
            and 0 < calibration["fixed_t"] < CAPS[1], "Invalid detector calibration values")
    info = json.loads(Path(f"{TEAM / 'data/sig_para500.jsonl'}.dumpinfo.json").read_text())
    require(info["para_min_chars"] == PARA_MIN and info["sig_every"] == SIG_EVERY
            and info["probe_mode"] == "para", "Team paragraph/grid settings have changed")
    return team, items, calibration, readout


def integer(value):
    return int(value.strip()) if isinstance(value, str) and INTEGER.fullmatch(value.strip()) else None


def numeric_answer(raw, status):
    if status != "boxed_close":
        return {"raw": raw, "number": None, "status": status}
    value = integer(raw)
    return {"raw": raw, "number": value, "status": "ok" if value is not None else "unsupported_format"}


def final_answer(tokenizer, team, ids, think_end, eos_ids):
    if think_end is None:
        return numeric_answer(None, "missing_think_close")
    final_ids = ids[think_end + 1:]
    if final_ids and final_ids[-1] in eos_ids:
        final_ids = final_ids[:-1]
    text = tokenizer.decode(final_ids, skip_special_tokens=True)
    matches = list(BOX.finditer(text))
    if not matches:
        return numeric_answer(None, "missing_boxed")
    start = matches[-1].end()
    if text[start:start + 1] != "{":
        return numeric_answer(None, "malformed_boxed")
    content = team.close_brace(text[start + 1:])
    return numeric_answer(content, "boxed_close" if content is not None else "unclosed_boxed")


def summarize_cap(tokenizer, team, record, cap, tau, fixed_t, end_id, eos_ids):
    ids = record["generated_ids"][:cap]
    eos = bool(ids and ids[-1] in eos_ids)
    end = ids.index(end_id) if end_id in ids else None
    think_len = end if end is not None else len(ids)
    probes = [p for p in record["probes"] if p["t"] <= cap]
    crossing = next((p["t"] for p in record["scores"] if p["t"] <= cap and p["score"] > tau),
                    None)
    next_probe = next((p for p in probes if crossing is not None and p["t"] >= crossing),
                      None)
    reference = integer(record["gold"])
    require(reference is not None, "AIME reference is not a single integer")
    natural = final_answer(tokenizer, team, ids, end, eos_ids) if eos else None
    natural_full = natural if eos and end is not None else None

    def make_row(generated, reasoning, probe, answer, termination):
        return {"generated_tokens": generated, "reasoning_tokens": reasoning,
                "probe_t": probe["t"] if probe else None,
                "probe_cost": probe["processed_tokens"] if probe else 0,
                "answer": answer, "termination": termination}

    def at_probe(probe):
        return probe["parsed"] if probe else numeric_answer(None, "missing_probe")

    if natural_full is not None:
        baseline = make_row(len(ids), think_len, None, natural_full, "eos")
    elif eos:
        baseline = make_row(len(ids), think_len, None, natural, "eos_without_think_close")
    else:
        last = probes[-1] if probes else None
        baseline = make_row(len(ids), think_len, last, at_probe(last), "max_new_tokens")

    rows = {"baseline": baseline}
    if fixed_t < think_len:
        last = next((p for p in reversed(probes) if p["t"] <= fixed_t), None)
        rows["fixed_t"] = make_row(fixed_t, fixed_t, last, at_probe(last), "fixed_t_stop")
    else:
        rows["fixed_t"] = dict(baseline)
    if next_probe and next_probe["t"] < think_len:
        t = next_probe["t"]
        rows["l36"] = make_row(t, t, next_probe, at_probe(next_probe), "detector_stop")
    else:
        rows["l36"] = dict(baseline)

    baseline_number = baseline["answer"]["number"]
    natural_number = natural_full["number"] if natural_full else None
    for row in rows.values():
        number = row["answer"]["number"]
        row["gt_correct"] = number == reference if number is not None else None
        row["equivalent_to_baseline"] = (number == baseline_number
                                         if number is not None and baseline_number is not None else None)
        row["equivalent_to_natural_full"] = (number == natural_number
                                             if number is not None and natural_number is not None else None)
        row["accounted_tokens"] = row["generated_tokens"] + row["probe_cost"]
    return {"cap": cap, "observed_eos": eos, "natural_think_close_position": end,
            "capped": not eos and len(ids) == cap, "crossing_t": crossing,
            "next_probe_t": next_probe["t"] if next_probe else None, "policies": rows}


def selfcheck(team):
    class TinyTokenizer:
        def decode(self, ids, **_):
            return r"\boxed{002}" if ids == [5] else ""

    rec = {"generated_ids": [7, 7, 7, 8, 5, 9], "gold": "2",
           "scores": [{"t": 3, "score": 3}, {"t": 5, "score": 4}],
           "probes": [{"t": 2, "processed_tokens": 10, "parsed": numeric_answer("001", "boxed_close")},
                      {"t": 4, "processed_tokens": 11, "parsed": numeric_answer("002", "boxed_close")}]}
    short = summarize_cap(TinyTokenizer(), team, rec, 3, 2, 1, 8, {9})
    long = summarize_cap(TinyTokenizer(), team, rec, 6, 2, 1, 8, {9})
    require(short["capped"] and short["next_probe_t"] is None
            and short["policies"]["l36"]["termination"] == "max_new_tokens"
            and short["policies"]["l36"]["gt_correct"] is False
            and short["policies"]["l36"]["equivalent_to_baseline"] is True,
            "Synthetic short budget used a future probe")
    require(long["observed_eos"] and long["policies"]["baseline"]["gt_correct"] is True
            and long["policies"]["fixed_t"]["gt_correct"] is None
            and long["policies"]["fixed_t"]["equivalent_to_natural_full"] is None,
            "Synthetic cap boundary/unknown answer check failed")
    require(numeric_answer("002", "probe_budget")["number"] is None
            and numeric_answer("002", "boxed_close")["number"] == 2,
            "Synthetic complete/incomplete box check failed")


def collect_prefix(torch, model, tokenizer, team, prompt, cap, suffix, eos_ids, end_id,
                   readout, run_probes=True, retain_hidden=False):
    """Match team paragraph and grid positions while accounting for each probe."""
    cache = team.DynamicCache()
    stats = Counter()

    def step(ids, hidden=False, probe=False):
        position = cache.get_seq_length()
        positions = torch.arange(position, position + len(ids), device="cuda")
        stats["probe_input" if probe else "main_input"] += len(ids)
        out = model(input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache,
                    use_cache=True, position_ids=positions[None], cache_position=positions,
                    output_attentions=False, output_hidden_states=hidden)
        return out

    def probe_answer(t):
        prior = cache.get_seq_length()
        before = stats["probe_input"]
        out = step(suffix, probe=True)
        answer_ids, text = [], ""
        stop = "probe_budget"
        for _ in range(PROBE_TOKENS):
            token = int(out.logits[0, -1].argmax())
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
                "parsed": numeric_answer(raw, stop)}

    out = step(prompt)
    ids, probes, positions, vectors = [], [], [], []
    think_end = None
    chars, previous = 0, ""
    for t in range(1, cap + 1):
        token = int(out.logits[0, -1].argmax())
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
            grid = t % SIG_EVERY == 0
            eligible_probe = (at_paragraph and chars >= PARA_MIN) or chars >= PARA_MAX
        hidden = bool(at_paragraph or grid)
        out = step([token], hidden=hidden)
        if hidden:
            positions.append(t)
            vectors.append(out.hidden_states[-1][0, -1].to(torch.float16).cpu().numpy())
        if run_probes and eligible_probe:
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
    record = {"generated_ids": ids, "probes": probes, "scores": scores,
              "think_end": think_end, "processed_tokens": dict(stats)}
    if retain_hidden:
        record["hidden"] = vectors
    return record


def match_team_prefix(torch, model, tokenizer, team, prompt, suffix, eos_ids, end_id, readout):
    own = collect_prefix(torch, model, tokenizer, team, prompt, TEST_PREFIX,
                         suffix, eos_ids, end_id, readout, retain_hidden=True)
    reference = team.generate_probed(
        model, tokenizer, prompt, max_new=TEST_PREFIX, device="cuda", eos_ids=eos_ids,
        end_ids=[end_id], probe_ids=suffix, probe_every=256, probe_tokens=PROBE_TOKENS,
        log_every=0, want_signals=True, sig_every=SIG_EVERY, dump=True, dump_layers=[36],
        arm_ids={"A": suffix}, probe_mode="para", para_min_chars=PARA_MIN,
        para_max_chars=PARA_MAX)
    require(own["generated_ids"] == reference["gen"], "Short prefix disagrees with team greedy trace")
    require([{"t": p["t"], "ans": p["answer"]} for p in own["probes"]]
            == reference["probes"]["A"], "Arm A short prefix differs from team probe")
    require([p["t"] for p in own["scores"]] == [p["t"] for p in reference["dflag"]]
            and bool(own["hidden"]) and np.array_equal(np.stack(own["hidden"]),
                                                       reference["H"][:, 0, :]),
            "Stored L36 checkpoints differ from the team loop")
    clean = collect_prefix(torch, model, tokenizer, team, prompt, TEST_PREFIX,
                           suffix, eos_ids, end_id, readout, run_probes=False)
    require(own["generated_ids"] == clean["generated_ids"]
            and own["scores"] == clean["scores"], "Arm A changes the main trajectory")
    return {"tested_tokens": len(own["generated_ids"]), "checked_probes": len(own["probes"]),
            "checked_l36_points": len(own["scores"]), "team_trace_exact": True,
            "team_probes_exact": True, "l36_hidden_fp16_exact": True, "probe_rollback_exact": True,
            "total_processed_tokens": sum(own["processed_tokens"].values())
                                      + sum(clean["processed_tokens"].values())}


def aggregate(records):
    summary = {}
    for cap in CAPS:
        values = [record["evaluation"][str(cap)] for record in records]
        policies = {}
        for name in ("baseline", "fixed_t", "l36"):
            cap_rows = [v["policies"][name] for v in values]
            totals = {key: sum(r[key] for r in cap_rows) for key in
                      ("generated_tokens", "reasoning_tokens", "probe_cost", "accounted_tokens")}
            base_gt = [v["policies"]["baseline"]["gt_correct"] for v in values]
            gt = [r["gt_correct"] for r in cap_rows]
            policies[name] = {
                **totals, "gt_correct": gt.count(True), "gt_wrong": gt.count(False),
                "gt_unknown": gt.count(None),
                "gt_lost_to_wrong": sum(a is True and b is False for a, b in zip(base_gt, gt)),
                "gt_lost_to_unknown": sum(a is True and b is None for a, b in zip(base_gt, gt)),
                "gt_recovered_from_wrong": sum(a is False and b is True for a, b in zip(base_gt, gt)),
                "gt_recovered_from_unknown": sum(a is None and b is True for a, b in zip(base_gt, gt)),
                "termination_counts": dict(Counter(r["termination"] for r in cap_rows)),
                "answer_status_counts": dict(Counter(r["answer"]["status"] for r in cap_rows)),
            }
            for key in ("equivalent_to_baseline", "equivalent_to_natural_full"):
                labels = [r[key] for r in cap_rows]
                policies[name][key] = {"true": labels.count(True), "false": labels.count(False),
                                       "unknown": labels.count(None)}
        baseline = policies["baseline"]
        for row in policies.values():
            row["reasoning_saving"] = 1 - row["reasoning_tokens"] / baseline["reasoning_tokens"]
            row["net_token_saving"] = 1 - row["accounted_tokens"] / baseline["accounted_tokens"]
        summary[str(cap)] = {"n": len(values), "baseline_cap_reached": sum(v["capped"] for v in values),
                             "baseline_think_unclosed": sum(v["natural_think_close_position"] is None
                                                          for v in values),
                             "policies": policies}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    team, items, calibration, readout = load_inputs()
    selfcheck(team)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    suffix = tokenizer(team.PROBE_ARMS["A"], add_special_tokens=False).input_ids
    require(len(suffix) == 9, "Unexpected Arm A suffix length")
    end_id = tokenizer.convert_tokens_to_ids("</think>")
    eos_ids = {tokenizer.eos_token_id,
               tokenizer.convert_tokens_to_ids("<|im_end|>"),
               tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    prompts = {item["id"]: list(team.build_prompt(tokenizer, item)) for item in items}
    require(eos_ids and all(isinstance(x, int) for x in eos_ids | {end_id}),
            "Missing special token IDs")
    require(all(prompts.values()), "An AIME prompt is empty")
    options = {"problem_ids": [item["id"] for item in items], "caps": list(CAPS),
               "tau": calibration["tau"], "fixed_t": calibration["fixed_t"], "readout_fold": 0,
               "model_path": str(MODEL), "dtype": "bfloat16", "attention": "sdpa", "decoding": "greedy",
               "prompt": "team build_prompt", "arm_a_token_ids": suffix, "para_min_chars": PARA_MIN,
               "para_max_chars": PARA_MAX, "signal_every": SIG_EVERY, "arm_a_max_tokens": PROBE_TOKENS,
               "grading": "closed last boxed integer, team Arm A content, leading zeros ignored",
               "cap_answer": "last available Arm A probe when no EOS by cap",
               "token_cost": "generated tokens plus selected Arm A suffix/answer tokens processed",
               "resume_rule": "fixed-T uses the archived last Arm A probe at or before T",
               "source_sha256": {str(path): sha_file(path) for path in
                                  (Path(__file__), AIME_MANIFEST, MATH_CALIBRATION, Path(team.__file__))},
               "packages": {name: version(name) for name in ("torch", "transformers", "pyarrow")}}
    if args.preflight:
        print("AIME_PREFLIGHT", json.dumps({"n": len(items), "smoke": list(SMOKE_IDS),
                                          "caps": CAPS, "tau": options["tau"],
                                          "fixed_t": options["fixed_t"]}), flush=True)
        return
    require(args.gpu == 4 and os.environ.get("CUDA_VISIBLE_DEVICES") == "4"
            and torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expose GPU 4 only")

    directory = args.output_dir
    directory.mkdir(exist_ok=True)
    results = directory / "results"
    checks = directory / "checks"
    results.mkdir(exist_ok=True)
    checks.mkdir(exist_ok=True)
    with (directory / "execute.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = directory / "plan.json"
        if plan.exists():
            require(json.loads(plan.read_text()) == options, "Archived plan differs from this execution")
        else:
            write_json(plan, options)

        summarized = directory / "summary.json"
        if summarized.exists():
            print("AIME_COMPLETE", summarized, flush=True)
            return

        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.bfloat16,
            device_map="cuda:0", attn_implementation="sdpa").eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
        records = []
        with torch.inference_mode():
            for index, item in enumerate(items, 1):
                uid = item["id"]
                path = results / f"{uid}.json"
                print("AIME_CASE_START", index, len(items), uid, flush=True)
                if index <= 2:
                    proof = checks / f"{uid}.json"
                    if not proof.exists():
                        check = match_team_prefix(torch, model, tokenizer, team, prompts[uid],
                                                  suffix, eos_ids, end_id, readout)
                        write_json(proof, check)
                        print("AIME_TEAM_REPLAY_PASSED", uid, check, flush=True)
                if path.exists():
                    record = json.loads(path.read_text())
                    require(record["item_id"] == uid and record["gold"] == item["answer"],
                            "Saved AIME result has a different identity")
                else:
                    case_time = time.perf_counter()
                    record = collect_prefix(torch, model, tokenizer, team, prompts[uid], CAPS[0],
                                            suffix, eos_ids, end_id, readout)
                    record.update(item_id=uid, gold=item["answer"], prompt_ids=prompts[uid])
                    record["evaluation"] = {str(cap): summarize_cap(
                        tokenizer, team, record, cap, options["tau"], options["fixed_t"], end_id, eos_ids)
                        for cap in CAPS}
                    record["wall_seconds"] = time.perf_counter() - case_time
                    write_json(path, record)
                records.append(record)
                print("AIME_CASE_DONE", index, len(items), uid, len(record["generated_ids"]),
                      record["wall_seconds"], flush=True)
                if index == 2:
                    require(sum(json.loads((checks / f"{s}.json").read_text())["checked_probes"]
                                for s in SMOKE_IDS) > 0, "No actual probes exercised by smoke gate")
                    smoke = directory / "smoke_summary.json"
                    if not smoke.exists():
                        write_json(smoke, {"status": "aime_smoke_passed", "n": 2,
                                           "caps": aggregate(records)})
                    print("AIME_SMOKE_PASSED", smoke, flush=True)
        require(len(records) == len(items) == 60, "Incomplete AIME result count")
        write_json(summarized, {"status": "aime_complete", "n": 60, "caps": aggregate(records),
                                "gpu_name": torch.cuda.get_device_name(0), "gpu": args.gpu,
                                "model_load_seconds": load_seconds,
                                "session_wall_seconds": time.perf_counter() - start,
                                "generation_wall_seconds_sum": sum(r["wall_seconds"] for r in records),
                                "session_peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
                                "run_protocol": str(plan)})
        print("AIME_COMPLETE", summarized, flush=True)


if __name__ == "__main__":
    main()
