"""Transfer the frozen MATH-500 L36 detector to the 32k AIME evaluation."""

import argparse
from collections import Counter
import fcntl
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics
import sys
import time


REPO = Path(__file__).resolve().parents[2]
DEFAULT_EVAL = REPO.parent / "early_stopping"
OUTPUT = REPO / ".cache/aime_l36_transfer32k_001"
DEPLOY_LOG = REPO / "results/deploy/qp_L36_AIME_32k_v1.log"
CAPS = (32768, 16384, 8192)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def commit_timing(cap_report, probes):
    """Use only a natural, parsed final answer and the sustained Arm A suffix."""
    baseline = cap_report["policies"]["baseline"]
    l36 = cap_report["policies"]["l36"]
    natural = baseline["termination"] == "eos"
    final_value = baseline["answer"]["number"] if natural else None
    fired_t = l36["probe_t"] if l36["termination"] == "detector_stop" else None
    commit = None
    previous_unparsed = False
    if not natural:
        status = "no_natural_full"
    elif final_value is None:
        status = "natural_final_unparsed"
    else:
        scored_window = [p for p in probes if p["t"] <= cap_report["cap"]]
        if not scored_window:
            status = "no_probes"
        elif scored_window[-1]["parsed"]["number"] is None:
            status = "last_probe_unparsed"
        elif scored_window[-1]["parsed"]["number"] != final_value:
            status = "commit_not_observed"
        else:
            status = "commit_observed"
            for probe in reversed(scored_window):
                number = probe["parsed"]["number"]
                if number != final_value:
                    previous_unparsed = number is None
                    break
                commit = probe["t"]

    delay = fired_t - commit if fired_t is not None and commit is not None else None
    if commit is None:
        relation = "fired_without_observed_commit" if fired_t is not None else "no_observed_commit"
    elif fired_t is None:
        relation = "missed"
    elif delay == 0:
        relation = "at_commit"
    else:
        relation = "early" if delay < 0 else "late"
    return {"status": status, "commit_t": commit, "preceding_probe_unparsed": previous_unparsed,
            "first_crossing_t": cap_report["crossing_t"], "detector_fire_t": fired_t,
            "relation": relation, "delay_tokens": delay}


def selfcheck(require):
    def sample(answer, fired):
        return {"cap": 10, "crossing_t": 3, "policies": {
            "baseline": {"termination": "eos", "answer": {"number": answer}},
            "l36": {"termination": "detector_stop" if fired is not None else "eos",
                    "probe_t": fired}}}

    probes = [{"t": t, "parsed": {"number": n}} for t, n in ((2, 5), (4, 7), (6, 7), (12, 5))]
    first = commit_timing(sample(7, 2), probes)
    require((first["commit_t"], first["relation"], first["delay_tokens"]) == (4, "early", -2),
            "Commit/early timing test failed")
    require(commit_timing(sample(7, None), probes)["relation"] == "missed",
            "Non-firing case lost its observed commit")
    require(commit_timing(sample(5, 2), probes)["status"] == "commit_not_observed",
            "An answer changed before the cap but was called committed")
    messy = probes + [{"t": 8, "parsed": {"number": None}}]
    require(commit_timing(sample(7, 6), messy)["status"] == "last_probe_unparsed",
            "Unparsed probe was treated as known")


def reuse_archive(legacy, directory, calibration, items, suffix):
    if not (directory / "plan.json").is_file():
        raise ValueError(f"Missing archived 16k plan in {directory}")
    plan = read_json(directory / "plan.json")
    expected = {"problem_ids": [item["id"] for item in items], "caps": [16384, 8192],
                "model_path": str(legacy.MODEL), "dtype": "bfloat16", "decoding": "greedy",
                "attention": "sdpa", "tau": calibration["tau"], "fixed_t": calibration["fixed_t"],
                "readout_fold": 0, "arm_a_token_ids": suffix, "para_min_chars": legacy.PARA_MIN,
                "para_max_chars": legacy.PARA_MAX, "signal_every": legacy.SIG_EVERY,
                "arm_a_max_tokens": legacy.PROBE_TOKENS,
                "packages": {pkg: version(pkg) for pkg in ("torch", "transformers", "pyarrow")}}
    for key, value in expected.items():
        legacy.require(plan[key] == value, f"16k archive protocol differs at {key}")
    for stored, expected_hash in plan["source_sha256"].items():
        legacy.require(legacy.sha_file(Path(stored)) == expected_hash,
                       f"16k source file differs from plan: {stored}")
    known_ids = {item["id"] for item in items}
    archive = {}
    for path in sorted((directory / "results").glob("*.json")):
        row = read_json(path)
        legacy.require(row["item_id"] == path.stem and row["item_id"] in known_ids
                       and row["item_id"] not in archive, "Unexpected archived AIME result")
        archive[row["item_id"]] = row
    return archive


def measure_summary(records):
    caps = {}
    for cap in CAPS:
        entries = [record["evaluation"][str(cap)] for record in records]
        timing = [entry["commit_timing"] for entry in entries]
        found = [row for row in timing if row["commit_t"] is not None]
        differences = [row["delay_tokens"] for row in found if row["delay_tokens"] is not None]
        rows = {}
        for name in ("baseline", "l36", "fixed_t"):
            seq = [entry["policies"][name] for entry in entries]
            gt = [row["gt_correct"] for row in seq]
            baseline_gt = [entry["policies"]["baseline"]["gt_correct"] for entry in entries]
            rows[name] = {
                "gt_correct": gt.count(True), "gt_wrong": gt.count(False),
                "gt_unknown": gt.count(None),
                "loss_vs_reference": sum(a is True and b is not True for a, b in zip(baseline_gt, gt)),
                "recovery_vs_reference": sum(a is not True and b is True for a, b in zip(baseline_gt, gt)),
                "termination": dict(Counter(row["termination"] for row in seq)),
                **{key: sum(row[key] for row in seq) for key in
                   ("reasoning_tokens", "generated_tokens", "probe_cost", "accounted_tokens")},
            }
            for key in ("equivalent_to_baseline", "equivalent_to_natural_full"):
                eq = [row[key] for row in seq]
                rows[name][key] = {"true": eq.count(True), "false": eq.count(False), "unknown": eq.count(None)}
            if name == "baseline":
                continue
            base = rows["baseline"]
            rows[name]["reasoning_saving"] = 1 - (rows[name]["reasoning_tokens"] / base["reasoning_tokens"])
            rows[name]["net_saving"] = 1 - (rows[name]["accounted_tokens"] / base["accounted_tokens"])
        caps[str(cap)] = {
            "n": len(entries), "reference_capped": sum(e["capped"] for e in entries),
            "reference_think_unclosed": sum(e["natural_think_close_position"] is None for e in entries),
            "commit_status": dict(Counter(row["status"] for row in timing)),
            "known_commit_relation": dict(Counter(row["relation"] for row in found)),
            "detector_fired": sum(row["detector_fire_t"] is not None for row in timing),
            "detector_fired_with_confirmed_no_commit": sum(row["status"] == "commit_not_observed"
                                                         and row["detector_fire_t"] is not None
                                                         for row in timing),
            "signed_offset_tokens_median": statistics.median(differences) if differences else None,
            "absolute_offset_tokens_median": statistics.median(map(abs, differences)) if differences else None,
            "paired_timing_count": len(differences), "policies": rows,
        }
    return caps


def deploy_text(summary, calibration):
    separator = "=" * 100
    lines = [separator, "AIME 2024·2025 · MATH-500 L36 fold 0 전이 평가", separator,
             "[정책] L36 detector 단독 · 완주 경로는 정착 라벨과 비교 비용 산출에 사용",
             f"[데이터] {summary['n']}문항  τ={calibration['tau']:.12g}  fixed_T={calibration['fixed_t']}",
             f"[hidden] L36 FP16 {summary['hidden_cases']}문항 저장 · EOS 재사용 {summary['reused_cases']}문항",
             "[채점] 닫힌 boxed 정수 · GT와 답 동치를 별도 집계"]
    for cap in CAPS:
        row = summary["caps"][str(cap)]
        lines.extend(["", separator, f"[{cap:,}토큰] 절단 {row['reference_capped']}/{row['n']} "
                      f"· 추론 미종료 {row['reference_think_unclosed']}/{row['n']} · L36 발화 {row['detector_fired']}/{row['n']}",
                      f"  정착 상태 {row['commit_status']}",
                      f"  정착 관측 문항의 L36 위치 {row['known_commit_relation']}",
                      f"  발화–정착 오프셋 중앙값 {row['signed_offset_tokens_median']}토큰 "
                      f"(n={row['paired_timing_count']})",
                      "정책             GT 정답/오답/미확정     추론 절감     순 절감     자연 완주 답 동치/비동치/미확정"])
        for name in ("baseline", "l36", "fixed_t"):
            policy = row["policies"][name]
            eq = policy["equivalent_to_natural_full"]
            lines.append(f"{name:<18} {policy['gt_correct']}/{policy['gt_wrong']}/{policy['gt_unknown']}"
                         f"                  {policy.get('reasoning_saving', 0):7.1%}"
                         f"       {policy.get('net_saving', 0):7.1%}"
                         f"      {eq['true']}/{eq['false']}/{eq['unknown']}")
        l36 = row["policies"]["l36"]
        lines.append(f"  L36 vs 완주 기준 GT 손실 {l36['loss_vs_reference']} · 회복 {l36['recovery_vs_reference']}")
    lines.extend(["", separator, "요약", separator,
                  "32,768이 주 상한이다. 16,384와 8,192는 같은 경로의 해당 상한 안 기록으로 재구성했다.",
                  "정착 시점은 자연 완주 답의 판정이 가능할 때 이후 Arm A probe가 계속 동치인 최초 관측점이다."])
    return "\n".join(lines) + "\n"


def save_hidden(np, path, vectors, require):
    matrix = np.stack(vectors) if vectors else np.empty((0, 4096), dtype=np.float16)
    require(matrix.ndim == 2 and matrix.shape[1] == 4096 and matrix.dtype == np.float16,
            "Unexpected L36 dump shape/dtype")
    staging = path.with_suffix(".tmp")
    with staging.open("wb") as stream:
        np.save(stream, matrix, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    staging.replace(path)
    return matrix.shape[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--archive-16k", type=Path, default=DEFAULT_EVAL / "outputs/aime_l36_sweep_001")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--deploy-log", type=Path, default=DEPLOY_LOG)
    args = parser.parse_args()

    sys.path.insert(0, str(args.eval_root.resolve()))
    legacy = import_module("diagnostics.aime_l36_eval")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import numpy as np
    import torch

    team, items, calibration, readout = legacy.load_inputs()
    require = legacy.require
    legacy.selfcheck(team)
    selfcheck(require)
    tokenizer = AutoTokenizer.from_pretrained(legacy.MODEL, local_files_only=True)
    suffix = tokenizer(team.PROBE_ARMS["A"], add_special_tokens=False).input_ids
    require(len(suffix) == 9, "Unexpected Arm A encoding")
    end_id = tokenizer.convert_tokens_to_ids("</think>")
    eos_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
               tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    require(all(isinstance(i, int) for i in eos_ids | {end_id}), "Missing token IDs")
    prompts = {item["id"]: list(team.build_prompt(tokenizer, item)) for item in items}
    limit = read_json(legacy.MODEL / "config.json")["max_position_embeddings"]
    required_context = max(map(len, prompts.values())) + CAPS[0] + len(suffix) + legacy.PROBE_TOKENS
    require(required_context <= limit, "32k main trace or answer probe exceeds model context")
    old = reuse_archive(legacy, args.archive_16k, calibration, items, suffix)
    eos_reused = sorted(uid for uid, record in old.items() if record["evaluation"]["16384"]["observed_eos"])
    options = {"problem_ids": [item["id"] for item in items], "caps": list(CAPS), "gpu": 4,
               "tau": calibration["tau"], "fixed_t": calibration["fixed_t"], "readout_fold": 0,
               "source_sha256": {str(path): legacy.sha_file(path)
                                  for path in (Path(__file__), Path(legacy.__file__),
                                               Path(team.__file__), legacy.MATH_CALIBRATION,
                                               legacy.AIME_MANIFEST, args.archive_16k / "plan.json")},
               "reuse_eos_ids": eos_reused, "validated_context": required_context,
               "hidden_storage": "float16 [score checkpoint, 4096]; row positions from record scores"}
    if args.preflight:
        print("AIME_32K_PREFLIGHT", json.dumps({"n": len(items), "reuse_eos": len(eos_reused),
                                              "archived_capped": len(old) - len(eos_reused),
                                              "max_context_needed": required_context,
                                              "context_available": limit}), flush=True)
        return

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "4" and torch.cuda.is_available()
            and torch.cuda.device_count() == 1, "Expose GPU 4 alone")
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    result_dir = root / "results"
    dumps = root / "hidden"
    result_dir.mkdir(exist_ok=True)
    dumps.mkdir(exist_ok=True)
    with (root / "execute.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = root / "plan.json"
        if plan.exists():
            require(read_json(plan) == options, "Existing results were created with a different plan")
        else:
            legacy.write_json(plan, options)

        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        model = None
        records = []
        for index, item in enumerate(items, 1):
            uid = item["id"]
            path = result_dir / f"{uid}.json"
            if path.is_file():
                record = read_json(path)
                require(record["item_id"] == uid and record["gold"] == item["answer"]
                        and (record["hidden_file"] is None
                             or (root / record["hidden_file"]).is_file()),
                        "Saved result disagrees with transfer plan")
            else:
                print("AIME_32K_START", index, len(items), uid, flush=True)
                time_started = time.perf_counter()
                prior = old.get(uid)
                if prior:
                    require(prior["gold"] == item["answer"] and prior["prompt_ids"] == prompts[uid],
                            "Archived inputs or GT changed")
                if uid in eos_reused:
                    record = dict(prior)
                    require(record["generated_ids"][-1] in eos_ids and
                            len(record["generated_ids"]) <= CAPS[1], "Archived trace has no usable EOS")
                    record.update(measurement_source="16k_eos_reuse", hidden_file=None, hidden_rows=0,
                                  source_result=str(args.archive_16k / "results" / f"{uid}.json"))
                else:
                    if model is None:
                        model = AutoModelForCausalLM.from_pretrained(
                            legacy.MODEL, local_files_only=True, dtype=torch.bfloat16,
                            device_map="cuda:0", attn_implementation="sdpa").eval()
                    with torch.inference_mode():
                        record = legacy.collect_prefix(torch, model, tokenizer, team, prompts[uid],
                                                       CAPS[0], suffix, eos_ids, end_id, readout,
                                                       retain_hidden=True)
                    if prior:
                        tokens = prior["generated_ids"]
                        require(record["generated_ids"][:len(tokens)] == tokens
                                and [p for p in record["probes"] if p["t"] <= len(tokens)] == prior["probes"]
                                and [s for s in record["scores"] if s["t"] <= len(tokens)] == prior["scores"],
                                f"32k prefix does not reproduce the archived 16k trace for {uid}")
                    vectors = record.pop("hidden")
                    rows = save_hidden(np, dumps / f"{uid}.npy", vectors, require)
                    require(rows == len(record["scores"]), "L36 dump and score positions are misaligned")
                    record.update(measurement_source="32k_new", hidden_file=f"hidden/{uid}.npy",
                                  hidden_rows=rows, archived_16k_prefix_exact=True if prior else None,
                                  wall_seconds=time.perf_counter() - time_started)
                record.update(item_id=uid, gold=item["answer"], prompt_ids=prompts[uid])
                record["evaluation"] = {}
                for cap in CAPS:
                    evaluated = legacy.summarize_cap(tokenizer, team, record, cap, calibration["tau"],
                                                     calibration["fixed_t"], end_id, eos_ids)
                    evaluated["commit_timing"] = commit_timing(evaluated, record["probes"])
                    record["evaluation"][str(cap)] = evaluated
                legacy.write_json(path, record)
            records.append(record)
            print("AIME_32K_DONE", index, len(items), uid, record["measurement_source"],
                  len(record["generated_ids"]), record["hidden_rows"], flush=True)
            if index == 2:
                legacy.write_json(root / "smoke_summary.json", measure_summary(records))
                print("AIME_32K_FIRST_TWO_SAVED", root / "smoke_summary.json", flush=True)

        require(len(records) == 60, "Expected all fixed AIME items")
        summary = {"status": "aime_l36_transfer_complete", "n": len(records),
                   "caps": measure_summary(records),
                   "hidden_cases": sum(r["hidden_file"] is not None for r in records),
                   "hidden_checkpoints": sum(r["hidden_rows"] for r in records),
                   "reused_cases": sum(r["measurement_source"] == "16k_eos_reuse" for r in records),
                   "session_wall_seconds": time.perf_counter() - started,
                   "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "new_case_wall_seconds": sum(r["wall_seconds"] for r in records
                                                if r["measurement_source"] == "32k_new")}
        report = deploy_text(summary, calibration)
        if args.deploy_log.exists():
            require(args.deploy_log.read_text() == report, "Existing team log differs from completed run")
        else:
            with args.deploy_log.open("x", encoding="utf-8") as stream:
                stream.write(report)
        legacy.write_json(root / "summary.json", summary)
        print("AIME_32K_COMPLETE", root / "summary.json", args.deploy_log, flush=True)


if __name__ == "__main__":
    main()
