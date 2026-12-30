"""Fill twelve missing AIME L36 dumps and evaluate frozen raw/PCA readouts."""

import argparse
from collections import Counter
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.preprocessing import StandardScaler

import aime_l36_pca_replay as evaluation
import aime_l36_transfer as transfer


AIME = evaluation.AIME
TEAM = evaluation.TEAM
PRIOR = Path("/home2/yejin/aime_l36_pca_replay_001")
OUTPUT = Path("/home2/yejin/aime_l36_pca_complete_002")
DEVICES = (5, 6)
CAP = 32768
FOLD_SEED = 42
TARGET = 0.30
CHECK_PREFIX = 768


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_frozen_pca(path):
    def scaler(mean, scale):
        fitted = StandardScaler()
        fitted.mean_, fitted.scale_ = mean, scale
        fitted.n_features_in_ = len(mean)
        return fitted

    class Frozen:
        def __init__(self, saved):
            require(saved["layer"].item() == 36 and saved["k"].item() == 256
                    and saved["alpha"].item() == 1000, "Unexpected frozen PCA detector")
            self.scaler = scaler(saved["mean"], saved["scale"])
            self.pca_components = saved["pca_components"]
            self.pca_mean = saved["pca_mean"]
            self.post = scaler(saved["post_mean"], saved["post_scale"])
            self.weight, self.bias = saved["ridge_coef"], saved["ridge_intercept"]

        def score(self, values):
            standardized = self.scaler.transform(values.astype(np.float32))
            projected = standardized @ self.pca_components.T
            projected -= self.pca_mean.reshape(1, -1) @ self.pca_components.T
            return (self.post.transform(projected) @ self.weight.T + self.bias).ravel()

    with np.load(path, allow_pickle=False) as saved:
        return Frozen(saved)


def balanced_jobs(archive):
    pending = [row for row in archive.values() if row["hidden_file"] is None]
    pending.sort(key=lambda row: (-row["scores"][-1]["t"], row["item_id"]))
    jobs = {str(gpu): {"uids": [], "tokens": 0} for gpu in DEVICES}
    for row in pending:
        gpu = min(jobs, key=lambda g: (jobs[g]["tokens"], g))
        jobs[gpu]["uids"].append(row["item_id"])
        jobs[gpu]["tokens"] += row["scores"][-1]["t"]
    require(len(pending) == 12 and sum(len(r["scores"]) for r in pending) == 4801,
            "Missing hidden coverage changed")
    return jobs


def load_config():
    sys.path.insert(0, str(evaluation.PREVIOUS))
    sys.path.insert(0, str(TEAM / "src"))
    legacy = import_module("diagnostics.aime_l36_eval")
    team, items, raw, raw_readout = legacy.load_inputs()
    evaluation.check_archive(legacy, items, AIME)
    earlier = transfer.read_json(PRIOR / "summary.json")
    require(earlier["status"] == "aime_l36_pca_cpu_replay_complete"
            and earlier["aime_n"] == 48, "Expected verified 48-case PCA results")
    for filename, digest in earlier["sha256"].items():
        require(legacy.sha_file(Path(filename)) == digest, f"PCA source has changed: {filename}")
    pca_rows = transfer.read_json(PRIOR / "cases.json")
    by_previous = {row["item_id"]: row for row in pca_rows}
    archive = {}
    for item in items:
        uid = item["id"]
        row = transfer.read_json(AIME / "results" / f"{uid}.json")
        require(row["item_id"] == uid and row["gold"] == item["answer"]
                and bool(row["scores"]), "AIME archive identity differs")
        archive[uid] = row
    require(set(by_previous) == {uid for uid, row in archive.items() if row["hidden_file"] is not None},
            "PCA comparison does not match the archive coverage")
    plan = {
        "jobs": balanced_jobs(archive), "cap": CAP, "problem_ids": list(archive),
        "pca_tau": earlier["math_calibration"]["tau"], "raw_tau": raw["tau"], "fixed_t": raw["fixed_t"],
        "aime_fold_seed": FOLD_SEED, "aime_calibration_target_saving": TARGET,
        "sources_sha256": {str(path): legacy.sha_file(path) for path in (
            Path(__file__), PRIOR / "readout_fold0.npz", PRIOR / "summary.json", PRIOR / "cases.json",
            AIME / "plan.json", legacy.MATH_CALIBRATION, TEAM / "src/quartile_paired.py")},
    }
    return legacy, team, raw_readout, archive, by_previous, plan


def exact_raw_score(vectors, saved_scores, readout):
    weight, mean, scale = readout
    found = []
    for row in vectors:
        value = row.astype(np.float32)
        value -= mean
        value /= scale
        found.append(float(value @ weight))
    truth = np.asarray([p["score"] for p in saved_scores], dtype=np.float64)
    differences = np.abs(np.asarray(found, dtype=np.float64) - truth)
    return bool(np.array_equal(found, truth)), float(differences.max())


def forward_saved(torch, model, row, checkpoints):
    """Use the archived main-chain IDs, one token forward at a time."""
    require(bool(checkpoints) and checkpoints == sorted(set(checkpoints))
            and 0 < checkpoints[0] <= checkpoints[-1] <= len(row["generated_ids"]),
            "Invalid archived L36 positions")
    prompt = torch.tensor([row["prompt_ids"]], device="cuda")
    ids = torch.tensor([row["generated_ids"][:checkpoints[-1]]], device="cuda")
    prompt_positions = torch.arange(prompt.shape[-1], device="cuda")
    decode_positions = torch.arange(prompt.shape[-1], prompt.shape[-1] + ids.shape[-1],
                                    device="cuda")
    run = model.model
    out = run(input_ids=prompt, position_ids=prompt_positions[None],
              cache_position=prompt_positions, use_cache=True)
    hidden = []
    cursor = 0
    for index in range(ids.shape[-1]):
        pos = decode_positions[index:index + 1]
        out = run(input_ids=ids[:, index:index + 1], position_ids=pos[None],
                  cache_position=pos, past_key_values=out.past_key_values, use_cache=True)
        if index + 1 == checkpoints[cursor]:
            hidden.append(out.last_hidden_state[0, -1].to(torch.float16).cpu().numpy())
            cursor += 1
    require(len(hidden) == len(checkpoints), "Missing replayed hidden rows")
    return np.stack(hidden)


def gpu_worker(gpu, output, legacy, raw, archive, plan):
    import torch
    from transformers import AutoModelForCausalLM

    require(gpu in DEVICES and os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu)
            and torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Expose one authorized physical GPU")
    queue = plan["jobs"][str(gpu)]["uids"]
    pending = [uid for uid in queue if not (output / "checks" / f"{uid}.json").is_file()]
    if not pending:
        print("AIME_BACKFILL_SHARD_ALREADY_COMPLETE", gpu, flush=True)
        return
    began = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        legacy.MODEL, local_files_only=True, dtype=torch.bfloat16,
        device_map="cuda:0", attn_implementation="sdpa"
    ).eval()
    with torch.inference_mode():
        smoke = [row for row in archive.values() if row["hidden_file"] is not None][:2]
        proof = []
        for record in smoke:
            saved = [s for s in record["scores"] if s["t"] <= CHECK_PREFIX]
            vectors = forward_saved(torch, model, record, [s["t"] for s in saved])
            expected = np.load(AIME / record["hidden_file"], mmap_mode="r", allow_pickle=False)[:len(saved)]
            exact, delta = exact_raw_score(vectors, saved, raw)
            proof.append({"uid": record["item_id"], "rows": len(saved),
                          "hidden_exact": bool(np.array_equal(vectors, expected)),
                          "raw_exact": exact, "max_raw_delta": delta})
        legacy.write_json(output / f"gpu_{gpu}_gate.json", proof)
        require(all(r["hidden_exact"] and r["raw_exact"] for r in proof),
                f"GPU {gpu} failed the archived hidden gate")
        print("AIME_BACKFILL_GATE_PASSED", gpu, proof, flush=True)
        for uid in pending:
            record = archive[uid]
            started = time.perf_counter()
            saved = record["scores"]
            print("AIME_BACKFILL_START", gpu, uid, len(saved), saved[-1]["t"], flush=True)
            reconstructed = forward_saved(torch, model, record, [s["t"] for s in saved])
            exact, delta = exact_raw_score(reconstructed, saved, raw)
            if not exact:
                legacy.write_json(output / "failures" / f"{uid}.json",
                                  {"gpu": gpu, "raw_exact": False, "max_raw_delta": delta})
                raise ValueError(f"{uid}: L36 score mismatch, max absolute delta {delta}")
            count = transfer.save_hidden(np, output / "hidden" / f"{uid}.npy", list(reconstructed), require)
            legacy.write_json(output / "checks" / f"{uid}.json", {
                "item_id": uid, "raw_scores_exact": exact, "score_rows": count,
                "max_raw_delta": delta, "gpu": gpu,
                "wall_seconds": time.perf_counter() - started,
            })
            print("AIME_BACKFILL_CASE_DONE", gpu, uid, count, flush=True)
    legacy.write_json(output / f"gpu_{gpu}_summary.json", {
        "status": "shard_complete", "gpu": gpu, "new_cases": len(pending),
        "wall_seconds": time.perf_counter() - began,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
    })


def evaluate_full(legacy, team, archive, previous, plan, output):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(legacy.MODEL, local_files_only=True)
    end_id = tokenizer.convert_tokens_to_ids("</think>")
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
           tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    scores = load_frozen_pca(PRIOR / "readout_fold0.npz")
    records, proofs = [], []
    for uid, row in archive.items():
        if uid in previous:
            records.append(previous[uid])
            continue
        check = transfer.read_json(output / "checks" / f"{uid}.json")
        require(check["item_id"] == uid and check["raw_scores_exact"]
                and check["score_rows"] == len(row["scores"]), "Missing backfill proof")
        vectors = np.load(output / "hidden" / f"{uid}.npy", mmap_mode="r", allow_pickle=False)
        adapted = {**row, "hidden_rows": len(vectors)}
        result = evaluation.evaluate_pair(
            legacy, team, tokenizer, adapted, vectors, plan["raw_tau"], plan["pca_tau"],
            plan["fixed_t"], end_id, eos, scores
        )
        records.append(result)
        proofs.append(check)
    require(len(records) == 60 and len(proofs) == 12
            and sum(c["score_rows"] for c in proofs) == 4801, "Incomplete 60-item PCA evaluation")
    return records, proofs, tokenizer, end_id, eos


def setup_oof_inputs(archive, fixed_rows):
    result = {}
    for scored in fixed_rows:
        uid = scored["item_id"]
        raw = archive[uid]
        base = scored["baseline"]
        reference = {
            "ts": np.asarray([p["t"] for p in raw["scores"]]),
            "think_len": base["reasoning_tokens"], "fin": base["termination"] == "eos",
            "pred": base["answer"]["raw"], "gold": raw["gold"],
            "probes": [{"t": p["t"], "ans": p["parsed"]["raw"]} for p in raw["probes"]],
        }
        raw_scores = np.asarray([p["score"] for p in raw["scores"]])
        pca_scores = np.asarray([p["score"] for p in scored["pca_scores"]])
        require([p["t"] for p in raw["scores"]] == [p["t"] for p in scored["pca_scores"]],
                "AIME scores are not on a shared grid")
        result[uid] = {"reference": reference, "raw": raw_scores, "pca": pca_scores,
                       "pca_rows": scored["pca_scores"]}
    return result


def oof_calibration(legacy, team, archive, fixed_rows, tokenizer, end_id, eos):
    upstream = import_module("quartile_paired")
    profiles = setup_oof_inputs(archive, fixed_rows)
    uids = list(profiles)
    fold_ids = np.array_split(np.random.default_rng(FOLD_SEED).permutation(len(uids)), 5)
    splits, evaluated = [], {}
    for number, heldout in enumerate(fold_ids):
        tests = {uids[i] for i in heldout}
        training = [uid for uid in uids if uid not in tests]
        ex = [profiles[uid]["reference"] for uid in training]
        cfg = {"fold": number, "train_ids": training, "test_ids": sorted(tests)}
        fixed_candidates = list(range(128, max(r["think_len"] for r in ex) + 1, 128))
        fixed_t = upstream.pick_best(ex, TARGET, fixed_candidates, lambda data, t: [t] * len(data))
        cfg["fixed_t"] = fixed_t
        cfg["fixed_training_saving"] = upstream.evaluate(ex, [fixed_t] * len(ex))[0]
        for kind in ("raw", "pca"):
            scores = [profiles[uid][kind] for uid in training]
            grid = np.quantile(np.concatenate(scores), np.linspace(0.01, 0.999, 120)).tolist()
            tau = upstream.pick_best(ex, TARGET, grid,
                                     lambda rows, cut: upstream.rule_stops(rows, scores, cut))
            saved, _ = upstream.evaluate(ex, upstream.rule_stops(ex, scores, tau))
            cfg[f"{kind}_tau"] = tau
            cfg[f"{kind}_training_saving"] = saved
        splits.append(cfg)

        for uid in sorted(tests):
            raw = archive[uid]
            pair = {"item_id": uid, "fold": number}
            for scored, tau, tag, policy in (
                (raw["scores"], cfg["raw_tau"], "raw", "raw_l36"),
                (profiles[uid]["pca_rows"], cfg["pca_tau"], "pca", "pca256_l36"),
            ):
                trace = legacy.summarize_cap(tokenizer, team, {**raw, "scores": scored},
                                             CAP, tau, fixed_t, end_id, eos)
                pair.update(baseline=trace["policies"]["baseline"], fixed_t=trace["policies"]["fixed_t"])
                pair[policy] = trace["policies"]["l36"]
                pair[f"{tag}_timing"] = transfer.commit_timing(trace, raw["probes"])
            require(uid not in evaluated, "Duplicate AIME test case across folds")
            evaluated[uid] = pair
    require(set(evaluated) == set(archive), "OOF AIME coverage is incomplete")
    pairs = [evaluated[uid] for uid in archive]
    fixed = [row["fixed_t"] for row in pairs]
    gt = Counter(str(row["gt_correct"]) for row in fixed)
    baseline = [row["baseline"] for row in pairs]
    stats = evaluation.summarize(pairs)
    stats["fixed_t"] = {
        "gt": {"true": gt["True"], "false": gt["False"], "unknown": gt["None"]},
        "reasoning_saving": 1 - sum(p["reasoning_tokens"] for p in fixed)
        / sum(p["reasoning_tokens"] for p in baseline),
        "net_saving": 1 - sum(p["accounted_tokens"] for p in fixed)
        / sum(p["accounted_tokens"] for p in baseline),
    }
    return {"scope": "exploratory AIME out-of-fold threshold calibration; frozen detector weights",
            "folds": splits, "cases": pairs, "summary": stats}


def finish(output, legacy, team, archive, old_pairs, plan):
    start = time.perf_counter()
    fixed, proof, tokenizer, end, eos = evaluate_full(legacy, team, archive, old_pairs, plan, output)
    oof = oof_calibration(legacy, team, archive, fixed, tokenizer, end, eos)
    stats = evaluation.summarize(fixed)
    exact = sum(row["score_rows"] for row in proof)
    result = {"status": "aime_pca_60_complete", "n": len(fixed), "cap": CAP,
              "backfilled_cases": len(proof), "exact_backfilled_l36_scores": exact,
              "math_thresholds": {"raw": plan["raw_tau"], "pca": plan["pca_tau"]},
              "math_fixed": stats, "aime_oof": oof["summary"],
              "cpu_wall_seconds": time.perf_counter() - start,
              "gpu": {str(gpu): transfer.read_json(output / f"gpu_{gpu}_summary.json")
                      for gpu in DEVICES}}
    legacy.write_json(output / "cases.json", fixed)
    legacy.write_json(output / "aime_oof_calibration.json", oof)
    legacy.write_json(output / "summary.json", result)
    lines = ["AIME 32k · L36 raw / PCA256 · 60문항", "=" * 80,
             f"CPU {result['cpu_wall_seconds']:.1f}초 · GPU 5/6 · 정확히 재현한 L36 점수 {exact}",
             "보정 조건           정책            GT 정답/오답/미확정   추론 절감   순 절감   발화"]
    for label, report in (("MATH 고정", stats), ("AIME 5-fold", oof["summary"])):
        for key in ("raw_l36", "pca256_l36", "fixed_t"):
            if key not in report:
                continue
            row = report[key]
            gt = row["gt"]
            lines.append(f"{label:<18} {key:<16} {gt['true']}/{gt['false']}/{gt['unknown']}"
                         f"                  {row['reasoning_saving']:7.2%}     {row['net_saving']:7.2%}"
                         f"    {row.get('fired_count', '-')}")
    lines.extend(["", "AIME 보정은 동일 벤치마크의 held-out fold를 평가한 탐색 결과다.",
                  "문항별 GT 정오·자연 완주 답 동치·예산 기준 답 동치는 JSON에 따로 기록했다."])
    log_path = output / "qp_L36_AIME_PCA256_60_v1.log"
    with log_path.open("w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("AIME_PCA_60_COMPLETE", output / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare", "worker", "finish"))
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--output-dir", default=OUTPUT, type=Path)
    args = parser.parse_args()
    legacy, team, raw, archive, previous, plan = load_config()
    root = args.output_dir
    if args.stage == "prepare":
        root.mkdir(exist_ok=False)
        for directory in ("hidden", "checks", "failures"):
            (root / directory).mkdir()
        legacy.write_json(root / "plan.json", plan)
        print("AIME_BACKFILL_PREPARED", json.dumps(plan["jobs"]), flush=True)
        return
    require(transfer.read_json(root / "plan.json") == plan, "Stored backfill plan has changed")
    if args.stage == "worker":
        gpu_worker(args.gpu, root, legacy, raw, archive, plan)
    else:
        finish(root, legacy, team, archive, previous, plan)


if __name__ == "__main__":
    main()
