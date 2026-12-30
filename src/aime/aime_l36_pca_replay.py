"""Replay the team v6 L36+PCA256 detector on archived AIME hidden states."""

import argparse
from collections import Counter
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

import aime_l36_transfer as transfer


TEAM = Path(__file__).resolve().parents[2]
PREVIOUS = TEAM.parent / "early_stopping"
AIME = Path("/home2/yejin/aime_l36_transfer32k_001")
OUTPUT = Path("/home2/yejin/aime_l36_pca_replay_001")
TARGET = 0.30
CAP = 32768
WINDOW = 12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_training(team, rows, hidden, ex_ids, positions, holdout):
    commits = team.commit_of([rows[ex_id] for ex_id in sorted(rows)])
    holdout_set = set(holdout)
    require(sum(c is not None for c in commits.values()) == 392, "Team commit labels changed")
    norms = np.empty(len(hidden), dtype=np.float32)
    for start in range(0, len(hidden), 20000):
        block = hidden[start:start + 20000].astype(np.float32)
        norms[start:start + len(block)] = np.sqrt((block * block).sum(axis=1))
    require(not (norms > 10 * float(np.median(norms))).any(),
            "L36 extreme row count differs from the v6 log")

    blocks, problem_ids = [], []
    for ex_id in sorted(rows):
        commit = commits[ex_id]
        if ex_id in holdout_set or commit is None:
            continue
        indices = np.flatnonzero(ex_ids == ex_id)
        point = int(np.searchsorted(positions[indices], commit))
        if point < WINDOW or point + WINDOW > len(indices):
            continue
        start, end = indices[point - WINDOW], indices[point + WINDOW - 1] + 1
        if end - start != 2 * WINDOW:
            continue
        blocks.append(hidden[start:end].astype(np.float32))
        problem_ids.append(ex_id)
    features = np.concatenate(blocks)
    labels = np.tile(np.r_[np.zeros(WINDOW), np.ones(WINDOW)], len(blocks))
    require(features.shape == (5112, 4096) and len(set(problem_ids)) == 213,
            f"Expected v6 fold 0 training rows, found {features.shape}")
    return features, labels, problem_ids


class Readout:
    def __init__(self, features, labels):
        self.standard = StandardScaler().fit(features)
        standardized = self.standard.transform(features)
        self.pca = PCA(n_components=256, random_state=0).fit(standardized)
        projected = self.pca.transform(standardized)
        self.post_standard = StandardScaler().fit(projected)
        self.ridge = RidgeClassifierCV(alphas=(1e1, 1e2, 1e3, 1e4, 1e5)).fit(
            self.post_standard.transform(projected), labels
        )
        self.explained = float(self.pca.explained_variance_ratio_.sum())
        require(self.ridge.alpha_ == 1000 and round(100 * self.explained, 1) == 70.5,
                f"Team fold 0 log mismatch: alpha={self.ridge.alpha_}, PCA variance={self.explained}")

    def score(self, matrix):
        standardized = self.standard.transform(matrix.astype(np.float32))
        scores = self.ridge.decision_function(self.post_standard.transform(self.pca.transform(standardized)))
        require(np.isfinite(scores).all(), "Nonfinite PCA detector score")
        return scores

    def save(self, path):
        with path.open("xb") as stream:
            np.savez(stream, layer=np.array(36), k=np.array(256), alpha=np.array(self.ridge.alpha_),
                     mean=self.standard.mean_, scale=self.standard.scale_,
                     pca_components=self.pca.components_, pca_mean=self.pca.mean_,
                     post_mean=self.post_standard.mean_, post_scale=self.post_standard.scale_,
                     ridge_coef=self.ridge.coef_, ridge_intercept=self.ridge.intercept_)


def calibrate(team, source, hidden, ex_ids, positions, heldout, readout):
    examples, scores = [], []
    for ex_id in heldout:
        raw = source[ex_id]
        selected = np.flatnonzero(ex_ids == ex_id)
        ts = positions[selected]
        require(len(ts) and (np.diff(ts) > 0).all() and raw["probes"],
                f"Invalid MATH calibration rows for {ex_id}")
        row = {"ex_id": ex_id, "ts": ts, "think_len": raw["think_len"],
               "fin": raw["fin"], "pred": raw["pred"], "gold": raw["gold"],
               "probes": sorted(raw["probes"], key=lambda probe: probe["t"])}
        examples.append(row)
        scores.append(readout.score(hidden[selected]))
    grid = np.quantile(np.concatenate(scores), np.linspace(0.01, 0.999, 120)).tolist()
    tau = float(team.pick_best(examples, TARGET, grid,
                              lambda e, cutoff: team.rule_stops(e, scores, cutoff)))
    stops = team.rule_stops(examples, scores, tau)
    savings, correct = team.evaluate(examples, stops)
    return {"tau": tau, "target_reasoning_saving": TARGET, "actual_reasoning_saving": float(savings),
            "gt_correct": int(np.sum(correct)), "n": len(heldout),
            "holdout_ex_ids": heldout, "threshold_candidates": grid}


def check_archive(legacy, timeline, directory):
    checked = transfer.read_json(directory / "summary.json")
    require(checked["status"] == "aime_l36_transfer_complete" and checked["n"] == 60
            and checked["hidden_cases"] == 48 and checked["hidden_checkpoints"] == 43398,
            "Expected the completed AIME 32k archive")
    plan = transfer.read_json(directory / "plan.json")
    require(plan["problem_ids"] == [item["id"] for item in timeline]
            and plan["caps"][0] == CAP and plan["readout_fold"] == 0, "AIME manifest changed")
    for path, digest in plan["source_sha256"].items():
        require(legacy.sha_file(Path(path)) == digest, f"AIME source changed: {path}")
    return plan


def evaluate_pair(legacy, team, tokenizer, record, hidden, raw_tau, pca_tau,
                  fixed_t, end_id, eos_ids, readout):
    require(hidden.dtype == np.float16 and hidden.shape == (record["hidden_rows"], 4096)
            and len(record["scores"]) == len(hidden) and len(hidden) > 0,
            "Saved hidden rows disagree with score positions")
    saved = record["evaluation"][str(CAP)]
    def simulate(scores, tau):
        result = legacy.summarize_cap(tokenizer, team, {**record, "scores": scores},
                                      CAP, tau, fixed_t, end_id, eos_ids)
        result["commit_timing"] = transfer.commit_timing(result, record["probes"])
        return result

    reference = simulate(record["scores"], raw_tau)
    require(reference == saved, f"Raw L36 did not reproduce for {record['item_id']}")
    hidden_scores = readout.score(hidden)
    scores = [{"t": row["t"], "score": float(value)}
              for row, value in zip(record["scores"], hidden_scores)]
    new = simulate(scores, pca_tau)
    require(new["policies"]["baseline"] == reference["policies"]["baseline"]
            and new["policies"]["fixed_t"] == reference["policies"]["fixed_t"]
            and new["commit_timing"]["status"] == reference["commit_timing"]["status"]
            and new["commit_timing"]["commit_t"] == reference["commit_timing"]["commit_t"],
            "Changing readout changed a reference answer or oracle label")
    return {"item_id": record["item_id"], "hidden_rows": len(hidden),
            "baseline": reference["policies"]["baseline"], "raw_l36": reference["policies"]["l36"],
            "pca256_l36": new["policies"]["l36"],
            "raw_timing": reference["commit_timing"], "pca_timing": new["commit_timing"],
            "pca_scores": scores}


def summarize(rows):
    response = {}
    base = [r["baseline"] for r in rows]
    base_reasoning = sum(row["reasoning_tokens"] for row in base)
    base_net = sum(row["accounted_tokens"] for row in base)
    response["baseline"] = {str(k): sum(p["gt_correct"] is v for p in base)
                            for k, v in (("correct", True), ("wrong", False), ("unknown", None))}
    for name, key in (("raw_l36", "raw_timing"), ("pca256_l36", "pca_timing")):
        policies = [row[name] for row in rows]
        timing = [r[key] for r in rows]
        observed = [r for r in timing if r["commit_t"] is not None]
        offsets = [r["delay_tokens"] for r in observed if r["delay_tokens"] is not None]
        stats = {
            "n": len(rows), "known_commit": len(observed),
            "fired_count": sum(r["detector_fire_t"] is not None for r in timing),
            "known_commit_relation": dict(Counter(r["relation"] for r in observed)),
            "median_signed_offset_tokens": statistics.median(offsets) if offsets else None,
            "median_absolute_offset_tokens": statistics.median(map(abs, offsets)) if offsets else None,
            "n_offsets": len(offsets),
            "reasoning_saving": 1 - sum(p["reasoning_tokens"] for p in policies) / base_reasoning,
            "net_saving": 1 - sum(p["accounted_tokens"] for p in policies) / base_net,
        }
        for report_key, field in (("gt", "gt_correct"), ("eq_natural", "equivalent_to_natural_full"),
                                  ("eq_cap_reference", "equivalent_to_baseline")):
            stats[report_key] = {k: sum(p[field] is v for p in policies)
                                 for k, v in (("true", True), ("false", False), ("unknown", None))}
        response[name] = stats

    changed = []
    for row in rows:
        original, pca = row["raw_l36"], row["pca256_l36"]
        if original["gt_correct"] is not pca["gt_correct"]:
            changed.append({"uid": row["item_id"], "raw": original["gt_correct"],
                            "pca": pca["gt_correct"], "raw_answer": original["answer"],
                            "pca_answer": pca["answer"]})
    response["paired_gt_changes"] = changed
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    require(args.output_dir.parent.is_dir() and not args.output_dir.exists(),
            "Use a fresh output directory")
    started = time.perf_counter()
    sys.path.insert(0, str(PREVIOUS))
    legacy = import_module("diagnostics.aime_l36_eval")
    math = import_module("diagnostics.aime_l36_calibration")
    from transformers import AutoTokenizer

    probed, items, previous, _ = legacy.load_inputs()
    plan = check_archive(legacy, items, AIME)
    require(plan["tau"] == previous["tau"] and plan["fixed_t"] == previous["fixed_t"],
            "Frozen raw L36 and AIME archive parameters disagree")
    sys.path.insert(0, str(TEAM / "src"))
    team = import_module("quartile_paired")
    require(team.GRADER == "grade2.eq_math2", "Expected the team grader")
    raw_math = math.read_rows()
    hidden, ex_ids, ts = team.load_layer(str(math.ROWS), 36)
    heldout = math.holdout_ids(raw_math, ex_ids)
    require(heldout == previous["calibration_ex_ids"], "Raw and PCA calibrations would use different problems")
    train, labels, training_ids = build_training(team, raw_math, hidden, ex_ids, ts, heldout)
    readout = Readout(train, labels)
    del train
    print("AIME_PCA_FIT", len(labels), readout.ridge.alpha_, readout.explained, flush=True)
    calibration = calibrate(team, raw_math, hidden, ex_ids, ts, heldout, readout)
    del hidden
    print("AIME_PCA_CALIBRATED", calibration["tau"], calibration["actual_reasoning_saving"], flush=True)

    tokenizer = AutoTokenizer.from_pretrained(legacy.MODEL, local_files_only=True)
    end_id = tokenizer.convert_tokens_to_ids("</think>")
    eos_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
               tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    output_rows, no_hidden = [], []
    for item in items:
        uid = item["id"]
        record = transfer.read_json(AIME / "results" / f"{uid}.json")
        require(record["item_id"] == uid and record["gold"] == item["answer"],
                "AIME archive ID or GT changed")
        if record["hidden_file"] is None:
            no_hidden.append(uid)
            continue
        vectors = np.load(AIME / record["hidden_file"], allow_pickle=False, mmap_mode="r")
        output_rows.append(evaluate_pair(legacy, probed, tokenizer, record, vectors,
                                         previous["tau"], calibration["tau"], previous["fixed_t"],
                                         end_id, eos_ids, readout))
    require(len(output_rows) == 48 and len(no_hidden) == 12
            and sum(r["hidden_rows"] for r in output_rows) == 43398,
            "Expected all archived hidden states on the same 48 cases")
    summary = {
        "status": "aime_l36_pca_cpu_replay_complete", "aime_n": 48, "aime_cap": CAP,
        "excluded_no_hidden": no_hidden, "aime_source": str(AIME),
        "fit": {"layer": 36, "fold": 0, "seed": 0, "pca_components": 256, "ridge_alpha": 1000,
                "training_rows": len(labels), "training_problem_ids": training_ids,
                "pca_explained_variance": readout.explained},
        "math_calibration": calibration,
        "raw_math_calibration": {"tau": previous["tau"], "n": previous["calibration_problem_count"],
                                 "actual_reasoning_saving": previous["detector"]["reasoning_token_saving"]},
        "results": summarize(output_rows), "cpu_wall_seconds": time.perf_counter() - started,
        "versions": {k: version(k) for k in ("numpy", "scikit-learn", "transformers")},
        "sha256": {str(p): legacy.sha_file(p) for p in (Path(__file__), AIME / "plan.json",
                     AIME / "summary.json", Path(team.__file__), legacy.MATH_CALIBRATION,
                     TEAM / "results/deploy/qp_v6_pca256_L36.log")},
    }
    args.output_dir.mkdir()
    readout.save(args.output_dir / "readout_fold0.npz")
    legacy.write_json(args.output_dir / "cases.json", output_rows)
    legacy.write_json(args.output_dir / "summary.json", summary)
    print("AIME_PCA_CPU_COMPLETE", args.output_dir / "summary.json", flush=True)


if __name__ == "__main__":
    main()
