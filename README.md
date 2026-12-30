# Reasoning LLM Early Stop

Reasoning models often keep generating long after their answer has settled.
This project reads "the answer has settled" from hidden states with a **learned linear detector**, then checks each firing with a **verifier**.
If the check passes, generation stops. If it fails, the KV cache is rolled back and generation continues (**reversible stopping**).

- **Model:** Qwen3-8B (thinking mode, greedy decoding)
- **Benchmarks:** MATH-500 (`max_new` 8,192) for training and evaluation, AIME-150 (`max_new` 32,768) for transfer
- **Status:** research code. Detectors and verifiers are evaluated **offline**, by replaying stored generations. The full loop below does not run live yet.

```
paragraph boundary ──▶ ① Fire     detector score > 0 ?  (otherwise keep generating)
                       ② Close    fork the cache, append "\n</think>\n\nFinal Answer: \boxed"
                       ③ Read     decode the answer (about 16 tokens per firing)
                       ④ Verify   is the answer settled?  (clean confidence, or KL under V-cache noise)
                       ⑤ Pass → stop and output the answer
                          Fail → roll back (cache.crop) and keep generating
```

| Component | Role |
|---|---|
| Detector | Decides **when** to check. Linear, reads the hidden state only, adds no forward pass. |
| Verifier | Decides whether it is **safe** to stop. |
| Rollback | Bounds the cost of a wrong firing to one answer read. |

---

## Key definitions

**Probe.** A forced early answer: the think block is closed at a paragraph boundary and the answer is read. The main generation is not affected.

**Commit.** The first probe from which the answer stays equal to the model's *own* final answer until the end. It does not depend on the gold answer.

**Problem groups**

| Group | Meaning |
|---|---|
| A | Finished, and has a commit point |
| B | Cut off at the token limit |
| C | Finished, but the last probe answer differs from the final answer |

**Detector threshold.** The detector is trained with −1 before commit and +1 after, so the class midpoint is 0. The rule is always **score > 0**. The threshold is never tuned to a target saving or a number of checks. To suppress single-row spikes, the score is aggregated over recent rows (mean of the last 8 rows, or 4 positive rows in a row).

> `quartile_paired.py` and the scripts that read its `stops_*.json` files are older. They choose a threshold τ for a target saving (`--targets`) and are kept for comparison.

**Detector variants**

| Name | Training rows | Position handling |
|---|---|---|
| `s1` | 12 rows before and after commit | None |
| `label3` | All rows with a usable label, weighted per problem | None (reads position) |
| `posbal` | Same as `label3` | Positive and negative weights balanced within 10 relative-position bins |
| LEACE | Same as `label3` | Relative position erased linearly from the features |
| Conditional LEACE | Same as `label3` | Relative position erased separately within pre-commit and post-commit rows |

**Verifiers**

| Name | Passes when | Notes |
|---|---|---|
| Clean confidence | log(1 − p) ≤ −12, where p is the probability of the answer's first tokens | No extra forward pass. −14 is *stricter*, −10 is *looser*. |
| KL | KL between clean and noise-perturbed answer distributions ≤ 8.34e-8 (cell `18\|2`: layer 18, noise scale 2) | Needs extra forward passes. Measured with the old readout phrase. |

**Baseline.** Always compare with a periodic checker (check every *k* paragraphs, no detector) that uses a similar number of checks.

---

## Repository layout

```
.
├── README.md
├── environment.yml          # conda environment (Python version only)
├── requirements-lock.txt    # pinned Python packages
├── src/                     # all scripts; they import each other from this folder
├── results/                 # small outputs only (logs, json, npz)
│   ├── collect/  detector/  deploy/  vnoise/
│   └── groups/   attn/      transfer/  diagnose/
├── data/                    # NOT in git (see "Data")
└── legacy/                  # NOT in git
```

`src/` is kept flat on purpose. Scripts import each other by file name (`from grade2 import ...`), and Python looks in the folder of the script being run, so `python src/xxx.py` works without any path setup.

| Step | Script | What it does |
|---|---|---|
| Collect | `run_commit_math.py` | Generate, probe, and dump hidden states (GPU) |
| | `reread_boxed.py` | Re-read stored generations with the new readout phrase and dump all 36 layers (GPU) |
| Grading and labels | `grade2.py` | Graders `eq_math2` and `eq_math3` |
| | `check_grader3.py` | Checks `eq_math3` for false matches |
| | `group_subdivide.py` | Splits problems into groups A/B/C and subgroups |
| | `oracle_pointwise.py` | Upper bound on token saving |
| | `label_shift.py`, `window_fit.py` | Label and window-size diagnostics |
| Detector signal | `probe_commit.py` | Tests whether hidden states carry a commit signal, against fake commits |
| | `pos_auc.py` | How much a detector score depends on position |
| | `ac_overlap.py` | Overlap between group A and group C hidden states |
| Stopping rules (tuned τ) | `quartile_paired.py` | Paired evaluation within length quartiles |
| | `combine_stops.py`, `combine_time.py` | Combine two scores, or a score with elapsed tokens |
| | `loss_audit.py`, `diagnose_stop.py` | Why stopping loses accuracy |
| Stopping rules (score > 0) | `zero_rule.py` | Fixed zero threshold with pooling over time |
| | `loss_velocity.py` | Loss breakdown and hidden-state velocity features |
| | `vector_pool.py` | Pools several detectors into one decision |
| | `vector_len.py` | Also erases chain length |
| | `leace_dim.py` | LEACE with different PCA sizes, or no PCA |
| | `leace_layers.py` | Conditional LEACE without PCA on every layer |
| Verifier | `vnoise_pretest.py`, `vnoise_sep.py` | Sensitivity checks for V-cache noise |
| | `vnoise_curve.py` | KL and confidence at every probe point (GPU) |
| | `verify_cost.py` | Number of verifier calls per problem |
| Transfer | `transfer_aime.py` | Apply the MATH detector to AIME unchanged |
| Attention | `attn_commit.py`, `attn_commitpt.py`, `attn_pt_analyze.py`, `attn_pt_heads.py` | Do later tokens attend to the commit point? |

Each script's docstring gives its question, criteria, and exact command.

---

## Setup

```bash
conda env create -f environment.yml
conda activate cot-quant
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

Main versions: Python 3.10, `torch` 2.6.0 (CUDA 12.4), `transformers` 4.57.3, `scikit-learn` 1.7.2, `sympy` 1.13.1.
Model weights are read from the Hugging Face cache (`Qwen/Qwen3-8B`).

---

## Data

Data files are not in git. Link the shared folder on the server:

```bash
ln -s <SHARED_PATH>/data data        # TODO: fill in the shared path
```

The MATH-500 problems are downloaded from Hugging Face (`HuggingFaceH4/MATH-500`) when no `--data-file` is given or the file does not exist.

### MATH-500

| File | Contents | Size |
|---|---|---|
| `sig_para500.jsonl` | 500 generations: `text`, `pred`, `gold`, `fin`, `think_len`, `probes`, `probes_arms`, ... | |
| `sig_para500.jsonl.h.f16` | Hidden states `[104676, 6, 4096]`, fp16, layers 9, 18, 27, 31, 35, 36 | 5.1 GB |
| `sig_para500_boxed.jsonl` | The same generations, with probes re-read using the new phrase (498 problems) | |
| `sig_para500_boxed.jsonl.h.f16` | Hidden states `[104085, 36, 4096]`, fp16, layers 1 to 36 | 31 GB |
| `sig_para500_boxed.jsonl.conf.jsonl` | Per-token answer probabilities and top-5 candidates. A copy is in `results/collect/`. | 10 MB |
| `*.meta.jsonl` | `ex_id` and `t` for each dump row | |
| `*.dumpinfo.json` | Layers stored in the dump | |

- Scripts find the dump, meta, and dumpinfo files by appending the suffix to the `.jsonl` path. **Keep them in the same folder.**
- Hidden states are saved every 32 tokens and at every paragraph boundary (`\n\n`). The median gap between rows is 18 tokens.
- Problems 120 and 269 are missing from the `boxed` files because re-tokenizing their stored text does not reproduce the original token positions.

### Readout phrase

| | Phrase ends with | Full-generation accuracy | A / B / C |
|---|---|---|---|
| Old | `\boxed{` | 93.2% | 396 / 94 / 8 |
| New | `\boxed` | 94.6% | 402 / 94 / 2 |

(Same 498 problems, grader `eq_math3`.)

Qwen3 has single tokens such as `{-`, `{\`, and `{(`. If the phrase already contains `{`, the model cannot start negative numbers, fractions, or tuples the way it normally does. The new phrase lets the model write `{` itself. **Use the `boxed` files for new experiments.** `run_commit_math.py` still collects with the old phrase, so run `reread_boxed.py` after it.

### AIME-150

Pass the folder with `--aime-dir <AIME_DIR>`. It must contain `aime_greedy.jsonl`, `hidden_index.json`, and `hidden/<ex_id>.npy`. Only layer 36 is available.

---

## Usage

Run everything from the repository root.

- **Set `CAVES_GRADER=eq_math3`.** The default is still `eq_math2`, which gives slightly different labels and does not match the current results.
- Use `python -u` when piping to `tee`. Otherwise the output is buffered and the run looks frozen.

### 1. Collect (GPU)

```bash
python -u src/run_commit_math.py --model Qwen/Qwen3-8B --n 500 \
  --probe-mode para --para-min-chars 300 --arms A,B,C,D \
  --signals --sig-every 32 --dump-hidden --dump-layers 9 18 27 31 35 36 \
  --out data/sig_para500.jsonl | tee results/collect/para500.log
```

Self-tests T1 to T7 run first. T4 checks that probing does not change the main generation.
A probe is taken at the first `\n\n` after at least 300 characters since the last probe, or after 1,200 characters if there is no boundary.

### 2. Re-read with the new phrase and dump all layers (GPU)

```bash
# Smoke test on 3 problems
python -u src/reread_boxed.py --model Qwen/Qwen3-8B --src data/sig_para500.jsonl \
  --n 3 --out data/smoke_boxed.jsonl

# Full run (needs about 31 GB of disk; add --resume to continue an interrupted run)
python -u src/reread_boxed.py --model Qwen/Qwen3-8B --src data/sig_para500.jsonl \
  --out data/sig_para500_boxed.jsonl | tee results/collect/para500_boxed.log

# Summary (CPU)
CAVES_GRADER=eq_math3 python src/reread_boxed.py --analyze data/sig_para500_boxed.jsonl
```

Nothing is generated again. The script first checks that the old phrase reproduces the stored answers and hidden states, and stops if it does not.

### 3. Detectors with a fixed zero threshold

```bash
# PCA size vs. no PCA, on MATH and AIME (CPU)
CAVES_GRADER=eq_math3 python -u src/leace_dim.py data/sig_para500.jsonl \
  --aime-dir <AIME_DIR> | tee results/diagnose/leace_dim.log

# Every layer, new labels, clean-confidence verifier (GPU, about 4 GB; add --resume to continue)
CAVES_GRADER=eq_math3 python -u src/leace_layers.py data/sig_para500_boxed.jsonl \
  | tee results/diagnose/leace_layers.log
```

### 4. KL verifier measurements (GPU)

```bash
python -u src/vnoise_curve.py --model Qwen/Qwen3-8B --out data/sig_para500.jsonl \
  --save results/vnoise/vnoise_curve.jsonl --resume | tee results/vnoise/vnoise_curve.log
```

Use the same problem file and `--data-n` as in collection. `--dry-run` checks the inputs without loading the model.

### 5. Detectors with a tuned τ (CPU, for comparison)

```bash
# s1
CAVES_GRADER=eq_math3 python -u src/quartile_paired.py data/sig_para500.jsonl \
  --layer 36 --pca 256 --targets 0.3,0.5 --no-diag \
  --kl results/vnoise/vnoise_curve.jsonl --kl-cell "18|2" \
  --dump-stops results/deploy/stops_L36_g3_{tgt}.json | tee results/deploy/qp_L36_g3.log
```

| Variant | Add these options |
|---|---|
| `label3` | `--label3` |
| `posbal` | `--label3 --label3-weight posbal` |
| LEACE | `--label3 --erase rel` |

Change the `--dump-stops` and log names for each variant so that earlier results are not overwritten.

### 6. Commit signal test (CPU)

```bash
python -u src/probe_commit.py data/sig_para500.jsonl --layers 18 27 36 --K 12 \
  --nnull 100 --drop-extreme 10 | tee results/detector/base.log
```

Compare **Δ = real AUC − mean fake-commit AUC**, not the raw AUC. A detector that only reads position also scores above 0.5 on fake commits.

---

## Pitfalls

- **Qwen3 has two end tokens.** `tok.eos_token_id` and the token that actually ends a turn (`<|im_end|>`) can differ. Check both, or every problem runs to the token limit.
- **`hidden_states[-1]` is already after `model.norm()`.** Do not normalize it again.
- **Layer L in the dump is the output of `model.layers[L-1]`.** Layer 36 is taken after the final norm.
- **Remove rows with extreme norms** before computing covariance, PCA, or k-means on raw hidden states. A few massive-activation dimensions can dominate everything.
- **Position is a shortcut.** Commit points cluster late in the chain, so a detector can score well by reading progress alone. Report position-controlled or within-problem AUC.
- **Different `--n` means different problems.** If `--n` is smaller than the dataset, the problems are shuffled first. Use a different `--out` name.
- **Check token counts when re-tokenizing stored text.** The result can differ from the generated tokens by a few positions.
- **`sdpa` and `eager` attention diverge** within a few hundred steps. Take probes and signals from the same run.
- **`\frac` and `\dfrac` are the same answer.** Do not count the split between them as low confidence.

---

## Conventions

- **Never commit** `data/`, `legacy/`, or dump files (`*.f16`, `*.f32`). They stay in the history even after deletion. Run `git status` before each commit.
- **Never commit API keys** or other secrets.
- Save logs under `results/<step>/`, and keep the exact command in the script's docstring.
- When changing shared code (`probe_commit.py`, `quartile_paired.py`), the output **without new options must stay the same**. Compare with an existing log.
- Write the hypothesis and the pass/fail criteria **before** running an experiment.
- Every results table must state the threshold rule, its value, and which verifier was used.
