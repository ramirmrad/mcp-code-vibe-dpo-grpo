# Post-training LLMs to write small MCP servers: DPO vs. GRPO

Two small post-training studies that try to make open LLMs write better Model Context Protocol (MCP) server code, as judged by unit tests and an LLM judge: offline preference optimization (DPO) in `dpo/` and online, multi-turn reinforcement learning (GRPO-style) in `grpo/`.

They are sibling studies of the same problem, done in parallel in late 2025. They share the task definitions, the test harness and a set of human seed labels (`mcp_vibe/`). They differ in how the training signal is used. DPO fine-tunes on fixed pairs labelled by a judge, while GRPO samples refinement trajectories from the current policy and scores them with a judge-based reward.

## TL;DR

**DPO study (recorded run, 2025-12-05).** LoRA DPO on Llama-3.1-8B-Instruct, using 64 preference pairs labelled by Qwen2.5-7B-Instruct.

| Stage | Measurement | Result |
|---|---|---|
| Judge calibration | Qwen2.5-7B agreement with 8 hand-labelled seed pairs | 8/8, Cohen's κ = 1.0 |
| Preference data | Pairs where the Qwen judge preferred Llama-3.1-8B over TinyLlama-1.1B | 59/64 |
| Preference data | Completions whose extracted code compiles (TinyLlama / Llama-3.1-8B) | 46/64 / 47/64 |
| DPO training | Training loss at step 10 → step 400 (50 epochs, 2 h 50 min on one A100) | 0.673 → 0.170 |
| Evaluation | Comparisons where CodeGemma-7B (a different judge) preferred the DPO policy over TinyLlama | 20/20 |
| Evaluation | Unit tests passed (DPO policy / TinyLlama) | 0/20 / 0/20 |

![DPO training loss](results/figures/dpo_training_loss.png)

How to read these numbers:

- **The 20/20 is a comparison against TinyLlama, not against the untrained Llama-3.1-8B.** The training judge already preferred untrained Llama-3.1-8B over TinyLlama in 59 of 64 pairs, so this evaluation does not isolate the effect of DPO. No evaluation against the base model was run.
- **The unit tests gave no signal.** Two harness bugs (see [Known issues](#known-issues)) made the tests fail even for correct code. Every training pair and every evaluation comparison was decided by the judge with both sides marked as failing.
- **Training and evaluation use the same two task prompts.** There is no held-out task. The falling loss shows the model fitting 64 training pairs over 50 epochs, not generalization.
- **The calibration set is small and easy.** The 8 seed pairs are short written descriptions of implementations with hand-assigned test outcomes. In 6 of the 8, the preferred side is the only one marked as passing.

**GRPO study.** The code is complete and runnable (`grpo/run.py`), but the source repository has no saved training logs, metrics or evaluation outputs from a GRPO run. **GRPO results are not recorded.** The study's write-up is in [`paper/paper.pdf`](paper/paper.pdf) and is included unchanged. Its training curves, bar chart and Table 1 are drawn by `paper/figures/generate_figures.py` from values set in that script. They cannot be traced to a saved run, so they are not quoted here.

All DPO numbers above are recomputed from the files in `results/` by `scripts/summarize_results.py`. `results/README.md` says where each file came from.

## Quickstart

CPU only, no model downloads. This runs the harness tests and recomputes the summary from the recorded outputs:

```bash
git clone https://github.com/ramirmrad/mcp-code-vibe-dpo-grpo.git && cd mcp-code-vibe-dpo-grpo
python -m pip install pytest matplotlib
python -m pytest -q tests                 # 6 tests; one is an expected failure on Python <= 3.13
python scripts/summarize_results.py --plot
```

For training and evaluation (Linux, CUDA GPU, Python 3.12):

```bash
python -m pip install -r requirements.txt
huggingface-cli login                     # Llama-3.1-8B-Instruct and CodeGemma-7B are gated models
```

## Repository layout

```
mcp_vibe/            shared by both studies
  tasks.py           the two MCP tasks: prompt, starter code, unit tests
  harness.py         runs a completion against a task's tests; code extraction; style metrics
  seed_library.py    8 hand-labelled seed comparisons used to calibrate the judge
dpo/                 preference-optimization study
  pipeline.py        models, pairwise judge, calibration, data generation, LoRA DPO, evaluation
  run_dpo.py         CLI: calibrate | data | train | eval | all
  analysis.py        plotting, qualitative diffs, Jupyter widget for collecting human labels
grpo/                reinforcement-learning study
  config.py          models and hyperparameters
  models.py          model loading and generation
  judge.py           numeric (1-10) and pairwise LLM judges
  rl_utils.py        reward, multi-turn trajectories, discounted returns, group-normalized advantages
  evaluation_utils.py  GRPO training loop and evaluation
  run.py             CLI: train, then evaluate
  debug_generation.py  generation sanity check
paper/               GRPO write-up (PDF, LaTeX source, figure script), unchanged
results/             recorded DPO outputs (see results/README.md)
scripts/summarize_results.py   recomputes every number in this README
tests/               CPU tests for the shared harness
```

## How to reproduce

### DPO

```bash
python -m dpo.run_dpo calibrate   # Qwen2.5-7B judge vs. 8 seed labels -> artifacts/judge_alignment.json
python -m dpo.run_dpo data        # 32 pairs per task               -> artifacts/preference_dataset.jsonl
python -m dpo.run_dpo train       # LoRA DPO, 50 epochs              -> artifacts/dpo-lora/
python -m dpo.run_dpo eval        # 10 comparisons per task          -> artifacts/evals/eval_stats_*.json
```

The recorded training stage took 2 h 50 min on one A100 (Colab). Times for the other stages were not recorded. Sampling uses temperature 0.4, so a re-run will produce a different dataset and different numbers. To train on the recorded dataset instead of generating a new one, use `python -m dpo.run_dpo train --dataset results/dpo/preference_dataset.jsonl`.

### GRPO

```bash
python -m grpo.run --epochs 50 --trajectories 3 --turns 5 --samples-per-task 1
```

This writes per-epoch metrics, sampled trajectories, checkpoints and `run_summary.json` under `artifacts/metaspatial-run/`. No runtime was recorded for this study.

## Method details

Both studies use the same two tasks. One is a read-only `FileSystemMCPServer` over an in-memory file map (`list_files`, `read_file`). The other is a `PortfolioMCPServer` (`add_asset`, `remove_asset`, `net_exposure`, `summary`). Each task has a prompt, starter code with unimplemented methods, and a small unit-test function.

### DPO (`dpo/`)

| | |
|---|---|
| Baseline generator | TinyLlama-1.1B-Chat. It produces "Attempt A" in every pair and every evaluation comparison. It is a weak baseline, **not** the DPO reference policy. |
| Policy | Llama-3.1-8B-Instruct, loaded in 4-bit NF4 (double quantization, bf16 compute) |
| DPO reference policy | `DPOTrainer(ref_model=None, peft_config=...)`: TRL uses the same base model with the LoRA adapter disabled, i.e. frozen Llama-3.1-8B-Instruct |
| Training judge | Qwen2.5-7B-Instruct (4-bit). Pairwise prompt with a 4-criterion rubric (correctness, safety and error handling, clarity, structure), 2 few-shot examples, test results for both sides. Greedy decoding, repetition penalty 1.7. Defaults to "Attempt A" if no verdict can be parsed. |
| Calibration | Accuracy and Cohen's κ of the judge against the 8 seed labels in `mcp_vibe/seed_library.py` |
| Preference data | 32 samples per task. Each pair is TinyLlama vs. Llama-3.1-8B on the same prompt; the judge's pick is `chosen`. |
| LoRA | r = 32, α = 64, dropout 0.05, PEFT's default target modules for Llama (`q_proj`, `v_proj`) |
| DPO | β = 0.05, learning rate 3e-6, batch 4 × gradient accumulation 2, 50 epochs (400 steps on 64 pairs), `paged_adamw_8bit`, gradient checkpointing |
| Evaluation | 10 samples per task. DPO policy vs. TinyLlama on the training prompts, judged by CodeGemma-7B-it with the same rubric prompt, plus unit tests |

### GRPO (`grpo/`)

| | |
|---|---|
| Policy | Qwen2.5-Coder-3B-Instruct, full fine-tuning in bf16 |
| Reference policy (KL term) | The same checkpoint, frozen, loaded in 4-bit |
| Judge | Qwen3-4B-Instruct-2507 (4-bit). Scores one attempt from 1 to 10 on the same four criteria; the score is divided by 10. Greedy decoding with retry prompts; defaults to 5 if no number can be parsed. |
| Reward per turn | 0.3 × (code executes without error) + 0.7 × judge score. Unit tests are off in the reward by default (`MCP_REWARD_USE_UNIT_TESTS`). |
| Rollouts | Per task and epoch: 3 trajectories of 5 turns. Turn 1 answers the task prompt; later turns get the previous code and a one-line feedback string (reward, compiled yes/no) and are asked for an improved version. |
| Return and advantage | Discounted return with γ = 0.9; advantages normalized within each group of 3 trajectories |
| Loss | PPO-style clipped surrogate (ε = 0.2) on the ratio exp(mean token log-prob under the policy − under the reference) of the final turn's code, conditioned on the initial task prompt, plus 0.01 × (log-prob difference)² as a KL-style penalty |
| Optimization | AdamW, learning rate 3e-6, gradient clipping at 1.0, one optimizer step per task per epoch, 50 epochs |
| Evaluation (`run.py`) | Mean discounted reward over multi-turn rollouts of the trained policy, plus pairwise judge comparisons against the reference model using the same Qwen3-4B judge |

## Known issues

These are documented, not fixed, so the code matches what produced the recorded results.

1. **Correct portfolio solutions can fail as "Compile error" on Python ≤ 3.13.** `harness._execute_candidate` runs code in a module that is not registered in `sys.modules`. A `@dataclass` combined with `from __future__ import annotations` (both in the portfolio starter code) then raises `AttributeError: 'NoneType' object has no attribute '__dict__'`. The recorded runs used Python 3.12. In GRPO, the same function computes the compile part of the reward. `tests/test_harness.py` reproduces this as a strict expected failure.
2. **In the recorded DPO run, filesystem tests could not pass.** The notebook's copy of the filesystem test code contained an unescaped `\n` inside a string, which broke indentation (`Test harness error: unexpected indent`). This is fixed in `mcp_vibe/tasks.py`, so a re-run will behave differently on this task.
3. **Judge position is fixed.** The baseline is always "Attempt A" and the candidate always "Attempt B". Positions are never swapped, so position bias is not measured. With greedy decoding, the DPO judge's 3 "self-consistency" votes are identical.
4. **No held-out tasks.** Both studies train and evaluate on the same two prompts.

## Credits and authorship

- **DPO study (`dpo/`):** Rami Ratl Mrad.
- **Shared code (`mcp_vibe/`):** Rami Ratl Mrad wrote the task definitions, test harness and seed labels in the DPO study. The module versions here are Suchir Agarwal's refactor of that code, including the fix to the filesystem test string.
- **GRPO study (`grpo/`):** Suchir Agarwal and Rami Ratl Mrad. In the source repository's history, Suchir wrote the GRPO training loop and loss, the reward and multi-turn rollout code, the numeric judge, the configuration and CLI, and the refactor of the shared code into modules. The model-loading, generation and pairwise-judge code those modules build on came from Rami's DPO code. The authors' write-up credits Rami with setting up the judge and policy models, the inference pipeline and trajectory generation, and Suchir with the reward function and the GRPO training loop.

Both authors were at Stanford University. The multi-turn formulation in `grpo/` follows the MetaSpatial framework for multi-turn RL refinement, and the group-relative objective follows GRPO (Shao et al., 2024, DeepSeekMath).

## License

MIT. See [LICENSE](LICENSE).
