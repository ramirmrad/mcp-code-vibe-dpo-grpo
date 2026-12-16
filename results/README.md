# Results and provenance

Everything here comes from one run of the DPO study on 2025-12-05 (Google Colab, A100),
using the configuration in `dpo/pipeline.py`. The files were recovered from that run's
notebook outputs and the artifacts it saved to Google Drive. Nothing was re-run or edited.
Run `python scripts/summarize_results.py` to recompute `dpo/summary.json` from the other files.

| File | What it is | Source |
|---|---|---|
| `dpo/judge_alignment.json` | Qwen2.5-7B judge vs. the 8 human seed labels: accuracy, Cohen's kappa, confusion matrix | Printed output of the calibration cell |
| `dpo/preference_dataset.jsonl` | The 64 preference pairs used for DPO (32 per task): prompt, both completions, unit-test results, chosen/rejected | Dataset file the run saved to Drive |
| `dpo/preference_dataset_compilation_report.json` | Per-row check of whether each completion's extracted code compiles | Offline audit of the dataset above. All 256 entries were re-checked against the dataset with Python's `compile()` and agree |
| `dpo/training_loss.csv` | DPO training loss every 10 optimizer steps (steps 10–400) | Progress table printed by `transformers.Trainer` during training |
| `dpo/training_run_info.json` | Steps, epochs, wall-clock time, GPU | Same progress table; GPU type from the notebook metadata |
| `dpo/eval_stats_20251205-123033.json` | 20 evaluation comparisons (10 per task): code from both models, unit-test results, eval-judge choice | File written by `save_eval_stats` during the run |
| `dpo/summary.json` | Numbers quoted in the top-level README | `scripts/summarize_results.py` |
| `figures/dpo_training_loss.png` | Plot of `training_loss.csv` | `scripts/summarize_results.py --plot` |

In the evaluation file, keys named `reference_*` refer to the TinyLlama baseline. That
naming is kept from the original run.

Not recovered: the LoRA adapter weights, TRL's full `training_log.json` (reward margins and
accuracies), and the human labels added after training with the labelling widget.

**GRPO study:** the source repository has no saved training logs, metrics files or
evaluation outputs from a GRPO run, so no GRPO results are included.
