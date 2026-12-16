"""Command-line entry point for the DPO study.

Run from the repository root, for example:

    python -m dpo.run_dpo calibrate          # judge vs. human seed labels
    python -m dpo.run_dpo data               # 32 preference pairs per task -> artifacts/preference_dataset.jsonl
    python -m dpo.run_dpo train              # LoRA DPO -> artifacts/dpo-lora/
    python -m dpo.run_dpo eval               # 10 comparisons per task -> artifacts/evals/
    python -m dpo.run_dpo all                # all four stages in order

The defaults reproduce the configuration of the recorded run (see results/README.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dpo import pipeline as P
from mcp_vibe.tasks import TASK_LIBRARY

STAGES = ("calibrate", "data", "train", "eval")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES + ("all",))
    parser.add_argument("--samples-per-task", type=int, default=32, help="Preference pairs per task (data stage).")
    parser.add_argument("--eval-samples-per-task", type=int, default=10, help="Comparisons per task (eval stage).")
    parser.add_argument("--dataset", type=Path, default=P.CONFIG.dataset_path)
    parser.add_argument("--output-dir", type=Path, default=P.ARTIFACT_DIR / "dpo-lora")
    parser.add_argument("--epochs", type=int, default=None, help="Override num_train_epochs (default 50).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    P.seed_everything(args.seed)
    P.CONFIG.dataset_path = args.dataset
    if args.epochs is not None:
        P.CONFIG.num_train_epochs = args.epochs
    tasks = list(TASK_LIBRARY.keys())
    stages = STAGES if args.stage == "all" else (args.stage,)

    if "calibrate" in stages:
        seeds = P.ensure_human_seed(P.CONFIG.human_seed_path)
        print(f"Loaded {len(seeds)} human-labeled pairs")
        alignment = P.compute_alignment(seeds)
        print(json.dumps(alignment, indent=2))
        (P.ARTIFACT_DIR / "judge_alignment.json").write_text(json.dumps(alignment, indent=2))

    if "data" in stages:
        rows = P.build_dataset(tasks, samples_per_task=args.samples_per_task)
        print(f"Generated {len(rows)} preference rows -> {P.CONFIG.dataset_path}")
        P.release_judge()

    if "train" in stages:
        dataset = P.load_preference_dataset(P.CONFIG.dataset_path)
        out = P.run_dpo(dataset, args.output_dir)
        print(f"Saved LoRA adapters and training_log.json to {out}")

    if "eval" in stages:
        tokenizer, model = P.load_trained_policy(args.output_dir)
        stats = P.evaluate_policy_with_model(model, tokenizer, tasks, samples_per_task=args.eval_samples_per_task)
        print({k: v for k, v in stats.items() if k != "details"})
        P.save_eval_stats(stats)


if __name__ == "__main__":
    main()
