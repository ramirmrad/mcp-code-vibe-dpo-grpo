import argparse
import json
from pathlib import Path
from typing import List

from grpo.config import ARTIFACT_DIR, CONFIG, seed_everything
from grpo.evaluation_utils import (
    evaluate_policy,
    evaluate_policy_multi_turn,
    run_grpo,
)
from mcp_vibe.tasks import TASK_LIBRARY
from grpo.rl_utils import ArtifactLogger


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MetaSpatial-style MCP training/eval.")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(TASK_LIBRARY.keys()),
        choices=list(TASK_LIBRARY.keys()),
        help="Tasks to include (default: all).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override CONFIG.num_train_epochs.")
    parser.add_argument("--trajectories", type=int, default=None, help="Override CONFIG.num_trajectories.")
    parser.add_argument("--turns", type=int, default=None, help="Override CONFIG.num_turns.")
    parser.add_argument("--samples-per-task", type=int, default=1, help="Evaluation samples per task.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ARTIFACT_DIR / "metaspatial-run"),
        help="Directory to save trained model and logs.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--policy-model", type=str, default=None, help="Override CONFIG.policy_model.")
    parser.add_argument("--reference-model", type=str, default=None, help="Override CONFIG.reference_model.")
    parser.add_argument("--judge-model", type=str, default=None, help="Override CONFIG.judge_model.")
    parser.add_argument(
        "--run-unit-tests",
        dest="run_unit_tests",
        action="store_true",
        help="Run unit tests when computing rewards/evals.",
    )
    parser.add_argument(
        "--skip-unit-tests",
        dest="run_unit_tests",
        action="store_false",
        help="Skip unit tests (compile+judge only).",
    )
    parser.set_defaults(run_unit_tests=None)
    return parser.parse_args()


def _apply_overrides(args: argparse.Namespace) -> None:
    if args.policy_model:
        CONFIG.policy_model = args.policy_model
    if args.reference_model:
        CONFIG.reference_model = args.reference_model
    if args.judge_model:
        CONFIG.judge_model = args.judge_model
    if args.epochs is not None:
        CONFIG.num_train_epochs = args.epochs
    if args.trajectories is not None:
        CONFIG.num_trajectories = args.trajectories
    if args.turns is not None:
        CONFIG.num_turns = args.turns
    if args.run_unit_tests is not None:
        CONFIG.reward_use_unit_tests = args.run_unit_tests
        CONFIG.eval_use_unit_tests = args.run_unit_tests


def _summarize_config(tasks: List[str], output_dir: Path) -> None:
    print("=== Run configuration ===")
    print(f"Tasks: {tasks}")
    print(f"Output dir: {output_dir}")
    print(f"Policy model: {CONFIG.policy_model}")
    print(f"Reference model: {CONFIG.reference_model}")
    print(f"Judge model: {CONFIG.judge_model}")
    print(f"Epochs: {CONFIG.num_train_epochs} | Trajectories: {CONFIG.num_trajectories} | Turns: {CONFIG.num_turns}")
    print(f"Reward uses unit tests: {CONFIG.reward_use_unit_tests}")
    print(f"Eval uses unit tests: {CONFIG.eval_use_unit_tests}")


def main() -> None:
    args = _parse_args()
    seed_everything(args.seed)
    _apply_overrides(args)

    tasks = args.tasks
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_logger = ArtifactLogger(output_dir)

    _summarize_config(tasks, output_dir)

    print("\n[1/3] Training with GRPO loop...")
    trained_dir = run_grpo(tasks, output_dir)

    print("\n[2/3] Evaluating multi-turn reward (compile + judge)...")
    multi_turn_stats = evaluate_policy_multi_turn(
        str(trained_dir),
        tasks,
        samples_per_task=args.samples_per_task,
    )
    print(multi_turn_stats)

    print("\n[3/3] Evaluating judge preference vs reference...")
    eval_stats = evaluate_policy(
        str(trained_dir),
        tasks,
        samples_per_task=args.samples_per_task,
        run_unit_tests=args.run_unit_tests,
    )
    print(eval_stats)

    artifact_logger.log_epoch(
        epoch=CONFIG.num_train_epochs,
        metrics={"multi_turn_stats": multi_turn_stats, "eval_stats": eval_stats},
        trajectories=None,
        prefix="grpo_eval",
    )
    eval_samples_path = artifact_logger.samples_dir / "judge_eval_samples.json"
    eval_samples_path.write_text(
        json.dumps({"multi_turn": multi_turn_stats, "pairwise": eval_stats}, indent=2, default=str)
    )

    summary = {
        "config": {
            "tasks": tasks,
            "output_dir": str(output_dir),
            "policy_model": CONFIG.policy_model,
            "reference_model": CONFIG.reference_model,
            "judge_model": CONFIG.judge_model,
            "epochs": CONFIG.num_train_epochs,
            "trajectories": CONFIG.num_trajectories,
            "turns": CONFIG.num_turns,
            "reward_use_unit_tests": CONFIG.reward_use_unit_tests,
            "eval_use_unit_tests": CONFIG.eval_use_unit_tests,
            "samples_per_task": args.samples_per_task,
            "seed": args.seed,
        },
        "multi_turn_stats": multi_turn_stats,
        "eval_stats": eval_stats,
    }
    summary_path = output_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()


