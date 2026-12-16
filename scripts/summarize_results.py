"""Recompute every number quoted in the README from the files in results/.

Usage (from the repository root):
    python scripts/summarize_results.py            # prints a summary, writes results/dpo/summary.json
    python scripts/summarize_results.py --plot     # also writes results/figures/dpo_training_loss.png (needs matplotlib)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DPO = ROOT / "results" / "dpo"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    out: dict = {}

    align = json.loads((DPO / "judge_alignment.json").read_text())
    out["judge_alignment"] = {
        "n_seed_pairs": len(align["preds"]),
        "accuracy": align["accuracy"],
        "cohens_kappa": round(align["kappa"], 4),
        "confusion_matrix": align["confusion_matrix"],
    }

    rows = [json.loads(l) for l in (DPO / "preference_dataset.jsonl").read_text().splitlines() if l.strip()]
    picked_policy = sum(r["chosen"] == r["candidate_code"] for r in rows)
    out["preference_data"] = {
        "n_pairs": len(rows),
        "pairs_per_task": dict(Counter(r["task"] for r in rows)),
        "judge_preferred_llama_over_tinyllama": picked_policy,
        "unit_tests_passed_baseline": sum(r["baseline_metrics"]["tests"]["passed"] for r in rows),
        "unit_tests_passed_candidate": sum(r["candidate_metrics"]["tests"]["passed"] for r in rows),
    }

    report = json.loads((DPO / "preference_dataset_compilation_report.json").read_text())
    rates = {}
    for key, field in [("baseline", "baseline_code"), ("candidate", "candidate_code"), ("chosen", "chosen"), ("rejected", "rejected")]:
        vals = [e["compile_results"][field]["compiles"] for e in report if e["compile_results"].get(field)]
        rates[key] = {"compiles": sum(vals), "n": len(vals)}
    out["compile_audit"] = rates

    losses = [(int(r["step"]), float(r["train_loss"])) for r in csv.DictReader((DPO / "training_loss.csv").open())]
    info = json.loads((DPO / "training_run_info.json").read_text())
    out["training"] = {
        **info,
        "first_logged": {"step": losses[0][0], "loss": losses[0][1]},
        "last_logged": {"step": losses[-1][0], "loss": losses[-1][1]},
        "min_logged": dict(zip(("step", "loss"), min(losses, key=lambda x: x[1]))),
    }

    ev = json.loads((DPO / "eval_stats_20251205-123033.json").read_text())
    det = ev["details"]
    out["evaluation"] = {
        "n_comparisons": len(det),
        "per_task": dict(Counter(d["task"] for d in det)),
        "eval_judge_preferred_policy": sum(d["judge_choice"] == "Attempt B" for d in det),
        "win_rate": ev["win_rate"],
        "policy_tests_passed": sum(d["policy_tests"]["passed"] for d in det),
        "baseline_tests_passed": sum(d["reference_tests"]["passed"] for d in det),
        "policy_failure_messages": dict(Counter(d["policy_tests"]["message"].split(" (")[0][:60] for d in det).most_common(5)),
    }

    (DPO / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=150)
        ax.plot([s for s, _ in losses], [l for _, l in losses], marker="o", markersize=3, linewidth=1.5, color="#2b6cb0")
        ax.set_xlabel("Optimizer step (8 pairs per step, 8 steps per epoch)")
        ax.set_ylabel("DPO training loss")
        ax.set_title("LoRA DPO on Llama-3.1-8B-Instruct, 64 pairs, 50 epochs")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        dest = ROOT / "results" / "figures" / "dpo_training_loss.png"
        fig.savefig(dest, metadata={"Software": None})
        print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
