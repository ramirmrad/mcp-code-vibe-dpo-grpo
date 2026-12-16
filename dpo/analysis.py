"""Plotting, qualitative-analysis and human-labelling helpers from the original notebook.

These are meant for interactive use (Jupyter). They read the files written by
``dpo/run_dpo.py`` or the recorded files in ``results/dpo/``.
"""

from __future__ import annotations

import difflib
import json
import random
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from mcp_vibe.harness import style_metrics
from mcp_vibe.tasks import TASK_LIBRARY

sns.set_theme(style="whitegrid")


def plot_training_curves(log_path: Path) -> None:
    """Plot the DPO loss logged by TRL (``training_log.json``)."""
    log_history = json.loads(Path(log_path).read_text())
    entries = [e for e in log_history if "loss" in e]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([e["step"] for e in entries], [e["loss"] for e in entries], label="DPO loss", color="#1f77b4")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.set_title("DPO training loss")
    fig.tight_layout()
    plt.show()


def plot_eval_summary(eval_stats: Dict[str, object]) -> None:
    """Bar charts for judge win rate and unit-test pass rates."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["Policy", "Baseline"], [eval_stats["win_rate"], 1 - eval_stats["win_rate"]], color=["#2ca02c", "#d62728"])
    axes[0].set_title("Eval-judge preference split")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Proportion")
    axes[1].bar(
        ["Policy", "Baseline"],
        [eval_stats["policy_pass_rate"], eval_stats["reference_pass_rate"]],
        color=["#1f77b4", "#ff7f0e"],
    )
    axes[1].set_title("Unit-test pass rates")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        for container in ax.containers:
            ax.bar_label(container, fmt="{:.2f}")
    fig.tight_layout()
    plt.show()


def preference_correctness_correlation(eval_stats: Dict[str, object]) -> float:
    """Correlation between judge preference (policy win) and pass/fail delta. NaN if either is constant."""
    samples = eval_stats["details"]
    labels = [1 if s["judge_choice"] == "Attempt B" else 0 for s in samples]
    deltas = [int(s["policy_tests"]["passed"]) - int(s["reference_tests"]["passed"]) for s in samples]
    if len(samples) < 2 or len(set(labels)) < 2 or len(set(deltas)) < 2:
        return float("nan")
    return float(np.corrcoef(labels, deltas)[0, 1])


def load_compile_report(path: Path) -> Dict[int, Dict[str, Any]]:
    """Load a compile-audit JSON into a dict keyed by dataset index."""
    entries = json.loads(Path(path).read_text())
    return {entry["index"]: entry["compile_results"] for entry in entries}


def compile_rates(report: Dict[int, Dict[str, Any]]) -> Dict[str, float]:
    """Fraction of rows whose extracted code compiles, per field."""
    totals = {"baseline": 0, "candidate": 0, "chosen": 0, "rejected": 0}
    passes = dict.fromkeys(totals, 0)
    for result in report.values():
        for key in totals:
            entry = result.get(f"{key}_code") if key in {"baseline", "candidate"} else result.get(key)
            if not entry:
                continue
            totals[key] += 1
            passes[key] += int(entry.get("compiles", False))
    return {k: passes[k] / totals[k] if totals[k] else 0.0 for k in totals}


def plot_compile_summary(report: Dict[int, Dict[str, Any]]) -> None:
    rates = compile_rates(report)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(list(rates), list(rates.values()), color=["#d62728", "#2ca02c", "#9467bd", "#8c564b"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Compile success rate")
    ax.set_title("Compilation outcomes (preference dataset)")
    ax.bar_label(bars, fmt="{:.2f}")
    plt.show()


def display_eval_pairs(eval_stats: Dict[str, object], sample_count: int = 3) -> None:
    """Print a few baseline/policy code pairs for qualitative analysis."""
    details = eval_stats.get("details", [])
    for idx, sample in enumerate(random.sample(details, min(sample_count, len(details))), 1):
        print(f"=== Pair {idx}: task={sample['task']} | judge={sample['judge_choice']} ===")
        print("-- Baseline (TinyLlama) code --")
        print(sample["reference_code"])
        print("Baseline tests:", sample["reference_tests"])
        print("-- Policy code --")
        print(sample["policy_code"])
        print("Policy tests:", sample["policy_tests"])
        print()


def summarize_pair(pair: Dict[str, object]) -> None:
    print(f"Task: {pair['task']} | Judge choice: {pair['judge_choice']}")
    print("Baseline style:", style_metrics(pair["reference_code"]))
    print("Policy style:", style_metrics(pair["policy_code"]))
    print("--- Code diff (policy vs baseline) ---")
    for line in difflib.unified_diff(
        pair["reference_code"].splitlines(), pair["policy_code"].splitlines(), lineterm=""
    ):
        print(line)


def human_eval_interface_with_model(task_name: str, model, tokenizer) -> None:
    """Jupyter widget: show baseline vs. policy code and append a human preference label."""
    import ipywidgets as widgets
    from IPython.display import display

    from dpo import pipeline as P

    task = TASK_LIBRARY[task_name]
    prompt = P.build_prompt(task)
    baseline_code = P.generate_completion(P.CONFIG.baseline_model, prompt)
    input_ids = tokenizer([prompt], return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **input_ids, max_new_tokens=P.CONFIG.max_new_tokens, temperature=P.CONFIG.temperature, do_sample=True
        )
    policy_code = tokenizer.decode(output[0], skip_special_tokens=True)[len(prompt) :].strip()

    toggle = widgets.ToggleButtons(options=["baseline", "policy"], description="Preferred:")
    notes = widgets.Textarea(placeholder="Why did you prefer this attempt?", layout=widgets.Layout(width="100%"))

    def _on_submit(_):
        data = P.ensure_human_seed(P.CONFIG.human_seed_path)
        data.append(
            {
                "task": task_name,
                "baseline_code": baseline_code,
                "candidate_code": policy_code,
                "preferred": toggle.value,
                "human_note": notes.value,
            }
        )
        P.CONFIG.human_seed_path.write_text(json.dumps(data, indent=2))
        print("Saved human judgment. Total records:", len(data))

    submit = widgets.Button(description="Save Preference", button_style="success")
    submit.on_click(_on_submit)
    display(widgets.HTML(f"<h4>Task: {task_name}</h4><pre>{task.prompt}</pre>"))
    display(widgets.HTML("<h5>Baseline code</h5>"))
    display(widgets.Textarea(value=baseline_code, layout=widgets.Layout(height="200px", width="100%")))
    display(widgets.HTML("<h5>Policy code</h5>"))
    display(widgets.Textarea(value=policy_code, layout=widgets.Layout(height="200px", width="100%")))
    display(toggle, notes, submit)
