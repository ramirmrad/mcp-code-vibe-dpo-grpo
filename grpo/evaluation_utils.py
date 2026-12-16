import difflib
import json
import logging
import random
import shutil
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from IPython.display import display


from grpo.config import ARTIFACT_DIR, CONFIG
from mcp_vibe.harness import run_task_tests, style_metrics
from grpo.judge import LLMJudge
from grpo.models import build_prompt, generate_completion, load_causal_lm
from grpo.rl_utils import (
    ArtifactLogger,
    RefinementStep,
    compute_advantages,
    compute_reward,
    discounted_reward,
    generate_feedback as rl_generate_feedback,
    generate_trajectory,
    serialize_trajectory,
)
from mcp_vibe.tasks import MCPTask, TASK_LIBRARY
from mcp_vibe.seed_library import default_human_seed_examples


def ensure_human_seed(path: Path) -> List[Dict[str, str]]:
    if path.exists():
        return json.loads(path.read_text())
    seed_examples = default_human_seed_examples()
    path.write_text(json.dumps(seed_examples, indent=2))
    return seed_examples


def sync_artifacts_to_drive(
    artifacts: List[Path] | None = None,
    drive_root: str | None = None,
) -> List[Path]:
    """Copy key GRPO artifacts (models, reports) to Google Drive."""
    drive_base = Path(drive_root or "/content/drive/MyDrive/mcp_grpo_artifacts")
    drive_base.mkdir(parents=True, exist_ok=True)
    items: List[Path] = artifacts or [ARTIFACT_DIR / "tinyllama-grpo", ARTIFACT_DIR]
    copied: List[Path] = []
    for item in items:
        item_path = Path(item)
        if not item_path.exists():
            logging.warning("Artifact missing, skipping: %s", item_path)
            continue
        target = drive_base / item_path.name
        if item_path.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item_path, target)
        else:
            shutil.copy(item_path, target)
        copied.append(target)
        print(f"Synced {item_path} -> {target}")
    return copied


def evaluate_policy(
    policy_model: str,
    tasks: List[str],
    samples_per_task: int = 1,
    run_unit_tests: bool | None = None,
) -> Dict[str, object]:
    run_tests_flag = CONFIG.eval_use_unit_tests if run_unit_tests is None else run_unit_tests

    eval_judge = LLMJudge(
        CONFIG.judge_model,
        use_self_consistency=False,
        votes=CONFIG.judge_self_consistency_votes,
    )
    total = 0
    wins = 0
    ref_pass = 0
    pol_pass = 0
    qualitative: List[Dict[str, object]] = []
    for task_name in tasks:
        task = TASK_LIBRARY[task_name]
        for _ in range(samples_per_task):
            prompt = build_prompt(task)
            ref_code = generate_completion(CONFIG.reference_model, prompt)
            pol_code = generate_completion(policy_model, prompt)
            if run_tests_flag:
                ref_tests = run_task_tests(task, ref_code)
                pol_tests = run_task_tests(task, pol_code)
                ref_pass += int(ref_tests["passed"])
                pol_pass += int(pol_tests["passed"])
            else:
                ref_tests = {"passed": False, "status": "SKIP", "message": "Unit tests skipped"}
                pol_tests = {"passed": False, "status": "SKIP", "message": "Unit tests skipped"}
            judge_choice = eval_judge.score(
                task,
                ref_code,
                pol_code,
                tests_a=ref_tests,
                tests_b=pol_tests,
            )
            wins += int(judge_choice == "Attempt B")
            total += 1
            qualitative.append(
                {
                    "task": task_name,
                    "prompt": task.prompt.strip(),
                    "reference_code": ref_code,
                    "policy_code": pol_code,
                    "reference_tests": ref_tests,
                    "policy_tests": pol_tests,
                    "judge_choice": judge_choice,
                }
            )
    policy_rate = pol_pass / total if total and run_tests_flag else None
    ref_rate = ref_pass / total if total and run_tests_flag else None
    return {
        "win_rate": wins / total if total else 0.0,
        "policy_pass_rate": policy_rate,
        "reference_pass_rate": ref_rate,
        "tests_run": run_tests_flag,
        "details": qualitative,
    }


def evaluate_policy_with_model(
    model,
    tokenizer,
    tasks: List[str],
    samples_per_task: int = 10,
    run_unit_tests: bool | None = None,
) -> Dict[str, object]:
    run_tests_flag = CONFIG.eval_use_unit_tests if run_unit_tests is None else run_unit_tests

    total = 0
    wins = 0
    ref_pass = 0
    pol_pass = 0
    eval_judge = LLMJudge(
        CONFIG.judge_model,
        use_self_consistency=False,
        votes=CONFIG.judge_self_consistency_votes,
    )
    qualitative: List[Dict[str, object]] = []
    for task_name in tasks:
        task = TASK_LIBRARY[task_name]
        for _ in range(samples_per_task):
            prompt = build_prompt(task)
            ref_code = generate_completion(CONFIG.reference_model, prompt)
            input_ids = tokenizer([prompt], return_tensors="pt").to(model.device)
            with torch.no_grad():
                output = model.generate(
                    **input_ids,
                    max_new_tokens=CONFIG.max_new_tokens,
                    temperature=CONFIG.temperature,
                    do_sample=True,
                )
            pol_code = tokenizer.decode(output[0], skip_special_tokens=True)[len(prompt):].strip()
            if run_tests_flag:
                ref_tests = run_task_tests(task, ref_code)
                pol_tests = run_task_tests(task, pol_code)
                ref_pass += int(ref_tests["passed"])
                pol_pass += int(pol_tests["passed"])
            else:
                ref_tests = {"passed": False, "status": "SKIP", "message": "Unit tests skipped"}
                pol_tests = {"passed": False, "status": "SKIP", "message": "Unit tests skipped"}
            judge_choice = eval_judge.score(
                task,
                ref_code,
                pol_code,
                tests_a=ref_tests,
                tests_b=pol_tests,
            )
            wins += int(judge_choice == "Attempt B")
            total += 1
            qualitative.append(
                {
                    "task": task_name,
                    "prompt": task.prompt.strip(),
                    "reference_code": ref_code,
                    "policy_code": pol_code,
                    "reference_tests": ref_tests,
                    "policy_tests": pol_tests,
                    "judge_choice": judge_choice,
                }
            )
    policy_rate = pol_pass / total if total and run_tests_flag else None
    ref_rate = ref_pass / total if total and run_tests_flag else None
    return {
        "win_rate": wins / total if total else 0.0,
        "policy_pass_rate": policy_rate,
        "reference_pass_rate": ref_rate,
        "tests_run": run_tests_flag,
        "details": qualitative,
    }


def save_eval_stats(eval_stats: Dict[str, object], drive_root: str | None = None) -> Path:
    """Persist evaluation stats as JSON for future analysis."""
    if not eval_stats:
        raise ValueError("eval_stats is empty")
    drive_base = Path(drive_root or "/content/drive/MyDrive/mcp_dpo_evals")
    drive_base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    out_path = drive_base / f"eval_stats_{timestamp}.json"
    out_path.write_text(json.dumps(eval_stats, indent=2, default=str))
    print(f"Saved eval stats to {out_path}")
    return out_path


def human_eval_interface(task_name: str, policy_model: str) -> None:
    task = TASK_LIBRARY[task_name]
    prompt = build_prompt(task)
    baseline_code = generate_completion(CONFIG.reference_model, prompt)
    policy_code = generate_completion(policy_model, prompt)

    toggle = widgets.ToggleButtons(options=["baseline", "policy"], description="Preferred:")
    notes = widgets.Textarea(placeholder="Why did you prefer this attempt?", layout=widgets.Layout(width="100%"))

    def _on_submit(_):
        record = {
            "task": task_name,
            "baseline_code": baseline_code,
            "candidate_code": policy_code,
            "preferred": toggle.value,
            "human_note": notes.value,
        }
        data = ensure_human_seed(CONFIG.human_seed_path)
        data.append(record)
        CONFIG.human_seed_path.write_text(json.dumps(data, indent=2))
        print("Saved human judgment! Total records:", len(data))

    submit = widgets.Button(description="Save Preference", button_style="success")
    submit.on_click(_on_submit)

    display(widgets.HTML(f"<h4>Task: {task_name}</h4><pre>{task.prompt}</pre>"))
    display(widgets.HTML("<h5>Baseline Code</h5>"))
    display(widgets.Textarea(value=baseline_code, layout=widgets.Layout(height="200px", width="100%")))
    display(widgets.HTML("<h5>Policy Code</h5>"))
    display(widgets.Textarea(value=policy_code, layout=widgets.Layout(height="200px", width="100%")))
    display(toggle)
    display(notes)
    display(submit)


def human_eval_interface_with_model(task_name: str, model, tokenizer) -> None:
    task = TASK_LIBRARY[task_name]
    prompt = build_prompt(task)
    baseline_code = generate_completion(CONFIG.reference_model, prompt)
    input_ids = tokenizer([prompt], return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **input_ids,
            max_new_tokens=CONFIG.max_new_tokens,
            temperature=CONFIG.temperature,
            do_sample=True,
        )
    policy_code = tokenizer.decode(output[0], skip_special_tokens=True)[len(prompt):].strip()

    toggle = widgets.ToggleButtons(options=["baseline", "policy"], description="Preferred:")
    notes = widgets.Textarea(
        placeholder="Why did you prefer this attempt?",
        layout=widgets.Layout(width="100%"),
    )

    def _on_submit(_):
        record = {
            "task": task_name,
            "baseline_code": baseline_code,
            "candidate_code": policy_code,
            "preferred": toggle.value,
            "human_note": notes.value,
        }
        data = ensure_human_seed(CONFIG.human_seed_path)
        data.append(record)
        CONFIG.human_seed_path.write_text(json.dumps(data, indent=2))
        print("Saved human judgment! Total records:", len(data))

    submit = widgets.Button(description="Save Preference", button_style="success")
    submit.on_click(_on_submit)

    display(widgets.HTML(f"<h4>Task: {task_name}</h4><pre>{task.prompt}</pre>"))
    display(widgets.HTML("<h5>Baseline Code</h5>"))
    display(widgets.Textarea(value=baseline_code, layout=widgets.Layout(height="200px", width="100%")))
    display(widgets.HTML("<h5>Policy Code</h5>"))
    display(widgets.Textarea(value=policy_code, layout=widgets.Layout(height="200px", width="100%")))
    display(toggle)
    display(notes)
    display(submit)


def plot_eval_summary(eval_stats: Dict[str, object]) -> None:
    """Bar charts for judge win rate and pass rates."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(["Policy", "Reference"], [eval_stats["win_rate"], 1 - eval_stats["win_rate"]], color=["#2ca02c", "#d62728"])
    axes[0].set_title("Independent Judge Preference Split")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Proportion")

    axes[1].bar(["Policy", "Reference"], [eval_stats["policy_pass_rate"], eval_stats["reference_pass_rate"]], color=["#1f77b4", "#ff7f0e"])
    axes[1].set_title("Automated Test Pass Rates")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        for container in ax.containers:
            ax.bar_label(container, fmt="{:.2f}")
    fig.tight_layout()
    plt.show()


def preference_correctness_correlation(eval_stats: Dict[str, object]) -> float:
    """Compute correlation between judge preference (policy win) and correctness delta."""
    samples = eval_stats["details"]
    labels = [1 if sample["judge_choice"] == "Attempt B" else 0 for sample in samples]
    deltas = [int(sample["policy_tests"]["passed"]) - int(sample["reference_tests"]["passed"]) for sample in samples]
    if len(samples) < 2:
        return float("nan")
    corr = np.corrcoef(labels, deltas)[0, 1]
    print(f"Preference/Correctness correlation: {corr:.3f}")
    sns.scatterplot(x=labels, y=deltas)
    plt.xlabel("Policy Preferred (1=yes)")
    plt.ylabel("Pass Rate Delta")
    plt.title("Preference vs. Correctness Delta")
    plt.show()
    return corr


def load_compile_report(path: Path) -> Dict[int, Dict[str, Any]]:
    """Load compile results JSON into a dict keyed by dataset index."""
    entries = json.loads(Path(path).read_text())
    return {entry["index"]: entry["compile_results"] for entry in entries}


def plot_compile_summary(report: Dict[int, Dict[str, Any]]) -> None:
    """Plot compile success rates for baseline vs candidate vs chosen."""
    totals = {"baseline": 0, "candidate": 0, "chosen": 0, "rejected": 0}
    passes = {"baseline": 0, "candidate": 0, "chosen": 0, "rejected": 0}
    for result in report.values():
        for key in totals.keys():
            entry = result.get(f"{key}_code") if key in {"baseline", "candidate"} else result.get(key)
            if not entry:
                continue
            totals[key] += 1
            passes[key] += int(entry.get("compiles", False))
    labels = list(totals.keys())
    rates = [passes[label] / totals[label] if totals[label] else 0.0 for label in labels]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, rates, color=["#d62728", "#2ca02c", "#9467bd", "#8c564b"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Compile success rate")
    ax.set_title("Compilation outcomes (dataset)")
    ax.bar_label(bars, fmt="{:.2f}")
    plt.show()


def compute_human_preference_stats(path: Path | None = None) -> Dict[str, float]:
    """Return pick rates for human evaluators stored in the seed file."""
    seed_path = Path(path or CONFIG.human_seed_path)
    if not seed_path.exists():
        return {"total": 0, "policy_pick_rate": 0.0}
    rows = json.loads(seed_path.read_text())
    total = len(rows)
    if not total:
        return {"total": 0, "policy_pick_rate": 0.0}
    policy_wins = sum(1 for row in rows if row.get("preferred") in {"policy", "candidate"})
    return {
        "total": total,
        "policy_pick_rate": policy_wins / total,
    }


def plot_preference_summary(eval_stats: Dict[str, object], human_stats: Dict[str, float]) -> None:
    """Compare eval-judge pick rate against human pick rate."""
    if not eval_stats:
        raise ValueError("eval_stats missing—run evaluate_policy first")
    human_rate = human_stats.get("policy_pick_rate", 0.0)
    judge_rate = eval_stats.get("win_rate", 0.0)
    labels = ["Eval judge", "Human"]
    rates = [judge_rate, human_rate]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, rates, color=["#2ca02c", "#1f77b4"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Policy win rate")
    ax.set_title("Preference Pick Rates")
    ax.bar_label(bars, fmt="{:.2f}")
    plt.show()


def display_eval_pairs(eval_stats: Dict[str, object], sample_count: int = 3) -> None:
    """Pretty-print a few policy/reference code pairs for qualitative analysis."""
    details = eval_stats.get("details", [])
    if not details:
        print("No evaluation details stored—run evaluate_policy first.")
        return
    picks = random.sample(details, min(sample_count, len(details)))
    for idx, sample in enumerate(picks, 1):
        print(f"=== Pair {idx}: task={sample['task']} | judge={sample['judge_choice']} ===")
        print("-- Reference code --")
        print(sample["reference_code"])
        print("Reference tests:", sample["reference_tests"])
        print("-- Policy code --")
        print(sample["policy_code"])
        print("Policy tests:", sample["policy_tests"])
        print()


def summarize_pair(pair: Dict[str, object]) -> None:
    print(f"Task: {pair['task']} | Judge choice: {pair['judge_choice']}")
    ref_style = style_metrics(pair["reference_code"])
    pol_style = style_metrics(pair["policy_code"])
    print("Reference style:", ref_style)
    print("Policy style:", pol_style)
    print("Reference tests:", pair["reference_tests"])
    print("Policy tests:", pair["policy_tests"])
    print("--- Code diff (policy vs reference) ---")
    diff = difflib.unified_diff(
        pair["reference_code"].splitlines(),
        pair["policy_code"].splitlines(),
        lineterm="",
    )
    for line in diff:
        print(line)


def _mean_logprob(tokenizer, model, prompt: str, completion: str) -> torch.Tensor:
    """Compute mean log-prob of completion tokens conditioned on prompt."""
    device = model.device
    prompt_ids = tokenizer(prompt, return_tensors="pt").to(device)
    full = tokenizer(prompt + completion, return_tensors="pt").to(device)
    with torch.set_grad_enabled(model.training):
        outputs = model(**full)
        logits = outputs.logits[:, :-1, :]
    target = full["input_ids"][..., 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    prompt_len = prompt_ids["input_ids"].shape[1]
    completion_mask = torch.zeros_like(target, dtype=torch.bool)
    completion_mask[:, prompt_len - 1 :] = True
    masked = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    masked = masked[completion_mask]
    return masked.mean()


def grpo_loss(policy_logprob: torch.Tensor, ref_logprob: torch.Tensor, advantage: float) -> torch.Tensor:
    ratio = torch.exp(policy_logprob - ref_logprob.detach())
    clipped = torch.clamp(ratio, 1 - CONFIG.epsilon, 1 + CONFIG.epsilon)
    policy_term = -torch.min(ratio * advantage, clipped * advantage)
    kl_penalty = CONFIG.kl_beta * (policy_logprob - ref_logprob.detach()) ** 2
    return policy_term.mean() + kl_penalty.mean()


def run_grpo(tasks: List[str], output_dir: Path) -> Path:
    """MetaSpatial-style GRPO loop using multi-turn trajectories and numeric rewards."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_logger = ArtifactLogger(output_dir)
    checkpoint_dir = artifact_logger.checkpoints_dir / "latest"

    policy_tokenizer, policy_model = load_causal_lm(CONFIG.policy_model)
    
    # Enable gradients for all parameters (full fine-tuning)
    for p in policy_model.parameters():
        p.requires_grad_(True)
    
    policy_model.gradient_checkpointing_enable()
    if hasattr(policy_model, "enable_input_require_grads"):
        policy_model.enable_input_require_grads()

    policy_model.config.use_cache = False
    # Ensure training mode so logits keep grad for backward()
    policy_model.train()
    
    # Load reference model without caching to avoid sharing state/memory with policy model
    # if they happen to be the same model name.
    ref_tokenizer, ref_model = load_causal_lm(CONFIG.reference_model, use_cache=False, load_in_4bit=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=CONFIG.learning_rate)
    log_history: List[Dict[str, Any]] = []

    for epoch in range(CONFIG.num_train_epochs):
        epoch_losses = []
        epoch_trajectories: List[Dict[str, Any]] = []
        for task_name in tasks:
            task = TASK_LIBRARY[task_name]
            trajectories = [generate_trajectory(task) for _ in range(CONFIG.num_trajectories)]
            advantages = compute_advantages(trajectories)
            for traj, adv in zip(trajectories, advantages):
                prompt = build_prompt(task)
                completion = traj[-1].code
                policy_logprob = _mean_logprob(policy_tokenizer, policy_model, prompt, completion)
                with torch.no_grad():
                    ref_logprob = _mean_logprob(ref_tokenizer, ref_model, prompt, completion)
                loss = grpo_loss(policy_logprob, ref_logprob, adv)
                loss.backward()
                epoch_losses.append(loss.item())
            epoch_trajectories.extend(serialize_trajectory(task_name, traj) for traj in trajectories)
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        discounted = [entry["discounted_reward"] for entry in epoch_trajectories]
        final_rewards = [entry["steps"][-1]["reward"] for entry in epoch_trajectories if entry["steps"]]
        metrics = {
            "loss": avg_loss,
            "avg_discounted_reward": float(np.mean(discounted)) if discounted else 0.0,
            "avg_final_reward": float(np.mean(final_rewards)) if final_rewards else 0.0,
            "num_samples": len(epoch_trajectories),
        }
        log_history.append({"epoch": epoch, **metrics})
        artifact_logger.log_epoch(epoch=epoch, metrics=metrics, trajectories=epoch_trajectories, prefix="grpo")
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)
        policy_model.save_pretrained(checkpoint_dir)
        policy_tokenizer.save_pretrained(checkpoint_dir)
        artifact_logger.log_checkpoint_note(epoch=epoch, checkpoint_dir=checkpoint_dir, prefix="grpo")
        print(f"Epoch {epoch} avg loss: {avg_loss:.4f}")

    log_path = output_dir / "training_log.json"
    log_path.write_text(json.dumps(log_history, indent=2, default=float))

    policy_model.save_pretrained(output_dir)
    policy_tokenizer.save_pretrained(output_dir)
    artifact_logger.log_checkpoint_note(epoch=CONFIG.num_train_epochs - 1, checkpoint_dir=output_dir, prefix="grpo")
    return output_dir


def generate_trajectory_with_model(task: MCPTask, model_name: str, turns: int | None = None) -> List[RefinementStep]:
    from grpo.rl_utils import generate_feedback as rl_generate_feedback

    T = turns or CONFIG.num_turns
    trajectory: List[RefinementStep] = []
    for t in range(T):
        if t == 0:
            code = generate_completion(model_name, build_prompt(task))
        else:
            refinement_prompt = dedent(
                f"""
                {build_prompt(task)}

                Previous attempt:
                ```python
                {trajectory[-1].code}
                ```

                Feedback:
                {trajectory[-1].feedback}

                Provide an improved implementation.
                """
            )
            code = generate_completion(model_name, refinement_prompt)
        reward = compute_reward(task, code)
        feedback = rl_generate_feedback(task, code, reward)
        trajectory.append(RefinementStep(code=code, reward=reward, feedback=feedback))
    return trajectory


def evaluate_policy_multi_turn(policy_model: str, tasks: List[str], samples_per_task: int = 2) -> Dict[str, Any]:
    """Evaluate a policy with multi-turn rollouts using the numeric reward."""
    results = []
    for task_name in tasks:
        task = TASK_LIBRARY[task_name]
        for _ in range(samples_per_task):
            traj = generate_trajectory_with_model(task, policy_model)
            total = discounted_reward(traj)
            results.append({"task": task_name, "total_reward": total, "final_reward": traj[-1].reward})
    avg_total = float(np.mean([r["total_reward"] for r in results])) if results else 0.0
    avg_final = float(np.mean([r["final_reward"] for r in results])) if results else 0.0
    return {"avg_discounted_reward": avg_total, "avg_final_reward": avg_final, "details": results}

