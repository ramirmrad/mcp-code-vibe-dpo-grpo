import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, Optional

import numpy as np

from grpo.config import CONFIG
from mcp_vibe.harness import _execute_candidate, run_task_tests
from grpo.judge import tinyllama_judge
from grpo.models import build_prompt, generate_completion
from mcp_vibe.tasks import MCPTask


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


class ArtifactLogger:
    """Lightweight helper to persist per-epoch metrics and model samples."""

    def __init__(self, base_dir: Path):
        self.base_dir = _ensure_dir(Path(base_dir))
        self.samples_dir = _ensure_dir(self.base_dir / "samples")
        self.metrics_dir = _ensure_dir(self.base_dir / "metrics")
        self.checkpoints_dir = _ensure_dir(self.base_dir / "checkpoints")

    def log_epoch(
        self,
        epoch: int,
        metrics: Dict[str, Any],
        trajectories: Optional[List[Dict[str, Any]]] = None,
        prefix: str = "grpo",
    ) -> None:
        timestamp = datetime.utcnow().isoformat()
        record = {"epoch": epoch, "timestamp": timestamp, **metrics}
        metrics_path = self.metrics_dir / f"{prefix}_metrics.jsonl"
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=float) + "\n")
        if trajectories:
            samples_path = self.samples_dir / f"{prefix}_epoch_{epoch:03d}_samples.json"
            payload = {"epoch": epoch, "timestamp": timestamp, "trajectories": trajectories}
            samples_path.write_text(json.dumps(payload, indent=2, default=str))

    def log_checkpoint_note(self, epoch: int, checkpoint_dir: Path, prefix: str = "grpo") -> None:
        note = {
            "epoch": epoch,
            "timestamp": datetime.utcnow().isoformat(),
            "checkpoint_dir": str(checkpoint_dir),
        }
        note_path = self.checkpoints_dir / f"{prefix}_checkpoints.jsonl"
        with note_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(note, default=str) + "\n")


def serialize_trajectory(task_name: str, trajectory: List["RefinementStep"]) -> Dict[str, Any]:
    return {
        "task": task_name,
        "discounted_reward": discounted_reward(trajectory),
        "steps": [
            {
                "code": step.code,
                "reward": step.reward,
                "feedback": step.feedback,
            }
            for step in trajectory
        ],
    }


def check_compiles(code: str) -> float:
    """Return 1.0 if the candidate code executes successfully, else 0.0."""
    try:
        _execute_candidate(code)
        return 1.0
    except Exception:
        return 0.0


def compute_reward(task: MCPTask, code: str, tests: Optional[Dict[str, Any]] = None) -> float:
    """Composite reward: 0.3 * compile success + 0.7 * judge numeric score."""
    compile_ok = check_compiles(code)
    tests_result = tests
    if CONFIG.reward_use_unit_tests and tests_result is None:
        tests_result = run_task_tests(task, code)
    judge_score = tinyllama_judge.score_numeric(task, code, tests=tests_result)
    return CONFIG.w_compile * compile_ok + CONFIG.w_judge * judge_score


@dataclass
class RefinementStep:
    code: str
    reward: float
    feedback: str


def generate_initial(task: MCPTask) -> str:
    """Generate an initial solution for the task."""
    return generate_completion(CONFIG.policy_model, build_prompt(task))


def generate_refinement(task: MCPTask, previous_step: RefinementStep) -> str:
    """Generate a refinement conditioned on the previous attempt and feedback."""
    refinement_prompt = dedent(
        f"""
        {build_prompt(task)}

        Previous attempt:
        ```python
        {previous_step.code}
        ```

        Feedback:
        {previous_step.feedback}

        Provide an improved implementation.
        """
    )
    return generate_completion(CONFIG.policy_model, refinement_prompt)


def generate_feedback(task: MCPTask, code: str, reward: float) -> str:
    compile_ok = check_compiles(code)
    return f"reward={reward:.3f}, compile={'yes' if compile_ok else 'no'} for task {task.name}."


def generate_trajectory(task: MCPTask, turns: int | None = None) -> List[RefinementStep]:
    T = turns or CONFIG.num_turns
    trajectory: List[RefinementStep] = []
    for t in range(T):
        if t == 0:
            code = generate_initial(task)
        else:
            code = generate_refinement(task, trajectory[-1])
        reward = compute_reward(task, code)
        feedback = generate_feedback(task, code, reward)
        trajectory.append(RefinementStep(code=code, reward=reward, feedback=feedback))
    return trajectory


def discounted_reward(trajectory: List[RefinementStep], gamma: float | None = None) -> float:
    g = gamma or CONFIG.gamma
    return sum((g**t) * step.reward for t, step in enumerate(trajectory))


def compute_advantages(trajectories: List[List[RefinementStep]]) -> List[float]:
    """Group-normalized advantages across parallel trajectories (G per sample)."""
    rewards = [discounted_reward(traj) for traj in trajectories]
    mu = float(np.mean(rewards)) if rewards else 0.0
    sigma = float(np.std(rewards) + 1e-8)
    return [(r - mu) / sigma for r in rewards]

