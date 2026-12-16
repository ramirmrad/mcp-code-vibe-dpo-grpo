import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path("")
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)
ARTIFACT_SUBDIRS = {
    "runs": ARTIFACT_DIR / "runs",
    "samples": ARTIFACT_DIR / "samples",
    "metrics": ARTIFACT_DIR / "metrics",
    "checkpoints": ARTIFACT_DIR / "checkpoints",
}
for _path in ARTIFACT_SUBDIRS.values():
    _path.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# MODEL_DEFAULTS = {
#     "reference_model": "Qwen/Qwen2.5-Coder-14B",
#     "policy_model": "Qwen/Qwen2.5-Coder-14B",
#     "judge_model": "google/gemma-3-4b-it",
# }

MODEL_DEFAULTS = {
    "reference_model": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "policy_model": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "judge_model": "Qwen/Qwen3-4B-Instruct-2507",
}


def _env_flag(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.lower() in {"1", "true", "yes", "y", "on"}


def _env_value(name: str, default: str) -> str:
    val = os.getenv(name)
    return val if val else default


@dataclass
class ProjectConfig:
    reference_model: str = MODEL_DEFAULTS["reference_model"]
    policy_model: str = MODEL_DEFAULTS["policy_model"]
    judge_model: str = MODEL_DEFAULTS["judge_model"]
    artifact_dir: Path = ARTIFACT_DIR
    artifact_runs_dir: Path = ARTIFACT_SUBDIRS["runs"]
    artifact_samples_dir: Path = ARTIFACT_SUBDIRS["samples"]
    artifact_metrics_dir: Path = ARTIFACT_SUBDIRS["metrics"]
    artifact_checkpoints_dir: Path = ARTIFACT_SUBDIRS["checkpoints"]
    max_new_tokens: int = 512
    temperature: float = 0.4
    beta: float = 0.05
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    learning_rate: float = 3e-6
    num_train_epochs: int = 50
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    human_seed_path: Path = ARTIFACT_DIR / "human_preferences.json"
    judge_use_self_consistency: bool = True
    judge_self_consistency_votes: int = 3
    enable_style_metrics: bool = False
    reward_use_unit_tests: bool = False
    eval_use_unit_tests: bool = True
    # MetaSpatial-style parameters
    num_turns: int = 5  # T: refinement steps per trajectory
    num_trajectories: int = 3  # G: parallel trajectories per sample
    gamma: float = 0.9  # discount factor
    epsilon: float = 0.2  # PPO clip range
    kl_beta: float = 0.01  # KL penalty coefficient
    w_compile: float = 0.3  # reward weight for compilation success
    w_judge: float = 0.7  # reward weight for judge numeric score


def _build_config() -> ProjectConfig:
    cfg = ProjectConfig()
    cfg.reference_model = _env_value("MCP_REFERENCE_MODEL", MODEL_DEFAULTS["reference_model"])
    cfg.policy_model = _env_value("MCP_POLICY_MODEL", MODEL_DEFAULTS["policy_model"])
    cfg.judge_model = _env_value("MCP_JUDGE_MODEL", MODEL_DEFAULTS["judge_model"])
    cfg.max_new_tokens = int(os.getenv("MCP_MAX_NEW_TOKENS", cfg.max_new_tokens))
    cfg.temperature = float(os.getenv("MCP_TEMPERATURE", cfg.temperature))
    cfg.reward_use_unit_tests = _env_flag("MCP_REWARD_USE_UNIT_TESTS", cfg.reward_use_unit_tests)
    cfg.eval_use_unit_tests = _env_flag("MCP_EVAL_USE_UNIT_TESTS", cfg.eval_use_unit_tests)
    return cfg


CONFIG = _build_config()
seed_everything()

