"""DPO pipeline: judge calibration, preference-data generation, LoRA DPO, evaluation.

Converted from the original Colab notebook. Model names, prompts, judge logic and
hyperparameters are unchanged from the run whose outputs are in ``results/dpo/``.
Changes made in the conversion:

* Cells became functions; nothing runs at import time.
* Tasks, test harness and human seed labels come from the shared ``mcp_vibe`` package.
  The only behavioural difference from the notebook is a fix to the filesystem test
  string (see "Known issues" in the README).
* The training judge variable was renamed ``tinyllama_judge`` -> ``train_judge``, since it
  is a Qwen model, and the checkpoint directory ``tinyllama-dpo`` -> ``dpo-lora``, since it
  holds Llama-3.1-8B LoRA adapters.
* Google Drive mounting and copy helpers were removed; eval stats are written under
  ``artifacts/evals`` by default.

Roles of the four models (see ``ProjectConfig``):

* ``baseline_model`` (TinyLlama-1.1B-Chat): a weaker generator. It produces "Attempt A"
  in every preference pair and every evaluation comparison. It is **not** the DPO
  reference policy.
* ``policy_model`` (Llama-3.1-8B-Instruct): produces "Attempt B" when building the
  preference data, and is the model fine-tuned with LoRA DPO.
* DPO reference policy: ``DPOTrainer(ref_model=None, peft_config=...)``. With a PEFT
  adapter, TRL uses the same base model with the adapter disabled as the reference,
  i.e. the frozen 4-bit Llama-3.1-8B-Instruct.
* ``judge_model`` (Qwen2.5-7B-Instruct): labels the training preference pairs.
* ``eval_judge_model`` (CodeGemma-7B-it): a different model, used only for evaluation.
"""

from __future__ import annotations

import gc
import json
import logging
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)
from trl import DPOConfig, DPOTrainer

from mcp_vibe.harness import run_task_tests, summarize_test_outcome
from mcp_vibe.seed_library import default_human_seed_examples
from mcp_vibe.tasks import MCPTask, TASK_LIBRARY

ARTIFACT_DIR = Path("artifacts")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class ProjectConfig:
    # Named ``reference_model`` in the original notebook; renamed because it is the
    # weaker comparison baseline, not the DPO reference policy.
    baseline_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    policy_model: str = "meta-llama/Llama-3.1-8B-Instruct"
    judge_model: str = "Qwen/Qwen2.5-7B-Instruct"
    eval_judge_model: str = "google/codegemma-7b-it"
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
    dataset_path: Path = ARTIFACT_DIR / "preference_dataset.jsonl"
    human_seed_path: Path = ARTIFACT_DIR / "human_preferences.json"
    judge_use_self_consistency: bool = True
    judge_self_consistency_votes: int = 3


CONFIG = ProjectConfig()


# ---------------------------------------------------------------------------
# Model loading and generation (all models are loaded in 4-bit NF4)
# ---------------------------------------------------------------------------

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

_tokenizer_cache: Dict[str, AutoTokenizer] = {}
_model_cache: Dict[str, AutoModelForCausalLM] = {}


class AttemptStopper(StoppingCriteria):
    def __init__(self, tokenizer):
        self.tokens = [
            tokenizer("Attempt A", add_special_tokens=False).input_ids,
            tokenizer("Attempt B", add_special_tokens=False).input_ids,
        ]

    def __call__(self, input_ids, scores, **kwargs):
        seq = input_ids[0].tolist()
        return any(seq[-len(t) :] == t for t in self.tokens if len(seq) >= len(t))


def load_causal_lm(model_name: str) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    if model_name in _tokenizer_cache and model_name in _model_cache:
        return _tokenizer_cache[model_name], _model_cache[model_name]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, fix_mistral_regex=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        quantization_config=bnb_config,
    )
    model.config.use_cache = False

    for module_name, module in model.named_modules():
        if "lora" in module_name:
            for _name, param in module.named_parameters():
                param.data = param.data.to(torch.bfloat16)

    _tokenizer_cache[model_name] = tokenizer
    _model_cache[model_name] = model
    return tokenizer, model


def generate_completion(model_name: str, prompt: str, max_new_tokens: int | None = None) -> str:
    tokenizer, model = load_causal_lm(model_name)
    input_ids = tokenizer([prompt], return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **input_ids,
            max_new_tokens=max_new_tokens or CONFIG.max_new_tokens,
            temperature=CONFIG.temperature,
            do_sample=True,
        )
    completion = tokenizer.decode(output[0], skip_special_tokens=True)
    return completion[len(prompt) :].strip()


PROMPT_TEMPLATE = dedent(
    """
    You are an elite software engineer designing a {task_name} implementation that follows the Model Context Protocol (MCP).
    Requirements:
    - Follow the prompt faithfully.
    - Maintain readability, modularity, and docstrings.
    - Prefer type hints and precise exceptions.
    Provided starter code:
    ```python
    {starter}
    ```
    Complete the implementation below:
    """
)


def build_prompt(task: MCPTask) -> str:
    return PROMPT_TEMPLATE.format(task_name=task.name, starter=task.starter_code)


# ---------------------------------------------------------------------------
# Human seed labels and the pairwise LLM judge
# ---------------------------------------------------------------------------


def ensure_human_seed(path: Path) -> List[Dict[str, str]]:
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    seed_examples = default_human_seed_examples()
    path.write_text(json.dumps(seed_examples, indent=2))
    return seed_examples


RUBRIC_TEXT = dedent(
    """
    Rubric (score both attempts independently):
    1. Correctness & coverage: do tests pass, do obvious bugs remain?
    2. Safety & error handling: are failures surfaced and sandbox boundaries respected?
    3. Clarity & readability: naming, comments, docstrings, formatting.
    4. Structure & extensibility: helpers, abstractions, future-proofing.

    Choose whichever attempt wins at least three of the four categories.
    If the score is 2-2, prefer the safer/correct option.
    If both attempts fail tests, pick the one that is closer to completion, easier to fix, and exhibits better structure and style.
    Attempt B is NOT automatically better—do not assume improvement.
    Your final output must be EXACTLY one token: Attempt A or Attempt B.
    """
)

JUDGE_FEWSHOT = dedent(
    """
    Example 1:
    Prompt: "Load a JSON config and fallback to defaults."
    Attempt A tests: PASS (all parser tests green)
    Attempt B tests: FAIL (raises KeyError on missing file)
    Rubric reasoning: Attempt A handles missing files safely and keeps helpers small.
    Final verdict: Attempt A

    Example 2:
    Prompt: "Expose CRUD operations for a task list service."
    Attempt A tests: FAIL (does not persist removals)
    Attempt B tests: PASS (full CRUD, better docstrings)
    Rubric reasoning: Attempt B wins on correctness, clarity, and structure.
    Final verdict: Attempt B
    """
)

JUDGE_PROMPT = dedent(
    """
    {rubric}

    Few-shot references:
    {fewshot}
    ---
    Prompt: {task_prompt}

    Attempt A (baseline):
    Tests summary: {tests_a_summary}
    Tests details: {tests_a}
    Code:
    ```python
    {code_a}
    ```

    Attempt B (candidate):
    Tests summary: {tests_b_summary}
    Tests details: {tests_b}
    Code:
    ```python
    {code_b}
    ```

    Apply the rubric above. Pick the attempt that wins at least three categories.
    Do NOT explain your answer. Output EXACTLY one token: Attempt A or Attempt B.
    Final verdict (respond with only Attempt A or Attempt B):
    """
)


class LLMJudge:
    """Pairwise judge. Greedy decoding; Attempt A is always the baseline, B the candidate."""

    def __init__(self, model_name: str, use_self_consistency: bool = False, votes: int = 3):
        self.model_name = model_name
        self.use_self_consistency = use_self_consistency
        self.votes = max(1, votes)

    def _pipeline(self):
        tokenizer, model = load_causal_lm(self.model_name)
        stopper = AttemptStopper(tokenizer)
        return tokenizer, model, stopper

    def score(
        self,
        task: MCPTask,
        code_a: str,
        code_b: str,
        tests_a: Optional[Dict[str, Any]] = None,
        tests_b: Optional[Dict[str, Any]] = None,
    ) -> str:
        tokenizer, model, stopper = self._pipeline()
        if tests_a is None:
            tests_a = run_task_tests(task, code_a)
        if tests_b is None:
            tests_b = run_task_tests(task, code_b)
        prompt = self._build_prompt(task, code_a, code_b, tests_a, tests_b)
        return self._collect_votes(prompt, tokenizer, model, stopper)

    def _build_prompt(self, task, code_a, code_b, tests_a, tests_b) -> str:
        return JUDGE_PROMPT.format(
            rubric=RUBRIC_TEXT.strip(),
            fewshot=JUDGE_FEWSHOT.strip(),
            task_prompt=task.prompt.strip(),
            code_a=code_a,
            code_b=code_b,
            tests_a_summary=summarize_test_outcome(tests_a),
            tests_b_summary=summarize_test_outcome(tests_b),
            tests_a=json.dumps(tests_a, indent=2),
            tests_b=json.dumps(tests_b, indent=2),
        )

    def _run_vote(self, prompt: str, tokenizer, model, stopper) -> Tuple[Optional[str], str]:
        input_ids = tokenizer([prompt], return_tensors="pt").to(model.device)
        output = model.generate(
            **input_ids,
            max_new_tokens=256,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
            repetition_penalty=1.7,
            stopping_criteria=StoppingCriteriaList([stopper]),
        )
        generated_ids = output[0][input_ids["input_ids"].shape[-1] :]
        decoded = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return self._extract_choice(decoded), decoded

    def _collect_votes(self, prompt: str, tokenizer, model, stopper) -> str:
        # Note: decoding is greedy, so the self-consistency votes are identical.
        ballots = []
        rounds = self.votes if self.use_self_consistency else 1
        for _ in range(rounds):
            choice, decoded = self._run_vote(prompt, tokenizer, model, stopper)
            if choice:
                ballots.append(choice)
                continue
            logging.warning("Judge output missing explicit choice; retrying with reminder. Raw: %s", decoded)
            reminder_prompt = (
                f"{prompt}\nReminder: Reply with EXACTLY one token: Attempt A or Attempt B. "
                "If both fail tests, pick the one with better structure/vibe."
            )
            choice, reminder_decoded = self._run_vote(reminder_prompt, tokenizer, model, stopper)
            if choice:
                ballots.append(choice)
                continue
            logging.error(
                "Judge failed to produce verdict after reminder; defaulting to Attempt A. Raw responses: %s | %s",
                decoded,
                reminder_decoded,
            )
            ballots.append("Attempt A")
        return Counter(ballots).most_common(1)[0][0]

    @staticmethod
    def _extract_choice(text: str) -> Optional[str]:
        import re

        cleaned = re.sub(r"[`*_]+", " ", text or "")
        match = re.search(r"attempt\s+[ab]", cleaned, flags=re.IGNORECASE)
        if match:
            return match.group(0).strip().title().replace("  ", " ")
        answer = re.search(r"answer\s*[:\-]?\s*([ab])", cleaned, flags=re.IGNORECASE)
        if answer:
            return f"Attempt {answer.group(1).upper()}"
        single = re.search(r"\b([ab])\b", cleaned, flags=re.IGNORECASE)
        if single:
            return f"Attempt {single.group(1).upper()}"
        return None


train_judge = LLMJudge(
    CONFIG.judge_model,
    use_self_consistency=CONFIG.judge_use_self_consistency,
    votes=CONFIG.judge_self_consistency_votes,
)


def release_model(name: str) -> None:
    """Free a cached model/tokenizer from memory."""
    _model_cache.pop(name, None)
    _tokenizer_cache.pop(name, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_judge() -> None:
    release_model(train_judge.model_name)


def compute_alignment(samples: List[Dict[str, str]]) -> Dict[str, Any]:
    """Agreement between the training judge and human seed labels (accuracy, Cohen's kappa)."""
    if not samples:
        return {"accuracy": 0.0, "kappa": 0.0, "preds": [], "confusion_matrix": {}, "bias": {}}
    gold, preds = [], []
    for sample in samples:
        task = TASK_LIBRARY[sample["task"]]
        judge_choice = train_judge.score(
            task,
            sample.get("baseline_code", ""),
            sample.get("candidate_code", ""),
            tests_a=sample.get("baseline_tests"),
            tests_b=sample.get("candidate_tests"),
        )
        gold.append(sample["preferred"])
        preds.append("candidate" if judge_choice == "Attempt B" else "baseline")
    total = len(gold)
    accuracy = sum(g == p for g, p in zip(gold, preds)) / total
    counts_gold, counts_pred = Counter(gold), Counter(preds)
    pe = (counts_gold["candidate"] / total) * (counts_pred["candidate"] / total) + (
        counts_gold["baseline"] / total
    ) * (counts_pred["baseline"] / total)
    kappa = (accuracy - pe) / (1 - pe + 1e-8)
    confusion = {
        "gold_candidate_pred_candidate": sum(1 for g, p in zip(gold, preds) if g == "candidate" and p == "candidate"),
        "gold_candidate_pred_baseline": sum(1 for g, p in zip(gold, preds) if g == "candidate" and p == "baseline"),
        "gold_baseline_pred_candidate": sum(1 for g, p in zip(gold, preds) if g == "baseline" and p == "candidate"),
        "gold_baseline_pred_baseline": sum(1 for g, p in zip(gold, preds) if g == "baseline" and p == "baseline"),
    }
    bias = {"Attempt A": counts_pred["baseline"] / total, "Attempt B": counts_pred["candidate"] / total}
    return {"accuracy": accuracy, "kappa": kappa, "preds": preds, "confusion_matrix": confusion, "bias": bias}


# ---------------------------------------------------------------------------
# Preference data: TinyLlama (A) vs. Llama-3.1-8B (B), labelled by the Qwen judge
# ---------------------------------------------------------------------------


def build_preference_example(task: MCPTask) -> Dict[str, object]:
    prompt = build_prompt(task)
    baseline_code = generate_completion(CONFIG.baseline_model, prompt)
    candidate_code = generate_completion(CONFIG.policy_model, prompt)
    baseline_metrics = {"tests": run_task_tests(task, baseline_code)}
    candidate_metrics = {"tests": run_task_tests(task, candidate_code)}
    judge_choice = train_judge.score(
        task,
        baseline_code,
        candidate_code,
        tests_a=baseline_metrics["tests"],
        tests_b=candidate_metrics["tests"],
    )
    if not baseline_metrics["tests"]["passed"] and not candidate_metrics["tests"]["passed"]:
        logging.warning("Both attempts failed tests for task %s. Judge falling back to structure/vibe cues.", task.name)
    preferred = "chosen" if judge_choice == "Attempt B" else "rejected"
    return {
        "prompt": prompt,
        "task": task.name,
        "chosen": candidate_code if preferred == "chosen" else baseline_code,
        "rejected": baseline_code if preferred == "chosen" else candidate_code,
        "baseline_code": baseline_code,
        "candidate_code": candidate_code,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
    }


def build_dataset(tasks: List[str], samples_per_task: int = 32) -> List[Dict[str, object]]:
    dataset = []
    for task_name in tasks:
        task = TASK_LIBRARY[task_name]
        for _ in range(samples_per_task):
            dataset.append(build_preference_example(task))
    CONFIG.dataset_path.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.dataset_path.write_text("\n".join(json.dumps(row) for row in dataset))
    return dataset


def load_preference_dataset(path: Path) -> Dataset:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------
# LoRA DPO on Llama-3.1-8B-Instruct (4-bit)
# ---------------------------------------------------------------------------


def run_dpo(preference_dataset: Dataset, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    policy_tokenizer, policy_model = load_causal_lm(CONFIG.policy_model)
    policy_model = prepare_model_for_kbit_training(policy_model)
    policy_model.gradient_checkpointing_enable()
    policy_model.config.use_cache = False

    dpo_config = DPOConfig(
        beta=CONFIG.beta,
        per_device_train_batch_size=CONFIG.per_device_train_batch_size,
        gradient_accumulation_steps=CONFIG.gradient_accumulation_steps,
        learning_rate=CONFIG.learning_rate,
        num_train_epochs=CONFIG.num_train_epochs,
        output_dir=str(output_dir),
        logging_steps=10,
        optim="paged_adamw_8bit",
    )

    # No target_modules given, so PEFT uses its default for Llama: q_proj and v_proj.
    lora_config = LoraConfig(
        r=CONFIG.lora_r,
        lora_alpha=CONFIG.lora_alpha,
        lora_dropout=CONFIG.lora_dropout,
        task_type="CAUSAL_LM",
    )

    # ref_model=None with a peft_config: TRL uses the adapter-disabled base model
    # (frozen Llama-3.1-8B-Instruct) as the reference policy.
    trainer = DPOTrainer(
        model=policy_model,
        ref_model=None,
        args=dpo_config,
        train_dataset=preference_dataset,
        peft_config=lora_config,
    )
    trainer.train()

    (output_dir / "training_log.json").write_text(json.dumps(trainer.state.log_history, indent=2, default=float))
    trainer.save_model()
    policy_tokenizer.save_pretrained(output_dir)
    return output_dir


def load_trained_policy(checkpoint_dir: Path) -> Tuple[AutoTokenizer, torch.nn.Module]:
    """Load the fine-tuned policy (4-bit base + LoRA adapters) from a checkpoint folder."""
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(checkpoint_dir)
    _tokenizer, base_model = load_causal_lm(CONFIG.policy_model)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    peft_model = PeftModel.from_pretrained(base_model, checkpoint_dir)
    peft_model.eval()
    return tokenizer, peft_model


# ---------------------------------------------------------------------------
# Evaluation: DPO policy (B) vs. TinyLlama baseline (A), judged by CodeGemma-7B
# ---------------------------------------------------------------------------


def evaluate_policy_with_model(model, tokenizer, tasks: List[str], samples_per_task: int = 10) -> Dict[str, object]:
    total = wins = ref_pass = pol_pass = 0
    eval_judge = LLMJudge(CONFIG.eval_judge_model, use_self_consistency=False, votes=CONFIG.judge_self_consistency_votes)
    qualitative: List[Dict[str, object]] = []
    for task_name in tasks:
        task = TASK_LIBRARY[task_name]
        for _ in range(samples_per_task):
            prompt = build_prompt(task)
            ref_code = generate_completion(CONFIG.baseline_model, prompt)
            input_ids = tokenizer([prompt], return_tensors="pt").to(model.device)
            with torch.no_grad():
                output = model.generate(
                    **input_ids,
                    max_new_tokens=CONFIG.max_new_tokens,
                    temperature=CONFIG.temperature,
                    do_sample=True,
                )
            pol_code = tokenizer.decode(output[0], skip_special_tokens=True)[len(prompt) :].strip()
            ref_tests = run_task_tests(task, ref_code)
            pol_tests = run_task_tests(task, pol_code)
            ref_pass += int(ref_tests["passed"])
            pol_pass += int(pol_tests["passed"])
            judge_choice = eval_judge.score(task, ref_code, pol_code, tests_a=ref_tests, tests_b=pol_tests)
            wins += int(judge_choice == "Attempt B")
            total += 1
            qualitative.append(
                {
                    "task": task_name,
                    "prompt": task.prompt.strip(),
                    # Key names kept from the original run's output files:
                    # "reference_*" is the TinyLlama baseline.
                    "reference_code": ref_code,
                    "policy_code": pol_code,
                    "reference_tests": ref_tests,
                    "policy_tests": pol_tests,
                    "judge_choice": judge_choice,
                }
            )
    return {
        "win_rate": wins / total,
        "policy_pass_rate": pol_pass / total,
        "reference_pass_rate": ref_pass / total,
        "details": qualitative,
    }


def save_eval_stats(eval_stats: Dict[str, object], out_dir: Path = ARTIFACT_DIR / "evals") -> Path:
    if not eval_stats:
        raise ValueError("eval_stats is empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"eval_stats_{timestamp}.json"
    out_path.write_text(json.dumps(eval_stats, indent=2, default=str))
    print(f"Saved eval stats to {out_path}")
    return out_path
