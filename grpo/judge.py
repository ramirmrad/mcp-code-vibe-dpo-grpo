import json
import logging
import re
from collections import Counter
from textwrap import dedent
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import StoppingCriteriaList

from grpo.config import CONFIG
from mcp_vibe.harness import run_task_tests, summarize_test_outcome
from grpo.models import AttemptStopper, load_causal_lm, _model_cache, _tokenizer_cache
from mcp_vibe.tasks import MCPTask, TASK_LIBRARY

logger = logging.getLogger(__name__)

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

JUDGE_SCORE_PROMPT = dedent(
    """
    You are scoring a single MCP server attempt on four categories:
    1) Correctness & coverage, 2) Safety & error handling, 3) Clarity & readability, 4) Structure & extensibility.
    Return ONLY one overall integer score from 1 (poor) to 10 (excellent).
    Respond with the integer alone—no words, labels, units, or punctuation.
    If uncertain, choose the closest integer.

    Example 1:
    Prompt: "Implement a JSON parser"
    Tests summary: PASS (3/3)
    Code: (complete, well-documented code)
    Score: 8

    Example 2:
    Prompt: "Create a file reader"
    Tests summary: FAIL (1/3)
    Code: (buggy, incomplete code)
    Score: 3

    Now score this attempt:

    Prompt: {task_prompt}
    Tests summary: {tests_summary}
    Code:
    ```python
    {code}
    ```

    Score:"""
)

JUDGE_SCORE_REMINDER = dedent(
    """
    IMPORTANT: Output ONLY a single digit from 1 to 10. Nothing else.
    Examples of valid responses: 1, 5, 7, 10
    Examples of INVALID responses: "Score: 7", "I think 7", "7/10"

    Prompt: {task_prompt}
    Tests summary: {tests_summary}

    Your score (just the number):"""
)


class LLMJudge:
    def __init__(
        self,
        model_name: str,
        use_self_consistency: bool = False,
        votes: int = 3,
    ):
        self.model_name = model_name
        self.use_self_consistency = use_self_consistency
        self.votes = max(1, votes)

    def _pipeline(self):
        tokenizer, model = load_causal_lm(self.model_name, load_in_4bit=True)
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

    def score_numeric(
        self,
        task: MCPTask,
        code: str,
        tests: Optional[Dict[str, Any]] = None,
    ) -> float:
        tokenizer, model, _stopper = self._pipeline()
        tests_summary = summarize_test_outcome(tests) if tests else "Not run"
        prompt_kwargs = {
            "task_prompt": task.prompt.strip(),
            "tests_summary": tests_summary,
            "code": code,
        }
        numeric_source = None
        logger.info(
            "Judge numeric start task=%s model=%s code_chars=%d tests_summary=%s",
            task.name,
            self.model_name,
            len(code or ""),
            tests_summary,
        )

        def _apply_chat_template(content: str) -> str:
            """Apply chat template for instruction-tuned models."""
            messages = [
                {"role": "system", "content": "You are a code quality scorer. Output only a single integer from 1 to 10."},
                {"role": "user", "content": content},
            ]
            try:
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                # Fallback for models without chat template
                return content

        def _generate_score(
            prompt_text: str,
            max_new_tokens: int = 64,
            use_chat_template: bool = True,
        ) -> Tuple[str, str]:
            prompt_origin = "chat_template" if use_chat_template else "plain_prompt"
            try:
                if use_chat_template:
                    prompt_text = _apply_chat_template(prompt_text)
                prompt_preview = prompt_text[:400].replace("\n", "\\n")
                logger.info(
                    "Judge generate begin origin=%s prompt_chars=%d max_new=%d",
                    prompt_origin,
                    len(prompt_text),
                    max_new_tokens,
                )
                logger.debug("Judge prompt preview (%s): %s", prompt_origin, prompt_preview)

                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
                eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
                # Avoid double-BOS if the prompt already starts with one (common in chat templates)
                add_special = True
                if tokenizer.bos_token and prompt_text.startswith(tokenizer.bos_token):
                    add_special = False
                
                inputs = tokenizer([prompt_text], return_tensors="pt", padding=True, add_special_tokens=add_special)
                input_ids = inputs["input_ids"].to(model.device)
                attention_mask = inputs["attention_mask"].to(model.device)
                logger.debug(
                    "Judge input tensor shape=%s device=%s",
                    tuple(input_ids.shape),
                    model.device,
                )

                with torch.no_grad():
                    output = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=max_new_tokens,
                        min_new_tokens=1,
                        do_sample=False,
                        repetition_penalty=1.1,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                    )
                generated_ids = output[0][input_ids.shape[-1] :]
                gen_tokens = generated_ids.detach().cpu().tolist()
                gen_token_strs = tokenizer.convert_ids_to_tokens(gen_tokens)
                logger.info(
                    "Judge generation finished origin=%s new_tokens=%d all_special=%s",
                    prompt_origin,
                    len(gen_tokens),
                    bool(gen_tokens and all(t in {pad_id, eos_id} for t in gen_tokens)),
                )
                logger.debug(
                    "Judge first tokens (%s): %s",
                    prompt_origin,
                    gen_tokens[:20],
                )
                logger.info(
                    "Judge first tokens text (%s): %s",
                    prompt_origin,
                    gen_token_strs[:20],
                )
                decoded_raw = tokenizer.decode(generated_ids, skip_special_tokens=False)
                decoded_clean = tokenizer.decode(generated_ids, skip_special_tokens=True)
                decoded_trim = decoded_clean.strip()
                logger.info(
                    "Judge decode origin=%s clean_len=%d raw_len=%d clean_preview=%r raw_preview=%r",
                    prompt_origin,
                    len(decoded_trim),
                    len(decoded_raw),
                    decoded_trim[:120],
                    decoded_raw[:120],
                )
                # If we only got pad/eos tokens, attempt a sampled fallback without repetition penalty
                only_pad = bool(gen_tokens) and set(gen_tokens) == {pad_id}
                if decoded_trim == "" and only_pad:
                    logger.warning(
                        "Judge generation produced only pad tokens; retrying sampled fallback origin=%s",
                        prompt_origin,
                    )
                    with torch.no_grad():
                        output = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=max_new_tokens,
                            min_new_tokens=1,
                            temperature=0.7,
                            top_p=0.9,
                            do_sample=True,
                            repetition_penalty=1.0,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                        )
                    generated_ids = output[0][input_ids.shape[-1] :]
                    gen_tokens = generated_ids.detach().cpu().tolist()
                    gen_token_strs = tokenizer.convert_ids_to_tokens(gen_tokens)
                    logger.info(
                        "Judge sampled fallback origin=%s tokens=%d first_tokens=%s",
                        prompt_origin,
                        len(gen_tokens),
                        gen_token_strs[:20],
                    )
                    decoded_raw = tokenizer.decode(generated_ids, skip_special_tokens=False)
                    decoded_clean = tokenizer.decode(generated_ids, skip_special_tokens=True)
                    decoded_trim = decoded_clean.strip()
                    logger.info(
                        "Judge sampled fallback decode origin=%s clean_len=%d raw_len=%d clean_preview=%r raw_preview=%r",
                        prompt_origin,
                        len(decoded_trim),
                        len(decoded_raw),
                        decoded_trim[:120],
                        decoded_raw[:120],
                    )
                return decoded_trim, decoded_raw
            except Exception:
                logger.exception("Judge generation failed origin=%s use_chat_template=%s", prompt_origin, use_chat_template)
                return "", ""

        decoded_chat, raw_chat = _generate_score(JUDGE_SCORE_PROMPT.format(**prompt_kwargs))
        numeric = self._extract_score(decoded_chat) or self._extract_score(raw_chat)
        if numeric is not None:
            numeric_source = "chat"
        decoded_plain = ""
        raw_plain = ""
        reminder_chat = ""
        reminder_chat_raw = ""
        reminder_plain = ""
        reminder_plain_raw = ""
        if numeric is None:
            decoded_plain, raw_plain = _generate_score(
                JUDGE_SCORE_PROMPT.format(**prompt_kwargs), use_chat_template=False
            )
            numeric = self._extract_score(decoded_plain) or self._extract_score(raw_plain)
            if numeric is not None:
                numeric_source = "plain"
        if numeric is None:
            logging.warning(
                "Judge numeric score missing; retrying with reminder. Raw chat='%s' plain='%s'",
                decoded_chat,
                decoded_plain,
            )
            reminder_chat, reminder_chat_raw = _generate_score(
                JUDGE_SCORE_REMINDER.format(**prompt_kwargs), max_new_tokens=24
            )
            numeric = self._extract_score(reminder_chat) or self._extract_score(reminder_chat_raw)
            if numeric is not None:
                numeric_source = "reminder_chat"
        if numeric is None:
            reminder_plain, reminder_plain_raw = _generate_score(
                JUDGE_SCORE_REMINDER.format(**prompt_kwargs),
                max_new_tokens=24,
                use_chat_template=False,
            )
            numeric = self._extract_score(reminder_plain) or self._extract_score(reminder_plain_raw)
            if numeric is not None:
                numeric_source = "reminder_plain"
        if numeric is None:
            logging.error(
                "Judge numeric score still missing after reminder; defaulting to 5. Raw outputs: chat='%s' plain='%s' reminder_chat='%s' reminder_plain='%s'",
                decoded_chat,
                decoded_plain,
                reminder_chat,
                reminder_plain,
            )
            numeric = 5.0
            numeric_source = "default_fallback"
        normalized = max(0.0, min(10.0, numeric)) / 10.0
        logger.info(
            "Judge numeric finalized source=%s raw=%.3f normalized=%.3f raw_outputs chat=%r plain=%r reminder_chat=%r reminder_plain=%r raw_chat=%r raw_plain=%r raw_reminder_chat=%r raw_reminder_plain=%r",
            numeric_source,
            numeric,
            normalized,
            decoded_chat,
            decoded_plain,
            reminder_chat,
            reminder_plain,
            raw_chat,
            raw_plain,
            reminder_chat_raw,
            reminder_plain_raw,
        )
        return normalized

    def _build_prompt(
        self,
        task: MCPTask,
        code_a: str,
        code_b: str,
        tests_a: Dict[str, Any],
        tests_b: Dict[str, Any],
    ) -> str:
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
        inputs = tokenizer([prompt], return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=256,
            do_sample=False,
            repetition_penalty=1.7,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            stopping_criteria=StoppingCriteriaList([stopper]),
        )
        generated_ids = output[0][input_ids.shape[-1] :]
        decoded = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        choice = self._extract_choice(decoded)
        return choice, decoded

    def _collect_votes(self, prompt: str, tokenizer, model, stopper) -> str:
        ballots = []
        rounds = self.votes if self.use_self_consistency else 1
        for _ in range(rounds):
            choice, decoded = self._run_vote(prompt, tokenizer, model, stopper)
            if choice:
                ballots.append(choice)
                continue
            logging.warning("Judge output missing explicit choice; retrying with reminder. Raw: %s", decoded)
            reminder_prompt = f"{prompt}\\nReminder: Reply with EXACTLY one token: Attempt A or Attempt B. If both fail tests, pick the one with better structure/vibe."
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
        winner = Counter(ballots).most_common(1)[0][0]
        return winner

    @staticmethod
    def _extract_choice(text: str) -> Optional[str]:
        cleaned = re.sub(r"[`*_]+", " ", text or "")
        match = re.search(r"attempt\s+[ab]", cleaned, flags=re.IGNORECASE)
        if match:
            token = match.group(0).strip().title()
            return token.replace("  ", " ")
        answer = re.search(r"answer\s*[:\-]?\s*([ab])", cleaned, flags=re.IGNORECASE)
        if answer:
            return f"Attempt {answer.group(1).upper()}"
        single = re.search(r"\b([ab])\b", cleaned, flags=re.IGNORECASE)
        if single:
            return f"Attempt {single.group(1).upper()}"
        return None

    @staticmethod
    def _extract_score(text: str) -> Optional[float]:
        if not text:
            return None
        # Clean common markdown/formatting artifacts
        cleaned = re.sub(r"[`*_#\[\]]+", " ", text).strip()
        
        # Try to find explicit score patterns first
        # Matches: "Score: 7", "score is 7", "7/10", "rating: 7"
        explicit_patterns = [
            r"(?:score|rating|grade)[:\s]+(\d+(?:\.\d+)?)",
            r"(\d+(?:\.\d+)?)\s*/\s*10",
            r"(?:give|assign|rate)[^\d]*(\d+(?:\.\d+)?)",
        ]
        for pattern in explicit_patterns:
            match = re.search(pattern, cleaned, re.IGNORECASE)
            if match:
                try:
                    val = float(match.group(1))
                    if 0 <= val <= 10:
                        return val
                except ValueError:
                    continue
        
        # Handle spelled-out small integers
        word_to_num = {
            "zero": 0,
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
        }
        word_match = re.search(
            r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten)\b",
            cleaned,
            re.IGNORECASE,
        )
        if word_match:
            return float(word_to_num[word_match.group(1).lower()])

        # Fallback: find any number between 1-10
        match = re.search(r"\b(\d+(?:\.\d+)?)\b", cleaned)
        if match:
            try:
                val = float(match.group(1))
                if 0 <= val <= 10:
                    return val
            except ValueError:
                pass
        return None


tinyllama_judge = LLMJudge(
    CONFIG.judge_model,
    use_self_consistency=CONFIG.judge_use_self_consistency,
    votes=CONFIG.judge_self_consistency_votes,
)


def release_judge() -> None:
    """Free the current judge model/tokenizer from memory."""
    name = tinyllama_judge.model_name
    if name in _model_cache:
        del _model_cache[name]
    if name in _tokenizer_cache:
        del _tokenizer_cache[name]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_alignment(samples: List[Dict[str, str]]) -> Dict[str, Any]:
    if not samples:
        return {"accuracy": 0.0, "kappa": 0.0, "preds": [], "confusion_matrix": {}, "bias": {}}
    gold = []
    preds = []
    for sample in samples:
        task = TASK_LIBRARY[sample["task"]]
        judge_choice = tinyllama_judge.score(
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
    counts_gold = Counter(gold)
    counts_pred = Counter(preds)
    pe = (
        (counts_gold["candidate"] / total) * (counts_pred["candidate"] / total)
        + (counts_gold["baseline"] / total) * (counts_pred["baseline"] / total)
    )
    kappa = (accuracy - pe) / (1 - pe + 1e-8)
    confusion = {
        "gold_candidate_pred_candidate": sum(1 for g, p in zip(gold, preds) if g == "candidate" and p == "candidate"),
        "gold_candidate_pred_baseline": sum(1 for g, p in zip(gold, preds) if g == "candidate" and p == "baseline"),
        "gold_baseline_pred_candidate": sum(1 for g, p in zip(gold, preds) if g == "baseline" and p == "candidate"),
        "gold_baseline_pred_baseline": sum(1 for g, p in zip(gold, preds) if g == "baseline" and p == "baseline"),
    }
    bias = {
        "Attempt A": counts_pred["baseline"] / total,
        "Attempt B": counts_pred["candidate"] / total,
    }
    return {
        "accuracy": accuracy,
        "kappa": kappa,
        "preds": preds,
        "confusion_matrix": confusion,
        "bias": bias,
    }

