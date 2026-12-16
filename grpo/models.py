from typing import Dict, Tuple

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
)

from grpo.config import CONFIG


bnb_config = BitsAndBytesConfig(
    load_in_4bit=False,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

_tokenizer_cache: Dict[str, AutoTokenizer] = {}
_model_cache: Dict[str, AutoModelForCausalLM] = {}


def _ensure_pad_token(tokenizer: AutoTokenizer) -> None:
    """
    Preserve the tokenizer's native pad token. If pad was previously overwritten
    to eos, reset it to the real pad token when available.
    Also sets padding_side to left for decoder-only generation.
    """
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    pad_in_vocab = "<pad>" in vocab

    # If pad is missing, set it to the eos token as a last resort.
    if tokenizer.pad_token_id is None:
        if pad_in_vocab:
            tokenizer.pad_token = "<pad>"
        elif tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
    # If pad was overwritten to eos but a distinct pad token exists, restore it.
    if (
        tokenizer.pad_token is not None
        and tokenizer.eos_token is not None
        and tokenizer.pad_token == tokenizer.eos_token
        and pad_in_vocab
    ):
        tokenizer.pad_token = "<pad>"
    
    # Decoder-only models require left-padding for proper generation
    tokenizer.padding_side = "left"


class AttemptStopper(StoppingCriteria):
    def __init__(self, tokenizer):
        self.tokens = [
            tokenizer("Attempt A", add_special_tokens=False).input_ids,
            tokenizer("Attempt B", add_special_tokens=False).input_ids,
        ]

    def __call__(self, input_ids, scores, **kwargs):
        seq = input_ids[0].tolist()
        return any(seq[-len(t) :] == t for t in self.tokens if len(seq) >= len(t))


def load_causal_lm(model_name: str, use_cache: bool = True, load_in_4bit: bool = False) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    if use_cache and model_name in _tokenizer_cache and model_name in _model_cache:
        tokenizer = _tokenizer_cache[model_name]
        model = _model_cache[model_name]
        _ensure_pad_token(tokenizer)
        return tokenizer, model

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, fix_mistral_regex=True)
    _ensure_pad_token(tokenizer)
    config = AutoConfig.from_pretrained(model_name)
    is_prequantized = getattr(config, "quantization_config", None) is not None

    load_kwargs = {"device_map": "auto"}
    if not is_prequantized:
        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            load_kwargs["quantization_config"] = bnb_config
        else:
             load_kwargs["torch_dtype"] = torch.bfloat16


    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **load_kwargs,
    )
    model.config.use_cache = False

    for module_name, module in model.named_modules():
        if "lora" in module_name:
            for name, param in module.named_parameters():
                param.data = param.data.to(torch.bfloat16)

    if use_cache:
        _tokenizer_cache[model_name] = tokenizer
        _model_cache[model_name] = model
    return tokenizer, model


def generate_completion(model_name: str, prompt: str, max_new_tokens: int | None = None) -> str:
    tokenizer, model = load_causal_lm(model_name)
    inputs = tokenizer([prompt], return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens or CONFIG.max_new_tokens,
            temperature=CONFIG.temperature,
            do_sample=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
    completion = tokenizer.decode(output[0], skip_special_tokens=True)
    return completion[len(prompt) :].strip()


PROMPT_TEMPLATE = (
    "You are an elite software engineer designing a {task_name} implementation that follows the Model Context Protocol (MCP).\n"
    "Requirements:\n"
    "- Follow the prompt faithfully.\n"
    "- Maintain readability, modularity, and docstrings.\n"
    "- Prefer type hints and precise exceptions.\n"
    "Provided starter code:\n"
    "```python\n"
    "{starter}\n"
    "```\n"
    "Complete the implementation below:\n"
)


def build_prompt(task) -> str:
    return PROMPT_TEMPLATE.format(task_name=task.name, starter=task.starter_code)

