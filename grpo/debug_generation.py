
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from grpo.config import CONFIG
from grpo.models import load_causal_lm, generate_completion, build_prompt
from mcp_vibe.tasks import TASK_LIBRARY

def test_generation_training_mode():
    task = TASK_LIBRARY['filesystem']
    prompt = build_prompt(task)
    
    print(f"--- Prompt Preview ---\n{prompt[-100:]}\n----------------------")
    
    # 1. Load model (simulating run_grpo)
    tokenizer, model = load_causal_lm(CONFIG.policy_model)
    
    # 2. Apply training settings
    print("Setting model to train mode and use_cache=False...")
    model.train()
    model.config.use_cache = False
    
    # 3. Generate
    inputs = tokenizer([prompt], return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    
    print(f"Generating with max_new_tokens={CONFIG.max_new_tokens}...")
    
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=CONFIG.max_new_tokens,
            temperature=CONFIG.temperature,
            do_sample=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
    
    decoded_output = tokenizer.decode(output[0], skip_special_tokens=True)
    
    print(f"\n--- Raw Token IDs (last 50) ---\n{output[0][-50:].tolist()}")
    
    print(f"Prompt length (chars): {len(prompt)}")
    print(f"Decoded prefix (len(prompt)): '{decoded_output[:len(prompt)]}'")
    print(f"Decoded suffix (start): '{decoded_output[len(prompt):len(prompt)+20]}'")

    # Check slicing
    sliced_completion = decoded_output[len(prompt):].strip()
    print(f"\n--- Sliced Completion ---\n'{sliced_completion}'")
    
    if sliced_completion == "```python" or len(sliced_completion) < 20:
        print("\n[FAIL] Generation failed or truncated!")
    else:
        print("\n[SUCCESS] Generation worked!")

if __name__ == "__main__":
    test_generation_training_mode()

