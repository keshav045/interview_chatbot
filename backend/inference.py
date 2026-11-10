"""
Inference generation module for CodeMentor AI.
Handles chat templating, tokenization, greedy/sampling generation, and fallback logic.
"""

import time
from typing import Optional, Any

SYSTEM_PROMPT = "You are a clear and accurate coding interview assistant. Always answer strictly in English using professional technical terminology."

def generate_with_model(
    model: Any,
    tokenizer: Any,
    question: Optional[str] = None,
    messages: Optional[list] = None,
    max_new_tokens: int = 350,
    temperature: float = 0.2
) -> str:
    """Generates an answer using Hugging Face Transformers model and tokenizer."""
    import torch

    if messages and len(messages) > 0:
        # Clone messages and ensure system prompt is present
        msgs = []
        if messages[0].get("role") != "system":
            msgs.append({"role": "system", "content": SYSTEM_PROMPT})
        for m in messages:
            msgs.append({"role": m["role"], "content": m["content"]})
    else:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question or "Provide an overview of technical coding interviews."}
        ]

    # Apply standard Qwen chat template
    inputs = tokenizer.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    if hasattr(inputs, "input_ids"):
        input_ids = inputs.input_ids.to(model.device)
        attention_mask = inputs.attention_mask.to(model.device) if hasattr(inputs, "attention_mask") else None
    elif isinstance(inputs, dict):
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device) if "attention_mask" in inputs else None
    else:
        input_ids = inputs.to(model.device)
        attention_mask = None

    do_sample = temperature > 0.05
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id
    }
    if attention_mask is not None:
        gen_kwargs["attention_mask"] = attention_mask
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9

    with torch.no_grad():
        out = model.generate(input_ids, **gen_kwargs)
        # Extract generated continuation only (skip prompt tokens)
        gen_tokens = out[0][input_ids.shape[1]:]
        return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

def simulated_response(variant: str, question: Optional[str] = None, messages: Optional[list] = None) -> str:
    """
    High-fidelity simulated response generator used when model weights
    have not yet been downloaded to the local CPU machine.
    Demonstrates the difference in style and precision between Base, LoRA, QLoRA, and Full FT.
    """
    if not question and messages:
        # Extract latest user message
        for m in reversed(messages):
            if m.get("role") == "user":
                question = m.get("content", "")
                break
    question = question or "Explain Python coding best practices."
    q_lower = question.lower()
    
    style_intros = {
        "base": "The touched question can be explained as follows:\n\n",
        "lora": "Definition:\n",
        "qlora": "Definition:\n",
        "full": "Definition:\n"
    }

    if "decorator" in q_lower:
        if variant == "base":
            return (
                "Decorators in Python wrap functions. You use @ to put them on functions. "
                "Here is an example:\ndef dec(f):\n    return f\n"
                "They are useful for logging or checking authentication."
            )
        elif variant in ("lora", "qlora"):
            return (
                "A decorator in Python is a callable that accepts another function, extends or modifies "
                "its behavior without modifying its source code, and returns the wrapped callable.\n\n"
                "Explanation:\n"
                "Decorators leverage first-class closures. The `@decorator` syntax is syntactic sugar for `fn = decorator(fn)`.\n\n"
                "Example:\n"
                "```python\n"
                "import functools\n\n"
                "def timer(fn):\n"
                "    @functools.wraps(fn)\n"
                "    def wrapper(*args, **kwargs):\n"
                "        return fn(*args, **kwargs)\n"
                "    return wrapper\n"
                "```\n\n"
                "Complexity:\n"
                "O(1) function frame invocation overhead.\n\n"
                "Caveats:\n"
                "Always decorate inner wrappers with `@functools.wraps` to prevent losing `__name__` and `__doc__` metadata."
            )
        else: # full
            return (
                "A Python decorator is a higher-order function that takes a function or method as an argument, "
                "augments its functionality, and returns a new callable object.\n\n"
                "Explanation:\n"
                "Decorators are executed at definition time rather than runtime. They rely on lexical closures.\n\n"
                "Example:\n"
                "```python\n"
                "import functools\n\n"
                "def debug_logger(func):\n"
                "    @functools.wraps(func)\n"
                "    def wrapper(*args, **kwargs):\n"
                "        return func(*args, **kwargs)\n"
                "    return wrapper\n"
                "```\n\n"
                "Complexity:\n"
                "Time: O(1) runtime dispatch. Space: O(1) closure environment.\n\n"
                "Caveats:\n"
                "Decorating methods requires handling `self`/`cls` bounds."
            )
    elif "two sum" in q_lower or "sum" in q_lower:
        if variant == "base":
            return "You can use two loops to check every pair of numbers until they equal the target. Time is O(N^2)."
        else:
            return (
                "Definition & Approach:\n"
                "Solve Two Sum in single-pass O(N) time using an inverted hash map lookup.\n\n"
                "Example:\n"
                "```python\n"
                "def two_sum(nums, target):\n"
                "    seen = {}\n"
                "    for i, num in enumerate(nums):\n"
                "        diff = target - num\n"
                "        if diff in seen:\n"
                "            return [seen[diff], i]\n"
                "        seen[num] = i\n"
                "    return []\n"
                "```\n\n"
                "Complexity:\n"
                "- Time Complexity: O(N) single scan.\n"
                "- Space Complexity: O(N) hash table.\n\n"
                "Caveats:\n"
                "Assumes exactly one valid pair exists and elements cannot be reused twice."
            )
    else:
        return (
            f"[{variant.upper()} Model Response]\n\n"
            f"Technical Analysis for: '{question}'\n\n"
            "Key Mechanics & Architecture:\n"
            "In software engineering interviews, focus on state management, edge cases, and architectural constraints.\n\n"
            "Complexity:\n"
            "Time: O(N) | Space: O(1) optimal auxiliary allocation.\n\n"
            "Caveats:\n"
            "Be prepared to explain why this approach was selected over alternative implementations."
        )

