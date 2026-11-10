"""
Model loader and runtime adapter switcher for CodeMentor AI.
Implements the multi-adapter design specified in Phase 7:
- Base model loaded once into memory
- LoRA and QLoRA adapters attached by name and activated via model.set_adapter()
- Base model inference via with model.disable_adapter()
- Lazy loading for full fine-tuned checkpoint
- Graceful offline/simulation mode when weights are not present locally
"""

import os
import logging
from typing import Optional, Any
from backend.inference import generate_with_model, simulated_response

logger = logging.getLogger("model_loader")

BASE_MODEL_NAME = os.getenv("BASE_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
LORA_PATH = os.getenv("LORA_ADAPTER_PATH", "models/lora_s42")
QLORA_PATH = os.getenv("QLORA_ADAPTER_PATH", "models/qlora_s42")
FULL_FT_PATH = os.getenv("FULL_FT_MODEL_PATH", "models/full_ft")
DEVICE = os.getenv("DEVICE", "cpu")

class ModelManager:
    def __init__(self):
        self.base_model = None
        self.peft_model = None
        self.full_model = None
        self.tokenizer = None
        self.loaded_adapters = []
        self.is_real_model_loaded = False

    def initialize(self):
        """Attempts to load PyTorch base model and PEFT adapters if present."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel

            # Check if base model or adapters exist locally
            if not os.path.exists(LORA_PATH) and not os.path.exists(QLORA_PATH) and not os.path.exists(FULL_FT_PATH):
                logger.info("No local fine-tuned checkpoints found on disk. Operating in development simulation mode.")
                return

            print(f"Loading base tokenizer from {BASE_MODEL_NAME}...")
            self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"

            print(f"Loading base model on {dev}...")
            self.base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME,
                dtype=dtype,
                device_map=dev
            )

            # Attach LoRA adapter
            if os.path.exists(LORA_PATH):
                print(f"Attaching LoRA adapter from {LORA_PATH}...")
                self.peft_model = PeftModel.from_pretrained(self.base_model, LORA_PATH, adapter_name="lora")
                self.loaded_adapters.append("lora")

            # Attach QLoRA adapter
            if os.path.exists(QLORA_PATH):
                print(f"Attaching QLoRA adapter from {QLORA_PATH}...")
                if self.peft_model is None:
                    self.peft_model = PeftModel.from_pretrained(self.base_model, QLORA_PATH, adapter_name="qlora")
                else:
                    self.peft_model.load_adapter(QLORA_PATH, adapter_name="qlora")
                self.loaded_adapters.append("qlora")

            self.is_real_model_loaded = True
            print(f"Successfully loaded model with adapters: {self.loaded_adapters}")

        except Exception as e:
            logger.warning(f"Could not load real model into memory: {e}. Falling back to simulation.")
            self.is_real_model_loaded = False

    def generate_answer(
        self,
        variant: str,
        question: Optional[str] = None,
        messages: Optional[list] = None,
        max_new_tokens: int = 350,
        temperature: float = 0.2
    ) -> str:
        """
        Dispatches request to appropriate model variant.
        - base: with model.disable_adapter()
        - lora: model.set_adapter("lora")
        - qlora: model.set_adapter("qlora")
        - full: full fine-tuned model checkpoint
        """
        if not self.is_real_model_loaded:
            return simulated_response(variant, question=question, messages=messages)

        import torch

        if variant == "base":
            if self.peft_model is not None:
                with self.peft_model.disable_adapter():
                    return generate_with_model(self.peft_model, self.tokenizer, question=question, messages=messages, max_new_tokens=max_new_tokens, temperature=temperature)
            elif self.base_model is not None:
                return generate_with_model(self.base_model, self.tokenizer, question=question, messages=messages, max_new_tokens=max_new_tokens, temperature=temperature)

        elif variant in ("lora", "qlora"):
            if self.peft_model is not None and variant in self.loaded_adapters:
                self.peft_model.set_adapter(variant)
                return generate_with_model(self.peft_model, self.tokenizer, question=question, messages=messages, max_new_tokens=max_new_tokens, temperature=temperature)

        elif variant == "full":
            if self.full_model is None and os.path.exists(FULL_FT_PATH):
                from transformers import AutoModelForCausalLM
                print(f"Lazy loading full fine-tuned model from {FULL_FT_PATH}...")
                self.full_model = AutoModelForCausalLM.from_pretrained(
                    FULL_FT_PATH,
                    dtype=torch.float32,
                    device_map="auto"
                )
            if self.full_model is not None:
                return generate_with_model(self.full_model, self.tokenizer, question=question, messages=messages, max_new_tokens=max_new_tokens, temperature=temperature)

        # Fallback if variant adapter is absent
        return simulated_response(variant, question=question, messages=messages)

# Global manager instance
manager = ModelManager()

def get_model_manager() -> ModelManager:
    return manager

