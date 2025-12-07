from typing import Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from .tokenizer import configure_tokenizer


def load_model_and_tokenizer(model_name: str, use_gradient_checkpointing: bool = False) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tok = configure_tokenizer(tok)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
    return model, tok
