import yaml
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.logger import get_logger
from utils.saver import latest_checkpoint_path, load_checkpoint


def load_cfg(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(checkpoint_dir: str, model_name: str):
    logger = get_logger()
    logger.info(f"Loading model: {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)

    ckpt = latest_checkpoint_path(checkpoint_dir)
    if ckpt:
        logger.info(f"Loading checkpoint: {ckpt}")
        state = load_checkpoint(ckpt)
        model.load_state_dict(state["model_state_dict"], strict=False)
    else:
        logger.info("No checkpoint found; using base weights.")
    model.eval()
    return model, tok


def generate(model, tok, prompt: str, **gen_kwargs):
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    return tok.decode(out[0], skip_special_tokens=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/inference.yaml")
    parser.add_argument("--prompt", type=str, default=None)
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    model, tok = load_model(cfg["checkpoint_dir"], cfg["model_name"]) 

    prompt = args.prompt or cfg.get("default_prompt", "Hello!")
    text = generate(
        model,
        tok,
        prompt,
        max_new_tokens=cfg.get("max_new_tokens", 128),
        temperature=cfg.get("temperature", 0.7),
        top_p=cfg.get("top_p", 0.9),
        top_k=cfg.get("top_k", 50),
        repetition_penalty=cfg.get("repetition_penalty", 1.1),
    )
    print(text)
