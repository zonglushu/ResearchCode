import yaml
from dataclasses import dataclass
from typing import Any
from accelerate import Accelerator
from torch.utils.data import DataLoader
import torch
from tqdm import tqdm

from utils.logger import get_logger
from utils.common import set_seed
from utils.saver import save_checkpoint
from model.loader import load_model_and_tokenizer
from trainer.dataset import make_dataset
from trainer.collate import collate_fn


@dataclass
class TrainConfig:
    model_name: str
    output_dir: str
    seed: int = 42
    max_steps: int = 100
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    warmup_steps: int = 0
    log_every: int = 10
    save_every: int = 50
    mixed_precision: str = "fp16"
    use_gradient_checkpointing: bool = False
    dataset: Any = None
    tokenizer: Any = None


def load_config(path: str) -> TrainConfig:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return TrainConfig(**cfg)


def train(cfg_path: str):
    cfg = load_config(cfg_path)
    logger = get_logger()
    set_seed(cfg.seed)

    accelerator = Accelerator(mixed_precision=cfg.mixed_precision)
    logger.info(f"Accelerator initialized: {accelerator.state}")

    model, tokenizer = load_model_and_tokenizer(
        cfg.model_name, use_gradient_checkpointing=cfg.use_gradient_checkpointing
    )

    ds = make_dataset(
        name=cfg.dataset["name"],
        split=cfg.dataset["split"],
        text_field=cfg.dataset["text_field"],
    )

    dl = DataLoader(
        ds,
        batch_size=cfg.per_device_train_batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer, max_length=cfg.tokenizer.get("max_length", 512)),
    )

    model = model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    model, optimizer, dl = accelerator.prepare(model, optimizer, dl)

    global_step = 0
    progress = tqdm(total=cfg.max_steps, disable=not accelerator.is_local_main_process)
    for batch in dl:
        with accelerator.accumulate(model):
            outputs = model(**batch)
            loss = outputs.loss
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()

        global_step += 1
        if accelerator.is_local_main_process and global_step % cfg.log_every == 0:
            logger.info(f"step={global_step} loss={loss.item():.4f}")
        if accelerator.is_local_main_process and global_step % cfg.save_every == 0:
            unwrapped = accelerator.unwrap_model(model)
            path = save_checkpoint({"model_state_dict": unwrapped.state_dict()}, cfg.output_dir, global_step)
            logger.info(f"saved checkpoint: {path}")
        progress.update(1)
        if global_step >= cfg.max_steps:
            break

    if accelerator.is_local_main_process:
        unwrapped = accelerator.unwrap_model(model)
        path = save_checkpoint({"model_state_dict": unwrapped.state_dict()}, cfg.output_dir, global_step)
        logger.info(f"final checkpoint saved: {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    args = parser.parse_args()
    train(args.config)
