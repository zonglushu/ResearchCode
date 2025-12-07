import os
import torch
from typing import Any, Dict


def save_checkpoint(state: Dict[str, Any], out_dir: str, step: int) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"checkpoint-{step}.pt")
    torch.save(state, path)
    return path


def latest_checkpoint_path(out_dir: str) -> str | None:
    if not os.path.isdir(out_dir):
        return None
    candidates = [f for f in os.listdir(out_dir) if f.startswith("checkpoint-") and f.endswith(".pt")]
    if not candidates:
        return None
    # sort by step
    candidates.sort(key=lambda x: int(x.split("-")[1].split(".")[0]))
    return os.path.join(out_dir, candidates[-1])


def load_checkpoint(path: str) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu")
