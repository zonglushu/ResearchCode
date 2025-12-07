from typing import List, Dict
import torch


def collate_fn(batch: List[Dict[str, str]], tokenizer, max_length: int = 512):
    texts = [item["input"] for item in batch]
    toks = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    # causal LM: labels equal to input_ids, mask pad tokens
    labels = toks["input_ids"].clone()
    labels[toks["attention_mask"] == 0] = -100
    toks["labels"] = labels
    return {k: v for k, v in toks.items()}
