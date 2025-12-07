from typing import Dict, Any
from datasets import load_dataset


def make_dataset(name: str, split: str, text_field: str) -> Any:
    ds = load_dataset(name, split=split)
    if text_field not in ds.features:
        # Fallback: try to build a simple prompt from available fields
        def mapper(ex):
            txt = ex.get(text_field) or ex.get("text") or ""
            return {"text": txt}
        ds = ds.map(mapper)
        ds = ds.rename_column("text", "input")
    else:
        ds = ds.rename_column(text_field, "input")
    ds = ds.remove_columns([c for c in ds.column_names if c != "input"])
    return ds
