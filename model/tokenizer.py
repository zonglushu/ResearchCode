from transformers import PreTrainedTokenizerBase


def configure_tokenizer(tok: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
    # Ensure pad token exists for causal models
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok
