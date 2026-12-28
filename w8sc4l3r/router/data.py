"""Reproducible tokenized dataset splits for router training and evaluation."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset


class TokenBlockDataset(Dataset):
    """Non-overlapping contiguous token chunks for causal LM training/eval."""

    def __init__(self, token_ids: torch.Tensor, seq_len: int):
        if token_ids.dim() != 1:
            raise ValueError("token_ids must be a 1D tensor.")
        if seq_len < 2:
            raise ValueError("seq_len must be >= 2.")
        usable = (token_ids.numel() // seq_len) * seq_len
        if usable == 0:
            raise ValueError(f"Not enough tokens ({token_ids.numel()}) for seq_len={seq_len}.")
        self.blocks = token_ids[:usable].view(-1, seq_len).contiguous()

    def __len__(self) -> int:
        return self.blocks.size(0)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.blocks[idx]


def _tokenize_texts(tokenizer, texts: List[str], max_tokens: Optional[int] = None) -> torch.Tensor:
    eos_id = tokenizer.eos_token_id
    chunks: List[int] = []
    for text in texts:
        if not text or not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        chunks.extend(ids)
        if eos_id is not None:
            chunks.append(eos_id)
        if max_tokens is not None and len(chunks) >= max_tokens:
            chunks = chunks[:max_tokens]
            break
    if not chunks:
        raise ValueError("Tokenization produced zero tokens.")
    return torch.tensor(chunks, dtype=torch.long)


def load_wikitext_splits(
    tokenizer,
    *,
    seq_len: int = 128,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    max_train_tokens: Optional[int] = None,
    max_val_tokens: Optional[int] = None,
    max_test_tokens: Optional[int] = None,
) -> Tuple[TokenBlockDataset, TokenBlockDataset, TokenBlockDataset, Dict]:
    """Load official disjoint train/validation/test splits from Hugging Face."""
    from datasets import load_dataset

    raw = load_dataset(dataset_name, dataset_config)
    train_ids = _tokenize_texts(tokenizer, raw["train"]["text"], max_tokens=max_train_tokens)
    val_ids = _tokenize_texts(tokenizer, raw["validation"]["text"], max_tokens=max_val_tokens)
    test_ids = _tokenize_texts(tokenizer, raw["test"]["text"], max_tokens=max_test_tokens)

    train_ds = TokenBlockDataset(train_ids, seq_len)
    val_ds = TokenBlockDataset(val_ids, seq_len)
    test_ds = TokenBlockDataset(test_ids, seq_len)
    meta = {
        "dataset": dataset_name,
        "config": dataset_config,
        "seq_len": seq_len,
        "train_tokens": int(train_ids.numel()),
        "val_tokens": int(val_ids.numel()),
        "test_tokens": int(test_ids.numel()),
        "train_blocks": len(train_ds),
        "val_blocks": len(val_ds),
        "test_blocks": len(test_ds),
    }
    return train_ds, val_ds, test_ds, meta


def load_local_text_splits(
    tokenizer,
    path,
    *,
    seq_len: int = 128,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> Tuple[TokenBlockDataset, TokenBlockDataset, TokenBlockDataset, Dict]:
    """Split a local UTF-8 text file contiguously into disjoint train/val/test."""
    text_path = Path(path)
    text = text_path.read_text(encoding="utf-8")
    ids = _tokenize_texts(tokenizer, [text])
    n = ids.numel()
    n_test = max(seq_len, int(n * test_ratio))
    n_val = max(seq_len, int(n * val_ratio))
    n_train = n - n_val - n_test
    if n_train < seq_len:
        raise ValueError("Local text file is too short for disjoint train/val/test splits.")

    train_ds = TokenBlockDataset(ids[:n_train], seq_len)
    val_ds = TokenBlockDataset(ids[n_train : n_train + n_val], seq_len)
    test_ds = TokenBlockDataset(ids[n_train + n_val :], seq_len)
    meta = {
        "dataset": str(text_path),
        "seq_len": seq_len,
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "test_tokens": int(n_test),
        "train_blocks": len(train_ds),
        "val_blocks": len(val_ds),
        "test_blocks": len(test_ds),
    }
    return train_ds, val_ds, test_ds, meta
