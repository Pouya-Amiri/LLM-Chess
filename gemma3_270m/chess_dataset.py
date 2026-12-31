"""Memory-mapped token dataset for the Gemma 3 270M experiments (built by build_data.py)."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PARTS = ("tokens", "offsets", "ctx_lens", "move_start", "move_end")


class ChessDataset(Dataset):
    def __init__(self, tokens_dir):
        self.dir = Path(tokens_dir)
        self.index = json.loads((self.dir / "index.json").read_text())
        self.arrays = {part: [np.load(self.dir / item[f"{part}_file"], mmap_mode="r") for item in self.index["buckets"]]
                       for part in PARTS}
        self.lengths = np.load(self.dir / self.index["lengths_file"], mmap_mode="r")
        self.cumulative = np.cumsum([item["n_rows"] for item in self.index["buckets"]])
        self.n_rows = int(self.cumulative[-1]) if len(self.cumulative) else 0
        if len(self.lengths) != self.n_rows:
            raise ValueError(f"{self.dir}: length array does not match the index")

    def __len__(self):
        return self.n_rows

    def __getitem__(self, index):
        if index < 0:
            index += self.n_rows
        if not 0 <= index < self.n_rows:
            raise IndexError(index)
        bucket = int(np.searchsorted(self.cumulative, index, side="right"))
        local = index - (int(self.cumulative[bucket - 1]) if bucket else 0)
        a = {part: arrays[bucket] for part, arrays in self.arrays.items()}
        ids = a["tokens"][int(a["offsets"][local]):int(a["offsets"][local + 1])].astype(np.int64)
        context = int(a["ctx_lens"][local])
        start, end = int(a["move_start"][local]), int(a["move_end"][local])
        if not 0 < context <= start < end < len(ids):
            raise ValueError(f"row {index}: invalid spans {context} {start} {end} for length {len(ids)}")
        labels = ids.copy()
        labels[:context] = -100
        return {"input_ids": torch.from_numpy(ids), "labels": torch.from_numpy(labels),
                "move_start": start, "move_end": end}


def collate(batch, pad_token_id, multiple=8):
    """Right-pad to a multiple of 8. move_start/move_end index the best-move tokens."""
    inputs = [item["input_ids"] for item in batch]
    out = {
        "input_ids": pad_sequence(inputs, batch_first=True, padding_value=pad_token_id),
        "labels": pad_sequence([item["labels"] for item in batch], batch_first=True, padding_value=-100),
        "attention_mask": pad_sequence([torch.ones_like(x) for x in inputs], batch_first=True, padding_value=0),
        "move_start": torch.tensor([item["move_start"] for item in batch]),
        "move_end": torch.tensor([item["move_end"] for item in batch]),
    }
    extra = (-out["input_ids"].shape[1]) % multiple
    if extra:
        out["input_ids"] = F.pad(out["input_ids"], (0, extra), value=pad_token_id)
        out["labels"] = F.pad(out["labels"], (0, extra), value=-100)
        out["attention_mask"] = F.pad(out["attention_mask"], (0, extra), value=0)
    return out
