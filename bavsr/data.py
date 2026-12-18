"""Dataset for the npy + csv format written by prepare_grid.py / prepare_data.py.

Each csv row: npy (file in <root>/npy), text, frames. Clips are uint8 (T,96,96) mouth crops.
Returns float [0,1] (T,88,88) crops and Auto-AVSR sentencepiece token ids.
"""
import csv
import os
import random

import numpy as np
import sentencepiece
import torch
from torch.utils.data import Dataset

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP_MODEL = os.path.join(HERE, "spm", "unigram", "unigram5000.model")
SP_UNITS = os.path.join(HERE, "spm", "unigram", "unigram5000_units.txt")
MEAN, STD = 0.421, 0.165  # Auto-AVSR grayscale normalisation


class TextTransform:
    """Same tokenisation as Auto-AVSR (sentencepiece unigram-5000)."""

    def __init__(self):
        self.spm = sentencepiece.SentencePieceProcessor(model_file=SP_MODEL)
        units = open(SP_UNITS, encoding="utf8").read().splitlines()
        self.hashmap = {u.split()[0]: u.split()[-1] for u in units}
        self.token_list = ["<blank>"] + list(self.hashmap.keys()) + ["<eos>"]

    def tokenize(self, text):
        pieces = self.spm.EncodeAsPieces(text)
        return torch.tensor([int(self.hashmap.get(p, self.hashmap["<unk>"])) for p in pieces])

    def post_process(self, ids):
        ids = [int(i) for i in ids if int(i) != -1]
        s = "".join(self.token_list[i] for i in ids).replace("<space>", " ")
        return s.replace("\u2581", " ").replace("<eos>", "").strip()


class MouthClips(Dataset):
    def __init__(self, root, split, train, text=None, limit=0):
        self.root, self.train = root, train
        self.text = text or TextTransform()
        with open(os.path.join(root, f"{split}.csv")) as f:
            self.rows = list(csv.DictReader(f))
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = np.load(os.path.join(self.root, "npy", r["npy"]))  # (T,96,96) uint8
        if self.train:
            oy, ox = random.randint(0, 8), random.randint(0, 8)
        else:
            oy = ox = 4
        x = x[:, oy:oy + 88, ox:ox + 88]
        x = torch.from_numpy(np.ascontiguousarray(x)).float() / 255.0
        return {"input": x, "target": self.text.tokenize(r["text"]), "text": r["text"], "id": r["npy"]}


def collate(batch):
    lengths = torch.tensor([len(b["input"]) for b in batch])
    T = int(lengths.max())
    X = torch.zeros(len(batch), T, 88, 88)
    for i, b in enumerate(batch):
        X[i, : len(b["input"])] = b["input"]
    tl = max(len(b["target"]) for b in batch)
    Y = torch.full((len(batch), tl), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        Y[i, : len(b["target"])] = b["target"]
    return {"x": X, "lengths": lengths, "targets": Y, "texts": [b["text"] for b in batch], "ids": [b["id"] for b in batch]}


def normalise(x, lengths):
    """(B,T,88,88) in [0,1] -> (B,T,1,88,88) normalised, padding left at 0."""
    mask = (torch.arange(x.size(1), device=x.device)[None] < lengths.to(x.device)[:, None]).float()
    x = (x - MEAN) / STD * mask[:, :, None, None]
    return x.unsqueeze(2)


def time_mask(x, lengths, window=10, stride=25):
    """Auto-AVSR style adaptive time masking on a normalised (B,T,1,H,W) batch."""
    x = x.clone()
    for b in range(x.size(0)):
        T = int(lengths[b])
        for _ in range(int((T + stride - 0.1) // stride)):
            w = random.randrange(0, window)
            if T - w <= 0 or w == 0:
                continue
            s = random.randrange(0, T - w)
            x[b, s:s + w] = 0
    return x
