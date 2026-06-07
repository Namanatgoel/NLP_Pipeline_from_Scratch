"""
data_loader.py
==============
PyTorch Dataset and DataLoader factories for:
  1. ``CBOWDataset``          — (context_ids, target_id) pairs for CBOW pre-training
  2. ``SentimentDataset``     — (token_ids_padded, label) pairs for the classifier
  3. ``build_unigram_table``  — smoothed unigram noise distribution for negative sampling
  4. Utility: ``load_phrasebank`` — parse the Financial PhraseBank AllAgree file

All DataLoaders are configured with pin_memory=True and num_workers from config.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from math import log
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from tokenizer import BPETokenizer

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ---------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------
LABEL_MAP: Dict[str, int] = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES: List[str]    = ["negative", "neutral", "positive"]


# ---------------------------------------------------------------------------
# 1.  Corpus helpers
# ---------------------------------------------------------------------------
def load_wiki_sentences(path: str, max_sentences: int = 50_000) -> List[str]:
    """Load up to *max_sentences* non-empty lines from a plain-text corpus."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Wiki corpus not found at '{path}'. "
            "Download from https://huggingface.co/datasets/ffatty/plain-text-wikipedia "
            "and place one sentence per line."
        )
    with open(path, encoding="utf-8", errors="replace") as f:
        sentences = [l.strip() for l in f if l.strip()][:max_sentences]
    logger.info("Loaded %d Wikipedia sentences from %s.", len(sentences), path)
    return sentences


def load_phrasebank(path: str) -> Tuple[List[str], List[int]]:
    """
    Parse the Financial PhraseBank ``Sentences_AllAgree.txt`` file.

    Format:  ``<sentence>@<label>``  (label in {negative, neutral, positive})

    Returns
    -------
    texts  : list of sentence strings
    labels : list of integer labels (0 / 1 / 2)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Financial PhraseBank not found at '{path}'. "
            "Download from https://huggingface.co/datasets/takala/financial_phrasebank"
        )

    texts, labels = [], []
    skipped = 0
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line or "@" not in line:
                skipped += 1
                continue
            sentence, label_str = line.rsplit("@", 1)
            label_str = label_str.strip().lower()
            if label_str not in LABEL_MAP:
                skipped += 1
                continue
            texts.append(sentence.strip())
            labels.append(LABEL_MAP[label_str])

    logger.info(
        "PhraseBank loaded: %d samples  (skipped %d malformed lines)  "
        "Distribution: neg=%d  neu=%d  pos=%d",
        len(texts), skipped,
        labels.count(0), labels.count(1), labels.count(2),
    )
    return texts, labels


# ---------------------------------------------------------------------------
# 2.  Unigram noise distribution for negative sampling
# ---------------------------------------------------------------------------
def build_unigram_table(
    texts: List[str],
    tokenizer: BPETokenizer,
    power: float = 0.75,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Build a smoothed unigram probability tensor for negative sampling.

    P(w) ∝ count(w)^power   (power=0.75 per Mikolov et al., 2013)

    Returns a 1-D float32 tensor of length ``vocab_size_actual``.
    """
    vocab_size = tokenizer.vocab_size_actual
    counts = np.zeros(vocab_size, dtype=np.float64)

    for text in texts:
        for tid in tokenizer.encode(text):
            counts[tid] += 1.0

    counts = counts ** power
    total = counts.sum()
    if total == 0:
        raise ValueError("Unigram table is all-zero — corpus may be empty or not encoded.")
    counts /= total

    table = torch.tensor(counts, dtype=torch.float32, device=device)
    logger.info("Unigram noise distribution built (vocab_size=%d).", vocab_size)
    return table


# ---------------------------------------------------------------------------
# 3.  CBOW Dataset
# ---------------------------------------------------------------------------
class CBOWDataset(Dataset):
    """
    Generates (context_ids, target_id) pairs for CBOW negative-sampling training.

    For each position i in a tokenised sentence, context consists of the
    *window* tokens on each side:
        ctx = tokens[i-window : i] + tokens[i+1 : i+window+1]
        tgt = tokens[i]

    Parameters
    ----------
    texts     : list of raw sentence strings
    tokenizer : trained BPETokenizer
    window    : one-sided context window size
    """

    def __init__(
        self,
        texts: List[str],
        tokenizer: BPETokenizer,
        window: int = 8,
    ) -> None:
        self.window = window
        self.ctx_size = 2 * window

        logger.info("Building CBOW dataset (window=%d) from %d texts …", window, len(texts))
        self._ctx:  List[List[int]] = []
        self._tgts: List[int]       = []

        for text in texts:
            tokens = tokenizer.encode(text)
            if len(tokens) < 2 * window + 1:
                continue
            for i in range(window, len(tokens) - window):
                ctx = tokens[i - window: i] + tokens[i + 1: i + window + 1]
                self._ctx.append(ctx)
                self._tgts.append(tokens[i])

        logger.info("CBOW dataset: %d training pairs.", len(self._ctx))

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._tgts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = torch.tensor(self._ctx[idx], dtype=torch.long)
        tgt = torch.tensor(self._tgts[idx], dtype=torch.long)
        return ctx, tgt


# ---------------------------------------------------------------------------
# 4.  Sentiment Dataset
# ---------------------------------------------------------------------------
class SentimentDataset(Dataset):
    """
    Tokenised, padded/truncated dataset for the sentiment classifier.

    Each sample is a fixed-length integer token sequence plus a label.
    Sequences shorter than ``max_len`` are right-padded with ``pad_id``.

    Parameters
    ----------
    texts      : list of raw sentence strings
    labels     : list of integer class labels (0/1/2)
    tokenizer  : trained BPETokenizer
    max_len    : maximum sequence length (tokens)
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: BPETokenizer,
        max_len: int = 128,
    ) -> None:
        assert len(texts) == len(labels), "texts and labels must have the same length"
        self.max_len   = max_len
        self.pad_id    = tokenizer.pad_id

        self._ids:    List[List[int]] = []
        self._labels: List[int]       = list(labels)

        for text in texts:
            ids = tokenizer.encode(text)[:max_len]
            self._ids.append(ids)

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = self._ids[idx]
        length = len(ids)
        # Pad to max_len
        padded = ids + [self.pad_id] * (self.max_len - length)
        tokens = torch.tensor(padded[:self.max_len], dtype=torch.long)
        mask   = (tokens != self.pad_id).float()     # 1 = real token, 0 = pad
        label  = torch.tensor(self._labels[idx],     dtype=torch.long)
        return tokens, mask, label


# ---------------------------------------------------------------------------
# 5.  TF-IDF weights (optional, used in evaluation)
# ---------------------------------------------------------------------------
def compute_idf(texts: List[str], tokenizer: BPETokenizer) -> Dict[int, float]:
    """
    Compute IDF weights for all token ids.

    IDF(t) = log((N + 1) / (df(t) + 1))

    Returns a dict mapping token_id → idf_weight.
    """
    N = len(texts)
    doc_freq: Counter = Counter()
    for text in texts:
        seen = set(tokenizer.encode(text))
        doc_freq.update(seen)

    idf = {tid: log((N + 1) / (df + 1)) for tid, df in doc_freq.items()}
    return idf


# ---------------------------------------------------------------------------
# 6.  DataLoader factories
# ---------------------------------------------------------------------------
def make_cbow_loader(
    dataset: CBOWDataset,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    shuffle: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )


def make_sentiment_loaders(
    train_dataset: SentimentDataset,
    test_dataset:  SentimentDataset,
    batch_size:    int,
    num_workers:   int = 4,
    pin_memory:    bool = True,
) -> Tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# 7.  Class-weight helper
# ---------------------------------------------------------------------------
def compute_class_weights(labels: List[int], num_classes: int = 3) -> torch.Tensor:
    """
    Balanced class weights: w_c = N / (num_classes * count_c)
    Returns a float32 tensor of shape (num_classes,).
    """
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = len(labels) / (num_classes * counts)
    logger.info("Class weights: %s", dict(zip(LABEL_NAMES, weights.tolist())))
    return torch.tensor(weights, dtype=torch.float32)
