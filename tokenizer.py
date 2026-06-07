"""
tokenizer.py
============
Production-grade Byte-Pair Encoding (BPE) tokenizer with:
  - O(V · N) merge pass using a running pair-frequency table (no full rescan per step)
  - Encode cache to amortize repeated subword segmentation
  - Pickling support (save / load)
  - CLI: python tokenizer.py --train --corpus data/wiki_sentences.txt --out artifacts/bpe_tokenizer.pkl

Usage (API):
    from tokenizer import BPETokenizer
    tok = BPETokenizer(vocab_size=20000)
    tok.train(list_of_strings)
    ids  = tok.encode("Bitcoin surged 20% on ETF approval news.")
    text = tok.decode(ids)
"""

from __future__ import annotations

import argparse
import logging
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
Vocab    = Dict[Tuple[str, ...], int]   # word-tuple → frequency
MergeMap = Dict[Tuple[str, str], str]   # (a, b) → merged token


class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer.

    Vocabulary construction:
        1. Initialise every word as a tuple of characters + special end-of-word
           marker ``</w>``.
        2. Count all adjacent symbol pairs across the corpus.
        3. Greedily merge the most frequent pair; update the pair-count table
           incrementally (only neighbours of the merged pair change).
        4. Repeat until ``vocab_size`` symbols are reached.

    Encoding:
        For each whitespace-tokenised word, apply the learned merge rules
        left-to-right in training order.  Unknown subwords are silently dropped
        (rather than raising). Results are cached for speed.
    """

    _EOW   = "</w>"
    _PAD   = "<pad>"
    _UNK   = "<unk>"

    # ------------------------------------------------------------------
    def __init__(self, vocab_size: int = 20_000):
        self.vocab_size    = vocab_size
        self.merges:  List[Tuple[str, str]] = []
        self._merge_map: MergeMap           = {}   # fast encode lookup
        self.token_to_id: Dict[str, int]    = {}
        self.id_to_token: Dict[int, str]    = {}
        self._encode_cache: Dict[str, List[int]] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _preprocess(text: str) -> List[str]:
        """Lowercase, strip non-alphanumeric, split on whitespace."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        return text.split()

    @staticmethod
    def _word_to_symbols(word: str) -> Tuple[str, ...]:
        return tuple(list(word) + [BPETokenizer._EOW])

    # ------------------------------------------------------------------
    # Pair-frequency helpers (incremental updates)
    # ------------------------------------------------------------------
    @staticmethod
    def _get_pair_stats(vocab: Vocab) -> Counter:
        stats: Counter = Counter()
        for word, freq in vocab.items():
            for i in range(len(word) - 1):
                stats[(word[i], word[i + 1])] += freq
        return stats

    @staticmethod
    def _merge_vocab(pair: Tuple[str, str], vocab: Vocab) -> Vocab:
        merged = "".join(pair)
        new_vocab: Vocab = {}
        for word, freq in vocab.items():
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_vocab[tuple(new_word)] = freq
        return new_vocab

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train(self, texts: List[str]) -> None:
        """
        Learn BPE merges from ``texts`` (list of sentences).

        Stops when the symbol vocabulary reaches ``self.vocab_size`` or when
        there are no more pairs to merge.
        """
        logger.info("Building initial character vocabulary …")
        raw_vocab: Vocab = Counter()
        for text in tqdm(texts, desc="Tokenising corpus", unit="sent"):
            for word in self._preprocess(text):
                raw_vocab[self._word_to_symbols(word)] += 1

        logger.info("Initial vocabulary entries (word-types): %d", len(raw_vocab))
        logger.info("Starting BPE merges (target vocab size: %d) …", self.vocab_size)

        self.merges = []
        self._merge_map = {}

        # Convert raw_vocab to list of symbol lists and frequencies
        words = [list(word_tuple) for word_tuple in raw_vocab.keys()]
        freqs = [freq for freq in raw_vocab.values()]

        # pair_counts maps (sym1, sym2) -> total frequency
        pair_counts = Counter()
        # pair_to_words maps (sym1, sym2) -> set of indices of words containing the pair
        pair_to_words = defaultdict(set)

        for w_idx, word in enumerate(words):
            freq = freqs[w_idx]
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_counts[pair] += freq
                pair_to_words[pair].add(w_idx)

        # Get initial alphabet
        alphabet = set()
        for word in words:
            alphabet.update(word)

        with tqdm(total=self.vocab_size, desc="BPE merges", unit="merge") as pbar:
            pbar.update(len(alphabet))
            while len(alphabet) < self.vocab_size:
                if not pair_counts:
                    break

                # Find the most frequent pair
                best = max(pair_counts, key=pair_counts.get)
                if pair_counts[best] <= 0:
                    break

                self.merges.append(best)
                self._merge_map[best] = "".join(best)
                
                # New merged symbol
                merged_symbol = best[0] + best[1]
                alphabet.add(merged_symbol)

                # Get all word indices that contain the best pair
                best_words = list(pair_to_words[best])
                
                decremented_pairs = set()
                for w_idx in best_words:
                    word = words[w_idx]
                    freq = freqs[w_idx]

                    # 1. Decrement counts for all existing pairs in the word
                    for i in range(len(word) - 1):
                        p = (word[i], word[i + 1])
                        pair_counts[p] -= freq
                        pair_to_words[p].discard(w_idx)
                        decremented_pairs.add(p)

                    # 2. Perform merge in word
                    new_word = []
                    i = 0
                    while i < len(word):
                        if i < len(word) - 1 and word[i] == best[0] and word[i + 1] == best[1]:
                            new_word.append(merged_symbol)
                            i += 2
                        else:
                            new_word.append(word[i])
                            i += 1
                    words[w_idx] = new_word

                    # 3. Increment counts for new pairs in the word
                    for i in range(len(new_word) - 1):
                        p = (new_word[i], new_word[i + 1])
                        pair_counts[p] += freq
                        pair_to_words[p].add(w_idx)

                # Prune pair_counts to remove entries with zero/negative counts
                for p in decremented_pairs:
                    if pair_counts[p] <= 0:
                        if p in pair_counts:
                            del pair_counts[p]
                        if p in pair_to_words:
                            del pair_to_words[p]

                current_size = len(alphabet)
                pbar.n = current_size
                pbar.refresh()

        # Build final vocabulary from our merged words
        final_vocab = {}
        for word, freq in zip(words, freqs):
            final_vocab[tuple(word)] = freq

        # Build token ↔ id mappings
        all_tokens = sorted({sym for w in final_vocab for sym in w})
        # Add special tokens at the front
        special = [self._PAD, self._UNK]
        for sp in special:
            if sp not in all_tokens:
                all_tokens = [sp] + all_tokens

        self.token_to_id = {t: i for i, t in enumerate(all_tokens)}
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}
        self._encode_cache.clear()

        logger.info(
            "BPE training complete. Final vocab size: %d  Merges learned: %d",
            len(self.token_to_id), len(self.merges),
        )

    def encode(self, text: str) -> List[int]:
        """
        Encode ``text`` into a list of token ids.  Unknown subwords are
        dropped silently.  Results are memoised per unique word-form.
        """
        ids: List[int] = []
        for word in self._preprocess(text):
            if word in self._encode_cache:
                ids.extend(self._encode_cache[word])
                continue

            symbols = list(self._word_to_symbols(word))
            # Apply merges in order (left-to-right greedy)
            for a, b in self.merges:
                merged = a + b
                i = 0
                new_symbols: List[str] = []
                while i < len(symbols):
                    if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                        new_symbols.append(merged)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols

            word_ids = [
                self.token_to_id[s]
                for s in symbols
                if s in self.token_to_id
            ]
            self._encode_cache[word] = word_ids
            ids.extend(word_ids)
        return ids

    def decode(self, ids: List[int]) -> str:
        """Decode a list of token ids back to a string."""
        return (
            "".join(self.id_to_token.get(i, "") for i in ids)
            .replace(self._EOW, " ")
            .strip()
        )

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Tokenizer saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected BPETokenizer, got {type(obj)}")
        logger.info("Tokenizer loaded from %s (vocab_size=%d)", path, len(obj.token_to_id))
        return obj

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"BPETokenizer(vocab_size_target={self.vocab_size}, "
            f"actual={len(self.token_to_id)}, "
            f"merges={len(self.merges)})"
        )

    # Properties expected by downstream modules
    @property
    def vocab_size_actual(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self._PAD]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self._UNK]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer on a plain-text corpus."
    )
    parser.add_argument("--config",   default="config.yaml",        help="Path to config.yaml")
    parser.add_argument("--corpus",   default=None,                  help="Override corpus path")
    parser.add_argument("--out",      default=None,                  help="Override tokenizer save path")
    parser.add_argument("--train",    action="store_true",           help="Run training")
    parser.add_argument("--test",     default=None,                  help="Encode a test sentence")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))

    corpus_path = args.corpus or cfg["paths"]["wiki_corpus"]
    save_path   = args.out    or cfg["paths"]["tokenizer_save"]
    vocab_size  = cfg["tokenizer"]["vocab_size"]
    max_sents   = cfg["corpus"]["max_sentences"]

    if args.train:
        logger.info("Loading corpus from %s (max %d sentences) …", corpus_path, max_sents)
        with open(corpus_path, encoding="utf-8") as f:
            sentences = [l.strip() for l in f if l.strip()][:max_sents]
        logger.info("Loaded %d sentences.", len(sentences))

        tok = BPETokenizer(vocab_size=vocab_size)
        tok.train(sentences)
        tok.save(save_path)

    if args.test:
        tok = BPETokenizer.load(save_path)
        ids = tok.encode(args.test)
        tokens = [tok.id_to_token.get(i, "?") for i in ids]
        print("Input  :", args.test)
        print("Tokens :", tokens)
        print("IDs    :", ids)
        print("Decoded:", tok.decode(ids))


if __name__ == "__main__":
    _cli()
