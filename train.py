"""
train.py
========
Unified training script for:

    Phase 1  --mode cbow
        Pre-train CBOW embeddings on Wikipedia corpus.

    Phase 2  --mode classify
        Fine-tune 1D CNN + Attention sentiment classifier on Financial PhraseBank.
        Warm-starts the embedding table from Phase 1.

Features
--------
  • Automatic Mixed Precision (torch.cuda.amp)
  • Weights & Biases experiment tracking
  • Cosine LR scheduler with linear warm-up
  • Gradient norm logging and clipping
  • Best-model checkpointing (by validation Macro F1)
  • Deterministic seeding

CLI
---
    # Phase 1: pre-train CBOW
    python train.py --mode cbow --config config.yaml

    # Phase 2: train sentiment classifier (loads saved CBOW automatically)
    python train.py --mode classify --config config.yaml

    # Skip W&B (offline dev)
    python train.py --mode classify --config config.yaml --no-wandb
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from data_loader import (
    CBOWDataset,
    SentimentDataset,
    build_unigram_table,
    compute_class_weights,
    load_phrasebank,
    load_wiki_sentences,
    make_cbow_loader,
    make_sentiment_loaders,
)
from model import CBOWNegSampling, SentimentClassifier
from tokenizer import BPETokenizer

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------
def resolve_device(preference: str = "auto") -> torch.device:
    if preference == "cuda" or (preference == "auto" and torch.cuda.is_available()):
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")
    logger.info("Using device: %s", dev)
    if dev.type == "cuda":
        logger.info(
            "GPU: %s  |  VRAM: %.1f GB",
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_properties(0).total_memory / 1e9,
        )
    return dev


# ---------------------------------------------------------------------------
# LR Scheduler with linear warm-up + cosine decay
# ---------------------------------------------------------------------------
def build_scheduler(
    optimizer:     optim.Optimizer,
    warmup_steps:  int,
    total_steps:   int,
) -> SequentialLR:
    warmup = LinearLR(optimizer, start_factor=1e-4, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps))
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


# ---------------------------------------------------------------------------
# Gradient norm
# ---------------------------------------------------------------------------
def grad_norm(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().data.norm(2).item() ** 2
    return math.sqrt(total)


# ---------------------------------------------------------------------------
# W&B initialisation (gracefully disabled with --no-wandb)
# ---------------------------------------------------------------------------
def init_wandb(cfg: dict, mode: str, enabled: bool) -> Optional[object]:
    if not enabled:
        return None
    try:
        import wandb
        run = wandb.init(
            project=cfg["wandb"]["project"],
            entity=cfg["wandb"]["entity"],
            tags=cfg["wandb"]["tags"] + [mode],
            config={
                "cbow":       cfg["cbow"],
                "classifier": cfg["classifier"],
                "tokenizer":  cfg["tokenizer"],
                "system":     cfg["system"],
            },
        )
        return run
    except ImportError:
        logger.warning("wandb not installed — experiment tracking disabled.")
        return None


# ===========================================================================
# Phase 1: CBOW Pre-training
# ===========================================================================
def train_cbow(cfg: dict, device: torch.device, use_wandb: bool) -> None:
    paths  = cfg["paths"]
    c_cbow = cfg["cbow"]
    c_tok  = cfg["tokenizer"]
    c_sys  = cfg["system"]
    seed   = cfg["seed"]
    set_seed(seed)

    # ── Load / train tokenizer ──────────────────────────────────────────────
    tok_path = Path(paths["tokenizer_save"])
    if tok_path.exists():
        logger.info("Loading existing tokenizer from %s", tok_path)
        tokenizer = BPETokenizer.load(tok_path)
    else:
        logger.info("Training BPE tokenizer …")
        sentences = load_wiki_sentences(paths["wiki_corpus"], cfg["corpus"]["max_sentences"])
        tokenizer = BPETokenizer(vocab_size=c_tok["vocab_size"])
        tokenizer.train(sentences)
        tokenizer.save(tok_path)

    # ── Build CBOW dataset ──────────────────────────────────────────────────
    sentences = load_wiki_sentences(paths["wiki_corpus"], cfg["corpus"]["max_sentences"])
    dataset   = CBOWDataset(sentences, tokenizer, window=c_cbow["window"])
    loader    = make_cbow_loader(
        dataset, c_cbow["batch_size"],
        num_workers=c_sys["num_workers"],
        pin_memory=c_sys["pin_memory"],
    )

    # ── Unigram noise distribution ──────────────────────────────────────────
    unigram = build_unigram_table(
        sentences, tokenizer,
        power=c_cbow["unigram_power"],
        device=device,
    )

    # ── Model ───────────────────────────────────────────────────────────────
    vocab_size = tokenizer.vocab_size_actual
    model      = CBOWNegSampling(vocab_size, c_cbow["embed_dim"]).to(device)
    optimizer  = optim.Adam(model.parameters(), lr=c_cbow["lr"])
    scaler     = GradScaler(enabled=c_sys["amp"] and device.type == "cuda")

    total_steps = c_cbow["epochs"] * len(loader)
    scheduler   = build_scheduler(optimizer, c_cbow["warmup_steps"], total_steps)

    # ── W&B ────────────────────────────────────────────────────────────────
    run = init_wandb(cfg, "cbow", use_wandb)

    logger.info(
        "CBOW training: %d epochs | %d batches/epoch | vocab=%d | dim=%d",
        c_cbow["epochs"], len(loader), vocab_size, c_cbow["embed_dim"],
    )

    best_loss  = float("inf")
    step       = 0
    log_interval = cfg["wandb"]["log_interval"]
    K           = c_cbow["neg_samples"]

    for epoch in range(1, c_cbow["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for ctx, tgt in loader:
            ctx = ctx.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            neg = torch.multinomial(
                unigram, tgt.size(0) * K, replacement=True
            ).view(tgt.size(0), K)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=c_sys["amp"] and device.type == "cuda"):
                loss = model(ctx, tgt, neg)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            gnorm = grad_norm(model)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            step += 1

            if step % log_interval == 0 and run is not None:
                run.log({"cbow/loss": loss.item(), "cbow/grad_norm": gnorm, "cbow/step": step})

        avg_loss = epoch_loss / len(loader)
        elapsed  = time.time() - t0
        logger.info("CBOW Epoch %3d/%d | Loss %.4f | %.1fs", epoch, c_cbow["epochs"], avg_loss, elapsed)

        if run is not None:
            run.log({"cbow/epoch_loss": avg_loss, "cbow/epoch": epoch})

        if avg_loss < best_loss:
            best_loss = avg_loss
            _save_cbow(model, tokenizer, paths["cbow_save"])
            logger.info("  ✓ New best CBOW saved (loss=%.4f)", best_loss)

    if run is not None:
        run.finish()
    logger.info("CBOW pre-training complete. Best loss: %.4f", best_loss)


def _save_cbow(model: CBOWNegSampling, tokenizer: BPETokenizer, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict()}, path)
    logger.info("CBOW model saved to %s", path)


# ===========================================================================
# Phase 2: Sentiment Classifier
# ===========================================================================
def train_classifier(cfg: dict, device: torch.device, use_wandb: bool) -> None:
    paths  = cfg["paths"]
    c_clf  = cfg["classifier"]
    c_sys  = cfg["system"]
    seed   = cfg["seed"]
    set_seed(seed)

    # ── Tokenizer ───────────────────────────────────────────────────────────
    tok_path = Path(paths["tokenizer_save"])
    if not tok_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at '{tok_path}'. "
            "Run `python train.py --mode cbow` first."
        )
    tokenizer = BPETokenizer.load(tok_path)

    # ── Data ────────────────────────────────────────────────────────────────
    texts, labels = load_phrasebank(paths["phrasebank"])
    idx           = np.arange(len(texts))
    idx_train, idx_test = train_test_split(
        idx, test_size=0.2, random_state=seed, stratify=labels
    )

    max_len       = c_clf["max_seq_len"]
    train_ds      = SentimentDataset([texts[i] for i in idx_train],
                                     [labels[i] for i in idx_train],
                                     tokenizer, max_len)
    test_ds       = SentimentDataset([texts[i] for i in idx_test],
                                     [labels[i] for i in idx_test],
                                     tokenizer, max_len)

    train_loader, test_loader = make_sentiment_loaders(
        train_ds, test_ds,
        c_clf["batch_size"],
        num_workers=c_sys["num_workers"],
        pin_memory=c_sys["pin_memory"],
    )

    # ── Model ────────────────────────────────────────────────────────────────
    vocab_size = tokenizer.vocab_size_actual
    model = SentimentClassifier(
        vocab_size   = vocab_size,
        embed_dim    = cfg["cbow"]["embed_dim"],
        cnn_channels = c_clf["cnn_channels"],
        kernel_sizes = c_clf["kernel_sizes"],
        cnn_dropout  = c_clf["cnn_dropout"],
        num_heads    = c_clf["num_heads"],
        attn_dropout = c_clf["attn_dropout"],
        hidden_dim   = c_clf["hidden_dim"],
        num_classes  = c_clf["num_classes"],
        head_dropout = c_clf["head_dropout"],
        pad_idx      = tokenizer.pad_id,
    ).to(device)

    logger.info("Classifier parameters: %d", model.count_parameters())

    # ── Warm-start embeddings from CBOW ─────────────────────────────────────
    cbow_path = Path(paths["cbow_save"])
    if cbow_path.exists():
        logger.info("Loading CBOW weights from %s", cbow_path)
        cbow_tmp = CBOWNegSampling(vocab_size, cfg["cbow"]["embed_dim"])
        ckpt = torch.load(cbow_path, map_location="cpu")
        cbow_tmp.load_state_dict(ckpt["model_state"])
        model.load_cbow_weights(cbow_tmp)
        del cbow_tmp
        logger.info("Embedding table warm-started from CBOW (fine-tuning enabled).")
    else:
        logger.warning(
            "No CBOW checkpoint at '%s' — training from scratch.", cbow_path
        )

    # ── Loss + optimizer + scheduler ────────────────────────────────────────
    if c_clf["class_weights"] == "balanced":
        cw = compute_class_weights(labels, c_clf["num_classes"]).to(device)
    else:
        cw = None

    criterion = nn.CrossEntropyLoss(
        weight        = cw,
        label_smoothing = c_clf.get("label_smoothing", 0.05),
    )

    optimizer  = optim.AdamW(
        model.parameters(),
        lr           = c_clf["lr"],
        weight_decay = c_clf["weight_decay"],
    )
    scaler     = GradScaler(enabled=c_sys["amp"] and device.type == "cuda")
    total_steps = c_clf["epochs"] * len(train_loader)
    scheduler   = build_scheduler(optimizer, warmup_steps=200, total_steps=total_steps)

    # ── W&B ─────────────────────────────────────────────────────────────────
    run = init_wandb(cfg, "classify", use_wandb)

    log_interval = cfg["wandb"]["log_interval"]
    clf_save     = Path(paths["clf_save"])
    clf_save.parent.mkdir(parents=True, exist_ok=True)

    best_f1 = 0.0
    step    = 0

    # ── Training loop ────────────────────────────────────────────────────────
    for epoch in range(1, c_clf["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for tokens, mask, labels_batch in train_loader:
            tokens       = tokens.to(device, non_blocking=True)
            mask         = mask.to(device, non_blocking=True)
            labels_batch = labels_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=c_sys["amp"] and device.type == "cuda"):
                logits = model(tokens, mask)
                loss   = criterion(logits, labels_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            gnorm = grad_norm(model)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            step += 1

            if step % log_interval == 0 and run is not None:
                run.log({
                    "clf/loss":      loss.item(),
                    "clf/grad_norm": gnorm,
                    "clf/lr":        optimizer.param_groups[0]["lr"],
                    "clf/step":      step,
                })

        # ── Validation ───────────────────────────────────────────────────────
        val_f1, val_acc, val_loss = _evaluate(model, test_loader, criterion, device, c_sys["amp"])
        elapsed = time.time() - t0

        logger.info(
            "Epoch %3d/%d | loss=%.4f | val_loss=%.4f | val_F1=%.4f | val_acc=%.4f | %.1fs",
            epoch, c_clf["epochs"], epoch_loss / len(train_loader),
            val_loss, val_f1, val_acc, elapsed,
        )

        if run is not None:
            run.log({
                "clf/epoch_loss": epoch_loss / len(train_loader),
                "clf/val_loss":   val_loss,
                "clf/val_f1":     val_f1,
                "clf/val_acc":    val_acc,
                "clf/epoch":      epoch,
            })

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "val_f1":      val_f1,
                "cfg":         cfg,
            }, clf_save)
            logger.info("  ✓ New best classifier saved (F1=%.4f)", best_f1)

    if run is not None:
        run.finish()
    logger.info("Classifier training complete. Best val Macro F1: %.4f", best_f1)


@torch.no_grad()
def _evaluate(
    model:    nn.Module,
    loader:   torch.utils.data.DataLoader,
    criterion: nn.Module,
    device:   torch.device,
    amp:      bool,
) -> Tuple[float, float, float]:
    model.eval()
    all_preds:  List[int] = []
    all_labels: List[int] = []
    total_loss  = 0.0

    for tokens, mask, labels_batch in loader:
        tokens       = tokens.to(device, non_blocking=True)
        mask         = mask.to(device, non_blocking=True)
        labels_batch = labels_batch.to(device, non_blocking=True)

        with autocast(enabled=amp and device.type == "cuda"):
            logits = model(tokens, mask)
            loss   = criterion(logits, labels_batch)

        total_loss  += loss.item()
        preds        = logits.argmax(dim=-1).cpu().tolist()
        all_preds   .extend(preds)
        all_labels  .extend(labels_batch.cpu().tolist())

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    accuracy  = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    avg_loss  = total_loss / len(loader)
    return macro_f1, accuracy, avg_loss


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train CBOW or Sentiment Classifier.")
    parser.add_argument("--mode",     choices=["cbow", "classify", "all"], default="all")
    parser.add_argument("--config",   default="config.yaml")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    args = parser.parse_args()

    cfg    = yaml.safe_load(open(args.config))
    device = resolve_device(cfg["system"]["device"])

    use_wandb = not args.no_wandb

    if args.mode in ("cbow", "all"):
        train_cbow(cfg, device, use_wandb)

    if args.mode in ("classify", "all"):
        train_classifier(cfg, device, use_wandb)


if __name__ == "__main__":
    main()
