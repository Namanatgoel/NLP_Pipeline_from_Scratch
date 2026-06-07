"""
evaluate.py
===========
Comprehensive evaluation and inference module.

Metrics computed
----------------
  • Macro / Weighted / Per-class F1
  • Accuracy
  • Confusion matrix (saved as PNG)
  • Inference latency (mean ± std over N warmup-then-measure passes)
  • VRAM footprint (bytes, before and after model load)
  • Comparison against VADER baseline

CLI
---
    # Full evaluation on test split
    python evaluate.py --config config.yaml

    # Single-sentence inference
    python evaluate.py --config config.yaml --text "Bitcoin ETF approval sent prices soaring."

    # Evaluate VADER baseline only
    python evaluate.py --config config.yaml --vader-only
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import yaml
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.cuda.amp import autocast

from data_loader import (
    LABEL_NAMES,
    SentimentDataset,
    load_phrasebank,
    make_sentiment_loaders,
)
from model import SentimentClassifier
from tokenizer import BPETokenizer

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


# ---------------------------------------------------------------------------
# VADER baseline
# ---------------------------------------------------------------------------
def _vader_available() -> bool:
    try:
        import nltk
        nltk.data.find("sentiment/vader_lexicon.zip")
        return True
    except Exception:
        return False


def build_vader_predictor():
    """Returns a callable: text → label_int (0/1/2)."""
    import nltk
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()

    def predict(text: str) -> int:
        c = sia.polarity_scores(text)["compound"]
        if c > 0.05:
            return 2
        if c < -0.05:
            return 0
        return 1

    return predict


# ---------------------------------------------------------------------------
# VRAM helpers
# ---------------------------------------------------------------------------
def vram_used_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    return 0.0


def log_vram(tag: str) -> None:
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated()  / 1e6
        resv  = torch.cuda.memory_reserved()   / 1e6
        logger.info("[VRAM %s]  Allocated: %.1f MB | Reserved: %.1f MB", tag, alloc, resv)


# ---------------------------------------------------------------------------
# Latency profiler
# ---------------------------------------------------------------------------
@torch.no_grad()
def measure_latency(
    model:     torch.nn.Module,
    tokenizer: BPETokenizer,
    device:    torch.device,
    text:      str         = "Bitcoin surged 20 percent on ETF approval.",
    max_len:   int         = 128,
    warmup:    int         = 10,
    repeats:   int         = 100,
    amp:       bool        = True,
) -> Dict[str, float]:
    """
    Profile single-sample inference latency.

    Returns dict with keys: mean_ms, std_ms, min_ms, max_ms, throughput_sps.
    """
    ids    = tokenizer.encode(text)[:max_len]
    padded = ids + [tokenizer.pad_id] * (max_len - len(ids))
    tokens = torch.tensor([padded[:max_len]], dtype=torch.long, device=device)
    mask   = (tokens != tokenizer.pad_id).float()

    model.eval()

    # Warm-up
    for _ in range(warmup):
        with autocast(enabled=amp and device.type == "cuda"):
            _ = model(tokens, mask)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Measure
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        with autocast(enabled=amp and device.type == "cuda"):
            _ = model(tokens, mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times)
    return {
        "mean_ms":        float(arr.mean()),
        "std_ms":         float(arr.std()),
        "min_ms":         float(arr.min()),
        "max_ms":         float(arr.max()),
        "throughput_sps": float(1000.0 / arr.mean()),
    }


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------
def load_classifier(cfg: dict, device: torch.device) -> Tuple[SentimentClassifier, BPETokenizer]:
    paths      = cfg["paths"]
    c_clf      = cfg["classifier"]
    tokenizer  = BPETokenizer.load(paths["tokenizer_save"])

    model = SentimentClassifier(
        vocab_size   = tokenizer.vocab_size_actual,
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
    )

    ckpt = torch.load(paths["clf_save"], map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    logger.info(
        "Classifier loaded from %s (epoch=%d, val_F1=%.4f)",
        paths["clf_save"], ckpt.get("epoch", -1), ckpt.get("val_f1", 0.0),
    )
    return model, tokenizer


# ---------------------------------------------------------------------------
# Batch inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_batch(
    model:     SentimentClassifier,
    loader:    torch.utils.data.DataLoader,
    device:    torch.device,
    amp:       bool = True,
) -> Tuple[List[int], List[int]]:
    model.eval()
    all_preds, all_labels = [], []
    for tokens, mask, labels in loader:
        tokens = tokens.to(device, non_blocking=True)
        mask   = mask.to(device, non_blocking=True)
        with autocast(enabled=amp and device.type == "cuda"):
            logits = model(tokens, mask)
        preds = logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())
    return all_preds, all_labels


# ---------------------------------------------------------------------------
# Single-sentence inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_one(
    text:      str,
    model:     SentimentClassifier,
    tokenizer: BPETokenizer,
    device:    torch.device,
    max_len:   int  = 128,
    amp:       bool = True,
) -> Dict[str, object]:
    ids    = tokenizer.encode(text)[:max_len]
    padded = ids + [tokenizer.pad_id] * (max_len - len(ids))
    tokens = torch.tensor([padded[:max_len]], dtype=torch.long, device=device)
    mask   = (tokens != tokenizer.pad_id).float()

    model.eval()
    with autocast(enabled=amp and device.type == "cuda"):
        logits = model(tokens, mask)

    probs   = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
    pred_id = int(logits.argmax(dim=-1).item())

    return {
        "text":       text,
        "label":      LABEL_NAMES[pred_id],
        "label_id":   pred_id,
        "confidence": probs[pred_id],
        "probs":      dict(zip(LABEL_NAMES, probs)),
    }


# ---------------------------------------------------------------------------
# Confusion matrix plot
# ---------------------------------------------------------------------------
def plot_confusion(
    y_true:    List[int],
    y_pred:    List[int],
    title:     str,
    save_path: Optional[str] = None,
) -> None:
    cm  = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", ax=ax,
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
        cmap="Blues",
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("Confusion matrix saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------
def run_evaluation(cfg: dict, device: torch.device, amp: bool) -> None:
    paths  = cfg["paths"]
    c_clf  = cfg["classifier"]
    c_sys  = cfg["system"]
    seed   = cfg["seed"]

    # ── Load artefacts ──────────────────────────────────────────────────────
    log_vram("before model load")
    model, tokenizer = load_classifier(cfg, device)
    log_vram("after model load")

    # ── Data ─────────────────────────────────────────────────────────────────
    texts, labels = load_phrasebank(paths["phrasebank"])
    idx           = np.arange(len(texts))
    _, idx_test   = train_test_split(
        idx, test_size=0.2, random_state=seed, stratify=labels
    )

    test_ds = SentimentDataset(
        [texts[i] for i in idx_test], [labels[i] for i in idx_test],
        tokenizer, c_clf["max_seq_len"],
    )
    _, test_loader = make_sentiment_loaders(
        test_ds, test_ds,           # pass test_ds twice; only the second is used
        c_clf["batch_size"],
        num_workers=c_sys["num_workers"],
        pin_memory=c_sys["pin_memory"],
    )

    # ── Model predictions ────────────────────────────────────────────────────
    preds_clf, true_labels = predict_batch(model, test_loader, device, amp)

    macro_f1 = f1_score(true_labels, preds_clf, average="macro",    zero_division=0)
    wt_f1    = f1_score(true_labels, preds_clf, average="weighted", zero_division=0)
    accuracy  = sum(p == l for p, l in zip(preds_clf, true_labels)) / len(true_labels)

    print("\n" + "=" * 60)
    print("  SENTIMENT CLASSIFIER RESULTS  (CNN + Attention)")
    print("=" * 60)
    print(f"  Macro F1    : {macro_f1:.4f}")
    print(f"  Weighted F1 : {wt_f1:.4f}")
    print(f"  Accuracy    : {accuracy:.4f}")
    print("\n" + classification_report(true_labels, preds_clf, target_names=LABEL_NAMES))

    plot_confusion(
        true_labels, preds_clf,
        title="CNN + Attention Classifier",
        save_path=str(Path(paths["log_dir"]) / "confusion_clf.png"),
    )

    # ── VADER comparison ─────────────────────────────────────────────────────
    if _vader_available():
        vader_predict = build_vader_predictor()
        preds_vader   = [vader_predict(texts[i]) for i in idx_test]

        vader_f1  = f1_score(true_labels, preds_vader, average="macro", zero_division=0)
        vader_acc = sum(p == l for p, l in zip(preds_vader, true_labels)) / len(true_labels)

        print("=" * 60)
        print("  VADER BASELINE")
        print("=" * 60)
        print(f"  Macro F1    : {vader_f1:.4f}")
        print(f"  Accuracy    : {vader_acc:.4f}")
        print("\n" + classification_report(true_labels, preds_vader, target_names=LABEL_NAMES))

        plot_confusion(
            true_labels, preds_vader,
            title="VADER Baseline",
            save_path=str(Path(paths["log_dir"]) / "confusion_vader.png"),
        )

        delta_f1 = macro_f1 - vader_f1
        print(f"\n  ΔMacro F1 (CNN+Attn − VADER): {delta_f1:+.4f}")
        print("  CNN+Attention OUTPERFORMS VADER." if delta_f1 > 0 else "  VADER leads.")
    else:
        logger.warning("VADER lexicon not available — skipping baseline comparison.")

    # ── Latency profiling ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  INFERENCE LATENCY  (single-sample)")
    print("=" * 60)
    lat = measure_latency(model, tokenizer, device, amp=amp)
    print(f"  Mean latency : {lat['mean_ms']:.2f} ms")
    print(f"  Std          : {lat['std_ms']:.2f} ms")
    print(f"  Min / Max    : {lat['min_ms']:.2f} / {lat['max_ms']:.2f} ms")
    print(f"  Throughput   : {lat['throughput_sps']:.1f} samples/s")

    # ── VRAM ─────────────────────────────────────────────────────────────────
    log_vram("post evaluation")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the sentiment pipeline.")
    parser.add_argument("--config",     default="config.yaml")
    parser.add_argument("--text",       default=None, help="Single sentence to classify")
    parser.add_argument("--vader-only", action="store_true")
    args = parser.parse_args()

    cfg    = yaml.safe_load(open(args.config))
    amp    = cfg["system"]["amp"]
    device_str = cfg["system"]["device"]
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else
        device_str if device_str != "auto" else "cpu"
    )

    if args.vader_only:
        texts, labels = load_phrasebank(cfg["paths"]["phrasebank"])
        seed  = cfg["seed"]
        idx   = np.arange(len(texts))
        _, idx_test = train_test_split(idx, test_size=0.2, random_state=seed, stratify=labels)
        vader_predict = build_vader_predictor()
        preds = [vader_predict(texts[i]) for i in idx_test]
        true  = [labels[i] for i in idx_test]
        print(classification_report(true, preds, target_names=LABEL_NAMES))
        return

    if args.text:
        model, tokenizer = load_classifier(cfg, device)
        result = predict_one(args.text, model, tokenizer, device,
                             max_len=cfg["classifier"]["max_seq_len"], amp=amp)
        print(f"\nInput     : {result['text']}")
        print(f"Predicted : {result['label'].upper()}  (confidence={result['confidence']:.3f})")
        print(f"Probs     : { {k: f'{v:.3f}' for k, v in result['probs'].items()} }")
        return

    run_evaluation(cfg, device, amp)


if __name__ == "__main__":
    main()
