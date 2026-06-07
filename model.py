"""
model.py
========
Three neural modules:

1. ``CBOWEmbedding``
   Continuous Bag-of-Words embedding table trained with negative sampling.
   After pre-training the weights are hot-loaded into the downstream classifier.

2. ``SentimentClassifier``
   End-to-end sentiment model:
       Input token ids  (B, L)
       └─ Embedding lookup                      → (B, L, D)
       └─ 1D CNN feature extractor              → (B, L, C)   [multi-scale]
       └─ Scaled Dot-Product Attention (SDPA)   → (B, L, C)
       └─ Masked mean pooling                   → (B, C)
       └─ Linear classification head            → (B, num_classes)

   Mathematical formulation of the attention layer:

       Q = X W_Q,  K = X W_K,  V = X W_V
       Attention(Q, K, V) = softmax( Q K^T / √d_k ) V

   where d_k is the per-head dimension (embed_dim // num_heads).
   Padding positions are masked to −∞ before the softmax.

3. ``CBOWNegSampling``
   Standalone CBOW model used during Wikipedia pre-training.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# ① CBOW pre-training model
# ---------------------------------------------------------------------------
class CBOWNegSampling(nn.Module):
    """
    CBOW model trained with binary cross-entropy on positive / negative pairs.

    Loss (Mikolov et al., 2013):
        L = −[ log σ(v_tgt · ĥ) + Σ_k log σ(−v_neg_k · ĥ) ]

    where ĥ = mean of context embeddings (in_embed).

    Parameters
    ----------
    vocab_size : integer vocabulary size
    dim        : embedding dimension
    """

    def __init__(self, vocab_size: int, dim: int) -> None:
        super().__init__()
        self.in_embed  = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.out_embed = nn.Embedding(vocab_size, dim, padding_idx=0)

        # Initialisation from Mikolov et al.
        nn.init.uniform_(self.in_embed.weight,  -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out_embed.weight)
        # Keep padding row zero
        with torch.no_grad():
            self.in_embed.weight[0].zero_()

    def forward(
        self,
        ctx: torch.Tensor,          # (B, 2W)
        target: torch.Tensor,       # (B,)
        neg: torch.Tensor,          # (B, K)
    ) -> torch.Tensor:
        h = self.in_embed(ctx).mean(dim=1)                         # (B, D)

        pos_score  = (h * self.out_embed(target)).sum(dim=1)       # (B,)
        neg_scores = torch.bmm(
            self.out_embed(neg),                                   # (B, K, D)
            h.unsqueeze(2),                                        # (B, D, 1)
        ).squeeze(2)                                               # (B, K)

        loss = -(
            F.logsigmoid(pos_score) +
            F.logsigmoid(-neg_scores).sum(dim=1)
        )
        return loss.mean()


# ---------------------------------------------------------------------------
# ② Multi-scale 1-D CNN block
# ---------------------------------------------------------------------------
class MultiScaleCNN(nn.Module):
    """
    Applies multiple parallel 1-D convolutions with different kernel sizes,
    then concatenates and projects back to a single channel width.

    Input  : (B, L, D_in)
    Output : (B, L, out_channels)
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: List[int],
        kernel_sizes: List[int],
        dropout:      float = 0.3,
    ) -> None:
        super().__init__()
        assert len(out_channels) == len(kernel_sizes), (
            "out_channels and kernel_sizes must be the same length"
        )
        self.branches = nn.ModuleList([
            nn.Sequential(
                # Conv1d expects (B, C_in, L)
                nn.Conv1d(
                    in_channels, ch,
                    kernel_size=k,
                    padding=k // 2,    # 'same' padding (approximate for even k)
                ),
                nn.GELU(),
                nn.BatchNorm1d(ch),
            )
            for ch, k in zip(out_channels, kernel_sizes)
        ])
        total_out = sum(out_channels)
        self.proj    = nn.Linear(total_out, out_channels[-1])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        x_t = x.transpose(1, 2)                       # (B, D, L)
        feats = [branch(x_t).transpose(1, 2)           # each → (B, L, ch)
                 for branch in self.branches]
        out = torch.cat(feats, dim=-1)                 # (B, L, Σch)
        out = self.dropout(self.proj(out))             # (B, L, out_channels[-1])
        return out


# ---------------------------------------------------------------------------
# ③ Scaled Dot-Product Multi-Head Attention
# ---------------------------------------------------------------------------
class ScaledDotProductAttention(nn.Module):
    """
    Multi-head Scaled Dot-Product Self-Attention (Vaswani et al., 2017).

        Q = X W_Q  ∈ ℝ^{B × L × D}
        K = X W_K  ∈ ℝ^{B × L × D}
        V = X W_V  ∈ ℝ^{B × L × D}

        head_i = softmax( Q_i K_i^T / √d_k ) V_i
        Attention(X) = Concat(head_1, …, head_h) W_O

    where d_k = D / h.

    Padding positions supplied via ``key_padding_mask`` are filled with
    −1e9 before the softmax, ensuring zero attention weight after exponentiation.

    Parameters
    ----------
    embed_dim  : total model dimension D
    num_heads  : number of attention heads h (must divide embed_dim)
    dropout    : dropout on the attention weights
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout:   float = 0.1,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.embed_dim  = embed_dim
        self.num_heads  = num_heads
        self.d_k        = embed_dim // num_heads
        self.scale      = math.sqrt(self.d_k)

        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_o = nn.Linear(embed_dim, embed_dim, bias=False)

        self.attn_drop = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        for proj in (self.W_q, self.W_k, self.W_v, self.W_o):
            nn.init.xavier_uniform_(proj.weight)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, D) → (B, h, L, d_k)"""
        B, L, D = x.shape
        x = x.view(B, L, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, h, L, d_k) → (B, L, D)"""
        B, h, L, dk = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, h * dk)

    def forward(
        self,
        x:                torch.Tensor,           # (B, L, D)
        key_padding_mask: Optional[torch.Tensor], # (B, L) — True/1 = VALID, 0 = PAD
    ) -> torch.Tensor:
        Q = self._split_heads(self.W_q(x))        # (B, h, L, dk)
        K = self._split_heads(self.W_k(x))
        V = self._split_heads(self.W_v(x))

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, h, L, L)

        if key_padding_mask is not None:
            # mask shape: (B, 1, 1, L) — broadcast over heads and query positions
            pad_mask = (1.0 - key_padding_mask).bool()               # True where PAD
            pad_mask = pad_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(pad_mask, -1e9)

        attn   = F.softmax(scores, dim=-1)
        attn   = self.attn_drop(attn)

        out    = torch.matmul(attn, V)            # (B, h, L, dk)
        out    = self._merge_heads(out)           # (B, L, D)
        return self.W_o(out)                      # (B, L, D)


# ---------------------------------------------------------------------------
# ④ Full Sentiment Classifier
# ---------------------------------------------------------------------------
class SentimentClassifier(nn.Module):
    """
    End-to-end sentiment model:

        Input: token ids  (B, L)
        ├─ Embedding (fine-tuned CBOW)          → (B, L, D)
        ├─ Multi-scale 1-D CNN                  → (B, L, C)
        ├─ Residual projection (D→C)            → skip connection
        ├─ Layer Norm
        ├─ Scaled Dot-Product Attention         → (B, L, C)
        ├─ Masked mean pooling                  → (B, C)
        └─ MLP classification head              → (B, num_classes)

    Parameters
    ----------
    vocab_size    : size of BPE vocabulary
    embed_dim     : embedding dimension (from CBOW, e.g. 384)
    cnn_channels  : list of output channel counts per CNN branch
    kernel_sizes  : kernel width per CNN branch
    cnn_dropout   : dropout in CNN branches
    num_heads     : attention heads (must divide embed_dim)
    attn_dropout  : dropout on attention weights
    hidden_dim    : MLP hidden layer width
    num_classes   : number of output classes
    head_dropout  : dropout before final linear
    pad_idx       : padding token index
    """

    def __init__(
        self,
        vocab_size:   int,
        embed_dim:    int          = 384,
        cnn_channels: List[int]   = [256, 256],
        kernel_sizes: List[int]   = [3, 5],
        cnn_dropout:  float       = 0.3,
        num_heads:    int          = 8,
        attn_dropout: float        = 0.1,
        hidden_dim:   int          = 256,
        num_classes:  int          = 3,
        head_dropout: float        = 0.4,
        pad_idx:      int          = 0,
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim
        self.pad_idx   = pad_idx

        # ── Embedding (will be warm-started from CBOW) ──────────────
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        # ── Multi-scale 1-D CNN ──────────────────────────────────────
        cnn_out = cnn_channels[-1]
        self.cnn = MultiScaleCNN(embed_dim, cnn_channels, kernel_sizes, cnn_dropout)

        # Residual skip: project embed_dim → cnn_out (for residual add)
        self.res_proj = nn.Linear(embed_dim, cnn_out, bias=False)
        self.norm1    = nn.LayerNorm(cnn_out)

        # ── Scaled Dot-Product Attention ─────────────────────────────
        # Attention operates on cnn_out-dimensional space.
        # num_heads must divide cnn_out; we guard at construction.
        _attn_dim = cnn_out
        # Find a valid num_heads for attn_dim
        _num_heads = num_heads
        while _attn_dim % _num_heads != 0 and _num_heads > 1:
            _num_heads -= 1

        self.attention = ScaledDotProductAttention(_attn_dim, _num_heads, attn_dropout)
        self.norm2     = nn.LayerNorm(cnn_out)

        # ── Classification head ──────────────────────────────────────
        self.head = nn.Sequential(
            nn.Linear(cnn_out, hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        self._init_head()

    def _init_head(self) -> None:
        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def load_cbow_weights(self, cbow_model: CBOWNegSampling) -> None:
        """
        Warm-start the embedding table from a pre-trained CBOWNegSampling model.
        The embedding weights are NOT frozen — they participate in end-to-end
        backpropagation through the classifier.
        """
        with torch.no_grad():
            self.embedding.weight.copy_(cbow_model.in_embed.weight)

    def forward(
        self,
        tokens: torch.Tensor,                    # (B, L)  long
        mask:   Optional[torch.Tensor] = None,   # (B, L)  float32, 1=real 0=pad
    ) -> torch.Tensor:
        # ── Embedding ────────────────────────────────────────────────
        x = self.embedding(tokens)               # (B, L, D)

        # ── CNN branch + residual ────────────────────────────────────
        cnn_out = self.cnn(x)                    # (B, L, C)
        skip    = self.res_proj(x)               # (B, L, C)
        x       = self.norm1(cnn_out + skip)     # (B, L, C)

        # ── Attention ─────────────────────────────────────────────────
        attn_out = self.attention(x, mask)       # (B, L, C)
        x        = self.norm2(x + attn_out)      # (B, L, C) residual

        # ── Masked mean pooling ───────────────────────────────────────
        if mask is not None:
            m       = mask.unsqueeze(-1)         # (B, L, 1)
            pooled  = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
        else:
            pooled  = x.mean(dim=1)             # (B, C)

        # ── Classification head ───────────────────────────────────────
        logits = self.head(pooled)               # (B, num_classes)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
