"""
SASRec: Self-Attentive Sequential Recommendation (Kang & McAuley, 2018),
minimal from-scratch implementation.

Architecture: item embedding + learned positional embedding -> stacked
causal self-attention blocks (pre-LN, each followed by a point-wise
feed-forward sublayer) -> the representation at the last sequence
position is used to score candidate items via dot product with their
item embeddings (input/output item embeddings are tied, as in the
original paper).

Design note on padding: sequences are LEFT-padded (pad tokens at the
start, real items at the end), so the last position is always the most
recent real item -- except for a true zero-shot user (empty history),
where every position is PAD. We deliberately do NOT use a key-padding
mask in attention (only the causal mask): PAD's item embedding is
pinned to zero via padding_idx=0, so it contributes ~nothing to
attention values, while the causal mask still guarantees every query
position has at least one valid (self) key to attend to. This
avoids an all-keys-masked NaN for zero-shot users.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
UNK_ID = 1
FIRST_REAL_ID = 2


class PointWiseFeedForward(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        out = self.dropout1(F.relu(self.conv1(x.transpose(1, 2))))
        out = self.dropout2(self.conv2(out))
        return out.transpose(1, 2)


class SASRecBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = PointWiseFeedForward(d_model, dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        normed = self.ln1(x)
        attn_out, _ = self.attn(
            normed, normed, normed, attn_mask=attn_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class SASRec(nn.Module):
    def __init__(
        self,
        num_items: int,  # vocab.num_items -- includes PAD_ID=0 and UNK_ID=1
        maxlen: int = 50,
        d_model: int = 64,
        num_blocks: int = 2,
        num_heads: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.maxlen = maxlen
        self.d_model = d_model
        self.item_emb = nn.Embedding(num_items, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(maxlen, d_model)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [SASRecBlock(d_model, num_heads, dropout) for _ in range(num_blocks)]
        )
        self.last_ln = nn.LayerNorm(d_model)

        causal = torch.triu(torch.full((maxlen, maxlen), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=False)

    def encode(self, hist: torch.Tensor) -> torch.Tensor:
        """
        hist: (B, T) left-padded item indices, T <= self.maxlen.
        Returns: (B, D) representation at the last sequence position.
        """
        B, T = hist.shape
        positions = torch.arange(T, device=hist.device).unsqueeze(0).expand(B, T)
        x = self.item_emb(hist) + self.pos_emb(positions)
        x = self.emb_dropout(x)
        for block in self.blocks:
            x = block(x, self.causal_mask[:T, :T])
        x = self.last_ln(x)
        return x[:, -1, :]

    def score_all_items(self, hist: torch.Tensor) -> torch.Tensor:
        """
        Returns (B, num_items) logits over the full catalog, including
        the PAD/UNK rows -- callers should mask index 0 (and usually 1,
        unless deliberately studying UNK behavior) out of any top-K or
        conformal-set computation.
        """
        h = self.encode(hist)
        return h @ self.item_emb.weight.t()

    def forward(
        self, hist: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        hist: (B, T). pos, neg: (B,) item indices.
        Returns (pos_logits, neg_logits), each (B,), for a BPR-style loss.
        """
        h = self.encode(hist)
        pos_logits = (h * self.item_emb(pos)).sum(dim=-1)
        neg_logits = (h * self.item_emb(neg)).sum(dim=-1)
        return pos_logits, neg_logits
