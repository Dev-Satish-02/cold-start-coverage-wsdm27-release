"""
Content-aware SASRec: the ID-based SASRec's item embedding
table is replaced by embeddings built from each item's text, so every
item -- including one that never appeared in training -- gets its own
representation. This removes the shared UNK token entirely.

Item vector:

    e_j = MLP(c_j) + g_j * id_j

  c_j   frozen text embedding of item j (precomputed by a general-purpose
        sentence encoder; see scripts/embed_item_content.py)
  id_j  learned ID embedding, which exists only for items seen in the
        training window (has_id[j]); for all others g_j = 0
  g_j   1 for training-window items, EXCEPT that during training it is
        randomly zeroed with probability id_dropout, independently for
        every item occurrence.

The random zeroing is DropoutNet's core idea (Volkovs et al., NeurIPS
2017): by sometimes hiding a known item's ID, the model is forced to
score items from content alone, which is exactly the situation it faces
for items that first appear after training. At evaluation no dropout is
applied: known items use MLP(c_j) + id_j, new items MLP(c_j) only.

The same vectors serve as input (history) and output (scoring)
embeddings, as in SASRec's tied table. PAD (index 0) always maps to the
zero vector.

Everything else -- positional embeddings, causal self-attention blocks,
BPR training -- is identical to coldstart.model.sasrec.SASRec, so the
only difference between the two models is where item vectors come from.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from coldstart.model.sasrec import PAD_ID, SASRecBlock


class ContentSASRec(nn.Module):
    def __init__(
        self,
        content: torch.Tensor,  # (N, d_text) frozen text embeddings; row 0 = PAD
        has_id: torch.Tensor,  # (N,) bool: item seen in the training window
        maxlen: int = 50,
        d_model: int = 64,
        num_blocks: int = 2,
        num_heads: int = 2,
        dropout: float = 0.2,
        id_dropout: float = 0.5,
    ):
        super().__init__()
        if not 0 <= id_dropout <= 1:
            raise ValueError("id_dropout must be in [0, 1]")
        self.maxlen = maxlen
        self.d_model = d_model
        self.id_dropout = id_dropout
        self.register_buffer("content", content.float(), persistent=False)
        self.register_buffer("has_id", has_id.bool(), persistent=False)
        d_text = content.shape[1]
        self.proj = nn.Sequential(nn.Linear(d_text, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.id_emb = nn.Embedding(content.shape[0], d_model)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        self.pos_emb = nn.Embedding(maxlen, d_model)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([SASRecBlock(d_model, num_heads, dropout) for _ in range(num_blocks)])
        self.last_ln = nn.LayerNorm(d_model)
        causal = torch.triu(torch.full((maxlen, maxlen), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=False)

    @property
    def num_items(self) -> int:
        return self.content.shape[0]

    def item_vectors(self, idx: torch.Tensor) -> torch.Tensor:
        """Vectors for any tensor of catalog indices; ID dropout only in training mode."""
        e = self.proj(self.content[idx])
        g = self.has_id[idx].to(e.dtype)
        if self.training and self.id_dropout > 0:
            g = g * (torch.rand_like(g) >= self.id_dropout).to(e.dtype)
        e = e + g.unsqueeze(-1) * self.id_emb(idx)
        return e * (idx != PAD_ID).to(e.dtype).unsqueeze(-1)

    def all_item_vectors(self) -> torch.Tensor:
        return self.item_vectors(torch.arange(self.num_items, device=self.content.device))

    def encode(self, hist: torch.Tensor) -> torch.Tensor:
        b, t = hist.shape
        positions = torch.arange(t, device=hist.device).unsqueeze(0).expand(b, t)
        x = self.emb_dropout(self.item_vectors(hist) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x, self.causal_mask[:t, :t])
        return self.last_ln(x)[:, -1, :]

    def score_all_items(self, hist: torch.Tensor) -> torch.Tensor:
        """(B, N) logits over the whole catalog. Callers must mask items that
        are not yet available at each instance's time (and PAD)."""
        return self.encode(hist) @ self.all_item_vectors().t()

    def forward(self, hist: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor):
        h = self.encode(hist)
        return (h * self.item_vectors(pos)).sum(-1), (h * self.item_vectors(neg)).sum(-1)
