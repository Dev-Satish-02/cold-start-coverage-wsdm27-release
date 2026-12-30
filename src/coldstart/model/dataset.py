"""
Sequence construction and item vocabulary for SASRec.

Item vocabulary is built ONLY from train_df's item_id values -- an item that
first appears in calib_df or test_df is genuinely unseen to the model at
training time, which simulates item cold-start: such items map to a single
shared UNKNOWN_ITEM embedding rather than being dropped from the catalog or
leaked into the vocab
from future data.

Users are NOT given their own embedding (SASRec doesn't need one) -- a
user's "identity" to the model is entirely the sequence of items
they've interacted with. A zero-shot user (empty history) is handled
naturally: the model predicts from an all-padding sequence, with no separate code path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from coldstart.model.sasrec import FIRST_REAL_ID, PAD_ID, UNK_ID


@dataclass
class ItemVocab:
    item_to_idx: dict
    idx_to_item: dict
    num_items: int  # includes PAD_ID=0 and UNK_ID=1

    @classmethod
    def build(cls, train_df: pd.DataFrame) -> "ItemVocab":
        unique_items = sorted(train_df["item_id"].unique().tolist())
        item_to_idx = {item: i + FIRST_REAL_ID for i, item in enumerate(unique_items)}
        idx_to_item = {i: item for item, i in item_to_idx.items()}
        return cls(
            item_to_idx=item_to_idx,
            idx_to_item=idx_to_item,
            num_items=len(unique_items) + FIRST_REAL_ID,
        )

    def encode(self, item_id) -> int:
        return self.item_to_idx.get(item_id, UNK_ID)


def build_user_sequences(df: pd.DataFrame, vocab: ItemVocab) -> dict:
    """
    df should already be time-ordered (add_running_coldness
    sorts by timestamp -- reuse that ordering, don't re-shuffle here).
    Returns {user_id: [encoded_item_idx, ...]} in chronological order.
    """
    df = df.sort_values("timestamp", kind="mergesort")
    sequences: dict = {}
    for user_id, item_id in zip(df["user_id"].to_numpy(), df["item_id"].to_numpy()):
        sequences.setdefault(user_id, []).append(vocab.encode(item_id))
    return sequences


def pad_left(seq: list[int], maxlen: int) -> list[int]:
    seq = seq[-maxlen:]
    return [PAD_ID] * (maxlen - len(seq)) + seq


class SASRecTrainDataset(Dataset):
    """
    Next-item prediction training examples built from train_df sequences
    only. For a user sequence of length L, produces up to (L-1) training
    positions: at position t, input = items[:t] (left-padded/truncated
    to maxlen), target = items[t], plus one sampled negative item for
    the BPR-style pairwise loss SASRec uses.
    """

    def __init__(
        self,
        sequences: dict,
        vocab: ItemVocab,
        maxlen: int = 50,
        seed: int = 0,
        exclude_last: bool = False,
        unk_target_prob: float = 0.1,
        unk_history_prob: float = 0.03,
    ):
        """
        exclude_last=True skips each sequence's final position when
        generating training examples, so it can be held out for a clean
        (non-overlapping) leave-last-out sanity eval -- see
        build_leave_last_out_eval_set() below. Use the SAME value of
        exclude_last consistently between the train set and the eval
        set built from the same `sequences`.

        unk_target_prob / unk_history_prob: WITHOUT these, UNK_ID never
        appears in ANY training forward pass (the vocab and every
        training sequence come from train_df alone, so every position
        is always a real known item) -- meaning item_emb.weight[UNK_ID]
        never receives a gradient and sits at its random initialization
        forever. Since item_emb is tied to the output/scoring layer,
        that makes model.score_all_items()'s prediction for every truly
        novel (item_coldness == 0) item meaningless noise. These two
        parameters avoid that by injecting UNK_ID into training the same way it
        naturally occurs at eval time:
          - unk_target_prob: with this probability, a training
            example's target is replaced by UNK_ID (representing "the
            true next item turned out to be one we've never trained
            on") -- this is what gives UNK_ID real gradient signal in
            its OUTPUT/scoring role, which is exactly what
            score_all_items() reads at eval time.
          - unk_history_prob: with this probability PER real (non-pad)
            history position independently, that position is replaced
            by UNK_ID -- covers the case where an item is OOV to the
            vocab yet still has item_coldness > 0 (its first-ever
            appearance was after the train cutoff, so it can still show
            up as a LATER interaction's history in calib/test).
        Both default to a small nonzero rate; with 0, UNK_ID is never
        trained.
        """
        self.maxlen = maxlen
        self.vocab = vocab
        rng = np.random.default_rng(seed)
        self.examples: list[tuple[list[int], int, int]] = []

        all_item_ids = np.arange(FIRST_REAL_ID, vocab.num_items)
        if len(all_item_ids) < 2:
            raise ValueError("Need at least 2 distinct items in train_df to train.")

        for seq in sequences.values():
            if len(seq) < 2:
                continue  # need >=1 prior item to predict the next one
            end = len(seq) - 1 if exclude_last else len(seq)
            for t in range(1, end):
                hist = seq[max(0, t - maxlen):t]
                pos = seq[t]
                neg = int(rng.choice(all_item_ids))
                while neg == pos:
                    neg = int(rng.choice(all_item_ids))

                padded_hist = pad_left(hist, maxlen)
                if unk_history_prob > 0:
                    padded_hist = [
                        UNK_ID if (v != PAD_ID and rng.random() < unk_history_prob) else v
                        for v in padded_hist
                    ]
                if unk_target_prob > 0 and rng.random() < unk_target_prob:
                    pos = UNK_ID  # neg is always a real item (sampled from
                    # all_item_ids, which excludes UNK_ID), so pos==neg
                    # collision is impossible even after this substitution.

                self.examples.append((padded_hist, pos, neg))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        hist, pos, neg = self.examples[idx]
        return (
            torch.tensor(hist, dtype=torch.long),
            torch.tensor(pos, dtype=torch.long),
            torch.tensor(neg, dtype=torch.long),
        )


def build_leave_last_out_eval_set(
    sequences: dict,
    vocab: ItemVocab,
    maxlen: int = 50,
    sample_users: int | None = 2000,
    seed: int = 0,
) -> list[tuple[list[int], int]]:
    """
    For each user sequence of length >= 2, holds out the last item as
    the target and uses everything before it as history. Pair this with
    SASRecTrainDataset(..., exclude_last=True) built from the SAME
    `sequences` so the held-out position was never trained on -- a
    clean, non-overlapping sanity check that the model is learning
    something, distinct from the per-bucket coverage evaluation
    (which uses calib/test, not this leave-last-out split of train_df).

    Returns a list of (padded_history, target_item_idx) tuples.
    sample_users caps how many users are evaluated, for speed; pass
    None to use everyone.
    """
    rng = np.random.default_rng(seed)
    eligible = [seq for seq in sequences.values() if len(seq) >= 2]
    if sample_users is not None and len(eligible) > sample_users:
        idx = rng.choice(len(eligible), size=sample_users, replace=False)
        eligible = [eligible[i] for i in idx]

    examples = []
    for seq in eligible:
        hist, target = seq[:-1], seq[-1]
        examples.append((pad_left(hist, maxlen), target))
    return examples


def encode_history_for_eval(
    history_items: list, vocab: ItemVocab, maxlen: int = 50
) -> torch.Tensor:
    """
    Encodes an arbitrary-length, already time-ordered, real-world
    item-id history (items strictly before the prediction point) into a
    single left-padded/truncated tensor ready for the model's forward
    pass at inference time. Used by later (calibration/eval) scripts,
    not by training. An empty history_items list correctly produces an
    all-PAD tensor (the zero-shot-user case).
    """
    encoded = [vocab.encode(i) for i in history_items]
    return torch.tensor(pad_left(encoded, maxlen), dtype=torch.long)