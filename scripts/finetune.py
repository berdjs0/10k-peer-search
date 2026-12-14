"""Optional (iteration 2 bonus): domain-adapt MiniLM with a contrastive objective.

Positive pairs = two different chunks of the *same* 10-K filing; in-batch negatives
(MultipleNegativesRankingLoss). No SIC labels are used, so evaluation on SIC relevance stays
fair; evaluation-query firms are excluded from training.

    python scripts/finetune.py --config configs/default.yaml --pairs 100000 --epochs 1
then uncomment `minilm_ft` in the config and run `make embed ONLY=minilm_ft`, etc.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from peersearch.config import Paths, load_config
from peersearch.embed.encoders import best_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--base", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--pairs", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    P = Paths(cfg)
    rng = np.random.default_rng(cfg["seed"])

    ch = pd.read_parquet(P.chunks, columns=["cik", "year", "text"])
    ev = set(pd.read_parquet(P.eval_firms)["cik"])
    ch = ch[~ch["cik"].isin(ev)]
    groups = [g.index.values for _, g in ch.groupby(["cik", "year"]) if len(g) >= 2]
    pairs = []
    for _ in range(a.pairs):
        g = groups[rng.integers(len(groups))]
        i, j = rng.choice(g, 2, replace=False)
        pairs.append((ch.at[i, "text"], ch.at[j, "text"]))

    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    model = SentenceTransformer(a.base, device=best_device())
    model.max_seq_length = 256
    dl = DataLoader([InputExample(texts=list(p)) for p in pairs], shuffle=True, batch_size=a.batch)
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(train_objectives=[(dl, loss)], epochs=a.epochs, warmup_steps=int(0.05 * len(dl)), show_progress_bar=True)
    out = a.out or str(P.models / "minilm_ft")
    model.save(out)
    print("saved to", out)


if __name__ == "__main__":
    main()
