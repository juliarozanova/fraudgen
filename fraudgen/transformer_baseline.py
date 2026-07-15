"""Optional small causal-transformer baseline (requires torch; CPU is fine).

The v2 report *claimed* "a transformer should beat the window-aggregate GBM"
without ever training one. This module makes the claim testable: a ~150k-param
event-token transformer over the trailing `lookback` events, trained on
reported labels in the train window, evaluated with the same metrics as the
other baselines. Run with two lookbacks to reproduce the window-shortening
ablation at the sequence-model level.
"""

from __future__ import annotations

import numpy as np

CAT_SPECS = [("channel", 4), ("entry", 5), ("mcc", 11), ("country", 9),
             ("device", 9), ("ip", 13), ("cvv", 4), ("avs", 4), ("tds", 5),
             ("pin", 3), ("decline", 6), ("mhash", 65)]
N_NUM = 6


def _token_arrays(d):
    ev = d.events
    n = len(ev)
    home = np.array([c.home for c in d.world.customers])
    cid = ev["customer_id"].to_numpy()
    cats = np.zeros((n, len(CAT_SPECS)), dtype=np.int64)
    for j, (c, _) in enumerate(CAT_SPECS):
        if c == "mhash":
            cats[:, j] = ev["merchant"].to_numpy() % 64 + 1
        else:
            cats[:, j] = ev[c].to_numpy() + 1          # 0 reserved for padding
    nums = np.zeros((n, N_NUM), dtype=np.float32)
    nums[:, 0] = np.log(np.maximum(ev["amount"].to_numpy(), 0.01)) / 5.0
    nums[:, 1] = np.log1p(ev["dt"].to_numpy()) / 5.0
    hour = ev["hour"].to_numpy() / 24.0 * 2 * np.pi
    nums[:, 2] = np.sin(hour)
    nums[:, 3] = np.cos(hour)
    nums[:, 4] = (ev["country"].to_numpy() != home[cid]).astype(np.float32)
    nums[:, 5] = np.log1p(ev["ts"].to_numpy() - np.array(
        [c.signup_day for c in d.world.customers])[cid]) / 8.0
    return cats, nums


def _window_index(d, lookback: int):
    """(n, lookback) row-index matrix into the event table; -1 = padding."""
    ev = d.events
    cid = ev["customer_id"].to_numpy()
    n = len(ev)
    idx = np.full((n, lookback), -1, dtype=np.int64)
    import pandas as pd
    for _, g in pd.Series(np.arange(n)).groupby(cid):
        ii = g.to_numpy()
        for j in range(len(ii)):
            lo = max(0, j - lookback + 1)
            w = ii[lo:j + 1]
            idx[ii[j], lookback - len(w):] = w
    return idx


def run_transformer(d, lookbacks=(8, 32), epochs=3, seed: int = 0,
                    d_model: int = 64, neg_ratio: int = 25):
    try:
        import torch
        import torch.nn as nn
    except Exception:      # torch missing or its native deps broken: skip cleanly
        return None
    torch.manual_seed(seed)
    ev = d.events
    y = ev["label_true"].to_numpy()
    y_rep = ev["label_reported"].to_numpy()
    ts = ev["ts"].to_numpy()
    typ = ev["typology"].to_numpy()
    prov = ev["provenance"].to_numpy()
    cut = d.cfg.cutoff_day
    cats, nums = _token_arrays(d)
    rng = np.random.default_rng(seed)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(card, 8, padding_idx=0)
                                       for _, card in CAT_SPECS])
            self.proj = nn.Linear(8 * len(CAT_SPECS) + N_NUM, d_model)
            layer = nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=128,
                                               batch_first=True, dropout=0.1)
            self.enc = nn.TransformerEncoder(layer, num_layers=2)
            self.head = nn.Linear(d_model, 1)

        def forward(self, c, x, pad):
            e = torch.cat([emb(c[..., j]) for j, emb in enumerate(self.embs)] + [x], -1)
            h = self.enc(self.proj(e), src_key_padding_mask=pad)
            return self.head(h[:, -1]).squeeze(-1)

    def batches(rows, W, bs, shuffle):
        order = rng.permutation(len(rows)) if shuffle else np.arange(len(rows))
        for s in range(0, len(rows), bs):
            r = rows[order[s:s + bs]]
            w = W[r]
            pad = w < 0
            wi = np.where(pad, 0, w)
            c = torch.from_numpy(cats[wi] * (~pad[..., None]))
            x = torch.from_numpy(nums[wi] * (~pad[..., None]))
            yield r, c, x, torch.from_numpy(pad)

    results = {}
    for lb in lookbacks:
        W = _window_index(d, lb)
        tr_pos = np.where((ts < cut) & (y_rep == 1))[0]
        tr_neg = np.where((ts < cut) & (y_rep == 0))[0]
        tr_neg = rng.choice(tr_neg, size=min(len(tr_neg), neg_ratio * max(len(tr_pos), 1)),
                            replace=False)
        rows = np.concatenate([tr_pos, tr_neg])
        model = Model()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(neg_ratio) / 6))
        model.train()
        for _ in range(epochs):
            for r, c, x, pad in batches(rows, W, 512, True):
                opt.zero_grad()
                out = model(c, x, pad)
                loss = lossf(out, torch.from_numpy(y_rep[r]).float())
                loss.backward()
                opt.step()
        model.eval()
        te = np.where(ts >= cut)[0]
        p = np.zeros(len(te), dtype=np.float32)
        with torch.no_grad():
            done = 0
            for r, c, x, pad in batches(te, W, 2048, False):
                p[done:done + len(r)] = torch.sigmoid(model(c, x, pad)).numpy()
                done += len(r)
        from .validate import _metrics
        results[f"transformer_lookback_{lb}"] = _metrics(
            y[te], p, typ[te], prov[te])
    return results
