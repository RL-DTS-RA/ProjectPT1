"""LSTM / GRU / TCN forecasters under the shared protocol (scheduler/forecast/common.py).

Input  : last WINDOW 5-min bins (1 day), standardised with train mean/std (train part only)
         and made relative to the window's last value (the net predicts changes from "now"; this
         handles level drift between train and test, and makes "no change" = naive the starting point)
Output : direct multi-step forecast of the next max(HORIZONS) bins; h=1 and h=12 are read from it
Train  : first 90% of the train part; early stopping on the last 10% of the train part
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from .common import HORIZONS, split_index

WINDOW = 288
H_MAX = max(HORIZONS)


class RNN(nn.Module):
    def __init__(self, cell: str, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell](1, hidden, layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, H_MAX)

    def forward(self, x):                      # x: (B, W, 1)
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class TCN(nn.Module):
    """Causal dilated 1-D conv stack; receptive field covers the full window."""

    def __init__(self, ch: int = 32, levels: int = 8, k: int = 3):
        super().__init__()
        layers, c_in = [], 1
        for i in range(levels):
            d = 2 ** i
            layers += [nn.ConstantPad1d(((k - 1) * d, 0), 0.0), nn.Conv1d(c_in, ch, k, dilation=d), nn.ReLU()]
            c_in = ch
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(ch, H_MAX)

    def forward(self, x):                      # (B, W, 1)
        return self.head(self.net(x.transpose(1, 2))[:, :, -1])


def build(name: str) -> nn.Module:
    return {"lstm": lambda: RNN("lstm"), "gru": lambda: RNN("gru"), "tcn": TCN}[name]()


def _windows(z: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X[i] = z[e-W+1 : e+1], Y[i] = z[e+1 : e+1+H_MAX] for each window end e."""
    idx = ends[:, None] + np.arange(-WINDOW + 1, 1)[None, :]
    last = z[ends][:, None]
    X = (z[idx] - last)[..., None]
    yidx = ends[:, None] + np.arange(1, H_MAX + 1)[None, :]
    Y = z[np.minimum(yidx, len(z) - 1)] - last
    return X.astype(np.float32), Y.astype(np.float32)


def fit_predict(name: str, y: np.ndarray, origins_by_h: dict[int, np.ndarray], seed: int = 0,
                max_epochs: int = 100, patience: int = 10, batch: int = 128, lr: float = 1e-3,
                device: str | None = None) -> tuple[dict[int, np.ndarray], dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    s = split_index(len(y))
    mu, sd = y[:s].mean(), y[:s].std()
    z = (y - mu) / sd

    ends = np.arange(WINDOW - 1, s - H_MAX)          # windows whose targets stay inside train
    cut = int(len(ends) * 0.9)
    Xtr, Ytr = _windows(z, ends[:cut])
    Xva, Yva = _windows(z, ends[cut:])
    model = build(name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    Xva_t, Yva_t = torch.from_numpy(Xva).to(device), torch.from_numpy(Yva).to(device)
    best, best_state, bad, epochs = np.inf, None, 0, 0
    t0 = time.time()
    for ep in range(max_epochs):
        model.train()
        perm = np.random.permutation(len(Xtr))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb, yb = torch.from_numpy(Xtr[b]).to(device), torch.from_numpy(Ytr[b]).to(device)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(lossf(model(Xva_t), Yva_t))
        epochs = ep + 1
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    preds = {}
    for h, origins in origins_by_h.items():
        X, _ = _windows(z, origins)
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                out.append(model(torch.from_numpy(X[i:i + 1024]).to(device))[:, h - 1].cpu().numpy())
        preds[h] = (np.concatenate(out) + z[origins]) * sd + mu
    meta = {"epochs": epochs, "val_mse_std_units": round(best, 5), "train_seconds": round(time.time() - t0, 1),
            "device": device, "seed": seed, "window": WINDOW, "relative": True}
    return preds, meta
