"""Global models: one model trained across all items, then applied to each.

Both models work on *scaled* demand (each window divided by its own recent mean), so items
of very different volume share one set of parameters.

* LightGBM, direct multi-horizon: one gradient-boosted model per horizon on lag, rolling,
  intermittency and calendar features.
* GRU sequence model (PyTorch): reads the last 24 scaled months plus the calendar and
  outputs all horizons at once.

``fit_predict(Y, h)`` trains only on months before the forecast origin (the last column of
``Y``), so the rolling-origin backtest never lets a model see the months it is scored on.
"""

from __future__ import annotations

import numpy as np

from idf.classify import adi_cv2

LAGS = 12
WINDOW = 24


def _scale(window: np.ndarray) -> float:
    m = float(window[-12:].mean())
    return m if m > 0 else max(float(window.mean()), 0.1)


def _features(y: np.ndarray, target_month: int) -> list[float]:
    """Features from history ``y`` (ends just before the origin) for a target calendar month."""
    s = _scale(y)
    lags = list(y[-LAGS:][::-1] / s) + [0.0] * max(0, LAGS - len(y))
    nz = np.flatnonzero(y > 0)
    since = float(len(y) - 1 - nz[-1]) if len(nz) else float(len(y))
    adi, cv2 = adi_cv2(y)
    return [
        *lags[:LAGS],
        y[-3:].mean() / s,
        y[-6:].mean() / s,
        y[-12:].mean() / s,
        float(np.mean(y[-12:] > 0)),
        since,
        min(adi, 24.0),
        0.0 if np.isnan(cv2) else cv2,
        np.log1p(s),
        np.sin(2 * np.pi * target_month / 12),
        np.cos(2 * np.pi * target_month / 12),
    ]


def lightgbm_fit_predict(
    Y: np.ndarray, h: int, months_of_year: np.ndarray, min_history: int = 24, seed: int = 0
) -> np.ndarray:
    """Y: items x T history. months_of_year: calendar month (1-12) for columns 0..T+h-1."""
    import lightgbm as lgb

    n, T = Y.shape
    out = np.zeros((n, h))
    for k in range(1, h + 1):
        X, target = [], []
        for c in range(min_history, T - k + 1):  # cut points whose target month is still in Y
            for i in range(n):
                hist = Y[i, :c]
                s = _scale(hist)
                X.append(_features(hist, months_of_year[c + k - 1]))
                target.append(Y[i, c + k - 1] / s)
        model = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        )
        model.fit(np.asarray(X), np.asarray(target))
        Xp = np.asarray([_features(Y[i], months_of_year[T + k - 1]) for i in range(n)])
        scales = np.asarray([_scale(Y[i]) for i in range(n)])
        out[:, k - 1] = np.maximum(model.predict(Xp), 0) * scales
    return out


def gru_fit_predict(
    Y: np.ndarray, h: int, months_of_year: np.ndarray, epochs: int = 25, seed: int = 0
) -> np.ndarray:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(1)  # small model: threads cost more than they save
    rng = np.random.default_rng(seed)
    n, T = Y.shape

    def window(i: int, end: int) -> tuple[np.ndarray, float]:
        w = Y[i, max(0, end - WINDOW) : end]
        if len(w) < WINDOW:
            w = np.concatenate([np.zeros(WINDOW - len(w)), w])
        s = _scale(w)
        cal = months_of_year[end - WINDOW : end] if end >= WINDOW else np.ones(WINDOW)
        seq = np.stack([w / s, np.sin(2 * np.pi * cal / 12), np.cos(2 * np.pi * cal / 12)], axis=1)
        return seq.astype(np.float32), s

    X, target = [], []
    for end in range(WINDOW, T - h + 1):
        for i in range(n):
            seq, s = window(i, end)
            X.append(seq)
            target.append(Y[i, end : end + h] / s)
    X_t = torch.from_numpy(np.stack(X))
    y_t = torch.from_numpy(np.asarray(target, dtype=np.float32))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(input_size=3, hidden_size=32, batch_first=True)
            self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, h))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, hidden = self.gru(x)
            return self.head(hidden[-1])

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(epochs):
        order = rng.permutation(len(X_t))
        for b in range(0, len(order), 512):
            idx = torch.from_numpy(order[b : b + 512])
            loss = nn.functional.mse_loss(net(X_t[idx]), y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        seqs, scales = zip(*(window(i, T) for i in range(n)), strict=True)
        pred = net(torch.from_numpy(np.stack(seqs))).numpy()
    return np.maximum(pred, 0) * np.asarray(scales)[:, None]
