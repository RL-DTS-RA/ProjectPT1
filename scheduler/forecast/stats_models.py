"""Baselines and statistical forecasters. Each returns predictions for y[t+h] at the given origins t,
using only y[:t+1]. Parameters are fitted on the training part only.
"""
from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .common import DAY, split_index


# ------------------------------------------------------------------ baselines
def naive(y, origins, h):
    return y[origins]


def seasonal_naive(y, origins, h):
    idx = origins + h - DAY                        # same time yesterday
    return np.where(idx >= 0, y[np.maximum(idx, 0)], y[origins])


def sma(y, origins, h, window: int = 12):
    c = np.concatenate([[0.0], np.cumsum(y)])
    lo = np.maximum(origins + 1 - window, 0)
    return (c[origins + 1] - c[lo]) / (origins + 1 - lo)


def _ema_path(y, alpha):
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1 - alpha) * out[i - 1]
    return out


def ema(y, origins, h):
    """alpha chosen on the training part by one-step MSE."""
    s = split_index(len(y))
    best = min(np.linspace(0.05, 1.0, 20),
               key=lambda a: np.mean((_ema_path(y[:s], a)[:-1] - y[1:s]) ** 2))
    return _ema_path(y, best)[origins]


# ------------------------------------------------------------------ ARIMA family
def fourier(n: int, period: int = DAY, k: int = 4, start: int = 0) -> np.ndarray:
    t = np.arange(start, start + n)[:, None]
    f = 2 * np.pi * np.arange(1, k + 1)[None, :] * t / period
    return np.hstack([np.sin(f), np.cos(f)])


def _arima_forecast(y, origins, h, order, k_fourier):
    """Fit SARIMAX(order) + daily Fourier exog on train; filter the full series with fixed params;
    produce h-step forecasts from every origin without refitting."""
    s = split_index(len(y))
    n = len(y)
    X = fourier(n + h, k=k_fourier) if k_fourier else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = SARIMAX(y[:s], exog=None if X is None else X[:s], order=order, trend="c")
        res = mod.fit(disp=False, maxiter=200)
        full = res.apply(y, exog=None if X is None else X[:n])
    if h == 1:
        pred = full.get_prediction(start=1, end=n - 1).predicted_mean   # pred[i] = E[y[i+1] | y[:i+1]]
        return np.asarray(pred)[origins], res
    out = np.empty(len(origins))
    for j, t in enumerate(origins):
        r = full.apply(y[: t + 1], exog=None if X is None else X[: t + 1])
        fc = r.forecast(h, exog=None if X is None else X[t + 1: t + 1 + h])
        out[j] = np.asarray(fc)[-1]
    return out, res


def sarima_manual(y, origins, h):
    """Hand-picked ARIMA(2,1,1) + daily seasonality as 4 Fourier pairs (seasonal period 288 is too
    long for classic seasonal ARIMA terms)."""
    pred, res = _arima_forecast(y, origins, h, (2, 1, 1), 4)
    return pred, {"order": (2, 1, 1), "fourier_k": 4, "aic": float(res.aic)}


def auto_sarima(y, origins, h, _cache: dict = {}):  # noqa: B006 - cache order per series
    """Order (p,d,q) and Fourier k selected automatically by AIC on the train part (pmdarima stepwise),
    then used like sarima_manual."""
    import pmdarima as pm
    key = (len(y), float(y[0]), float(y[-1]))
    if key not in _cache:
        s = split_index(len(y))
        best = None
        for k in (0, 2, 4, 6):
            X = fourier(s, k=k) if k else None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = pm.auto_arima(y[:s], X=X, seasonal=False, stepwise=True, max_p=4, max_q=4, max_d=2,
                                  information_criterion="aic", suppress_warnings=True, error_action="ignore")
            if best is None or m.aic() < best[2]:
                best = (m.order, k, m.aic())
        _cache[key] = best
    order, k, aic = _cache[key]
    pred, _ = _arima_forecast(y, origins, h, order, k)
    return pred, {"order": tuple(order), "fourier_k": k, "aic": float(aic)}


MODELS = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "sma_12": sma,
    "ema": ema,
    "sarima_manual": sarima_manual,
    "auto_sarima": auto_sarima,
}
