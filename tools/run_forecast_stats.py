"""Phase 2 (local half): score baselines + statistical forecasters on every processed trace.

  uv run python tools/run_forecast_stats.py [azure google] [--models naive ema ...]
Writes results/forecast/stats.csv (one row per trace x model x horizon) and a test-window plot per trace.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scheduler.forecast.common import HORIZONS, load_series, score, split_index, targets  # noqa: E402
from scheduler.forecast.stats_models import MODELS  # noqa: E402

OUT = ROOT / "results" / "forecast"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="*", default=["azure", "google"])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for trace in a.traces:
        y = load_series(trace)
        s = split_index(len(y))
        train_std = float(y[:s].std())
        preds = {}
        for name in a.models:
            for h in HORIZONS:
                origins, truth = targets(y, h)
                t0 = time.time()
                out = MODELS[name](y, origins, h)
                pred, meta = out if isinstance(out, tuple) else (out, {})
                m = score(truth, np.asarray(pred), train_std)
                rows.append({"trace": trace, "model": name, "h": h, **m,
                             "seconds": round(time.time() - t0, 1), "meta": json.dumps(meta, default=str)})
                print(f"{trace:7s} {name:15s} h={h:2d}  MAE={m['MAE']:10.2f}  RMSE={m['RMSE']:10.2f}  "
                      f"R2={m['R2']:7.3f}  ({rows[-1]['seconds']}s) {meta or ''}", flush=True)
                if h == 1:
                    preds[name] = (origins + 1, pred)
        # plot the first 3 test days, one-step ahead
        fig, ax = plt.subplots(figsize=(13, 4))
        win = slice(s, min(s + 3 * 288, len(y)))
        ax.plot(np.arange(len(y))[win], y[win], color="black", lw=1.2, label="actual")
        for name, (idx, p) in preds.items():
            keep = (idx >= win.start) & (idx < win.stop)
            ax.plot(idx[keep], np.asarray(p)[keep], lw=0.8, label=name)
        ax.set(title=f"{trace}: 5-min-ahead forecasts, first 3 test days", xlabel="5-min bin")
        ax.legend(ncol=4, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"stats_{trace}.png", dpi=110)
        plt.close(fig)
    df = pd.DataFrame(rows)
    path = OUT / "stats.csv"
    if path.exists():   # merge with earlier runs, newest wins
        old = pd.read_csv(path)
        df = pd.concat([old, df]).drop_duplicates(["trace", "model", "h"], keep="last")
    df.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
