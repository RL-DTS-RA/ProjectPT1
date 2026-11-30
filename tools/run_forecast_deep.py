"""Phase 2 (Colab half): LSTM / GRU / TCN under the same protocol as run_forecast_stats.py.

  python tools/run_forecast_deep.py [azure google] [--models lstm gru tcn] [--seeds 0 1 2] [--out DIR]
Writes <out>/deep.csv (per seed rows) - same columns as results/forecast/stats.csv.
Runs on CPU too (slow); intended for a Colab GPU runtime.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scheduler.forecast.common import HORIZONS, load_series, score, split_index, targets  # noqa: E402
from scheduler.forecast.deep_models import fit_predict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="*", default=["azure", "google"])
    ap.add_argument("--models", nargs="*", default=["lstm", "gru", "tcn"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "results" / "forecast"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "deep.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["trace"], r["model"], r["seed"]) for r in rows}
    for trace in a.traces:
        y = load_series(trace)
        train_std = float(y[: split_index(len(y))].std())
        tg = {h: targets(y, h) for h in HORIZONS}
        for name in a.models:
            for seed in a.seeds:
                if (trace, name, seed) in done:
                    print(f"skip {trace} {name} seed={seed} (already in {path})")
                    continue
                t0 = time.time()
                preds, meta = fit_predict(name, y, {h: o for h, (o, _) in tg.items()}, seed=seed,
                                          max_epochs=a.max_epochs)
                for h, (_, truth) in tg.items():
                    m = score(truth, preds[h], train_std)
                    rows.append({"trace": trace, "model": name, "h": h, "seed": seed, **m,
                                 "seconds": round(time.time() - t0, 1), "meta": json.dumps(meta)})
                    print(f"{trace:7s} {name:5s} seed={seed} h={h:2d}  MAE={m['MAE']:10.2f}  "
                          f"RMSE={m['RMSE']:10.2f}  R2={m['R2']:7.3f}  {meta}", flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)   # save after every run (Colab may disconnect)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
