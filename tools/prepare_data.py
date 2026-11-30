"""Phase 1: raw traces -> data/processed/<trace>/{tasks.csv.gz, load_5min.csv, summary.json, overview.png}

  uv run python tools/prepare_data.py azure google [alibaba]
"""
from __future__ import annotations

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
from scheduler.data.traces import CONVERTERS  # noqa: E402


def overview(out: Path, name: str) -> None:
    load = pd.read_csv(out / "load_5min.csv")
    tasks = pd.read_csv(out / "tasks.csv.gz", usecols=["duration_s", "cpu"])
    days = load["t_s"] / 86400
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    ax[0, 0].plot(days, load["cpu_demand"], lw=0.6)
    ax[0, 0].set(title=f"{name}: CPU demand (5-min bins)", xlabel="day")
    ax[0, 1].plot(days, load["arrivals"], lw=0.6, color="tab:orange")
    ax[0, 1].set(title="task arrivals per 5 min", xlabel="day")
    d = tasks["duration_s"].clip(lower=1)
    ax[1, 0].hist(np.log10(d), bins=60)
    ax[1, 0].set(title="task duration", xlabel="log10(seconds)")
    ax[1, 1].hist(tasks["cpu"], bins=60, log=True, color="tab:green")
    ax[1, 1].set(title="task CPU request (units in summary.json)")
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=110)
    plt.close(fig)


def main() -> None:
    names = sys.argv[1:] or ["azure", "google"]
    for name in names:
        raw = ROOT / "data" / "raw" / name
        out = ROOT / "data" / "processed" / name
        if not raw.exists() or not any(raw.iterdir()):
            print(f"[skip] {name}: no raw data in {raw}")
            continue
        t = time.time()
        info = CONVERTERS[name](raw, out)
        overview(out, name)
        print(f"[ok] {name} in {time.time() - t:.0f}s -> {out}")
        print(json.dumps({k: info[k] for k in ("n_tasks", "n_censored", "load_span_days", "units")}, indent=1))


if __name__ == "__main__":
    main()
