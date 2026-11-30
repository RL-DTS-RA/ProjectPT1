"""Download raw trace samples into data/raw/<trace>/ (resumable, cross-platform).

  uv run python tools/download_traces.py azure            # Azure 2019 (V2) vmtable  (~1 file)
  uv run python tools/download_traces.py google --parts 120   # Google 2011 task_events parts
  uv run python tools/download_traces.py alibaba --url <link-from-survey>/batch_task.tar.gz

Alibaba 2018 needs the download link from the survey at
http://alibabadeveloper.mikecrm.com/BdJtacN (see github.com/alibaba/clusterdata).
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
AZURE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/"
GOOGLE = "https://storage.googleapis.com/clusterdata-2011-2/task_events/part-{:05d}-of-00500.csv.gz"
ALIBABA_SHA256 = {"batch_task.tar.gz": "7c4b32361bd1ec2083647a8f52a6854a03bc125ca5c202652316c499fbf978c6"}
UA = {"User-Agent": "g064-trace-downloader/0.1"}


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip (exists) {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url, headers={**UA, **({"Range": f"bytes={have}-"} if have else {})})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab" if have else "wb") as f:
        total = int(r.headers.get("Content-Length", 0)) + have
        done = have
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:7.1f}/{total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", choices=["azure", "google", "alibaba"])
    ap.add_argument("--parts", type=int, default=120, help="google: number of task_events parts (~1.4 h each)")
    ap.add_argument("--url", help="alibaba: batch_task.tar.gz URL from the survey")
    a = ap.parse_args()

    if a.trace == "azure":
        for name in ["trace_data_vmtable_vmtable.csv.gz", "schema.csv"]:
            fetch(AZURE + name, RAW / "azure" / name)
    elif a.trace == "google":
        for i in range(a.parts):
            fetch(GOOGLE.format(i), RAW / "google" / f"task_events-{i:05d}.csv.gz")
    else:
        if not a.url:
            raise SystemExit("alibaba needs --url (get it from the survey, see module docstring)")
        dest = RAW / "alibaba" / "batch_task.tar.gz"
        fetch(a.url, dest)
        ok = sha256(dest) == ALIBABA_SHA256["batch_task.tar.gz"]
        print("sha256", "OK" if ok else "MISMATCH - re-download")


if __name__ == "__main__":
    main()
