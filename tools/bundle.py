"""Pack the project into dist/g064_bundle.zip for Google Colab (upload it to Drive: MyDrive/g064/).

Includes source code, the prebuilt CloudSim jar and colab notebooks.
Excludes .venv, raw/processed data, results and build junk.
Run from the project root:  uv run python tools/bundle.py   (Linux / Windows)
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "g064_bundle.zip"
INCLUDE_DIRS = ["scheduler", "tools", "tests", "experiments", "app", "colab", "configs", "sim-java/src"]
INCLUDE_FILES = ["pyproject.toml", "PLAN.md", "README.md", "sim-java/pom.xml",
                 "sim-java/target/cloudsim-sim.jar"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache"}


def main() -> None:
    jar = ROOT / "sim-java/target/cloudsim-sim.jar"
    if not jar.exists():
        raise SystemExit("Build the jar first: cd sim-java && ./mvnw package   (Windows: mvnw.cmd package)")
    OUT.parent.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for d in INCLUDE_DIRS:
            for p in (ROOT / d).rglob("*"):
                if p.is_file() and not SKIP_PARTS & set(p.parts):
                    zf.write(p, p.relative_to(ROOT).as_posix()); n += 1
        for f in INCLUDE_FILES:
            p = ROOT / f
            if p.exists():
                zf.write(p, f); n += 1
    print(f"wrote {OUT} ({n} files, {OUT.stat().st_size / 1e6:.1f} MB)")
    print("Next: upload it to Google Drive at MyDrive/g064/g064_bundle.zip, then open colab/00_setup.ipynb in Colab.")


if __name__ == "__main__":
    main()
