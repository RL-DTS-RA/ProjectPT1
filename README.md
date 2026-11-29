# G064 Adaptive-Reward DRL Cloud Scheduler

See `PLAN.md` for phases and checkpoints.

## Setup (Windows / Linux)
1. Install **JDK 17** (Temurin: https://adoptium.net) and **uv** (https://docs.astral.sh/uv/).
   - Windows PowerShell: `winget install EclipseAdoptium.Temurin.17.JDK astral-sh.uv`
2. Build the simulator jar:
   - Linux: `cd sim-java && ./mvnw package`
   - Windows: `cd sim-java; .\mvnw.cmd package`
3. Install Python deps (uv fetches Python 3.12 itself): `uv sync`
4. Check everything: `uv run python tools/check_env.py` → must print `PHASE0_OK`.

## Running on Google Colab
1. Locally: `uv run python tools/bundle.py` → `dist/g064_bundle.zip`
2. Upload it to Google Drive as `MyDrive/g064/g064_bundle.zip`
3. Open `colab/00_setup.ipynb` in Colab (File → Upload notebook) and run all cells → `PHASE0_OK`.
4. Later notebooks (`colab/NN_*.ipynb`) write their outputs to `MyDrive/g064/results/`.
