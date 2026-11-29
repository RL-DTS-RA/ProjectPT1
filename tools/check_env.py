"""Phase-0 checkpoint: verify Python libs, Java, the CloudSim jar, and the Py4J bridge.

Run from the project root:  uv run python tools/check_env.py
Works on Linux, Windows and Colab.
"""
from __future__ import annotations

import importlib
import platform
import shutil
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JAR = ROOT / "sim-java" / "target" / "cloudsim-sim.jar"
LIBS = ["numpy", "pandas", "gymnasium", "stable_baselines3", "torch",
        "statsmodels", "pmdarima", "sklearn", "py4j", "fastapi"]


def main() -> int:
    ok = True
    print(f"python   {sys.version.split()[0]} on {platform.system()}")
    for name in LIBS:
        try:
            mod = importlib.import_module(name)
            print(f"  [ok] {name:18s} {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  [FAIL] {name}: {exc}")

    java = shutil.which("java")
    if not java:
        print("  [FAIL] java not on PATH (need JDK 17+)")
        return 1
    out = subprocess.run([java, "-version"], capture_output=True, text=True).stderr
    m = re.search(r'version "(\d+)', out)
    major = int(m.group(1)) if m else 0
    print(f"java     {major} ({'ok' if major >= 17 else 'TOO OLD, need 17+'})")
    if major < 17:
        return 1

    if not JAR.exists():
        print(f"  [FAIL] {JAR} missing - build with sim-java/mvnw package")
        return 1

    sys.path.insert(0, str(ROOT))
    try:
        from scheduler.bridge import SimBridge
        with SimBridge() as b:
            print(f"  [ok] bridge: {b.entry.ping()}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"  [FAIL] bridge: {exc}")

    print("PHASE0_OK" if ok else "PHASE0_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
