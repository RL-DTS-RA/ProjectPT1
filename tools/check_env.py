"""Phase-0 checkpoint: verify Python libs, Java, the CloudSim jar, and the Py4J bridge.

Run from the project root:  uv run python tools/check_env.py
Works on Linux, Windows and Colab.
"""
from __future__ import annotations

import importlib
import platform
import shutil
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
    ver = subprocess.run([java, "-version"], capture_output=True, text=True).stderr.splitlines()[0]
    print(f"java     {ver}")

    if not JAR.exists():
        print(f"  [FAIL] {JAR} missing - build with sim-java/mvnw package")
        return 1

    from py4j.java_gateway import GatewayParameters, JavaGateway
    proc = subprocess.Popen([java, "-cp", str(JAR), "edu.g064.sim.Gateway", "25333"],
                            stdout=subprocess.PIPE, text=True)
    try:
        line = proc.stdout.readline().strip()
        assert line.startswith("GATEWAY_READY"), line
        gw = JavaGateway(gateway_parameters=GatewayParameters(port=25333))
        print(f"  [ok] bridge: {gw.entry_point.ping()}")
        gw.close()
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"  [FAIL] bridge: {exc}")
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    print("PHASE0_OK" if ok else "PHASE0_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
