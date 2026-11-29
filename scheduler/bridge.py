"""Launch the CloudSim Plus jar as a Py4J gateway and connect to it.

Robust to JVM noise on stdout (e.g. Colab's cgroup warning): we scan lines until
GATEWAY_READY appears, with a timeout, then keep draining stdout in a daemon thread
so the JVM never blocks on a full pipe.
"""
from __future__ import annotations

import queue
import shutil
import socket
import subprocess
import threading
from pathlib import Path

from py4j.java_gateway import GatewayParameters, JavaGateway

ROOT = Path(__file__).resolve().parents[1]
JAR = ROOT / "sim-java" / "target" / "cloudsim-sim.jar"
READY = "GATEWAY_READY"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SimBridge:
    """Context manager: `with SimBridge() as b: b.entry.ping()`."""

    def __init__(self, jar: Path = JAR, port: int | None = None, timeout: float = 30.0,
                 java_opts: tuple[str, ...] = ("-Xlog:disable", "-Xlog:all=error:stderr")):
        java = shutil.which("java")
        if java is None:
            raise RuntimeError("java not found on PATH (need JDK 17+)")
        if not Path(jar).exists():
            raise FileNotFoundError(f"{jar} missing - build it with sim-java/mvnw package")
        self.port = port or _free_port()
        self.log: list[str] = []
        self.proc = subprocess.Popen(
            [java, *java_opts, "-cp", str(jar), "edu.g064.sim.Gateway", str(self.port)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._pump, args=(lines,), daemon=True).start()
        try:
            while True:
                line = lines.get(timeout=timeout)
                if line is None:
                    raise RuntimeError("JVM exited before ready:\n" + "\n".join(self.log))
                if line.startswith(READY):
                    break
        except queue.Empty:
            self.close()
            raise TimeoutError(f"no {READY} within {timeout}s:\n" + "\n".join(self.log)) from None
        self.gateway = JavaGateway(gateway_parameters=GatewayParameters(port=self.port, auto_convert=True))
        self.entry = self.gateway.entry_point

    def _pump(self, lines: "queue.Queue[str | None]") -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.rstrip()
            self.log.append(line)
            lines.put(line)
        lines.put(None)

    def close(self) -> None:
        gw = getattr(self, "gateway", None)
        if gw is not None:
            try:
                gw.shutdown()
            except Exception:  # noqa: BLE001
                pass
            self.gateway = None
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self) -> "SimBridge":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
