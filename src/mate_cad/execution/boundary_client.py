"""Reuse a native geometry process without losing crash or timeout isolation."""

from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
from contextlib import suppress
from typing import Any

_PREFIX = "MATE_CAD_BOUNDARY "
_LOCAL = threading.local()


class BoundaryProcessError(RuntimeError):
    """The isolated process crashed or did not finish a request."""


class BoundaryMeasurementError(RuntimeError):
    """The isolated process ran but could not measure the supplied geometry."""

    def __init__(self, message: str, *, stage: str | None = None) -> None:
        super().__init__(message)
        self.stage = stage


class _Client:
    def __init__(self) -> None:
        self.pid = os.getpid()
        self.replies: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        command = [
            sys.executable,
            "-u",
            "-m",
            "mate_cad.execution.full_assembly_boundary_worker",
            "--server",
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            env={
                **os.environ,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        atexit.register(self.close)

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            for line in self.process.stdout:
                if line.startswith(_PREFIX):
                    self.replies.put(line[len(_PREFIX) :])
        finally:
            self.replies.put(None)

    def close(self) -> None:
        if self.pid != os.getpid():
            return
        if self.process.poll() is None:
            with suppress(ProcessLookupError):
                self.process.kill()
        self.process.wait()
        self.reader.join(timeout=1)
        for stream in (self.process.stdin, self.process.stdout):
            if stream is not None:
                with suppress(OSError):
                    stream.close()
        atexit.unregister(self.close)

    def measure(self, request: dict[str, Any], timeout: float) -> dict[str, Any]:
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except (OSError, ValueError) as exc:
            raise BoundaryProcessError("OCCT boundary worker stopped accepting requests") from exc
        try:
            line = self.replies.get(timeout=timeout)
        except queue.Empty as exc:
            raise BoundaryProcessError(
                f"OCCT boundary worker timed out after {timeout:g}s"
            ) from exc
        if line is None:
            raise BoundaryProcessError(f"OCCT boundary worker exited ({self.process.poll()})")
        reply = json.loads(line)
        if "result" not in reply:
            raise BoundaryMeasurementError(
                reply.get("error", "OCCT boundary worker did not measure the pair"),
                stage=reply.get("stage"),
            )
        return reply["result"]


def measure(request: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    client = getattr(_LOCAL, "client", None)
    if client is None or client.pid != os.getpid():
        client = _LOCAL.client = _Client()
    try:
        return client.measure(request, timeout)
    except BoundaryProcessError:
        client.close()
        _LOCAL.client = None
        raise


def measure_fresh(request: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    """Run a recovery measurement without carrying over prior OCCT state."""
    client = _Client()
    try:
        return client.measure(request, timeout)
    finally:
        client.close()
