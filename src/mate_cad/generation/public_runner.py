"""Local subprocess implementation of public executable test feedback."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..compiler import get_compiled_case
from .policy import check_candidate_source

MAX_CANDIDATE_SOURCE_BYTES = 256_000
MAX_WORKER_REPORT_BYTES = 8_000_000
_WINDOWS_NATIVE_CRASH_CODES = {0xC0000005, 0xC000001D, 0xC0000374}


def _is_windows_native_crash(returncode: int) -> bool:
    return returncode & 0xFFFFFFFF in _WINDOWS_NATIVE_CRASH_CODES


def _scrubbed_environment() -> dict[str, str]:
    allowed = {
        "COMSPEC",
        "PATH",
        "PATHEXT",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "WINDIR",
    }
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


@dataclass(frozen=True)
class ProcessEvaluationResult:
    payload: dict[str, Any] | None
    error: str | None


class IsolatedProcessEvaluator:
    """Evaluate trusted local code with public and/or hidden scenarios in a child process."""

    def __init__(
        self,
        family_id: str,
        *,
        timeout_seconds: float = 60.0,
        run_process: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        scratch_directory: Path | None = None,
    ) -> None:
        get_compiled_case(family_id)
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.family_id = family_id
        self.timeout_seconds = float(timeout_seconds)
        self.run_process = run_process
        self.scratch_directory = scratch_directory

    def evaluate(
        self,
        code: str,
        *,
        public_scenarios: int = 3,
        hidden_scenarios: int = 12,
        public_seed: int = 1729,
        hidden_seed: int = 104729,
        trajectory_steps: int = 0,
        parameter_trajectory_steps: int = 0,
    ) -> ProcessEvaluationResult:
        if public_scenarios < 0 or hidden_scenarios < 0:
            raise ValueError("scenario counts must be non-negative")
        source_bytes = len(code.encode("utf-8"))
        if source_bytes > MAX_CANDIDATE_SOURCE_BYTES:
            return ProcessEvaluationResult(
                None,
                "candidate source exceeds "
                f"{MAX_CANDIDATE_SOURCE_BYTES} byte limit ({source_bytes} bytes)",
            )
        try:
            tree = ast.parse(code, filename="candidate.py", mode="exec")
        except SyntaxError as error:
            return ProcessEvaluationResult(None, f"syntax error: {error}")
        policy = check_candidate_source(tree)
        if not policy.passed:
            return ProcessEvaluationResult(
                None,
                "candidate policy violation: " + "; ".join(policy.violations),
            )

        with tempfile.TemporaryDirectory(
            prefix="mate-cad-eval-", dir=self.scratch_directory
        ) as raw_dir:
            run_dir = Path(raw_dir).resolve()
            candidate_path = run_dir / "candidate.py"
            candidate_path.write_text(code, encoding="utf-8")
            command = [
                sys.executable,
                "-I",
                "-m",
                "mate_cad.execution.worker",
                "--candidate",
                str(candidate_path),
                "--compiled-case",
                self.family_id,
                "--public-scenarios",
                str(public_scenarios),
                "--hidden-scenarios",
                str(hidden_scenarios),
                "--public-seed",
                str(public_seed),
                "--hidden-seed",
                str(hidden_seed),
                "--trajectory-steps",
                str(trajectory_steps),
            ]
            command.extend(
                [
                    "--parameter-trajectory-steps",
                    str(parameter_trajectory_steps),
                ]
            )
            for attempt in range(2):
                try:
                    completed = (self.run_process or subprocess.run)(
                        command,
                        cwd=run_dir,
                        env=_scrubbed_environment(),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        timeout=self.timeout_seconds,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    return ProcessEvaluationResult(
                        None,
                        f"evaluation process exceeded {self.timeout_seconds:g} seconds",
                    )
                if attempt == 0 and _is_windows_native_crash(completed.returncode):
                    continue
                break
            if completed.returncode != 0:
                detail = completed.stderr.strip()[-2000:]
                return ProcessEvaluationResult(
                    None,
                    f"evaluation process exited {completed.returncode}: {detail}",
                )
            report_bytes = len(completed.stdout.encode("utf-8"))
            if report_bytes > MAX_WORKER_REPORT_BYTES:
                return ProcessEvaluationResult(
                    None,
                    "worker report exceeds "
                    f"{MAX_WORKER_REPORT_BYTES} byte limit ({report_bytes} bytes)",
                )
            try:
                payload = json.loads(completed.stdout)
            except json.JSONDecodeError as error:
                return ProcessEvaluationResult(None, f"invalid worker report: {error}")
            return ProcessEvaluationResult(payload, None)
