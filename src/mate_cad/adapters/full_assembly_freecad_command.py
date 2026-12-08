"""Host-side command wrapper for direct FreeCAD Full-Assembly submissions."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ..full_assembly_adapter import (
    FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA,
    FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA,
)
_WORKER = Path(__file__).with_name("full_assembly_freecad_worker.py")
_RESULT_SCHEMA = "mate-cad-full-assembly-freecad-adapter-result-1.0"


def _discover_freecad_command(explicit: Path | None) -> Path | None:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        return path if path.is_file() else None
    found = shutil.which("FreeCADCmd") or shutil.which("freecadcmd")
    return Path(found).resolve() if found else None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freecad-command", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    request = json.load(sys.stdin)
    if (
        not isinstance(request, dict)
        or request.get("schema") != FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA
    ):
        raise ValueError("unsupported Full-Assembly code-adapter request")
    if request.get("backend_id") != "freecad":
        raise ValueError("FreeCAD adapter received another backend id")
    freecad = _discover_freecad_command(arguments.freecad_command)
    if freecad is None:
        raise RuntimeError("FreeCADCmd was not found")
    timeout = float(arguments.timeout_seconds)
    if timeout <= 0.0:
        raise ValueError("FreeCAD adapter timeout must be positive")
    with tempfile.TemporaryDirectory(prefix="mate-cad-freecad-code-adapter-") as raw:
        temporary = Path(raw)
        request_path = temporary / "request.json"
        result_path = temporary / "result.json"
        request_path.write_text(
            json.dumps(request, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        worker_argv = [
            "full_assembly_freecad_worker",
            str(request_path.resolve(strict=True)),
            str(result_path.resolve()),
        ]
        code = (
            "import runpy,sys;"
            f"sys.argv={worker_argv!r};"
            f"runpy.run_path({str(_WORKER.resolve(strict=True))!r},run_name='__main__')"
        )
        completed = subprocess.run(
            [str(freecad), "-c", code],
            # FreeCAD may initialize local files in its working directory.
            # Keep them out of the empty canonical export directory.
            cwd=temporary,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            shell=False,
        )
        if not result_path.is_file():
            detail = (completed.stderr or completed.stdout)[-4000:]
            raise RuntimeError(
                f"FreeCAD adapter worker produced no result (exit {completed.returncode}): {detail}"
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            completed.returncode != 0
            or result.get("schema") != _RESULT_SCHEMA
            or result.get("case_id") != request.get("case_id")
            or result.get("status") != "ok"
        ):
            raise RuntimeError(
                "FreeCAD adapter worker failed: " + str(result.get("error", "unknown error"))
            )
    response = {
        "schema": FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA,
        "case_id": request["case_id"],
        "backend_id": "freecad",
        "evaluation_profile": request["evaluation_profile"],
        "adapter_version": "1.0.0",
        "status": "ok",
        "diagnostics": list(result.get("diagnostics", [])),
    }
    print("MATE_CAD_FULL_ASSEMBLY_RESPONSE=" + json.dumps(response, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
