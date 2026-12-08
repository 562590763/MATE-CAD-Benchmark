"""Command entry point for model-generated SimpleCADAPI Full-Assembly code."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import simplecadapi as scad

from ..full_assembly_adapter import (
    FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA,
    FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA,
)
from .full_assembly_simplecad import export_simplecad_full_assembly_case

_CONSTRAINT_SOLVE_FAILURE_DIAGNOSTIC = "candidate-constraint-solve-failed"


class _ObservedConstraintSolve:
    """Remember only the candidate's most recent public solver outcome."""

    def __init__(self) -> None:
        self.assembly: Any | None = None
        self.error: BaseException | None = None


def _build_with_partial_constraint_recovery(
    build: Any,
    task: Any,
    assets: Any,
) -> tuple[Any, bool]:
    """Keep a constructed Assembly when its final public constraint solve fails.

    This deliberately does not repair participant code or catch geometry/API
    errors.  Recovery is limited to the exact exception raised by the public
    SimpleCADAPI constraint solver, after that solver has received an Assembly.
    """

    solve = scad.solve_assembly_constraints_rassembly
    observed = _ObservedConstraintSolve()

    def observing_solve(assembly: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            solved = solve(assembly, *args, **kwargs)
        except Exception as error:
            observed.assembly = assembly
            observed.error = error
            raise
        observed.assembly = None
        observed.error = None
        return solved

    scad.solve_assembly_constraints_rassembly = observing_solve
    try:
        try:
            return build(task, assets), False
        except Exception as error:
            if error is observed.error and isinstance(observed.assembly, scad.Assembly):
                return observed.assembly, True
            raise
    finally:
        scad.solve_assembly_constraints_rassembly = solve


def _load(path: Path) -> Any:
    specification = importlib.util.spec_from_file_location(
        "mate_cad_full_assembly_candidate", path
    )
    if specification is None or specification.loader is None:
        raise ValueError("cannot load SimpleCAD candidate module")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def main() -> int:
    request = json.load(sys.stdin)
    if (
        not isinstance(request, dict)
        or request.get("schema") != FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA
    ):
        raise ValueError("unsupported Full-Assembly code-adapter request")
    if request.get("backend_id") != "simplecadapi":
        raise ValueError("SimpleCAD adapter received another backend id")
    track = str(request["task"]["track"])
    supplied = tuple(
        (Path(str(row["path"])).resolve(strict=True), str(row["sha256"]))
        for row in request["assets"]
        if track == "given-parts" and row["mime_type"] == "model/step"
    )
    module = _load(Path(request["candidate"]["path"]).resolve(strict=True))
    build = getattr(module, "build_assembly", None)
    if not callable(build):
        raise ValueError("SimpleCAD candidate must define build_assembly(task, assets)")
    assembly, constraint_solve_failed = _build_with_partial_constraint_recovery(
        build,
        request["task"],
        request["assets"],
    )
    if not isinstance(assembly, scad.Assembly):
        raise TypeError("build_assembly() must return simplecadapi.Assembly")
    export_simplecad_full_assembly_case(
        assembly,
        request["output_directory"],
        case_id=str(request["case_id"]),
        track=track,
        evaluation_profile=str(request["evaluation_profile"]),
        supplied_step_assets=supplied,
    )
    response = {
        "schema": FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA,
        "case_id": request["case_id"],
        "backend_id": "simplecadapi",
        "evaluation_profile": request["evaluation_profile"],
        "adapter_version": "1.0.0",
        "status": "ok",
        "diagnostics": (
            [_CONSTRAINT_SOLVE_FAILURE_DIAGNOSTIC] if constraint_solve_failed else []
        ),
    }
    print("MATE_CAD_FULL_ASSEMBLY_RESPONSE=" + json.dumps(response, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
