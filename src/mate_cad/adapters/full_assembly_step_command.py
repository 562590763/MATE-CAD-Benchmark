"""Official command adapter for direct STEP-only Geometry Assembly submissions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..full_assembly_adapter import (
    FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA,
    FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA,
)
from .full_assembly_step import STEP_ARTIFACT_ADAPTER_VERSION, normalize_step_artifact


def main() -> int:
    request = json.load(sys.stdin)
    if (
        not isinstance(request, dict)
        or request.get("schema") != FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA
    ):
        raise ValueError("unsupported Full-Assembly artifact-adapter request")
    if request.get("backend_id") != "step":
        raise ValueError("STEP artifact adapter received another backend id")
    result = normalize_step_artifact(
        Path(request["candidate"]["path"]),
        request["output_directory"],
        case_id=str(request["case_id"]),
        evaluation_profile=str(request["evaluation_profile"]),
    )
    diagnostics = [
        f"XDE free shapes: {result.free_shape_count}",
        f"canonical parts/occurrences: {result.part_count}/{result.occurrence_count}",
        f"canonical assemblies: {result.assembly_count}",
        f"ignored empty components: {result.ignored_empty_component_count}",
        "STEP product structure recovered"
        if result.product_structure_present
        else "no STEP product structure; material solids were normalized under one flat root",
    ]
    response = {
        "schema": FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA,
        "case_id": request["case_id"],
        "backend_id": "step",
        "evaluation_profile": request["evaluation_profile"],
        "adapter_version": STEP_ARTIFACT_ADAPTER_VERSION,
        "status": "ok",
        "diagnostics": diagnostics,
    }
    print("MATE_CAD_FULL_ASSEMBLY_RESPONSE=" + json.dumps(response, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
