"""Pure-Python helpers shared by native Full-Assembly exporter commands.

This module intentionally has no MATE-CAD, FreeCAD, CadQuery, or OCC
imports.  The standalone FreeCAD worker can therefore import it from beside
its own script inside FreeCAD's bundled Python runtime.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SUBMISSION_SCHEMA = "mate-cad-full-assembly-assembly-submission-1.1"
REPLAY_SCHEMA = "mate-cad-full-assembly-replay-hook-1.0"


def canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical(payload)).hexdigest()


def file_sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_id(value: Any, *, fallback: str) -> str:
    """Return a stable canonical identifier without accepting path syntax."""

    raw = str(value).strip() if value is not None else ""
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-.")
    if not normalized:
        normalized = fallback
    if not normalized or normalized in {".", ".."}:
        raise ValueError("native assembly object has no portable identifier")
    return normalized


def identity_matrix() -> tuple[tuple[float, ...], ...]:
    return (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def matmul(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(
            sum(float(left[row][inner]) * float(right[inner][column]) for inner in range(4))
            for column in range(4)
        )
        for row in range(4)
    )


def serialize_transform(
    matrix: Sequence[Sequence[float]], *, native_length_to_cm: float
) -> dict[str, list[float]]:
    return {
        "origin": [float(matrix[index][3]) * native_length_to_cm for index in range(3)],
        "x_axis": [float(matrix[index][0]) for index in range(3)],
        "y_axis": [float(matrix[index][1]) for index in range(3)],
        "z_axis": [float(matrix[index][2]) for index in range(3)],
    }


def asset_table(assets: Sequence[Mapping[str, Any]]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for asset in assets:
        if asset.get("mime_type") != "model/step":
            continue
        digest = str(asset.get("sha256", ""))
        path = Path(str(asset.get("path", ""))).resolve(strict=True)
        if len(digest) != 64 or file_sha(path) != digest:
            raise ValueError("native adapter received an invalid STEP asset binding")
        if digest in result and result[digest] != path:
            raise ValueError("native adapter received duplicate STEP hashes at different paths")
        result[digest] = path
    return result


def write_bundle(
    output_directory: str | Path,
    *,
    case_id: str,
    parts: Sequence[Mapping[str, Any]],
    assemblies: Sequence[Mapping[str, Any]],
    occurrences: Sequence[Mapping[str, Any]],
    joints: Sequence[Mapping[str, Any]],
    grounded_occurrence_ids: Sequence[str],
) -> dict[str, Any]:
    """Write the canonical JSON and fixed replay hook after STEP export."""

    target = Path(output_directory).resolve(strict=True)
    expected_before = {"parts"}
    if {path.name for path in target.iterdir()} != expected_before:
        raise ValueError("native adapter output must contain only its completed parts directory")
    body: dict[str, Any] = {
        "schema": SUBMISSION_SCHEMA,
        "case_id": str(case_id),
        "units": {"angle": "radian", "length": "centimeter"},
        "parts": [dict(row) for row in parts],
        "assemblies": [dict(row) for row in assemblies],
        "occurrences": [dict(row) for row in occurrences],
        "joints": [dict(row) for row in joints],
        "grounded_occurrence_ids": sorted(set(grounded_occurrence_ids)),
        "replay_file": "replay.py",
    }
    payload = {**body, "sha256": sha(body)}
    (target / "assembly.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (target / "replay.py").write_text(
        "def mate_cad_replay():\n"
        f"    return {{'schema': {REPLAY_SCHEMA!r}, "
        f"'assembly_json_sha256': {payload['sha256']!r}}}\n",
        encoding="utf-8",
        newline="\n",
    )
    return payload


__all__ = [
    "asset_table",
    "canonical",
    "file_sha",
    "identity_matrix",
    "matmul",
    "portable_id",
    "serialize_transform",
    "sha",
    "write_bundle",
]
