"""Small participant-facing command line interface for MATE-CAD.

Dataset construction, annotation, and one-time audits deliberately live in
their own modules. This CLI exposes only operations needed to understand and
use a published benchmark release.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .full_assembly_capabilities import (
    cadquery_full_assembly_capabilities,
    freecad_full_assembly_capabilities,
    simplecadapi_full_assembly_capabilities,
    step_artifact_full_assembly_capabilities,
    summarize_backend_joint_type_coverage,
)
from .functional_batch import (
    batch_score_summary_dict as functional_batch_score_summary_dict,
)
from .functional_batch import batch_summary_dict as functional_batch_summary_dict
from .functional_batch import (
    run_functional_batch,
    score_functional_batch,
    validate_functional_batch,
    validate_functional_batch_score,
)
from .functional_release import (
    execution_summary_dict as functional_execution_summary_dict,
)
from .functional_release import (
    run_functional_case,
    score_functional_execution,
    validate_functional_execution,
    validate_functional_score,
)
from .functional_release import score_summary_dict as functional_score_summary_dict
from .published_data import (
    load_published_case,
    materialize_task_inputs,
    validate_benchmark_release,
)
from .release_batch import (
    run_published_batch,
    validate_public_batch,
)
from .release_batch import summary_dict as batch_summary_dict
from .release_execution import run_published_case, summary_dict, validate_public_execution
from .release_package import validate_data_packages
from .release_score_batch import (
    score_published_batch,
    validate_public_batch_score,
)
from .release_score_batch import summary_dict as batch_score_summary_dict
from .release_scoring import (
    score_published_case,
    validate_public_case_score,
)
from .release_scoring import summary_dict as score_summary_dict
from .task_taxonomy import TASK_DEFINITIONS


def _json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _task_rows() -> list[dict[str, Any]]:
    return [
        {
            "dataset_id": task.dataset_id,
            "input_modalities": list(task.public_input_modalities),
            "role": task.benchmark_role,
            "task_id": task.task_id,
        }
        for task in TASK_DEFINITIONS
    ]


def _backend_rows() -> list[Mapping[str, Any]]:
    return [
        simplecadapi_full_assembly_capabilities(),
        freecad_full_assembly_capabilities(),
        cadquery_full_assembly_capabilities(),
        step_artifact_full_assembly_capabilities(),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mate-cad",
        description="Validate and inspect an MATE-CAD release.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("tasks", help="list the four core and two optional tasks")
    backends = commands.add_parser("backends", help="show official backend capability declarations")
    backends.add_argument(
        "--data-root",
        type=Path,
        help="also report Joint-type compatibility against a materialized release",
    )

    data = commands.add_parser("data", help="inspect or validate case-centric benchmark data")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    data_validate = data_commands.add_parser("validate", help="validate all released cases")
    data_validate.add_argument("data_root", type=Path, nargs="?", default=Path("data"))
    data_validate.add_argument(
        "--deep",
        action="store_true",
        help="also recompute every file hash (slow; intended for final archive checks)",
    )
    data_validate.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="allow a construction staging root that does not yet contain all datasets",
    )
    data_validate.add_argument(
        "--material-geometry",
        action="store_true",
        help="also reopen every Complete/Pairwise part STEP and require one solid B-Rep",
    )
    data_list = data_commands.add_parser("list", help="list datasets or cases")
    data_list.add_argument("data_root", type=Path, nargs="?", default=Path("data"))
    data_list.add_argument("--dataset")
    data_verify_package = data_commands.add_parser(
        "verify-package", help="stream-verify data archive manifests and every member"
    )
    data_verify_package.add_argument("package_directory", type=Path)
    data_verify_package.add_argument("--published-manifest", type=Path)

    case = commands.add_parser("case", help="inspect a case or isolate one task's inputs")
    case_commands = case.add_subparsers(dest="case_command", required=True)
    case_show = case_commands.add_parser("show", help="print one case.json")
    case_show.add_argument("dataset_id")
    case_show.add_argument("case_id")
    case_show.add_argument("--data-root", type=Path, default=Path("data"))
    case_prepare = case_commands.add_parser(
        "prepare", help="copy only the files visible to one evaluated task"
    )
    case_prepare.add_argument("dataset_id")
    case_prepare.add_argument("case_id")
    case_prepare.add_argument("task_id")
    case_prepare.add_argument("workspace", type=Path)
    case_prepare.add_argument("--data-root", type=Path, default=Path("data"))
    case_prepare.add_argument(
        "--text-profile",
        choices=("natural-text", "engineering-text"),
        help="select one isolated text condition; defaults to Natural-Text",
    )

    run = commands.add_parser(
        "run", help="execute participant CAD source or an assembly STEP artifact"
    )
    run_commands = run.add_subparsers(dest="run_command", required=True)
    run_case = run_commands.add_parser(
        "case", help="create a canonical, hash-bound single-case submission bundle"
    )
    run_case.add_argument("dataset_id")
    run_case.add_argument("case_id")
    run_case.add_argument("task_id")
    run_case.add_argument(
        "candidate_file",
        type=Path,
        help="Python project/.py file, or one .step/.stp file with --backend step",
    )
    run_case.add_argument("output_directory", type=Path)
    run_case.add_argument(
        "--backend",
        required=True,
        choices=("simplecadapi", "freecad", "cadquery", "step"),
    )
    run_case.add_argument(
        "--profile",
        default=None,
        choices=("geometry-assembly", "structured-full-assembly"),
        help="defaults to geometry-assembly for STEP and structured-full-assembly otherwise",
    )
    run_case.add_argument("--data-root", type=Path, default=Path("data"))
    run_case.add_argument("--timeout-seconds", type=float, default=300.0)
    run_case.add_argument("--freecad-command", type=Path)
    run_validate = run_commands.add_parser(
        "validate", help="verify every byte and release binding in one run bundle"
    )
    run_validate.add_argument("output_directory", type=Path)
    run_validate.add_argument("--data-root", type=Path, default=Path("data"))
    run_batch = run_commands.add_parser(
        "batch",
        help="run one source project/file or <case-id>.step artifact per case",
    )
    run_batch.add_argument("dataset_id")
    run_batch.add_argument("task_id")
    run_batch.add_argument("source_directory", type=Path)
    run_batch.add_argument("output_directory", type=Path)
    run_batch.add_argument(
        "--backend",
        required=True,
        choices=("simplecadapi", "freecad", "cadquery", "step"),
    )
    run_batch.add_argument(
        "--profile",
        default=None,
        choices=("geometry-assembly", "structured-full-assembly"),
        help="defaults to geometry-assembly for STEP and structured-full-assembly otherwise",
    )
    run_batch.add_argument("--system-id", required=True)
    run_batch.add_argument("--system-version", required=True)
    run_batch.add_argument("--case-id", action="append", default=[])
    run_batch.add_argument("--resume", action="store_true")
    run_batch.add_argument("--data-root", type=Path, default=Path("data"))
    run_batch.add_argument("--timeout-seconds", type=float, default=300.0)
    run_batch.add_argument("--freecad-command", type=Path)
    run_validate_batch = run_commands.add_parser(
        "validate-batch", help="verify all case receipts and release bindings in a batch"
    )
    run_validate_batch.add_argument("output_directory", type=Path)
    run_validate_batch.add_argument("--data-root", type=Path, default=Path("data"))

    score = commands.add_parser("score", help="deterministically score public run bundles")
    score_commands = score.add_subparsers(dest="score_command", required=True)
    score_case = score_commands.add_parser("case", help="measure and score one run bundle")
    score_case.add_argument("execution_directory", type=Path)
    score_case.add_argument("output_directory", type=Path)
    score_case.add_argument("--data-root", type=Path, default=Path("data"))
    score_case.add_argument("--max-surface-samples", type=int, default=600)
    score_case.add_argument("--timeout-seconds", type=float, default=900.0)
    score_validate = score_commands.add_parser(
        "validate", help="validate one score bundle and optionally recompute CAD measurements"
    )
    score_validate.add_argument("score_directory", type=Path)
    score_validate.add_argument("--execution-directory", type=Path, required=True)
    score_validate.add_argument("--data-root", type=Path, default=Path("data"))
    score_validate.add_argument("--recompute", action="store_true")
    score_batch = score_commands.add_parser(
        "batch", help="score every run in a batch and aggregate SUC and quality"
    )
    score_batch.add_argument("execution_batch", type=Path)
    score_batch.add_argument("output_directory", type=Path)
    score_batch.add_argument("--data-root", type=Path, default=Path("data"))
    score_batch.add_argument("--max-surface-samples", type=int, default=600)
    score_batch.add_argument("--case-timeout-seconds", type=float, default=900.0)
    score_batch.add_argument("--resume", action="store_true")
    score_validate_batch = score_commands.add_parser(
        "validate-batch", help="validate case scores and recompute their SUC/quality aggregate"
    )
    score_validate_batch.add_argument("score_directory", type=Path)
    score_validate_batch.add_argument("--execution-batch", type=Path, required=True)
    score_validate_batch.add_argument("--data-root", type=Path, default=Path("data"))
    score_validate_batch.add_argument("--recompute-cases", action="store_true")

    functional = commands.add_parser(
        "functional",
        help="run and score parameterized Functional-Synthesis source",
    )
    functional_commands = functional.add_subparsers(dest="functional_command", required=True)
    functional_run = functional_commands.add_parser(
        "run", help="execute one build(parameters, drives) candidate"
    )
    functional_run.add_argument("case_id")
    functional_run.add_argument("candidate_file", type=Path)
    functional_run.add_argument("output_directory", type=Path)
    functional_run.add_argument("--data-root", type=Path, default=Path("data"))
    functional_run.add_argument("--timeout-seconds", type=float, default=300.0)
    functional_run_batch = functional_commands.add_parser(
        "run-batch", help="resumably execute one <case-id>.py file per functional case"
    )
    functional_run_batch.add_argument("source_directory", type=Path)
    functional_run_batch.add_argument("output_directory", type=Path)
    functional_run_batch.add_argument("--system-id", required=True)
    functional_run_batch.add_argument("--system-version", required=True)
    functional_run_batch.add_argument("--case-id", action="append", default=[])
    functional_run_batch.add_argument("--resume", action="store_true")
    functional_run_batch.add_argument("--data-root", type=Path, default=Path("data"))
    functional_run_batch.add_argument("--timeout-seconds", type=float, default=300.0)
    functional_validate_run = functional_commands.add_parser(
        "validate-run", help="verify a Functional-Synthesis execution receipt"
    )
    functional_validate_run.add_argument("execution_directory", type=Path)
    functional_validate_run.add_argument("--data-root", type=Path, default=Path("data"))
    functional_validate_run_batch = functional_commands.add_parser(
        "validate-run-batch", help="verify all functional execution receipts in a batch"
    )
    functional_validate_run_batch.add_argument("output_directory", type=Path)
    functional_validate_run_batch.add_argument("--data-root", type=Path, default=Path("data"))
    functional_score = functional_commands.add_parser(
        "score", help="compute deterministic continuous functional quality"
    )
    functional_score.add_argument("execution_directory", type=Path)
    functional_score.add_argument("output_directory", type=Path)
    functional_score.add_argument("--data-root", type=Path, default=Path("data"))
    functional_score_batch = functional_commands.add_parser(
        "score-batch", help="score and aggregate every functional execution in a batch"
    )
    functional_score_batch.add_argument("execution_batch", type=Path)
    functional_score_batch.add_argument("output_directory", type=Path)
    functional_score_batch.add_argument("--resume", action="store_true")
    functional_score_batch.add_argument("--data-root", type=Path, default=Path("data"))
    functional_validate_score = functional_commands.add_parser(
        "validate-score", help="recompute and verify one functional score"
    )
    functional_validate_score.add_argument("score_directory", type=Path)
    functional_validate_score.add_argument("--execution-directory", type=Path, required=True)
    functional_validate_score.add_argument("--data-root", type=Path, default=Path("data"))
    functional_validate_score_batch = functional_commands.add_parser(
        "validate-score-batch",
        help="verify functional case scores, tables, and aggregate",
    )
    functional_validate_score_batch.add_argument("score_directory", type=Path)
    functional_validate_score_batch.add_argument("--execution-batch", type=Path, required=True)
    functional_validate_score_batch.add_argument("--data-root", type=Path, default=Path("data"))
    return parser


def _list_data(data_root: Path, dataset_id: str | None) -> dict[str, Any]:
    root = data_root.resolve(strict=True)
    index = json.loads((root / "benchmark.json").read_text(encoding="utf-8"))
    if not isinstance(index, dict):
        raise ValueError("benchmark.json must contain an object")
    if dataset_id is None:
        return {"datasets": index["datasets"], "schema": index["schema"]}
    matches = [row for row in index["datasets"] if row["dataset_id"] == dataset_id]
    if len(matches) != 1:
        raise KeyError(f"unknown dataset: {dataset_id}")
    manifest_path = root / str(matches[0]["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("dataset.json must contain an object")
    return {
        "case_count": manifest["case_count"],
        "cases": manifest["cases"],
        "dataset_id": dataset_id,
        "difficulty": manifest["difficulty"],
        "task_ids": manifest["task_ids"],
    }


def _selected_profile(backend_id: str, requested: str | None) -> str:
    if requested is not None:
        return requested
    return "geometry-assembly" if backend_id == "step" else "structured-full-assembly"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "tasks":
        _json({"tasks": _task_rows()})
        return 0
    if args.command == "backends":
        payload: dict[str, Any] = {"backends": _backend_rows()}
        if args.data_root is not None:
            payload["joint_type_coverage"] = summarize_backend_joint_type_coverage(args.data_root)
        _json(payload)
        return 0
    if args.command == "data" and args.data_command == "validate":
        report = validate_benchmark_release(
            args.data_root,
            verify_hashes=args.deep,
            require_complete=not args.allow_incomplete,
        )
        if args.material_geometry:
            from .material_geometry import validate_benchmark_material_geometry

            report["material_geometry"] = validate_benchmark_material_geometry(args.data_root)
        _json(report)
        return 0
    if args.command == "data" and args.data_command == "list":
        _json(_list_data(args.data_root, args.dataset))
        return 0
    if args.command == "case" and args.case_command == "show":
        _case_dir, payload = load_published_case(
            args.data_root,
            dataset_id=args.dataset_id,
            case_id=args.case_id,
        )
        _json(payload)
        return 0
    if args.command == "data" and args.data_command == "verify-package":
        _json(
            validate_data_packages(
                args.package_directory,
                published_manifest=args.published_manifest,
            )
        )
        return 0
    if args.command == "case" and args.case_command == "prepare":
        _json(
            materialize_task_inputs(
                data_root=args.data_root,
                dataset_id=args.dataset_id,
                case_id=args.case_id,
                task_id=args.task_id,
                workspace=args.workspace,
                input_variant=args.text_profile,
            )
        )
        return 0
    if args.command == "run" and args.run_command == "case":
        _json(
            summary_dict(
                run_published_case(
                    data_root=args.data_root,
                    dataset_id=args.dataset_id,
                    case_id=args.case_id,
                    task_id=args.task_id,
                    candidate_file=args.candidate_file,
                    output_directory=args.output_directory,
                    backend_id=args.backend,
                    evaluation_profile=_selected_profile(args.backend, args.profile),
                    timeout_seconds=args.timeout_seconds,
                    freecad_command=args.freecad_command,
                )
            )
        )
        return 0
    if args.command == "run" and args.run_command == "validate":
        _json(validate_public_execution(args.output_directory, data_root=args.data_root))
        return 0
    if args.command == "run" and args.run_command == "batch":
        _json(
            batch_summary_dict(
                run_published_batch(
                    data_root=args.data_root,
                    dataset_id=args.dataset_id,
                    task_id=args.task_id,
                    source_directory=args.source_directory,
                    output_directory=args.output_directory,
                    backend_id=args.backend,
                    evaluation_profile=_selected_profile(args.backend, args.profile),
                    system_id=args.system_id,
                    system_version=args.system_version,
                    timeout_seconds=args.timeout_seconds,
                    case_ids=args.case_id,
                    resume=args.resume,
                    freecad_command=args.freecad_command,
                )
            )
        )
        return 0
    if args.command == "run" and args.run_command == "validate-batch":
        _json(validate_public_batch(args.output_directory, data_root=args.data_root))
        return 0
    if args.command == "score" and args.score_command == "case":
        _json(
            score_summary_dict(
                score_published_case(
                    args.execution_directory,
                    args.output_directory,
                    data_root=args.data_root,
                    max_surface_samples=args.max_surface_samples,
                    timeout_seconds=args.timeout_seconds,
                )
            )
        )
        return 0
    if args.command == "score" and args.score_command == "validate":
        _json(
            validate_public_case_score(
                args.score_directory,
                execution_directory=args.execution_directory,
                data_root=args.data_root,
                recompute=args.recompute,
            )
        )
        return 0
    if args.command == "score" and args.score_command == "batch":
        _json(
            batch_score_summary_dict(
                score_published_batch(
                    args.execution_batch,
                    args.output_directory,
                    data_root=args.data_root,
                    max_surface_samples=args.max_surface_samples,
                    case_timeout_seconds=args.case_timeout_seconds,
                    resume=args.resume,
                )
            )
        )
        return 0
    if args.command == "score" and args.score_command == "validate-batch":
        _json(
            validate_public_batch_score(
                args.score_directory,
                execution_batch=args.execution_batch,
                data_root=args.data_root,
                recompute_cases=args.recompute_cases,
            )
        )
        return 0
    if args.command == "functional" and args.functional_command == "run":
        _json(
            functional_execution_summary_dict(
                run_functional_case(
                    data_root=args.data_root,
                    case_id=args.case_id,
                    candidate_file=args.candidate_file,
                    output_directory=args.output_directory,
                    timeout_seconds=args.timeout_seconds,
                )
            )
        )
        return 0
    if args.command == "functional" and args.functional_command == "run-batch":
        _json(
            functional_batch_summary_dict(
                run_functional_batch(
                    data_root=args.data_root,
                    source_directory=args.source_directory,
                    output_directory=args.output_directory,
                    system_id=args.system_id,
                    system_version=args.system_version,
                    timeout_seconds=args.timeout_seconds,
                    case_ids=args.case_id,
                    resume=args.resume,
                )
            )
        )
        return 0
    if args.command == "functional" and args.functional_command == "validate-run":
        _json(
            validate_functional_execution(
                args.execution_directory,
                data_root=args.data_root,
            )
        )
        return 0
    if args.command == "functional" and args.functional_command == "validate-run-batch":
        _json(validate_functional_batch(args.output_directory, data_root=args.data_root))
        return 0
    if args.command == "functional" and args.functional_command == "score":
        _json(
            functional_score_summary_dict(
                score_functional_execution(
                    args.execution_directory,
                    args.output_directory,
                    data_root=args.data_root,
                )
            )
        )
        return 0
    if args.command == "functional" and args.functional_command == "score-batch":
        _json(
            functional_batch_score_summary_dict(
                score_functional_batch(
                    args.execution_batch,
                    args.output_directory,
                    data_root=args.data_root,
                    resume=args.resume,
                )
            )
        )
        return 0
    if args.command == "functional" and args.functional_command == "validate-score":
        _json(
            validate_functional_score(
                args.score_directory,
                execution_directory=args.execution_directory,
                data_root=args.data_root,
            )
        )
        return 0
    if args.command == "functional" and args.functional_command == "validate-score-batch":
        _json(
            validate_functional_batch_score(
                args.score_directory,
                execution_batch=args.execution_batch,
                data_root=args.data_root,
            )
        )
        return 0
    raise AssertionError("unhandled command")


if __name__ == "__main__":
    raise SystemExit(main())
