"""Resumable Functional-Synthesis batch execution, scoring, and aggregation."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import shutil
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any
from uuid import uuid4

from .adapters.simplecad_constraint_suite import validate_simplecadapi_certified_install
from .compiler import build_functional_synthesis_catalog
from .functional_quality import FUNCTIONAL_QUALITY_METRIC
from .functional_release import (
    run_functional_case,
    score_functional_execution,
    validate_functional_execution,
    validate_functional_score,
)
from .published_data import file_sha256

FUNCTIONAL_BATCH_PROGRESS_SCHEMA = "mate-cad-functional-batch-progress-1.0"
FUNCTIONAL_BATCH_SCHEMA = "mate-cad-functional-batch-1.0"
FUNCTIONAL_BATCH_SCORE_PROGRESS_SCHEMA = "mate-cad-functional-batch-score-progress-1.0"
FUNCTIONAL_BATCH_SCORE_SCHEMA = "mate-cad-functional-batch-score-1.0"


@dataclass(frozen=True)
class FunctionalBatchSummary:
    coverage: str
    case_count: int
    passed_case_count: int
    failed_case_count: int
    output_directory: str
    receipt_sha256: str


@dataclass(frozen=True)
class FunctionalBatchScoreSummary:
    coverage: str
    case_count: int
    scored_case_count: int
    scoring_failure_count: int
    official_score_valid: bool
    mean_functional_quality: float | None
    functional_success_rate: float | None
    output_directory: str
    score_sha256: str


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _with_hash(payload: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(payload)
    body["sha256"] = hashlib.sha256(_canonical(body)).hexdigest()
    return body


def _verify_hash(payload: Mapping[str, Any], *, label: str) -> None:
    body = dict(payload)
    observed = body.pop("sha256", None)
    if not isinstance(observed, str) or observed != hashlib.sha256(_canonical(body)).hexdigest():
        raise ValueError(f"{label} SHA-256 mismatch")


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {label}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain one object")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _identifier(value: str, *, name: str) -> str:
    normalized = str(value).strip()
    if not normalized or any(
        not (character.isascii() and (character.isalnum() or character in "-_ ."))
        for character in normalized
    ):
        raise ValueError(f"{name} must contain only portable letters, digits, spaces, -, _, or .")
    return normalized


def _dataset_cases(data: Path) -> tuple[Path, list[str], dict[str, str]]:
    manifest_path = data / "functional-synthesis" / "dataset.json"
    manifest = _read_json(manifest_path.resolve(strict=True), label="functional dataset")
    rows = manifest.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("published Functional Synthesis dataset contains no cases")
    case_ids: list[str] = []
    difficulties: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("functional dataset case index is invalid")
        case_id = str(row.get("case_id", ""))
        difficulty = str(row.get("difficulty", ""))
        if not case_id or difficulty not in {"easy", "medium", "hard"}:
            raise ValueError("functional dataset case identity/difficulty is invalid")
        case_ids.append(case_id)
        difficulties[case_id] = difficulty
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("functional dataset contains duplicate case ids")
    if manifest.get("case_count") != len(case_ids):
        raise ValueError("functional dataset case count is invalid")
    return manifest_path, case_ids, difficulties


def _selected_cases(all_case_ids: Sequence[str], requested: Sequence[str]) -> list[str]:
    if not requested:
        return list(all_case_ids)
    if len(requested) != len(set(requested)):
        raise ValueError("functional batch case selection contains duplicates")
    unknown = set(requested) - set(all_case_ids)
    if unknown:
        raise ValueError(f"functional batch selection contains unknown ids: {sorted(unknown)}")
    selected = set(requested)
    return [case_id for case_id in all_case_ids if case_id in selected]


def _run_progress(
    *,
    data: Path,
    dataset_manifest: Path,
    case_ids: Sequence[str],
    coverage: str,
    system_id: str,
    system_version: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    backend = validate_simplecadapi_certified_install()
    return {
        "schema": FUNCTIONAL_BATCH_PROGRESS_SCHEMA,
        "dataset_id": "functional-synthesis",
        "task_id": "functional-synthesis",
        "backend_id": "simplecadapi",
        "backend_version": backend["certification_version"],
        "backend_source_commit": backend["commit"],
        "evaluation_profile": "functional-interventions",
        "system_id": system_id,
        "system_version": system_version,
        "coverage": coverage,
        "case_ids": list(case_ids),
        "timeout_seconds": timeout_seconds,
        "benchmark_sha256": file_sha256(data / "benchmark.json"),
        "dataset_manifest_sha256": file_sha256(dataset_manifest),
        "compiler_catalog_sha256": build_functional_synthesis_catalog().sha256,
        "candidate_layout": "sources/<case-id>.py",
    }


def run_functional_batch(
    *,
    data_root: str | Path,
    source_directory: str | Path,
    output_directory: str | Path,
    system_id: str,
    system_version: str,
    timeout_seconds: float = 300.0,
    case_ids: Sequence[str] = (),
    resume: bool = False,
    run_process: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    scratch_directory: Path | None = None,
    report_case: Callable[[int, int, Mapping[str, Any]], None] | None = None,
    workers: int = 1,
    extend_timeout: bool = False,
) -> FunctionalBatchSummary:
    """Run every selected candidate and retain missing/failed cases in the denominator."""

    system_id = _identifier(system_id, name="system_id")
    system_version = _identifier(system_version, name="system_version")
    timeout = float(timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("timeout_seconds must be finite and positive")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("functional evaluation workers must be a positive integer")
    data = Path(data_root).expanduser().resolve(strict=True)
    sources = Path(source_directory).expanduser().resolve(strict=True)
    if not sources.is_dir():
        raise ValueError("source_directory must be a directory")
    target = Path(output_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"functional batch output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.running")
    dataset_manifest, all_case_ids, _difficulties = _dataset_cases(data)
    selected = _selected_cases(all_case_ids, tuple(case_ids))
    coverage = "full" if selected == all_case_ids else "subset"
    progress = _run_progress(
        data=data,
        dataset_manifest=dataset_manifest,
        case_ids=selected,
        coverage=coverage,
        system_id=system_id,
        system_version=system_version,
        timeout_seconds=timeout,
    )
    progress_path = staging / "batch-progress.json"
    if staging.exists():
        if not resume:
            raise FileExistsError(
                f"unfinished functional batch exists; pass resume=True after inspection: {staging}"
            )
        previous = _read_json(progress_path, label="functional batch progress")
        if previous != progress:
            prior_timeout = previous.get("timeout_seconds")
            if (
                not extend_timeout
                or isinstance(prior_timeout, bool)
                or not isinstance(prior_timeout, (int, float))
                or not 0 < prior_timeout < timeout
                or {**previous, "timeout_seconds": timeout} != progress
            ):
                raise ValueError(
                    "resumed functional batch configuration differs from progress record"
                )
            # Update the resource cap without rewriting any completed case receipts.
            update = staging / f".batch-progress-{uuid4().hex}.tmp"
            _write_json(update, progress)
            update.replace(progress_path)
    else:
        staging.mkdir()
        _write_json(progress_path, progress)

    def evaluate(case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        case_output = staging / "cases" / case_id
        if case_output.exists():
            validated = validate_functional_execution(case_output, data_root=data)
            if validated["case_id"] != case_id:
                raise ValueError("resumed functional case has a different identity")
        else:
            run_functional_case(
                data_root=data,
                case_id=case_id,
                candidate_file=sources / f"{case_id}.py",
                output_directory=case_output,
                timeout_seconds=timeout,
                run_process=run_process,
                scratch_directory=scratch_directory,
            )
        receipt = _read_json(case_output / "receipt.json", label=f"functional execution {case_id}")
        source = sources / f"{case_id}.py"
        current_source = (
            file_sha256(source) if source.is_file() and not source.is_symlink() else None
        )
        if receipt["candidate_sha256"] != current_source:
            raise ValueError(f"functional candidate differs from its saved execution: {case_id}")
        failure = receipt.get("failure")
        row = {
            "case_id": case_id,
            "case_relative_path": f"cases/{case_id}",
            "status": receipt["status"],
            "passed": receipt["passed"],
            "receipt_sha256": receipt["sha256"],
            "candidate_sha256": receipt["candidate_sha256"],
            "failure_code": failure.get("code") if isinstance(failure, Mapping) else None,
            "failure_owner": failure.get("owner") if isinstance(failure, Mapping) else None,
        }
        return row, receipt

    measured: dict[str, dict[str, Any]] = {}

    def record(evaluation: tuple[dict[str, Any], dict[str, Any]]) -> None:
        row, receipt = evaluation
        case_id = row["case_id"]
        measured[case_id] = row
        if report_case is not None:
            report_case(len(measured), len(selected), receipt)

    if workers == 1:
        for case_id in selected:
            record(evaluate(case_id))
    else:
        pending_ids = iter(selected)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(evaluate, case_id) for case_id in islice(pending_ids, workers)}
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                # Observe every error before dispatching the next cases, so an
                # infrastructure failure cannot queue the rest of the batch.
                for future in done:
                    record(future.result())
                for _ in done:
                    case_id = next(pending_ids, None)
                    if case_id is not None:
                        pending.add(pool.submit(evaluate, case_id))
    rows = [measured[case_id] for case_id in selected]
    passed_count = sum(bool(row["passed"]) for row in rows)
    receipt = _with_hash(
        {
            **progress,
            "schema": FUNCTIONAL_BATCH_SCHEMA,
            "case_count": len(rows),
            "passed_case_count": passed_count,
            "failed_case_count": len(rows) - passed_count,
            "cases": rows,
        }
    )
    progress_path.unlink()
    _write_json(staging / "batch.json", receipt)
    staging.replace(target)
    return FunctionalBatchSummary(
        coverage=coverage,
        case_count=len(rows),
        passed_case_count=passed_count,
        failed_case_count=len(rows) - passed_count,
        output_directory=str(target),
        receipt_sha256=str(receipt["sha256"]),
    )


def validate_functional_batch(
    output_directory: str | Path,
    *,
    data_root: str | Path,
) -> dict[str, Any]:
    root = Path(output_directory).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    receipt = _read_json(root / "batch.json", label="functional batch receipt")
    if receipt.get("schema") != FUNCTIONAL_BATCH_SCHEMA:
        raise ValueError("unsupported functional batch receipt schema")
    _verify_hash(receipt, label="functional batch receipt")
    _identifier(str(receipt.get("system_id", "")), name="system_id")
    _identifier(str(receipt.get("system_version", "")), name="system_version")
    dataset_manifest, all_case_ids, _difficulties = _dataset_cases(data)
    case_ids = receipt.get("case_ids")
    if not isinstance(case_ids, list):
        raise ValueError("functional batch case selection is invalid")
    selected = _selected_cases(all_case_ids, [str(value) for value in case_ids])
    coverage = "full" if selected == all_case_ids else "subset"
    backend = validate_simplecadapi_certified_install()
    expected_header = {
        "dataset_id": "functional-synthesis",
        "task_id": "functional-synthesis",
        "backend_id": "simplecadapi",
        "backend_version": backend["certification_version"],
        "backend_source_commit": backend["commit"],
        "evaluation_profile": "functional-interventions",
        "coverage": coverage,
        "case_ids": selected,
        "benchmark_sha256": file_sha256(data / "benchmark.json"),
        "dataset_manifest_sha256": file_sha256(dataset_manifest),
        "compiler_catalog_sha256": build_functional_synthesis_catalog().sha256,
        "candidate_layout": "sources/<case-id>.py",
    }
    if any(receipt.get(key) != value for key, value in expected_header.items()):
        raise ValueError("functional batch is bound to different release/configuration data")
    timeout = receipt.get("timeout_seconds")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("functional batch timeout is invalid")
    rows = receipt.get("cases")
    if not isinstance(rows, list) or receipt.get("case_count") != len(rows):
        raise ValueError("functional batch case count is invalid")
    if [row.get("case_id") for row in rows if isinstance(row, Mapping)] != selected:
        raise ValueError("functional batch case order is invalid")
    case_root = root / "cases"
    if {path.name for path in case_root.iterdir() if path.is_dir()} != set(selected):
        raise ValueError("functional batch case directories do not match its receipt")
    passed_count = 0
    expected_row_fields = {
        "case_id",
        "case_relative_path",
        "status",
        "passed",
        "receipt_sha256",
        "candidate_sha256",
        "failure_code",
        "failure_owner",
    }
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != expected_row_fields:
            raise ValueError("functional batch case row is invalid")
        case_id = str(row["case_id"])
        execution = case_root / case_id
        validated = validate_functional_execution(execution, data_root=data)
        case_receipt = _read_json(
            execution / "receipt.json", label=f"functional execution {case_id}"
        )
        failure = case_receipt.get("failure")
        expected = {
            "case_relative_path": f"cases/{case_id}",
            "status": case_receipt["status"],
            "passed": case_receipt["passed"],
            "receipt_sha256": case_receipt["sha256"],
            "candidate_sha256": case_receipt["candidate_sha256"],
            "failure_code": failure.get("code") if isinstance(failure, Mapping) else None,
            "failure_owner": failure.get("owner") if isinstance(failure, Mapping) else None,
        }
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError("functional batch case receipt binding mismatch")
        if validated["case_id"] != case_id:
            raise ValueError("functional batch mixes case identities")
        passed_count += bool(case_receipt["passed"])
    if (
        receipt.get("passed_case_count") != passed_count
        or receipt.get("failed_case_count") != len(rows) - passed_count
    ):
        raise ValueError("functional batch pass/fail counts are invalid")
    if {path.name for path in root.iterdir()} != {"batch.json", "cases"}:
        raise ValueError("functional batch contains an unexpected top-level entry")
    return {
        "valid": True,
        "coverage": coverage,
        "case_count": len(rows),
        "passed_case_count": passed_count,
        "failed_case_count": len(rows) - passed_count,
        "receipt_sha256": receipt["sha256"],
    }


def _csv_bytes(header: list[str], rows: list[list[Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _confidence_interval(values: list[float]) -> dict[str, float]:
    mean = sum(values) / len(values)
    if len(values) == 1:
        return {"confidence": 0.95, "lower": mean, "upper": mean}
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    margin = 1.96 * math.sqrt(variance / len(values))
    return {
        "confidence": 0.95,
        "lower": max(0.0, mean - margin),
        "upper": min(1.0, mean + margin),
    }


def _aggregate(
    scores: list[Mapping[str, Any]], *, difficulties: Mapping[str, str]
) -> dict[str, Any]:
    measured = [score for score in scores if score["functional_quality"] is not None]
    qualities = [float(score["functional_quality"]) for score in measured]
    successes = [bool(score["functional_success"]) for score in scores]
    dimension_names = (
        "contract_check_pass_rate",
        "public_scenario_pass_rate",
        "hidden_scenario_pass_rate",
        "trajectory_pass_rate",
    )
    dimension_means = {
        name: (sum(float(score[name]) for score in measured) / len(measured) if measured else None)
        for name in dimension_names
    }
    layers: defaultdict[str, list[float]] = defaultdict(list)
    difficulty_quality: defaultdict[str, list[float]] = defaultdict(list)
    difficulty_success: defaultdict[str, list[bool]] = defaultdict(list)
    failure_codes: Counter[str] = Counter()
    for score in scores:
        for name, value in score["layer_pass_rates"].items():
            layers[str(name)].append(float(value))
        difficulty = difficulties[str(score["case_id"])]
        if score["functional_quality"] is not None:
            difficulty_quality[difficulty].append(float(score["functional_quality"]))
        difficulty_success[difficulty].append(bool(score["functional_success"]))
        failure = score.get("failure")
        if isinstance(failure, Mapping) and isinstance(failure.get("code"), str):
            failure_codes[str(failure["code"])] += 1
    difficulty = {
        name: {
            "case_count": len(difficulty_success[name]),
            "quality_case_count": len(difficulty_quality[name]),
            "mean_functional_quality": (
                sum(difficulty_quality[name]) / len(difficulty_quality[name])
                if difficulty_quality[name]
                else None
            ),
            "functional_success_rate": (
                sum(difficulty_success[name]) / len(difficulty_success[name])
            ),
        }
        for name in sorted(difficulty_success)
    }
    return {
        "mean_functional_quality": sum(qualities) / len(qualities) if qualities else None,
        "quality_case_count": len(qualities),
        "functional_quality_confidence_interval": _confidence_interval(qualities)
        if qualities
        else None,
        "functional_success_rate": sum(successes) / len(successes),
        "functional_success_count": sum(successes),
        "dimension_means": dimension_means,
        "layer_means": {name: sum(values) / len(values) for name, values in sorted(layers.items())},
        "layer_case_counts": {name: len(values) for name, values in sorted(layers.items())},
        "difficulty": difficulty,
        "difficulty_macro_functional_quality": (
            sum(sum(values) / len(values) for values in difficulty_quality.values() if values)
            / sum(bool(values) for values in difficulty_quality.values())
            if qualities
            else None
        ),
        "failure_code_counts": dict(sorted(failure_codes.items())),
    }


def _failure_record(case_id: str, error: Exception) -> dict[str, Any]:
    return _with_hash(
        {
            "schema": "mate-cad-functional-scoring-failure-1.0",
            "case_id": case_id,
            "code": "scoring-timeout" if isinstance(error, TimeoutError) else "scoring-crash",
            "owner": "infrastructure",
            "message": f"{type(error).__name__}: {error}"[-4000:],
        }
    )


def _table_payloads(
    body: Mapping[str, Any], scores: Sequence[Mapping[str, Any]]
) -> dict[str, bytes]:
    by_case = {str(score["case_id"]): score for score in scores}
    case_rows: list[list[Any]] = []
    for row in body["cases"]:
        score = by_case.get(str(row["case_id"]))
        case_rows.append(
            [
                row["case_id"],
                row["status"],
                "" if score is None else score["functional_quality"],
                "" if score is None else int(bool(score["functional_success"])),
                "" if score is None else score["contract_check_pass_rate"],
                "" if score is None else score["public_scenario_pass_rate"],
                "" if score is None else score["hidden_scenario_pass_rate"],
                "" if score is None else score["trajectory_pass_rate"],
                row["failure_code"] or "",
                row["score_sha256"] or "",
            ]
        )
    aggregate = body["aggregate"]
    interval = aggregate["functional_quality_confidence_interval"] if aggregate else None
    summary_row = [
        body["system_id"],
        body["system_version"],
        body["coverage"],
        body["case_count"],
        body["scored_case_count"],
        body["scoring_failure_count"],
        int(bool(body["official_score_valid"])),
        int(bool(body["leaderboard_eligible"])),
        "" if aggregate is None else aggregate["quality_case_count"],
        "" if aggregate is None else aggregate["mean_functional_quality"],
        "" if interval is None else interval["lower"],
        "" if interval is None else interval["upper"],
        "" if aggregate is None else aggregate["functional_success_rate"],
        "" if aggregate is None else aggregate["difficulty_macro_functional_quality"],
    ]
    return {
        "case-results.csv": _csv_bytes(
            [
                "case_id",
                "status",
                "functional_quality",
                "functional_success",
                "contract_check_pass_rate",
                "public_scenario_pass_rate",
                "hidden_scenario_pass_rate",
                "trajectory_pass_rate",
                "failure_code",
                "score_sha256",
            ],
            case_rows,
        ),
        "summary.csv": _csv_bytes(
            [
                "system_id",
                "system_version",
                "coverage",
                "case_count",
                "scored_case_count",
                "scoring_failure_count",
                "official_score_valid",
                "leaderboard_eligible",
                "quality_case_count",
                "mean_functional_quality",
                "functional_quality_ci95_lower",
                "functional_quality_ci95_upper",
                "functional_success_rate",
                "difficulty_macro_functional_quality",
            ],
            [summary_row],
        ),
    }


def score_functional_batch(
    execution_batch: str | Path,
    output_directory: str | Path,
    *,
    data_root: str | Path,
    resume: bool = False,
) -> FunctionalBatchScoreSummary:
    """Score execution receipts; unavailable numerical quality is not a measured zero."""

    run_root = Path(execution_batch).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    validated = validate_functional_batch(run_root, data_root=data)
    run = _read_json(run_root / "batch.json", label="functional batch receipt")
    target = Path(output_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"functional batch score already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.scoring")
    progress = {
        "schema": FUNCTIONAL_BATCH_SCORE_PROGRESS_SCHEMA,
        "execution_batch_sha256": run["sha256"],
        "dataset_id": "functional-synthesis",
        "task_id": "functional-synthesis",
        "backend_id": "simplecadapi",
        "evaluation_profile": "functional-interventions",
        "functional_quality_metric": FUNCTIONAL_QUALITY_METRIC,
        "system_id": run["system_id"],
        "system_version": run["system_version"],
        "coverage": validated["coverage"],
        "case_ids": list(run["case_ids"]),
    }
    progress_path = staging / "score-progress.json"
    if staging.exists():
        if not resume:
            raise FileExistsError(
                "unfinished functional batch score exists; pass resume=True after inspection: "
                f"{staging}"
            )
        if _read_json(progress_path, label="functional score progress") != progress:
            raise ValueError(
                "resumed functional batch-score configuration differs from progress record"
            )
    else:
        staging.mkdir()
        _write_json(progress_path, progress)

    _manifest, _all_case_ids, all_difficulties = _dataset_cases(data)
    rows: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    difficulties: dict[str, str] = {}
    for raw_case_id in run["case_ids"]:
        case_id = str(raw_case_id)
        execution = run_root / "cases" / case_id
        score_dir = staging / "scores" / case_id
        failure_path = staging / "scoring-failures" / f"{case_id}.json"
        try:
            if score_dir.exists():
                validate_functional_score(score_dir, execution_directory=execution, data_root=data)
            elif failure_path.exists():
                failure = _read_json(failure_path, label="functional scoring failure")
                _verify_hash(failure, label="functional scoring failure")
                rows.append(
                    {
                        "case_id": case_id,
                        "status": "infrastructure-failure",
                        "score_relative_path": None,
                        "score_sha256": None,
                        "failure_relative_path": f"scoring-failures/{case_id}.json",
                        "failure_sha256": failure["sha256"],
                        "failure_code": failure["code"],
                    }
                )
                continue
            else:
                score_functional_execution(execution, score_dir, data_root=data)
            score = _read_json(score_dir / "score.json", label=f"functional score {case_id}")
            rows.append(
                {
                    "case_id": case_id,
                    "status": "scored",
                    "score_relative_path": f"scores/{case_id}",
                    "score_sha256": score["sha256"],
                    "failure_relative_path": None,
                    "failure_sha256": None,
                    "failure_code": (
                        score["failure"].get("code")
                        if isinstance(score.get("failure"), Mapping)
                        else None
                    ),
                }
            )
            scores.append(score)
            difficulties[case_id] = all_difficulties[case_id]
        except (TimeoutError, RuntimeError) as error:
            if score_dir.exists():
                shutil.rmtree(score_dir)
            failure = _failure_record(case_id, error)
            _write_json(failure_path, failure)
            rows.append(
                {
                    "case_id": case_id,
                    "status": "infrastructure-failure",
                    "score_relative_path": None,
                    "score_sha256": None,
                    "failure_relative_path": f"scoring-failures/{case_id}.json",
                    "failure_sha256": failure["sha256"],
                    "failure_code": failure["code"],
                }
            )
    failure_count = sum(row["status"] != "scored" for row in rows)
    official_valid = failure_count == 0 and len(scores) == len(rows)
    aggregate = _aggregate(scores, difficulties=difficulties) if official_valid else None
    body = {
        **progress,
        "schema": FUNCTIONAL_BATCH_SCORE_SCHEMA,
        "case_count": len(rows),
        "scored_case_count": len(scores),
        "scoring_failure_count": failure_count,
        "official_score_valid": official_valid,
        "leaderboard_eligible": official_valid and validated["coverage"] == "full",
        "cases": rows,
        "aggregate": aggregate,
    }
    tables = _table_payloads(body, scores)
    body["tables"] = {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in sorted(tables.items())
    }
    result = _with_hash(body)
    progress_path.unlink()
    for name, raw in tables.items():
        (staging / name).write_bytes(raw)
    _write_json(staging / "batch-score.json", result)
    staging.replace(target)
    return FunctionalBatchScoreSummary(
        coverage=str(validated["coverage"]),
        case_count=len(rows),
        scored_case_count=len(scores),
        scoring_failure_count=failure_count,
        official_score_valid=official_valid,
        mean_functional_quality=(
            float(aggregate["mean_functional_quality"]) if aggregate is not None else None
        ),
        functional_success_rate=(
            float(aggregate["functional_success_rate"]) if aggregate is not None else None
        ),
        output_directory=str(target),
        score_sha256=str(result["sha256"]),
    )


def validate_functional_batch_score(
    score_directory: str | Path,
    *,
    execution_batch: str | Path,
    data_root: str | Path,
) -> dict[str, Any]:
    root = Path(score_directory).expanduser().resolve(strict=True)
    run_root = Path(execution_batch).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    run_validated = validate_functional_batch(run_root, data_root=data)
    run = _read_json(run_root / "batch.json", label="functional batch receipt")
    score = _read_json(root / "batch-score.json", label="functional batch score")
    if score.get("schema") != FUNCTIONAL_BATCH_SCORE_SCHEMA:
        raise ValueError("unsupported functional batch score schema")
    _verify_hash(score, label="functional batch score")
    expected_header = {
        "execution_batch_sha256": run["sha256"],
        "dataset_id": "functional-synthesis",
        "task_id": "functional-synthesis",
        "backend_id": "simplecadapi",
        "evaluation_profile": "functional-interventions",
        "functional_quality_metric": FUNCTIONAL_QUALITY_METRIC,
        "system_id": run["system_id"],
        "system_version": run["system_version"],
        "coverage": run_validated["coverage"],
        "case_ids": run["case_ids"],
    }
    if any(score.get(key) != value for key, value in expected_header.items()):
        raise ValueError("functional batch score header binding mismatch")
    rows = score.get("cases")
    if not isinstance(rows, list) or score.get("case_count") != len(rows):
        raise ValueError("functional batch score case count is invalid")
    _manifest, _all_case_ids, all_difficulties = _dataset_cases(data)
    scores: list[dict[str, Any]] = []
    difficulties: dict[str, str] = {}
    expected_score_dirs: set[str] = set()
    expected_failure_files: set[str] = set()
    expected_score_row_fields = {
        "case_id",
        "status",
        "score_relative_path",
        "score_sha256",
        "failure_relative_path",
        "failure_sha256",
        "failure_code",
    }
    for row, raw_case_id in zip(rows, run["case_ids"], strict=True):
        case_id = str(raw_case_id)
        if (
            not isinstance(row, Mapping)
            or set(row) != expected_score_row_fields
            or row.get("case_id") != case_id
        ):
            raise ValueError("functional batch score case order is invalid")
        if row.get("status") == "scored":
            case_score_dir = root / "scores" / case_id
            validated = validate_functional_score(
                case_score_dir,
                execution_directory=run_root / "cases" / case_id,
                data_root=data,
            )
            payload = _read_json(case_score_dir / "score.json", label=f"functional score {case_id}")
            failure = payload.get("failure")
            expected_failure_code = failure.get("code") if isinstance(failure, Mapping) else None
            if (
                row.get("score_sha256") != validated["score_sha256"]
                or row.get("score_relative_path") != f"scores/{case_id}"
                or row.get("failure_relative_path") is not None
                or row.get("failure_sha256") is not None
                or row.get("failure_code") != expected_failure_code
            ):
                raise ValueError("functional batch case-score binding mismatch")
            scores.append(payload)
            difficulties[case_id] = all_difficulties[case_id]
            expected_score_dirs.add(case_id)
        elif row.get("status") == "infrastructure-failure":
            failure_path = root / "scoring-failures" / f"{case_id}.json"
            failure = _read_json(failure_path, label="functional scoring failure")
            _verify_hash(failure, label="functional scoring failure")
            if (
                row.get("score_relative_path") is not None
                or row.get("score_sha256") is not None
                or row.get("failure_relative_path") != f"scoring-failures/{case_id}.json"
                or row.get("failure_sha256") != failure["sha256"]
                or row.get("failure_code") != failure["code"]
            ):
                raise ValueError("functional scoring-failure binding mismatch")
            expected_failure_files.add(f"{case_id}.json")
        else:
            raise ValueError("functional batch score contains an unknown case status")
    failure_count = len(rows) - len(scores)
    official_valid = failure_count == 0
    expected_aggregate = _aggregate(scores, difficulties=difficulties) if official_valid else None
    body_without_tables = {
        key: value for key, value in score.items() if key not in {"sha256", "tables"}
    }
    expected_tables = _table_payloads(body_without_tables, scores)
    table_records = score.get("tables")
    if not isinstance(table_records, Mapping) or set(table_records) != set(expected_tables):
        raise ValueError("functional batch score table index is invalid")
    for name, raw in expected_tables.items():
        record = table_records[name]
        path = root / name
        if (
            not isinstance(record, Mapping)
            or record.get("bytes") != len(raw)
            or record.get("sha256") != hashlib.sha256(raw).hexdigest()
            or path.read_bytes() != raw
        ):
            raise ValueError(f"functional batch score table differs from bound results: {name}")
    if (
        score.get("scored_case_count") != len(scores)
        or score.get("scoring_failure_count") != failure_count
        or score.get("official_score_valid") is not official_valid
        or score.get("leaderboard_eligible")
        is not (official_valid and run_validated["coverage"] == "full")
        or score.get("aggregate") != expected_aggregate
    ):
        raise ValueError("functional batch aggregate differs from bound case scores")
    expected_root_entries = {"batch-score.json", *expected_tables}
    if expected_score_dirs:
        expected_root_entries.add("scores")
    if expected_failure_files:
        expected_root_entries.add("scoring-failures")
    if {path.name for path in root.iterdir()} != expected_root_entries:
        raise ValueError("functional batch score contains unexpected top-level entries")
    if (
        expected_score_dirs
        and {path.name for path in (root / "scores").iterdir() if path.is_dir()}
        != expected_score_dirs
    ):
        raise ValueError("functional score directories do not match the batch receipt")
    if (
        expected_failure_files
        and {path.name for path in (root / "scoring-failures").iterdir() if path.is_file()}
        != expected_failure_files
    ):
        raise ValueError("functional scoring-failure files do not match the batch receipt")
    return {
        "valid": True,
        "coverage": run_validated["coverage"],
        "case_count": len(rows),
        "official_score_valid": official_valid,
        "leaderboard_eligible": score["leaderboard_eligible"],
        "aggregate": score["aggregate"],
        "score_sha256": score["sha256"],
    }


def batch_summary_dict(summary: FunctionalBatchSummary) -> dict[str, Any]:
    return asdict(summary)


def batch_score_summary_dict(summary: FunctionalBatchScoreSummary) -> dict[str, Any]:
    return asdict(summary)


__all__ = [
    "FUNCTIONAL_BATCH_PROGRESS_SCHEMA",
    "FUNCTIONAL_BATCH_SCHEMA",
    "FUNCTIONAL_BATCH_SCORE_PROGRESS_SCHEMA",
    "FUNCTIONAL_BATCH_SCORE_SCHEMA",
    "FunctionalBatchScoreSummary",
    "FunctionalBatchSummary",
    "batch_score_summary_dict",
    "batch_summary_dict",
    "run_functional_batch",
    "score_functional_batch",
    "validate_functional_batch",
    "validate_functional_batch_score",
]
