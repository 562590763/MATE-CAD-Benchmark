"""Resumable public batch scoring with valid-output SUC and conditional quality."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .full_assembly_evaluation import assembly_generation_succeeded
from .geometry_registration import GEOMETRY_METRIC_VERSION
from .published_data import load_published_case
from .release_batch import validate_public_batch
from .release_scoring import (
    refresh_public_case_quality,
    score_published_case,
    validate_public_case_score,
)

PUBLIC_BATCH_SCORE_SCHEMA = "mate-cad-public-batch-score-1.1"
PUBLIC_BATCH_SCORE_PROGRESS_SCHEMA = "mate-cad-public-batch-score-progress-1.0"


@dataclass(frozen=True)
class PublicBatchScoreSummary:
    dataset_id: str
    task_id: str
    backend_id: str
    evaluation_profile: str
    coverage: str
    case_count: int
    scored_case_count: int
    scoring_failure_count: int
    official_score_valid: bool
    suc: float | None
    mean_aqs: float | None
    asr: float | None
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


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any], *, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if replace else "x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _csv_bytes(header: list[str], rows: list[list[Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _table_payloads(
    body: Mapping[str, Any], score_payloads: list[Mapping[str, Any]]
) -> dict[str, bytes]:
    by_case = {str(row["case_id"]): row for row in score_payloads}
    case_rows: list[list[Any]] = []
    for row in body["cases"]:
        score = by_case.get(str(row["case_id"]))
        suc_pass = assembly_generation_succeeded(score) if score is not None else None
        case_rows.append(
            [
                row["case_id"],
                row["status"],
                "" if suc_pass is None else int(suc_pass),
                score["aqs"] if suc_pass else "",
                "" if score is None else int(bool(score["asr_pass"])),
                row["failure_code"] or "",
                row["score_sha256"] or "",
            ]
        )
    aggregate = body["aggregate"]
    summary_row = [
        body["system_id"],
        body["system_version"],
        body["dataset_id"],
        body["task_id"],
        body["backend_id"],
        body["evaluation_profile"],
        body["coverage"],
        body["case_count"],
        body["scored_case_count"],
        body["scoring_failure_count"],
        int(bool(body["official_score_valid"])),
        int(bool(body["leaderboard_eligible"])),
        "" if aggregate is None else aggregate["suc"],
        "" if aggregate is None else aggregate["successful_case_count"],
        "" if aggregate is None else aggregate["mean_aqs"],
        ""
        if aggregate is None or aggregate["aqs_confidence_interval"] is None
        else aggregate["aqs_confidence_interval"]["lower"],
        ""
        if aggregate is None or aggregate["aqs_confidence_interval"] is None
        else aggregate["aqs_confidence_interval"]["upper"],
        "" if aggregate is None else aggregate["asr"],
        "" if aggregate is None else aggregate["difficulty_macro_aqs"],
    ]
    return {
        "case-results.csv": _csv_bytes(
            ["case_id", "status", "suc_pass", "aqs", "asr_pass", "failure_code", "score_sha256"],
            case_rows,
        ),
        "summary.csv": _csv_bytes(
            [
                "system_id",
                "system_version",
                "dataset_id",
                "task_id",
                "backend_id",
                "evaluation_profile",
                "coverage",
                "case_count",
                "scored_case_count",
                "scoring_failure_count",
                "official_score_valid",
                "leaderboard_eligible",
                "suc",
                "successful_case_count",
                "mean_aqs",
                "aqs_ci95_lower",
                "aqs_ci95_upper",
                "asr",
                "difficulty_macro_aqs",
            ],
            [summary_row],
        ),
    }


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
    score_rows: list[dict[str, Any]],
    *,
    difficulties: Mapping[str, str],
) -> dict[str, Any]:
    if not score_rows:
        raise ValueError("at least one case score is required")
    valid_rows = [row for row in score_rows if assembly_generation_succeeded(row)]
    values = [float(row["aqs"]) for row in valid_rows]
    passes = [bool(row["asr_pass"]) for row in score_rows]
    dimensions: defaultdict[str, list[float]] = defaultdict(list)
    failure_codes: Counter[str] = Counter()
    difficulty_values: defaultdict[str, list[float]] = defaultdict(list)
    difficulty_passes: defaultdict[str, list[bool]] = defaultdict(list)
    difficulty_counts: Counter[str] = Counter()
    for row in score_rows:
        difficulty = difficulties[str(row["case_id"])]
        difficulty_counts[difficulty] += 1
        difficulty_passes[difficulty].append(bool(row["asr_pass"]))
        failure = row["case_score"].get("failure_code")
        if failure is not None:
            failure_codes[str(failure)] += 1
    for row in valid_rows:
        case_score = row["case_score"]
        raw_dimensions = case_score.get("quality_dimensions")
        if isinstance(raw_dimensions, Mapping):
            for name, value in raw_dimensions.items():
                if value is not None:
                    dimensions[str(name)].append(float(value))
        difficulty = difficulties[str(row["case_id"])]
        difficulty_values[difficulty].append(float(row["aqs"]))
    difficulty = {
        name: {
            "case_count": difficulty_counts[name],
            "successful_case_count": len(difficulty_values[name]),
            "suc": len(difficulty_values[name]) / difficulty_counts[name],
            "mean_aqs": (
                sum(difficulty_values[name]) / len(difficulty_values[name])
                if difficulty_values[name]
                else None
            ),
            "asr": sum(difficulty_passes[name]) / len(difficulty_passes[name]),
        }
        for name in sorted(difficulty_counts)
    }
    band_means = [row["mean_aqs"] for row in difficulty.values() if row["mean_aqs"] is not None]
    return {
        "successful_case_count": len(valid_rows),
        "suc": len(valid_rows) / len(score_rows),
        "mean_aqs": sum(values) / len(values) if values else None,
        "aqs_confidence_interval": _confidence_interval(values) if values else None,
        "asr": sum(passes) / len(passes),
        "asr_pass_count": sum(passes),
        "dimension_means": {
            name: sum(items) / len(items) for name, items in sorted(dimensions.items())
        },
        "difficulty": difficulty,
        "difficulty_macro_aqs": sum(band_means) / len(band_means) if band_means else None,
        "failure_code_counts": dict(sorted(failure_codes.items())),
    }


def _failure_record(case_id: str, error: Exception) -> dict[str, Any]:
    if isinstance(error, TimeoutError):
        code = "scoring-timeout"
    else:
        code = "scoring-crash"
    body: dict[str, Any] = {
        "schema": "mate-cad-public-scoring-failure-1.0",
        "case_id": case_id,
        "code": code,
        "owner": "infrastructure",
        "message": f"{type(error).__name__}: {error}"[-4000:],
    }
    return _with_hash(body)


def score_published_batch(
    execution_batch: str | Path,
    output_directory: str | Path,
    *,
    data_root: str | Path,
    max_surface_samples: int = 600,
    case_timeout_seconds: float = 900.0,
    resume: bool = False,
) -> PublicBatchScoreSummary:
    """Score every case; candidate failures are zero, scorer failures invalidate the table."""

    if (
        isinstance(max_surface_samples, bool)
        or not isinstance(max_surface_samples, int)
        or max_surface_samples < 16
    ):
        raise ValueError("max_surface_samples must be an integer of at least 16")
    timeout = float(case_timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("case_timeout_seconds must be finite and positive")
    run_root = Path(execution_batch).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    validated_batch = validate_public_batch(run_root, data_root=data)
    run_batch = _read_json(run_root / "batch.json")
    target = Path(output_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"public batch score already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.scoring")
    progress = {
        "schema": PUBLIC_BATCH_SCORE_PROGRESS_SCHEMA,
        "execution_batch_sha256": run_batch["sha256"],
        "dataset_id": validated_batch["dataset_id"],
        "task_id": validated_batch["task_id"],
        "backend_id": validated_batch["backend_id"],
        "evaluation_profile": validated_batch["evaluation_profile"],
        "coverage": validated_batch["coverage"],
        "case_ids": list(run_batch["case_ids"]),
        "max_surface_samples": max_surface_samples,
        "geometry_metric_version": GEOMETRY_METRIC_VERSION,
        "case_timeout_seconds": timeout,
    }
    progress_path = staging / "score-progress.json"
    if staging.exists():
        if not resume:
            raise FileExistsError(
                f"unfinished batch score exists; pass resume=True after inspection: {staging}"
            )
        if _read_json(progress_path) != progress:
            raise ValueError("resumed batch-score configuration differs from progress record")
    else:
        staging.mkdir()
        _write_json(progress_path, progress)
    rows: list[dict[str, Any]] = []
    score_payloads: list[dict[str, Any]] = []
    difficulties: dict[str, str] = {}
    for case_id in run_batch["case_ids"]:
        case_id = str(case_id)
        run_case = run_root / "cases" / case_id
        score_case = staging / "scores" / case_id
        failure_path = staging / "scoring-failures" / f"{case_id}.json"
        try:
            if score_case.exists():
                refresh_public_case_quality(
                    score_case,
                    execution_directory=run_case,
                    data_root=data,
                    max_surface_samples=max_surface_samples,
                )
            elif failure_path.exists():
                failure = _read_json(failure_path)
                _verify_hash(failure, label="public scoring failure")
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
                score_published_case(
                    run_case,
                    score_case,
                    data_root=data,
                    max_surface_samples=max_surface_samples,
                    timeout_seconds=timeout,
                )
            score = _read_json(score_case / "score.json")
            rows.append(
                {
                    "case_id": case_id,
                    "status": "scored",
                    "score_relative_path": f"scores/{case_id}",
                    "score_sha256": score["sha256"],
                    "failure_relative_path": None,
                    "failure_sha256": None,
                    "failure_code": None,
                }
            )
            score_payloads.append(score)
            _case_dir, case = load_published_case(
                data,
                dataset_id=str(validated_batch["dataset_id"]),
                case_id=case_id,
            )
            difficulties[case_id] = str(case["difficulty"])
        except (TimeoutError, RuntimeError) as error:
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
    failures = sum(row["status"] != "scored" for row in rows)
    official_valid = failures == 0 and len(score_payloads) == len(rows)
    aggregate = _aggregate(score_payloads, difficulties=difficulties) if official_valid else None
    body = {
        **progress,
        "schema": PUBLIC_BATCH_SCORE_SCHEMA,
        "system_id": run_batch["system_id"],
        "system_version": run_batch["system_version"],
        "case_count": len(rows),
        "scored_case_count": len(score_payloads),
        "scoring_failure_count": failures,
        "official_score_valid": official_valid,
        "leaderboard_eligible": official_valid and validated_batch["coverage"] == "full",
        "cases": rows,
        "aggregate": aggregate,
    }
    table_payloads = _table_payloads(body, score_payloads)
    body["tables"] = {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in sorted(table_payloads.items())
    }
    result = _with_hash(body)
    progress_path.unlink()
    for name, raw in table_payloads.items():
        (staging / name).write_bytes(raw)
    _write_json(staging / "batch-score.json", result)
    staging.replace(target)
    return PublicBatchScoreSummary(
        dataset_id=str(validated_batch["dataset_id"]),
        task_id=str(validated_batch["task_id"]),
        backend_id=str(validated_batch["backend_id"]),
        evaluation_profile=str(validated_batch["evaluation_profile"]),
        coverage=str(validated_batch["coverage"]),
        case_count=len(rows),
        scored_case_count=len(score_payloads),
        scoring_failure_count=failures,
        official_score_valid=official_valid,
        suc=float(aggregate["suc"]) if aggregate is not None else None,
        mean_aqs=(aggregate["mean_aqs"] if aggregate is not None else None),
        asr=(float(aggregate["asr"]) if aggregate is not None else None),
        output_directory=str(target),
        score_sha256=str(result["sha256"]),
    )


def validate_public_batch_score(
    score_directory: str | Path,
    *,
    execution_batch: str | Path,
    data_root: str | Path,
    recompute_cases: bool = False,
) -> dict[str, Any]:
    root = Path(score_directory).expanduser().resolve(strict=True)
    run_root = Path(execution_batch).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    run = validate_public_batch(run_root, data_root=data)
    run_payload = _read_json(run_root / "batch.json")
    score = _read_json(root / "batch-score.json")
    if score.get("schema") != PUBLIC_BATCH_SCORE_SCHEMA:
        raise ValueError("unsupported public batch score schema")
    _verify_hash(score, label="public batch score")
    expected_header = {
        "execution_batch_sha256": run_payload["sha256"],
        "dataset_id": run["dataset_id"],
        "task_id": run["task_id"],
        "backend_id": run["backend_id"],
        "evaluation_profile": run["evaluation_profile"],
        "coverage": run["coverage"],
        "case_ids": run_payload["case_ids"],
        "system_id": run_payload["system_id"],
        "system_version": run_payload["system_version"],
        "geometry_metric_version": GEOMETRY_METRIC_VERSION,
    }
    if any(score.get(key) != value for key, value in expected_header.items()):
        raise ValueError("public batch score header binding mismatch")
    batch_samples = score.get("max_surface_samples")
    if isinstance(batch_samples, bool) or not isinstance(batch_samples, int) or batch_samples < 16:
        raise ValueError("public batch score has invalid max_surface_samples")
    rows = score.get("cases")
    if not isinstance(rows, list) or score.get("case_count") != len(rows):
        raise ValueError("public batch score case count is invalid")
    score_payloads = []
    difficulties = {}
    expected_score_dirs: set[str] = set()
    expected_failure_files: set[str] = set()
    for row, case_id in zip(rows, run_payload["case_ids"], strict=True):
        if not isinstance(row, Mapping) or row.get("case_id") != case_id:
            raise ValueError("public batch score case order is invalid")
        if row.get("status") == "scored":
            case_root = root / "scores" / str(case_id)
            validated = validate_public_case_score(
                case_root,
                execution_directory=run_root / "cases" / str(case_id),
                data_root=data,
                recompute=recompute_cases,
                max_surface_samples=batch_samples,
            )
            payload = _read_json(case_root / "score.json")
            if row.get("score_sha256") != validated["score_sha256"]:
                raise ValueError("public batch case-score hash binding mismatch")
            score_payloads.append(payload)
            expected_score_dirs.add(str(case_id))
            _case_dir, case = load_published_case(
                data,
                dataset_id=str(run["dataset_id"]),
                case_id=str(case_id),
            )
            difficulties[str(case_id)] = str(case["difficulty"])
        elif row.get("status") == "infrastructure-failure":
            failure_path = root / "scoring-failures" / f"{case_id}.json"
            failure = _read_json(failure_path)
            _verify_hash(failure, label="public scoring failure")
            if row.get("failure_sha256") != failure["sha256"]:
                raise ValueError("public scoring-failure hash binding mismatch")
            expected_failure_files.add(f"{case_id}.json")
        else:
            raise ValueError("public batch score contains an unknown case status")
    failure_count = len(rows) - len(score_payloads)
    official_valid = failure_count == 0
    expected_aggregate = (
        _aggregate(score_payloads, difficulties=difficulties) if official_valid else None
    )
    body_without_tables = {
        key: value for key, value in score.items() if key not in {"sha256", "tables"}
    }
    expected_tables = _table_payloads(body_without_tables, score_payloads)
    table_records = score.get("tables")
    if not isinstance(table_records, Mapping) or set(table_records) != set(expected_tables):
        raise ValueError("public batch score table index is invalid")
    for name, raw in expected_tables.items():
        record = table_records[name]
        path = root / name
        if (
            not isinstance(record, Mapping)
            or record.get("bytes") != len(raw)
            or record.get("sha256") != hashlib.sha256(raw).hexdigest()
            or path.read_bytes() != raw
        ):
            raise ValueError(f"public batch score table differs from bound results: {name}")
    if (
        score.get("scored_case_count") != len(score_payloads)
        or score.get("scoring_failure_count") != failure_count
        or score.get("official_score_valid") is not official_valid
        or score.get("leaderboard_eligible") is not (official_valid and run["coverage"] == "full")
        or score.get("aggregate") != expected_aggregate
    ):
        raise ValueError("public batch aggregate differs from bound case scores")
    actual_root_entries = {path.name for path in root.iterdir()}
    expected_root_entries = {"batch-score.json", *expected_tables}
    if expected_score_dirs:
        expected_root_entries.add("scores")
    if expected_failure_files:
        expected_root_entries.add("scoring-failures")
    if actual_root_entries != expected_root_entries:
        raise ValueError("public batch score contains unexpected top-level entries")
    if (
        expected_score_dirs
        and {path.name for path in (root / "scores").iterdir() if path.is_dir()}
        != expected_score_dirs
    ):
        raise ValueError("public batch score directories do not match its receipt")
    if (
        expected_failure_files
        and {path.name for path in (root / "scoring-failures").iterdir() if path.is_file()}
        != expected_failure_files
    ):
        raise ValueError("public scoring-failure files do not match its receipt")
    return {
        "valid": True,
        "cases_recomputed": recompute_cases,
        "dataset_id": run["dataset_id"],
        "task_id": run["task_id"],
        "backend_id": run["backend_id"],
        "evaluation_profile": run["evaluation_profile"],
        "coverage": run["coverage"],
        "case_count": len(rows),
        "official_score_valid": official_valid,
        "leaderboard_eligible": score["leaderboard_eligible"],
        "aggregate": score["aggregate"],
        "score_sha256": score["sha256"],
    }


def summary_dict(summary: PublicBatchScoreSummary) -> dict[str, Any]:
    return asdict(summary)


__all__ = [
    "PUBLIC_BATCH_SCORE_PROGRESS_SCHEMA",
    "PUBLIC_BATCH_SCORE_SCHEMA",
    "PublicBatchScoreSummary",
    "score_published_batch",
    "summary_dict",
    "validate_public_batch_score",
]
