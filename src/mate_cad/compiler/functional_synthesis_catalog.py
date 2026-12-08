"""Freeze the compiled functional-synthesis benchmark as one evaluation-only case set."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..contract_observability import require_contract_observability
from ..contracts import FunctionalContract
from .branch import compile_branched_mechanism, enumerate_branched_specs
from .cam import compile_cam_mechanism, enumerate_cam_specs
from .loop import compile_four_bar_mechanism, enumerate_four_bar_specs
from .multi_input import compile_multi_input_mechanism, enumerate_multi_input_specs
from .serial import compile_serial_mechanism, enumerate_serial_specs


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


@dataclass(frozen=True)
class FunctionalSynthesisCase:
    case_id: str
    topology: str
    relation_kinds: tuple[str, ...]
    tags: tuple[str, ...]
    contract: dict[str, Any]
    contract_sha256: str


@dataclass(frozen=True)
class FunctionalSynthesisCatalog:
    schema_version: str
    benchmark_id: str
    compiler_version: str
    model_calls_during_construction: int
    participation_model: str
    evaluation: dict[str, int]
    case_count: int
    cases: tuple[FunctionalSynthesisCase, ...]
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _CaseSource:
    topology: str
    relation_kinds: tuple[str, ...]
    contract: FunctionalContract
    depth: int


def _tags(source: _CaseSource) -> tuple[str, ...]:
    tags = {source.topology}
    if source.depth >= 3:
        tags.add("deep_composition")
    if "rack_pinion" in source.relation_kinds or source.topology == "nonlinear_profile":
        tags.add("rotation_translation")
    if source.topology == "serial" and source.depth >= 2:
        tags.add("composition")
    if source.topology == "branch":
        tags.update(("branching", "composition"))
    if source.topology == "multi_input_serial":
        tags.add("multi_input")
    if source.topology == "nonlinear_profile":
        tags.add("nonlinear")
    if source.topology == "closed_loop":
        tags.add("closed_loop")
    return tuple(sorted(tags))


def _case_sources() -> tuple[_CaseSource, ...]:
    sources: list[_CaseSource] = []
    for spec in enumerate_serial_specs(3):
        compiled = compile_serial_mechanism(spec)
        sources.append(_CaseSource("serial", spec.stage_kinds, compiled.contract, len(spec.stages)))
    for spec in enumerate_branched_specs((2, 3)):
        compiled = compile_branched_mechanism(spec)
        sources.append(
            _CaseSource("branch", spec.branch_kinds, compiled.contract, len(spec.branches))
        )
    for spec in enumerate_multi_input_specs((2, 3, 4)):
        compiled = compile_multi_input_mechanism(spec)
        sources.append(
            _CaseSource(
                "multi_input_serial",
                ("prismatic",) * spec.input_count,
                compiled.contract,
                spec.input_count,
            )
        )
    for spec in enumerate_cam_specs():
        compiled = compile_cam_mechanism(spec)
        sources.append(
            _CaseSource(
                "nonlinear_profile",
                ("cam",),
                compiled.contract,
                len(spec.knots) - 1,
            )
        )
    for spec in enumerate_four_bar_specs():
        compiled = compile_four_bar_mechanism(spec)
        sources.append(_CaseSource("closed_loop", ("revolute",) * 4, compiled.contract, 4))
    return tuple(sources)


def build_functional_synthesis_catalog() -> FunctionalSynthesisCatalog:
    """Compile and hash the evaluation catalog without executing or calling a model."""

    cases: list[FunctionalSynthesisCase] = []
    for source in _case_sources():
        contract_payload = json.loads(_canonical_bytes(source.contract.to_dict()))
        require_contract_observability(contract_payload, topology=source.topology)
        cases.append(
            FunctionalSynthesisCase(
                case_id=source.contract.case_id,
                topology=source.topology,
                relation_kinds=source.relation_kinds,
                tags=_tags(source),
                contract=contract_payload,
                contract_sha256=hashlib.sha256(_canonical_bytes(contract_payload)).hexdigest(),
            )
        )
    cases.sort(key=lambda case: case.case_id)
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("compiled functional-synthesis case ids are not unique")
    base = {
        "schema_version": "3.0",
        "benchmark_id": "mate-cad-functional-synthesis-compiled",
        "compiler_version": "mechanism-grammar-functional-synthesis",
        "model_calls_during_construction": 0,
        "participation_model": (
            "one evaluation-only set of 57 cases without development or training partitions; "
            "diagnostic tags are not separate leaderboards"
        ),
        "evaluation": {
            "public_scenarios": 3,
            "hidden_scenarios": 12,
            "public_seed": 1729,
            "hidden_seed": 104729,
            "trajectory_steps": 9,
            "parameter_trajectory_steps": 5,
        },
        "case_count": len(cases),
        "cases": [asdict(case) for case in cases],
    }
    header = {key: value for key, value in base.items() if key != "cases"}
    return FunctionalSynthesisCatalog(
        **header,
        cases=tuple(cases),
        sha256=hashlib.sha256(_canonical_bytes(base)).hexdigest(),
    )


def write_functional_synthesis_catalog(
    catalog: FunctionalSynthesisCatalog, output: str | Path
) -> Path:
    """Write a frozen catalog once and refuse accidental replacement."""

    path = Path(output).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(catalog.to_dict(), stream, indent=2, sort_keys=True)
        stream.write("\n")
    return path


def load_functional_synthesis_catalog(path: str | Path) -> FunctionalSynthesisCatalog:
    """Load a frozen catalog and verify its canonical hash."""

    payload = json.loads(Path(path).resolve().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("functional-synthesis catalog must contain one JSON object")
    stored_hash = payload.pop("sha256", None)
    if (
        not isinstance(stored_hash, str)
        or stored_hash != hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    ):
        raise ValueError("functional-synthesis catalog SHA-256 mismatch")
    raw_cases = payload.pop("cases", None)
    if not isinstance(raw_cases, list):
        raise ValueError("functional-synthesis catalog cases must be a list")
    cases = tuple(
        FunctionalSynthesisCase(
            **{
                **case,
                "relation_kinds": tuple(case["relation_kinds"]),
                "tags": tuple(case["tags"]),
            }
        )
        for case in raw_cases
    )
    return FunctionalSynthesisCatalog(**payload, cases=cases, sha256=stored_hash)
