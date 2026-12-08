"""Fast public-contract linting for declared-input observability."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA = "mate-cad-contract-observability-audit-1.0"
GENERATOR = "frozen-public-contract-incidence-v1"
_ZERO_TOLERANCE = 1e-15


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")


def _sha(payload: Any) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _value_ref(payload: Any) -> tuple[str, str]:
    if not isinstance(payload, dict) or set(payload) != {"source", "name"}:
        raise ValueError("contract value reference fields mismatch")
    source = payload["source"]
    name = payload["name"]
    if source not in {"parameter", "drive", "observable"}:
        raise ValueError("contract value reference source mismatch")
    if not isinstance(name, str) or not name:
        raise ValueError("contract value reference name mismatch")
    return source, name


def _assertion_effective_refs(assertion: dict[str, Any]) -> set[tuple[str, str]]:
    if "knots" in assertion:
        refs = {
            _value_ref(assertion["input_ref"]),
            _value_ref(assertion["output_ref"]),
        }
        scale = assertion.get("output_scale_ref")
        if scale is not None:
            refs.add(_value_ref(scale))
        return refs
    terms = assertion.get("terms")
    if not isinstance(terms, list) or not terms:
        raise ValueError("contract assertion terms mismatch")
    monomials: dict[tuple[tuple[str, str], ...], float] = {}
    for term in terms:
        if not isinstance(term, dict):
            raise ValueError("contract assertion term mismatch")
        coefficient = float(term.get("coefficient", 1.0))
        if not math.isfinite(coefficient):
            raise ValueError("contract assertion coefficient must be finite")
        if "ref" in term:
            raw_refs = [term["ref"]]
        else:
            raw_refs = term.get("refs")
        if not isinstance(raw_refs, list) or not raw_refs:
            raise ValueError("contract assertion term references mismatch")
        monomial = tuple(sorted(_value_ref(ref) for ref in raw_refs))
        monomials[monomial] = monomials.get(monomial, 0.0) + coefficient
    return {
        ref
        for monomial, coefficient in monomials.items()
        if abs(coefficient) > _ZERO_TOLERANCE
        for ref in monomial
    }


@dataclass(frozen=True)
class ContractInputObservability:
    input_kind: str
    name: str
    default: float
    lower: float
    upper: float
    varying: bool
    direct_assertion_ids: tuple[str, ...]
    observable_assertion_ids: tuple[str, ...]
    observed: bool


@dataclass(frozen=True)
class ContractObservabilityCase:
    case_id: str
    topology: str
    parameter_count: int
    drive_count: int
    input_count: int
    observed_input_count: int
    assertion_count: int
    observable_assertion_count: int
    inputs: tuple[ContractInputObservability, ...]
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class ContractObservabilityAudit:
    schema_version: str
    generator: str
    benchmark_id: str
    benchmark_sha256: str
    model_calls: int
    paid_judge_required: bool
    docker_required: bool
    case_count: int
    passed_case_count: int
    input_count: int
    varying_input_count: int
    observed_input_count: int
    assertion_count: int
    observable_assertion_count: int
    cases: tuple[ContractObservabilityCase, ...]
    failures: tuple[str, ...]
    sha256: str

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_contract_payload(
    contract: dict[str, Any], *, topology: str = "unknown"
) -> ContractObservabilityCase:
    if not isinstance(contract, dict):
        raise ValueError("functional contract must be an object")
    case_id = contract.get("case_id")
    parameters = contract.get("parameters")
    drives = contract.get("drives")
    assertions = contract.get("assertions")
    if (
        not isinstance(case_id, str)
        or not case_id
        or not isinstance(parameters, list)
        or not isinstance(drives, list)
        or not isinstance(assertions, list)
    ):
        raise ValueError("functional contract observability fields mismatch")
    assertion_refs: dict[str, set[tuple[str, str]]] = {}
    observable_assertions = set()
    for assertion in assertions:
        if not isinstance(assertion, dict):
            raise ValueError(f"contract assertion must be an object: {case_id}")
        assertion_id = assertion.get("assertion_id")
        if not isinstance(assertion_id, str) or not assertion_id:
            raise ValueError(f"contract assertion id mismatch: {case_id}")
        if assertion_id in assertion_refs:
            raise ValueError(f"duplicate contract assertion id: {case_id}:{assertion_id}")
        refs = _assertion_effective_refs(assertion)
        assertion_refs[assertion_id] = refs
        if any(source == "observable" for source, _ in refs):
            observable_assertions.add(assertion_id)
    inputs = []
    failures = []
    seen_inputs = set()
    for input_kind, raw_inputs in (("parameter", parameters), ("drive", drives)):
        for spec in raw_inputs:
            if not isinstance(spec, dict):
                raise ValueError(f"contract input must be an object: {case_id}")
            name = spec.get("name")
            interval = spec.get("test_range")
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(interval, dict)
                or set(interval) != {"lower", "upper"}
            ):
                raise ValueError(f"contract input fields mismatch: {case_id}")
            key = (input_kind, name)
            if key in seen_inputs:
                raise ValueError(f"duplicate contract input: {case_id}:{input_kind}:{name}")
            seen_inputs.add(key)
            default = float(spec["default"])
            lower = float(interval["lower"])
            upper = float(interval["upper"])
            if not all(math.isfinite(value) for value in (default, lower, upper)):
                raise ValueError(f"contract input range must be finite: {case_id}:{name}")
            varying = upper - lower > _ZERO_TOLERANCE
            direct = tuple(
                assertion_id for assertion_id, refs in assertion_refs.items() if key in refs
            )
            observable = tuple(
                assertion_id for assertion_id in direct if assertion_id in observable_assertions
            )
            observed = bool(varying and observable)
            if not varying:
                failures.append(f"{input_kind}:{name}:degenerate_test_range")
            if not observable:
                failures.append(f"{input_kind}:{name}:not_connected_to_observable_assertion")
            inputs.append(
                ContractInputObservability(
                    input_kind,
                    name,
                    default,
                    lower,
                    upper,
                    varying,
                    direct,
                    observable,
                    observed,
                )
            )
    if not assertions:
        failures.append("contract:no_assertions")
    if not observable_assertions:
        failures.append("contract:no_observable_assertions")
    return ContractObservabilityCase(
        case_id,
        topology,
        len(parameters),
        len(drives),
        len(inputs),
        sum(item.observed for item in inputs),
        len(assertions),
        len(observable_assertions),
        tuple(inputs),
        tuple(failures),
    )


def require_contract_observability(
    contract: dict[str, Any], *, topology: str = "unknown"
) -> ContractObservabilityCase:
    result = audit_contract_payload(contract, topology=topology)
    if not result.passed:
        raise ValueError(
            f"functional contract has unobservable inputs: {result.case_id}: "
            + ", ".join(result.failures)
        )
    return result


def build_contract_observability_audit(catalog: Any) -> ContractObservabilityAudit:
    cases = tuple(
        audit_contract_payload(case.contract, topology=case.topology) for case in catalog.cases
    )
    failures = tuple(f"{case.case_id}:{failure}" for case in cases for failure in case.failures)
    root = {
        "schema_version": SCHEMA,
        "generator": GENERATOR,
        "benchmark_id": catalog.benchmark_id,
        "benchmark_sha256": catalog.sha256,
        "model_calls": 0,
        "paid_judge_required": False,
        "docker_required": False,
        "case_count": len(cases),
        "passed_case_count": sum(case.passed for case in cases),
        "input_count": sum(case.input_count for case in cases),
        "varying_input_count": sum(item.varying for case in cases for item in case.inputs),
        "observed_input_count": sum(case.observed_input_count for case in cases),
        "assertion_count": sum(case.assertion_count for case in cases),
        "observable_assertion_count": sum(case.observable_assertion_count for case in cases),
        "cases": [asdict(case) for case in cases],
        "failures": list(failures),
    }
    return ContractObservabilityAudit(
        **{key: value for key, value in root.items() if key not in {"cases", "failures"}},
        cases=cases,
        failures=failures,
        sha256=_sha(root),
    )


def write_contract_observability_audit(
    report: ContractObservabilityAudit, output: str | Path
) -> Path:
    path = Path(output).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report.to_dict(), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return path


def load_contract_observability_audit(path: str | Path, catalog: Any) -> ContractObservabilityAudit:
    payload = json.loads(Path(path).resolve().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("contract observability audit must be an object")
    stored = payload.pop("sha256", None)
    if stored != _sha(payload):
        raise ValueError("contract observability audit SHA-256 mismatch")
    expected = build_contract_observability_audit(catalog)
    if _canonical_bytes({**payload, "sha256": stored}) != _canonical_bytes(expected.to_dict()):
        raise ValueError("contract observability audit differs from frozen catalog")
    return expected
