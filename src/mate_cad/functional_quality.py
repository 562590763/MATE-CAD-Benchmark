"""Residual-based Functional Quality from a completed execution report."""

from __future__ import annotations

import itertools
import json
import math
import re
import statistics
from collections.abc import Mapping
from typing import Any

from .contracts import (
    FunctionalAssertion,
    FunctionalContract,
    LinearAssertion,
    PiecewiseLinearAssertion,
    PolynomialBoundAssertion,
)

FUNCTIONAL_QUALITY_METRIC = "normalized-response-rms"
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_PHYSICAL = frozenset({"build", "inspection", "structure", "solver", "collision"})
_REQUIRED = frozenset(
    {
        ("build", "build"),
        ("structure", "required_components"),
        ("structure", "required_constraint_kinds"),
        ("solver", "constraint_solution"),
    }
)


def specification_scales(contract: FunctionalContract) -> dict[str, float]:
    """Scale numerical requirements using specification data, never candidate outputs."""
    specs = {
        **{("parameter", p.name): p for p in contract.parameters},
        **{("drive", d.name): d for d in contract.drives},
    }

    def key(ref):
        return ref.source, ref.name

    def values(ref):
        spec = specs[key(ref)]
        return {spec.default, spec.test_range.lower, spec.test_range.upper}

    def dimension(refs):
        unit = {"mm": "length", "degree": "angle"}
        physical = []
        for ref in refs:
            if ref.source == "observable":
                physical.append("angle" if ref.name.endswith(".rotation_z_degrees") else "length")
            elif specs[key(ref)].unit in unit:
                physical.append(unit[specs[key(ref)].unit])
        return tuple(sorted(physical))

    dimensions, coefficients, scales = {}, {}, {}
    for assertion in contract.assertions:
        ident = assertion.assertion_id
        if isinstance(assertion, PiecewiseLinearAssertion):
            factors = values(assertion.output_scale_ref) if assertion.output_scale_ref else {1.0}
            targets = [y * factor for _, y in assertion.knots for factor in factors]
            kinds = {dimension((assertion.output_ref,))}
            coefficients[ident] = 1.0
        else:
            terms = [
                (
                    term.coefficient,
                    (term.ref,) if isinstance(assertion, LinearAssertion) else term.refs,
                )
                for term in assertion.terms
            ]
            observed = [
                (c, refs) for c, refs in terms if any(ref.source == "observable" for ref in refs)
            ]
            kinds = {dimension(refs) for _, refs in observed}
            coefficients[ident] = max((abs(c) for c, _ in observed), default=0.0)
            prescribed = [(c, refs) for c, refs in terms if (c, refs) not in observed]
            inputs = {key(ref): ref for _, refs in prescribed for ref in refs}
            bounds = (
                [b for b in (assertion.lower_bound, assertion.upper_bound) if b is not None]
                if isinstance(assertion, PolynomialBoundAssertion)
                else [0.0]
            )
            targets = []
            for inputs_at_state in itertools.product(*(values(ref) for ref in inputs.values())):
                current = dict(zip(inputs, inputs_at_state, strict=True))
                offset = assertion.constant + math.fsum(
                    c * math.prod(current[key(ref)] for ref in refs) for c, refs in prescribed
                )
                targets.extend(bound - offset for bound in bounds)
        if len(kinds) != 1 or not next(iter(kinds)):
            raise ValueError(f"{contract.case_id}/{ident}: no unambiguous physical dimension")
        dimensions[ident] = next(iter(kinds))
        scales[ident] = max(max(map(abs, targets)), max(targets) - min(targets))
    prescribed_scales = scales.copy()
    for ident, scale in scales.items():
        if scale == 0.0:
            same_dimension_scale = max(
                (v for k, v in prescribed_scales.items() if dimensions[k] == dimensions[ident]),
                default=0.0,
            )
            scales[ident] = same_dimension_scale * coefficients[ident]
        if not math.isfinite(scales[ident]) or scales[ident] <= 0.0:
            raise ValueError(f"{contract.case_id}/{ident}: missing positive specification scale")
    return scales


def requirement_deviation(assertion: FunctionalAssertion, check: Mapping[str, Any]) -> float | None:
    """Nonnegative excess beyond the acceptance interval; None means unmeasurable."""
    if check["passed"]:
        return 0.0
    numeric = check.get("deviation")
    if "deviation" in check:
        if isinstance(numeric, (int, float)) and not isinstance(numeric, bool):
            return float(numeric) if math.isfinite(numeric) and numeric >= 0 else None
        return None
    # Earlier complete receipts stored the numeric residual in the diagnostic.
    # Read it without rerunning candidate programs.
    bounded = isinstance(assertion, PolynomialBoundAssertion)
    name = "value" if bounded else "residual"
    match = re.match(rf"{name}=({_NUMBER})(?:,|$)", str(check.get("message", "")))
    if not match:
        return None
    value = float(match[1])
    tolerance = assertion.tolerance
    if bounded:
        lower, upper = assertion.lower_bound, assertion.upper_bound
        return max(
            0.0,
            lower - tolerance - value if lower is not None else 0.0,
            value - (upper + tolerance) if upper is not None else 0.0,
        )
    return max(0.0, abs(value) - tolerance)


def response_quality(report: Mapping[str, Any], contract: FunctionalContract) -> float:
    """Average per-state scores; invalid states are zero, not invented residuals."""
    assertions = {a.assertion_id: a for a in contract.assertions}
    scales = specification_scales(contract)
    required = _REQUIRED | (
        {("collision", "collision_sweep_pose")} if contract.collision.required else set()
    )
    scenarios = report["scenarios"]
    symbols: dict[str, set[str]] = {}
    for state in scenarios:
        track, signature = state.get("trajectory_id"), state.get("topology_signature")
        if track is not None and signature is not None:
            symbols.setdefault(track, set()).add(json.dumps(signature, separators=(",", ":")))
    changed = {track for track, signatures in symbols.items() if len(signatures) > 1}
    qualities = []
    for state in scenarios:
        checks = state["checks"]
        numeric = {c["check_id"]: c for c in checks if c["layer"] == "function"}
        track = state.get("trajectory_id")
        if (
            track in changed
            or (track is not None and state.get("topology_signature") is None)
            or set(numeric) != set(assertions)
            or not required <= {(c["layer"], c["check_id"]) for c in checks if c["passed"]}
            or any(not c["passed"] for c in checks if c["layer"] in _PHYSICAL)
        ):
            qualities.append(0.0)
            continue
        normalized = []
        for ident, assertion in assertions.items():
            excess = requirement_deviation(assertion, numeric[ident])
            if excess is None or not math.isfinite(excess):
                break
            normalized.append(excess / scales[ident])
        if len(normalized) != len(assertions):
            qualities.append(0.0)
            continue
        rms = math.hypot(*normalized) / math.sqrt(len(normalized)) if normalized else 0.0
        qualities.append(1.0 / (1.0 + rms))
    quality = statistics.fmean(qualities) if qualities else 0.0
    # A rounded legacy residual must not turn a failed strict test into exact credit.
    return math.nextafter(1.0, 0.0) if quality == 1.0 and not report["passed"] else quality
