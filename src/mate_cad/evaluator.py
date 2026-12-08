"""Reference-free evaluator for functional assembly contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .contracts import (
    FunctionalAssertion,
    FunctionalContract,
    LinearAssertion,
    PiecewiseLinearAssertion,
    PolynomialBoundAssertion,
    ValueRef,
)
from .protocol import ArtifactBackend, ArtifactState, Candidate, Scenario
from .scenarios import (
    generate_drive_sweeps,
    generate_parameter_drive_sweeps,
    generate_scenarios,
)


@dataclass(frozen=True)
class EvaluationConfig:
    public_scenarios: int = 3
    hidden_scenarios: int = 12
    public_seed: int = 1729
    hidden_seed: int = 104729
    trajectory_steps: int = 0
    parameter_trajectory_steps: int = 0

    def __post_init__(self) -> None:
        if self.public_scenarios < 0 or self.hidden_scenarios < 0:
            raise ValueError("scenario counts must be non-negative")
        if self.trajectory_steps == 1 or self.trajectory_steps < 0:
            raise ValueError("trajectory_steps must be zero or at least two")
        if self.parameter_trajectory_steps == 1 or self.parameter_trajectory_steps < 0:
            raise ValueError("parameter_trajectory_steps must be zero or at least two")


@dataclass(frozen=True)
class CheckResult:
    scenario_id: str
    layer: str
    check_id: str
    passed: bool
    message: str
    hidden: bool
    deviation: float | None = None


@dataclass(frozen=True)
class ScenarioResult:
    scenario_id: str
    hidden: bool
    passed: bool
    checks: tuple[CheckResult, ...]
    trajectory_id: str | None = None
    trajectory_step: int | None = None
    topology_signature: tuple[tuple[str, ...], tuple[str, ...]] | None = None


@dataclass(frozen=True)
class TrajectoryResult:
    trajectory_id: str
    hidden: bool
    passed: bool
    state_pass_rate: float
    topology_stable: bool
    scenario_ids: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationReport:
    case_id: str
    backend: str
    passed: bool
    nominal_static_passed: bool | None
    nominal_behavior_passed: bool | None
    public_pass_rate: float
    hidden_pass_rate: float
    static_to_hidden_gap: float | None
    trajectory_pass_rate: float
    layer_pass_rates: Mapping[str, float]
    scenarios: tuple[ScenarioResult, ...]
    trajectories: tuple[TrajectoryResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_value(
    ref: ValueRef,
    scenario: Scenario,
    state: ArtifactState,
) -> float:
    if ref.source == "parameter":
        return float(scenario.parameters[ref.name])
    if ref.source == "drive":
        return float(scenario.drives[ref.name])
    return float(state.observations[ref.name])


def _evaluate_assertion(
    assertion: FunctionalAssertion,
    scenario: Scenario,
    state: ArtifactState,
) -> tuple[bool, str, float | None]:
    try:
        if isinstance(assertion, PiecewiseLinearAssertion):
            input_value = _resolve_value(assertion.input_ref, scenario, state)
            lower_x, upper_x = assertion.knots[0][0], assertion.knots[-1][0]
            if input_value < lower_x or input_value > upper_x:
                return (
                    False,
                    f"piecewise input {input_value:.9g} outside [{lower_x:.9g}, {upper_x:.9g}]",
                    None,
                )
            expected = assertion.knots[-1][1]
            for left, right in zip(assertion.knots, assertion.knots[1:], strict=False):
                if left[0] <= input_value <= right[0]:
                    fraction = (input_value - left[0]) / (right[0] - left[0])
                    expected = left[1] + fraction * (right[1] - left[1])
                    break
            if assertion.output_scale_ref is not None:
                expected *= _resolve_value(assertion.output_scale_ref, scenario, state)
            actual = _resolve_value(assertion.output_ref, scenario, state)
            residual = actual - expected
        elif isinstance(assertion, LinearAssertion):
            residual = assertion.constant + sum(
                term.coefficient * _resolve_value(term.ref, scenario, state)
                for term in assertion.terms
            )
        else:
            residual = assertion.constant
            for term in assertion.terms:
                product = term.coefficient
                for ref in term.refs:
                    product *= _resolve_value(ref, scenario, state)
                residual += product
    except KeyError as error:
        return False, f"missing value required by assertion: {error.args[0]}", None
    if not math.isfinite(residual):
        return False, f"non-finite functional residual: {residual}", None
    if isinstance(assertion, PolynomialBoundAssertion):
        lower_passed = (
            assertion.lower_bound is None or residual >= assertion.lower_bound - assertion.tolerance
        )
        upper_passed = (
            assertion.upper_bound is None or residual <= assertion.upper_bound + assertion.tolerance
        )
        return (
            lower_passed and upper_passed,
            (
                f"value={residual:.9g}, lower={assertion.lower_bound}, "
                f"upper={assertion.upper_bound}, tolerance={assertion.tolerance:.9g}"
            ),
            max(
                0.0,
                assertion.lower_bound - assertion.tolerance - residual
                if assertion.lower_bound is not None
                else 0.0,
                residual - (assertion.upper_bound + assertion.tolerance)
                if assertion.upper_bound is not None
                else 0.0,
            ),
        )
    passed = abs(residual) <= assertion.tolerance
    return (
        passed,
        f"residual={residual:.9g}, tolerance={assertion.tolerance:.9g}",
        max(0.0, abs(residual) - assertion.tolerance),
    )


def _scenario_checks(
    candidate: Candidate,
    backend: ArtifactBackend,
    contract: FunctionalContract,
    scenario: Scenario,
) -> ScenarioResult:
    checks: list[CheckResult] = []

    def record(
        layer: str, check_id: str, passed: bool, message: str, deviation: float | None = None
    ) -> None:
        checks.append(
            CheckResult(
                scenario_id=scenario.scenario_id,
                layer=layer,
                check_id=check_id,
                passed=bool(passed),
                message=message,
                hidden=scenario.hidden,
                deviation=deviation,
            )
        )

    try:
        artifact = candidate.build(scenario.parameters, scenario.drives)
    except Exception as error:  # candidate failures are benchmark outcomes
        record("build", "build", False, f"{type(error).__name__}: {error}")
        return ScenarioResult(
            scenario.scenario_id,
            scenario.hidden,
            False,
            tuple(checks),
            scenario.trajectory_id,
            scenario.trajectory_step,
        )
    record("build", "build", True, "candidate returned an artifact")

    try:
        state = backend.inspect(
            artifact,
            contract.observable_refs(),
            contract.collision,
        )
    except Exception as error:
        record("inspection", "inspect", False, f"{type(error).__name__}: {error}")
        return ScenarioResult(
            scenario.scenario_id,
            scenario.hidden,
            False,
            tuple(checks),
            scenario.trajectory_id,
            scenario.trajectory_step,
        )

    required_ids = {item.component_id for item in contract.required_components}
    missing_components = sorted(required_ids - set(state.component_ids))
    record(
        "structure",
        "required_components",
        not missing_components,
        "all required components present"
        if not missing_components
        else "missing: " + ", ".join(missing_components),
    )

    available_kinds = set(state.constraint_kinds)
    missing_kinds = sorted(set(contract.required_constraint_kinds) - available_kinds)
    record(
        "structure",
        "required_constraint_kinds",
        not missing_kinds,
        "all required constraint kinds present"
        if not missing_kinds
        else "missing: " + ", ".join(missing_kinds),
    )

    record(
        "solver",
        "constraint_solution",
        state.solver_completed and state.solver_passed,
        (
            f"completed={state.solver_completed}, passed={state.solver_passed}, "
            f"translation_residual={state.max_translation_residual:.9g}, "
            f"angular_residual_deg={state.max_angular_residual_degrees:.9g}"
        ),
    )

    for assertion in contract.assertions:
        passed, message, deviation = _evaluate_assertion(assertion, scenario, state)
        record("function", assertion.assertion_id, passed, message, deviation)

    if contract.collision.required:
        if not state.collision_completed:
            record(
                "collision",
                "collision_sweep_pose",
                False,
                "collision backend unavailable or incomplete",
            )
        else:
            record(
                "collision",
                "collision_sweep_pose",
                bool(state.collision_passed),
                "no over-tolerance penetration"
                if state.collision_passed
                else "over-tolerance penetration detected",
            )

    return ScenarioResult(
        scenario.scenario_id,
        scenario.hidden,
        all(check.passed for check in checks),
        tuple(checks),
        scenario.trajectory_id,
        scenario.trajectory_step,
        (
            tuple(sorted(state.component_ids)),
            state.constraint_signatures or tuple(sorted(state.constraint_kinds)),
        ),
    )


def _pass_rate(results: tuple[ScenarioResult, ...]) -> float:
    if not results:
        return 1.0
    return sum(result.passed for result in results) / len(results)


def _nominal_metrics(
    public_results: tuple[ScenarioResult, ...],
    hidden_pass_rate: float,
) -> tuple[bool | None, bool | None, float | None]:
    if not public_results:
        return None, None, None
    nominal = public_results[0]
    static_layers = {"build", "inspection", "structure", "solver", "collision"}
    static_checks = tuple(check for check in nominal.checks if check.layer in static_layers)
    static_passed = bool(static_checks) and all(check.passed for check in static_checks)
    return static_passed, nominal.passed, float(static_passed) - hidden_pass_rate


def _trajectory_results(results: tuple[ScenarioResult, ...]) -> tuple[TrajectoryResult, ...]:
    trajectory_ids = sorted(
        {result.trajectory_id for result in results if result.trajectory_id is not None}
    )
    trajectories: list[TrajectoryResult] = []
    for trajectory_id in trajectory_ids:
        members = sorted(
            (result for result in results if result.trajectory_id == trajectory_id),
            key=lambda result: result.trajectory_step if result.trajectory_step is not None else -1,
        )
        signatures = [result.topology_signature for result in members]
        topology_stable = bool(signatures) and None not in signatures and len(set(signatures)) == 1
        state_pass_rate = sum(result.passed for result in members) / len(members)
        trajectories.append(
            TrajectoryResult(
                trajectory_id=trajectory_id,
                hidden=members[0].hidden,
                passed=state_pass_rate == 1.0 and topology_stable,
                state_pass_rate=state_pass_rate,
                topology_stable=topology_stable,
                scenario_ids=tuple(result.scenario_id for result in members),
            )
        )
    return tuple(trajectories)


def evaluate_candidate(
    candidate: Candidate,
    backend: ArtifactBackend,
    contract: FunctionalContract,
    config: EvaluationConfig | None = None,
) -> EvaluationReport:
    """Evaluate one candidate on deterministic public and hidden scenarios."""

    cfg = config or EvaluationConfig()
    public = generate_scenarios(
        contract,
        count=cfg.public_scenarios,
        seed=cfg.public_seed,
        hidden=False,
    )
    hidden = generate_scenarios(
        contract,
        count=cfg.hidden_scenarios,
        seed=cfg.hidden_seed,
        hidden=True,
    )
    sweeps = generate_drive_sweeps(
        contract,
        steps=cfg.trajectory_steps,
        hidden=True,
    )
    parameter_sweeps = generate_parameter_drive_sweeps(
        contract,
        steps=cfg.parameter_trajectory_steps,
        hidden=True,
    )
    results = tuple(
        _scenario_checks(candidate, backend, contract, scenario)
        for scenario in (*public, *hidden, *sweeps, *parameter_sweeps)
    )
    public_results = tuple(result for result in results if not result.hidden)
    hidden_results = tuple(result for result in results if result.hidden)
    trajectories = _trajectory_results(results)
    hidden_pass_rate = _pass_rate(hidden_results)
    nominal_static, nominal_behavior, static_gap = _nominal_metrics(
        public_results, hidden_pass_rate
    )
    layers = sorted({check.layer for result in results for check in result.checks})
    layer_pass_rates: dict[str, float] = {}
    for layer in layers:
        checks = [check for result in results for check in result.checks if check.layer == layer]
        layer_pass_rates[layer] = (
            sum(check.passed for check in checks) / len(checks) if checks else 1.0
        )
    trajectory_pass_rate = (
        sum(result.passed for result in trajectories) / len(trajectories) if trajectories else 1.0
    )
    return EvaluationReport(
        case_id=contract.case_id,
        backend=backend.name,
        passed=all(result.passed for result in results)
        and all(result.passed for result in trajectories),
        nominal_static_passed=nominal_static,
        nominal_behavior_passed=nominal_behavior,
        public_pass_rate=_pass_rate(public_results),
        hidden_pass_rate=hidden_pass_rate,
        static_to_hidden_gap=static_gap,
        trajectory_pass_rate=trajectory_pass_rate,
        layer_pass_rates=layer_pass_rates,
        scenarios=results,
        trajectories=trajectories,
    )
