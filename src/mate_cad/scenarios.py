"""Deterministic public and hidden intervention generation."""

from __future__ import annotations

import random

from .contracts import FunctionalContract, NumericRange
from .protocol import Scenario


def _sample_range(
    value_range: NumericRange,
    *,
    scenario_index: int,
    rng: random.Random,
) -> float:
    if value_range.lower == value_range.upper:
        return value_range.lower
    if scenario_index == 1:
        return value_range.lower
    if scenario_index == 2:
        return value_range.upper
    return rng.uniform(value_range.lower, value_range.upper)


def generate_scenarios(
    contract: FunctionalContract,
    *,
    count: int,
    seed: int,
    hidden: bool,
) -> tuple[Scenario, ...]:
    """Generate deterministic scenarios, including default and boundary cases."""

    if count <= 0:
        return ()
    rng = random.Random(int(seed))
    prefix = "hidden" if hidden else "public"
    scenarios: list[Scenario] = []
    for index in range(count):
        if index == 0:
            parameters = {spec.name: spec.default for spec in contract.parameters}
            drives = {spec.name: spec.default for spec in contract.drives}
        else:
            parameters = {
                spec.name: _sample_range(spec.test_range, scenario_index=index, rng=rng)
                for spec in contract.parameters
            }
            drives = {
                spec.name: _sample_range(spec.test_range, scenario_index=index, rng=rng)
                for spec in contract.drives
            }
        scenarios.append(
            Scenario(
                scenario_id=f"{prefix}-{index:03d}",
                parameters=parameters,
                drives=drives,
                hidden=hidden,
            )
        )
    return tuple(scenarios)


def generate_drive_sweeps(
    contract: FunctionalContract,
    *,
    steps: int,
    hidden: bool = True,
) -> tuple[Scenario, ...]:
    """Generate ordered axis sweeps and one joint sweep for multi-drive contracts."""

    if steps <= 0 or not contract.drives:
        return ()
    if steps < 2:
        raise ValueError("a drive sweep requires at least two steps")
    prefix = "hidden" if hidden else "public"
    parameters = {spec.name: spec.default for spec in contract.parameters}
    default_drives = {spec.name: spec.default for spec in contract.drives}
    scenarios: list[Scenario] = []

    def fraction(index: int) -> float:
        return index / (steps - 1)

    def interpolate(spec_index: int, index: int, *, reverse: bool = False) -> float:
        spec = contract.drives[spec_index]
        alpha = 1.0 - fraction(index) if reverse else fraction(index)
        return spec.test_range.lower + alpha * (spec.test_range.upper - spec.test_range.lower)

    for drive_index, drive in enumerate(contract.drives):
        trajectory_id = f"{prefix}-axis-{drive.name}"
        for index in range(steps):
            drives = dict(default_drives)
            drives[drive.name] = interpolate(drive_index, index)
            scenarios.append(
                Scenario(
                    scenario_id=f"{trajectory_id}-{index:03d}",
                    parameters=parameters,
                    drives=drives,
                    hidden=hidden,
                    trajectory_id=trajectory_id,
                    trajectory_step=index,
                )
            )

    if len(contract.drives) > 1:
        trajectory_id = f"{prefix}-joint-diagonal"
        for index in range(steps):
            drives = {
                drive.name: interpolate(drive_index, index, reverse=bool(drive_index % 2))
                for drive_index, drive in enumerate(contract.drives)
            }
            scenarios.append(
                Scenario(
                    scenario_id=f"{trajectory_id}-{index:03d}",
                    parameters=parameters,
                    drives=drives,
                    hidden=hidden,
                    trajectory_id=trajectory_id,
                    trajectory_step=index,
                )
            )
    return tuple(scenarios)


def generate_parameter_drive_sweeps(
    contract: FunctionalContract,
    *,
    steps: int,
    hidden: bool = True,
) -> tuple[Scenario, ...]:
    """Sweep every drive while each design parameter is held at both bounds."""

    if steps <= 0 or not contract.drives or not contract.parameters:
        return ()
    if steps < 2:
        raise ValueError("a parameter-drive sweep requires at least two steps")
    prefix = "hidden" if hidden else "public"
    default_parameters = {spec.name: spec.default for spec in contract.parameters}
    default_drives = {spec.name: spec.default for spec in contract.drives}
    scenarios: list[Scenario] = []
    for parameter in contract.parameters:
        for boundary_name, boundary_value in (
            ("lower", parameter.test_range.lower),
            ("upper", parameter.test_range.upper),
        ):
            parameters = dict(default_parameters)
            parameters[parameter.name] = boundary_value
            for drive in contract.drives:
                trajectory_id = (
                    f"{prefix}-parameter-{parameter.name}-{boundary_name}-drive-{drive.name}"
                )
                for index in range(steps):
                    fraction = index / (steps - 1)
                    drive_value = drive.test_range.lower + fraction * (
                        drive.test_range.upper - drive.test_range.lower
                    )
                    drive_values = dict(default_drives)
                    drive_values[drive.name] = drive_value
                    scenarios.append(
                        Scenario(
                            scenario_id=f"{trajectory_id}-{index:03d}",
                            parameters=dict(parameters),
                            drives=drive_values,
                            hidden=hidden,
                            trajectory_id=trajectory_id,
                            trajectory_step=index,
                        )
                    )
    return tuple(scenarios)
