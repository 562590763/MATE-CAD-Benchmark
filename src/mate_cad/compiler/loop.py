"""Compile parameterized closed-loop four-bar mechanisms."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import simplecadapi as scad

from ..contracts import (
    CollisionPolicy,
    DriveSpec,
    FunctionalContract,
    LinearAssertion,
    LinearTerm,
    NumericRange,
    ParameterSpec,
    PolynomialAssertion,
    PolynomialBoundAssertion,
    ProductTerm,
    RequiredComponent,
    ValueRef,
)
from ..protocol import Candidate
from .serial import CompiledMutation


def _placement(origin: tuple[float, float], angle_radians: float) -> scad.Placement:
    cosine = math.cos(angle_radians)
    sine = math.sin(angle_radians)
    return scad.make_placement_rplacement(
        origin=(origin[0], origin[1], 0.0),
        x_axis=(cosine, sine, 0.0),
        y_axis=(-sine, cosine, 0.0),
    )


def _link_part(
    part_id: str,
    length: float,
    width: float,
    thickness: float,
    *,
    layer_z: float = 0.0,
) -> scad.Part:
    part = scad.make_part_rpart(
        part_id,
        scad.make_box_rsolid(
            length,
            width,
            thickness,
            bottom_face_center=(0.5 * length, 0.0, layer_z),
        ),
    )
    for connector_id, x_value in (("start", 0.0), ("end", length)):
        part = scad.add_connector_rpart(
            part,
            scad.make_placement_connector_rconnector(
                connector_id,
                scad.make_placement_rplacement(origin=(x_value, 0.0, 0.0)),
            ),
        )
    return part


def _upper_circle_intersection(
    center_one: tuple[float, float],
    radius_one: float,
    center_two: tuple[float, float],
    radius_two: float,
) -> tuple[float, float]:
    delta_x = center_two[0] - center_one[0]
    delta_y = center_two[1] - center_one[1]
    distance = math.hypot(delta_x, delta_y)
    if not (abs(radius_one - radius_two) < distance < radius_one + radius_two):
        raise ValueError("four-bar dimensions have no non-singular assembly configuration")
    along = (radius_one**2 - radius_two**2 + distance**2) / (2.0 * distance)
    height_squared = radius_one**2 - along**2
    if height_squared <= 1e-12:
        raise ValueError("four-bar configuration is singular")
    height = math.sqrt(height_squared)
    unit_x = delta_x / distance
    unit_y = delta_y / distance
    midpoint = (
        center_one[0] + along * unit_x,
        center_one[1] + along * unit_y,
    )
    candidates = (
        (midpoint[0] - height * unit_y, midpoint[1] + height * unit_x),
        (midpoint[0] + height * unit_y, midpoint[1] - height * unit_x),
    )
    return max(candidates, key=lambda point: point[1])


@dataclass(frozen=True)
class FourBarSpec:
    case_id: str
    crank_length: float
    coupler_length: float
    rocker_length: float
    ground_length: float
    crank_ratio_default: float = 1.0
    crank_ratio_range: NumericRange = NumericRange(0.85, 1.15)
    scale_default: float = 1.0
    scale_range: NumericRange = NumericRange(0.8, 1.25)

    def __post_init__(self) -> None:
        case_id = str(self.case_id).strip()
        if not case_id or any(character.isspace() for character in case_id):
            raise ValueError("case_id must be a non-empty identifier")
        for name in ("crank_length", "coupler_length", "rocker_length", "ground_length"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if not self.crank_ratio_range.contains(self.crank_ratio_default):
            raise ValueError("crank_ratio_default must lie inside crank_ratio_range")
        if not self.scale_range.contains(self.scale_default):
            raise ValueError("scale_default must lie inside scale_range")
        object.__setattr__(self, "case_id", case_id)


@dataclass(frozen=True)
class CompiledFourBarMechanism:
    spec: FourBarSpec
    contract: FunctionalContract
    candidate: Candidate


class CompiledFourBarCandidate:
    def __init__(
        self,
        spec: FourBarSpec,
        *,
        drive_scale: float = 1.0,
        freeze_crank_ratio: bool = False,
        freeze_scale: bool = False,
    ) -> None:
        self.spec = spec
        self.drive_scale = float(drive_scale)
        self.freeze_crank_ratio = bool(freeze_crank_ratio)
        self.freeze_scale = bool(freeze_scale)

    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = self.spec.scale_default if self.freeze_scale else float(parameters["scale"])
        crank_ratio = (
            self.spec.crank_ratio_default
            if self.freeze_crank_ratio
            else float(parameters["crank_ratio"])
        )
        input_degrees = self.drive_scale * float(drives["input_angle"])
        input_angle = math.radians(input_degrees)
        crank_length = self.spec.crank_length * scale * crank_ratio
        coupler_length = self.spec.coupler_length * scale
        rocker_length = self.spec.rocker_length * scale
        ground_length = self.spec.ground_length * scale
        pivot_a = (0.0, 0.0)
        pivot_d = (ground_length, 0.0)
        pivot_b = (
            crank_length * math.cos(input_angle),
            crank_length * math.sin(input_angle),
        )
        pivot_c = _upper_circle_intersection(
            pivot_b,
            coupler_length,
            pivot_d,
            rocker_length,
        )
        coupler_angle = math.atan2(pivot_c[1] - pivot_b[1], pivot_c[0] - pivot_b[0])
        rocker_angle = math.atan2(pivot_c[1] - pivot_d[1], pivot_c[0] - pivot_d[0])

        base = scad.make_part_rpart(
            "ground_part",
            scad.make_box_rsolid(
                ground_length + 12.0 * scale,
                10.0 * scale,
                4.0 * scale,
                bottom_face_center=(0.5 * ground_length, 0.0, -4.0 * scale),
            ),
        )
        for connector_id, point in (("pivot_a", pivot_a), ("pivot_d", pivot_d)):
            base = scad.add_connector_rpart(
                base,
                scad.make_placement_connector_rconnector(
                    connector_id,
                    scad.make_placement_rplacement(origin=(point[0], point[1], 0.0)),
                ),
            )
        parts = {
            "crank": _link_part("crank_part", crank_length, 5.0 * scale, 4.0 * scale),
            "coupler": _link_part(
                "coupler_part",
                coupler_length,
                5.0 * scale,
                4.0 * scale,
                layer_z=4.0 * scale,
            ),
            "rocker": _link_part("rocker_part", rocker_length, 5.0 * scale, 4.0 * scale),
        }
        placements = {
            "crank": _placement(pivot_a, input_angle),
            "coupler": _placement(pivot_b, coupler_angle),
            "rocker": _placement(pivot_d, rocker_angle),
        }
        assembly = scad.make_assembly_rassembly(self.spec.case_id)
        assembly = scad.add_component_rassembly(
            assembly,
            base,
            "base",
            scad.identity_placement_rplacement(),
        )
        for component_id in ("crank", "coupler", "rocker"):
            assembly = scad.add_component_rassembly(
                assembly,
                parts[component_id],
                component_id,
                placements[component_id],
            )
        assembly = scad.ground_component_rassembly(assembly, "base")
        for joint_id, left, left_connector, right, right_connector, drive in (
            ("joint_a", "base", "pivot_a", "crank", "start", input_degrees),
            ("joint_b", "crank", "end", "coupler", "start", None),
            ("joint_c", "coupler", "end", "rocker", "end", None),
            ("joint_d", "base", "pivot_d", "rocker", "start", None),
        ):
            assembly = scad.add_revolute_constraint_rassembly(
                assembly,
                joint_id,
                scad.make_connector_ref_rconnectorref(left, left_connector),
                scad.make_connector_ref_rconnectorref(right, right_connector),
                drive_angle_degrees=drive,
            )
        return assembly


def _distance_squared_assertion(
    assertion_id: str,
    left: ValueRef,
    right: ValueRef,
    left_y: ValueRef,
    right_y: ValueRef,
    length: float,
    *,
    ratio_parameter: str | None = None,
) -> PolynomialAssertion:
    length_refs = [ValueRef.parameter("scale"), ValueRef.parameter("scale")]
    if ratio_parameter is not None:
        length_refs.extend(
            (ValueRef.parameter(ratio_parameter), ValueRef.parameter(ratio_parameter))
        )
    return PolynomialAssertion(
        assertion_id,
        (
            ProductTerm((left, left), 1.0),
            ProductTerm((left, right), -2.0),
            ProductTerm((right, right), 1.0),
            ProductTerm((left_y, left_y), 1.0),
            ProductTerm((left_y, right_y), -2.0),
            ProductTerm((right_y, right_y), 1.0),
            ProductTerm(tuple(length_refs), -(length**2)),
        ),
        tolerance=1e-5,
        description="world-space connector distance preserves the parametric link length",
    )


def _connector(component: str, connector: str, quantity: str) -> ValueRef:
    return ValueRef.connector_observable(component, connector, quantity)


def _compile_contract(spec: FourBarSpec) -> FunctionalContract:
    crank_start_x = _connector("crank", "start", "origin_x")
    crank_start_y = _connector("crank", "start", "origin_y")
    crank_end_x = _connector("crank", "end", "origin_x")
    crank_end_y = _connector("crank", "end", "origin_y")
    coupler_start_x = _connector("coupler", "start", "origin_x")
    coupler_start_y = _connector("coupler", "start", "origin_y")
    coupler_end_x = _connector("coupler", "end", "origin_x")
    coupler_end_y = _connector("coupler", "end", "origin_y")
    rocker_start_x = _connector("rocker", "start", "origin_x")
    rocker_start_y = _connector("rocker", "start", "origin_y")
    rocker_end_x = _connector("rocker", "end", "origin_x")
    rocker_end_y = _connector("rocker", "end", "origin_y")
    return FunctionalContract(
        case_id=spec.case_id,
        description=(
            "Generate an upper-branch closed-loop four-bar with parameterized scale "
            "and crank ratio. Preserve all link lengths, the commanded crank angle, "
            "and both coordinates of loop closure over hidden interventions."
        ),
        parameters=(
            ParameterSpec("scale", spec.scale_default, spec.scale_range, "ratio"),
            ParameterSpec(
                "crank_ratio",
                spec.crank_ratio_default,
                spec.crank_ratio_range,
                "ratio",
            ),
        ),
        drives=(DriveSpec("input_angle", 0.0, NumericRange(0.0, 100.0), "degree"),),
        required_components=(
            RequiredComponent("base", "ground link"),
            RequiredComponent("crank", "input link"),
            RequiredComponent("coupler", "floating link"),
            RequiredComponent("rocker", "output link"),
        ),
        required_constraint_kinds=("revolute",),
        assertions=(
            LinearAssertion(
                "commanded_crank_angle",
                (
                    LinearTerm(ValueRef.observable("crank", "rotation_z_degrees"), 1.0),
                    LinearTerm(ValueRef.drive("input_angle"), -1.0),
                ),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "loop_closure_x",
                (LinearTerm(coupler_end_x, 1.0), LinearTerm(rocker_end_x, -1.0)),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "loop_closure_y",
                (LinearTerm(coupler_end_y, 1.0), LinearTerm(rocker_end_y, -1.0)),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "parametric_ground_span",
                (
                    LinearTerm(_connector("base", "pivot_d", "origin_x"), 1.0),
                    LinearTerm(ValueRef.parameter("scale"), -spec.ground_length),
                ),
                tolerance=1e-6,
            ),
            _distance_squared_assertion(
                "crank_length",
                crank_start_x,
                crank_end_x,
                crank_start_y,
                crank_end_y,
                spec.crank_length,
                ratio_parameter="crank_ratio",
            ),
            _distance_squared_assertion(
                "coupler_length",
                coupler_start_x,
                coupler_end_x,
                coupler_start_y,
                coupler_end_y,
                spec.coupler_length,
            ),
            _distance_squared_assertion(
                "rocker_length",
                rocker_start_x,
                rocker_end_x,
                rocker_start_y,
                rocker_end_y,
                spec.rocker_length,
            ),
            PolynomialBoundAssertion(
                "upper_assembly_branch",
                (ProductTerm((coupler_end_y,), 1.0),),
                lower_bound=0.0,
                tolerance=1e-6,
            ),
        ),
        collision=CollisionPolicy(
            required=True,
            excluded_pairs=(
                ("base", "crank"),
                ("crank", "coupler"),
                ("coupler", "rocker"),
                ("base", "rocker"),
            ),
        ),
        metadata={
            "track": "functional-synthesis",
            "generator": "four-bar-grammar-v1",
            "topology": "closed_loop",
            "loop_edges": 4,
            "assembly_branch": "upper",
        },
    )


def compile_four_bar_mechanism(spec: FourBarSpec) -> CompiledFourBarMechanism:
    return CompiledFourBarMechanism(
        spec=spec,
        contract=_compile_contract(spec),
        candidate=CompiledFourBarCandidate(spec),
    )


def enumerate_four_bar_mutations(spec: FourBarSpec) -> tuple[CompiledMutation, ...]:
    return (
        CompiledMutation(
            "reversed_drive",
            "wrong_direction",
            None,
            CompiledFourBarCandidate(spec, drive_scale=-1.0),
        ),
        CompiledMutation(
            "half_rate_drive",
            "wrong_global_ratio",
            None,
            CompiledFourBarCandidate(spec, drive_scale=0.5),
        ),
        CompiledMutation(
            "frozen_crank_ratio",
            "ignored_parameter",
            None,
            CompiledFourBarCandidate(spec, freeze_crank_ratio=True),
        ),
        CompiledMutation(
            "frozen_scale",
            "ignored_parameter",
            None,
            CompiledFourBarCandidate(spec, freeze_scale=True),
        ),
    )


def enumerate_four_bar_specs() -> tuple[FourBarSpec, ...]:
    dimensions = (
        ("balanced", 15.0, 35.0, 30.0, 45.0),
        ("short_crank", 12.0, 32.0, 28.0, 40.0),
        ("long_coupler", 14.0, 40.0, 34.0, 46.0),
        ("wide_ground", 18.0, 38.0, 32.0, 48.0),
    )
    return tuple(
        FourBarSpec(f"compiled_four_bar_{name}", crank, coupler, rocker, ground)
        for name, crank, coupler, rocker, ground in dimensions
    )
