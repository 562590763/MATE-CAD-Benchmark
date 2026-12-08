"""Compile cyclic piecewise cam profiles into executable behavior tasks."""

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
    PiecewiseLinearAssertion,
    RequiredComponent,
    ValueRef,
)
from ..families.common import part_with_axis
from ..protocol import Candidate
from .serial import CompiledMutation


@dataclass(frozen=True)
class CamProfileSpec:
    case_id: str
    knots: tuple[tuple[float, float], ...]
    stroke_default: float = 18.0
    stroke_range: NumericRange = NumericRange(12.0, 25.0)
    scale_default: float = 1.0
    scale_range: NumericRange = NumericRange(0.8, 1.25)

    def __post_init__(self) -> None:
        case_id = str(self.case_id).strip()
        if not case_id or any(character.isspace() for character in case_id):
            raise ValueError("case_id must be a non-empty identifier")
        knots = tuple((float(x_value), float(y_value)) for x_value, y_value in self.knots)
        if len(knots) < 3:
            raise ValueError("a cam profile requires at least three knots")
        if knots[0] != (0.0, 0.0) or knots[-1] != (360.0, 0.0):
            raise ValueError("a cyclic profile must start and finish at zero lift")
        if any(right[0] <= left[0] for left, right in zip(knots, knots[1:], strict=False)):
            raise ValueError("cam knot angles must be strictly increasing")
        if any(not 0.0 <= lift <= 1.0 for _, lift in knots):
            raise ValueError("normalized cam lift must lie inside [0, 1]")
        if not self.stroke_range.contains(self.stroke_default):
            raise ValueError("stroke_default must lie inside stroke_range")
        if not self.scale_range.contains(self.scale_default):
            raise ValueError("scale_default must lie inside scale_range")
        object.__setattr__(self, "case_id", case_id)
        object.__setattr__(self, "knots", knots)


@dataclass(frozen=True)
class CompiledCamMechanism:
    spec: CamProfileSpec
    contract: FunctionalContract
    candidate: Candidate


def _interpolate_profile(knots: tuple[tuple[float, float], ...], angle: float) -> float:
    normalized = float(angle) % 360.0
    for left, right in zip(knots, knots[1:], strict=False):
        if left[0] <= normalized <= right[0]:
            fraction = (normalized - left[0]) / (right[0] - left[0])
            return left[1] + fraction * (right[1] - left[1])
    return 0.0


class CompiledCamCandidate:
    def __init__(
        self,
        spec: CamProfileSpec,
        *,
        angle_scale: float = 1.0,
        lift_scale: float = 1.0,
        freeze_stroke: bool = False,
        freeze_layout_scale: bool = False,
        knots: tuple[tuple[float, float], ...] | None = None,
    ) -> None:
        self.spec = spec
        self.angle_scale = float(angle_scale)
        self.lift_scale = float(lift_scale)
        self.freeze_stroke = bool(freeze_stroke)
        self.freeze_layout_scale = bool(freeze_layout_scale)
        self.knots = tuple(knots or spec.knots)
        if not math.isfinite(self.angle_scale) or not math.isfinite(self.lift_scale):
            raise ValueError("angle and lift scales must be finite")

    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = self.spec.scale_default if self.freeze_layout_scale else float(parameters["scale"])
        stroke = self.spec.stroke_default if self.freeze_stroke else float(parameters["stroke"])
        cam_angle = float(drives["cam_angle"])
        lift = (
            stroke
            * self.lift_scale
            * _interpolate_profile(self.knots, self.angle_scale * cam_angle)
        )
        cam_x = 20.0 * scale
        follower_x = 50.0 * scale
        base = scad.make_part_rpart(
            "base_part",
            scad.make_box_rsolid(
                70.0 * scale,
                24.0 * scale,
                4.0 * scale,
                bottom_face_center=(35.0 * scale, 0.0, -4.0 * scale),
            ),
        )
        for connector_id, x_value in (("cam_axis", cam_x), ("follower_axis", follower_x)):
            base = scad.add_connector_rpart(
                base,
                scad.make_placement_connector_rconnector(
                    connector_id,
                    scad.make_placement_rplacement(origin=(x_value, 0.0, 0.0)),
                ),
            )
        cam = part_with_axis(
            "cam_part",
            scad.make_box_rsolid(
                20.0 * scale,
                8.0 * scale,
                5.0 * scale,
                bottom_face_center=(10.0 * scale, 0.0, 0.0),
            ),
        )
        follower = part_with_axis(
            "follower_part",
            scad.make_box_rsolid(10.0 * scale, 10.0 * scale, 8.0 * scale),
        )
        assembly = scad.make_assembly_rassembly(self.spec.case_id)
        for component_id, part in (("base", base), ("cam", cam), ("follower", follower)):
            assembly = scad.add_component_rassembly(
                assembly,
                part,
                component_id,
                scad.identity_placement_rplacement(),
            )
        assembly = scad.ground_component_rassembly(assembly, "base")
        assembly = scad.add_revolute_constraint_rassembly(
            assembly,
            "cam_joint",
            scad.make_connector_ref_rconnectorref("base", "cam_axis"),
            scad.make_connector_ref_rconnectorref("cam", "axis"),
            drive_angle_degrees=cam_angle,
        )
        assembly = scad.add_prismatic_constraint_rassembly(
            assembly,
            "follower_joint",
            scad.make_connector_ref_rconnectorref("base", "follower_axis"),
            scad.make_connector_ref_rconnectorref("follower", "axis"),
            drive_distance=lift,
            distance_limit=scad.make_scalar_limit_rscalarlimit(0.0, 30.0),
        )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)


def _compile_contract(spec: CamProfileSpec) -> FunctionalContract:
    return FunctionalContract(
        case_id=spec.case_id,
        description=(
            "Generate a cyclic cam-follower implementing the supplied normalized "
            f"piecewise lift profile {spec.knots}. The lift must scale with hidden "
            "stroke and layout parameters throughout a full revolution."
        ),
        parameters=(
            ParameterSpec("scale", spec.scale_default, spec.scale_range, "ratio"),
            ParameterSpec("stroke", spec.stroke_default, spec.stroke_range, "mm"),
        ),
        drives=(DriveSpec("cam_angle", 0.0, NumericRange(0.0, 360.0), "degree"),),
        required_components=(
            RequiredComponent("base", "grounded cam support"),
            RequiredComponent("cam", "rotary input"),
            RequiredComponent("follower", "nonlinear translating output"),
        ),
        required_constraint_kinds=("revolute", "prismatic"),
        assertions=(
            PiecewiseLinearAssertion(
                "compiled_lift_profile",
                ValueRef.drive("cam_angle"),
                ValueRef.observable("follower", "origin_z"),
                spec.knots,
                output_scale_ref=ValueRef.parameter("stroke"),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "parametric_cam_axis",
                (
                    LinearTerm(ValueRef.observable("cam", "origin_x"), 1.0),
                    LinearTerm(ValueRef.parameter("scale"), -20.0),
                ),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "parametric_follower_axis",
                (
                    LinearTerm(ValueRef.observable("follower", "origin_x"), 1.0),
                    LinearTerm(ValueRef.parameter("scale"), -50.0),
                ),
                tolerance=1e-6,
            ),
        ),
        collision=CollisionPolicy(
            required=True,
            excluded_pairs=(("base", "cam"), ("base", "follower")),
        ),
        metadata={
            "track": "functional-synthesis",
            "generator": "cam-profile-grammar-v1",
            "topology": "nonlinear_profile",
            "behavior": "piecewise",
            "knot_count": len(spec.knots),
        },
    )


def compile_cam_mechanism(spec: CamProfileSpec) -> CompiledCamMechanism:
    return CompiledCamMechanism(
        spec=spec,
        contract=_compile_contract(spec),
        candidate=CompiledCamCandidate(spec),
    )


def _perturb_interior_knot(spec: CamProfileSpec) -> tuple[tuple[float, float], ...]:
    knots = list(spec.knots)
    index = max(range(1, len(knots) - 1), key=lambda item: knots[item][1])
    angle, lift = knots[index]
    knots[index] = (angle, 0.7 * lift if lift > 0.0 else 0.3)
    return tuple(knots)


def enumerate_cam_mutations(spec: CamProfileSpec) -> tuple[CompiledMutation, ...]:
    return (
        CompiledMutation(
            "half_rate_angle",
            "wrong_nonlinear_phase",
            None,
            CompiledCamCandidate(spec, angle_scale=0.5),
        ),
        CompiledMutation(
            "half_lift",
            "wrong_global_ratio",
            None,
            CompiledCamCandidate(spec, lift_scale=0.5),
        ),
        CompiledMutation(
            "frozen_stroke",
            "ignored_parameter",
            None,
            CompiledCamCandidate(spec, freeze_stroke=True),
        ),
        CompiledMutation(
            "frozen_layout_scale",
            "ignored_parameter",
            None,
            CompiledCamCandidate(spec, freeze_layout_scale=True),
        ),
        CompiledMutation(
            "perturbed_profile_knot",
            "wrong_local_profile",
            None,
            CompiledCamCandidate(spec, knots=_perturb_interior_knot(spec)),
        ),
    )


def enumerate_cam_specs() -> tuple[CamProfileSpec, ...]:
    profiles = (
        ("dwell_rise_dwell_return", ((0, 0), (60, 0), (180, 1), (240, 1), (360, 0))),
        ("asymmetric_triangle", ((0, 0), (90, 1), (270, 0), (360, 0))),
        ("trapezoid", ((0, 0), (90, 1), (180, 1), (300, 0), (360, 0))),
        ("double_lobe", ((0, 0), (60, 1), (120, 0), (240, 1), (300, 0), (360, 0))),
        ("stepped_rise", ((0, 0), (60, 0.4), (150, 0.4), (240, 1), (360, 0))),
    )
    return tuple(
        CamProfileSpec(f"compiled_cam_{profile_id}", knots) for profile_id, knots in profiles
    )
