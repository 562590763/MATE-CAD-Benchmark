"""Piecewise dwell-rise-dwell-return cam-follower behavior family."""

from __future__ import annotations

from collections.abc import Mapping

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
from .common import part_with_axis

_CAM_KNOTS = ((0.0, 0.0), (60.0, 0.0), (180.0, 1.0), (240.0, 1.0), (360.0, 0.0))


def _normalized_lift(angle_degrees: float) -> float:
    angle = float(angle_degrees) % 360.0
    for left, right in zip(_CAM_KNOTS, _CAM_KNOTS[1:], strict=False):
        if left[0] <= angle <= right[0]:
            fraction = (angle - left[0]) / (right[0] - left[0])
            return left[1] + fraction * (right[1] - left[1])
    return 0.0


class CamFollowerCandidate:
    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = float(parameters["scale"])
        stroke = float(parameters["stroke"])
        cam_angle = float(drives["cam_angle"])
        lift = stroke * _normalized_lift(cam_angle)
        cam_axis_x = 20.0 * scale
        follower_axis_x = 50.0 * scale

        base = scad.make_part_rpart(
            "cam_base",
            scad.make_box_rsolid(
                70.0 * scale,
                24.0 * scale,
                4.0 * scale,
                bottom_face_center=(35.0 * scale, 0.0, -4.0 * scale),
            ),
        )
        for connector_id, x_value in (
            ("cam_axis", cam_axis_x),
            ("follower_axis", follower_axis_x),
        ):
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
            scad.make_box_rsolid(
                10.0 * scale,
                10.0 * scale,
                8.0 * scale,
                bottom_face_center=(0.0, 0.0, 0.0),
            ),
        )
        assembly = scad.make_assembly_rassembly("cam_follower")
        for component_id, part in (
            ("base", base),
            ("cam", cam),
            ("follower", follower),
        ):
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


def cam_follower_contract() -> FunctionalContract:
    return FunctionalContract(
        case_id="cam_follower_piecewise_dwell_rise_return",
        description=(
            "Generate a cam-follower with a dwell from 0-60 degrees, linear rise "
            "from 60-180, high dwell from 180-240, and linear return by 360. "
            "Follower lift must scale with the hidden stroke parameter."
        ),
        parameters=(
            ParameterSpec("scale", 1.0, NumericRange(0.8, 1.25), "ratio"),
            ParameterSpec("stroke", 18.0, NumericRange(12.0, 25.0), "mm"),
        ),
        drives=(DriveSpec("cam_angle", 0.0, NumericRange(0.0, 360.0), "degree"),),
        required_components=(
            RequiredComponent("base", "grounded cam support"),
            RequiredComponent("cam", "rotary input"),
            RequiredComponent("follower", "translating output"),
        ),
        required_constraint_kinds=("revolute", "prismatic"),
        assertions=(
            PiecewiseLinearAssertion(
                "piecewise_lift_law",
                ValueRef.drive("cam_angle"),
                ValueRef.observable("follower", "origin_z"),
                _CAM_KNOTS,
                output_scale_ref=ValueRef.parameter("stroke"),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "parametric_cam_axis",
                (
                    LinearTerm(ValueRef.observable("cam", "origin_x")),
                    LinearTerm(ValueRef.parameter("scale"), -20.0),
                ),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "parametric_follower_axis",
                (
                    LinearTerm(ValueRef.observable("follower", "origin_x")),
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
            "family": "cam_follower",
            "behavior": "piecewise",
            "track": "functional-synthesis",
        },
    )
