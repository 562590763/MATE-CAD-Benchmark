"""Analytically posed four-bar linkage with independently checked loop constraints."""

from __future__ import annotations

import math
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
    PolynomialBoundAssertion,
    ProductTerm,
    RequiredComponent,
    ValueRef,
)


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
    along = (radius_one * radius_one - radius_two * radius_two + distance * distance) / (
        2.0 * distance
    )
    height_squared = radius_one * radius_one - along * along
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


class FourBarCandidate:
    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = float(parameters["scale"])
        input_angle_degrees = float(drives["input_angle"])
        input_angle = math.radians(input_angle_degrees)
        crank_length = 15.0 * scale
        coupler_length = 35.0 * scale
        rocker_length = 30.0 * scale
        ground_length = 45.0 * scale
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
        assembly = scad.make_assembly_rassembly("four_bar")
        assembly = scad.add_component_rassembly(
            assembly, base, "base", scad.identity_placement_rplacement()
        )
        for component_id in ("crank", "coupler", "rocker"):
            assembly = scad.add_component_rassembly(
                assembly,
                parts[component_id],
                component_id,
                placements[component_id],
            )
        assembly = scad.ground_component_rassembly(assembly, "base")
        joints = (
            ("joint_a", "base", "pivot_a", "crank", "start", input_angle_degrees),
            ("joint_b", "crank", "end", "coupler", "start", None),
            ("joint_c", "coupler", "end", "rocker", "end", None),
            ("joint_d", "base", "pivot_d", "rocker", "start", None),
        )
        for joint_id, left, left_connector, right, right_connector, drive in joints:
            assembly = scad.add_revolute_constraint_rassembly(
                assembly,
                joint_id,
                scad.make_connector_ref_rconnectorref(left, left_connector),
                scad.make_connector_ref_rconnectorref(right, right_connector),
                drive_angle_degrees=drive,
            )
        # SimpleCADAPI cannot actively solve a closed loop. The analytic pose is
        # returned with all four real constraints attached; the backend measures
        # every residual independently instead of trusting the analytic solver.
        return assembly


def four_bar_contract() -> FunctionalContract:
    crank_rotation = ValueRef.observable("crank", "rotation_z_degrees")
    coupler_end_x = ValueRef.connector_observable("coupler", "end", "origin_x")
    coupler_end_y = ValueRef.connector_observable("coupler", "end", "origin_y")
    rocker_end_x = ValueRef.connector_observable("rocker", "end", "origin_x")
    rocker_end_y = ValueRef.connector_observable("rocker", "end", "origin_y")
    ground_pivot_x = ValueRef.connector_observable("base", "pivot_d", "origin_x")
    return FunctionalContract(
        case_id="four_bar_upper_branch_closed_loop",
        description=(
            "Generate a closed-loop four-bar linkage on the upper assembly branch. "
            "The crank follows the commanded angle while all four revolute pivots "
            "remain closed after hidden scale and angle interventions."
        ),
        parameters=(ParameterSpec("scale", 1.0, NumericRange(0.75, 1.3), "ratio"),),
        drives=(DriveSpec("input_angle", 60.0, NumericRange(20.0, 100.0), "degree"),),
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
                    LinearTerm(crank_rotation, 1.0),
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
                    LinearTerm(ground_pivot_x, 1.0),
                    LinearTerm(ValueRef.parameter("scale"), -45.0),
                ),
                tolerance=1e-6,
            ),
            PolynomialBoundAssertion(
                "upper_assembly_branch",
                (
                    ProductTerm((coupler_end_y,), 1.0),
                    ProductTerm((ValueRef.parameter("scale"),), -5.0),
                ),
                lower_bound=0.0,
                tolerance=1e-6,
                description="moving pivot C remains above 5 * scale",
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
            "family": "four_bar",
            "topology": "closed_loop",
            "track": "functional-synthesis",
        },
    )
