"""Analytically posed slider-crank with a revolute-prismatic closure loop."""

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
from .four_bar import _link_part, _placement


def _x_axis_placement(origin: tuple[float, float, float]) -> scad.Placement:
    """A connector frame whose local z-axis is world +x."""

    return scad.make_placement_rplacement(
        origin=origin,
        x_axis=(0.0, 1.0, 0.0),
        y_axis=(0.0, 0.0, 1.0),
    )


class SliderCrankCandidate:
    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = float(parameters["scale"])
        input_angle_degrees = float(drives["input_angle"])
        input_angle = math.radians(input_angle_degrees)
        crank_length = 14.0 * scale
        rod_length = 42.0 * scale
        crank_end = (
            crank_length * math.cos(input_angle),
            crank_length * math.sin(input_angle),
        )
        radical = rod_length * rod_length - crank_end[1] * crank_end[1]
        if radical <= 0:
            raise ValueError("slider-crank configuration is singular")
        slider_x = crank_end[0] + math.sqrt(radical)
        slider_point = (slider_x, 0.0)
        rod_angle = math.atan2(
            slider_point[1] - crank_end[1],
            slider_point[0] - crank_end[0],
        )

        base = scad.make_part_rpart(
            "slider_crank_base",
            scad.make_box_rsolid(
                75.0 * scale,
                12.0 * scale,
                4.0 * scale,
                bottom_face_center=(30.0 * scale, 0.0, -4.0 * scale),
            ),
        )
        for connector in (
            scad.make_placement_connector_rconnector(
                "crank_pivot", scad.identity_placement_rplacement()
            ),
            scad.make_placement_connector_rconnector(
                "rail_axis", _x_axis_placement((0.0, 0.0, 0.0))
            ),
            scad.make_placement_connector_rconnector(
                "rail_limit",
                scad.make_placement_rplacement(origin=(60.0 * scale, 0.0, 0.0)),
            ),
        ):
            base = scad.add_connector_rpart(base, connector)

        crank = _link_part("crank_part", crank_length, 5.0 * scale, 4.0 * scale)
        rod = _link_part(
            "connecting_rod_part",
            rod_length,
            5.0 * scale,
            4.0 * scale,
            layer_z=4.0 * scale,
        )
        slider = scad.make_part_rpart(
            "slider_part",
            scad.make_box_rsolid(
                12.0 * scale,
                12.0 * scale,
                4.0 * scale,
                bottom_face_center=(0.0, 0.0, 0.0),
            ),
        )
        slider = scad.add_connector_rpart(
            slider,
            scad.make_placement_connector_rconnector("pin", scad.identity_placement_rplacement()),
        )
        slider = scad.add_connector_rpart(
            slider,
            scad.make_placement_connector_rconnector("axis", _x_axis_placement((0.0, 0.0, 0.0))),
        )

        assembly = scad.make_assembly_rassembly("slider_crank")
        assembly = scad.add_component_rassembly(
            assembly, base, "base", scad.identity_placement_rplacement()
        )
        assembly = scad.add_component_rassembly(
            assembly, crank, "crank", _placement((0.0, 0.0), input_angle)
        )
        assembly = scad.add_component_rassembly(
            assembly, rod, "rod", _placement(crank_end, rod_angle)
        )
        assembly = scad.add_component_rassembly(
            assembly,
            slider,
            "slider",
            scad.make_placement_rplacement(origin=(slider_x, 0.0, 0.0)),
        )
        assembly = scad.ground_component_rassembly(assembly, "base")
        for joint_id, left, left_connector, right, right_connector, drive in (
            (
                "crank_joint",
                "base",
                "crank_pivot",
                "crank",
                "start",
                input_angle_degrees,
            ),
            ("wrist_joint", "crank", "end", "rod", "start", None),
            ("slider_pin", "rod", "end", "slider", "pin", None),
        ):
            assembly = scad.add_revolute_constraint_rassembly(
                assembly,
                joint_id,
                scad.make_connector_ref_rconnectorref(left, left_connector),
                scad.make_connector_ref_rconnectorref(right, right_connector),
                drive_angle_degrees=drive,
            )
        assembly = scad.add_prismatic_constraint_rassembly(
            assembly,
            "rail_joint",
            scad.make_connector_ref_rconnectorref("base", "rail_axis"),
            scad.make_connector_ref_rconnectorref("slider", "axis"),
        )
        return assembly


def slider_crank_contract() -> FunctionalContract:
    rod_end_x = ValueRef.connector_observable("rod", "end", "origin_x")
    rod_end_y = ValueRef.connector_observable("rod", "end", "origin_y")
    slider_pin_x = ValueRef.connector_observable("slider", "pin", "origin_x")
    slider_pin_y = ValueRef.connector_observable("slider", "pin", "origin_y")
    return FunctionalContract(
        case_id="slider_crank_revolute_prismatic_loop",
        description=(
            "Generate a closed slider-crank mechanism. The crank follows the input, "
            "the connecting rod remains pinned to the carriage, and the carriage "
            "stays on its horizontal rail for hidden angles and scales."
        ),
        parameters=(ParameterSpec("scale", 1.0, NumericRange(0.75, 1.3), "ratio"),),
        drives=(DriveSpec("input_angle", 45.0, NumericRange(-50.0, 80.0), "degree"),),
        required_components=(
            RequiredComponent("base", "ground and rail"),
            RequiredComponent("crank", "input crank"),
            RequiredComponent("rod", "connecting rod"),
            RequiredComponent("slider", "linear output"),
        ),
        required_constraint_kinds=("revolute", "prismatic"),
        assertions=(
            LinearAssertion(
                "commanded_crank_angle",
                (
                    LinearTerm(ValueRef.observable("crank", "rotation_z_degrees")),
                    LinearTerm(ValueRef.drive("input_angle"), -1.0),
                ),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "rod_slider_closure_x",
                (LinearTerm(rod_end_x), LinearTerm(slider_pin_x, -1.0)),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "rod_slider_closure_y",
                (LinearTerm(rod_end_y), LinearTerm(slider_pin_y, -1.0)),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "rail_alignment",
                (LinearTerm(ValueRef.observable("slider", "origin_y")),),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "parametric_rail_length",
                (
                    LinearTerm(ValueRef.connector_observable("base", "rail_limit", "origin_x")),
                    LinearTerm(ValueRef.parameter("scale"), -60.0),
                ),
                tolerance=1e-6,
            ),
            PolynomialBoundAssertion(
                "positive_slider_extension",
                (
                    ProductTerm((ValueRef.observable("slider", "origin_x"),)),
                    ProductTerm((ValueRef.parameter("scale"),), -25.0),
                ),
                lower_bound=0.0,
                tolerance=1e-6,
            ),
        ),
        collision=CollisionPolicy(
            required=True,
            excluded_pairs=(
                ("base", "crank"),
                ("crank", "rod"),
                ("rod", "slider"),
                ("base", "slider"),
            ),
        ),
        metadata={
            "family": "slider_crank",
            "topology": "closed_loop",
            "track": "functional-synthesis",
        },
    )
