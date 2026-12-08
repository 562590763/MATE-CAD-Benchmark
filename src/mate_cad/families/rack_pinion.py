"""Rack-and-pinion family with parameter-drive product behavior."""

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
    PolynomialAssertion,
    ProductTerm,
    RequiredComponent,
    ValueRef,
)
from .common import part_with_axis


class RackPinionCandidate:
    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = float(parameters["scale"])
        input_angle = float(drives["input_angle"])
        pitch_radius = 8.0 * scale
        rack_axis_x = 18.0 * scale
        pinion_axis_x = rack_axis_x + pitch_radius + 4.0

        base = scad.make_part_rpart(
            "base_part",
            scad.make_box_rsolid(
                pinion_axis_x + pitch_radius + 10.0,
                30.0,
                2.0,
                bottom_face_center=((pinion_axis_x + pitch_radius) / 2.0, 0.0, -2.0),
            ),
        )
        for connector_id, x_value in (
            ("rack_axis", rack_axis_x),
            ("pinion_axis", pinion_axis_x),
        ):
            base = scad.add_connector_rpart(
                base,
                scad.make_placement_connector_rconnector(
                    connector_id,
                    scad.make_placement_rplacement(origin=(x_value, 0.0, 0.0)),
                ),
            )
        rack = part_with_axis(
            "rack_part",
            scad.make_box_rsolid(6.0, 6.0, 40.0),
        )
        pinion = part_with_axis(
            "pinion_part",
            scad.make_cylinder_rsolid(pitch_radius, 4.0),
        )
        assembly = scad.make_assembly_rassembly("rack_pinion")
        for component_id, part in (
            ("base", base),
            ("rack", rack),
            ("pinion", pinion),
        ):
            assembly = scad.add_component_rassembly(
                assembly,
                part,
                component_id,
                scad.identity_placement_rplacement(),
            )
        assembly = scad.ground_component_rassembly(assembly, "base")
        assembly = scad.add_prismatic_constraint_rassembly(
            assembly,
            "rack_slide",
            scad.make_connector_ref_rconnectorref("base", "rack_axis"),
            scad.make_connector_ref_rconnectorref("rack", "axis"),
            distance_limit=scad.make_scalar_limit_rscalarlimit(-20.0, 20.0),
        )
        assembly = scad.add_revolute_constraint_rassembly(
            assembly,
            "pinion_joint",
            scad.make_connector_ref_rconnectorref("base", "pinion_axis"),
            scad.make_connector_ref_rconnectorref("pinion", "axis"),
            drive_angle_degrees=input_angle,
            angle_limit=scad.make_scalar_limit_rscalarlimit(-60.0, 60.0),
        )
        assembly = scad.add_rack_pinion_constraint_rassembly(
            assembly,
            "rack_mesh",
            scad.make_connector_ref_rconnectorref("rack", "axis"),
            scad.make_connector_ref_rconnectorref("pinion", "axis"),
            pitch_radius=pitch_radius,
            phase_offset=0.0,
        )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)


def rack_pinion_contract() -> FunctionalContract:
    return FunctionalContract(
        case_id="rack_pinion_parametric_radius",
        description=(
            "Generate a rack-and-pinion mechanism whose rack displacement follows "
            "the pinion angle and a hidden-tested pitch-radius scale."
        ),
        parameters=(ParameterSpec("scale", 1.0, NumericRange(0.75, 1.4), unit="ratio"),),
        drives=(DriveSpec("input_angle", 0.0, NumericRange(-50.0, 50.0), "degree"),),
        required_components=(
            RequiredComponent("base", "grounded support"),
            RequiredComponent("rack", "linear output"),
            RequiredComponent("pinion", "rotary input"),
        ),
        required_constraint_kinds=("prismatic", "revolute", "rack_pinion"),
        assertions=(
            PolynomialAssertion(
                "angle_radius_to_displacement",
                (
                    ProductTerm((ValueRef.observable("rack", "origin_z"),), 1.0),
                    ProductTerm(
                        (ValueRef.drive("input_angle"), ValueRef.parameter("scale")),
                        8.0 * math.pi / 180.0,
                    ),
                ),
                tolerance=1e-6,
                description="rack_z + radians(input_angle) * 8 * scale == 0",
            ),
            LinearAssertion(
                "parametric_rack_axis",
                (
                    LinearTerm(ValueRef.observable("rack", "origin_x"), 1.0),
                    LinearTerm(ValueRef.parameter("scale"), -18.0),
                ),
                tolerance=1e-6,
            ),
        ),
        collision=CollisionPolicy(
            required=True,
            excluded_pairs=(("base", "rack"), ("base", "pinion")),
        ),
        metadata={"family": "rack_pinion", "track": "functional-synthesis"},
    )
