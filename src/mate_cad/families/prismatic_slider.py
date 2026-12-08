"""Parametric prismatic slider benchmark family."""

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
    RequiredComponent,
    ValueRef,
)
from .common import part_with_axis


class PrismaticSliderCandidate:
    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        offset_scale = float(parameters["offset_scale"])
        travel = float(drives["travel"])
        axis_x = 20.0 * offset_scale
        base = scad.make_part_rpart(
            "base_part",
            scad.make_box_rsolid(60.0, 30.0, 4.0, bottom_face_center=(30.0, 0.0, -4.0)),
        )
        base = scad.add_connector_rpart(
            base,
            scad.make_placement_connector_rconnector(
                "rail_axis",
                scad.make_placement_rplacement(origin=(axis_x, 0.0, 0.0)),
            ),
        )
        carriage = part_with_axis(
            "carriage_part",
            scad.make_box_rsolid(12.0, 12.0, 8.0),
        )
        assembly = scad.make_assembly_rassembly("prismatic_slider")
        assembly = scad.add_component_rassembly(
            assembly, base, "base", scad.identity_placement_rplacement()
        )
        assembly = scad.add_component_rassembly(
            assembly, carriage, "carriage", scad.identity_placement_rplacement()
        )
        assembly = scad.ground_component_rassembly(assembly, "base")
        assembly = scad.add_prismatic_constraint_rassembly(
            assembly,
            "slide_joint",
            scad.make_connector_ref_rconnectorref("base", "rail_axis"),
            scad.make_connector_ref_rconnectorref("carriage", "axis"),
            drive_distance=travel,
            distance_limit=scad.make_scalar_limit_rscalarlimit(0.0, 30.0),
        )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)


def prismatic_slider_contract() -> FunctionalContract:
    return FunctionalContract(
        case_id="prismatic_slider_offset_axis",
        description=(
            "Generate a carriage constrained to a parameterized rail axis. The "
            "carriage must reproduce the commanded travel without losing axis placement."
        ),
        parameters=(ParameterSpec("offset_scale", 1.0, NumericRange(0.7, 1.3), unit="ratio"),),
        drives=(DriveSpec("travel", 0.0, NumericRange(0.0, 30.0), "mm"),),
        required_components=(
            RequiredComponent("base", "grounded rail support"),
            RequiredComponent("carriage", "sliding output"),
        ),
        required_constraint_kinds=("prismatic",),
        assertions=(
            LinearAssertion(
                "commanded_travel",
                (
                    LinearTerm(ValueRef.observable("carriage", "origin_z"), 1.0),
                    LinearTerm(ValueRef.drive("travel"), -1.0),
                ),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "parametric_rail_offset",
                (
                    LinearTerm(ValueRef.observable("carriage", "origin_x"), 1.0),
                    LinearTerm(ValueRef.parameter("offset_scale"), -20.0),
                ),
                tolerance=1e-6,
            ),
        ),
        collision=CollisionPolicy(
            required=True,
            excluded_pairs=(("base", "carriage"),),
        ),
        metadata={"family": "prismatic_slider", "track": "functional-synthesis"},
    )
