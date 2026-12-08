"""Two-input serial compound-slider benchmark family."""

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


class CompoundSliderCandidate:
    """Known-correct two-drive serial translation stage."""

    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        spacing_scale = float(parameters["spacing_scale"])
        coarse_travel = float(drives["coarse_travel"])
        fine_travel = float(drives["fine_travel"])
        stage_spacing = 20.0 * spacing_scale

        base = scad.make_part_rpart("base_part", scad.make_box_rsolid(8.0, 8.0, 4.0))
        base = scad.add_connector_rpart(
            base,
            scad.make_placement_connector_rconnector(
                "coarse_axis",
                scad.make_placement_rplacement(origin=(stage_spacing, 0.0, 0.0)),
            ),
        )
        coarse = part_with_axis("coarse_part", scad.make_box_rsolid(8.0, 8.0, 6.0))
        coarse = scad.add_connector_rpart(
            coarse,
            scad.make_placement_connector_rconnector(
                "fine_axis",
                scad.make_placement_rplacement(origin=(stage_spacing, 0.0, 0.0)),
            ),
        )
        fine = part_with_axis("fine_part", scad.make_box_rsolid(8.0, 8.0, 6.0))

        assembly = scad.make_assembly_rassembly("compound_slider")
        for component_id, part in (("base", base), ("coarse", coarse), ("fine", fine)):
            assembly = scad.add_component_rassembly(
                assembly,
                part,
                component_id=component_id,
                placement=scad.identity_placement_rplacement(),
            )
        assembly = scad.ground_component_rassembly(assembly, "base")
        assembly = scad.add_prismatic_constraint_rassembly(
            assembly,
            "coarse_joint",
            scad.make_connector_ref_rconnectorref("base", "coarse_axis"),
            scad.make_connector_ref_rconnectorref("coarse", "axis"),
            drive_distance=coarse_travel,
            distance_limit=scad.make_scalar_limit_rscalarlimit(0.0, 20.0),
        )
        assembly = scad.add_prismatic_constraint_rassembly(
            assembly,
            "fine_joint",
            scad.make_connector_ref_rconnectorref("coarse", "fine_axis"),
            scad.make_connector_ref_rconnectorref("fine", "axis"),
            drive_distance=fine_travel,
            distance_limit=scad.make_scalar_limit_rscalarlimit(0.0, 10.0),
        )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)


def compound_slider_contract() -> FunctionalContract:
    return FunctionalContract(
        case_id="compound_slider_two_input",
        description=(
            "Generate a two-input serial compound slider. The coarse stage follows its "
            "drive, while the fine output accumulates both commanded translations and "
            "preserves a parameterized lateral stage spacing."
        ),
        parameters=(ParameterSpec("spacing_scale", 1.0, NumericRange(0.8, 1.3), unit="ratio"),),
        drives=(
            DriveSpec("coarse_travel", 0.0, NumericRange(0.0, 20.0), "mm"),
            DriveSpec("fine_travel", 0.0, NumericRange(0.0, 10.0), "mm"),
        ),
        required_components=(
            RequiredComponent("base", "grounded support"),
            RequiredComponent("coarse", "coarse translation stage"),
            RequiredComponent("fine", "fine output stage"),
        ),
        required_constraint_kinds=("prismatic",),
        assertions=(
            LinearAssertion(
                "coarse_command",
                (
                    LinearTerm(ValueRef.observable("coarse", "origin_z")),
                    LinearTerm(ValueRef.drive("coarse_travel"), -1.0),
                ),
            ),
            LinearAssertion(
                "accumulated_two_input_motion",
                (
                    LinearTerm(ValueRef.observable("fine", "origin_z")),
                    LinearTerm(ValueRef.drive("coarse_travel"), -1.0),
                    LinearTerm(ValueRef.drive("fine_travel"), -1.0),
                ),
            ),
            LinearAssertion(
                "parametric_stage_spacing",
                (
                    LinearTerm(ValueRef.observable("fine", "origin_x")),
                    LinearTerm(ValueRef.parameter("spacing_scale"), -40.0),
                ),
            ),
        ),
        collision=CollisionPolicy(required=True),
        metadata={
            "family": "compound_slider",
            "track": "functional-synthesis",
            "input_count": 2,
        },
    )
