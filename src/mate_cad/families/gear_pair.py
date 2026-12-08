"""Parametric external gear-pair benchmark family."""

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


class GearPairCandidate:
    """Known-correct procedural candidate used to validate the benchmark itself."""

    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = float(parameters["scale"])
        input_angle = float(drives["input_angle"])
        driver_radius = 10.0 * scale
        driven_radius = 20.0 * scale
        center_distance = driver_radius + driven_radius
        thickness = 4.0 * scale

        base_body = scad.make_box_rsolid(
            center_distance + 2.0 * driven_radius,
            2.2 * driven_radius,
            max(1.0, 0.5 * thickness),
            bottom_face_center=(center_distance / 2.0, 0.0, -max(1.0, 0.5 * thickness)),
        )
        base = scad.make_part_rpart("base_part", base_body)
        base = scad.add_connector_rpart(
            base,
            scad.make_placement_connector_rconnector(
                "driver_axis", scad.identity_placement_rplacement()
            ),
        )
        base = scad.add_connector_rpart(
            base,
            scad.make_placement_connector_rconnector(
                "driven_axis",
                scad.make_placement_rplacement(origin=(center_distance, 0.0, 0.0)),
            ),
        )
        driver = part_with_axis(
            "driver_part",
            scad.make_cylinder_rsolid(driver_radius, thickness),
        )
        driven = part_with_axis(
            "driven_part",
            scad.make_cylinder_rsolid(driven_radius, thickness),
        )

        assembly = scad.make_assembly_rassembly("gear_pair")
        for component_id, part in (
            ("base", base),
            ("driver", driver),
            ("driven", driven),
        ):
            assembly = scad.add_component_rassembly(
                assembly,
                part,
                component_id=component_id,
                placement=scad.identity_placement_rplacement(),
            )
        assembly = scad.ground_component_rassembly(assembly, "base")
        assembly = scad.add_revolute_constraint_rassembly(
            assembly,
            "driver_joint",
            scad.make_connector_ref_rconnectorref("base", "driver_axis"),
            scad.make_connector_ref_rconnectorref("driver", "axis"),
            drive_angle_degrees=input_angle,
            angle_limit=scad.make_scalar_limit_rscalarlimit(-90.0, 90.0),
        )
        assembly = scad.add_revolute_constraint_rassembly(
            assembly,
            "driven_joint",
            scad.make_connector_ref_rconnectorref("base", "driven_axis"),
            scad.make_connector_ref_rconnectorref("driven", "axis"),
            angle_limit=scad.make_scalar_limit_rscalarlimit(-90.0, 90.0),
        )
        assembly = scad.add_gear_constraint_rassembly(
            assembly,
            "gear_mesh",
            scad.make_connector_ref_rconnectorref("driver", "axis"),
            scad.make_connector_ref_rconnectorref("driven", "axis"),
            pitch_radius_a=driver_radius,
            pitch_radius_b=driven_radius,
            phase_offset=0.0,
        )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)


def gear_pair_contract() -> FunctionalContract:
    return FunctionalContract(
        case_id="gear_pair_external_2to1",
        description=(
            "Generate a parametric external gear pair. The driven gear rotates in "
            "the opposite direction at half the input angle, and its axis separation "
            "scales with the exposed design parameter."
        ),
        parameters=(ParameterSpec("scale", 1.0, NumericRange(0.8, 1.4), unit="ratio"),),
        drives=(DriveSpec("input_angle", 0.0, NumericRange(-80.0, 80.0), unit="degree"),),
        required_components=(
            RequiredComponent("base", "grounded support"),
            RequiredComponent("driver", "input gear"),
            RequiredComponent("driven", "output gear"),
        ),
        required_constraint_kinds=("revolute", "gear"),
        assertions=(
            LinearAssertion(
                "inverse_two_to_one_motion",
                terms=(
                    LinearTerm(ValueRef.observable("driven", "rotation_z_degrees"), 1.0),
                    LinearTerm(ValueRef.drive("input_angle"), 0.5),
                ),
                tolerance=1e-6,
                description="output_angle + 0.5 * input_angle == 0",
            ),
            LinearAssertion(
                "parametric_axis_separation",
                terms=(
                    LinearTerm(ValueRef.observable("driven", "origin_x"), 1.0),
                    LinearTerm(ValueRef.parameter("scale"), -30.0),
                ),
                tolerance=1e-6,
                description="driven_axis_x == 30 * scale",
            ),
        ),
        collision=CollisionPolicy(
            required=True,
            excluded_pairs=(("base", "driver"), ("base", "driven")),
        ),
        metadata={"family": "gear_pair", "track": "functional-synthesis"},
    )
