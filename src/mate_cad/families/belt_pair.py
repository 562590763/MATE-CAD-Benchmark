"""Parametric open-belt pulley benchmark family."""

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


class BeltPairCandidate:
    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        spacing_scale = float(parameters["spacing_scale"])
        input_angle = float(drives["input_angle"])
        driver_radius = 8.0
        driven_radius = 16.0
        center_distance = 40.0 * spacing_scale
        thickness = 4.0

        base = scad.make_part_rpart(
            "base_part",
            scad.make_box_rsolid(
                center_distance + 2.0 * driven_radius,
                2.2 * driven_radius,
                2.0,
                bottom_face_center=(center_distance / 2.0, 0.0, -2.0),
            ),
        )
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
            "driver_pulley", scad.make_cylinder_rsolid(driver_radius, thickness)
        )
        driven = part_with_axis(
            "driven_pulley", scad.make_cylinder_rsolid(driven_radius, thickness)
        )
        assembly = scad.make_assembly_rassembly("belt_pair")
        for component_id, part in (
            ("base", base),
            ("driver", driver),
            ("driven", driven),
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
        assembly = scad.add_belt_constraint_rassembly(
            assembly,
            "belt_coupling",
            scad.make_connector_ref_rconnectorref("driver", "axis"),
            scad.make_connector_ref_rconnectorref("driven", "axis"),
            pulley_radius_a=driver_radius,
            pulley_radius_b=driven_radius,
            phase_offset=0.0,
        )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)


def belt_pair_contract() -> FunctionalContract:
    return FunctionalContract(
        case_id="belt_pair_open_2to1",
        description=(
            "Generate an open-belt pulley pair whose output turns in the same "
            "direction at half speed while preserving a parameterized center distance."
        ),
        parameters=(ParameterSpec("spacing_scale", 1.0, NumericRange(0.9, 1.3), unit="ratio"),),
        drives=(DriveSpec("input_angle", 0.0, NumericRange(-80.0, 80.0), "degree"),),
        required_components=(
            RequiredComponent("base", "grounded support"),
            RequiredComponent("driver", "input pulley"),
            RequiredComponent("driven", "output pulley"),
        ),
        required_constraint_kinds=("revolute", "belt"),
        assertions=(
            LinearAssertion(
                "same_direction_two_to_one_motion",
                (
                    LinearTerm(ValueRef.observable("driven", "rotation_z_degrees"), 1.0),
                    LinearTerm(ValueRef.drive("input_angle"), -0.5),
                ),
                tolerance=1e-6,
            ),
            LinearAssertion(
                "parametric_center_distance",
                (
                    LinearTerm(ValueRef.observable("driven", "origin_x"), 1.0),
                    LinearTerm(ValueRef.parameter("spacing_scale"), -40.0),
                ),
                tolerance=1e-6,
            ),
        ),
        collision=CollisionPolicy(
            required=True,
            excluded_pairs=(("base", "driver"), ("base", "driven")),
        ),
        metadata={"family": "belt_pair", "track": "functional-synthesis"},
    )
