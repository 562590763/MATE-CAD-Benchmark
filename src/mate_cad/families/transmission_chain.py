"""Composed three-rotor transmission families for topology holdout pilots."""

from __future__ import annotations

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
    ProductTerm,
    RequiredComponent,
    ValueRef,
)
from .common import part_with_axis


@dataclass(frozen=True)
class _ChainDefinition:
    first_kind: str
    second_kind: str


class TransmissionChainCandidate:
    definition: _ChainDefinition

    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = float(parameters["layout_scale"])
        ratio = float(parameters["output_ratio"])
        input_angle = float(drives["input_angle"])
        radii = (8.0 * scale, 10.0 * scale, 8.0 * ratio * scale)
        direction_one = -1.0 if self.definition.first_kind == "gear" else 1.0
        intermediate_angle = direction_one * radii[0] / radii[1] * input_angle

        x_driver = 15.0 * scale
        if self.definition.first_kind == "gear":
            x_intermediate = x_driver + radii[0] + radii[1]
        else:
            x_intermediate = 55.0 * scale
        if self.definition.second_kind == "gear":
            x_output = x_intermediate + radii[1] + radii[2]
        else:
            x_output = x_intermediate + 45.0 * scale

        base = scad.make_part_rpart(
            "base_part",
            scad.make_box_rsolid(
                x_output + radii[2] + 15.0 * scale,
                2.4 * max(radii),
                4.0 * scale,
                bottom_face_center=(
                    0.5 * (x_output + radii[2] + 15.0 * scale),
                    0.0,
                    -4.0 * scale,
                ),
            ),
        )
        for connector_id, x_value in (
            ("driver_axis", x_driver),
            ("intermediate_axis", x_intermediate),
            ("output_axis", x_output),
        ):
            base = scad.add_connector_rpart(
                base,
                scad.make_placement_connector_rconnector(
                    connector_id,
                    scad.make_placement_rplacement(origin=(x_value, 0.0, 0.0)),
                ),
            )

        rotor_parts = tuple(
            part_with_axis(
                f"{component_id}_part",
                scad.make_cylinder_rsolid(radius, 6.0 * scale),
            )
            for component_id, radius in zip(
                ("driver", "intermediate", "output"), radii, strict=True
            )
        )
        assembly = scad.make_assembly_rassembly("transmission_chain")
        assembly = scad.add_component_rassembly(
            assembly, base, "base", scad.identity_placement_rplacement()
        )
        for component_id, part in zip(
            ("driver", "intermediate", "output"), rotor_parts, strict=True
        ):
            assembly = scad.add_component_rassembly(
                assembly, part, component_id, scad.identity_placement_rplacement()
            )
        assembly = scad.ground_component_rassembly(assembly, "base")
        for component_id, drive in (
            ("driver", input_angle),
            ("intermediate", intermediate_angle),
            ("output", None),
        ):
            assembly = scad.add_revolute_constraint_rassembly(
                assembly,
                f"{component_id}_joint",
                scad.make_connector_ref_rconnectorref("base", f"{component_id}_axis"),
                scad.make_connector_ref_rconnectorref(component_id, "axis"),
                drive_angle_degrees=drive,
                angle_limit=scad.make_scalar_limit_rscalarlimit(-120.0, 120.0),
            )
        assembly = self._add_coupling(
            assembly,
            "stage_one",
            "driver",
            "intermediate",
            radii[0],
            radii[1],
            self.definition.first_kind,
        )
        assembly = self._add_coupling(
            assembly,
            "stage_two",
            "intermediate",
            "output",
            radii[1],
            radii[2],
            self.definition.second_kind,
        )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)

    @staticmethod
    def _add_coupling(
        assembly: scad.Assembly,
        constraint_id: str,
        left: str,
        right: str,
        radius_left: float,
        radius_right: float,
        kind: str,
    ) -> scad.Assembly:
        left_ref = scad.make_connector_ref_rconnectorref(left, "axis")
        right_ref = scad.make_connector_ref_rconnectorref(right, "axis")
        if kind == "gear":
            return scad.add_gear_constraint_rassembly(
                assembly,
                constraint_id,
                left_ref,
                right_ref,
                pitch_radius_a=radius_left,
                pitch_radius_b=radius_right,
                phase_offset=0.0,
            )
        return scad.add_belt_constraint_rassembly(
            assembly,
            constraint_id,
            left_ref,
            right_ref,
            pulley_radius_a=radius_left,
            pulley_radius_b=radius_right,
            phase_offset=0.0,
        )


class GearTrainCandidate(TransmissionChainCandidate):
    definition = _ChainDefinition("gear", "gear")


class BeltTrainCandidate(TransmissionChainCandidate):
    definition = _ChainDefinition("belt", "belt")


class GearBeltTrainCandidate(TransmissionChainCandidate):
    definition = _ChainDefinition("gear", "belt")


class BeltGearTrainCandidate(TransmissionChainCandidate):
    definition = _ChainDefinition("belt", "gear")


def _contract(case_id: str, first_kind: str, second_kind: str) -> FunctionalContract:
    first_sign = -1.0 if first_kind == "gear" else 1.0
    output_sign = first_sign * (-1.0 if second_kind == "gear" else 1.0)
    return FunctionalContract(
        case_id=case_id,
        description=(
            f"Generate a two-stage {first_kind}-to-{second_kind} transmission. "
            "The intermediate and output rotors must preserve the exact composed "
            "transmission law after hidden ratio and layout changes."
        ),
        parameters=(
            ParameterSpec("layout_scale", 1.0, NumericRange(0.85, 1.2), "ratio"),
            ParameterSpec("output_ratio", 2.0, NumericRange(1.5, 2.5), "ratio"),
        ),
        drives=(DriveSpec("input_angle", 0.0, NumericRange(-60.0, 60.0), "degree"),),
        required_components=(
            RequiredComponent("base", "grounded support"),
            RequiredComponent("driver", "input rotor"),
            RequiredComponent("intermediate", "stage coupling rotor"),
            RequiredComponent("output", "output rotor"),
        ),
        required_constraint_kinds=("revolute", first_kind, second_kind),
        assertions=(
            LinearAssertion(
                "intermediate_stage_motion",
                (
                    LinearTerm(ValueRef.observable("intermediate", "rotation_z_degrees"), 1.0),
                    LinearTerm(ValueRef.drive("input_angle"), -0.8 * first_sign),
                ),
                tolerance=1e-6,
            ),
            PolynomialAssertion(
                "composed_output_motion",
                (
                    ProductTerm(
                        (
                            ValueRef.observable("output", "rotation_z_degrees"),
                            ValueRef.parameter("output_ratio"),
                        ),
                        1.0,
                    ),
                    ProductTerm((ValueRef.drive("input_angle"),), -output_sign),
                ),
                tolerance=1e-6,
                description="output_ratio * output_angle == signed input_angle",
            ),
        ),
        collision=CollisionPolicy(
            required=True,
            excluded_pairs=(
                ("base", "driver"),
                ("base", "intermediate"),
                ("base", "output"),
            ),
        ),
        metadata={
            "family": "transmission_chain",
            "first_stage": first_kind,
            "second_stage": second_kind,
            "track": "functional-synthesis",
        },
    )


def gear_train_contract() -> FunctionalContract:
    return _contract("gear_train_two_stage_variable_ratio", "gear", "gear")


def belt_train_contract() -> FunctionalContract:
    return _contract("belt_train_two_stage_variable_ratio", "belt", "belt")


def gear_belt_train_contract() -> FunctionalContract:
    return _contract("gear_belt_composed_variable_ratio", "gear", "belt")


def belt_gear_train_contract() -> FunctionalContract:
    return _contract("belt_gear_composed_variable_ratio", "belt", "gear")
