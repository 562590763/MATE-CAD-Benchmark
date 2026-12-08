"""Compile multi-input cumulative translation mechanisms."""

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
    RequiredComponent,
    ValueRef,
)
from ..families.common import part_with_axis
from ..protocol import Candidate
from .serial import CompiledMutation

_STAGE_SPACING = 20.0


@dataclass(frozen=True)
class MultiInputSliderSpec:
    case_id: str
    input_count: int
    spacing_scale_default: float = 1.0
    spacing_scale_range: NumericRange = NumericRange(0.8, 1.3)

    def __post_init__(self) -> None:
        case_id = str(self.case_id).strip()
        if not case_id or any(character.isspace() for character in case_id):
            raise ValueError("case_id must be a non-empty identifier")
        if isinstance(self.input_count, bool) or not 2 <= self.input_count <= 6:
            raise ValueError("input_count must be between two and six")
        if not self.spacing_scale_range.contains(self.spacing_scale_default):
            raise ValueError("spacing_scale_default must lie inside spacing_scale_range")
        object.__setattr__(self, "case_id", case_id)

    @property
    def drive_names(self) -> tuple[str, ...]:
        return tuple(f"input_{index}" for index in range(1, self.input_count + 1))


@dataclass(frozen=True)
class CompiledMultiInputMechanism:
    spec: MultiInputSliderSpec
    contract: FunctionalContract
    candidate: Candidate


class CompiledMultiInputCandidate:
    def __init__(
        self,
        spec: MultiInputSliderSpec,
        *,
        drive_scales: Mapping[int, float] | None = None,
        freeze_spacing_scale: bool = False,
    ) -> None:
        self.spec = spec
        self.drive_scales = dict(drive_scales or {})
        self.freeze_spacing_scale = bool(freeze_spacing_scale)
        for drive_index, drive_scale in self.drive_scales.items():
            if drive_index < 1 or drive_index > spec.input_count:
                raise ValueError("drive_scales contains an unknown drive")
            if not math.isfinite(float(drive_scale)):
                raise ValueError("drive scales must be finite")

    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = (
            self.spec.spacing_scale_default
            if self.freeze_spacing_scale
            else float(parameters["spacing_scale"])
        )
        spacing = _STAGE_SPACING * scale
        base = scad.make_part_rpart(
            "base_part",
            scad.make_box_rsolid(8.0, 8.0, 4.0),
        )
        base = scad.add_connector_rpart(
            base,
            scad.make_placement_connector_rconnector(
                "stage_1_axis",
                scad.make_placement_rplacement(origin=(spacing, 0.0, 0.0)),
            ),
        )
        stages: list[tuple[str, scad.Part]] = []
        for stage_index in range(1, self.spec.input_count + 1):
            component_id = f"stage_{stage_index}"
            part = part_with_axis(
                f"{component_id}_part",
                scad.make_box_rsolid(8.0, 8.0, 6.0),
            )
            if stage_index < self.spec.input_count:
                part = scad.add_connector_rpart(
                    part,
                    scad.make_placement_connector_rconnector(
                        "next_axis",
                        scad.make_placement_rplacement(origin=(spacing, 0.0, 0.0)),
                    ),
                )
            stages.append((component_id, part))

        assembly = scad.make_assembly_rassembly(self.spec.case_id)
        assembly = scad.add_component_rassembly(
            assembly,
            base,
            "base",
            scad.identity_placement_rplacement(),
        )
        for component_id, part in stages:
            assembly = scad.add_component_rassembly(
                assembly,
                part,
                component_id,
                scad.identity_placement_rplacement(),
            )
        assembly = scad.ground_component_rassembly(assembly, "base")
        for stage_index, drive_name in enumerate(self.spec.drive_names, start=1):
            if stage_index == 1:
                parent_ref = scad.make_connector_ref_rconnectorref("base", "stage_1_axis")
            else:
                parent_ref = scad.make_connector_ref_rconnectorref(
                    f"stage_{stage_index - 1}",
                    "next_axis",
                )
            drive_value = float(drives[drive_name]) * float(self.drive_scales.get(stage_index, 1.0))
            assembly = scad.add_prismatic_constraint_rassembly(
                assembly,
                f"stage_{stage_index}_joint",
                parent_ref,
                scad.make_connector_ref_rconnectorref(f"stage_{stage_index}", "axis"),
                drive_distance=drive_value,
                distance_limit=scad.make_scalar_limit_rscalarlimit(-10.0, 10.0),
            )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)


def _compile_contract(spec: MultiInputSliderSpec) -> FunctionalContract:
    assertions: list[LinearAssertion] = []
    required_components = [RequiredComponent("base", "grounded support")]
    cumulative_drives: list[ValueRef] = []
    for stage_index, drive_name in enumerate(spec.drive_names, start=1):
        component_id = f"stage_{stage_index}"
        cumulative_drives.append(ValueRef.drive(drive_name))
        required_components.append(
            RequiredComponent(component_id, "independently driven cumulative stage")
        )
        assertions.append(
            LinearAssertion(
                f"{component_id}_cumulative_motion",
                (
                    LinearTerm(ValueRef.observable(component_id, "origin_z"), 1.0),
                    *(LinearTerm(drive, -1.0) for drive in cumulative_drives),
                ),
                tolerance=1e-6,
                description="stage position accumulates every upstream drive",
            )
        )
        assertions.append(
            LinearAssertion(
                f"{component_id}_parametric_spacing",
                (
                    LinearTerm(ValueRef.observable(component_id, "origin_x"), 1.0),
                    LinearTerm(
                        ValueRef.parameter("spacing_scale"),
                        -_STAGE_SPACING * stage_index,
                    ),
                ),
                tolerance=1e-6,
                description="lateral stage layout follows the exposed scale",
            )
        )
    return FunctionalContract(
        case_id=spec.case_id,
        description=(
            f"Generate a {spec.input_count}-input compound translation stage. Each "
            "output must accumulate all upstream commands and preserve parameterized "
            "stage spacing under independent and joint hidden drive sweeps."
        ),
        parameters=(
            ParameterSpec(
                "spacing_scale",
                spec.spacing_scale_default,
                spec.spacing_scale_range,
                "ratio",
            ),
        ),
        drives=tuple(
            DriveSpec(drive_name, 0.0, NumericRange(-8.0, 8.0), "mm")
            for drive_name in spec.drive_names
        ),
        required_components=tuple(required_components),
        required_constraint_kinds=("prismatic",),
        assertions=tuple(assertions),
        collision=CollisionPolicy(required=True),
        metadata={
            "track": "functional-synthesis",
            "generator": "multi-input-slider-grammar-v1",
            "topology": "multi_input_serial",
            "input_count": spec.input_count,
            "relation_kinds": ["prismatic"] * spec.input_count,
        },
    )


def compile_multi_input_mechanism(
    spec: MultiInputSliderSpec,
) -> CompiledMultiInputMechanism:
    return CompiledMultiInputMechanism(
        spec=spec,
        contract=_compile_contract(spec),
        candidate=CompiledMultiInputCandidate(spec),
    )


def enumerate_multi_input_mutations(
    spec: MultiInputSliderSpec,
) -> tuple[CompiledMutation, ...]:
    mutations: list[CompiledMutation] = []
    for drive_index in range(1, spec.input_count + 1):
        mutations.extend(
            (
                CompiledMutation(
                    f"input_{drive_index}_ignored",
                    "ignored_drive",
                    drive_index,
                    CompiledMultiInputCandidate(spec, drive_scales={drive_index: 0.0}),
                ),
                CompiledMutation(
                    f"input_{drive_index}_half_rate",
                    "wrong_local_ratio",
                    drive_index,
                    CompiledMultiInputCandidate(spec, drive_scales={drive_index: 0.5}),
                ),
            )
        )
    mutations.append(
        CompiledMutation(
            "frozen_spacing_scale",
            "ignored_parameter",
            None,
            CompiledMultiInputCandidate(spec, freeze_spacing_scale=True),
        )
    )
    return tuple(mutations)


def enumerate_multi_input_specs(
    input_counts: tuple[int, ...] = (2, 3, 4),
) -> tuple[MultiInputSliderSpec, ...]:
    return tuple(
        MultiInputSliderSpec(f"compiled_compound_slider_{input_count}_input", input_count)
        for input_count in input_counts
    )
