"""Compile typed serial mechanism graphs into gold builders and test contracts.

The compiler is deliberately deterministic and model-free.  A stage graph is
the single source of truth for the natural-language task, parameter schema,
reference assembly, kinematic oracle, and difficulty metadata.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import simplecadapi as scad

from ..contracts import (
    CollisionPolicy,
    DriveSpec,
    FunctionalContract,
    NumericRange,
    ParameterSpec,
    PolynomialAssertion,
    ProductTerm,
    RequiredComponent,
    ValueRef,
)
from ..families.common import part_with_axis
from ..protocol import Candidate

StageKind = Literal["gear", "belt", "rack_pinion"]
_ROTARY_KINDS = frozenset({"gear", "belt"})
_PITCH_RADIUS_FACTOR = 6.0


@dataclass(frozen=True)
class StageSpec:
    """One directed transmission relation in a serial mechanism graph."""

    kind: StageKind
    ratio_parameter: str
    default_ratio: float = 1.6
    ratio_range: NumericRange = NumericRange(1.2, 2.4)

    def __post_init__(self) -> None:
        if self.kind not in {*_ROTARY_KINDS, "rack_pinion"}:
            raise ValueError(f"unsupported stage kind: {self.kind}")
        ratio_parameter = str(self.ratio_parameter).strip()
        if not ratio_parameter or any(character.isspace() for character in ratio_parameter):
            raise ValueError("ratio_parameter must be a non-empty identifier without spaces")
        default_ratio = float(self.default_ratio)
        if not self.ratio_range.contains(default_ratio):
            raise ValueError("default_ratio must lie inside ratio_range")
        object.__setattr__(self, "ratio_parameter", ratio_parameter)
        object.__setattr__(self, "default_ratio", default_ratio)


@dataclass(frozen=True)
class SerialMechanismSpec:
    """A compilable serial graph beginning at one driven rotary component."""

    case_id: str
    stages: tuple[StageSpec, ...]
    layout_scale_default: float = 1.0
    layout_scale_range: NumericRange = NumericRange(0.8, 1.25)

    def __post_init__(self) -> None:
        case_id = str(self.case_id).strip()
        if not case_id or any(character.isspace() for character in case_id):
            raise ValueError("case_id must be a non-empty identifier without spaces")
        stages = tuple(self.stages)
        if not stages:
            raise ValueError("a serial mechanism requires at least one stage")
        rack_indices = [index for index, stage in enumerate(stages) if stage.kind == "rack_pinion"]
        if rack_indices and rack_indices != [len(stages) - 1]:
            raise ValueError("rack_pinion may appear at most once and only as the terminal stage")
        ratio_names = [stage.ratio_parameter for stage in stages]
        if len(ratio_names) != len(set(ratio_names)):
            raise ValueError("stage ratio parameters must be unique")
        if not self.layout_scale_range.contains(self.layout_scale_default):
            raise ValueError("layout_scale_default must lie inside layout_scale_range")
        object.__setattr__(self, "case_id", case_id)
        object.__setattr__(self, "stages", stages)

    @property
    def stage_kinds(self) -> tuple[StageKind, ...]:
        return tuple(stage.kind for stage in self.stages)

    @property
    def rotary_depth(self) -> int:
        return sum(stage.kind in _ROTARY_KINDS for stage in self.stages)

    @property
    def changes_motion_domain(self) -> bool:
        return self.stages[-1].kind == "rack_pinion"

    @property
    def sign_reversals(self) -> int:
        return sum(stage.kind == "gear" for stage in self.stages)


@dataclass(frozen=True)
class CompiledSerialMechanism:
    """All artifacts produced from one source mechanism graph."""

    spec: SerialMechanismSpec
    contract: FunctionalContract
    candidate: Candidate


@dataclass(frozen=True)
class CompiledMutation:
    """One automatically derived fault and its executable candidate."""

    mutation_id: str
    fault_class: str
    stage_index: int | None
    candidate: Candidate


class CompiledSerialCandidate:
    """Generic gold builder driven entirely by a :class:`SerialMechanismSpec`."""

    def __init__(
        self,
        spec: SerialMechanismSpec,
        *,
        drive_scale: float = 1.0,
        frozen_ratio_parameters: frozenset[str] = frozenset(),
        stage_ratio_scales: Mapping[int, float] | None = None,
        freeze_layout_scale: bool = False,
    ) -> None:
        self.spec = spec
        self.drive_scale = float(drive_scale)
        self.frozen_ratio_parameters = frozenset(frozen_ratio_parameters)
        self.stage_ratio_scales = dict(stage_ratio_scales or {})
        self.freeze_layout_scale = bool(freeze_layout_scale)
        if not math.isfinite(self.drive_scale):
            raise ValueError("drive_scale must be finite")
        valid_ratio_names = {stage.ratio_parameter for stage in spec.stages}
        if not self.frozen_ratio_parameters <= valid_ratio_names:
            raise ValueError("frozen_ratio_parameters contains an unknown parameter")
        for stage_index, ratio_scale in self.stage_ratio_scales.items():
            if stage_index < 1 or stage_index > len(spec.stages):
                raise ValueError("stage_ratio_scales contains an unknown stage")
            if not math.isfinite(float(ratio_scale)) or float(ratio_scale) <= 0.0:
                raise ValueError("stage ratio scales must be finite and positive")

    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = (
            self.spec.layout_scale_default
            if self.freeze_layout_scale
            else float(parameters["layout_scale"])
        )
        input_angle = self.drive_scale * float(drives["input_angle"])
        rotor_ids = ["driver"]
        rotor_radii = [8.0 * scale]
        rotor_x = [15.0 * scale]
        rotor_angles = [input_angle]
        terminal_rack: tuple[str, float, float] | None = None

        for stage_index, stage in enumerate(self.spec.stages, start=1):
            ratio = (
                stage.default_ratio
                if stage.ratio_parameter in self.frozen_ratio_parameters
                else float(parameters[stage.ratio_parameter])
            )
            if stage.kind == "rack_pinion":
                pitch_radius = _PITCH_RADIUS_FACTOR * scale * ratio
                rack_x = rotor_x[-1] + rotor_radii[-1] + pitch_radius + 8.0 * scale
                terminal_rack = (f"output_{stage_index}", rack_x, pitch_radius)
                continue
            child_radius = rotor_radii[-1] * ratio
            clearance = 0.0 if stage.kind == "gear" else 20.0 * scale
            child_x = rotor_x[-1] + rotor_radii[-1] + child_radius + clearance
            rotor_ids.append(f"output_{stage_index}")
            rotor_radii.append(child_radius)
            rotor_x.append(child_x)
            direction = -1.0 if stage.kind == "gear" else 1.0
            rotor_angles.append(direction * rotor_angles[-1] / ratio)

        rightmost = max(
            [x_value + radius for x_value, radius in zip(rotor_x, rotor_radii, strict=True)]
            + ([] if terminal_rack is None else [terminal_rack[1] + terminal_rack[2]])
        )
        maximum_radius = max(rotor_radii + ([] if terminal_rack is None else [terminal_rack[2]]))
        base = scad.make_part_rpart(
            "base_part",
            scad.make_box_rsolid(
                rightmost + 15.0 * scale,
                2.5 * maximum_radius,
                4.0 * scale,
                bottom_face_center=(0.5 * (rightmost + 15.0 * scale), 0.0, -4.0 * scale),
            ),
        )
        for component_id, x_value in zip(rotor_ids, rotor_x, strict=True):
            base = scad.add_connector_rpart(
                base,
                scad.make_placement_connector_rconnector(
                    f"{component_id}_axis",
                    scad.make_placement_rplacement(origin=(x_value, 0.0, 0.0)),
                ),
            )
        if terminal_rack is not None:
            base = scad.add_connector_rpart(
                base,
                scad.make_placement_connector_rconnector(
                    f"{terminal_rack[0]}_axis",
                    scad.make_placement_rplacement(origin=(terminal_rack[1], 0.0, 0.0)),
                ),
            )

        assembly = scad.make_assembly_rassembly(self.spec.case_id)
        assembly = scad.add_component_rassembly(
            assembly,
            base,
            "base",
            scad.identity_placement_rplacement(),
        )
        for component_id, radius in zip(rotor_ids, rotor_radii, strict=True):
            rotor = part_with_axis(
                f"{component_id}_part",
                scad.make_cylinder_rsolid(radius, 6.0 * scale),
            )
            assembly = scad.add_component_rassembly(
                assembly,
                rotor,
                component_id,
                scad.identity_placement_rplacement(),
            )
        if terminal_rack is not None:
            rack = part_with_axis(
                f"{terminal_rack[0]}_part",
                scad.make_box_rsolid(6.0 * scale, 6.0 * scale, 70.0 * scale),
            )
            assembly = scad.add_component_rassembly(
                assembly,
                rack,
                terminal_rack[0],
                scad.identity_placement_rplacement(),
            )
        assembly = scad.ground_component_rassembly(assembly, "base")

        for component_id, angle in zip(rotor_ids, rotor_angles, strict=True):
            assembly = scad.add_revolute_constraint_rassembly(
                assembly,
                f"{component_id}_joint",
                scad.make_connector_ref_rconnectorref("base", f"{component_id}_axis"),
                scad.make_connector_ref_rconnectorref(component_id, "axis"),
                drive_angle_degrees=angle,
                angle_limit=scad.make_scalar_limit_rscalarlimit(-180.0, 180.0),
            )
        if terminal_rack is not None:
            assembly = scad.add_prismatic_constraint_rassembly(
                assembly,
                "terminal_slide",
                scad.make_connector_ref_rconnectorref("base", f"{terminal_rack[0]}_axis"),
                scad.make_connector_ref_rconnectorref(terminal_rack[0], "axis"),
                distance_limit=scad.make_scalar_limit_rscalarlimit(
                    -80.0 * scale,
                    80.0 * scale,
                ),
            )

        parent_id = "driver"
        parent_radius = rotor_radii[0]
        rotor_cursor = 1
        for stage_index, stage in enumerate(self.spec.stages, start=1):
            kinematic_ratio_scale = float(self.stage_ratio_scales.get(stage_index, 1.0))
            parent_ref = scad.make_connector_ref_rconnectorref(parent_id, "axis")
            child_id = f"output_{stage_index}"
            child_ref = scad.make_connector_ref_rconnectorref(child_id, "axis")
            if stage.kind == "gear":
                child_radius = rotor_radii[rotor_cursor]
                assembly = scad.add_gear_constraint_rassembly(
                    assembly,
                    f"stage_{stage_index}",
                    parent_ref,
                    child_ref,
                    pitch_radius_a=parent_radius,
                    pitch_radius_b=child_radius * kinematic_ratio_scale,
                    phase_offset=0.0,
                )
                parent_id = child_id
                parent_radius = child_radius
                rotor_cursor += 1
            elif stage.kind == "belt":
                child_radius = rotor_radii[rotor_cursor]
                assembly = scad.add_belt_constraint_rassembly(
                    assembly,
                    f"stage_{stage_index}",
                    parent_ref,
                    child_ref,
                    pulley_radius_a=parent_radius,
                    pulley_radius_b=child_radius * kinematic_ratio_scale,
                    phase_offset=0.0,
                )
                parent_id = child_id
                parent_radius = child_radius
                rotor_cursor += 1
            else:
                assert terminal_rack is not None
                assembly = scad.add_rack_pinion_constraint_rassembly(
                    assembly,
                    f"stage_{stage_index}",
                    child_ref,
                    parent_ref,
                    pitch_radius=terminal_rack[2] * kinematic_ratio_scale,
                    phase_offset=0.0,
                )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)


def _compile_contract(spec: SerialMechanismSpec) -> FunctionalContract:
    parameters = [
        ParameterSpec(
            "layout_scale",
            spec.layout_scale_default,
            spec.layout_scale_range,
            "ratio",
        )
    ]
    parameters.extend(
        ParameterSpec(stage.ratio_parameter, stage.default_ratio, stage.ratio_range, "ratio")
        for stage in spec.stages
    )
    required_components = [RequiredComponent("base", "grounded support")]
    required_components.append(RequiredComponent("driver", "rotary input"))
    assertions: list[PolynomialAssertion] = []
    cumulative_ratios: list[ValueRef] = []
    cumulative_sign = 1.0
    assertions.append(
        PolynomialAssertion(
            "driver_layout_x",
            (
                ProductTerm((ValueRef.observable("driver", "origin_x"),), 1.0),
                ProductTerm((ValueRef.parameter("layout_scale"),), -15.0),
            ),
            tolerance=1e-6,
            description="driver centerline follows the declared layout scale",
        )
    )
    parent_id = "driver"

    for stage_index, stage in enumerate(spec.stages, start=1):
        output_id = f"output_{stage_index}"
        cumulative_ratios.append(ValueRef.parameter(stage.ratio_parameter))
        previous_ratios = tuple(cumulative_ratios[:-1])
        layout_terms = [
            ProductTerm((ValueRef.observable(output_id, "origin_x"),), 1.0),
            ProductTerm((ValueRef.observable(parent_id, "origin_x"),), -1.0),
            ProductTerm(
                (ValueRef.parameter("layout_scale"), *previous_ratios),
                -8.0,
            ),
        ]
        if stage.kind == "rack_pinion":
            layout_terms.extend(
                (
                    ProductTerm(
                        (
                            ValueRef.parameter("layout_scale"),
                            ValueRef.parameter(stage.ratio_parameter),
                        ),
                        -_PITCH_RADIUS_FACTOR,
                    ),
                    ProductTerm((ValueRef.parameter("layout_scale"),), -8.0),
                )
            )
        else:
            layout_terms.append(
                ProductTerm(
                    (ValueRef.parameter("layout_scale"), *cumulative_ratios),
                    -8.0,
                )
            )
            if stage.kind == "belt":
                layout_terms.append(ProductTerm((ValueRef.parameter("layout_scale"),), -20.0))
        assertions.append(
            PolynomialAssertion(
                f"stage_{stage_index}_layout_x",
                tuple(layout_terms),
                tolerance=1e-6,
                description="adjacent component centerlines preserve scaled pitch layout",
            )
        )
        if stage.kind == "rack_pinion":
            required_components.append(RequiredComponent(output_id, "terminal linear output"))
            assertions.append(
                PolynomialAssertion(
                    f"stage_{stage_index}_linear_motion",
                    (
                        ProductTerm(
                            (ValueRef.observable(output_id, "origin_z"), *previous_ratios),
                            1.0,
                        ),
                        ProductTerm(
                            (
                                ValueRef.drive("input_angle"),
                                ValueRef.parameter("layout_scale"),
                                ValueRef.parameter(stage.ratio_parameter),
                            ),
                            cumulative_sign * _PITCH_RADIUS_FACTOR * math.pi / 180.0,
                        ),
                    ),
                    tolerance=1e-6,
                    description="compiled rotary-to-linear transfer law",
                )
            )
            continue
        if stage.kind == "gear":
            cumulative_sign *= -1.0
        required_components.append(RequiredComponent(output_id, "rotary transmission output"))
        assertions.append(
            PolynomialAssertion(
                f"stage_{stage_index}_rotary_motion",
                (
                    ProductTerm(
                        (
                            ValueRef.observable(output_id, "rotation_z_degrees"),
                            *cumulative_ratios,
                        ),
                        1.0,
                    ),
                    ProductTerm((ValueRef.drive("input_angle"),), -cumulative_sign),
                ),
                tolerance=1e-6,
                description="compiled cumulative rotary transfer law",
            )
        )
        parent_id = output_id

    excluded_pairs = tuple(
        ("base", component.component_id)
        for component in required_components
        if component.component_id != "base"
    )
    kinds = {"revolute", *(stage.kind for stage in spec.stages)}
    if spec.changes_motion_domain:
        kinds.add("prismatic")
    stage_words = " to ".join(stage.kind.replace("_", "-") for stage in spec.stages)
    return FunctionalContract(
        case_id=spec.case_id,
        description=(
            f"Generate a parameterized serial {stage_words} mechanism. Preserve every "
            "intermediate and final input-output law when hidden drive values, stage "
            "ratios, and layout scale are changed."
        ),
        parameters=tuple(parameters),
        drives=(DriveSpec("input_angle", 0.0, NumericRange(-45.0, 45.0), "degree"),),
        required_components=tuple(required_components),
        required_constraint_kinds=tuple(sorted(kinds)),
        assertions=tuple(assertions),
        collision=CollisionPolicy(required=True, excluded_pairs=excluded_pairs),
        metadata={
            "track": "functional-synthesis",
            "generator": "serial-mechanism-grammar-v1",
            "stage_kinds": list(spec.stage_kinds),
            "stage_depth": len(spec.stages),
            "rotary_depth": spec.rotary_depth,
            "motion_domain_change": spec.changes_motion_domain,
            "sign_reversals": spec.sign_reversals,
        },
    )


def compile_serial_mechanism(spec: SerialMechanismSpec) -> CompiledSerialMechanism:
    """Compile a graph without human CAD authoring or model calls."""

    return CompiledSerialMechanism(
        spec=spec,
        contract=_compile_contract(spec),
        candidate=CompiledSerialCandidate(spec),
    )


def enumerate_serial_mutations(spec: SerialMechanismSpec) -> tuple[CompiledMutation, ...]:
    """Synthesize interpretable negative controls directly from a source graph."""

    mutations = [
        CompiledMutation(
            "reversed_drive",
            "wrong_direction",
            None,
            CompiledSerialCandidate(spec, drive_scale=-1.0),
        ),
        CompiledMutation(
            "half_rate_drive",
            "wrong_global_ratio",
            None,
            CompiledSerialCandidate(spec, drive_scale=0.5),
        ),
    ]
    for stage_index, stage in enumerate(spec.stages, start=1):
        mutations.extend(
            (
                CompiledMutation(
                    f"stage_{stage_index}_frozen_ratio",
                    "ignored_parameter",
                    stage_index,
                    CompiledSerialCandidate(
                        spec,
                        frozen_ratio_parameters=frozenset({stage.ratio_parameter}),
                    ),
                ),
                CompiledMutation(
                    f"stage_{stage_index}_ratio_perturbed",
                    "wrong_local_ratio",
                    stage_index,
                    CompiledSerialCandidate(spec, stage_ratio_scales={stage_index: 1.25}),
                ),
            )
        )
    mutations.append(
        CompiledMutation(
            "frozen_layout_scale",
            "ignored_parameter",
            len(spec.stages),
            CompiledSerialCandidate(spec, freeze_layout_scale=True),
        )
    )
    return tuple(mutations)


def enumerate_serial_specs(max_rotary_depth: int = 3) -> tuple[SerialMechanismSpec, ...]:
    """Enumerate a deterministic family catalog from the typed grammar.

    For depth three this yields 29 distinct graphs: 14 rotary-only chains and
    15 chains ending in a rack-and-pinion domain conversion.
    """

    if max_rotary_depth < 0:
        raise ValueError("max_rotary_depth must be non-negative")
    specs: list[SerialMechanismSpec] = []
    for rotary_depth in range(max_rotary_depth + 1):
        for rotary_kinds in itertools.product(sorted(_ROTARY_KINDS), repeat=rotary_depth):
            variants: list[tuple[StageKind, ...]] = []
            if rotary_kinds:
                variants.append(rotary_kinds)
            variants.append((*rotary_kinds, "rack_pinion"))
            for kinds in variants:
                case_id = "compiled_" + "_".join(kinds)
                stages = tuple(
                    StageSpec(
                        kind=kind,
                        ratio_parameter=f"ratio_{index}",
                        default_ratio=1.5 + 0.1 * (index % 3),
                    )
                    for index, kind in enumerate(kinds, start=1)
                )
                specs.append(SerialMechanismSpec(case_id, stages))
    return tuple(specs)
