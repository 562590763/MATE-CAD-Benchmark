"""Single source of truth for core generation tasks and optional diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

CORE_GENERATION_ROLE = "core-generation"
GIVEN_STEP_DIAGNOSTIC_ROLE = "given-step-diagnostic"


@dataclass(frozen=True)
class TaskDefinition:
    task_id: str
    dataset_id: str
    benchmark_role: str
    public_input_modalities: tuple[str, ...]
    supplies_reference_geometry: bool
    generates_part_geometry: bool


TASK_DEFINITIONS = (
    TaskDefinition(
        "text-to-assembly",
        "complete-assemblies",
        CORE_GENERATION_ROLE,
        ("text",),
        False,
        True,
    ),
    TaskDefinition(
        "image-to-assembly",
        "complete-assemblies",
        CORE_GENERATION_ROLE,
        ("image",),
        False,
        True,
    ),
    TaskDefinition(
        "pairwise-text-to-assembly",
        "pairwise-assemblies",
        CORE_GENERATION_ROLE,
        ("text",),
        False,
        True,
    ),
    TaskDefinition(
        "functional-synthesis",
        "functional-synthesis",
        CORE_GENERATION_ROLE,
        ("engineering-function-contract",),
        False,
        True,
    ),
    TaskDefinition(
        "given-step-to-assembly",
        "complete-assemblies",
        GIVEN_STEP_DIAGNOSTIC_ROLE,
        ("step",),
        True,
        False,
    ),
    TaskDefinition(
        "given-step-pairwise-assembly",
        "pairwise-assemblies",
        GIVEN_STEP_DIAGNOSTIC_ROLE,
        ("step",),
        True,
        False,
    ),
)

TASK_BY_ID = {definition.task_id: definition for definition in TASK_DEFINITIONS}
CORE_TASK_IDS = tuple(
    definition.task_id
    for definition in TASK_DEFINITIONS
    if definition.benchmark_role == CORE_GENERATION_ROLE
)
OPTIONAL_TASK_IDS = tuple(
    definition.task_id
    for definition in TASK_DEFINITIONS
    if definition.benchmark_role == GIVEN_STEP_DIAGNOSTIC_ROLE
)


def validate_task_taxonomy() -> None:
    """Reject a taxonomy that leaks organizer geometry into a core task."""

    if len(TASK_BY_ID) != len(TASK_DEFINITIONS):
        raise ValueError("task taxonomy contains duplicate task ids")
    if len(CORE_TASK_IDS) != 4 or len(OPTIONAL_TASK_IDS) != 2:
        raise ValueError("task taxonomy must contain four core and two optional tasks")
    for definition in TASK_DEFINITIONS:
        if definition.benchmark_role == CORE_GENERATION_ROLE:
            if definition.supplies_reference_geometry or not definition.generates_part_geometry:
                raise ValueError("core generation tasks must generate hidden reference geometry")
            if "step" in definition.public_input_modalities:
                raise ValueError("core generation tasks cannot receive reference STEP geometry")
        elif definition.benchmark_role == GIVEN_STEP_DIAGNOSTIC_ROLE:
            if not definition.supplies_reference_geometry or definition.generates_part_geometry:
                raise ValueError("Given-STEP diagnostics must preserve supplied geometry")
        else:
            raise ValueError("task taxonomy contains an unknown benchmark role")


validate_task_taxonomy()


__all__ = [
    "CORE_GENERATION_ROLE",
    "CORE_TASK_IDS",
    "GIVEN_STEP_DIAGNOSTIC_ROLE",
    "OPTIONAL_TASK_IDS",
    "TASK_BY_ID",
    "TASK_DEFINITIONS",
    "TaskDefinition",
    "validate_task_taxonomy",
]
