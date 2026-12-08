"""Executable registry corresponding exactly to the frozen compiled functional-synthesis catalog."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ..contracts import FunctionalContract
from ..protocol import Candidate
from .branch import compile_branched_mechanism, enumerate_branched_specs
from .cam import compile_cam_mechanism, enumerate_cam_specs
from .functional_synthesis_catalog import build_functional_synthesis_catalog
from .loop import compile_four_bar_mechanism, enumerate_four_bar_specs
from .multi_input import compile_multi_input_mechanism, enumerate_multi_input_specs
from .serial import compile_serial_mechanism, enumerate_serial_specs


@dataclass(frozen=True)
class CompiledCaseDefinition:
    case_id: str
    contract: FunctionalContract
    candidate: Candidate


@lru_cache(maxsize=1)
def compiled_case_definitions() -> dict[str, CompiledCaseDefinition]:
    definitions: list[CompiledCaseDefinition] = []
    for spec in enumerate_serial_specs(3):
        compiled = compile_serial_mechanism(spec)
        definitions.append(
            CompiledCaseDefinition(spec.case_id, compiled.contract, compiled.candidate)
        )
    for spec in enumerate_branched_specs((2, 3)):
        compiled = compile_branched_mechanism(spec)
        definitions.append(
            CompiledCaseDefinition(spec.case_id, compiled.contract, compiled.candidate)
        )
    for spec in enumerate_multi_input_specs((2, 3, 4)):
        compiled = compile_multi_input_mechanism(spec)
        definitions.append(
            CompiledCaseDefinition(spec.case_id, compiled.contract, compiled.candidate)
        )
    for spec in enumerate_cam_specs():
        compiled = compile_cam_mechanism(spec)
        definitions.append(
            CompiledCaseDefinition(spec.case_id, compiled.contract, compiled.candidate)
        )
    for spec in enumerate_four_bar_specs():
        compiled = compile_four_bar_mechanism(spec)
        definitions.append(
            CompiledCaseDefinition(spec.case_id, compiled.contract, compiled.candidate)
        )
    result = {definition.case_id: definition for definition in definitions}
    catalog_ids = {case.case_id for case in build_functional_synthesis_catalog().cases}
    if set(result) != catalog_ids or len(result) != len(definitions):
        raise ValueError(
            "compiled executable registry does not match the frozen functional-synthesis catalog"
        )
    return result


def compiled_case_ids() -> tuple[str, ...]:
    return tuple(sorted(compiled_case_definitions()))


def get_compiled_case(case_id: str) -> CompiledCaseDefinition:
    try:
        return compiled_case_definitions()[case_id]
    except KeyError as error:
        raise KeyError(f"unknown compiled functional-synthesis case: {case_id}") from error
