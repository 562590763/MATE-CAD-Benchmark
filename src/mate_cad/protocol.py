"""Backend-neutral candidate and inspection protocols."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .contracts import CollisionPolicy, ObservableRef


@runtime_checkable
class Candidate(Protocol):
    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> Any:
        """Build and solve one assembly instance for the supplied scenario."""


@dataclass(frozen=True)
class ArtifactState:
    component_ids: frozenset[str]
    constraint_kinds: tuple[str, ...]
    grounded_component_ids: frozenset[str]
    solver_completed: bool
    solver_passed: bool
    max_translation_residual: float
    max_angular_residual_degrees: float
    observations: Mapping[str, float]
    constraint_signatures: tuple[str, ...] = ()
    collision_completed: bool | None = None
    collision_passed: bool | None = None
    diagnostics: tuple[str, ...] = ()


@runtime_checkable
class ArtifactBackend(Protocol):
    name: str

    def inspect(
        self,
        artifact: Any,
        observable_refs: Sequence[ObservableRef],
        collision_policy: CollisionPolicy,
    ) -> ArtifactState:
        """Inspect a built artifact without changing benchmark semantics."""


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    parameters: Mapping[str, float] = field(default_factory=dict)
    drives: Mapping[str, float] = field(default_factory=dict)
    hidden: bool = False
    trajectory_id: str | None = None
    trajectory_step: int | None = None
