"""SimpleCADAPI artifact inspection adapter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import simplecadapi as scad

from ..contracts import CollisionPolicy, ObservableRef
from ..protocol import ArtifactState


class SimpleCADBackend:
    name = "simplecadapi"

    def inspect(
        self,
        artifact: Any,
        observable_refs: Sequence[ObservableRef],
        collision_policy: CollisionPolicy,
    ) -> ArtifactState:
        if not isinstance(artifact, scad.Assembly):
            raise TypeError("SimpleCADBackend expects a simplecadapi.Assembly")

        report = scad.inspect_assembly_constraints_rconstraintreport(artifact)
        translations = [item.translation_error for item in report.residuals]
        angles = [item.angular_error_degrees for item in report.residuals]
        observations = {ref.key: self._observe(artifact, ref) for ref in observable_refs}
        diagnostics: list[str] = []
        collision_completed: bool | None = None
        collision_passed: bool | None = None
        if collision_policy.required:
            excluded = tuple(
                scad.verifier.ComponentPair(left, right)
                for left, right in collision_policy.excluded_pairs
            )
            collision_report = scad.verifier.check_collision_rcollisionreport(
                artifact,
                scad.verifier.CollisionCheckConfig(
                    max_allowed_penetration=collision_policy.max_allowed_penetration,
                    scope=scad.verifier.CollisionScope(exclude_pairs=excluded),
                ),
            )
            collision_completed = collision_report.completed
            collision_passed = collision_report.passed
            diagnostics.extend(warning.message for warning in collision_report.warnings)

        return ArtifactState(
            component_ids=frozenset(artifact.component_ids()),
            constraint_kinds=tuple(
                constraint.constraint_kind for constraint in artifact.constraints
            ),
            grounded_component_ids=frozenset(artifact.grounded_component_ids),
            solver_completed=True,
            solver_passed=report.solved,
            max_translation_residual=max(translations, default=0.0),
            max_angular_residual_degrees=max(angles, default=0.0),
            observations=observations,
            constraint_signatures=tuple(
                sorted(
                    f"{constraint.constraint_id}:{constraint.constraint_kind}:"
                    f"{constraint.connector_a.component_id}."
                    f"{constraint.connector_a.connector_id}->"
                    f"{constraint.connector_b.component_id}."
                    f"{constraint.connector_b.connector_id}"
                    for constraint in artifact.constraints
                )
            ),
            collision_completed=collision_completed,
            collision_passed=collision_passed,
            diagnostics=tuple(diagnostics),
        )

    @staticmethod
    def _observe(assembly: scad.Assembly, ref: ObservableRef) -> float:
        component = assembly.get_component(ref.component_id)
        placement = component.placement
        if ref.connector_id is not None:
            connector = component.item.get_connector(ref.connector_id)
            placement = placement.compose(connector.placement)
        if ref.quantity == "origin_x":
            return float(placement.origin[0])
        if ref.quantity == "origin_y":
            return float(placement.origin[1])
        if ref.quantity == "origin_z":
            return float(placement.origin[2])
        if ref.quantity == "rotation_z_degrees":
            return math.degrees(math.atan2(float(placement.x_axis[1]), float(placement.x_axis[0])))
        raise ValueError(f"unsupported observable: {ref.quantity}")
