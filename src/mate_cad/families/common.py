"""Shared constructors for procedural SimpleCADAPI mechanism families."""

from __future__ import annotations

import simplecadapi as scad


def part_with_axis(part_id: str, body: scad.Solid) -> scad.Part:
    part = scad.make_part_rpart(part_id, body)
    axis = scad.make_placement_connector_rconnector("axis", scad.identity_placement_rplacement())
    return scad.add_connector_rpart(part, axis)
