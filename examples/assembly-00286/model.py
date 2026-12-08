"""Editable, ungrounded 60 x 10 mm annular bearing.

All SimpleCADAPI dimensions below are in centimetres.  The two races share
one free revolute joint.  Each of the fourteen balls is a distinct Part and
occurs exactly once; their small diameter differences are intentional.
"""

import math
import simplecadapi as scad


OUTER_RADIUS = 3.0
BORE_RADIUS = 1.5
WIDTH = 1.0
PITCH_RADIUS = 2.25
GROOVE_RADIUS = 0.5
INNER_SHOULDER_RADIUS = 2.0031
OUTER_SHOULDER_RADIUS = 2.4969
BALL_COUNT = 14


def axis_connector(part):
    """Use the ring's central Z axis, at the common axial midplane."""
    return scad.add_connector_rpart(
        part,
        scad.make_placement_connector_rconnector(
            "bearing_axis",
            scad.identity_placement_rplacement(),
            name="Common bearing axis",
        ),
    )


def build_assembly(task, assets):
    del task, assets
    # Revolving a circular face gives an exact circular-section torus.
    # It cuts the inward-facing outer groove and outward-facing inner groove.
    groove_section = scad.make_circle_rface(
        center=(PITCH_RADIUS, 0.0, 0.0),
        radius=GROOVE_RADIUS,
        normal=(0.0, 1.0, 0.0),
    )
    groove = scad.revolve_rsolid(
        groove_section,
        axis=(0.0, 0.0, 1.0),
        angle=360.0,
        origin=(0.0, 0.0, 0.0),
    )

    outer_blank = scad.make_cylinder_rsolid(
        OUTER_RADIUS,
        WIDTH,
        bottom_face_center=(0.0, 0.0, -WIDTH / 2.0),
    )
    outer_opening = scad.make_cylinder_rsolid(
        OUTER_SHOULDER_RADIUS,
        WIDTH + 0.2,
        bottom_face_center=(0.0, 0.0, -WIDTH / 2.0 - 0.1),
    )
    outer_body = scad.cut_rsolid(outer_blank, outer_opening, groove)
    outer_part = axis_connector(
        scad.make_part_rpart(
            "outer_ring",
            outer_body,
            name="Outer race - OD60 x W10 mm",
        )
    )

    inner_blank = scad.make_cylinder_rsolid(
        INNER_SHOULDER_RADIUS,
        WIDTH,
        bottom_face_center=(0.0, 0.0, -WIDTH / 2.0),
    )
    bore = scad.make_cylinder_rsolid(
        BORE_RADIUS,
        WIDTH + 0.2,
        bottom_face_center=(0.0, 0.0, -WIDTH / 2.0 - 0.1),
    )
    inner_body = scad.cut_rsolid(inner_blank, bore, groove)
    inner_part = axis_connector(
        scad.make_part_rpart(
            "inner_ring",
            inner_body,
            name="Inner race - bore30 x OD40.062 mm",
        )
    )

    bearing = scad.make_assembly_rassembly(
        "annular_ball_bearing",
        name="60 mm annular bearing - 14 unique balls",
    )
    for component_id, part in (("outer_ring", outer_part), ("inner_ring", inner_part)):
        bearing = scad.add_component_rassembly(
            bearing,
            part,
            component_id,
            scad.identity_placement_rplacement(),
        )

    for index in range(BALL_COUNT):
        # Diameters 8.884 through 8.936 mm, in 0.004 mm steps.  The
        # rolling elements remain true spheres with individually unique sizes.
        diameter = 0.8884 + 0.0004 * index
        ball_body = scad.make_sphere_rsolid(radius=diameter / 2.0)
        ball_id = f"ball_{index + 1:02d}"
        ball = scad.make_part_rpart(
            ball_id,
            ball_body,
            name=f"Rolling ball {index + 1:02d} - D{diameter * 10.0:.3f} mm",
        )
        angle = 2.0 * math.pi * index / BALL_COUNT
        placement = scad.make_placement_rplacement(
            origin=(PITCH_RADIUS * math.cos(angle), PITCH_RADIUS * math.sin(angle), 0.0),
        )
        bearing = scad.add_component_rassembly(
            bearing,
            ball,
            ball_id,
            placement,
        )

    bearing = scad.add_revolute_constraint_rassembly(
        bearing,
        "ring_revolute",
        scad.make_connector_ref_rconnectorref("outer_ring", "bearing_axis"),
        scad.make_connector_ref_rconnectorref("inner_ring", "bearing_axis"),
        name="Unrestricted concentric ring rotation",
    )

    # All occurrences are intentionally ungrounded.  Per the public API
    # workflow, keep this posed assembly unsolved rather than grounding it
    # merely to invoke the solver.  No ball joints or extra parts are added.
    return bearing
