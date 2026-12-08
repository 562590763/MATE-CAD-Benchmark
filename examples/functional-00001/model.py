"""Parameterized open-belt reduction; lengths in cm and drive angles in degrees."""

import math
import simplecadapi as scad


def _frame(origin=(0.0, 0.0, 0.0)):
    return scad.make_placement_rplacement(origin)


def _connector(part, name, origin=(0.0, 0.0, 0.0)):
    return scad.add_connector_rpart(
        part, scad.make_placement_connector_rconnector(name, _frame(origin))
    )


def _part(name, solid, color):
    part = scad.make_part_rpart(name, solid, name=name)
    return scad.assign_material_rpart(
        part, scad.make_material_rmaterial(name + "_material", color=color)
    )


def _pulley(name, radius, scale, color):
    s = scale
    core = scad.make_cylinder_rsolid(radius, 2.2 * s, (0, 0, 0.4 * s))
    lower = scad.make_cylinder_rsolid(radius + 0.7 * s, 0.5 * s)
    upper = scad.make_cylinder_rsolid(
        radius + 0.7 * s, 0.5 * s, (0, 0, 2.5 * s)
    )
    hub = scad.make_cylinder_rsolid(2.2 * s, 3.6 * s, (0, 0, -0.3 * s))
    body = scad.union_rsolid(core, lower, upper, hub)
    bore = scad.make_cylinder_rsolid(1.3 * s, 4.0 * s, (0, 0, -0.5 * s))
    # A small index hole makes the solved angular position visible.
    index = scad.make_cylinder_rsolid(
        0.6 * s, 4.0 * s, (0.65 * radius, 0, -0.5 * s)
    )
    body = scad.cut_rsolid(body, bore, index)
    return _connector(_part(name, body, color), "axis")


def _belt_loop(xa, xb, ra, rb, z):
    """Exact external tangent loop around two unequal circular pulleys."""
    nx = -(rb - ra) / (xb - xa)
    ny = math.sqrt(1.0 - nx * nx)
    a_top = (xa + ra * nx, ra * ny, z)
    b_top = (xb + rb * nx, rb * ny, z)
    a_bottom = (xa + ra * nx, -ra * ny, z)
    b_bottom = (xb + rb * nx, -rb * ny, z)
    return scad.make_wire_from_edges_rwire([
        scad.make_three_point_arc_redge(a_top, (xa - ra, 0, z), a_bottom),
        scad.make_segment_redge(a_bottom, b_bottom),
        scad.make_three_point_arc_redge(b_bottom, (xb + rb, 0, z), b_top),
        scad.make_segment_redge(b_top, a_top),
    ])


def build(parameters, drives):
    """Return a solved native Assembly at the supplied input drive setting."""
    s = float(parameters.get("layout_scale", 1.0))
    ratio = float(parameters.get("ratio_1", 1.6))
    input_angle = float(drives.get("input_angle", 0.0))
    r_driver = 8.0 * s
    r_output = r_driver * ratio
    x_driver = 15.0 * s
    pitch = (8.0 + 8.0 * ratio + 20.0) * s
    x_output = x_driver + pitch
    axis_height = 4.0 * s

    length = x_output + r_output + 6.0 * s
    width = 2.0 * (r_output + 5.0 * s)
    support = scad.make_box_rsolid(length, width, 2.0 * s, (length / 2, 0, 0))
    for x in (x_driver, x_output):
        post = scad.make_cylinder_rsolid(1.2 * s, 3.8 * s, (x, 0, 1.5 * s))
        support = scad.union_rsolid(support, post)
    base = _part("base", support, (0.45, 0.49, 0.55))
    base = _connector(base, "driver_axis", (x_driver, 0, axis_height))
    base = _connector(base, "output_axis", (x_output, 0, axis_height))
    base = _connector(base, "belt_frame")
    driver = _pulley("driver", r_driver, s, (0.15, 0.42, 0.80))
    output = _pulley("output_1", r_output, s, (0.90, 0.55, 0.12))

    # The continuous belt occupies the gap between the retaining flanges.
    # Radial clearance avoids numerical solid penetration at its contact line.
    inner = _belt_loop(x_driver, x_output, r_driver + 0.04 * s,
                       r_output + 0.04 * s, 4.85 * s)
    outer = _belt_loop(x_driver, x_output, r_driver + 0.44 * s,
                       r_output + 0.44 * s, 4.85 * s)
    belt_face = scad.make_face_from_wires_rface(outer, [inner])
    belt_solid = scad.extrude_rsolid(belt_face, (0, 0, 1), 1.3 * s)
    belt = _connector(_part("belt_1", belt_solid, (0.12, 0.13, 0.15)), "frame")

    assembly = scad.make_assembly_rassembly("serial_belt_mechanism")
    for name, part, position in (
        ("base", base, (0, 0, 0)),
        ("driver", driver, (x_driver, 0, axis_height)),
        ("output_1", output, (x_output, 0, axis_height)),
        ("belt_1", belt, (0, 0, 0)),
    ):
        assembly = scad.add_component_rassembly(assembly, part, name, _frame(position))
    assembly = scad.ground_component_rassembly(assembly, "base")
    ref = scad.make_connector_ref_rconnectorref
    assembly = scad.add_revolute_constraint_rassembly(
        assembly, "input_revolute", ref("base", "driver_axis"),
        ref("driver", "axis"), drive_angle_degrees=input_angle
    )
    assembly = scad.add_revolute_constraint_rassembly(
        assembly, "output_revolute", ref("base", "output_axis"),
        ref("output_1", "axis")
    )
    # r_driver * theta_driver = r_output * theta_output, same direction.
    assembly = scad.add_belt_constraint_rassembly(
        assembly, "stage_1_belt", ref("driver", "axis"), ref("output_1", "axis"),
        pulley_radius_a=r_driver, pulley_radius_b=r_output, phase_offset=0.0
    )
    assembly = scad.add_fixed_constraint_rassembly(
        assembly, "belt_envelope", ref("base", "belt_frame"), ref("belt_1", "frame")
    )
    return scad.solve_assembly_constraints_rassembly(assembly)
