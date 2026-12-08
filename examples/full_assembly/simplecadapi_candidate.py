"""Editable perforated linkage assembly; native SimpleCADAPI, lengths in cm."""

import math
import simplecadapi as scad

# Three shared part definitions, eight physical occurrences.
BAR_LENGTH = 12.0
BAR_THICKNESS = 1.0
BAR_HEIGHT = 3.0
HOLE_RADIUS = 0.5
PIN_LENGTH = 2.0
BRACKET_HOLE_TO_BOTTOM = 2.2836
END_HOLE = 4.2566
HOLE_X = (-END_HOLE, -END_HOLE / 3.0, END_HOLE / 3.0, END_HOLE)


def frame(origin, angle=0.0):
    """Occurrence frame rotated about the transverse hinge axis Y."""
    t = math.radians(angle)
    return scad.make_placement_rplacement(origin, (math.cos(t), 0, -math.sin(t)), (0, 1, 0))


def hinge(part, name, origin):
    # Connector local Z is the hole / pin axis, +Y.
    p = scad.make_placement_rplacement(origin, (1, 0, 0), (0, 0, -1))
    return scad.add_connector_rpart(part, scad.make_placement_connector_rconnector(name, p))


def make_bar():
    solid = scad.make_box_rsolid(BAR_LENGTH, BAR_THICKNESS, BAR_HEIGHT, (0, 0, -1.5))
    for x in HOLE_X:
        solid = scad.cut_rsolid(
            solid, scad.make_cylinder_rsolid(HOLE_RADIUS, 1.2, (x, -0.6, 0), (0, 1, 0))
        )
    part = scad.make_part_rpart("perforated_bar", solid, "120 x 10 x 30 mm four-hole bar")
    for i, x in enumerate(HOLE_X):
        part = hinge(part, "hole_%d_inner_front" % i, (x, 0.5, 0))
        part = hinge(part, "hole_%d_inner_back" % i, (x, -0.5, 0))
        part = hinge(part, "hole_%d_center" % i, (x, 0, 0))
    return part


def make_bracket():
    # C / offset profile: parallel end plates, two planar angled transitions,
    # and a displaced connecting web. Extrusion gives the 30 mm depth.
    xy = [
        (-2, -2.5),
        (1.2, -2.5),
        (2, -1.7),
        (2, 1.7),
        (1.2, 2.5),
        (-2, 2.5),
        (-2, 1.5),
        (0.7, 1.5),
        (1, 1.2),
        (1, -1.2),
        (0.7, -1.5),
        (-2, -1.5),
    ]
    z0 = -BRACKET_HOLE_TO_BOTTOM
    wire = scad.make_polyline_rwire([(x, y, z0) for x, y in xy], closed=True)
    face = scad.make_face_from_wire_rface(wire)
    solid = scad.extrude_rsolid(face, (0, 0, 1), 3.0)
    # One bore in each end plate, and a third through the offset web.
    for y in (-2.6, 1.4):
        solid = scad.cut_rsolid(solid, scad.make_cylinder_rsolid(0.5, 1.2, (0, y, 0), (0, 1, 0)))
    solid = scad.cut_rsolid(solid, scad.make_cylinder_rsolid(0.5, 1.2, (0.9, 0, -0.7), (1, 0, 0)))
    part = scad.make_part_rpart("bent_bracket", solid, "40 x 50 x 30 mm stepped three-hole bracket")
    part = hinge(part, "front_plate", (0, -2.5, 0))
    part = hinge(part, "back_plate", (0, 2.5, 0))
    return part


def make_pin():
    solid = scad.make_cylinder_rsolid(HOLE_RADIUS, PIN_LENGTH, (0, -1, 0), (0, 1, 0))
    part = scad.make_part_rpart("plain_cylinder", solid, "Diameter 10 x 20 mm plain pin")
    part = hinge(part, "front_bar_seat", (0, -0.5, 0))
    return hinge(part, "rear_bar_seat", (0, 0.5, 0))


def build_assembly(task, assets):
    del task, assets
    bar = make_bar()
    bracket = make_bracket()
    pin = make_pin()
    asm = scad.make_assembly_rassembly(
        "perforated_linkage", "Open rectangular linkage bracket assembly"
    )
    occurrences = [
        (bar, "bar_A", frame((0, -3, 0))),
        (bar, "bar_B", frame((0, 3, 0))),
        (bracket, "bracket_A", frame((-END_HOLE, 0, 0), 180)),
        (bracket, "bracket_B", frame((END_HOLE, 0, 0), -60)),
        (pin, "pin_A_left", frame((-END_HOLE, -2.5, 0))),
        (pin, "pin_A_right", frame((END_HOLE, -2.5, 0))),
        (pin, "pin_B_left", frame((-END_HOLE, 2.5, 0))),
        (pin, "pin_B_right", frame((END_HOLE, 2.5, 0))),
    ]
    for part, name, pose in occurrences:
        asm = scad.add_component_rassembly(asm, part, name, pose, name)
    asm = scad.ground_component_rassembly(asm, "bar_A")
    ref = scad.make_connector_ref_rconnectorref
    joints = [
        ("left_front_hinge", "bar_A", "hole_0_inner_front", "bracket_A", "front_plate"),
        ("left_rear_hinge", "bar_B", "hole_0_inner_back", "bracket_A", "back_plate"),
        ("right_front_hinge", "bar_A", "hole_3_inner_front", "bracket_B", "front_plate"),
        ("right_rear_hinge", "bar_B", "hole_3_inner_back", "bracket_B", "back_plate"),
        ("pin_A_left_spin", "bar_A", "hole_0_center", "pin_A_left", "front_bar_seat"),
        ("pin_A_right_spin", "bar_A", "hole_3_center", "pin_A_right", "front_bar_seat"),
        ("pin_B_left_spin", "bar_B", "hole_0_center", "pin_B_left", "rear_bar_seat"),
        ("pin_B_right_spin", "bar_B", "hole_3_center", "pin_B_right", "rear_bar_seat"),
    ]
    for name, ca, fa, cb, fb in joints:
        asm = scad.add_revolute_constraint_rassembly(asm, name, ref(ca, fa), ref(cb, fb))
    return scad.solve_assembly_constraints_rassembly(asm)
