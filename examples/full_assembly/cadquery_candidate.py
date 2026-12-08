"""Editable ten-part portable controller assembly (millimetres).

The broad design plane is XY; each native occurrence is rotated into XZ.
CadQuery root metadata records the four specified fixed connectors.
"""

import math
import cadquery as cq

LENGTH, BREADTH, THICKNESS = 150.0, 60.0, 15.0
PANEL_LENGTH = 69.961
RING_INNER, RING_OUTER = 12.5, 20.0


def rounded_plate(width, height, depth, radius):
    return cq.Workplane("XY").box(width, height, depth).edges("|Z").fillet(radius)


def annular_key(start_deg, end_deg):
    def pt(r, a):
        a = math.radians(a)
        return (r * math.cos(a), r * math.sin(a))

    mid = (start_deg + end_deg) / 2
    return (
        cq.Workplane("XY")
        .moveTo(*pt(RING_OUTER, start_deg))
        .threePointArc(pt(RING_OUTER, mid), pt(RING_OUTER, end_deg))
        .lineTo(*pt(RING_INNER, end_deg))
        .threePointArc(pt(RING_INNER, mid), pt(RING_INNER, start_deg))
        .close()
        .extrude(2.0)
    )


def native_location(x=0, y=0, z=0):
    # Design XY becomes assembly XZ, with the control face facing -Y.
    return cq.Location(cq.Vector(x, -z, y), cq.Vector(1, 0, 0), 90)


def fixed(joint_id, first, second, origin, axis=(0, -1, 0), reference=(1, 0, 0)):
    x, y, z = origin
    return dict(
        joint_id=joint_id,
        joint_type="fixed",
        occurrence_one=first,
        occurrence_two=second,
        world_origin_mm=[x, -z, y],
        world_axis=list(axis),
        world_reference_axis=list(reference),
        coordinate_limits=[],
    )


def build_assembly(task=None, assets=None):
    # Main moulding: round plan corners, softened long edges, inset top tray.
    enclosure = rounded_plate(LENGTH, BREADTH, THICKNESS, 7.0)
    enclosure = enclosure.edges("not |Z").fillet(1.25)
    tray = rounded_plate(146.0, 56.0, 3.0, 5.0).translate((0, 0, 7.7))
    enclosure = enclosure.cut(tray)
    panel_x = -39.5
    socket = rounded_plate(PANEL_LENGTH + 0.16, 60.16, 4.0, 5.0).translate((panel_x, 0, 7.3))
    enclosure = enclosure.cut(socket)

    # Two depths leave a visible stepped ledge inside the right end connector.
    mouth = cq.Workplane("XY").box(6.0, 24.0, 7.2).translate((74.2, 0, 0))
    inner = cq.Workplane("XY").box(3.5, 19.0, 4.8).translate((70.6, 0, 0))
    enclosure = enclosure.cut(mouth).cut(inner)
    # Blind round contact recesses and narrow rectangular sockets in the back.
    for yy in (-7.5, -4.5, 4.5, 7.5):
        bore = cq.Workplane("YZ", origin=(68.4, yy, 0)).circle(0.65).extrude(2.0)
        enclosure = enclosure.cut(bore)
    for yy in (-10.5, 10.5):
        slot = cq.Workplane("XY").box(1.3, 1.1, 2.2).translate((70.8, yy, 0))
        enclosure = enclosure.cut(slot)

    panel = rounded_plate(PANEL_LENGTH, 60, 2.5, 5.0)
    panel = panel.edges("not |Z").fillet(0.2)
    raised_disk = cq.Workplane("XY").circle(7.5).extrude(2.0).edges(">Z").fillet(0.3)
    # The central disk has its own shallow tactile dish and is a unique solid.
    center_disk = cq.Workplane("XY").circle(7.5).extrude(2.0)
    dish = cq.Workplane("XY").circle(5.8).extrude(0.25).translate((0, 0, 1.85))
    center_disk = center_disk.cut(dish).edges(">Z").fillet(0.12)

    # All four arc spans differ: these are four independent unique definitions.
    segments = [
        ("annular_segment_A", 4, 86),
        ("annular_segment_B", 94, 177),
        ("annular_segment_C", 183, 267),
        ("annular_segment_D", 272, 357),
    ]

    # Flexible cable with a small integral plug and tapered strain relief.
    points = [
        (79.0, 0.0),
        (83.25, 5.0),
        (82.55, 22.0),
        (69.0, 38.5),
        (47.0, 46.5),
        (25.0, 39.0),
        (7.0, 40.0),
        (-4.355, 51.639),
    ]
    cable_path = cq.Workplane("XY").spline(points)
    tangent = cable_path.val().tangentAt(0)
    section_plane = cq.Plane(origin=(79, 0, 0), normal=tangent, xDir=(0, 0, 1))
    cord = cq.Workplane(section_plane).circle(1.75).sweep(cable_path, isFrenet=False)
    plug = cq.Workplane("XY").box(7.0, 5.0, 3.5).edges("|X").fillet(0.55).translate((76.5, 0, 0))
    relief = cq.Workplane("YZ", origin=(79, 0, 0)).circle(2.0).extrude(2.0)
    cord = plug.union(relief).union(cord)

    # Separate capsule accessory, with raised perimeter bands at both faces.
    accessory_width, accessory_height, accessory_depth = 15.338, 24.745, 22.669
    accessory = rounded_plate(
        accessory_width - 0.7, accessory_height - 0.7, accessory_depth - 1.4, 6.7
    )
    accessory = accessory.edges("not |Z").fillet(1.3)
    for zz in (-(accessory_depth / 2 - 1.4), accessory_depth / 2 - 1.4):
        rim = rounded_plate(accessory_width, accessory_height, 2.8, 7.15)
        rim = rim.edges("not |Z").fillet(0.55).translate((0, 0, zz))
        accessory = accessory.union(rim)
    # A shallow inset on the exposed broad face retains the raised rim.
    inset = rounded_plate(11.8, 20.9, 1.2, 5.6).translate((0, 0, accessory_depth / 2))
    accessory = accessory.cut(inset)

    joints = [
        fixed("panel_mount", "main_enclosure", "flat_panel", (panel_x, 0, 5.3)),
        fixed("segment_D_mount", "main_enclosure", "annular_segment_D", (57.0, -13.0, 6.2)),
        fixed(
            "cord_connector",
            "main_enclosure",
            "curved_cord",
            (74.0, 0, 0),
            axis=(1, 0, 0),
            reference=(0, 0, 1),
        ),
        fixed(
            "accessory_cord_join",
            "curved_cord",
            "accessory_body",
            (-4.355, 51.639, 0),
            axis=(0, 0, 1),
            reference=(1, 0, 0),
        ),
    ]
    assembly = cq.Assembly(
        name="portable_electronic_device",
        metadata={
            "mate_cad": {
                "schema": "mate-cad-cadquery-semantics-1.0",
                "grounded_occurrence_ids": [],
                "joints": joints,
            }
        },
    )

    def add(part, name, color, position=(0, 0, 0)):
        assembly.add(
            part,
            name=name,
            loc=native_location(*position),
            color=cq.Color(*color),
            metadata={"part_id": name},
        )

    add(enclosure, "main_enclosure", (0.25, 0.28, 0.32))
    add(panel, "flat_panel", (0.055, 0.11, 0.16), (panel_x, 0, 6.55))
    add(raised_disk, "raised_circular_disk", (0.68, 0.71, 0.74), (9, 0, 6.2))
    add(center_disk, "central_round_disk", (0.38, 0.42, 0.46), (44, 0, 6.2))
    for name, a, b in segments:
        add(annular_key(a, b), name, (0.72, 0.75, 0.78), (44, 0, 6.2))
    add(cord, "curved_cord", (0.075, 0.08, 0.09))
    add(accessory, "accessory_body", (0.30, 0.34, 0.39), (-4.355, 64.0115, 0))
    return assembly
