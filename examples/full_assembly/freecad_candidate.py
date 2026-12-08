"""Seven editable parts: a five-lobe carrier and six freely rotating gears.

Dimensions are millimetres.  The working plane is XZ; spindle axes are Y.
All profiles, pads, pockets and assembly joints are native FreeCAD features.
"""

import math
import FreeCAD as App
import Part
import Sketcher  # noqa: F401 - registers sketch document objects
import Assembly  # noqa: F401 - registers assembly document objects
import JointObject


def prop(obj, kind, name, value):
    obj.addProperty(kind, name, "Design")
    setattr(obj, name, value)


def sketch(body, name, y=0.0, x=0.0, z=0.0):
    s = doc.addObject("Sketcher::SketchObject", name)
    body.addObject(s)
    # local sketch y becomes world z, positive pad points towards world +Y
    s.Placement = App.Placement(App.Vector(x, y, z), App.Rotation(App.Vector(1, 0, 0), -90))
    return s


def poly(s, points):
    for a, b in zip(points, points[1:] + points[:1]):
        s.addGeometry(Part.LineSegment(App.Vector(a[0], a[1], 0), App.Vector(b[0], b[1], 0)), False)


def circle(s, x, z, r):
    s.addGeometry(Part.Circle(App.Vector(x, -z, 0), App.Vector(0, 0, 1), r), False)


def feature(body, typ, name, profile, length):
    f = body.newObject(typ, name)
    f.Profile = profile
    f.Length = length
    doc.recompute()
    if profile.ViewObject:
        profile.Visibility = False
    for obj in body.Group:
        if obj != f:
            if obj.ViewObject:
                obj.Visibility = False
    if f.ViewObject:
        f.Visibility = True
    return f


def body(name, label, part_id, color):
    b = doc.addObject("PartDesign::Body", name + "Definition")
    b.Label = label
    prop(b, "App::PropertyString", "MateCADPartId", part_id)
    if b.ViewObject:
        b.ViewObject.ShapeColor = color
    return b


def lobe_points(scale=1):
    pts = []
    for j in range(240):
        t = 2 * math.pi * j / 240
        r = 250 + 42 * math.cos(5 * (t - math.pi / 2))
        pts.append((r * math.cos(t), r * math.sin(t)))
    # Same specified X and Z extents, preserving the five rounded lobes.
    xmin, xmax = min(p[0] for p in pts), max(p[0] for p in pts)
    ymin, ymax = min(p[1] for p in pts), max(p[1] for p in pts)
    return [
        (
            (x - (xmin + xmax) / 2) * 582.11 / (xmax - xmin) * scale,
            -(y - (ymin + ymax) / 2) * 582.11 / (ymax - ymin) * scale,
        )
        for x, y in pts
    ]


def smooth_loop(s, points):
    c = Part.BSplineCurve()
    c.interpolate([App.Vector(x, y, 0) for x, y in points], PeriodicFlag=True)
    s.addGeometry(c, False)


def tooth_points(n, rx, rz, root_ratio, phase, variation=0):
    pts = []
    for j in range(n):
        # Broad root lands, sloping flanks, short tooth crowns.
        for frac, level in [
            (-0.50, root_ratio),
            (-0.31, root_ratio),
            (-0.19, 1),
            (0, 1),
            (0.19, 1),
            (0.31, root_ratio),
        ]:
            t = (j + frac) * 2 * math.pi / n + phase
            r = level
            if level < 1:
                r += variation * math.sin(j * 2.399)
            pts.append((r * math.cos(t), r * math.sin(t)))
    # Make each specified wheel bounding box independent of phase.
    xmin, xmax = min(x for x, y in pts), max(x for x, y in pts)
    ymin, ymax = min(y for x, y in pts), max(y for x, y in pts)
    return [
        (
            (x - (xmin + xmax) / 2) * 2 * rx / (xmax - xmin),
            (y - (ymin + ymax) / 2) * 2 * rz / (ymax - ymin),
        )
        for x, y in pts
    ]


def window(s, angle, r0, r1, halfwidth):
    # Six-sided lightening window, with a broad outer shoulder.
    points = []
    for r, a in [
        (r0, -halfwidth * 0.65),
        (r1 - 4, -halfwidth),
        (r1, -halfwidth * 0.65),
        (r1, halfwidth * 0.65),
        (r1 - 4, halfwidth),
        (r0, halfwidth * 0.65),
    ]:
        points.append((r * math.cos(angle + a), r * math.sin(angle + a)))
    poly(s, points)


def circular_edge(obj, x, z, radius, y):
    best = None
    for i, edge in enumerate(obj.Shape.Edges, 1):
        curve = edge.Curve
        if isinstance(curve, Part.Circle) and abs(curve.Radius - radius) < 0.05:
            c = curve.Center
            error = (c.x - x) ** 2 + (c.z - z) ** 2 + (c.y - y) ** 2
            if best is None or error < best[0]:
                best = (error, "Edge%d" % i)
    if best is None:
        raise RuntimeError("Missing circular bearing edge on " + obj.Name)
    return best[1]


def build_assembly(task=None, assets=None):
    global doc, root
    doc = App.newDocument("FiveLobeGearCluster")
    root = doc.addObject("Assembly::AssemblyObject", "Assembly")
    root.Type = "Assembly"
    root.Label = "Five-lobe gear cluster | six revolute axes"
    joints = root.newObject("Assembly::JointGroup", "Joints")

    plate = body("BackingPlate", "01 - Stepped five-lobe carrier", "carrier", (0.30, 0.36, 0.42))
    prop(plate, "App::PropertyLength", "NominalFootprint", 582.11)
    prop(plate, "App::PropertyLength", "OverallDepth", 45)
    s = sketch(plate, "CarrierOutline")
    smooth_loop(s, lobe_points())
    base = feature(plate, "PartDesign::Pad", "CarrierWeb", s, 10)
    s = sketch(plate, "PerimeterRim", 10)
    smooth_loop(s, lobe_points())
    smooth_loop(s, list(reversed(lobe_points(0.978))))
    rim = feature(plate, "PartDesign::Pad", "RaisedPerimeterLip", s, 4)

    # Ring centres are on a common 194 mm pitch radius.  Each gear's
    # protruding teeth enter the adjacent wheel's root spaces.
    centres = [(0.0, 0.0)]
    for i in range(5):
        a = math.pi / 2 + i * 2 * math.pi / 5
        centres.append((194 * math.cos(a), 194 * math.sin(a)))
    # Integral bearing shoulders are part of the carrier, not extra occurrences.
    s = sketch(plate, "BearingShoulders", 10)
    for x, z in centres:
        circle(s, x, z, 18)
    feature(plate, "PartDesign::Pad", "ShoulderPad", s, 4)
    s = sketch(plate, "IntegralSpindles", 14)
    for x, z in centres:
        circle(s, x, z, 9)
    feature(plate, "PartDesign::Pad", "SpindlePad", s, 31)
    if plate.ViewObject:
        plate.ViewObject.ShapeColor = (0.30, 0.36, 0.42)

    wheels = []
    colors = [
        (0.88, 0.62, 0.20),
        (0.65, 0.75, 0.83),
        (0.58, 0.69, 0.78),
        (0.72, 0.79, 0.83),
        (0.56, 0.67, 0.76),
        (0.67, 0.73, 0.78),
    ]
    for i, (x, z) in enumerate(centres):
        central = i == 0
        name = "CentralWheel" if central else "Satellite%d" % i
        b = body(
            name,
            ("02 - Central pierced gear" if central else "%02d - Satellite gear %d" % (i + 2, i)),
            name.lower(),
            colors[i],
        )
        prop(b, "App::PropertyInteger", "ToothCount", 36 if central else 24)
        prop(b, "App::PropertyLength", "WheelThickness", 30 if central else 31)
        prop(b, "App::PropertyString", "BearingFit", "18.7 mm bore / 18 mm integral spindle")
        rx, rz = (119.595, 118.985) if central else (80.595, 84)
        y = 15 if central else 14
        # Editable sketch placements locate each profile on its bearing axis.
        s = sketch(b, name + "ToothProfile", y, x, z)
        phase = 0 if central else (math.atan2(z, x) + math.pi + math.pi / 24)
        poly(
            s,
            tooth_points(
                36 if central else 24, rx, rz, 0.900 if central else 0.863, phase, 0.003 * i
            ),
        )
        feature(b, "PartDesign::Pad", name + "Blank", s, 30 if central else 31)
        s = sketch(b, name + "Piercings", 45, x, z)
        circle(s, 0, 0, 9.35)
        if central:
            for k in range(5):
                window(s, k * 2 * math.pi / 5 + 0.16, 34, 89, 0.29)
            # An off-axis circular index opening within the solid central hub.
            circle(s, 22, 0, 4)
        else:
            # Distinct spoke patterns make the five satellite definitions unique.
            count = [0, 3, 4, 5, 6, 7][i]
            for k in range(count):
                window(
                    s,
                    k * 2 * math.pi / count + 0.11 * i,
                    27 + i * 0.6,
                    56 + i * 0.5,
                    0.68 * math.pi / count,
                )
        feature(b, "PartDesign::Pocket", name + "ThroughWindows", s, 30 if central else 31)
        # Shallow circular counterbore leaves an integral central boss visible.
        s = sketch(b, name + "HubCounterbore", 45, x, z)
        circle(s, 0, 0, 15.5 if central else 14 + i * 0.25)
        feature(b, "PartDesign::Pocket", name + "HubRecess", s, 2)
        if b.ViewObject:
            b.ViewObject.ShapeColor = colors[i]
        if b.Tip.ViewObject:
            b.Tip.ViewObject.ShapeColor = colors[i]
        if b.ViewObject:
            b.ViewObject.LineColor = (0.13, 0.15, 0.17)
        wheels.append(b)
    doc.recompute()

    # Native Link objects distinguish definitions from assembly occurrences.
    # Profiles retain their explicit positions in the carrier datum frame.
    plate_definition = plate
    plate = root.newObject("App::Link", "CarrierInstance")
    plate.setLink(plate_definition)
    plate.Label = plate_definition.Label
    occurrences = []
    for i, (definition, (x, z)) in enumerate(zip(wheels, centres)):
        link = root.newObject("App::Link", "WheelInstance%d" % i)
        link.setLink(definition)
        link.Label = definition.Label
        link.LinkPlacement = App.Placement()
        occurrences.append(link)
        if definition.ViewObject:
            definition.Visibility = False
    if plate_definition.ViewObject:
        plate_definition.Visibility = False
    wheels = occurrences
    doc.recompute()

    g = joints.newObject("App::FeaturePython", "GroundedCarrier")
    JointObject.GroundedJoint(g, plate)
    for i, w in enumerate(wheels):
        x, z = centres[i]
        # Circular top spindle edges define exact +Y bearing axes.  The
        # matching wheel edge is its counterbore mouth at y=45.
        e0 = circular_edge(plate, x, z, 9, 45)
        # Both circular edges have their centres on the same bearing axis.
        e1 = circular_edge(w, x, z, 15.5 if i == 0 else 14 + i * 0.25, 45)
        j = joints.newObject("App::FeaturePython", "Revolute%02d" % (i + 1))
        JointObject.Joint(j, 1)
        j.Label = "Carrier / " + w.Label + " - revolute Y"
        j.Proxy.setJointConnectors(
            j,
            [
                [root, [plate.Name + "." + e0, plate.Name + "." + e0]],
                [root, [w.Name + "." + e1, w.Name + "." + e1]],
            ],
        )
    doc.recompute()
    return root
