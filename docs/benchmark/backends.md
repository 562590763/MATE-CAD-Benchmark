# Backend support

Backend support is capability-based. “Can export STEP” does not imply “can
recover joints and motion.” Run `mate-cad backends` for the exact
machine-readable declarations.

| Backend | Geometry assembly | Structured joints/mates | Motion-capable native file | Status |
| --- | --- | --- | --- | --- |
| [SimpleCADAPI](../../examples/full_assembly/simplecadapi_candidate.py) | yes | fixed, revolute, prismatic | adapter-dependent exports | official adapter; certified Joint subset |
| [FreeCAD 1.0](../../examples/full_assembly/freecad_candidate.py) | yes | ball, cylindrical, fixed, prismatic, revolute | `.FCStd` viewer/playback builds | official adapter; certified Joint subset |
| [CadQuery 2.8.0](../../examples/full_assembly/cadquery_candidate.py) | yes | fixed, revolute, prismatic through explicit root metadata | no official native motion assembly; canonical replay is supported | official adapter with a certified semantics subset |
| [Assembly STEP artifact](running_and_scoring.md#direct-step-only-execution) | yes | no portable recovery | no | complete geometry-only artifact adapter |

“Official adapter” means that execution, reverse export, receipts, and scoring
are implemented for the declared capabilities. It does **not** mean that the
backend can express every Joint family in every benchmark case.

## Run a backend example

Each program reconstructs a different Complete Assemblies case. Install the
selected [runtime](#installation-by-backend) and extract the
[Complete Assemblies archive](../download.md) before running an example.

| Backend argument | Case ID | Example | Candidate program |
| --- | --- | --- | --- |
| `simplecadapi` | `assembly-00404` | Perforated linkage | [simplecadapi_candidate.py](../../examples/full_assembly/simplecadapi_candidate.py) |
| `freecad` | `assembly-00110` | Gear cluster | [freecad_candidate.py](../../examples/full_assembly/freecad_candidate.py) |
| `cadquery` | `assembly-00181` | Handheld controller | [cadquery_candidate.py](../../examples/full_assembly/cadquery_candidate.py) |

```powershell
uv run mate-cad run case complete-assemblies assembly-00404 text-to-assembly `
  examples/full_assembly/simplecadapi_candidate.py output/simplecadapi-example `
  --backend simplecadapi --profile structured-full-assembly --data-root data
uv run mate-cad score case output/simplecadapi-example output/simplecadapi-score --data-root data
```

For FreeCAD or CadQuery, substitute the case ID, program, and backend argument
from the table. Use distinct run and score directories for each example.

## Case coverage and fair comparison

The released GT contains fixed, revolute, prismatic, cylindrical, ball,
planar, and pin-slot Joints. The following counts are a Joint-type compatibility
upper bound, not a promise that every listed case passes a native runtime. A
Complete case is compatible only when all of its reference Joint types are
supported. Pairwise records are valid alternatives, so one supported
alternative is sufficient.

| Backend | Complete type-compatible | Pairwise type-compatible |
| --- | ---: | ---: |
| SimpleCADAPI | 364 / 411 | 2,419 / 2,668 |
| FreeCAD | 401 / 411 | 2,636 / 2,668 |
| CadQuery | 364 / 411 | 2,419 / 2,668 |
| STEP artifact | structured profile unsupported | structured profile unsupported |

FreeCAD linked subassembly restrictions can reduce structured coverage below the
type-only counts. Geometry Assembly remains available over the full Complete
and Pairwise releases for every geometry-capable backend.

Use the machine-readable check instead of copying these numbers into scripts:

```powershell
uv run mate-cad backends --data-root data
```

Raw Structured Full-Assembly averages from different backends are not directly
comparable unless they use the same predeclared case set and required
capabilities. Report Geometry Assembly separately, and treat wider native
Joint coverage as a backend-specific diagnostic.

The public case and batch runners check reference Joint types, enabled motion
limits, and required trajectory replay before executing structured submissions.
An incompatible requested case set
is rejected with `unsupported-backend-case`; it is not recorded as failed
model attempts or silently reduced to a smaller denominator. Select a
predeclared compatible set with repeated `--case-id` arguments, or use
`--profile geometry-assembly` for the full set. Complete cases require all
reference Joint types; Pairwise cases require at least one supported alternative.
This preflight checks reference requirements; native hierarchy and mate-pattern
restrictions are still checked on the submitted code and its exported result.
Reference authoring hierarchies may be flattened, since equivalent assembly
grouping is not a primary scoring requirement.

## Assembly STEP artifact boundary

The `step` backend accepts one `.step`/`.stp` artifact and never executes
participant code. OCCT XDE recovers material-solid definitions, repeated
instances, rigid placements, and any product hierarchy actually present in the
file. A strict source manifest, adapter receipt, normalized bundle, and score
are produced through the same public pipeline as code backends.

This path certifies `part_brep_export` and `occurrence_hierarchy_export` only.
`code_execution`, joint semantics, drive limits, and trajectory replay are
reported as unsupported. This is an honest format boundary: conventional STEP
can preserve assembly product structure but does not provide one interoperable
mate/constraint representation. The official adapter therefore uses only the
Geometry Assembly profile and never guesses joints from contact geometry.

## CadQuery 2.8.0 structured semantics

CadQuery geometry, hierarchy, repeated part definitions, and placements are
read directly from the returned native `cadquery.Assembly`. CadQuery solver
constraints such as `Plane`, `Axis`, and `Point` are intentionally not guessed
into mechanical Joint types: the same solver primitives can represent several
different mechanisms.

For structured scoring, the root assembly metadata must contain an
`mate-cad-cadquery-semantics-1.0` record. Each Joint supplies a stable id,
two occurrence ids, a world-frame origin in millimeters, an axis and
perpendicular reference axis, plus zero or one coordinate-limit interval.
Revolute limits use radians; prismatic limits use millimeters. The adapter
converts these values into occurrence-local canonical connectors and
centimeter/radian limits, then generates `assembly.json` internally. Supported
types are fixed, revolute, and prismatic. See
[`cadquery_candidate.py`](../../examples/full_assembly/cadquery_candidate.py)
for a complete code-only submission.

This is an organizer-owned adapter protocol, not a claim that CadQuery has a
native movable assembly document. It permits deterministic relation, limit,
and canonical-trajectory scoring while keeping the participant submission as
ordinary CadQuery Python code.

## Installation by backend

Install the locked SimpleCADAPI runtime with collision checking enabled.

```powershell
uv sync --locked --extra collision
```

For CadQuery, install its optional runtime.

```powershell
uv sync --locked --extra collision --extra cadquery
```

Install FreeCAD 1.0 separately and
pass `--freecad-command <path-to-FreeCADCmd.exe>` when automatic discovery is
unavailable. `mate-cad backends` declares certified capabilities; actual
runtime availability is still checked when a case is executed.
