# Deterministic evaluation

MATE-CAD evaluates the executed CAD result. The adapter exports B-Rep part
files and a canonical assembly record. The scorer compares that record and
geometry with the case references.

## Metric groups

Complete Assemblies use the following groups when applicable:

| Group | What it asks |
| --- | --- |
| Execution and validity | Did the code run, and can the CAD kernel open every predicted part as one valid solid B-Rep? |
| Inventory and geometry | Are the right part occurrences present, and does each matched part have the correct solid shape? |
| Relative pose | Are matched occurrences placed and oriented correctly relative to one another? |
| Joint semantics | Are the mate/joint types, connected occurrences, faces/axes, limits, and directions correct? |
| Constraint state | Is the result neither under-constrained nor over-constrained, with the expected remaining DOF and low residual error? |
| Physical assembly | Are there unintended collisions, excessive penetration, or impossible clearances? |
| Motion | Do applicable joints reach the expected range while preserving loop closure and part trajectories? |

Pairwise Assemblies use the same ideas but specialize matching to two generated
parts and all valid reference joint alternatives. Functional Synthesis does
not require a particular reference shape; it executes hidden parameter and
drive interventions and checks the behavior contract.

Scoring is invariant to participant-chosen identifiers and to swapping the two
ends of a joint when all directed data are transformed consistently. For a
one-dimensional finite joint, reversing its endpoints changes `[lower, upper]`
to `[-upper, -lower]` and reverses the canonical trajectory order; this is the
same physical motion set and is not penalized. Swapping endpoints without the
corresponding limit transformation remains a different motion definition.

For Text/Image generation, the scorer also removes one **global similarity
gauge**: the whole candidate may use a different origin, orientation, and one
uniform length scale. The organizer derives a single candidate-to-reference
scale from the total occurrence-weighted material volume, then applies that
same factor to every part, placement translation, connector origin,
translational joint limit, and trajectory state. It never rescales parts
independently, so wrong relative dimensions, clearances, placements, and motion
still lose score. Given-STEP diagnostics use identity scale because those input
files must be preserved.

Some exact authoring facts are retained as diagnostics but are not primary
quality gates for generated geometry:

- B-Rep face/edge/vertex counts, because the same solid can have several valid
  CAD feature/topology decompositions;
- nested subassembly grouping, because a flat and a nested product tree can
  describe the same physical assembly;
- which occurrence is marked grounded, because choosing another reference
  body does not change the relative mechanism when the constraint/DOF solve is
  otherwise equivalent.

The scorer still reports topology-match rate, hierarchy F1, and grounding F1.
Given-STEP byte preservation remains exact, and the physical solver still
penalizes missing or inconsistent anchoring, under-constraint, or
over-constraint.

## Primary metrics and the secondary summary

The benchmark does not reduce an assembly to one global point cloud. It first
establishes a one-to-one correspondence between predicted and reference part
occurrences. Geometry is then evaluated per matched part after removing only
the allowed global scale and each part's irrelevant local rigid frame. The
assembled placements are not discarded: they are evaluated separately by the
relative-pose metrics.

The primary report keeps the familiar CAD-generation quantities separate:

| Result | Definition |
| --- | --- |
| execution rate | fraction of cases that produce a scoreable submission |
| valid-B-Rep case rate | fraction of cases in which every predicted part is one valid solid B-Rep |
| occurrence coverage | matched occurrences divided by the larger of predicted and reference occurrence counts |
| Part-IoU | sum of matched solid IoUs weighted by reference occurrence volume, divided by total reference material volume plus the scaled volume of unmatched predictions |
| Part-CD | mean symmetric surface distance for matched parts, normalized by the larger aligned part inertia length |
| Part-HD95 / Part-HD | robust 95th-percentile and maximum symmetric surface error, normalized by the larger aligned part inertia length |
| Assembly Graph F1 | F1 of the predicted and reference joint edges after occurrence correspondence |
| joint/type/connector results | joint type accuracy plus connector face/axis and limit errors |
| relative-pose results | rotation error in degrees and translation error divided by assembly diagonal |
| physical and motion results | unintended penetration, constraint/DOF correctness, and trajectory errors on applicable cases |

Part-IoU, Part-CD, and Part-HD are not averaged together: they expose different
failure modes. B-Rep validity is also not inserted as a numeric term in a
geometry average. If a part is invalid or absent, its IoU is unmeasurable and
therefore contributes zero; the separate validity and execution rates show why.
CD and HD are conditional on measurable matched parts, so they must always be
reported with occurrence coverage and the valid-B-Rep rate rather than alone.
Volume, area, bounding-box, and topology statistics remain correspondence or
diagnostic evidence. They do not enter Part-IoU or the geometry quality
dimension.

This part-aware definition matters for assemblies. A global assembly CD can
hide a missing small fastener behind a large housing, lose which surface came
from which part, and give a fused single solid a deceptively good result.
Matching individual occurrences retains part identity. Reference-volume
weighting makes the effect of each missing or mismatched part proportional
to its material size rather than treating all missing parts equally.

Correspondence itself is also geometry-led rather than score-led. The
organizer solves the one-to-one assignment that maximizes the sum of pairwise solid IoUs. Joint-graph
signature and assembled pose are used only to break matches whose IoU is equal
to six decimal places, as happens with repeated identical fasteners. Volume,
area, bounding boxes, relation accuracy, and pose accuracy cannot compensate
for a worse-IoU pairing.

Report **Generation Success Rate (SUC)** together with the GRPFK quality vector
and mean AQS. SUC measures whether a valid final assembly was produced; the
continuous quality scores measure its agreement with the reference. Part-CD,
HD95, and HD provide supplementary shape measurements. Raw execution status,
individual validity checks, and strict acceptance flags remain diagnostics.

## Generation success and assembly quality

AQS uses five non-overlapping questions, abbreviated **GRPFK**. Each term
is in `[0, 1]`. Reference-based translational comparisons use `D`, the
bounding-box diagonal of the reference in its nominal assembled pose, while
angular errors are measured relative to `pi`, a half-turn. The score does not
mix Boolean validity flags, tolerance passes,
mass properties, and continuous distances into one hidden weighted formula.

| Term | Sole question | Continuous definition |
| --- | --- | --- |
| **G — Geometry** | Were the correct part solids generated? | volume-weighted Part-IoU after one-to-one correspondence; missing reference occurrences add no overlap, and extra predictions contribute their scaled volume only to the denominator |
| **R — Relations** | Are the correct occurrence pairs connected? | Assembly Graph F1 over the occurrence-mapped joint-edge multiset |
| **P — Pose** | Are corresponding parts in the correct nominal relative arrangement? | mean symmetry-aware relative `SE(3)` similarity over every pair of matched occurrences, with translation divided by `D` and rotation by 180 degrees |
| **F — Physical feasibility** | Do the parts fit and have the expected freedom to move relative to one another? | one minus the root-sum-square of unintended penetration, constraint residual, and internal DOF disagreement; the six rigid-body modes of an ungrounded assembly are excluded, and sampled-motion penetration and closure residual are included when present |
| **K — Kinematics** | Do corresponding joints permit the correct motion? | partial-credit similarity of the joints' 6-D instantaneous motion subspaces, connector sides, finite limits, and applicable trajectory behavior |

The exact continuous normalizations are deliberately short:

- `P_pair = 1 - sqrt(((theta/pi)^2 + (translation/D)^2) / 2)`, after
  clipping each normalized error to one and choosing the best certified part
  symmetry; P is the mean over all matched occurrence pairs.
- `F = 1 - clip(sqrt(e_penetration^2 + e_constraint^2 + e_DOF^2))`.
  Translational constraint residuals are divided by `D`, angular residuals are
  in radians, and excess overlap is divided by total predicted material
  volume. `e_DOF = |d_pred - d_GT| / max(1, d_pred, d_GT)` compares the global
  free-DOF counts continuously. Geometry-only F contains only the observable
  penetration term. Independent physical violations therefore accumulate,
  while an exact collision-free, solved, correctly constrained assembly still
  receives one.
- Each joint becomes a 6-D allowable-motion subspace. Its subspace error is
  the normalized Frobenius distance between the two orthogonal projectors;
  revolute axes include their line location, not only direction. Finite linear
  range endpoints are divided by `D`, angular endpoints by `pi`. The two
  connector-side errors, all finite range-endpoint errors, motion/range errors,
  and local/trajectory errors are combined by their normalized root-mean-square
  rather than a worst-component bottleneck. Local K is the mean over
  endpoint-matched joints. This gives continuous partial credit without
  changing the natural units or adding empirical weights.

R deliberately contains no joint type, axis, range, geometry, or pose term.
Those facts belong to K, G, and P respectively. P is conditional on matched
parts, while the missing-part penalty is owned by G. F's global free-DOF count
measures whether the complete constraint system is under- or over-constrained;
K instead measures the direction and extent of individual joint motion. K
averages endpoint-matched joint quality rather than inserting edge
precision/recall again; if no joint can be matched, its conditional motion
quality is unavailable and its AQS contribution is zero, because no predicted
motion can be compared. Geometry-led
correspondence and symmetry gauges provide coordinates for P and K, but their
G value is never averaged into either score.

For a scoreable Structured result,
`AQS = (G + R + P + F + K) / 5`. Geometry Assembly uses the same definitions
where observable and reports `(G + P + F) / 3`; there R and K are `null`, and F
contains the rest-state penetration term because STEP has no declared joint
constraints. The arithmetic mean is intentionally visible and unweighted.
Strict, non-compensatory acceptance remains available as an ASR diagnostic;
it is not the generation-success criterion.

The primary reports contain:

- **SUC**, the fraction of all requested cases producing a nonempty assembly
  with valid solid B-Reps and readable assembly records;
- **mean AQS and component scores**, computed only over those valid final
  assemblies. Failed or invalid outputs are excluded, not averaged as zeros.

`assembly_generation_succeeded` applies the same rule to Complete, Given-Parts,
and Pairwise scores, using existing case measurements. It checks readable
output records, positive part and occurrence counts, and valid B-Reps. It does
not require correct reference counts, shapes, joints, poses, collision-free
motion, or strict acceptance. The main aggregate exposes `rates.suc` and
`successful_case_count`. Public batch summaries expose `suc`.
Quality means and confidence intervals are `null` when no case succeeds.

Complete results keep **Geometry Assembly** and **Structured Full-Assembly**
profiles separate. A geometry-only backend can report Geometry AQS but
cannot claim structured joint, constraint, or motion success. Pairwise reports
SUC and Pairwise AQS. Functional Synthesis reports continuous contract quality and
Functional Success Rate. Backend-certification scores are diagnostics and are
never averaged into model generation scores.

The AQS profile coverage is:

| Profile | Dimensions entering AQS |
| --- | --- |
| Complete Geometry Assembly | G, P, F |
| Complete Structured Full-Assembly | G, R, P, F, K |
| Pairwise Geometry Assembly | G, P, F |
| Pairwise Structured | G, R, P, F, K |

Validity, Part-CD, Part-HD95, Part-HD, joint-type accuracy, connector accuracy,
axis/line errors, limit error, collision pass, solver/DOF pass, trajectory pass,
topology-match rate, hierarchy F1, and grounding F1 remain available as separate
measurements outside the AQS aggregation.

The direct STEP-only backend participates in Geometry Assembly scoring for both
Complete and Pairwise cases. Its available dimensions are G, P, and F.
Recoverable product hierarchy is reported as a
diagnostic; empty CAD product containers are not counted as material hierarchy
nodes. STEP-only scores do not include relation, constraint-state, or
kinematic dimensions.

Byte-different STEP round-trips are not automatically treated as different
geometry. Geometry metric `mate-cad-geometry-2.2` considers the complete
Cartesian table of unique part definitions, including assemblies with more than
16 pairs. Approximate mass/topology signatures no longer prune candidates.
Repeated occurrences share their definition-level measurement. A complete
exact-SHA cover can still certify matching geometry without kernel comparison.

Both input styles use the same geometry protocol. A single whole-assembly scale
is applied before registration; individual parts are never independently
rescaled. Area-weighted surface sampling uses a local RNG seeded at 1729
(default 600 samples per part). When a face cannot be tessellated, its points
are sampled on the original trimmed CAD surface. Identity plus 24
principal-inertia frame initializations are ranked by symmetric point-cloud CD;
the best three receive at most 40 rigid ICP iterations using at most 256 points.
There is no post-ICP normalization. Material IoU selects between the best
unrefined initialization and the best final CD candidate, a fixed two-candidate
budget with no rerun-and-keep-best policy.

For each alignment, we use solid Boolean IoU when the kernel returns a
consistent result. A shared interior point can disprove a zero intersection.
If neither Boolean tolerance yields a reliable result, we estimate IoU at the
same alignment on one shared $256^3$ rectangular grid. If a closed mesh cannot
be obtained, occupancy is measured by intersecting rays with the original
B-Rep and checked against its material volume. Both parts use the same cell
sizes and origin; neither is independently rescaled. The pair evidence records
the selected IoU method.

CD is the mean of both directed mean Euclidean distances; HD is their maximum,
and HD95 the maximum of their 95th percentiles. These are finite-sample estimates,
normalized by the larger of the two part inertia lengths after global scale
alignment. For uniform-density volume mass `m` and central inertia tensor `I`,
this length is `sqrt(6 trace(I) / m)`: invariant to translation and rotation,
linear in scale, and equal to the diagonal of a solid box. It also sets sampling
deflection and ICP stopping tolerances; no individual part is rescaled.
Finite sampling and CAD-kernel tolerances still limit numerical invariance:
remeshing a STEP round-trip may change face triangulation and thus sampled
CD/HD, even with the same seed. The normalization itself does not depend on
orientation; bitwise-identical distances across different tessellations are
not guaranteed.
IoU uses CAD-kernel solid
intersection/union volumes. Boolean-certified equality (IoU within 1e-9 of one)
sets surface errors to zero, avoiding point-cloud self-sampling error. Kernel
tolerances still apply; these are not mathematically exact shape measurements.
Each evidence record binds the metric version, backend and sampling diagnostics.
If a native worker stops, isolated retries can use another fixed mixed-surface
sample or bypass the Boolean with ray-based occupancy. The first completed
measurement is used. An unresolved failure is a scoring error, not IoU zero. A candidate with a
physically inconsistent solid boundary is rejected only when independent
integrations confirm both an out-of-bounds mass center and negative central
inertia. Successfully computed empty intersections do have IoU zero.
Batch reports count scoring failures separately and withhold an official
aggregate while scoring is incomplete, rather than treating failures as model
errors or silently averaging a reduced case set.
Reproducibility requires the same pinned CAD/NumPy environment, sample count and
metric version.
Case score receipts and batch progress bind the geometry metric version and
surface-sample budget. Resuming requires both to match the current scorer and
requested configuration. Mismatches are rejected without overwriting old scores;
rescore the saved model output in a fresh score directory, without regenerating
the model.

## Determinism and leakage boundary

Primary scoring uses CAD-kernel measurements, canonical graph comparison,
constraint analysis, collision checks, and executable behavior tests. Optional
LLM/VLM review can help diagnose failures but cannot change pass/fail.

Although references are distributed in the same inspectable case directory,
the official runner copies only `case.json.inputs[task_id]` into the evaluated
workspace. Organizer preflight reads reference Joint types to reject unsupported
backend/case combinations; these types are not exposed to the participant.
Geometric scoring and reference comparison follow participant code execution or
artifact normalization. A
hosted competition must additionally isolate the process from the original
data root.
