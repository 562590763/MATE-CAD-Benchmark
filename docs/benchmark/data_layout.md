# Published data layout

The release places each case's inputs and scoring references under its dataset.

| Task ID | Inputs provided to the evaluated system |
| --- | --- |
| `text-to-assembly` | Natural-Text or Engineering-Text |
| `image-to-assembly` | An image of the assembled product |
| `pairwise-text-to-assembly` | Natural-Text or Engineering-Text |
| `functional-synthesis` | A prompt and an executable behavior contract |
| `given-step-to-assembly` | One STEP per physical occurrence |
| `given-step-pairwise-assembly` | Two STEP parts |

The two Given-STEP tasks evaluate assembly with supplied parts. Task preparation
exposes the selected inputs. The scorer reads the reference placements and joints.

```text
data/
  README.md
  benchmark.json
  FUSION360GALLERY_LICENSE.md
  complete-assemblies/
    dataset.json
    cases/
      assembly-00001/
        case.json
        natural-prompt.txt
        engineering-prompt.txt
        image.png
        assembly.step
        assembly.json
        evaluation.json
        parts/
          part-00001.step
          ...
  pairwise-assemblies/
    dataset.json
    cases/
      pairwise-assembly-00001/
        case.json
        natural-prompt.txt
        engineering-prompt.txt
        assembly.step
        assembly.json
        parts/
          part-00001.step
          part-00002.step
  functional-synthesis/
    dataset.json
    cases/
      functional-00001/
        case.json
        prompt.txt
        contract.json
```

Both CAD archives include the top-level Fusion 360 Gallery Dataset license.
`packages.json` lists each archive's size and SHA-256. Each ZIP contains a
`PACKAGE.json` for per-file integrity checks.

`case.json` is the only index a user needs. It records difficulty, supported
tasks, files supplied for each task, reference files, units, counts, file sizes,
checksums, and scorer profiles. The runner and scorer use checksums to bind
references and supplied parts to the published files.

Functional Synthesis has 57 evaluation cases. Each contract probes the
mechanism's behavior under changes to its parameters and drives.

The `parts/` directory contains one STEP file per unique part definition;
`assembly.json` records repeated occurrences and placements. `assembly.step`
contains the assembled geometry. This avoids duplicating the same bolt or nut
STEP many times while still representing every occurrence.

For a Given-STEP diagnostic, `case.json.inputs` repeats a stored part path once
per physical occurrence. `case prepare` materializes those references as
distinct `input-xxxxx.step` files, so four identical bolts are four task inputs
without storing the same bytes four times in the release.

For Complete Assemblies, `assembly.json` is the normalized
`mate-cad-full-assembly-ground-truth-1.0` record used directly by the
scorer, not the raw Fusion export. It retains BOM, hierarchy, instances,
occurrences, poses, joints, contacts, materials, and physical properties. The
raw source schema is construction provenance and is not published as a second,
confusing assembly record.
`evaluation.json` records the expected degrees of freedom and trajectory
settings used by the scorer. Input images are supplied for Complete
Assemblies. Pairwise Assemblies use text and the optional supplied parts.

Functional-Synthesis intentionally has no unique reference STEP. Its prompt and
behavior contract admit multiple geometrically different correct mechanisms;
inventing one geometry as the only ground truth would contradict the task.
`contract.json` is an executable engineering input, while `prompt.txt` is its
human-readable rendering. Public case IDs use the stable
`functional-NNNNN` form. `case.json.provenance.source_case_id` retains the
internal grammar/compiler identifier for reproducibility without putting long
implementation-derived names in the public directory layout.

Natural-language prompts are not required to be unique identifiers.
`functional-00023` through `functional-00026`, for example, intentionally
share one human-readable mechanism request while their public `contract.json`
files contain different numeric assertion coefficients. The complete task
input is prompt plus contract, so these are parameterized contract variants,
not duplicate targets hidden behind identical text.

All released cases are evaluation cases.

Keeping reference answers beside inputs does not mean the evaluated agent sees
them. The official task runner reads `case.json.inputs[task_id]` and exposes
only those files to the agent. Organizer preflight may read reference Joint
types to check backend compatibility without exposing them to the agent.
The scorer compares reference geometry and assembly results after submitted
code execution or artifact normalization has finished. This
keeps the downloadable dataset easy to
inspect without leaking ground truth during a correctly run evaluation.

The Complete and Pairwise release has two text profiles: `natural-prompt.txt`,
the default Natural-Text description, and `engineering-prompt.txt`, the
alternate Engineering-Text condition. `case.json.input_variants` binds both while
`case.json.inputs` keeps Natural-Text as the default. A runner must select one
available profile and must never concatenate or expose both.

## Evaluation subsets

The paper uses the following case selections. Each list contains one public case
ID per line and includes every selected case.

| Experiment | Cases | Case IDs |
| --- | ---: | --- |
| Complete Assemblies main experiments | 200 | [Main subset](evaluation-case-ids/complete-assemblies-main.txt) |
| Complete Assemblies CAD backend comparison | 200 | [CAD backend subset](evaluation-case-ids/complete-assemblies-cad-backends.txt) |
| Pairwise Assemblies | 200 | [Pairwise subset](evaluation-case-ids/pairwise-assemblies.txt) |

The Functional Synthesis evaluation uses all 57 cases.

## Code layout

The public evaluator is organized by responsibility.

```text
src/mate_cad/
  adapters/       # execute code or ingest artifacts, then normalize backend output
  data/           # readers and validators for scoring references
  execution/      # isolated CAD and evidence workers
  *.py            # deterministic task/evaluation modules and the small public CLI
```

Run and score commands store their receipts and measurements in the output
directories you pass on the command line. See [running and scoring](running_and_scoring.md)
for the expected outputs.
