# Running and scoring generated assemblies

This is the public path from a clean checkout to a reproducible result table.

The `run` and `score` commands below cover Complete Assemblies, Pairwise
Assemblies, and their two Given-STEP diagnostics. Functional Synthesis has a
separate public command in section 6 because it produces no unique reference
assembly bundle and must rebuild the candidate under parameter and drive
interventions; it is not silently treated as a geometry task.

## 1. Install and verify the release

```powershell
uv sync --locked --extra collision
uv run mate-cad data validate data
uv run mate-cad backends
```

The default check validates the directory structure, JSON bindings, and file
sizes without rereading every CAD asset. Use `mate-cad data validate data
--deep` only for a final archive integrity check.

The lock file installs the official SimpleCADAPI source at a fixed commit. It
does not look for `../SimpleCADAPI`. Complete and Pairwise CAD archives can be
verified before extraction with `mate-cad data verify-package <directory>`.

## 2. Isolate a task input

```powershell
uv run mate-cad case prepare complete-assemblies assembly-00001 `
  text-to-assembly output/task --data-root data
```

Only the files listed by `case.json.inputs[text-to-assembly]` are copied. A
model or agent reads that workspace and writes ordinary CAD-generating code.
It does not write benchmark ground truth or `assembly.json`.

Natural-Text is selected by default. Add `--text-profile engineering-text` to
prepare the alternate controlled condition; the output workspace still
contains only one prompt.

For `given-step-to-assembly` and `given-step-pairwise-assembly`, preparation
copies every declared occurrence to a distinct
`inputs/given-parts/input-xxxxx.step`. Repeated identical parts therefore remain
visible as repeated files rather than being silently collapsed.

For a SimpleCADAPI Given-STEP submission, `build_assembly(task, assets)` can
load each supplied STEP from its asset record's `path`. Keep imported part
coordinates intact and set placement on the assembly occurrence.

## 3. Execute one case

```powershell
uv run mate-cad run case complete-assemblies assembly-00001 `
  text-to-assembly sources/assembly-00001 output/run-00001 `
  --backend simplecadapi --profile structured-full-assembly --data-root data
uv run mate-cad run validate output/run-00001 --data-root data
```

The submitted path may be a Python project directory or one standalone `.py`
file. Participants do **not** have to rename a function to `build_assembly` or
write `assembly.json`. The runner freezes every Python file, constructs a local
AST function-call graph, follows `__main__`/project roots to known CAD API
construction calls, and records the selected builder and complete call chain in
`source/entry-discovery.json`. The selection is deterministic, uses neither AI
nor ground truth, and works for SimpleCADAPI, FreeCAD, and CadQuery source.
The organizer then creates a `build_assembly` wrapper for
the existing reverse exporter.

The frozen source tree, its hash manifest, the discovery report, the organizer
wrapper, canonical output, and adapter receipt are all bound by `receipt.json`.
Execution uses a private copy of the project, so generated previews or native
files cannot alter the frozen source evidence. Use `structured-full-assembly`
with a backend whose `joint_semantics_export` capability is certified.
Geometry-only backends must use `geometry-assembly`; automatic entry discovery
does not upgrade a backend's metric capabilities.

The SimpleCADAPI adapter has one deliberately narrow partial-output rule. If
the submitted program has already built a valid `Assembly` and the public
`solve_assembly_constraints_rassembly` call itself raises, the adapter preserves
that exact pre-solve assembly for component-level scoring and records
`candidate-constraint-solve-failed` in the adapter receipt. It does not alter
parts, placements, connectors, or constraints. Geometry errors, incorrect API
calls, arbitrary exceptions, and missing return values remain failed candidate
executions with no synthetic output. The organizer's independent constraint
analysis therefore penalizes the preserved assembly while AQS can still give
credit for whatever geometry and relations are measurable.

See [Backend support](backends.md) for the geometry and joint capabilities of
each adapter.

For a multi-file submission, pass the project directory, not one file inside
it. The release accepts UTF-8 Python source only (at most 512 files, 2 MiB per
file, and 16 MiB total) and rejects links/reparse points. Discovery currently
follows statically visible top-level Python functions and imports. Code hidden
behind `eval`, runtime-generated modules, or an unknown required builder
argument fails explicitly as `entry-discovery-failed` or an adapter execution
failure; the benchmark never guesses with an LLM.

The local command is a reproducibility runner, not an operating-system security
sandbox: participant CAD code is arbitrary code. Run untrusted submissions in
an offline disposable VM or container with filesystem and network isolation. A
hosted competition must enforce that boundary outside this Python process.

### Direct STEP-only execution

When a system returns only one assembled STEP file, use the bundled artifact
adapter instead of pretending the file is Python source:

```powershell
uv run mate-cad run case complete-assemblies assembly-00001 `
  text-to-assembly sources/assembly-00001.step output/step-run-00001 `
  --backend step --data-root data
uv run mate-cad run validate output/step-run-00001 --data-root data
uv run mate-cad score case output/step-run-00001 `
  output/step-score-00001 --data-root data
```

The profile defaults to `geometry-assembly`; explicitly requesting
`structured-full-assembly` produces a receipted `unsupported-capability`
failure. The input must be one regular non-link `.step`/`.stp` file, 512 MiB or
smaller. No entry discovery or participant-authored JSON is involved.

## 4. Execute a batch

Prefer one project at `sources/<case-id>/`. A standalone
`sources/<case-id>.py` is also accepted. Supplying both forms for the same case
is rejected as ambiguous. Missing submissions are retained as failed cases
instead of disappearing from the denominator.

For `--backend step`, use `sources/<case-id>.step` or
`sources/<case-id>.stp` instead. Supplying both extensions is rejected as
ambiguous; missing files remain failed cases. The batch command otherwise uses
the same receipt, resume, scoring, and validation path.

```powershell
uv run mate-cad run batch complete-assemblies text-to-assembly sources `
  output/step-batch/run --backend step `
  --system-id step-system --system-version v1 --data-root data
```

```powershell
uv run mate-cad run batch complete-assemblies text-to-assembly sources `
  output/assembly-batch/run --backend simplecadapi `
  --profile structured-full-assembly `
  --system-id my-system --system-version v1 --data-root data
uv run mate-cad run validate-batch output/assembly-batch/run `
  --data-root data
```

Use repeated `--case-id` arguments to select a specific set of cases. Compare
systems over the same declared case set. After an interruption, repeat the
command with `--resume` to reuse verified case receipts.

## 5. Score and obtain the table

```powershell
uv run mate-cad score batch output/assembly-batch/run `
  output/assembly-batch/score --data-root data
uv run mate-cad score validate-batch output/assembly-batch/score `
  --execution-batch output/assembly-batch/run --data-root data
```

The score directory contains:

- `summary.csv`: one profile-specific row with SUC, the valid-output count,
  conditional mean AQS and its 95% confidence interval, and difficulty-macro
  AQS. Strict ASR remains a diagnostic;
- `case-results.csv`: every case's `suc_pass`, AQS for valid outputs, strict
  diagnostic flag, failure code, and score hash;
- `batch-score.json`: the authoritative receipt binding the release, system,
  backend, profile, case scores, aggregate, and both CSV hashes;
- `scores/<case-id>/`: deterministic evidence and score for each case.

Each Given-STEP case score also contains `given_parts_provenance`: an
organizer-computed, exact-byte binding from every delivered input role to one
canonical output occurrence. This is audit evidence for inventory preservation,
not a participant-provided assertion.

Candidate or adapter failures—missing source, failed entry discovery, timeout,
crash, unsupported capability, or missing canonical output—receive zero case
quality records and remain in the SUC denominator.
Failed and invalid outputs are excluded from continuous GRPFK and mean-AQS
averages. The case CSV leaves their quality values empty; raw failed-case
records may retain zero placeholders, which are not measurements to average.
A scorer timeout or crash is owned by benchmark
infrastructure: the batch is marked `official_score_valid=false` and no
aggregate is issued. It is never silently counted against the submitted model.

Single-case diagnosis uses `mate-cad score case` followed by
`mate-cad score validate`. Add `--recompute` only when a second full CAD
kernel measurement is desired; ordinary validation already verifies every
receipt and evidence hash.

## 6. Run and score Functional Synthesis

Functional candidates are standalone UTF-8 Python files using SimpleCADAPI and
defining `build(parameters, drives)`. This explicit parameterized entry is
necessary because the evaluator repeatedly rebuilds the mechanism at the
ranges declared in `contract.json`; it is not an arbitrary naming convention
for ordinary one-shot assembly generation.

```powershell
uv run mate-cad case prepare functional-synthesis functional-00027 `
  functional-synthesis output/functional-input --data-root data
uv run mate-cad functional run functional-00027 generated.py `
  output/functional-run --data-root data
uv run mate-cad functional validate-run output/functional-run `
  --data-root data
uv run mate-cad functional score output/functional-run `
  output/functional-score --data-root data
uv run mate-cad functional validate-score output/functional-score `
  --execution-directory output/functional-run --data-root data
```

The run freezes the source and binds it to `benchmark.json`, `dataset.json`,
`case.json`, the published contract, the deterministic compiler catalog, and
the intervention configuration. The score reports contract-check, public and
hidden scenario, trajectory, and per-layer pass rates. For each valid state,
we normalize numerical deviations beyond the accepted intervals by the
prescribed scales and compute their root-mean-square error `E`. Its quality is
`1 / (1 + E)`. States without a valid mechanism or with changing mechanism
topology within a trajectory receive zero quality; `functional_quality` is
the mean across states. `functional_success` still requires every deterministic
scenario and trajectory to pass.

The local evaluator prevents ordinary crashes and timeouts from taking down the
runner, but it is not an operating-system security sandbox. Evaluate untrusted
code in the same disposable offline VM boundary required by the assembly
runner.

For the full 57-case benchmark, place exactly one standalone source file at
`sources/<case-id>.py` and use the resumable batch path:

```powershell
uv run mate-cad functional run-batch sources `
  output/functional-batch/run `
  --system-id my-system --system-version v1 --data-root data
uv run mate-cad functional validate-run-batch `
  output/functional-batch/run --data-root data
uv run mate-cad functional score-batch `
  output/functional-batch/run `
  output/functional-batch/score --data-root data
uv run mate-cad functional validate-score-batch `
  output/functional-batch/score `
  --execution-batch output/functional-batch/run --data-root data
```

Pass `--resume` to `run-batch` or `score-batch` after an interrupted process.
Missing or rejected submissions receive zero quality. Complete reports for
functionally incorrect submissions receive quality according to their measured
deviations. An execution that returned no functional report (e.g. timeout) has
no measured quality and is excluded from the mean; summary tables record the
quality denominator. Such cases remain in the strict success denominator.
A benchmark scoring-infrastructure failure instead sets
`official_score_valid=false` and suppresses the aggregate. The final directory contains hash-bound
`summary.csv`, `case-results.csv`, `batch-score.json`, and each per-case score.
It reports mean `functional_quality`, its 95% confidence interval, Functional
Success Rate, four diagnostic dimension means, per-layer means, and
difficulty-stratified summaries. Only a valid full-coverage batch is marked
leaderboard-eligible.
