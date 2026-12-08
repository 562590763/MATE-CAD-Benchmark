# Download the benchmark

Download the archives and checksum manifest from the [benchmark data release](https://github.com/562590763/MATE-CAD-Benchmark/releases/tag/v0.1.0).

| Release asset | Contents |
| --- | --- |
| mate-cad-complete-assemblies.zip | 411 cases with Natural-Text, Engineering-Text, input images, reference STEP files, and scoring parameters |
| mate-cad-pairwise-assemblies.zip | 2,668 text-input cases with both text profiles, reference STEP files, and joint alternatives for scoring |
| packages.json | File sizes, per-archive SHA-256 hashes, and case counts |

Functional Synthesis ships with the repository. Its 57 cases contain prompts and executable behavior contracts.

STEP headers omit local authoring metadata. The STEP geometry and joint references are preserved, and the checksums apply to the release files.

Keep the two ZIPs and their manifest together to check their integrity:

```sh
uv run mate-cad data verify-package path/to/downloads
```

Extract the `data/` directory from each ZIP into the repository root and merge
the two directories. The shared files under `data/` are identical. Each ZIP's
top-level `PACKAGE.json` stays with its archive. Check the resulting layout:

```sh
uv run mate-cad data validate data
```

See the [case layout](benchmark/data_layout.md) for inputs and scoring references. The derived CAD files follow the [Fusion 360 Gallery Dataset license](../data/FUSION360GALLERY_LICENSE.md).
