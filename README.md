<h1 align="center"><img src="assets/mate-title.svg" width="850" alt="MATE-CAD: Mechanical Assembly Testing and Evaluation for CAD Generation"></h1>

<p align="center">
  <a href="https://562590763.github.io/MATE-CAD-Benchmark/"><img alt="Project Page" src="https://img.shields.io/badge/Project%20Page-Website-blue.svg"></a>
  <a href="https://arxiv.org/abs/2612.24648"><img alt="arXiv Paper" src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg"></a>
  <a href="https://github.com/562590763/MATE-CAD-Benchmark"><img alt="Code on GitHub" src="https://img.shields.io/badge/Code-GitHub-black.svg"></a>
</p>

MATE-CAD evaluates generated CAD assemblies on part geometry, connectivity, relative placement, physical consistency, and joint motion. It also tests whether generated mechanisms satisfy executable behavior specifications.

![MATE-CAD workflow from CAD references and paired inputs to generated assemblies and deterministic evaluation](assets/benchmark-overview.png)

## Benchmark demo

https://github.com/user-attachments/assets/9df50fd9-1175-4cc1-9a78-ef6abe9ee6a3

[Download MP4](assets/mate-cad-demo.mp4?raw=true)

## Datasets

| Dataset | Cases | Task |
| --- | ---: | --- |
| Complete Assemblies | 411 | Assembly reconstruction from text or an image |
| Pairwise Assemblies | 2,668 | Two-part assembly reconstruction from text |
| Functional Synthesis | 57 | Mechanism generation from behavior specifications |

The assembly archives are available in the [data release](https://github.com/562590763/MATE-CAD-Benchmark/releases/tag/v0.1.0). See the [case IDs used in the paper](docs/benchmark/data_layout.md#evaluation-subsets). Functional Synthesis ships with the repository.

## Language model leaderboard

Models are ranked by mean Assembly Quality Score (AQS) on the same 200 Complete Assemblies cases using CAD-Agent, Engineering-Text, and SimpleCADAPI.

| Rank | Model | Mean AQS | Success rate |
| ---: | --- | ---: | ---: |
| 1 | GPT-6 Astra | **0.641** | 193/200 · 96.5% |
| 2 | Kimi K3 | 0.616 | **196/200 · 98.0%** |
| 3 | GPT-6.1 Sol | 0.612 | 192/200 · 96.0% |
| 4 | Qwen3.8-Max | 0.598 | 185/200 · 92.5% |
| 5 | Gemini 4 Neon | 0.593 | 184/200 · 92.0% |
| 6 | Grok 4.7 | 0.564 | 182/200 · 91.0% |
| 7 | Claude Sonnet 5.5 | 0.531 | 183/200 · 91.5% |
| 8 | DeepSeek-V4.1-Flash-1017 | 0.447 | 195/200 · 97.5% |

[Leaderboard CSV](leaderboard/leaderboard.csv)

## Quickstart

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) to install the scoring environment.

```sh
uv sync --locked --extra collision
```

The [single-case walkthrough](docs/quickstart.md) runs and scores an included CAD program. See [CAD backend examples](docs/benchmark/backends.md#run-a-backend-example) for SimpleCADAPI, FreeCAD, and CadQuery, or the [batch guide](docs/benchmark/running_and_scoring.md) to score multiple cases.

## Licenses

Evaluation code is released under the [AGPL-3.0 license](LICENSE). Derived Complete and Pairwise CAD data retain the [Fusion 360 Gallery Dataset license](data/FUSION360GALLERY_LICENSE.md) for non-commercial research.
