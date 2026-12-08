# Score a single case

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root, install the locked environment and the collision-checking dependency:

```sh
uv sync --locked --extra collision
```

## Functional Synthesis

Run the included belt-transmission program against the published behavior contract. Both the example program and the case inputs ship with the repository.

```sh
uv run mate-cad functional run functional-00001 examples/functional-00001/model.py output/functional-demo/run --data-root data
uv run mate-cad functional score output/functional-demo/run output/functional-demo/score --data-root data
```

The score output reports functional quality and whether the mechanism satisfies its contract checks. The runner executes the saved CAD program locally.

## Complete Assemblies

First [download and extract the Complete Assemblies ZIP](download.md). This example runs a saved SimpleCADAPI program for a 16-part annular ball bearing and computes a structured assembly score.

```sh
uv run mate-cad run case complete-assemblies assembly-00286 text-to-assembly examples/assembly-00286/model.py output/assembly-demo/run --backend simplecadapi --profile structured-full-assembly --data-root data
uv run mate-cad score case output/assembly-demo/run output/assembly-demo/score --data-root data
```

Use a new output directory on subsequent runs. See [running and scoring](benchmark/running_and_scoring.md) for batch commands, alternate text profiles, and other CAD interfaces.
