"""Subprocess worker that evaluates one trusted-local candidate module."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType

from mate_cad.adapters import SimpleCADBackend
from mate_cad.compiler import get_compiled_case
from mate_cad.evaluator import EvaluationConfig, evaluate_candidate

class _ModuleCandidate:
    def __init__(self, module: ModuleType) -> None:
        build = getattr(module, "build", None)
        if not callable(build):
            raise TypeError("candidate module must define callable build(parameters, drives)")
        self._build = build

    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ):
        return self._build(parameters, drives)


def _load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("mate_cad_submission", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load candidate module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--compiled-case", required=True)
    parser.add_argument("--public-scenarios", type=int, default=3)
    parser.add_argument("--hidden-scenarios", type=int, default=0)
    parser.add_argument("--public-seed", type=int, default=1729)
    parser.add_argument("--hidden-seed", type=int, default=104729)
    parser.add_argument("--trajectory-steps", type=int, default=0)
    parser.add_argument("--parameter-trajectory-steps", type=int, default=0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    definition = get_compiled_case(args.compiled_case)
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            candidate = _ModuleCandidate(_load_module(args.candidate.resolve()))
            report = evaluate_candidate(
                candidate,
                SimpleCADBackend(),
                definition.contract,
                EvaluationConfig(
                    public_scenarios=args.public_scenarios,
                    hidden_scenarios=args.hidden_scenarios,
                    public_seed=args.public_seed,
                    hidden_seed=args.hidden_seed,
                    trajectory_steps=args.trajectory_steps,
                    parameter_trajectory_steps=args.parameter_trajectory_steps,
                ),
            )
    print(json.dumps(report.to_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
