"""Trusted subprocess worker for one case-centric deterministic score."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..release_scoring import _score_published_case_in_process


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--staging-directory", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--max-surface-samples", type=int, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    summary = _score_published_case_in_process(
        args.execution_directory,
        args.output_directory,
        data_root=args.data_root,
        max_surface_samples=args.max_surface_samples,
        staging_directory=args.staging_directory,
    )
    print(json.dumps(asdict(summary), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
