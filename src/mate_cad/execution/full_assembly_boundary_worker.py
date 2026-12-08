"""Crash-isolated fixed-budget surface ICP and solid IoU for one B-Rep pair."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..full_assembly_geometry import UnsafeMaterialIoUError, _unsafe_boundary_registration_metrics
from ..geometry_registration import TrimmedFaceSamplingError
from .boundary_client import _PREFIX


def _serve() -> int:
    for line in sys.stdin:
        try:
            request = json.loads(line)
            target = Path(request.pop("target_path")).resolve(strict=True)
            candidate = Path(request.pop("candidate_path")).resolve(strict=True)
            reply = {"result": _unsafe_boundary_registration_metrics(target, candidate, **request)}
        except UnsafeMaterialIoUError as error:
            reply = {"error": f"{type(error).__name__}: {error}", "stage": "material-iou"}
        except TrimmedFaceSamplingError as error:
            reply = {"error": f"{type(error).__name__}: {error}", "stage": "surface-trim"}
        except Exception as error:
            reply = {"error": f"{type(error).__name__}: {error}"}
        print(_PREFIX + json.dumps(reply, allow_nan=False), flush=True)
    return 0


def main() -> int:
    if sys.argv[1:] == ["--server"]:
        return _serve()
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-path", type=Path, required=True)
    parser.add_argument("--candidate-path", type=Path, required=True)
    parser.add_argument("--max-surface-samples", type=int, required=True)
    parser.add_argument("--candidate-uniform-scale", type=float, required=True)
    parser.add_argument("--normalization-scale", type=float, required=True)
    parser.add_argument("--strict-invariants", action="store_true")
    parser.add_argument("--sampled-landmarks", action="store_true")
    args = parser.parse_args()
    result = _unsafe_boundary_registration_metrics(
        args.target_path.resolve(strict=True),
        args.candidate_path.resolve(strict=True),
        max_surface_samples=args.max_surface_samples,
        candidate_uniform_scale=args.candidate_uniform_scale,
        strict_invariants=args.strict_invariants,
        normalization_scale=args.normalization_scale,
        sampled_landmarks=args.sampled_landmarks,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
