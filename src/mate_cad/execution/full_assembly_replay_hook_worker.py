"""Fresh-process worker for one hash-bound Full-Assembly replay hook."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("replay_file", type=Path)
    args = parser.parse_args()
    replay_path = args.replay_file.expanduser().resolve(strict=True)
    spec = importlib.util.spec_from_file_location("mate_cad_candidate_replay", replay_path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot import candidate replay file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hook = getattr(module, "mate_cad_replay", None)
    if not callable(hook):
        raise ValueError("replay.py must expose mate_cad_replay()")
    result = hook()
    if not isinstance(result, dict):
        raise ValueError("mate_cad_replay() must return a dict")
    print(json.dumps(result, allow_nan=False, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
