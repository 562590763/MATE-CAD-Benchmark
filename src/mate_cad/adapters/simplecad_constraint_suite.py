"""Pinned SimpleCADAPI distribution provenance for scoring receipts."""

from __future__ import annotations

import importlib.metadata
import json

SIMPLECADAPI_CERTIFIED_COMMIT = "a126f1c28e434890e1df9a4f98815e414d7317c7"
SIMPLECADAPI_CERTIFIED_REPOSITORY = "https://github.com/NiJingzhe/SimpleCADAPI.git"
SIMPLECADAPI_CERTIFIED_DISTRIBUTION = "2.0.4b1"
SIMPLECADAPI_CERTIFIED_VERSION = (
    f"{SIMPLECADAPI_CERTIFIED_DISTRIBUTION}+git.{SIMPLECADAPI_CERTIFIED_COMMIT}"
)


def validate_simplecadapi_certified_install() -> dict[str, str]:
    """Verify that the installed package is the exact official locked source."""

    distribution = importlib.metadata.distribution("simplecadapi")
    version = distribution.version
    if version != SIMPLECADAPI_CERTIFIED_DISTRIBUTION:
        raise RuntimeError(
            "SimpleCADAPI distribution version differs from the certified lock: "
            f"{version}"
        )
    raw = distribution.read_text("direct_url.json")
    if raw is None:
        raise RuntimeError("SimpleCADAPI install has no direct_url.json commit provenance")
    try:
        direct = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("SimpleCADAPI direct_url.json is invalid") from error
    vcs = direct.get("vcs_info") if isinstance(direct, dict) else None
    if (
        direct.get("url") != SIMPLECADAPI_CERTIFIED_REPOSITORY
        or not isinstance(vcs, dict)
        or vcs.get("vcs") != "git"
        or vcs.get("commit_id") != SIMPLECADAPI_CERTIFIED_COMMIT
        or vcs.get("requested_revision") != SIMPLECADAPI_CERTIFIED_COMMIT
    ):
        raise RuntimeError("SimpleCADAPI install is not the certified official commit")
    return {
        "distribution_version": version,
        "repository": SIMPLECADAPI_CERTIFIED_REPOSITORY,
        "commit": SIMPLECADAPI_CERTIFIED_COMMIT,
        "certification_version": SIMPLECADAPI_CERTIFIED_VERSION,
    }
