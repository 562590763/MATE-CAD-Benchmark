"""Verify archives containing the published CAD benchmark data."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from .published_data import file_sha256

DATA_PACKAGE_SCHEMA = "mate-cad-data-package-1.0"
DATA_PACKAGES_SCHEMA = "mate-cad-data-packages-1.0"
PACKAGE_DATASETS = ("complete-assemblies", "pairwise-assemblies")


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _verify_hash(payload: Mapping[str, Any], *, label: str) -> None:
    body = dict(payload)
    observed = body.pop("sha256", None)
    if not isinstance(observed, str) or observed != hashlib.sha256(_canonical(body)).hexdigest():
        raise ValueError(f"{label} SHA-256 mismatch")


def _read_json_bytes(raw: bytes, *, label: str) -> dict[str, Any]:
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} JSON root must be an object")
    return payload


def validate_data_packages(
    package_directory: str | Path,
    *,
    published_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Stream-verify archive hashes, exact membership, and every extracted byte."""

    root = Path(package_directory).expanduser().resolve(strict=True)
    manifest_path = root / "packages.json"
    if published_manifest is not None:
        published = Path(published_manifest).expanduser().resolve(strict=True)
        if published.read_bytes() != manifest_path.read_bytes():
            raise ValueError("published package manifest differs from packaged archives")
    outer = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(outer, dict) or outer.get("schema") != DATA_PACKAGES_SCHEMA:
        raise ValueError("unsupported data packages manifest")
    _verify_hash(outer, label="data packages manifest")
    distribution = outer.get("distribution")
    if not isinstance(distribution, Mapping):
        raise ValueError("data packages manifest has no distribution status")
    status = distribution.get("status")
    urls = distribution.get("download_urls")
    if status == "prepublication":
        if urls != {}:
            raise ValueError("prepublication data packages cannot claim download URLs")
    elif status == "published":
        if (
            not isinstance(urls, Mapping)
            or set(urls) != set(PACKAGE_DATASETS)
            or any(
                not isinstance(url, str) or not url.startswith("https://")
                for url in urls.values()
            )
        ):
            raise ValueError("published data packages require one HTTPS URL per dataset")
    else:
        raise ValueError("data packages manifest has an unknown distribution status")
    packages = outer.get("packages")
    if not isinstance(packages, list) or not packages:
        raise ValueError("data packages manifest contains no packages")
    dataset_ids = [str(row.get("dataset_id")) for row in packages if isinstance(row, Mapping)]
    if len(dataset_ids) != len(packages) or len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError("data packages manifest contains duplicate or invalid datasets")
    expected_root = {"packages.json"}
    total_entries = 0
    for row in packages:
        if not isinstance(row, Mapping) or row.get("dataset_id") not in PACKAGE_DATASETS:
            raise ValueError("data packages manifest contains an invalid dataset")
        archive = root / str(row["file"])
        if archive.name != f"mate-cad-{row['dataset_id']}.zip":
            raise ValueError("data package archive has a non-canonical filename")
        expected_root.add(archive.name)
        if (
            archive.stat().st_size != row.get("bytes")
            or file_sha256(archive) != row.get("sha256")
        ):
            raise ValueError(f"data package archive hash mismatch: {archive.name}")
        with zipfile.ZipFile(archive) as bundle:
            infos = bundle.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)) or "PACKAGE.json" not in names:
                raise ValueError(f"data package has duplicate or missing entries: {archive.name}")
            package = _read_json_bytes(bundle.read("PACKAGE.json"), label="PACKAGE.json")
            if package.get("schema") != DATA_PACKAGE_SCHEMA:
                raise ValueError("unsupported internal data package manifest")
            _verify_hash(package, label="internal data package manifest")
            if (
                package.get("dataset_id") != row["dataset_id"]
                or package.get("case_count") != row["case_count"]
                or package.get("sha256") != row["package_manifest_sha256"]
            ):
                raise ValueError("data package inner/outer manifest binding mismatch")
            entries = package.get("entries")
            if not isinstance(entries, list):
                raise ValueError("data package entries are missing")
            entry_by_name = {
                str(entry.get("path")): entry
                for entry in entries
                if isinstance(entry, Mapping)
            }
            if (
                len(entry_by_name) != len(entries)
                or entry_by_name.get("data/benchmark.json", {}).get("sha256")
                != outer.get("benchmark_sha256")
                or "data/FUSION360GALLERY_LICENSE.md" not in entry_by_name
                or f"data/{row['dataset_id']}/dataset.json" not in entry_by_name
            ):
                raise ValueError("data package is missing required release metadata bindings")
            expected_names = {"PACKAGE.json"}
            for entry in entries:
                if not isinstance(entry, Mapping):
                    raise ValueError("invalid data package entry")
                name = str(entry["path"])
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts or not name.startswith("data/"):
                    raise ValueError("unsafe data package member path")
                info = bundle.getinfo(name)
                if info.file_size != entry.get("bytes"):
                    raise ValueError(f"data package member size mismatch: {name}")
                digest = hashlib.sha256()
                with bundle.open(info) as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != entry.get("sha256"):
                    raise ValueError(f"data package member hash mismatch: {name}")
                expected_names.add(name)
            if set(names) != expected_names:
                raise ValueError("data package contains untracked archive members")
            total_entries += len(entries)
    if {path.name for path in root.iterdir()} != expected_root:
        raise ValueError("data package directory contains untracked files")
    return {
        "valid": True,
        "package_count": len(packages),
        "datasets": [row["dataset_id"] for row in packages],
        "entry_count": total_entries,
        "manifest_sha256": outer["sha256"],
    }


__all__ = [
    "DATA_PACKAGE_SCHEMA",
    "DATA_PACKAGES_SCHEMA",
    "validate_data_packages",
]
