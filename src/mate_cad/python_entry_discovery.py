"""Deterministic discovery and execution of Python CAD project entrypoints.

Participant systems commonly emit a small Python project whose builder is not
named ``build_assembly``.  This module freezes that project, follows its local
function-call graph to known CAD API calls, and generates a tiny organizer
wrapper for the existing backend adapters.  Discovery never reads case ground
truth and does not use a language model.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import shutil
import stat
import sys
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SOURCE_MANIFEST_SCHEMA = "mate-cad-python-source-manifest-1.0"
ENTRY_DISCOVERY_SCHEMA = "mate-cad-python-entry-discovery-1.0"
MAX_SOURCE_FILES = 512
MAX_SOURCE_TREE_BYTES = 16 * 1024 * 1024
MAX_SOURCE_FILE_BYTES = 2 * 1024 * 1024

_CAD_SIGNALS = {
    "simplecadapi.model": ("simplecadapi", "model-decorator", 100),
    "simplecadapi.make_assembly_rassembly": (
        "simplecadapi",
        "structured-assembly",
        90,
    ),
    "simplecadapi.make_compound_from_assembly_rcompound": (
        "simplecadapi",
        "structured-assembly",
        80,
    ),
    "simplecadapi.capture_result": ("simplecadapi", "captured-result", 50),
    "simplecadapi.export_step": ("simplecadapi", "cad-export", 30),
    "cadquery.Assembly": ("cadquery", "structured-assembly", 90),
    "cadquery.exporters.export": ("cadquery", "cad-export", 30),
    "cadquery.exporters.exportShape": ("cadquery", "cad-export", 30),
    "FreeCAD.newDocument": ("freecad", "cad-document", 80),
    "FreeCAD.openDocument": ("freecad", "cad-document", 80),
    "Part.export": ("freecad", "cad-export", 30),
    "Import.export": ("freecad", "cad-export", 30),
}
_SIGNAL_WEIGHTS = {
    "model-decorator": 100,
    "structured-assembly": 90,
    "cad-document": 80,
    "captured-result": 50,
    "cad-export": 30,
}
_TASK_PARAMETERS = ("task", "taskdata", "specification")
_ASSET_PARAMETERS = ("assets", "assetmap", "assetpaths")


@dataclass
class _Function:
    node_id: str
    module: str
    name: str
    line: int
    calls: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)
    parameters: list[str] = field(default_factory=list)
    required_parameters: list[str] = field(default_factory=list)
    local_calls: set[str] = field(default_factory=set)
    signals: set[str] = field(default_factory=set)
    backends: set[str] = field(default_factory=set)


@dataclass
class _Module:
    name: str
    path: Path
    tree: ast.Module
    functions: set[str] = field(default_factory=set)
    aliases: dict[str, str] = field(default_factory=dict)
    symbols: dict[str, str] = field(default_factory=dict)
    top_level_calls: list[str] = field(default_factory=list)
    top_level_line: int = 0
    main_calls: list[str] = field(default_factory=list)
    main_line: int = 0


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _with_hash(payload: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(payload)
    body["sha256"] = hashlib.sha256(_canonical(body)).hexdigest()
    return body


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_reparse_point(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def freeze_python_source(source: Path, destination: Path) -> dict[str, Any]:
    """Copy one Python file or project tree into a bounded immutable snapshot."""

    source = source.expanduser().absolute()
    if not source.exists():
        raise FileNotFoundError(source)
    if _is_reparse_point(source):
        raise ValueError("participant source root must not be a link or reparse point")
    source = source.resolve(strict=True)
    if source.is_file():
        candidates = [(Path(source.name), source)] if source.suffix.casefold() == ".py" else []
        kind = "python-file"
    elif source.is_dir():
        candidates = []
        for directory, directory_names, file_names in os.walk(source, followlinks=False):
            current = Path(directory)
            for name in list(directory_names):
                child = current / name
                if name == "__pycache__":
                    directory_names.remove(name)
                elif _is_reparse_point(child):
                    raise ValueError("participant source tree contains a linked directory")
            for name in file_names:
                path = current / name
                if _is_reparse_point(path):
                    raise ValueError("participant source tree contains a linked file")
                if path.suffix.casefold() == ".py":
                    candidates.append((path.relative_to(source), path))
        candidates.sort(key=lambda item: item[0].as_posix())
        kind = "python-project"
    else:
        candidates = []
        kind = "invalid"
    if not candidates:
        raise ValueError("participant submission contains no Python source files")
    if len(candidates) > MAX_SOURCE_FILES:
        raise ValueError(f"participant source exceeds the {MAX_SOURCE_FILES} file limit")
    rows: list[dict[str, Any]] = []
    total = 0
    destination.mkdir(parents=True)
    for relative, path in candidates:
        size = path.stat().st_size
        if size > MAX_SOURCE_FILE_BYTES:
            raise ValueError(
                f"participant source file exceeds {MAX_SOURCE_FILE_BYTES} bytes: "
                f"{relative.as_posix()}"
            )
        total += size
        if total > MAX_SOURCE_TREE_BYTES:
            raise ValueError(
                f"participant source tree exceeds {MAX_SOURCE_TREE_BYTES} bytes"
            )
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        digest = _file_sha256(target)
        if digest != _file_sha256(path):
            raise ValueError("participant source changed while freezing")
        rows.append({"path": relative.as_posix(), "sha256": digest, "bytes": size})
    return _with_hash(
        {
            "schema": SOURCE_MANIFEST_SCHEMA,
            "source_kind": kind,
            "file_count": len(rows),
            "total_bytes": total,
            "files": rows,
        }
    )


def _module_name(root: Path, path: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted(node.value)
        return f"{prefix}.{node.attr}" if prefix else None
    return None


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    left, right = test.left, test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )


class _Calls(ast.NodeVisitor):
    def __init__(self) -> None:
        self.values: list[str] = []

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        name = _dotted(node.func)
        if name:
            self.values.append(name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
        return


def _calls(statements: list[ast.stmt]) -> list[str]:
    visitor = _Calls()
    visitor.visit(ast.Module(body=statements, type_ignores=[]))
    return visitor.values


def _required_parameters(args: ast.arguments) -> list[str]:
    positional = [*args.posonlyargs, *args.args]
    required_positional_count = len(positional) - len(args.defaults)
    return [arg.arg for arg in positional[:required_positional_count]] + [
        arg.arg
        for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)
        if default is None
    ]


def _parameter_key(name: str) -> str:
    return name.casefold().replace("_", "")


def _load_graph(root: Path) -> tuple[dict[str, _Module], dict[str, _Function]]:
    modules: dict[str, _Module] = {}
    for path in sorted(root.rglob("*.py")):
        module_name = _module_name(root, path)
        if not module_name:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.as_posix())
        module = _Module(module_name, path, tree)
        for statement in tree.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                module.functions.add(statement.name)
            elif isinstance(statement, ast.Import):
                for alias in statement.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    module.aliases[bound] = alias.name if alias.asname else bound
            elif isinstance(statement, ast.ImportFrom) and statement.module:
                prefix = statement.module
                if statement.level:
                    current = module_name.split(".")[:-1]
                    keep = max(0, len(current) - statement.level + 1)
                    prefix = ".".join(current[:keep] + statement.module.split("."))
                for alias in statement.names:
                    if alias.name != "*":
                        module.symbols[alias.asname or alias.name] = f"{prefix}.{alias.name}"
            elif isinstance(statement, ast.If) and _is_main_guard(statement):
                module.main_calls.extend(_calls(statement.body))
                module.main_line = statement.lineno
            else:
                calls = _calls([statement])
                if calls:
                    module.top_level_calls.extend(calls)
                    if module.top_level_line == 0:
                        module.top_level_line = statement.lineno
        modules[module_name] = module
    nodes: dict[str, _Function] = {}
    for module_name, module in modules.items():
        for statement in module.tree.body:
            if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            calls = _Calls()
            for child in statement.body:
                ast.NodeVisitor.generic_visit(calls, child)
            decorators = []
            for decorator in statement.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                dotted = _dotted(target)
                if dotted:
                    decorators.append(dotted)
            node_id = f"{module_name}:{statement.name}"
            nodes[node_id] = _Function(
                node_id=node_id,
                module=module_name,
                name=statement.name,
                line=statement.lineno,
                calls=calls.values,
                decorators=decorators,
                parameters=[
                    value.arg
                    for value in [
                        *statement.args.posonlyargs,
                        *statement.args.args,
                        *statement.args.kwonlyargs,
                    ]
                ],
                required_parameters=_required_parameters(statement.args),
            )
        if module.main_calls:
            node_id = f"{module_name}:__main__"
            nodes[node_id] = _Function(
                node_id=node_id,
                module=module_name,
                name="__main__",
                line=module.main_line,
                calls=module.main_calls,
            )
        if module.top_level_calls:
            node_id = f"{module_name}:__module__"
            nodes[node_id] = _Function(
                node_id=node_id,
                module=module_name,
                name="__module__",
                line=module.top_level_line,
                calls=module.top_level_calls,
            )
    return modules, nodes


def _resolve(raw: str, module: _Module, nodes: Mapping[str, _Function]) -> tuple[str, bool]:
    parts = raw.split(".")
    root = parts[0]
    if root in module.functions and len(parts) == 1:
        node_id = f"{module.name}:{root}"
        if node_id in nodes:
            return node_id, True
    qualified = module.symbols.get(root) or module.aliases.get(root)
    if qualified:
        if len(parts) > 1:
            qualified += "." + ".".join(parts[1:])
        owner, _, function = qualified.rpartition(".")
        node_id = f"{owner}:{function}"
        return (node_id, True) if node_id in nodes else (qualified, False)
    return raw, False


def _signal(qualified: str) -> tuple[str, str, int] | None:
    if qualified.startswith("simplecadapi.scad."):
        qualified = "simplecadapi." + qualified.removeprefix("simplecadapi.scad.")
    if qualified in _CAD_SIGNALS:
        return _CAD_SIGNALS[qualified]
    method = qualified.rsplit(".", 1)[-1]
    if method in {"export_step", "exportStep"}:
        return "unknown", "cad-export", 30
    return None


def _reachable(start: str, nodes: Mapping[str, _Function]) -> set[str]:
    seen: set[str] = set()
    queue = deque([start])
    while queue:
        current = queue.popleft()
        if current in seen or current not in nodes:
            continue
        seen.add(current)
        queue.extend(sorted(nodes[current].local_calls))
    return seen


def _path(start: str, target: str, nodes: Mapping[str, _Function]) -> list[str]:
    queue = deque([(start, [start])])
    seen: set[str] = set()
    while queue:
        current, chain = queue.popleft()
        if current == target:
            return chain
        if current in seen or current not in nodes:
            continue
        seen.add(current)
        for child in sorted(nodes[current].local_calls):
            queue.append((child, [*chain, child]))
    return []


def discover_python_entry(root: Path, backend_id: str) -> dict[str, Any]:
    """Rank CAD builders whose required arguments the adapter can supply."""

    root = root.resolve(strict=True)
    modules, nodes = _load_graph(root)
    for node in nodes.values():
        module = modules[node.module]
        for raw in [*node.calls, *node.decorators]:
            resolved, local = _resolve(raw, module, nodes)
            if local:
                node.local_calls.add(resolved)
                continue
            found = _signal(resolved)
            if found:
                backend, signal_name, _weight = found
                node.signals.add(signal_name)
                if backend != "unknown":
                    node.backends.add(backend)
    imported = {child for node in nodes.values() for child in node.local_calls}
    roots = [
        node_id
        for node_id in nodes
        if node_id.endswith((":__main__", ":__module__"))
    ]
    roots.extend(
        sorted(
            node_id
            for node_id in nodes
            if node_id not in imported
            and not node_id.endswith((":__main__", ":__module__"))
        )
    )
    candidates: list[dict[str, Any]] = []
    accepted_parameters = {*_TASK_PARAMETERS, *_ASSET_PARAMETERS}
    unsupported_parameters: set[str] = set()
    for root_node in roots:
        for node_id in _reachable(root_node, nodes):
            node = nodes[node_id]
            # A main guard exposes edges into the script, not an importable builder.
            if node.name == "__main__" or backend_id not in node.backends:
                continue
            missing = {
                name
                for name in node.required_parameters
                if _parameter_key(name) not in accepted_parameters
            }
            if missing:
                # Helpers such as export_preview(assembly) are reachable, but
                # cannot serve as entrypoints without an already-built model.
                unsupported_parameters.update(missing)
                continue
            score = sum(_SIGNAL_WEIGHTS[value] for value in node.signals)
            if node.name.casefold().startswith(("build", "create", "generate", "make")):
                score += 10
            builder_path = modules[node.module].path
            candidates.append(
                {
                    "root": root_node,
                    "builder_module": node.module,
                    "builder_function": node.name,
                    "builder_relative_path": builder_path.relative_to(root).as_posix(),
                    "call_chain": _path(root_node, node_id, nodes),
                    "signals": sorted(node.signals),
                    "score": score,
                    "root_is_main": root_node.endswith((":__main__", ":__module__")),
                    "path_depth": len(builder_path.relative_to(root).parts),
                    "line": node.line,
                }
            )
    candidates.sort(
        key=lambda row: (
            not row["root_is_main"],
            -row["score"],
            row["path_depth"],
            row["builder_relative_path"],
            row["line"],
            row["builder_function"],
        )
    )
    if not candidates:
        message = f"no {backend_id} CAD builder is reachable in the Python call graph"
        if unsupported_parameters:
            message += "; unsupported required parameters: " + ", ".join(
                sorted(unsupported_parameters)
            )
        raise ValueError(message)
    selected = candidates[0]
    return _with_hash(
        {
            "schema": ENTRY_DISCOVERY_SCHEMA,
            "backend_id": backend_id,
            "selected": selected,
            "candidate_count": len(candidates),
            "candidates": candidates,
            "uses_ai": False,
            "uses_ground_truth": False,
        }
    )


def write_organizer_wrapper(path: Path, discovery: Mapping[str, Any]) -> None:
    """Write the fixed adapter function around a discovered participant builder."""

    selected = discovery["selected"]
    backend_id = str(discovery["backend_id"])
    builder_path = str(selected["builder_relative_path"])
    builder_name = str(selected["builder_function"])
    if backend_id == "freecad":
        content = f'''"""Organizer-generated FreeCAD wrapper; do not edit."""
import importlib.util
import inspect
import sys
from pathlib import Path

def _load():
    root = (Path(__file__).parent / "project").resolve()
    source = (root / {builder_path!r}).resolve()
    if root not in source.parents:
        raise ValueError("discovered builder escapes frozen source")
    spec = importlib.util.spec_from_file_location("mate_cad_participant_freecad", source)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load discovered FreeCAD builder")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(root))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(root))
    builder = getattr(module, {builder_name!r}, None)
    if not callable(builder):
        raise ValueError("discovered FreeCAD builder is not callable")
    return builder

def _invoke(builder, task, assets):
    values = {{"task": task, "taskdata": task, "specification": task,
              "assets": assets, "assetmap": assets, "assetpaths": assets}}
    positional, keywords, missing = [], {{}}, []
    for parameter in inspect.signature(builder).parameters.values():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        key = parameter.name.casefold().replace("_", "")
        value = values.get(key)
        if value is None and parameter.default is parameter.empty:
            missing.append(parameter.name)
        elif value is not None and parameter.kind == parameter.POSITIONAL_ONLY:
            positional.append(value)
        elif value is not None:
            keywords[parameter.name] = value
    if missing:
        raise TypeError("unsupported required parameters: " + ", ".join(missing))
    return builder(*positional, **keywords)

def _normalize(value):
    queue = [value]
    while queue:
        item = queue.pop(0)
        if isinstance(item, (list, tuple)):
            queue.extend(item)
        elif hasattr(item, "Document") and hasattr(item, "TypeId"):
            return item
        elif hasattr(item, "Objects"):
            return item
    raise TypeError("FreeCAD builder returned no assembly root or document")

def build_assembly(task, assets):
    return _normalize(_invoke(_load(), task, assets))
'''
        path.write_text(content, encoding="utf-8", newline="\n")
        return
    # Preserve the generated wrapper bytes used by existing run receipts.
    content = f'''"""Organizer-generated adapter wrapper; do not edit."""
from pathlib import Path
from mate_cad.python_entry_discovery import execute_discovered_builder

def build_assembly(task, assets):
    return execute_discovered_builder(
        source_root=Path(__file__).parent / "project",
        builder_relative_path={builder_path!r},
        builder_name={builder_name!r},
        backend_id={backend_id!r},
        task=task,
        assets=assets,
        sw_app=None,
    )
'''
    path.write_text(content, encoding="utf-8", newline="\n")


def _load_builder(source_root: Path, relative: str, name: str) -> Any:
    path = (source_root / relative).resolve(strict=True)
    if not path.is_relative_to(source_root.resolve(strict=True)):
        raise ValueError("discovered builder escapes the frozen source tree")
    sys.path.insert(0, str(source_root))
    try:
        relative_path = Path(relative).with_suffix("")
        module_parts = list(relative_path.parts)
        package_import = len(module_parts) > 1 and all(
            (source_root / Path(*module_parts[:index]) / "__init__.py").is_file()
            for index in range(1, len(module_parts))
        )
        if package_import and all(part.isidentifier() for part in module_parts):
            module = importlib.import_module(".".join(module_parts))
        else:
            module_name = "mate_cad_participant_" + hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ImportError("cannot load discovered participant builder module")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
    finally:
        try:
            sys.path.remove(str(source_root))
        except ValueError:
            pass
    builder = getattr(module, name, None)
    if name == "__module__":
        def module_result() -> Any:
            for candidate in ("result", "assembly", "model", "document", "doc", "shape"):
                if candidate in vars(module):
                    return vars(module)[candidate]
            return {
                key: value
                for key, value in vars(module).items()
                if not key.startswith("_")
                and not inspect.ismodule(value)
                and not callable(value)
            }

        return module_result
    if not callable(builder):
        raise ValueError("discovered participant builder is not callable at runtime")
    return builder


def _invoke(builder: Any, *, task: Any, assets: Any) -> Any:
    # SimpleCADAPI's @model optionally captures an absolute export directory in
    # its closure.  The organizer owns all exports, so rebuild that decorator
    # without the participant-side export to avoid duplicate files, rendering,
    # and writes into the frozen source tree.
    if hasattr(builder, "__wrapped__"):
        closure = inspect.getclosurevars(builder).nonlocals
        if {"export_dir", "fn", "graph_id"}.issubset(closure):
            import simplecadapi as scad

            builder = scad.model(
                closure["fn"], graph_id=closure["graph_id"], export_dir=None
            )
    available = dict.fromkeys(_TASK_PARAMETERS, task)
    available.update(dict.fromkeys(_ASSET_PARAMETERS, assets))
    signature = inspect.signature(builder)
    positional: list[Any] = []
    keywords: dict[str, Any] = {}
    missing: list[str] = []
    for parameter in signature.parameters.values():
        if parameter.kind in {parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD}:
            continue
        key = _parameter_key(parameter.name)
        value = available.get(key)
        if value is None and parameter.default is parameter.empty:
            missing.append(parameter.name)
            continue
        if value is None:
            continue
        if parameter.kind == parameter.POSITIONAL_ONLY:
            positional.append(value)
        else:
            keywords[parameter.name] = value
    if missing:
        raise TypeError(
            "discovered builder has unsupported required parameters: " + ", ".join(missing)
        )
    return builder(*positional, **keywords)


def _walk_values(value: Any, seen: set[int] | None = None) -> list[Any]:
    seen = seen or set()
    identity = id(value)
    if identity in seen:
        return []
    seen.add(identity)
    values = [value]
    if isinstance(value, Mapping):
        for child in value.values():
            values.extend(_walk_values(child, seen))
    elif isinstance(value, (list, tuple, set)):
        for child in value:
            values.extend(_walk_values(child, seen))
    elif hasattr(value, "value"):
        values.extend(_walk_values(value.value, seen))
    return values


def _normalize_simplecad(value: Any) -> Any:
    import simplecadapi as scad

    values = _walk_values(value)
    assembly = next((item for item in values if isinstance(item, scad.Assembly)), None)
    if assembly is not None:
        return assembly
    shapes = [
        item
        for item in values
        if not isinstance(item, (str, bytes, int, float, bool, type(None)))
        and hasattr(item, "wrapped")
    ]
    if not shapes:
        raise TypeError("discovered SimpleCADAPI builder returned no Assembly or CAD shapes")
    assembly = scad.make_assembly_rassembly(
        assembly_id="discovered-assembly", name="discovered-assembly"
    )
    for index, shape in enumerate(shapes, start=1):
        part_id = f"part-{index:05d}"
        component_id = f"instance-{index:05d}"
        part = scad.make_part_rpart(part_id=part_id, body=shape, name=part_id)
        assembly = scad.add_component_rassembly(
            assembly=assembly,
            item=part,
            component_id=component_id,
            placement=scad.identity_placement_rplacement(),
            name=component_id,
        )
    return assembly


def _normalize_cadquery(value: Any) -> Any:
    import cadquery as cq

    values = _walk_values(value)
    assembly = next((item for item in values if isinstance(item, cq.Assembly)), None)
    if assembly is not None:
        return assembly
    geometry = next(
        (item for item in values if isinstance(item, (cq.Workplane, cq.Shape))), None
    )
    if geometry is None:
        raise TypeError("discovered CadQuery builder returned no Assembly or CAD geometry")
    return cq.Assembly(name="discovered-assembly").add(geometry, name="part-00001")


def _normalize_freecad(value: Any) -> Any:
    for item in _walk_values(value):
        if hasattr(item, "Document") and hasattr(item, "TypeId"):
            return item
        if hasattr(item, "Objects"):
            return item
    raise TypeError("discovered FreeCAD builder returned no assembly root or document")


def execute_discovered_builder(
    *,
    source_root: Path,
    builder_relative_path: str,
    builder_name: str,
    backend_id: str,
    task: Any,
    assets: Any,
    sw_app: None = None,
) -> Any:
    """Runtime used by the generated wrapper inside a backend process."""

    source_root = source_root.resolve(strict=True)
    builder = _load_builder(source_root, builder_relative_path, builder_name)
    result = _invoke(builder, task=task, assets=assets)
    if backend_id == "simplecadapi":
        return _normalize_simplecad(result)
    if backend_id == "cadquery":
        return _normalize_cadquery(result)
    if backend_id == "freecad":
        return _normalize_freecad(result)
    raise ValueError(f"unsupported Python CAD backend: {backend_id}")


__all__ = [
    "ENTRY_DISCOVERY_SCHEMA",
    "MAX_SOURCE_FILES",
    "MAX_SOURCE_FILE_BYTES",
    "MAX_SOURCE_TREE_BYTES",
    "SOURCE_MANIFEST_SCHEMA",
    "discover_python_entry",
    "execute_discovered_builder",
    "freeze_python_source",
    "write_organizer_wrapper",
]
