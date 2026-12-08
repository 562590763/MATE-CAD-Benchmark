"""Static preflight policy that keeps benchmark internals out of submissions."""

from __future__ import annotations

import ast
from dataclasses import dataclass

ALLOWED_IMPORT_ROOTS = frozenset({"simplecadapi", "math", "collections", "dataclasses", "typing"})
FREECAD_ALLOWED_IMPORT_ROOTS = frozenset(
    {"FreeCAD", "Part", "math", "collections", "dataclasses", "typing"}
)
MAX_CANDIDATE_AST_NODES = 20_000
FORBIDDEN_CALLS = frozenset(
    {"eval", "exec", "compile", "open", "input", "__import__", "breakpoint"}
)


@dataclass(frozen=True)
class CandidatePolicyResult:
    passed: bool
    violations: tuple[str, ...]


def check_candidate_source(
    tree: ast.AST,
    *,
    allowed_import_roots: frozenset[str] = ALLOWED_IMPORT_ROOTS,
) -> CandidatePolicyResult:
    """Reject imports and dynamic hooks that can expose gold/evaluator state."""

    violations: list[str] = []
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_CANDIDATE_AST_NODES:
        violations.append(
            f"candidate AST has {node_count} nodes; limit is {MAX_CANDIDATE_AST_NODES}"
        )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in allowed_import_roots:
                    violations.append(f"line {node.lineno}: import {alias.name} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".", 1)[0]
            if node.level or root not in allowed_import_roots:
                violations.append(f"line {node.lineno}: import from {module!r} is not allowed")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                violations.append(f"line {node.lineno}: call to {node.func.id} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            violations.append(f"line {node.lineno}: dunder attribute access is not allowed")
        elif isinstance(node, ast.Name) and node.id == "__builtins__":
            violations.append(f"line {node.lineno}: __builtins__ access is not allowed")
    unique = tuple(dict.fromkeys(violations))
    return CandidatePolicyResult(not unique, unique)


def check_freecad_candidate_source(tree: ast.AST) -> CandidatePolicyResult:
    """Apply the same isolation policy with direct FreeCAD modeling imports."""

    return check_candidate_source(tree, allowed_import_roots=FREECAD_ALLOWED_IMPORT_ROOTS)
