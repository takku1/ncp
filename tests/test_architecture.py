"""Structural properties: acyclic imports, hermetic core, no reverse deps."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "ncp"


def _imports(path: Path, package: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:  # relative
                base = package.split(".")
                base = base[: len(base) - node.level + 1]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            out.add(mod)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


def _module_graph() -> dict[str, set[str]]:
    graph = {}
    for path in CORE.rglob("*.py"):
        rel = path.relative_to(ROOT).with_suffix("")
        parts = list(rel.parts)
        is_pkg = parts[-1] == "__init__"
        if is_pkg:
            parts = parts[:-1]
        name = ".".join(parts)
        package = name if is_pkg else ".".join(parts[:-1])
        graph[name] = {m for m in _imports(path, package) if m.startswith("ncp")}
    return graph


def test_core_import_graph_is_acyclic():
    graph = _module_graph()
    # package __init__ files re-export; exclude them as edges *into* the cycle check
    nodes = {n for n in graph if not (CORE / Path(*n.split(".")[1:]) / "__init__.py").exists() or n == "ncp"}
    state: dict[str, int] = {}

    def visit(n, stack):
        state[n] = 1
        for m in graph.get(n, ()):
            m = m if m in graph else m.rsplit(".", 1)[0]
            if m not in nodes or m == "ncp":
                continue
            if state.get(m) == 1:
                raise AssertionError("import cycle: " + " -> ".join(stack + [m]))
            if state.get(m) is None:
                visit(m, stack + [m])
        state[n] = 2

    for n in sorted(nodes):
        if n != "ncp" and state.get(n) is None:
            visit(n, [n])


def test_core_is_hermetic():
    """The core never imports the benchmark harness, and only the optional
    neural policy module touches torch."""
    for path in CORE.rglob("*.py"):
        mods = _imports(path, "ncp")
        assert not any(m.startswith("benchmarks") for m in mods), path
        if path.name != "neural.py":
            assert "torch" not in mods and not any(m.startswith("torch.") for m in mods), path


def test_runtime_does_not_import_policies():
    mods = _imports(CORE / "runtime.py", "ncp")
    assert not any("policies" in m for m in mods)
