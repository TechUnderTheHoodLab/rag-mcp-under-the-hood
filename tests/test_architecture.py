"""Enforce the layering described in docs/ARCHITECTURE.md by reading import statements."""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "rag_mcp_lab"
LAYER = {  # lower number = lower layer; a module may import only from its own layer or below
    "config": 0,
    "text": 1,
    "thermal": 1,
    "corpus": 2,
    "embedding": 2,
    "mcpkit": 2,
    "chunking": 3,
    "metrics": 3,
    "retrieval": 3,
    "experiments": 4,
    "cli": 5,
    "__init__": 0,
    "__main__": 5,
}


def layer_of(module: str) -> int:
    return LAYER[module.split(".")[0]]


def imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("rag_mcp_lab"):
            names = [node.module] if node.module != "rag_mcp_lab" else [f"rag_mcp_lab.{a.name}" for a in node.names]
            out += [n.removeprefix("rag_mcp_lab.") for n in names]
        elif isinstance(node, ast.Import):
            out += [a.name.removeprefix("rag_mcp_lab.") for a in node.names if a.name.startswith("rag_mcp_lab.")]
    return out


def test_every_top_level_module_has_a_layer():
    tops = {p.stem for p in PKG.glob("*.py")} | {p.name for p in PKG.iterdir() if (p / "__init__.py").exists()}
    assert tops <= set(LAYER), tops - set(LAYER)


def test_no_upward_imports():
    bad = []
    for path in PKG.rglob("*.py"):
        me = path.relative_to(PKG).with_suffix("").as_posix().replace("/", ".")
        for dep in imports(path):
            if dep in ("__version__",):
                continue
            if layer_of(dep) > layer_of(me):
                bad.append(f"{me} -> {dep}")
    assert not bad, bad


def test_experiments_do_not_import_each_other_except_quickstart():
    for path in (PKG / "experiments").glob("*.py"):
        for dep in imports(path):
            if dep.startswith("experiments.") and path.stem != "__init__":
                assert dep == "experiments.quickstart", f"{path.stem} -> {dep}"
