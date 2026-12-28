"""Which package may import which, read from the source: no import cycle anywhere, function-level imports included."""

import ast
import collections
import graphlib
from collections.abc import Iterator
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1] / "yggdrasil"
_SKIP_PARTS = frozenset({"_proto", "devtools", "__pycache__"})


def _imported(node: ast.AST) -> Iterator[str]:
    """What ``node`` imports, function-level imports included, those for type checking only left out."""
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
        yield from (f"{node.module}.{alias.name}" for alias in node.names)
    children = ast.iter_child_nodes(node)
    if isinstance(node, ast.If) and ast.unparse(node.test).endswith("TYPE_CHECKING"):
        children = iter(node.orelse)
    for child in children:
        yield from _imported(child)


def test_the_packages_form_layers() -> None:
    edges: dict[str, set[str]] = collections.defaultdict(set)
    for path in _ROOT.rglob("*.py"):
        rel = path.relative_to(_ROOT)
        if _SKIP_PARTS & set(rel.parts):
            continue
        unit = rel.stem if len(rel.parts) == 1 else rel.parts[0]
        modules = _imported(ast.parse(path.read_text(encoding="utf-8"), str(path)))
        edges[unit] |= {m.split(".")[1] for m in modules if m.startswith("yggdrasil.")} - {unit, *_SKIP_PARTS}

    graphlib.TopologicalSorter(edges).prepare()  # raises CycleError, which names the cycle
    # What the absence of cycles does not imply:
    assert edges["schema"] == set()  # pure contracts
    assert edges["audit"] <= {"core", "db", "runtime"}
    assert {u for u in edges if "bot" in edges[u]} <= {"__main__"}  # the NoneBot plugin package
    assert {u for u in edges if "admin" in edges[u]} <= {"__main__", "ops"}  # an HTTP layer, not a service layer
    assert {u for u in ("admin", "stickers", "stores") if "agent" in edges[u]} == set()
    assert edges["stores"].isdisjoint({"backfill", "moderation", "sandbox"})
