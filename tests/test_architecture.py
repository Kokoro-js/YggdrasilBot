"""Which layer may import which, and which packages may not even reach another, read from the source."""

import ast
import collections
import graphlib
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

_ROOT = Path(__file__).resolve().parents[1] / "yggdrasil"
_SKIP_PARTS = frozenset({"_proto", "devtools", "__pycache__"})
_INTEGRATIONS = {"qq", "llm", "tools", "sandbox"}
# What each layer may import besides itself. A new package below ``yggdrasil`` needs a line here.
_MAY_IMPORT: dict[str, set[str]] = {
    "core": set(),
    **{name: {"core"} for name in _INTEGRATIONS},  # and not each other
    "domain": {"core", *_INTEGRATIONS},
    "runs": {"core", *_INTEGRATIONS, "domain"},
    "app": {"core", *_INTEGRATIONS, "domain", "runs"},
    "__main__": {"core", *_INTEGRATIONS, "domain", "runs", "app"},
}
# The only imports inside functions: the adapters implement the interface that picks one of them.
_LAZY = {("qq.client", "qq.milky"), ("qq.client", "qq.onebot")}


class _Import(NamedTuple):
    module: str  # without ``yggdrasil.``
    lazy: bool  # inside a function
    typing: bool  # for type checking only


def _imported(node: ast.AST, lazy: bool = False, typing: bool = False) -> Iterator[tuple[str, bool, bool]]:
    if isinstance(node, ast.Import):
        yield from ((alias.name, lazy, typing) for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
        yield from ((f"{node.module}.{alias.name}", lazy, typing) for alias in node.names)
    lazy = lazy or isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    checked = node.body if isinstance(node, ast.If) and ast.unparse(node.test).endswith("TYPE_CHECKING") else []
    for child in ast.iter_child_nodes(node):
        yield from _imported(child, lazy, typing or child in checked)


def _modules() -> dict[str, list[_Import]]:
    """Every module (``runs.agent.tools.web``) with the modules it imports."""
    trees: dict[str, ast.Module] = {}
    for path in _ROOT.rglob("*.py"):
        rel = path.relative_to(_ROOT)
        if not _SKIP_PARTS & set(rel.parts):
            name = ".".join(rel.with_suffix("").parts).removesuffix(".__init__")
            trees[name] = ast.parse(path.read_text(encoding="utf-8"), str(path))

    def module(name: str) -> str | None:
        parts = name.split(".")[1:]
        return next((m for n in range(len(parts), 0, -1) if (m := ".".join(parts[:n])) in trees), None)

    return {
        name: [
            _Import(target, lazy, typing)
            for imported, lazy, typing in _imported(tree)
            if imported.startswith("yggdrasil.") and (target := module(imported)) is not None
        ]
        for name, tree in trees.items()
        if name != "__init__"
    }


MODULES = _modules()


def _package(module: str) -> str:
    """The layer and the package in it (``domain.memory``)."""
    return ".".join(module.split(".")[:2])


def _reached(package: str) -> set[str]:
    """The packages that importing all of ``package`` loads, however indirectly."""
    seen = {m for m in MODULES if _package(m) == package}
    assert seen, package
    todo = list(seen)
    while todo:
        new = {i.module for i in MODULES[todo.pop()] if not i.typing} - seen
        seen |= new
        todo += new
    return {_package(m) for m in seen}


def test_a_layer_imports_only_from_those_below_it() -> None:
    wrong = {
        f"{module} -> {imported.module}"
        for module, imports in MODULES.items()
        for imported in imports
        if (layer := module.split(".")[0]) != (target := imported.module.split(".")[0])
        and target not in _MAY_IMPORT[layer]
    }
    assert not wrong


def test_the_packages_of_a_layer_form_no_cycle() -> None:
    graph: dict[str, set[str]] = collections.defaultdict(set)
    for module, imports in MODULES.items():
        layer, package = module.split(".")[0], _package(module)
        if layer not in _INTEGRATIONS:  # one unit each: their modules may know each other
            graph[package] |= {_package(i.module) for i in imports if not i.typing} - {package, layer}
    graphlib.TopologicalSorter(graph).prepare()  # raises CycleError, which names the cycle
    # What the absence of cycles does not imply:
    assert {p for p in graph if "app.bot" in graph[p]} <= {"__main__"}  # the NoneBot plugin package
    assert graph["domain.stores"].isdisjoint({"domain.chat", "domain.moderation"})


def test_running_an_agent_needs_none_of_the_agents() -> None:
    for package in ("runs.execution", "runs.linkcard", "app.admin"):
        assert _reached(package).isdisjoint({"runs.agent", "runs.pipeline", "runs.ops"}), package


def test_what_serves_every_run_needs_no_workspace() -> None:
    parts = ("domain.stickers", "domain.gallery", "domain.memory", "domain.delivery", "domain.stores")
    for package in ("runs.execution", "runs.linkcard", *parts):
        assert not {p for p in _reached(package) if p.startswith("sandbox")}, package


def test_imports_stand_at_the_top() -> None:
    assert {(m, i.module) for m, imports in MODULES.items() for i in imports if i.lazy} <= _LAZY
