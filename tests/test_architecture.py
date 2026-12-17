"""AST-enforced package layering guard.

Prevents dependency cycles and upward imports from regressing across refactors.
All top-level and function-scoped package SCC budgets are locked at zero (strict DAG repo-wide).
"""

import ast
import collections
from pathlib import Path

from tests.support.qq import FakeQQ
from yggdrasil.qq import state as qq_state
from yggdrasil.qq.model import Login, QQError

_ROOT = Path(__file__).resolve().parents[1] / "yggdrasil"
_SKIP_PARTS = frozenset({"_proto", "devtools", "__pycache__"})

# Zero-cycle DAG repo-wide (Phase 3 locked).
_ALLOWED_TOP_SCCS: set[frozenset[str]] = set()
_ALLOWED_ALL_SCCS: set[frozenset[str]] = set()


def _scan_imports() -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    top: dict[str, set[str]] = collections.defaultdict(set)
    fn: dict[str, set[str]] = collections.defaultdict(set)
    units: set[str] = set()
    for path in sorted(_ROOT.rglob("*.py")):
        if _SKIP_PARTS & set(path.parts):
            continue
        rel = path.relative_to(_ROOT)
        unit = rel.stem if len(rel.parts) == 1 else rel.parts[0]
        units.add(unit)
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))

        class _Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.in_fn = 0
                self.in_tc = 0

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.in_fn += 1
                self.generic_visit(node)
                self.in_fn -= 1

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self.in_fn += 1
                self.generic_visit(node)
                self.in_fn -= 1

            def visit_If(self, node: ast.If) -> None:
                is_tc = (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING") or (
                    isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING"
                )
                if is_tc:
                    self.in_tc += 1
                    for stmt in node.body:
                        self.visit(stmt)
                    self.in_tc -= 1
                    for stmt in node.orelse:
                        self.visit(stmt)
                else:
                    self.generic_visit(node)

            def _record(self, mod: str) -> None:
                if self.in_tc or not mod.startswith("yggdrasil."):
                    return
                target = mod.split(".")[1]
                if target != unit and target not in _SKIP_PARTS:
                    (fn if self.in_fn else top)[unit].add(target)

            def visit_Import(self, node: ast.Import) -> None:
                for alias in node.names:
                    self._record(alias.name)

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                if node.module == "yggdrasil":
                    for alias in node.names:
                        self._record(f"yggdrasil.{alias.name}")
                elif node.module:
                    self._record(node.module)

        _Visitor().visit(tree)
    return units, top, fn


def _sccs(units: set[str], graph: dict[str, set[str]]) -> set[frozenset[str]]:
    idx = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    result: set[frozenset[str]] = set()

    def strongconnect(v: str) -> None:
        nonlocal idx
        index[v] = low[v] = idx
        idx += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph.get(v, ()):
            if w not in index:
                strongconnect(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                result.add(frozenset(comp))

    for u in sorted(units):
        if u not in index:
            strongconnect(u)
    return result


def test_package_import_cycles_do_not_exceed_known_budget() -> None:
    units, top, fn = _scan_imports()
    all_edges = {u: top[u] | fn[u] for u in units}

    top_sccs = _sccs(units, top)
    all_sccs = _sccs(units, all_edges)

    assert top_sccs <= _ALLOWED_TOP_SCCS, f"unexpected top-level cycles: {top_sccs - _ALLOWED_TOP_SCCS}"
    assert all_sccs <= _ALLOWED_ALL_SCCS, f"unexpected import cycles: {all_sccs - _ALLOWED_ALL_SCCS}"


def test_phase1_layer_invariants_hold() -> None:
    units, top, fn = _scan_imports()
    all_edges = {u: top[u] | fn[u] for u in units}

    # Pure contracts layer has zero internal dependencies.
    assert all_edges["schema"] == set()
    # Foundation / lower tiers never import upward into agent, bot, or pipeline.
    assert "llm" not in all_edges["runtime"]
    assert "agent" not in all_edges["media"]
    assert "agent" not in all_edges["delivery"]
    assert "agent" not in all_edges["moderation"]
    assert "agent" not in all_edges["stickers"]
    assert "agent" not in all_edges["admin"]
    assert "agent" not in all_edges["relay"]
    assert "stickers" not in all_edges["ingest"]
    assert "pipeline" not in all_edges["sandbox"]
    assert "bot" not in all_edges["sandbox"]
    assert "pipeline" not in all_edges["ops"]
    # Nothing outside entrypoints imports the NoneBot plugin package ``bot``.
    bot_importers = {u for u in units if "bot" in all_edges[u] and u != "__main__"}
    assert bot_importers == set(), f"unexpected imports of bot package: {bot_importers}"
    # Phase 2 invariants: admin is an HTTP layer, never a service layer for domain/agent/cli/events.
    admin_importers = {u for u in units if "admin" in all_edges[u] and u not in {"__main__", "ops"}}
    assert admin_importers == set(), f"unexpected imports of admin package: {admin_importers}"
    # Pure config stores stay strictly below orchestration and operational services.
    forbidden_for_stores = {
        "admin",
        "agent",
        "backfill",
        "bot",
        "events",
        "moderation",
        "ops",
        "pipeline",
        "sandbox",
        "worker",
    }
    assert all_edges["stores"].isdisjoint(forbidden_for_stores), (
        f"stores leaked upward: {all_edges['stores'] & forbidden_for_stores}"
    )
    assert all_edges["audit"] <= {"core", "db", "runtime"}
    # Phase 3 invariants: execution kernel sits strictly below ops and pipeline; agent never imports ops.
    assert "ops" not in all_edges["agent"]
    assert "ops" not in all_edges["execution"]
    assert "pipeline" not in all_edges["execution"]
    assert "bot" not in all_edges["execution"]


async def test_qq_state_identity_does_not_cache_login_failure_fallback() -> None:
    outcomes: list[Login | Exception] = [QQError("transient"), Login(10001, "小树")]

    def _login() -> Login:
        nxt = outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    qq = FakeQQ({"login": _login}, self_id=10001)
    first = await qq_state.identity(qq)
    assert first.nickname == "Bot"
    second = await qq_state.identity(qq)
    assert second.nickname == "小树"
