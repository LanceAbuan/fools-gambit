"""Guard the scoping rule that silently disabled the frozen eval series.

On 2026-11-29 the trainer had been logging ``[EVAL] scoring failed; continuing
without it`` on every iteration for days.  The cause was not the eval code: the
gate block inside ``run_training`` did

    score = (wins + 0.5 * draws) / games

and any assignment to a name anywhere in a function body makes that name local
for the *whole* body.  That shadowed the module-level ``from .eval_set import
score`` used ~300 lines earlier, so ``training/pipeline.py:1071`` raised
``UnboundLocalError: cannot access local variable 'score'`` every time.

The bug is invisible to linters configured permissively, and it fails soft (the
trainer keeps going, just without any comparable progress metric), so it needs a
test.
"""

from __future__ import annotations

import ast
import pathlib

PIPELINE = pathlib.Path(__file__).resolve().parents[1] / "training" / "pipeline.py"

# Names that `run_training` must not bind locally: they are imported at module
# level and used inside the function body, so binding them turns the earlier
# reads into UnboundLocalError.
MUST_STAY_GLOBAL = {"score", "load_eval_set", "EVAL_SET_FILENAME", "decide_promotion"}


class _OwnScopeBindings(ast.NodeVisitor):
    """Collect names bound in a function's own scope, ignoring nested scopes."""

    def __init__(self) -> None:
        self.bound: dict[str, int] = {}

    def _record(self, name: str, lineno: int) -> None:
        self.bound.setdefault(name, lineno)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._record(node.id, node.lineno)
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        self._record(node.arg, node.lineno)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._record(node.name, node.lineno)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record(alias.asname or alias.name.split(".")[0], node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self._record(alias.asname or alias.name.split(".")[0], node.lineno)

    # Entering a nested scope: its name is bound here, its body is not ours.
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record(node.name, node.lineno)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record(node.name, node.lineno)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record(node.name, node.lineno)

    def visit_Lambda(self, node: ast.Lambda) -> None:  # pragma: no cover - none today
        return

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self.generic_visit(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self.generic_visit(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self.generic_visit(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self.generic_visit(node)


def _run_training() -> ast.FunctionDef:
    tree = ast.parse(PIPELINE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_training":
            return node
    raise AssertionError("run_training not found in training/pipeline.py")


def test_run_training_does_not_shadow_imported_helpers() -> None:
    collector = _OwnScopeBindings()
    for stmt in _run_training().body:
        collector.visit(stmt)
    shadowed = {
        name: line for name, line in collector.bound.items() if name in MUST_STAY_GLOBAL
    }
    assert not shadowed, (
        "run_training binds module-level imports locally, which makes the earlier "
        f"reads UnboundLocalError: {shadowed}. Rename the local variable."
    )


def test_eval_scorer_is_a_module_level_import() -> None:
    import training.pipeline as pipeline

    assert callable(pipeline.score)
    assert pipeline.score.__module__ == "training.eval_set"
