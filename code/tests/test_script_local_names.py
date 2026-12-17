"""Guard against stale local names in the path/figure scripts.

Three separate runs died after doing their expensive work -- one after a 600-step NEB,
one after writing a full profile table -- because a variable was removed from the top
of a function and its old name survived further down. A NameError at the end of an
otherwise complete run is the worst failure mode available, so the names that were
removed are named here and must not come back.
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GUARDED = {
    "scripts/run_dp_neb.py": ["manifest_path"],
}


def local_names(node: ast.AST) -> set[str]:
    """Every name a scope binds: assignments, imports, defs, and any argument."""

    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            names.add(child.id)
        elif isinstance(child, ast.arg):
            names.add(child.arg)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(child.name)
        elif isinstance(child, ast.alias):
            # `import numpy as np` binds `np`; `import os.path` binds `os`.
            names.add((child.asname or child.name).split(".")[0])
        elif isinstance(child, ast.ExceptHandler) and child.name:
            names.add(child.name)
        elif isinstance(child, ast.Global | ast.Nonlocal):
            names.update(child.names)
    return names


class TestNoStaleLocals(unittest.TestCase):
    def test_guarded_names_are_readable_wherever_they_are_read(self):
        for relative, names in GUARDED.items():
            source = (ROOT / relative).read_text(encoding="utf-8")
            tree = ast.parse(source)
            functions = [
                node
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            module_level = local_names(tree)
            for function in functions:
                available = local_names(function) | module_level
                for node in ast.walk(function):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                        if node.id not in names:
                            continue
                        with self.subTest(file=relative, function=function.name, name=node.id):
                            self.assertIn(
                                node.id,
                                available,
                                f"{relative}:{node.lineno} reads '{node.id}' in "
                                f"{function.name}() but nothing in scope assigns it",
                            )

    def test_every_static_name_error_is_a_guarded_one(self):
        """No function may read a name that is neither global, builtin, nor local."""

        import builtins

        for relative in GUARDED:
            tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
            module_level = local_names(tree)
            allowed = module_level | set(dir(builtins))
            for function in [
                node
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]:
                available = local_names(function) | allowed
                # names bound by comprehensions and lambdas inside the function
                for node in ast.walk(function):
                    if isinstance(
                        node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)
                    ):
                        available |= local_names(node)
                for node in ast.walk(function):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                        with self.subTest(file=relative, name=node.id, line=node.lineno):
                            self.assertIn(
                                node.id,
                                available,
                                f"{relative}:{node.lineno} reads unbound '{node.id}' in "
                                f"{function.name}()",
                            )


if __name__ == "__main__":
    unittest.main()
