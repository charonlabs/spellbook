"""Provider SDK types stay inside their backend module."""

import ast
from pathlib import Path

import spellbook

PACKAGE = Path(spellbook.__file__).parent
SDK_HOME = PACKAGE / "backends" / "anthropic.py"


def _imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_anthropic_sdk_is_imported_only_by_its_backend() -> None:
    importers = {
        path for path in PACKAGE.rglob("*.py") if "anthropic" in _imported_roots(path)
    }
    assert importers == {SDK_HOME}
