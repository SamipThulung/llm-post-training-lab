"""Model-free checks for the retained notebooks and shared module interfaces."""
import ast
import builtins
import json
from pathlib import Path
import symtable
import unittest

ROOT = Path(__file__).resolve().parents[1]


def sources():
    for folder in ("utils", "configs", "scripts"):
        for path in sorted((ROOT / folder).glob("*.py")):
            yield path, path.read_text()
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text())
        yield path, "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")


def unresolved_globals(source, filename):
    table = symtable.symtable(source, str(filename), "exec")

    def references(scope):
        found = {s.get_name() for s in scope.get_symbols() if s.is_global() and s.is_referenced()}
        for child in scope.get_children():
            found |= references(child)
        return found

    bindings = {s.get_name() for s in table.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_namespace()}
    return references(table) - bindings - set(dir(builtins)) - {"__file__", "__name__", "__package__"}


class StructureTests(unittest.TestCase):
    def test_all_sources_compile(self):
        for path, source in sources():
            with self.subTest(path=path.name):
                compile(source, str(path), "exec")
                self.assertFalse(unresolved_globals(source, path), f"Unresolved names in {path.name}: {unresolved_globals(source, path)}")

    def test_notebooks_default_to_archive_mode(self):
        notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 11)
        for path in notebooks:
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text())
                context = {}
                for i, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] == "code":
                        exec(compile("".join(cell["source"]), f"{path.name}:{i}", "exec"), context)
                self.assertIs(context["RUN_EXPERIMENTS"], False)

    def test_local_imports_and_notebook_module_references(self):
        exports = {}
        for folder in ("utils", "configs"):
            for path in (ROOT / folder).glob("*.py"):
                key = f"{folder}.{path.stem}"
                scope = symtable.symtable(path.read_text(), str(path), "exec")
                exports[key] = {s.get_name() for s in scope.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}

        for path, source in sources():
            tree = ast.parse(source)
            aliases = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for item in node.names:
                        if item.name.startswith(("utils.", "configs.")):
                            self.assertIn(item.name, exports, f"{path.name}: {item.name}")
                            if item.asname:
                                aliases[item.asname] = item.name
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    module = node.module or ""
                    if module.startswith(("utils.", "configs.")):
                        self.assertIn(module, exports, f"{path.name}: {module}")
                        for item in node.names:
                            self.assertIn(item.name, exports[module], f"{path.name}: {module}.{item.name}")
                    elif module in {"utils", "configs"}:
                        for item in node.names:
                            key = f"{module}.{item.name}"
                            self.assertIn(key, exports, f"{path.name}: {key}")
                            aliases[item.asname or item.name] = key

            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                    key = aliases[node.value.id]
                    self.assertIn(node.attr, exports[key], f"{path.name}: {key}.{node.attr}")


if __name__ == "__main__":
    unittest.main()
