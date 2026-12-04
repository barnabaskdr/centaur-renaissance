"""Hold one project's Python to the public repo's naming and style rules; stdlib only, paths relative to the project.

Upstream of centaur-renaissance's `.github/scripts/code_rules.py` (a verbatim copy `check_kit_sync.py` holds equal),
so a lab probe and a published project meet the same rules. Layout and README rules stay in centaur's checker.
"""

import ast
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import PurePath

MAX_MODULES = 12
MODULE_DOCSTRING_LINES = 4
SNAKE = re.compile(r"[a-z][a-z0-9_]*")
YEAR = re.compile(r"(?:19|20)\d\d")
STEP_DIR = re.compile(r"\d\d-[a-z][a-z-]*")
VAGUE = frozenset(
    {"utils", "util", "misc", "helpers", "helper", "common", "stuff", "page", "sheet", "rich", "frame", "patch", "tmp"}
)
VAGUE_PREFIXES = ("new_", "tmp_", "old_", "test2")
SELF_NAMES = frozenset({"self", "cls"})


def problems(root: PurePath, *, files: Sequence[PurePath]) -> list[str]:
    """Return every naming, import and style breach among a project's files, given relative to `root`."""
    return naming_problems(root, files=files) + code_problems(root, files=files)


def naming_problems(root: PurePath, *, files: Sequence[PurePath]) -> list[str]:
    """Return modules over the per-folder cap and module or step names that do not say what they do."""
    out = []
    per_folder: dict[PurePath, int] = defaultdict(int)
    for f in files:
        if f.suffix != ".py":
            continue
        per_folder[f.parent] += f.name != "__init__.py"
        stem = f.stem
        if f.parts[0] == "steps" and len(f.parts) > 2 and not STEP_DIR.fullmatch(f.parts[1]):
            out.append(f"{root / f}: a step folder is named NN-what-it-does")
        if stem in {"__init__", "__main__", "conftest"}:
            continue
        bare = YEAR.sub("", stem)
        if not SNAKE.fullmatch(stem) or re.search(r"\d", bare):
            out.append(f"{root / f}: a module name is snake_case words, with no digits but a year")
        elif stem in VAGUE or stem.startswith(VAGUE_PREFIXES):
            out.append(f"{root / f}: `{stem}` does not say what the module does")
    out += [f"{root / d}/: {n} modules, over {MAX_MODULES}; split it into stages" for d, n in per_folder.items()
            if n > MAX_MODULES]  # fmt: skip
    return out


# A function passed as a value, or called with a starred argument, keeps positional parameters: its caller is a
# library or a tuple, so keywords cannot reach it.
def _exempt(trees: list[ast.Module]) -> set[str]:
    called = {id(n.func) for t in trees for n in ast.walk(t) if isinstance(n, ast.Call)}
    names = set()
    for tree in trees:
        for node in ast.walk(tree):
            if id(node) in called:
                continue
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                names.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                names.add(node.attr)
            elif isinstance(node, ast.Call) and any(isinstance(a, ast.Starred) for a in node.args):
                names.add(node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", ""))
    return names


def _functions(tree: ast.Module) -> list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, bool, bool]]:
    out = []

    def visit(node: ast.AST, *, nested: bool, subclass: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                out.append((child, nested, subclass))
                visit(child, nested=True, subclass=False)
            elif isinstance(child, ast.ClassDef):
                visit(child, nested=nested, subclass=bool(child.bases))
            else:
                visit(child, nested=nested, subclass=subclass)

    visit(tree, nested=False, subclass=False)
    return out


def style_problems(path: PurePath, *, tree: ast.Module, passed: set[str]) -> list[str]:
    """Return keyword-only and docstring breaches; a subclass method may keep its base's signature and docstring."""
    out = []
    doc = ast.get_docstring(tree, clean=False)
    if doc is None and path.name != "__init__.py":
        out.append(f"{path}: no module docstring")
    elif doc and len(doc.strip().splitlines()) > MODULE_DOCSTRING_LINES:
        out.append(f"{path}: module docstring over {MODULE_DOCSTRING_LINES} lines")
    for fn, nested, subclass in _functions(tree):
        where = f"{path}:{fn.lineno} {fn.name}"
        positional = [a.arg for a in [*fn.args.posonlyargs, *fn.args.args] if a.arg not in SELF_NAMES]
        dunder = fn.name.startswith("__") and fn.name.endswith("__")
        overrides = subclass and fn.name != "__init__"
        # numba cannot bind keyword-only parameters when one compiled function calls another
        jitted = any("jit" in ast.unparse(d).split("(")[0] for d in fn.decorator_list)
        exempt = fn.name in passed or overrides or jitted or (dunder and fn.name != "__init__")
        if len(positional) > 1 and not exempt:
            out.append(f"{where}: parameters after `{positional[0]}` are keyword-only (add `*`)")
        doc = ast.get_docstring(fn, clean=False)
        private = fn.name.startswith("_") or nested
        if private and doc is not None and not dunder:
            out.append(f"{where}: a private function has no docstring; use a comment for an external shape")
        elif doc is None and (overrides or fn.name.startswith("test_")):
            continue
        elif not private and (doc is None or len(doc.strip().splitlines()) != 1):
            out.append(f"{where}: a public function has a one-line docstring")
    return out


def code_problems(root: PurePath, *, files: Sequence[PurePath]) -> list[str]:
    """Return import and style breaches across one project's Python modules."""
    out = []
    modules: list[tuple[PurePath, ast.Module]] = []
    for f in files:
        if f.suffix == ".py":
            try:
                modules.append((root / f, ast.parse(open(root / f, encoding="utf-8").read(), filename=str(f))))
            except SyntaxError as err:
                out.append(f"{root / f}: does not parse ({err.msg})")
    passed = _exempt([t for _, t in modules])
    for path, tree in modules:
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                name = node.module
            elif isinstance(node, ast.Import):
                name = next((a.name for a in node.names if a.name.split(".")[0] == "scripts"), None)
            else:
                continue
            if name and name.split(".")[0] == "scripts":
                out.append(f"{path}:{node.lineno}: imports by package path, not `scripts`")
        out += style_problems(path, tree=tree, passed=passed)
    return out
