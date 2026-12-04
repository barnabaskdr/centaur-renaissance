"""Hold every project folder to the repository's one shape, file naming and Python style; stdlib only.

Run from the repository root: `python3 .github/scripts/check_project.py`. It reads tracked files only, and CI, the
pre-commit hook and the export tool all run it, so a new project meets the same rules before it can land.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path, PurePosixPath

NOT_PROJECTS = frozenset({".github", "common"})
ROOT_FILES = frozenset({"README.md", "CLAUDE.md", "CITATION.cff", "LICENSE", ".gitignore"})
PROJECT_FILES = frozenset(
    {"README.md", "CLAUDE.md", "PROTOCOL.md", "pyproject.toml", "uv.lock", ".python-version", "params.yaml"}
)
PROJECT_DIRS = frozenset({"docs", "data", "src", "steps", "tests"})
HEADINGS = ("## Method", "## Layout", "## Reproduce", "## Data and licence", "## AI use", "## Citation")
# Loaded by path: `python3 -I` leaves this folder off sys.path.
_SPEC = importlib.util.spec_from_file_location("code_rules", Path(__file__).with_name("code_rules.py"))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError("code_rules.py is missing beside check_project.py")
code_rules = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(code_rules)


def tracked() -> list[PurePosixPath]:
    """Return the repository's tracked files."""
    out = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    return [PurePosixPath(p) for p in out.split("\0") if p]


def layout_problems(files: list[PurePosixPath]) -> list[str]:
    """Return breaches of the one-level repository shape and the per-project allowlist."""
    problems = []
    projects = sorted({f.parts[0] for f in files if len(f.parts) > 1 and f.parts[0] not in NOT_PROJECTS})
    problems += [f"{f}: the repository root holds only {sorted(ROOT_FILES)}" for f in files
                 if len(f.parts) == 1 and f.name not in ROOT_FILES]  # fmt: skip
    for project in projects:
        own = [f for f in files if f.parts[0] == project]
        names = {f.parts[1] for f in own}
        if "README.md" not in names:
            problems.append(f"{project}/: no README.md")
        if any(f.suffix == ".py" for f in own) and "pyproject.toml" not in names:
            problems.append(f"{project}/: code but no pyproject.toml")
        for f in own:
            top = f.parts[1]
            if len(f.parts) == 2 and top not in PROJECT_FILES:
                problems.append(f"{f}: not an allowed project file; docs go in docs/, inputs in data/")
            elif len(f.parts) > 2 and top not in PROJECT_DIRS:
                problems.append(f"{f}: {top}/ is not one of {sorted(PROJECT_DIRS)}")
            elif top == "src" and f.suffix == ".py" and len(f.parts) < 4:
                problems.append(f"{f}: code sits in a package, src/<package>/[<stage>/]<module>.py")
        problems += readme_problems(project=project, readme=PurePosixPath(project, "README.md"), names=names)
    return problems


def readme_problems(*, project: str, readme: PurePosixPath, names: set[str]) -> list[str]:
    """Return the README's missing required headings."""
    if "README.md" not in names:
        return []
    text = open(readme, encoding="utf-8").read()
    present = {line.strip() for line in text.splitlines() if line.startswith("## ")}
    return [f"{project}/README.md: no `{h}` section" for h in HEADINGS if h not in present]


def main() -> int:
    files = tracked()
    problems = layout_problems(files)
    for project in sorted({f.parts[0] for f in files if len(f.parts) > 1 and f.parts[0] not in NOT_PROJECTS}):
        own = [PurePosixPath(*f.parts[1:]) for f in files if f.parts[0] == project]
        problems += code_rules.problems(PurePosixPath(project), files=own)
    for p in problems:
        print(f"::error::{p}")
    print(f"project checks: {len(problems)} problem(s)" if problems else "project checks: clean")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
