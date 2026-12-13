"""Hold every project folder to the repository's one shape, file naming and Python style; stdlib only.

Run from the repository root: `python3 .github/scripts/check_project.py`. It reads tracked files only, and CI, the
pre-commit hook and the export tool all run it, so a new project meets the same rules before it can land.
"""

import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

PROJECTS = PurePosixPath("projects")
TOP_DIRS = frozenset({".github", "projects"})
ROOT_FILES = frozenset({"README.md", "CLAUDE.md", "CITATION.cff", "LICENSE", ".gitignore", "records.json"})
PROJECT_FILES = frozenset(
    {"README.md", "CLAUDE.md", "PROTOCOL.md", "pyproject.toml", "uv.lock", "params.yaml"}
)
# uv reads no .python-version above a project, so each pyproject pins the one Python itself.
REQUIRES_PYTHON = "==3.14.*"
PROJECT_DIRS = frozenset({"docs", "data", "src", "steps", "tests"})
HEADINGS = ("## Method", "## Layout", "## Reproduce", "## Data and licence", "## AI use", "## Citation")
# records.py fills the Record section between these markers from records.json.
RECORD = "<!-- records: generated from records.json by .github/scripts/records.py -->"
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


def areas() -> dict[str, str]:
    """Return the area folders under projects/ and their labels, from records.json."""
    return json.loads(Path("records.json").read_text(encoding="utf-8"))["areas"]


def project_roots(files: list[PurePosixPath]) -> list[PurePosixPath]:
    """Return every project: an area's folder holding files, or each subfolder of one holding only folders."""
    inner = [f.relative_to(PROJECTS) for f in files if f.is_relative_to(PROJECTS)]
    inner = [f for f in inner if f.parts[0] != "common" and len(f.parts) > 2]
    tops = {PurePosixPath(*f.parts[:2]) for f in inner}
    flat = {PurePosixPath(*f.parts[:2]) for f in inner if len(f.parts) == 3}
    nested = {PurePosixPath(*f.parts[:3]) for f in inner if PurePosixPath(*f.parts[:2]) in tops - flat}
    return sorted(PROJECTS / r for r in (tops & flat) | nested)


def layout_problems(files: list[PurePosixPath]) -> list[str]:
    """Return breaches of the repository shape and the per-project allowlist."""
    problems = []
    roots = project_roots(files)
    problems += [f"{f}: the repository root holds only {sorted(ROOT_FILES)}" for f in files
                 if len(f.parts) == 1 and f.name not in ROOT_FILES]  # fmt: skip
    problems += [f"{f}: every folder but .github/ lives under projects/" for f in files
                 if len(f.parts) > 1 and f.parts[0] not in TOP_DIRS]  # fmt: skip
    problems += [f"{f}: projects/ holds only folders" for f in files if f.parent == PROJECTS]
    # Each project sits in the area its post's field names; records.json lists them with their README labels.
    under = [f.relative_to(PROJECTS) for f in files if f.is_relative_to(PROJECTS) and f.parent != PROJECTS]
    strays = sorted({f.parts[0] for f in under} - {"common", *areas()})
    problems += [f"projects/{a}/: not an area in records.json" for a in strays]
    problems += [f"projects/{f}: an area holds only folders" for f in under if len(f.parts) == 2 and f.parts[0] != "common"]
    # An outcome nests its approaches only once it holds two; a lone one is the outcome's folder itself.
    outcomes = [str(r.parent) for r in roots if len(r.parts) == 4]
    problems += [
        f"{o}/: one nested project; move it up to {o}/" for o in sorted(set(outcomes)) if outcomes.count(o) == 1
    ]
    for project in roots:
        own = [f.relative_to(project) for f in files if f.is_relative_to(project)]
        names = {f.parts[0] for f in own}
        if "README.md" not in names:
            problems.append(f"{project}/: no README.md")
        if any(f.suffix == ".py" for f in own) and "pyproject.toml" not in names:
            problems.append(f"{project}/: code but no pyproject.toml")
        if "pyproject.toml" in names and requires_python(project / "pyproject.toml") != REQUIRES_PYTHON:
            problems.append(f"{project}/pyproject.toml: needs requires-python = \"{REQUIRES_PYTHON}\"")
        for f in own:
            top = f.parts[0]
            if len(f.parts) == 1 and top not in PROJECT_FILES:
                problems.append(f"{project / f}: not an allowed project file; docs go in docs/, inputs in data/")
            elif len(f.parts) > 1 and top not in PROJECT_DIRS:
                problems.append(f"{project / f}: {top}/ is not one of {sorted(PROJECT_DIRS)}")
            elif top == "src" and f.suffix == ".py" and len(f.parts) < 3:
                problems.append(f"{project / f}: code sits in a package, src/<package>/[<stage>/]<module>.py")
        problems += readme_problems(project=project, readme=project / "README.md", names=names)
    return problems


def requires_python(pyproject: PurePosixPath) -> str | None:
    """Return the pyproject's requires-python."""
    return tomllib.loads(open(pyproject, encoding="utf-8").read()).get("project", {}).get("requires-python")


def readme_problems(*, project: PurePosixPath, readme: PurePosixPath, names: set[str]) -> list[str]:
    """Return the README's missing required headings and Record block."""
    if "README.md" not in names:
        return []
    text = open(readme, encoding="utf-8").read()
    present = {line.strip() for line in text.splitlines() if line.startswith("## ")}
    missing = [f"{project}/README.md: no `{h}` section" for h in HEADINGS if h not in present]
    return missing + ([] if RECORD in text else [f"{project}/README.md: no Record block opened by {RECORD}"])


def main() -> int:
    files = tracked()
    problems = layout_problems(files)
    for project in project_roots(files):
        own = [f.relative_to(project) for f in files if f.is_relative_to(project)]
        problems += code_rules.problems(project, files=own)
    for p in problems:
        print(f"::error::{p}")
    print(f"project checks: {len(problems)} problem(s)" if problems else "project checks: clean")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
