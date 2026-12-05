"""Print the CI matrix: every project folder (one holding pyproject.toml, nested ones too) touched since BASE, as JSON.

A projects/common/ change, an unknown base or a workflow change routes every project. Each entry carries its `[tool.centaur] ci`.
"""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from check_project import project_roots, tracked

ZERO = "0" * 40


def projects() -> list[Path]:
    """Return every project folder holding a pyproject.toml, nested approaches included."""
    return [Path(p) for p in project_roots(tracked()) if (Path(p) / "pyproject.toml").is_file()]


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else ""
    every = not base or base == ZERO
    changed: list[str] = []
    if not every:
        diff = subprocess.run(["git", "diff", "--name-only", base, "HEAD"], capture_output=True, text=True)
        changed = diff.stdout.split() if diff.returncode == 0 else []
        every = diff.returncode != 0 or any(c.startswith(("projects/common/", ".github/")) for c in changed)
    rows = []
    for folder in projects():
        if every or any(c.startswith(f"{folder}/") for c in changed):
            meta = tomllib.loads((folder / "pyproject.toml").read_text())
            rows.append({"dir": str(folder), "ci": meta.get("tool", {}).get("centaur", {}).get("ci", "full")})
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"matrix={json.dumps({'include': rows})}\nany={'true' if rows else 'false'}\n")


if __name__ == "__main__":
    main()
