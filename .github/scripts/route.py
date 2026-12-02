"""Print the CI matrix: every project folder (one holding pyproject.toml, kit/ aside) touched since BASE, as JSON.

A kit change, an unknown base or a workflow change routes every project. Each entry carries its `[tool.centaur] ci`.
"""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ZERO = "0" * 40


def projects() -> list[Path]:
    """Return every project folder, one or two levels deep."""
    found = [*Path().glob("*/pyproject.toml"), *Path().glob("*/*/pyproject.toml")]
    return sorted(p.parent for p in found if p.parts[0] not in {"kit", ".github"})


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else ""
    every = not base or base == ZERO
    changed: list[str] = []
    if not every:
        diff = subprocess.run(["git", "diff", "--name-only", base, "HEAD"], capture_output=True, text=True)
        changed = diff.stdout.split() if diff.returncode == 0 else []
        every = diff.returncode != 0 or any(c.startswith(("kit/", ".github/")) for c in changed)
    rows = []
    for folder in projects():
        if every or any(c.startswith(f"{folder}/") for c in changed):
            meta = tomllib.loads((folder / "pyproject.toml").read_text())
            rows.append({"dir": str(folder), "ci": meta.get("tool", {}).get("centaur", {}).get("ci", "full")})
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"matrix={json.dumps({'include': rows})}\nany={'true' if rows else 'false'}\n")


if __name__ == "__main__":
    main()
