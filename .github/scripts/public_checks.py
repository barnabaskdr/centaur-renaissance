"""Refuse tracked files a public research repo must not hold: big or data files, home paths, addresses, author notes.

Data belongs in each project's Zenodo deposit; figures under a `fig/` folder are the one binary exception.
"""

import re
import subprocess
import sys
from pathlib import Path

MAX_FILE = 5 * 1024 * 1024
MAX_PROJECT = 20 * 1024 * 1024
HEAVY = frozenset(
    ".pdf .zip .tgz .tar .gz .fits .fz .sqlite .db .zst .bsp .m4a .mp3 .jpg .jpeg .npz .npy .h5 .parquet".split()
)
HOME = re.compile(r"/Users/[A-Za-z]|/home/[a-z][a-z0-9_-]*/")  # leak-ok: home path the pattern itself
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")
ALLOWED_EMAIL = re.compile(r"noreply|example\.(?:com|org)|@users\.noreply\.github\.com")
CALLOUT = re.compile(r"^> \[!(?:note|question)\]", re.MULTILINE)


def main() -> int:
    public = sys.argv[1:] == ["--public"]
    listed = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True).stdout
    files = [Path(p) for p in listed.split("\0") if p]
    problems: list[str] = []
    per_project: dict[str, int] = {}
    for path in files:
        size = path.stat().st_size
        if len(path.parts) > 2 and path.parts[0] == "projects":
            key = "/".join(path.parts[:2])
            per_project[key] = per_project.get(key, 0) + size
        if size > MAX_FILE:
            problems.append(f"{path}: {size // 1024} KB, over 5 MB")
        if path.suffix.lower() in HEAVY and "fig" not in path.parts:
            problems.append(f"{path}: {path.suffix} belongs in the Zenodo deposit")
        data = path.read_bytes() if size <= MAX_FILE else b""
        # a NUL byte marks a binary figure, whose compressed bytes match the text patterns by chance
        text = "" if b"\0" in data else data.decode(errors="replace")
        for n, line in enumerate(text.splitlines(), start=1):
            if HOME.search(line):
                problems.append(f"{path}:{n}: a home-directory path")
            bad = [m for m in EMAIL.findall(line) if not ALLOWED_EMAIL.search(m) and not m.endswith((".py", ".md"))]
            if bad:
                problems.append(f"{path}:{n}: an email address")
        if public and path.suffix == ".md" and CALLOUT.search(text):
            problems.append(f"{path}: an author-note callout")
    problems += [f"{p}/: {s // 2**20} MB tracked, over 20 MB" for p, s in per_project.items() if s > MAX_PROJECT]
    for p in problems:
        print(f"::error::{p}")
    print(f"public checks: {len(problems)} problem(s)" if problems else "public checks: clean")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
