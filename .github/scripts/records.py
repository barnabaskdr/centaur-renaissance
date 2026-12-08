"""Render records.json into the root README's project table and each project README's Record section.

records.json lists every project with its field label, its question and its public outputs (preregistration, code
release, preprint, paper, post), each dated the day it went public. The generated text sits between `<!-- records -->`
markers; `--check` fails when a README differs from what this script would write. Stdlib only.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
START, END = "<!-- records: generated from records.json by .github/scripts/records.py -->", "<!-- /records -->"
BLOCK = re.compile(re.escape(START) + r"\n.*?" + re.escape(END), re.DOTALL)
KIND = {"prereg": "Preregistration", "code": "Code release", "preprint": "Preprint", "paper": "Paper", "post": "Post"}
BADGE = {"prereg": ("OSF", "blue"), "code": ("DOI", "1682d4"), "preprint": ("preprint", "b31b1b"), "paper": ("paper", "green")}


def _version_key(output: dict) -> tuple[int, ...]:
    return tuple(int(part) for part in output.get("version", "0").split("."))


def _label(url: str) -> str:
    return url.removeprefix("https://doi.org/").removeprefix("https://")


def _latest(outputs: list[dict], kind: str) -> dict | None:
    return max((o for o in outputs if o["kind"] == kind), key=_version_key, default=None)


def _badge(output: dict) -> str:
    name, colour = BADGE[output["kind"]]
    text = quote(_label(output["url"]).replace("-", "--").replace("_", "__"), safe="")
    return f"[![{name}](https://img.shields.io/badge/{name}-{text}-{colour})]({output['url']})"


def table(projects: list[dict]) -> str:
    """Return the root README's table: each project's field, folder, question and badges for its latest outputs."""
    rows = ["| Field | Project | Question | Record |", "|---|---|---|---|"]
    for p in projects:
        latest = [o for kind in BADGE if (o := _latest(p["outputs"], kind))]
        badges = " ".join(map(_badge, latest))
        rows.append(f"| {p['field']} | [{p['folder']}](projects/{p['folder']}/) | {p['question']} | {badges} |")
    return "\n".join(rows)


def record(project: dict) -> str:
    """Return a project README's Record section: every public output, oldest first, and the latest code version."""
    if not project["outputs"]:
        return "## Record\n\nThe Zenodo deposit of this release is to follow."
    rows = ["## Record", "", "| Output | Version | Public since | Link |", "|---|---|---|---|"]
    for o in project["outputs"]:
        rows.append(f"| {KIND[o['kind']]} | {o.get('version', '')} | {o['date']} | [{_label(o['url'])}]({o['url']}) |")
    if code := _latest(project["outputs"], "code"):
        rows += ["", f"The latest code release is {code['version']}, [{_label(code['url'])}]({code['url']}). A release"
                 " is frozen and is what the paper and post cite; this folder carries later work on the same question,"
                 " so a number here may differ from it until the next release."]
    return "\n".join(rows)


def _render(path: Path, body: str) -> tuple[str, str]:
    text = path.read_text()
    if not BLOCK.search(text):
        sys.exit(f"{path.relative_to(ROOT)}: no {START} ... {END} block to fill")
    return text, BLOCK.sub(lambda _: f"{START}\n{body}\n{END}", text, count=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="fail when a README differs from records.json")
    args = ap.parse_args()
    projects = json.loads((ROOT / "records.json").read_text())["projects"]
    targets = [(ROOT / "README.md", table(projects))]
    targets += [(ROOT / "projects" / p["folder"] / "README.md", record(p)) for p in projects]
    stale = []
    for path, body in targets:
        old, new = _render(path, body)
        if old != new:
            stale.append(str(path.relative_to(ROOT)))
            if not args.check:
                path.write_text(new)
    if args.check and stale:
        sys.exit(f"records.json and these READMEs differ; run .github/scripts/records.py: {', '.join(stale)}")


if __name__ == "__main__":
    main()
