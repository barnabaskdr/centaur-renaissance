"""Rebuild dl/ from data/manifest.yaml: download each REAL-J volume, check its sha256, and extract its text with pdftotext.
The volumes are public-domain journal years the Academy repository serves free, so refdata/ can be swept and refetched.
"""

import hashlib
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Download each manifest volume into dl/, check its sha256 and extract its text."""
    out = ROOT / "dl"
    out.mkdir(parents=True, exist_ok=True)
    for row in yaml.safe_load((ROOT / "data/manifest.yaml").read_text(encoding="utf-8")):
        pdf = out / row["url"].rsplit("/", 1)[1]
        if not pdf.exists():
            subprocess.run(["curl", "-sSfL", "-o", pdf, row["url"]], check=True)
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != row["sha256"]:
            raise SystemExit(f"{pdf.name}: sha256 differs from data/manifest.yaml")
        # tk1883.txt etc., the plain text the journal pass searched
        txt = out / f"tk{pdf.stem.rsplit('_', 1)[1]}.txt"
        if not txt.exists():
            subprocess.run(["pdftotext", pdf, txt], check=True)
        print(f"{pdf.name} ok")


if __name__ == "__main__":
    main()
