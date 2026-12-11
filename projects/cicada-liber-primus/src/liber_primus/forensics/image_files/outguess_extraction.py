"""Roadmap #004.3: OutGuess extraction from every Liber Primus page JPEG with keys from the book. Rule (roadmap, fixed
before the run): a hit is a fixed file signature, a PGP armour start, or >= 90% printable over >= 64 bytes. Order: a
planted positive control, the criterion's false-alarm rate on 1,000 random keys over five pages, the keyed run.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.image_files.outguess_extraction
"""

import random
import re
import string
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from liber_primus.core import gematria as lp

OG = lp.WORK / "tools" / "outguess" / "outguess"
PAGES = sorted((lp.RAW / "iddqd" / "liber-primus__images--full").glob("*.jpg"))
TEXT = lp.RAW / "iddqd" / "liber-primus__translation"
CAL_PAGES = ("30", "40", "50", "56", "70")
PRINTABLE = set(string.printable.encode())
# file(1) flagged 193 of 5,000 random-key outputs on weak magic, so only fixed signatures of 3+ bytes count.
MAGIC = (
    ("png", b"\x89PNG\r\n\x1a\n"),
    ("jpeg", b"\xff\xd8\xff"),
    ("gif", b"GIF8"),
    ("pdf", b"%PDF-"),
    ("zip", b"PK\x03\x04"),
    ("gzip", b"\x1f\x8b\x08"),
    ("bzip2", b"BZh"),
    ("7z", b"7z\xbc\xaf\x27\x1c"),
    ("elf", b"\x7fELF"),
    ("ogg", b"OggS"),
    ("riff", b"RIFF"),
    ("mp3", b"ID3"),
    ("xz", b"\xfd7zXZ"),
)


def hit(data):
    """Return the hit label (pgp, printable or magic signature) of extracted data, or an empty string."""
    if data.startswith(b"-----BEGIN PGP"):
        return "pgp"
    if len(data) >= 64 and sum(b in PRINTABLE for b in data) / len(data) >= 0.9:
        return "printable"
    return next((f"magic: {name}" for name, m in MAGIC if data.startswith(m)), "")


def extract(job):
    """Run outguess on one page with one key and return the page, key and any hit."""
    page, key = job
    with tempfile.NamedTemporaryFile() as out:
        args = [str(OG)] + (["-k", key] if key else []) + ["-r", str(page), out.name]
        try:
            subprocess.run(args, capture_output=True, timeout=30, check=False)
        except subprocess.TimeoutExpired:
            return page.stem, key, "timeout"
        data = Path(out.name).read_bytes()
    return page.stem, key, hit(data) if data else ""


def run(jobs):
    """Extract every page and key job in parallel and return the ones with a hit."""
    with ProcessPoolExecutor(max_workers=12) as pool:
        return [r for r in pool.map(extract, jobs, chunksize=64) if r[2]]


def book_keys():
    """Return the candidate keys drawn from the book text."""
    lines = []
    for f in sorted(TEXT.glob("*.txt")):
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.split("\t")[-1].strip()
            if ln and not ln.startswith("+"):
                lines.append(re.sub(r"\s+", " ", ln))
    words = {w for ln in lines for w in re.findall(r"[A-Za-z]+", ln)}
    phrases = set(lines)
    keys = set()
    for s in words | phrases:
        for v in (s, s.lower(), s.upper(), s.capitalize(), s.replace(" ", ""), s.lower().replace(" ", "")):
            keys.add(v)
    named = [
        "3301",
        "1033",
        "9133",
        "5243",
        "cicada",
        "Cicada",
        "cicada3301",
        "Cicada3301",
        "Cicada 3301",
        "liber primus",
        "Liber Primus",
        "LiberPrimus",
        "liberprimus",
        "instar",
        "emergence",
        "parable",
        "divinity",
        "firfumferenfe",
        "circumference",
        "koan",
        "gematria",
        "Gematria Primus",
        "3301 1033",
    ]
    keys |= set(named) | {str(n) for n in range(3302)}
    return sorted(k for k in keys if k and len(k) <= 512)


def main():
    """Run the planted control, the false-alarm check and the keyed extraction over every page."""
    print(f"python {sys.version.split()[0]}; pages {len(PAGES)}; outguess {OG}")
    rng = random.Random(3301)

    # Planted control: embed a short English message with a key, then extract it through the same path.
    with tempfile.TemporaryDirectory() as d:
        msg, stego = Path(d) / "m.txt", Path(d) / "s.jpg"
        msg.write_text("A planted control message for the outguess key search, plain English text.\n" * 3)
        subprocess.run(
            [str(OG), "-k", "plantedkey", "-d", str(msg), str(PAGES[30]), str(stego)], capture_output=True, check=True
        )
        print(
            f"control: planted key -> {extract((stego, 'plantedkey'))[2]!r}; wrong key -> "
            f"{extract((stego, 'wrongkey'))[2]!r}"
        )

    cal_keys = ["".join(rng.choices(string.ascii_letters + string.digits, k=rng.randint(4, 24))) for _ in range(1000)]
    cal = run([(p, k) for p in PAGES if p.stem in CAL_PAGES for k in cal_keys])
    print(f"false-alarm calibration: {len(cal_keys)} random keys x {len(CAL_PAGES)} pages; hits {len(cal)}")
    for r in cal[:20]:
        print(f"   {r}")
    if cal:
        print("criterion triggers on random keys: stop and tighten before the keyed run")
        return 1

    keys = [*book_keys(), ""]
    hits = run([(p, k) for p in PAGES for k in keys])
    print(
        f"keyed run: {len(keys)} keys (incl. no key) x {len(PAGES)} pages = {len(keys) * len(PAGES)} extractions; "
        f"hits {len(hits)}"
    )
    for r in hits:
        print(f"   {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
