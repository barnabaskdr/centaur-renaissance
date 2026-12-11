"""Round #516's two page tables, one file each, keyed by image number; the join lives only in r516_battery.join.
pages_art.csv holds drawings, marks and file facts; pages_text.csv holds the transcription's page facts. Forensics
come from file bytes; the eye columns were read off the contact sheets.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.shared_machinery.page_tables
"""

import csv
import hashlib
import struct
from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.image_files.embedded_metadata import jpeg
from liber_primus.statistics.shared_machinery import dot_geometry_battery as r515
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.transcription import image_transcription as d

OUT = lp.RESULTS / "r516"
N, IMAGES = lp.N, 75
GEMATRIA = np.array(lp.primes(N))
EYE_NUMERALS, EYE_SQUARE, EYE_BLOCK = {5, 16, 32, 66, 67, 68, 73}, {5, 16, 32}, {66, 67, 68}
COLUMNS = {
    "image": ("both", "key", "file name"),
    "stamps": ("art", "text", "figures.csv: art stamps, ids joined by +"),
    "section": ("art", "category", "run of consecutive images sharing an art stamp, or of images between runs"),
    "side": ("art", "category", "side of the page's largest art figure"),
    "orient": ("art", "category", "orientation of that figure against its stamp"),
    "figures": ("art", "count", "art figures"),
    "ink": ("art", "number", "art ink share of the page"),
    "initials": ("art", "count", "red initials"),
    "stops": ("art", "count", "r515 marks of four dots"),
    "clusters": ("art", "count", "r515 marks of 13 dots"),
    "dots_one": ("art", "count", "r515 marks of one dot"),
    "numerals": ("art", "flag", "eye: page carries numerals"),
    "square": ("art", "flag", "eye: numerals in a square"),
    "block": ("art", "flag", "eye: block of base-60 text"),
    "bytes": ("art", "number", "file size; image 10 holds the whole concatenated index.bin"),
    "dqt": ("art", "category", "sha256 prefix of the quantisation tables"),
    "profile": ("art", "category", "sha256 prefix of the header segments p6_metadata reads"),
    "outguess": ("art", "number", "size of the OutGuess output from lp_outguessed"),
    "master": ("text", "number", "%-page, blank on images 0, 2 and 67"),
    "seg": ("text", "category", "segment at the page's first rune"),
    "solved": ("text", "flag", "segment outside lp.UNSOLVED"),
    "lines": ("text", "count", "lines with runes"),
    "runes": ("text", "count", "runes"),
    "words": ("text", "count", "words"),
    "ioc": ("text", "number", "index of coincidence, flat = 1"),
    "doublets": ("text", "number", "share of adjacent equal runes"),
    "word_len": ("text", "number", "mean word length"),
    "gematria": ("text", "number", "mean Gematria prime"),
}


def image_of(master: int) -> int:
    """Return the image number of a master page."""
    return 1 if master == 0 else master + 2


def master_pages() -> list[dict]:
    """Parse the iddqd master as s1.unsolved does, over every segment; '%' also ends a word."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    pages: list[dict] = [{"master": 0, "seg": None, "runes": [], "lines": 0, "words": 0}]
    for si, s in enumerate(body.split("$")[:-1]):
        word, line = True, True
        for ch in s:
            page = pages[-1]
            if ch in lp.IDX:
                if page["seg"] is None:
                    page["seg"] = si
                page["runes"].append(lp.IDX[ch])
                page["lines"] += line
                page["words"] += word
                word = line = False
            elif ch in s1.BREAKS:
                word = True
            elif ch == "/":
                line = True
            elif ch == "%":
                pages.append({"master": len(pages), "seg": None, "runes": [], "lines": 0, "words": 0})
                word = line = True
    return pages


def text_row(p: dict) -> dict:
    """Return the text facts of one master page."""
    r = np.array(p["runes"])
    n = len(r)
    ioc = (np.bincount(r, minlength=N) * (np.bincount(r, minlength=N) - 1)).sum() * N / (n * (n - 1))
    return {
        "image": image_of(p["master"]),
        "master": p["master"],
        "seg": p["seg"],
        "solved": int(p["seg"] not in lp.UNSOLVED),
        "lines": p["lines"],
        "runes": n,
        "words": p["words"],
        "ioc": round(float(ioc), 5),
        "doublets": round(float((r[1:] == r[:-1]).mean()), 5),
        "word_len": round(n / p["words"], 4),
        "gematria": round(float(GEMATRIA[r].mean()), 4),
    }


def check_numbering(rows: list[dict]) -> None:
    """Every row whose rune count matches a master line must sit on image_of's image."""
    _pages, label, unsolved = r515.page_groups()
    if not unsolved == {r["image"] for r in rows if not r["solved"]}:
        raise ValueError("unsolved set differs from s1.unsolved")
    text = lp.IDDQD.read_text(encoding="utf-8").split("Page     : %", 1)[1]
    where: dict[tuple, set[int]] = {}
    for pi, pg in enumerate(text.split("%")):
        for ln in pg.split("/"):
            where.setdefault(tuple(d.IDX[c] for c in ln if c in d.IDX), set()).add(pi)
    wrong = [
        (i, r) for (i, r), line in label.items() if not any(image_of(m) == i for m in where.get(tuple(line), set()))
    ]
    print(f"rows checked {len(label)}, on the wrong image {len(wrong)}", wrong[:8], flush=True)
    if wrong:
        raise ValueError("failed check: not wrong")
    c, lay = s1.unsolved()
    if not (len(c), int(lay.word_start.sum()), len(np.unique(lay.page))) == (12956, 2928, 55):
        raise ValueError(
            "failed check: (len(c), int(lay.word_start.sum()), len(np.unique(lay.page))) == (12956, 2928, 55)"
        )
    if not sum(r["runes"] for r in rows if not r["solved"]) == 12956:
        raise ValueError("failed check: sum((r['runes'] for r in rows if not r['solved'])) == 12956")
    if not sum(r["words"] for r in rows if not r["solved"]) == 2928:
        raise ValueError("failed check: sum((r['words'] for r in rows if not r['solved'])) == 2928")


def write(name: str, *, rows: list[dict], file: str) -> None:
    """Write the page table columns of one file kind to CSV."""
    keys = [k for k, v in COLUMNS.items() if v[0] in (file, "both")]
    with open(OUT / name, "w", newline="") as fh:
        out = csv.DictWriter(fh, keys, restval="")
        out.writeheader()
        out.writerows(rows)
    print(name, hashlib.sha256((OUT / name).read_bytes()).hexdigest(), len(rows), flush=True)


def dqt(b: bytes) -> str:
    """Return the JPEG quantisation tables of a file as a hex string."""
    out, i = b"", 2
    while i + 4 <= len(b) and b[i] == 0xFF and b[i + 1] != 0xDA:
        n = struct.unpack(">H", b[i + 2 : i + 4])[0]
        if b[i + 1] == 0xDB:
            out += b[i + 4 : i + 2 + n]
        i += 2 + n
    return hashlib.sha256(out).hexdigest()[:8]


def sections(stamps: list[set[int]]) -> list[int]:
    """Number runs of images sharing an art stamp with a neighbour; images between runs form runs of their own."""
    shared = [False] + [bool(stamps[i] & stamps[i + 1]) for i in range(IMAGES - 1)] + [False]
    linked = [shared[i] or shared[i + 1] for i in range(IMAGES)]
    out, s = [0], 0
    for i in range(1, IMAGES):
        s += not shared[i] and (linked[i - 1] or linked[i])
        out.append(s)
    return out


def art_rows() -> list[dict]:
    """Return the art rows of every image from figures and marks."""
    with open(OUT / "figures.csv") as fh:
        figs = list(csv.DictReader(fh))
    marks = np.load(lp.RESULTS / "r515" / "pages.npy", allow_pickle=True)
    if not len(marks) == IMAGES:
        raise ValueError("failed check: len(marks) == IMAGES")
    stamps: list[set[int]] = [set() for _ in range(IMAGES)]
    for f in figs:
        if f["kind"] == "art":
            stamps[int(f["image"])].add(int(f["stamp"]))
    sec = sections(stamps)
    rows = []
    for i, path in enumerate(sorted(d.PAGES.glob("*.jpg"))):
        here = [f for f in figs if int(f["image"]) == i]
        art = sorted((f for f in here if f["kind"] == "art"), key=lambda f: -int(f["ink"]))
        sizes = Counter(m[5] for r in marks[i]["rows"] for m in r["marks"])
        b = path.read_bytes()
        oug = lp.RAW / "iddqd" / "lp_outguessed" / f"{i:02d}.txt"
        rows.append(
            {
                "image": i,
                "stamps": "+".join(str(s) for s in sorted(stamps[i])),
                "section": sec[i],
                "side": art[0]["side"] if art else "",
                "orient": art[0]["orient"] if art else "",
                "figures": len(art),
                "ink": round(sum(int(f["ink"]) for f in art) / (2400 * 3600), 5),
                "initials": sum(f["kind"] == "initial" for f in here),
                "stops": sizes[4],
                "clusters": sizes[13],
                "dots_one": sizes[1],
                "numerals": int(i in EYE_NUMERALS),
                "square": int(i in EYE_SQUARE),
                "block": int(i in EYE_BLOCK),
                "bytes": len(b),
                "dqt": dqt(b),
                "profile": hashlib.sha256("|".join(jpeg(b)).encode()).hexdigest()[:8],
                "outguess": oug.stat().st_size if oug.exists() else "",
            }
        )
    return rows


def main() -> None:
    """Write the art and text page tables."""
    OUT.mkdir(parents=True, exist_ok=True)
    pages = [p for p in master_pages() if p["runes"]]
    text = [text_row(p) for p in pages]
    check_numbering(text)
    write("pages_text.csv", rows=sorted(text, key=lambda r: r["image"]), file="text")
    art = art_rows()
    print("marks", sum(r["stops"] for r in art), sum(r["clusters"] for r in art), flush=True)
    for key in ("dqt", "profile", "outguess", "section"):
        print(key, Counter(r[key] for r in art).most_common(12), flush=True)
    write("pages_art.csv", rows=art, file="art")


if __name__ == "__main__":
    main()
