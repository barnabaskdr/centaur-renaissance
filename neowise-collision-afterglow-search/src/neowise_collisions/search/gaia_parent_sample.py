"""The full bright-star search's parent, as frozen in probe.md: Gaia DR3 FGK dwarfs with G 10–14, fetched by TAP
in random_index ranges narrow enough for the archive's 60 s anonymous limit, and joined into one CSV.
Usage: python -I gaia_parent_sample.py OUT_DIR
"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ARI Heidelberg's mirror: its 1,000,000–2,000,000 range matched ESA's byte for byte while ESA was down on 2026-10-31
TAP = "https://gaia.ari.uni-heidelberg.de/tap/sync"  # its async queue held jobs for minutes
QUERY = (
    "SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, random_index FROM gaiadr3.gaia_source "
    "WHERE bp_rp BETWEEN 0.6 AND 1.3 AND phot_g_mean_mag BETWEEN 10 AND 14 AND parallax > 1 AND ruwe < 1.4 "
    "AND random_index >= {lo} AND random_index < {hi} ORDER BY random_index"
)
# DR3 random_index runs 0 to 1,811,709,770; a 1M-wide range took 45 s on 2026-10-31.
STEP, TOP = 1_000_000, 1_812_000_000


def curl(*args: str) -> str:
    """Run curl with a 600 s limit and return its output."""
    return subprocess.run(
        ["curl", "-sS", "--max-time", "600", *args], capture_output=True, text=True, check=True
    ).stdout


def attempt(lo: int, hi: int, dest: Path) -> str:
    """Fetch one random_index range to dest and return why it failed, or an empty string."""
    tmp = dest.with_suffix(".dl")
    curl(
        "-o", str(tmp), "-d", "REQUEST=doQuery", "-d", "LANG=ADQL", "-d", "FORMAT=csv", "-d", "MAXREC=10000000",
        "--data-urlencode", f"QUERY={QUERY.format(lo=lo, hi=hi)}", TAP,
    )  # fmt: skip
    if tmp.read_text()[:9] != "source_id":
        return "result is not the CSV"
    tmp.rename(dest)
    return ""


def fetch(lo: int) -> None:
    """Fetch one range's part file, splitting it further on each retry."""
    part = OUT / f"part_{lo // STEP:04d}.csv"
    # each retry splits the range in two again, so a busy archive still finishes each piece inside 60 s
    for k in range(4):
        if part.exists():
            return
        n = 2**k
        pieces = [OUT / f"{part.stem}.{i}of{n}.tmp" for i in range(n)]
        why = ""
        for i, piece in enumerate(pieces):
            if piece.exists():
                continue
            try:
                why = attempt(lo + i * STEP // n, lo + (i + 1) * STEP // n, piece)
            except subprocess.CalledProcessError as err:
                why = f"curl exit {err.returncode}"
            if why:
                break
        if not why:
            with part.with_suffix(".dl").open("w") as w:
                w.write(pieces[0].open().readline())
                for piece in pieces:
                    w.writelines(piece.open().readlines()[1:])
            part.with_suffix(".dl").rename(part)
            for piece in pieces:
                piece.unlink()
            return
        print(f"range {lo}: {why}, try {k + 1}", flush=True)
        time.sleep(30)


OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(fetch, range(0, TOP, STEP)))
parts = sorted(OUT.glob("part_*.csv"))
if len(parts) != len(range(0, TOP, STEP)):
    raise SystemExit(f"{len(parts)} of {len(range(0, TOP, STEP))} ranges fetched; rerun to fill the rest")
with (OUT / "parent.csv").open("w") as w:
    w.write(parts[0].open().readline())
    for p in parts:
        w.writelines(p.open().readlines()[1:])
print(f"parent: {sum(1 for _ in (OUT / 'parent.csv').open()) - 1} stars", flush=True)
