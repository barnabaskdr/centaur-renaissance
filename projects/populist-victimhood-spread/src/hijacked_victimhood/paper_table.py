"""Six-leader census table for the paper: strict and broad HV shares with Wilson 95% intervals, read only from the
frozen label files in out/; Putin's strict labels are scored on the 155 sampled transcripts.
Arguments: none"""

import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "out"
LEADERS = {
    "Orbán": (["pilot_strict_claude", "held_strict_claude"], "orban_broad_claude"),
    "Trump": (["trump_strict_claude", "trump_held_strict_claude"], "trump_broad_claude"),
    "Bolsonaro": (["bolsonaro_strict_claude"], "bolsonaro_broad_claude"),
    "Erdoğan": (["erdogan_strict_claude"], "erdogan_broad_claude"),
    "Putin": (["putin_strict_claude"], "putin_broad_claude"),
    "Modi": (["modi_strict_claude"], "modi_broad_claude"),
}


def _labels(name: str) -> dict[str, int]:
    rows = (json.loads(line) for line in (OUT / f"{name}.jsonl").read_text().splitlines() if line.strip())
    return {row["slug"]: row["hv"] for row in rows}


def _wilson(k: int, *, n: int) -> tuple[float, float]:
    z, p = 1.959964, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main() -> None:
    """Print each leader's strict and broad HV counts, shares and intervals."""
    print("leader | n | strict k | strict share (95%) | broad k | broad share (95%)")
    for leader, (strict_files, broad_file) in LEADERS.items():
        broad = _labels(name=broad_file)
        strict = {slug: hv for name in strict_files for slug, hv in _labels(name=name).items() if slug in broad}
        n = len(broad)
        if len(strict) != n:
            raise RuntimeError(f"{leader}: {len(strict)} strict labels for {n} broad")
        cells = []
        for codes in (strict, broad):
            k = sum(codes.values())
            lo, hi = _wilson(k=k, n=n)
            cells.append(f"{k} | {k / n:.2f} ({lo:.2f}-{hi:.2f})")
        print(f"{leader} | {n} | {' | '.join(cells)}")


if __name__ == "__main__":
    main()
