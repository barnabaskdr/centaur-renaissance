"""Apply the frozen within-painter sky-colour rule: each painter's mean sky log red-to-green ratio after an eruption
minus before, averaged over painters, against a sign-flip null and against later three-year placebo blocks.
Arguments: none   (from the probe folder; reads data/, results/sky2.jsonl)"""

import csv
import json
from pathlib import Path

import numpy as np

SKY = Path("out/sky2.jsonl")  # CLIPSeg masks, refrozen after segformer_sky.py's void check
ANON = {"Q4233718"}  # Wikidata's "anonymous"
EVENTS = {"Krakatau": ((1873, 1882), (1884, 1886)), "Tambora": ((1805, 1814), (1816, 1818))}
PLACEBOS = [(1887, 1889), (1890, 1892), (1893, 1895), (1896, 1898)]  # after-blocks set against Krakatau's baseline
MIN_PAINTERS, ALPHA, FLIPS, SEED = 30, 0.05, 10000, 20261124
INJECT = (0.005, 0.01, 0.02, 0.04)  # log R/G shifts added to after-window skies, reported as reach only


def load() -> dict[str, tuple[int, str, dict]]:
    """Map each measured painting with one named creator to (year, creator, sky row)."""
    year = {
        r["p"].rsplit("/", 1)[1]: int(r["y"])
        for f in Path("dl/data").glob("landscapes-*.csv")
        for r in csv.DictReader(f.open())
    }
    by: dict[str, list[str]] = {}
    with Path("dl/data/creators.csv").open() as fh:
        for r in csv.DictReader(fh):
            by.setdefault(r["q"], []).append(r["creator"])
    rows = [json.loads(r) for r in SKY.read_text().splitlines()]
    return {
        r["q"]: (year[r["q"]], by[r["q"]][0], r)
        for r in rows
        if "lrg" in r and len(by.get(r["q"], [])) == 1 and by[r["q"]][0] not in ANON
    }


def diffs(data: dict, *, before: tuple[int, int], after: tuple[int, int], key: str, shift: float) -> np.ndarray:
    """Per painter with paintings in both windows: mean after minus mean before."""
    groups: dict[str, tuple[list[float], list[float]]] = {}
    for y, c, r in data.values():
        g = groups.setdefault(c, ([], []))
        if before[0] <= y <= before[1]:
            g[0].append(r[key])
        elif after[0] <= y <= after[1]:
            g[1].append(r[key] + shift)
    return np.array([np.mean(a) - np.mean(b) for b, a in groups.values() if a and b])


def flip_p(d: np.ndarray, *, sign: int) -> float:
    """One-sided sign-flip p that the mean difference is this large in the given direction."""
    rng = np.random.default_rng(SEED)
    null = (rng.choice([-1.0, 1.0], size=(FLIPS, len(d))) * d).mean(axis=1)
    return float(((sign * null) >= sign * d.mean()).mean())


def main() -> None:
    """Print the within-painter sky-colour effect against the sign-flip null and placebo blocks."""
    data = load()
    print(f"paintings with a sky and one named painter: {len(data)}")
    for name, (before, after) in EVENTS.items():
        d = diffs(data=data, before=before, after=after, key="lrg", shift=0)
        s = diffs(data=data, before=before, after=after, key="sat", shift=0)
        print(f"{name}: painters {len(d)}; log R/G after-before {d.mean():+.4f}, p {flip_p(d=d, sign=1):.4f}; "
              f"saturation after-before {s.mean():+.4f}, p(lower) {flip_p(d=s, sign=-1):.4f}")  # fmt: skip
        if name == "Krakatau":
            for lo, hi in PLACEBOS:
                pd_ = diffs(data=data, before=before, after=(lo, hi), key="lrg", shift=0)
                print(f"  placebo {lo}-{hi}: painters {len(pd_)}, log R/G after-before {pd_.mean():+.4f}")
            for x in INJECT:
                di = diffs(data=data, before=before, after=after, key="lrg", shift=x)
                print(f"  injected +{x}: p {flip_p(d=di, sign=1):.4f}")


if __name__ == "__main__":
    main()
