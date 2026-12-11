"""Round #513: pairs of pages with equal runes at one place, by index from the page start and by (line, column). A key
sheet reused page after page would show as depth; GEE's digits fell to this table. Null: shuffles inside each page.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.equal_runes_by_place
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import first_departure_battery as s1

N, SHUFFLES, PLANTS = lp.N, 1000, 10


def coincidences(c: np.ndarray, *, place: np.ndarray, size: int) -> int:
    """Return the number of equal-rune pairs of pages at the same place."""
    t = np.bincount(place * N + c, minlength=size * N)
    return int((t * (t - 1) // 2).sum())


def p_value(
    c: np.ndarray, *, place: np.ndarray, size: int, pages: list[np.ndarray], rng: np.random.Generator, runs: int
) -> tuple:
    """Return the real coincidence count and its p value against within-page shuffles."""
    real = coincidences(c, place=place, size=size)
    null = []
    for _ in range(runs):
        q = c.copy()
        for idx in pages:
            q[idx] = rng.permutation(q[idx])
        null.append(coincidences(q, place=place, size=size))
    n = np.array(null)
    return real, float(n.mean()), float(n.std()), float((n >= real).mean())


def skipped(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Encipher p with key k under the skip rule at the 0.81 doublet-refusal rate."""
    out, j = [], 0
    for x in p.tolist():
        y = (x + int(k[j])) % N
        j += 1
        if out and y == out[-1] and np.random.default_rng(j).random() < 0.81:
            y = (x + int(k[j])) % N
            j += 1
        out.append(y)
    return np.array(out)


def main() -> None:
    """Test equal runes at one place by index from page start and by line and column."""
    rng = np.random.default_rng(513)
    c, lay = s1.unsolved()
    pages = [np.flatnonzero(lay.page == g) for g in np.unique(lay.page)]
    by_index = np.empty(len(c), dtype=np.int64)
    for idx in pages:
        by_index[idx] = np.arange(len(idx))
    line = np.cumsum(lay.line_start) - 1
    lines = np.empty(len(c), dtype=np.int64)
    cols = np.empty(len(c), dtype=np.int64)
    for idx in pages:
        lines[idx] = line[idx] - line[idx[0]]
    for ln in np.unique(line):
        at = np.flatnonzero(line == ln)
        cols[at] = np.arange(len(at))
    grid = lines * (cols.max() + 1) + cols
    uniq, grid = np.unique(grid, return_inverse=True)
    size = int(by_index.max()) + 1
    flat = np.array([r for w in english() for r in w])
    print(f"pages {len(pages)}, longest {size}, grid places {len(uniq)}", flush=True)
    forms = ("depth", "depth with skip", "GEE")
    for form in forms:
        ok = []
        for _ in range(PLANTS):
            s = int(rng.integers(0, len(flat) - len(c)))
            q, at = np.empty(len(c), dtype=np.int64), s
            key = rng.integers(0, N, size=2 * size + 8)
            subset = np.array([rng.permutation(N)[:15] for _ in range(size)])
            for idx in pages:
                p = flat[at : at + len(idx)]
                at += len(idx)
                if form == "depth":
                    q[idx] = (p + key[: len(idx)]) % N
                elif form == "depth with skip":
                    q[idx] = skipped(p, key)
                else:
                    pick = subset[np.arange(len(idx)), rng.integers(0, 15, size=len(idx))]
                    q[idx] = (p + pick) % N
            ok.append(p_value(q, place=by_index, size=size, pages=pages, rng=rng, runs=200)[3] < 0.01)
        print(f"plants {form}: {sum(ok)} of {PLANTS}", flush=True)
    for name, place, sz in (("index from page start", by_index, size), ("line and column", grid, len(uniq))):
        real, mean, sd, p = p_value(c, place=place, size=sz, pages=pages, rng=rng, runs=SHUFFLES)
        print(f"{name}: C {real}, null {mean:.1f} sd {sd:.1f}, z {(real - mean) / sd:.2f}, p {p:.4f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
