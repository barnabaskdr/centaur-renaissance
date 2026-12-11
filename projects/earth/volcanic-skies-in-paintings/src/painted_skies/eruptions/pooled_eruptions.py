"""Apply the frozen pooled eruption rule in probe.md: for each painter and eruption, mean sky log R/G in the three
years after minus the mean of the before window and the later placebo years, which cancels a steady drift; pooled
over every painter-eruption pair, against a one-sided sign-flip null.
Arguments: none   (from the probe folder; reads data/, results/sky2.jsonl)"""

import numpy as np

from painted_skies.eruptions.within_painter import ALPHA, SEED, flip_p, load

# before window, after window, placebo window (the veil cleared, before the next listed eruption)
EVENTS = {
    "Laki 1783": ((1773, 1782), (1784, 1786), (1787, 1798)),
    "Tambora 1815": ((1805, 1814), (1816, 1818), (1819, 1830)),
    "Cosigüina 1835": ((1825, 1834), (1836, 1838), (1839, 1850)),
    "Krakatau 1883": ((1873, 1882), (1884, 1886), (1887, 1898)),
    "Santa María 1902": ((1892, 1901), (1903, 1905), (1906, 1911)),
    "Katmai 1912": ((1906, 1911), (1913, 1915), (1916, 1924)),
}
MIN_PAIRS = 30
INJECT = (0.005, 0.01, 0.02)


def contrasts(data: dict, *, before: tuple, after: tuple, placebo: tuple, shift: float) -> np.ndarray:
    """Per painter with paintings in all three windows: mean after minus the mean of mean before and mean placebo."""
    g: dict[str, tuple[list[float], list[float], list[float]]] = {}
    for y, c, r in data.values():
        b, a, p = g.setdefault(c, ([], [], []))
        if before[0] <= y <= before[1]:
            b.append(r["lrg"])
        if after[0] <= y <= after[1]:
            a.append(r["lrg"] + shift)
        if placebo[0] <= y <= placebo[1]:
            p.append(r["lrg"])
    return np.array([np.mean(a) - (np.mean(b) + np.mean(p)) / 2 for b, a, p in g.values() if a and b and p])


def main() -> None:
    """Print the pooled painter-eruption sky-colour effect and its sign-flip p."""
    data = load()
    print(f"paintings with a sky and one named painter: {len(data)}")
    pooled = []
    for name, (b, a, p) in EVENTS.items():
        d = contrasts(data=data, before=b, after=a, placebo=p, shift=0)
        pooled.append(d)
        mean = f"{d.mean():+.4f}" if len(d) else "n/a"
        print(f"{name}: painters {len(d)}, contrast {mean}")
    d = np.concatenate(pooled)
    if len(d) < MIN_PAIRS:
        print(f"pooled: KILL ({len(d)} painter-eruption pairs, under {MIN_PAIRS})")
        return
    p = flip_p(d=d, sign=1)
    print(f"pooled: {len(d)} pairs, contrast {d.mean():+.4f}, p {p:.4f} -> {'PASS' if p < ALPHA else 'FAIL'}")
    for x in INJECT:
        di = np.concatenate(
            [contrasts(data=data, before=b, after=a, placebo=q, shift=x) for b, a, q in EVENTS.values()]
        )
        print(f"  injected +{x}: p {flip_p(d=di, sign=1):.4f}")
    print(f"seed {SEED}")


if __name__ == "__main__":
    main()
