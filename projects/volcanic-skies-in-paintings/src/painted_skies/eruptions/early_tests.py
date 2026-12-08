"""Apply the frozen early-paintings rule in docs/early-paintings.md to the 1550-1772 Commons horizon rows: the pooled
five-eruption painter contrast, the within-painter eVolv2k dose-response and the annual correlation, each at 0.05/3.
Arguments: none   (from the probe folder; reads out/horizon-commons.jsonl, dl/data/, dl/evolv2k/evolv2k_v4.tab)"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from painted_skies.eruptions.horizon_tests import Row, commons, rows
from painted_skies.eruptions.sulfur_dose_response import BOOT, EVOLV, LAG, MAX_SHIFT, MIN_SHIFT, residualise, slope
from painted_skies.eruptions.within_painter import SEED, flip_p

FIRST, LAST = 1550, 1772
EVENTS = (1585, 1595, 1600, 1640, 1695)  # eVolv2k v4 eruptions of FIRST-LAST at or over 8 Tg S
BEFORE, AFTER, PLACEBO = (-10, -1), (1, 3), (4, 15)  # years relative to the eruption
MIN_PAIRS, MIN_PAINTERS, MIN_YEARS, PER_YEAR = 30, 50, 50, 5
ALPHA = 0.05 / 3
INJECT = (0.02, 0.05)


def eruptions() -> list[tuple[int, float]]:
    """Return (year, VSSI in Tg S) for each eVolv2k v4 eruption from FIRST to LAST."""
    lines = EVOLV.read_text().split("*/\n", 1)[1].splitlines()[1:]
    return [(int(f[0]), float(f[7])) for f in (x.split("\t") for x in lines) if FIRST <= int(f[0]) <= LAST]


def dose(*, years: np.ndarray, events: list[tuple[int, float]], shift: int) -> np.ndarray:
    """Summed VSSI of eruptions LAG years before each year, eruption years shifted round the FIRST..LAST circle."""
    d = np.zeros(len(years))
    for y, s in events:
        e = FIRST + (y - FIRST + shift) % (LAST - FIRST + 1)
        d += s * ((years >= e + LAG[0]) & (years <= e + LAG[1]))
    return d


def pooled(data: dict[str, Row], *, add: float) -> None:
    """Print the five-eruption painter contrast on horizon log R/G and its sign-flip p."""
    masked = {e + k for e in EVENTS for k in range(AFTER[0], AFTER[1] + 1)}
    d = []
    for e in EVENTS:
        g: dict[str, tuple[list[float], list[float], list[float]]] = defaultdict(lambda: ([], [], []))
        for y, c, v in data.values():
            k = y - e
            if AFTER[0] <= k <= AFTER[1]:
                g[c][1].append(v + add)
            elif y not in masked and BEFORE[0] <= k <= BEFORE[1]:
                g[c][0].append(v)
            elif y not in masked and PLACEBO[0] <= k <= PLACEBO[1]:
                g[c][2].append(v)
        d += [np.mean(a) - (np.mean(b) + np.mean(p)) / 2 for b, a, p in g.values() if a and b and p]
    tag = f"  injected +{add}: " if add else "pooled: "
    if len(d) < MIN_PAIRS:
        print(f"{tag}VOID ({len(d)} pairs, under {MIN_PAIRS})")
        return
    p = flip_p(d=np.array(d), sign=1)
    print(f"{tag}{len(d)} pairs, contrast {np.mean(d):+.4f}, p {p:.4f} -> {'PASS' if p < ALPHA else 'FAIL'}")


def shifts() -> list[int]:
    """Return the circular shifts of the null."""
    return [k for k in range(-MAX_SHIFT, MAX_SHIFT + 1) if abs(k) >= MIN_SHIFT]


def dose_response(data: dict[str, Row], *, add: float) -> None:
    """Print the within-painter dose slope on horizon log R/G, its shift p and bootstrap interval."""
    events = eruptions()
    rs = list(data.values())
    painters: dict[str, list[int]] = defaultdict(list)
    for i, (_, c, _) in enumerate(rs):
        painters[c].append(i)
    years = np.array([y for y, _, _ in rs], dtype=float)
    d0 = dose(years=years, events=events, shift=0)
    v = np.array([x for _, _, x in rs]) + add * d0 / max(s for _, s in events)
    groups = [np.array(ix) for ix in painters.values() if len({years[i] for i in ix}) >= 3]
    both = sum(1 for g in groups if (d0[g] > 0).any() and (d0[g] == 0).any())
    tag = f"  injected +{add} at the largest dose: " if add else "dose-response: "
    if both < MIN_PAINTERS:
        print(f"{tag}VOID ({both} painters at and away from a dose, under {MIN_PAINTERS})")
        return
    r = residualise(groups=groups, years=years, v=v)
    b = slope(groups=groups, years=years, d=d0, rlrg=r)
    null = np.array(
        [slope(groups=groups, years=years, d=dose(years=years, events=events, shift=k), rlrg=r) for k in shifts()]
    )
    p = (1 + (null >= b).sum()) / (1 + len(null))
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(BOOT):
        pick = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        ix = np.concatenate(pick)
        sub = [np.arange(len(g)) + o for g, o in zip(pick, np.cumsum([0] + [len(g) for g in pick[:-1]]), strict=True)]
        rd = residualise(groups=sub, years=years[ix], v=d0[ix])
        boot.append(float(rd @ r[ix] / (rd @ rd)))
    lo, hi = np.percentile(boot, [100 * ALPHA / 2, 100 - 100 * ALPHA / 2])
    call = "PASS" if b > 0 and p < ALPHA and lo > 0 else "FAIL"
    print(
        f"{tag}{len(groups)} painters ({both} at and away from a dose), slope {b * 10:+.4f} per 10 Tg S "
        f"({lo * 10:+.4f} to {hi * 10:+.4f}), p {p:.4f} -> {call}"
    )


def annual(year: dict[str, int], *, add: float) -> None:
    """Print Spearman's rho of annual mean horizon log R/G with annual dose, against circular shifts."""
    events = eruptions()
    by: dict[int, list[float]] = defaultdict(list)
    for q, r in rows("commons").items():
        if q in year:
            by[year[q]].append(r["hlrg"])
    ys = np.array(sorted(y for y, v in by.items() if len(v) >= PER_YEAR), dtype=float)
    d0 = dose(years=ys, events=events, shift=0)
    m = np.array([np.mean(by[int(y)]) for y in ys]) + add * d0 / max(s for _, s in events)
    tag = f"  injected +{add} at the largest dose: " if add else "annual: "
    if len(ys) < MIN_YEARS:
        print(f"{tag}VOID ({len(ys)} years with {PER_YEAR} or more paintings, under {MIN_YEARS})")
        return
    rho = float(spearmanr(m, d0).statistic)
    null = np.array([spearmanr(m, dose(years=ys, events=events, shift=k)).statistic for k in shifts()])
    p = (1 + (null >= rho).sum()) / (1 + len(null))
    print(f"{tag}{len(ys)} years, rho {rho:+.3f}, p {p:.4f} -> {'PASS' if rho > 0 and p < ALPHA else 'FAIL'}")


def main() -> None:
    """Print every frozen early-paintings test in docs/early-paintings.md."""
    data = {q: r for q, r in commons().items() if FIRST <= r[0] <= LAST}
    every = {
        r["p"].rsplit("/", 1)[1]: int(r["y"])
        for f in Path("dl/data").glob("landscapes-*.csv")
        for r in csv.DictReader(f.open())
    }
    year = {q: every[q] for q in rows("commons") if q in every and FIRST <= every[q] <= LAST}
    print(f"horizon rows 1550-1772 with one named painter: {len(data)}; any creator: {len(year)}")
    for add in (0.0, *INJECT):
        pooled(data=data, add=add)
    for add in (0.0, *INJECT):
        dose_response(data=data, add=add)
    for add in (0.0, *INJECT):
        annual(year=year, add=add)
    print(f"alpha {ALPHA:.4f}, seed {SEED}")


if __name__ == "__main__":
    main()
