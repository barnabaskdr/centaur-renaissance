"""Apply the frozen eVolv2k dose-response rule in docs/evolv2k-dose-response.md: within each painter, detrended sky
log R/G regressed on the summed eVolv2k v4 sulfur injection of eruptions one to three years before, against circular
shifts of the eruption years and a painter bootstrap.
Arguments: none   (from the probe folder; reads dl/evolv2k/evolv2k_v4.tab and within_painter.load's inputs)"""

from pathlib import Path

import numpy as np

from painted_skies.eruptions.within_painter import ALPHA, SEED, load

EVOLV = Path("dl/evolv2k/evolv2k_v4.tab")  # PANGAEA doi:10.1594/PANGAEA.971968, tab-separated, header ends at "*/"
FIRST, LAST = 1700, 1900  # eruptions kept and the circle the null shifts them round; eVolv2k ends in 1900
LAG = (1, 3)  # years after an eruption that carry its dose, as the pooled test's after window
MIN_SHIFT, MAX_SHIFT = 4, 60
MIN_PAINTERS, BOOT = 50, 2000
TAMBORA = 28.08  # Tg S, eVolv2k v4's 1815 row, which scales the injected effects
INJECT = (0.02, 0.05)  # log R/G added at Tambora's dose, scaled linearly, reported as reach only


def eruptions() -> list[tuple[int, float]]:
    """Return (year, VSSI in Tg S) for each eVolv2k v4 eruption from FIRST to LAST."""
    lines = EVOLV.read_text().split("*/\n", 1)[1].splitlines()[1:]
    out = []
    for line in lines:
        f = line.split("\t")
        if FIRST <= int(f[0]) <= LAST:
            out.append((int(f[0]), float(f[7])))
    return out


def dose(*, years: np.ndarray, events: list[tuple[int, float]], shift: int) -> np.ndarray:
    """Summed VSSI of eruptions LAG years before each year, eruption years shifted round the FIRST..LAST circle."""
    span = LAST - FIRST + 1
    d = np.zeros(len(years))
    for y, s in events:
        e = FIRST + (y - FIRST + shift) % span
        d += s * ((years >= e + LAG[0]) & (years <= e + LAG[1]))
    return d


def residualise(*, groups: list[np.ndarray], years: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return v minus each painter's own straight line in year."""
    r = np.zeros_like(v)  # painters outside the groups add nothing to the slope
    for idx in groups:
        x = np.column_stack([np.ones(len(idx)), years[idx] - years[idx].mean()])
        r[idx] = v[idx] - x @ np.linalg.lstsq(x, v[idx], rcond=None)[0]
    return r


def slope(*, groups: list[np.ndarray], years: np.ndarray, d: np.ndarray, rlrg: np.ndarray) -> float:
    """Return the within-painter, detrended slope of sky log R/G on dose."""
    rd = residualise(groups=groups, years=years, v=d)
    return float(rd @ rlrg / (rd @ rd))


def main() -> None:
    """Print the dose-response slope, its shift p and bootstrap interval, and the injected reach."""
    events = eruptions()
    rows = [(y, c, r["lrg"]) for y, c, r in load().values() if y <= LAST]
    painters: dict[str, list[int]] = {}
    for i, (_, c, _) in enumerate(rows):
        painters.setdefault(c, []).append(i)
    years = np.array([y for y, _, _ in rows], dtype=float)
    lrg = np.array([v for _, _, v in rows])
    d0 = dose(years=years, events=events, shift=0)
    groups = [np.array(ix) for ix in painters.values() if len({years[i] for i in ix}) >= 3]
    both = sum(1 for g in groups if (d0[g] > 0).any() and (d0[g] == 0).any())
    print(f"eVolv2k eruptions {FIRST}-{LAST}: {len(events)}; paintings to {LAST}: {len(rows)}")
    print(f"painters with three or more distinct years: {len(groups)}; with paintings at and away from a dose: {both}")
    if both < MIN_PAINTERS:
        print(f"VOID: {both} painters under {MIN_PAINTERS}")
        return
    keep = np.concatenate(groups)
    rlrg = residualise(groups=groups, years=years, v=lrg)
    b = slope(groups=groups, years=years, d=d0, rlrg=rlrg)
    shifts = [k for k in range(-MAX_SHIFT, MAX_SHIFT + 1) if abs(k) >= MIN_SHIFT]
    null = np.array(
        [slope(groups=groups, years=years, d=dose(years=years, events=events, shift=k), rlrg=rlrg) for k in shifts]
    )
    p = (1 + (null >= b).sum()) / (1 + len(null))
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(BOOT):
        pick = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        ix = np.concatenate(pick)
        sub = [np.arange(len(g)) + o for g, o in zip(pick, np.cumsum([0] + [len(g) for g in pick[:-1]]), strict=True)]
        rd = residualise(groups=sub, years=years[ix], v=d0[ix])
        boot.append(float(rd @ rlrg[ix] / (rd @ rd)))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"paintings in the fit: {len(keep)}; dosed: {(d0[keep] > 0).sum()}")
    print(
        f"slope {b * 10:+.4f} log R/G per 10 Tg S (95% {lo * 10:+.4f} to {hi * 10:+.4f}); at Tambora {b * TAMBORA:+.4f}"
    )
    print(f"circular-shift p {p:.4f} over {len(null)} shifts")
    verdict = "PASS" if b > 0 and p < ALPHA and lo > 0 else "FAIL"
    print(f"-> {verdict}")
    for x in INJECT:
        ri = residualise(groups=groups, years=years, v=lrg + x * d0 / TAMBORA)
        bi = slope(groups=groups, years=years, d=d0, rlrg=ri)
        ni = np.array(
            [slope(groups=groups, years=years, d=dose(years=years, events=events, shift=k), rlrg=ri) for k in shifts]
        )
        print(f"  injected +{x} at Tambora: slope {bi * 10:+.4f}, shift p {(1 + (ni >= bi).sum()) / (1 + len(ni)):.4f}")
    print(f"seed {SEED}")


if __name__ == "__main__":
    main()
