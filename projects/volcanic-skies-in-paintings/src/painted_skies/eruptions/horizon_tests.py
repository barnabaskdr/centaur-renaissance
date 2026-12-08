"""Apply the frozen horizon-band rule in docs/horizon-band.md to horizon_band.py's rows: agreement with Zerefos et al.'s
R/G, the pooled six-eruption test and the eVolv2k dose-response, Commons and Tate together and Tate alone.
Arguments: none   (from the probe folder; reads out/horizon-commons.jsonl, out/horizon-tate.jsonl)"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from painted_skies.eruptions.pooled_eruptions import EVENTS, MIN_PAIRS, contrasts
from painted_skies.eruptions.sulfur_dose_response import (
    BOOT,
    LAST,
    MAX_SHIFT,
    MIN_PAINTERS,
    MIN_SHIFT,
    TAMBORA,
    dose,
    eruptions,
    residualise,
    slope,
)
from painted_skies.eruptions.within_painter import ANON, SEED, flip_p
from painted_skies.eruptions.zerefos_agreement import MIN_N, PERMS
from painted_skies.measure.horizon_band import MATCH, OUT, TATE_CSV

ALPHA = 0.025  # 0.05 split over the two eruption tests (pooled, dose-response on both sources)
Row = tuple[int, str, float]  # year, painter, horizon log R/G


def rows(source: str) -> dict[str, dict]:
    """Return horizon_band.py's measured rows for SOURCE by painting id."""
    out = [json.loads(r) for r in (OUT / f"horizon-{source}.jsonl").read_text().splitlines()]
    return {r["q"]: r for r in out if "hlrg" in r}


def commons() -> dict[str, Row]:
    """Map each Commons painting with one named creator to (year, painter, horizon log R/G)."""
    year = {
        r["p"].rsplit("/", 1)[1]: int(r["y"])
        for f in Path("dl/data").glob("landscapes-*.csv")
        for r in csv.DictReader(f.open())
    }
    by: dict[str, list[str]] = {}
    with Path("dl/data/creators.csv").open() as fh:
        for r in csv.DictReader(fh):
            by.setdefault(r["q"], []).append(r["creator"])
    return {
        q: (year[q], "wd:" + by[q][0], r["hlrg"])
        for q, r in rows("commons").items()
        if len(by.get(q, [])) == 1 and by[q][0] not in ANON
    }


def tate() -> dict[str, Row]:
    """Map each measured Tate work with a year to (year, painter, horizon log R/G)."""
    with TATE_CSV.open(encoding="utf-8-sig") as fh:
        meta = {r["accession_number"]: r for r in csv.DictReader(fh)}
    got = rows("tate")
    return {
        a: (int(meta[a]["year"]), "tate:" + meta[a]["artistId"], r["hlrg"])
        for a, r in got.items()
        if meta[a]["year"].isdigit()
    }


def agreement() -> None:
    """Print Spearman's rho of horizon log R/G with Zerefos's log R/G on the matched Tate works."""
    got = rows("tate")
    pairs = [(got[r["acc"]]["hlrg"], np.log(float(r["rg"]))) for r in csv.DictReader(MATCH.open()) if r["acc"] in got]
    if len(pairs) < MIN_N:
        print(f"agreement: VOID ({len(pairs)} matched works with a sky, under {MIN_N})")
        return
    x, y = np.array(pairs).T
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(SEED)
    p = float((np.array([spearmanr(x, rng.permutation(y)).statistic for _ in range(PERMS)]) >= rho).mean())
    print(f"agreement: {len(x)} works, rho {rho:+.3f}, p {p:.4f} -> {'AGREES' if rho > 0 and p < 0.05 else 'NO'}")


def pooled(data: dict[str, Row]) -> None:
    """Print the six-eruption painter contrast on horizon log R/G and its sign-flip p."""
    as_rows = {q: (y, c, {"lrg": v}) for q, (y, c, v) in data.items()}
    d = np.concatenate([contrasts(data=as_rows, before=b, after=a, placebo=p, shift=0) for b, a, p in EVENTS.values()])
    if len(d) < MIN_PAIRS:
        print(f"pooled: VOID ({len(d)} pairs, under {MIN_PAIRS})")
        return
    p = flip_p(d=d, sign=1)
    print(f"pooled: {len(d)} pairs, contrast {d.mean():+.4f}, p {p:.4f} -> {'PASS' if p < ALPHA else 'FAIL'}")


def dose_response(data: dict[str, Row], *, name: str) -> None:
    """Print the within-painter eVolv2k dose-response slope on horizon log R/G, its shift p and interval."""
    events = eruptions()
    rs = [v for v in data.values() if v[0] <= LAST]
    painters: dict[str, list[int]] = {}
    for i, (_, c, _) in enumerate(rs):
        painters.setdefault(c, []).append(i)
    years = np.array([y for y, _, _ in rs], dtype=float)
    v = np.array([x for _, _, x in rs])
    d0 = dose(years=years, events=events, shift=0)
    groups = [np.array(ix) for ix in painters.values() if len({years[i] for i in ix}) >= 3]
    both = sum(1 for g in groups if (d0[g] > 0).any() and (d0[g] == 0).any())
    if both < MIN_PAINTERS:
        print(f"{name}: VOID ({both} painters at and away from a dose, under {MIN_PAINTERS})")
        return
    r = residualise(groups=groups, years=years, v=v)
    b = slope(groups=groups, years=years, d=d0, rlrg=r)
    shifts = [k for k in range(-MAX_SHIFT, MAX_SHIFT + 1) if abs(k) >= MIN_SHIFT]
    null = np.array(
        [slope(groups=groups, years=years, d=dose(years=years, events=events, shift=k), rlrg=r) for k in shifts]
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
        f"{name}: {len(groups)} painters ({both} at and away from a dose), slope {b * 10:+.4f} per 10 Tg S "
        f"({100 - 100 * ALPHA:.1f}% {lo * 10:+.4f} to {hi * 10:+.4f}), at Tambora {b * TAMBORA:+.4f}, p {p:.4f} -> {call}"
    )


def main() -> None:
    """Print every frozen horizon-band test in docs/horizon-band.md."""
    c, t = commons(), tate()
    print(f"horizon rows: Commons {len(c)}, Tate {len(t)}")
    agreement()
    pooled(data=c | t)
    dose_response(data=c | t, name="dose-response, Commons and Tate")
    dose_response(data=t, name="dose-response, Tate alone")
    print(f"seed {SEED}")


if __name__ == "__main__":
    main()
