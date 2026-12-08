"""Song et al. 2026's trailing-window test and its forward-window placebo on European documentary precipitation and
drought indices against the Old World Drought Atlas, frozen in probe.md before any index value is read.
Per region: gain = max Kendall tau over re-standardising windows minus the whole-period tau; pooled D = mean trailing
minus forward gain, with a joint calendar-year block bootstrap. Arguments: DL_DIR"""

import sys
from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

WINDOWS = np.arange(6, 101, 2)
LAST = 1799  # pre-instrumental years only: compilers calibrated later indices against instruments
MIN_YEARS = 100
BOX = 1.0  # half-width in degrees of the OWDA cell box around each series' DOCU-CLIM coordinates
BLOCK, BOOT, SEED = 10, 2000, 20261207
OPT_LO, OPT_HI = 14, 40


@dataclass(frozen=True, slots=True)
class Region:
    name: str
    ids: tuple[str, ...]
    sign: int  # +1 where a high index is wet, -1 for the rogation drought indices


REGIONS = (
    Region(name="Switzerland JJA", ids=("000757", "000758", "000759"), sign=1),
    Region(name="Czech Lands annual", ids=("000404",), sign=1),
    Region(name="Ebro Valley", ids=("000401",), sign=-1),
    Region(name="NE Spain Mediterranean", ids=("000402",), sign=-1),
    Region(name="NE Spain Mountain", ids=("000403",), sign=-1),
    Region(name="Burgundian Low Countries summer", ids=("000121",), sign=1),
)


def documentary(*, dl: Path, region: Region) -> tuple[pd.Series, float, float]:
    """The region's index by year (the mean of its months where every month exists), with its coordinates."""
    vals: dict[int, list[float]] = {}
    lon = lat = 0.0
    for sid in region.ids:
        path = next(dl.glob(f"DOCU_CLIM_{sid}_V1.0_*.txt"))
        for r in path.read_text(encoding="latin-1").splitlines()[1:]:
            f = r.split()
            lon, lat = float(f[5]), float(f[6])
            vals.setdefault(int(f[8]), []).append(float(f[16]))
    s = pd.Series({y: region.sign * float(np.mean(v)) for y, v in vals.items() if len(v) == len(region.ids)})
    return s.sort_index(), lon, lat


def owda_box(*, ds: netCDF4.Dataset, lon: float, lat: float) -> pd.Series:
    """Mean JJA scPDSI over OWDA cells within BOX degrees of a point, by year."""
    la, lo = np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:])
    i, j = np.flatnonzero(np.abs(la - lat) <= BOX), np.flatnonzero(np.abs(lo - lon) <= BOX)
    # OWDA stores pdsi as (lon, lat, time); netCDF4 indexes each axis orthogonally.
    pdsi = np.ma.filled(ds["pdsi"][j, i, :].astype(float), np.nan)
    years = np.asarray(ds["time"][:]).astype(int)
    return pd.Series(np.nanmean(pdsi.reshape(-1, len(years)), axis=0), index=years).dropna()


# Song's calc_std_deviation under rolling(w, min_periods=m, closed="both"); forward runs it on the reversed series.
def _restandardise(*, x: np.ndarray, w: int, m: int, forward: bool) -> np.ndarray:
    s = pd.Series(x[::-1] if forward else x)
    roll = s.rolling(window=w, min_periods=m, closed="both")
    sd = roll.std(ddof=1)
    z = ((s - roll.mean()) / sd).where(sd != 0, 0.0).to_numpy()
    return z[::-1] if forward else z


def _curve(*, n: np.ndarray, m: int, forward: bool) -> np.ndarray:
    blank = np.full(len(n), np.nan)
    return np.stack([_restandardise(x=n, w=int(w), m=m, forward=forward) if w > m + 2 else blank for w in WINDOWS])


def _taus(*, h: np.ndarray, filt: np.ndarray, idx: np.ndarray) -> np.ndarray:
    hh = h[idx]
    out = np.full(len(filt), np.nan)
    for i, f in enumerate(filt):
        ff = f[idx]
        ok = ~np.isnan(ff)
        if ok.any():
            out[i] = kendalltau(hh[ok], ff[ok]).statistic
    return out


@dataclass(frozen=True, slots=True)
class Prepared:
    name: str
    years: np.ndarray  # every OWDA year, the axis h, n and filt share
    h: np.ndarray
    n: np.ndarray
    have: np.ndarray
    filt: dict[str, np.ndarray]


def _gains(*, p: Prepared, idx: np.ndarray) -> dict[str, float]:
    t0 = kendalltau(p.h[idx], p.n[idx]).statistic
    return {d: float(np.nanmax(_taus(h=p.h, filt=f, idx=idx)) - t0) for d, f in p.filt.items()}


def main() -> None:
    """Print each region's curves and gains, then the pooled difference, its interval and the verdict."""
    dl = Path(sys.argv[1])
    ds = netCDF4.Dataset(dl / "owda.nc")
    eligible: list[Prepared] = []
    for region in REGIONS:
        doc, lon, lat = documentary(dl=dl, region=region)
        bench = owda_box(ds=ds, lon=lon, lat=lat)
        years = bench.index.to_numpy()
        n = bench.to_numpy()
        h = doc.reindex(years).to_numpy()
        have = np.flatnonzero(~np.isnan(h) & (years <= LAST))
        if len(have) < MIN_YEARS:
            print(f"{region.name}: {len(have)} years to {LAST}, below {MIN_YEARS}; excluded")
            continue
        m = max(int(np.log2(len(have))), 2)
        tau0 = kendalltau(h[have], n[have]).statistic
        print(f"{region.name}: {len(have)} years {years[have].min()}-{years[have].max()}, m {m}, tau0 {tau0:+.3f}")
        if tau0 <= 0:
            print("  excluded: the benchmark does not track the index")
            continue
        filt = {d: _curve(n=n, m=m, forward=d == "forward") for d in ("trailing", "forward")}
        for d, f in filt.items():
            t = _taus(h=h, filt=f, idx=have)
            k = int(np.nanargmax(t))
            song = "yes" if OPT_LO <= WINDOWS[k] <= OPT_HI and t[k] > tau0 else "no"
            print(f"  {d}: max tau {t[k]:.3f} at w {WINDOWS[k]}, gain {t[k] - tau0:+.3f}; Song pattern {song}")
            print("    tau(w): " + " ".join(f"{w}:{v:.3f}" for w, v in zip(WINDOWS, t, strict=True)))
        eligible.append(Prepared(name=region.name, years=years, h=h, n=n, have=have, filt=filt))
    if not eligible:
        print("verdict: VOID (no eligible region)")
        return
    obs = [_gains(p=p, idx=p.have) for p in eligible]
    d_obs = float(np.mean([g["trailing"] - g["forward"] for g in obs]))
    fwd = float(np.mean([g["forward"] for g in obs]))
    span = np.arange(min(int(p.years[p.have].min()) for p in eligible), LAST + 1)
    pos = [{int(y): i for i, y in enumerate(p.years)} for p in eligible]
    ok = [set(p.years[p.have].tolist()) for p in eligible]
    rng = np.random.default_rng(SEED)
    nblk = -(-len(span) // BLOCK)
    boot = np.empty(BOOT)
    for b in range(BOOT):
        drawn = np.concatenate([span[s : s + BLOCK] for s in rng.integers(0, len(span) - BLOCK + 1, size=nblk)])
        ds_ = []
        for p, ps, have in zip(eligible, pos, ok, strict=True):
            idx = np.array([ps[int(y)] for y in drawn if int(y) in have])
            g = _gains(p=p, idx=idx)
            ds_.append(g["trailing"] - g["forward"])
        boot[b] = np.mean(ds_)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(
        f"pooled over {len(eligible)} regions: D {d_obs:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}), forward gain {fwd:+.3f}"
    )
    if lo > 0:
        verdict = "MEMORY-SPECIFIC (trailing gain exceeds forward)"
    elif fwd > 0:
        verdict = "NOT MEMORY-SPECIFIC (forward windows gain as much)"
    else:
        verdict = "INCONCLUSIVE"
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()
