"""Forward-window placebo and memory-free benchmark for Song et al. 2026's trailing-window optimum, frozen in probe.md
before any value of their series is read. Test A re-standardises their tree-ring index over trailing and forward
windows and compares the gains; test B asks how often persistent non-shared noise alone gives a 14-40 year optimum.
Arguments: DL_DIR"""

import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

WINDOWS = np.arange(6, 101, 2)  # Song's grid (2..98 by 2) from the first window their n_diff_w rule allows, to 100
TAU0_SONG, TAU0_TOL = 0.19, 0.05  # reproduction check on their whole-period Kendall tau
BLOCK, BOOT, SEED = 10, 2000, 20261207
OPT_LO, OPT_HI = 14, 40  # the optimum band their abstract reports (20-40) widened to their whole-series peak near 18
SIM_RUNS, SIM_PILOT = 500, 200
PHI_L = (0.9, 0.95, 0.98)
VAR_L = (0.25, 0.5, 1.0)
CLASSES = 5
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def load(*, dl: Path) -> pd.DataFrame:
    """Every year of the WDI sheet with its tree-ring mean and, where a site exists, the chroniclers' class."""
    with zipfile.ZipFile(dl / "song2026" / "supplementary_data_1.xlsx") as z:
        shared = [
            "".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)
        ]
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet2.xml"))
    rows = []
    for row in sheet.iter(f"{{{NS['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", NS):
            v = c.find("m:v", NS)
            if v is None:
                continue
            col = "".join(ch for ch in c.get("r", "") if ch.isalpha())
            cells[col] = shared[int(str(v.text))] if c.get("t") == "s" else v.text
        rows.append(cells)
    header = rows[0]
    frame = pd.DataFrame([{header[k]: r.get(k) for k in header} for r in rows[1:]])
    out = pd.DataFrame({"year": frame["year"].astype(float).astype(int)})
    out["n"] = pd.to_numeric(frame["nwdi_mean"])
    out["h"] = pd.to_numeric(frame["hwdi_class"])
    return out.set_index("year").sort_index()


# Song's calc_std_deviation under rolling(w, min_periods=m, closed="both"); forward runs it on the reversed series.
def _restandardise(*, x: np.ndarray, w: int, m: int, forward: bool) -> np.ndarray:
    s = pd.Series(x[::-1] if forward else x)
    roll = s.rolling(window=w, min_periods=m, closed="both")
    sd = roll.std(ddof=1)
    z = ((s - roll.mean()) / sd).where(sd != 0, 0.0).to_numpy()
    return z[::-1] if forward else z


# Song's compare_corr returns NaN for a window not above min_periods + n_diff_w (2).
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


def _test_a(*, df: pd.DataFrame) -> None:
    years = df.index.to_numpy()
    n, h = df["n"].to_numpy(), df["h"].to_numpy()
    have = np.flatnonzero(~np.isnan(h) & ~np.isnan(n))
    m = max(int(np.log2(len(have))), 2)
    tau0 = kendalltau(h[have], n[have]).statistic
    print(f"sample: {len(have)} years with a class, {years[have].min()}-{years[have].max()}; min_periods {m}")
    print(f"tau0 {tau0:.3f} (Song {TAU0_SONG})")
    if abs(tau0 - TAU0_SONG) > TAU0_TOL:
        print("verdict: VOID (reproduction check failed)")
        return
    filt = {d: _curve(n=n, m=m, forward=d == "forward") for d in ("trailing", "forward")}
    gain = {}
    for d, f in filt.items():
        t = _taus(h=h, filt=f, idx=have)
        k = int(np.nanargmax(t))
        gain[d] = t[k] - tau0
        print(f"{d}: max tau {t[k]:.3f} at w {WINDOWS[k]}, gain {gain[d]:+.3f} ({gain[d] / tau0:+.1%})")
        print("  tau(w): " + " ".join(f"{w}:{v:.3f}" for w, v in zip(WINDOWS, t, strict=True)))
    d_obs = gain["trailing"] - gain["forward"]
    rng = np.random.default_rng(SEED)
    nblk = -(-len(have) // BLOCK)
    boot = np.empty(BOOT)
    for b in range(BOOT):
        starts = rng.integers(0, len(have) - BLOCK + 1, size=nblk)
        idx = np.concatenate([have[s : s + BLOCK] for s in starts])[: len(have)]
        t0 = kendalltau(h[idx], n[idx]).statistic
        g = {d: np.nanmax(_taus(h=h, filt=f, idx=idx)) - t0 for d, f in filt.items()}
        boot[b] = g["trailing"] - g["forward"]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"D = trailing gain - forward gain {d_obs:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
    if lo > 0:
        verdict = "MEMORY-SPECIFIC (trailing gain exceeds forward)"
    elif gain["forward"] > 0:
        verdict = "NOT MEMORY-SPECIFIC (forward windows gain as much)"
    else:
        verdict = "INCONCLUSIVE"
    print(f"verdict A: {verdict}")


def _simulate(
    *, rng: np.random.Generator, size: int, mask: np.ndarray, phi: float, var_l: float, noise: float
) -> tuple[np.ndarray, np.ndarray]:
    s = rng.standard_normal(size)
    e = rng.standard_normal(size) * np.sqrt(var_l * (1 - phi**2))
    low = np.empty(size)
    low[0] = rng.standard_normal() * np.sqrt(var_l)
    for t in range(1, size):
        low[t] = phi * low[t - 1] + e[t]
    latent = s[mask] + noise * rng.standard_normal(mask.size)
    h = np.full(size, np.nan)
    h[mask] = np.searchsorted(np.quantile(latent, np.linspace(0, 1, CLASSES + 1)[1:-1]), latent)
    return h, s + low


def _test_b(*, df: pd.DataFrame) -> None:
    mask = np.flatnonzero(~np.isnan(df["h"].to_numpy()) & ~np.isnan(df["n"].to_numpy()))
    m = max(int(np.log2(len(mask))), 2)
    size = len(df)
    rng = np.random.default_rng(SEED + 1)
    print(f"B: {SIM_RUNS} runs per cell, {size} years, classes on the real {len(mask)}-year mask")
    best = 0.0
    for phi in PHI_L:
        for var_l in VAR_L:
            lo_n, hi_n = 0.0, 20.0
            for _ in range(14):  # bisect the class noise until the median tau0 is Song's
                mid = (lo_n + hi_n) / 2
                t0 = [
                    _tau0(hn=_simulate(rng=rng, size=size, mask=mask, phi=phi, var_l=var_l, noise=mid), mask=mask)
                    for _ in range(SIM_PILOT)
                ]
                lo_n, hi_n = (mid, hi_n) if np.median(t0) > TAU0_SONG else (lo_n, mid)
            noise = (lo_n + hi_n) / 2
            hits, gains, med0 = 0, [], []
            for _ in range(SIM_RUNS):
                h, n = _simulate(rng=rng, size=size, mask=mask, phi=phi, var_l=var_l, noise=noise)
                t0 = kendalltau(h[mask], n[mask]).statistic
                t = _taus(h=h, filt=_curve(n=n, m=m, forward=False), idx=mask)
                k = int(np.nanargmax(t))
                gains.append((t[k] - t0) / t0)
                med0.append(t0)
                hits += OPT_LO <= WINDOWS[k] <= OPT_HI and t[k] > t0
            frac = hits / SIM_RUNS
            best = max(best, frac)
            print(
                f"phi {phi} var {var_l}: noise {noise:.2f}, median tau0 {np.median(med0):.3f}, "
                f"optimum in {OPT_LO}-{OPT_HI} with gain {frac:.1%}, median gain {np.median(gains):+.1%}"
            )
    verdict = "PERSISTENCE CAN MIMIC" if best >= 0.5 else "PERSISTENCE DOES NOT MIMIC"
    print(f"verdict B: {verdict} (best cell {best:.1%})")


def _tau0(*, hn: tuple[np.ndarray, np.ndarray], mask: np.ndarray) -> float:
    return kendalltau(hn[0][mask], hn[1][mask]).statistic


def main() -> None:
    """Print test A's gains, their difference interval and verdict, then test B's grid and verdict."""
    df = load(dl=Path(sys.argv[1]))
    _test_a(df=df)
    _test_b(df=df)


if __name__ == "__main__":
    main()
