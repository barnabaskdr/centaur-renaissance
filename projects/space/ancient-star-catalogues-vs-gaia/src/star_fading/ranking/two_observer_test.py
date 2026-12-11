"""Test whether θ Eridani's over-bright magnitude in both Ptolemy and al-Sufi exceeds what al-Sufi's copying and
the catalogues' shared errors produce, in Protte and Hoffmann's edition; rules frozen in probe.md."""

import numpy as np
from scipy.stats import kurtosis, multivariate_normal

from star_fading.ranking.catalogue_outliers import THETA_ERI, table
from star_fading.ranking.sufi_revision import interval

OVER_BRIGHT = -1.0
DRAWS = 1_000_000
LINES = (0.01, 0.05)


def rows(*, name: str, col: str) -> dict[str, tuple[int, float, float]]:
    """Return magnitude, Hipparcos magnitude and B−V per Hipparcos number, dropping stars listed more than once."""
    keep = [r for r in table(f"protte/{name}") if r["HIP"] and r[col] in list("123456") and r["mHIP"] and r["B-V"]]
    seen = [r["HIP"] for r in keep]
    return {r["HIP"]: (int(r[col]), float(r["mHIP"]), float(r["B-V"])) for r in keep if seen.count(r["HIP"]) == 1}


def residuals(*, cat: dict[str, tuple[int, float, float]], stars: list[str]) -> np.ndarray:
    """Return a catalogue's residuals in magnitudes from a linear fit on Hipparcos magnitude and B−V."""
    y = np.array([cat[h][0] for h in stars], dtype=float)
    design = np.column_stack([np.ones(len(stars)), [cat[h][1] for h in stars], [cat[h][2] for h in stars]])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ coef


def t_tail(*, rho: float, df: float, corner: np.ndarray, rng: np.random.Generator) -> float:
    """Return the Monte Carlo chance one unit-variance bivariate-t pair falls at or below a corner in both axes."""
    z = rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], size=DRAWS)
    t = z / np.sqrt(rng.chisquare(df, size=(DRAWS, 1)) / df) * np.sqrt((df - 2) / df)
    return float(np.mean((t[:, 0] <= corner[0]) & (t[:, 1] <= corner[1])))


def main() -> None:
    """Print al-Sufi's keep share on Ptolemy's over-bright stars and θ Eridani's joint tail chance."""
    ptolemy, sufi = rows(name="ptolemy", col="mP"), rows(name="sufi", col="mS")
    stars = sorted(set(ptolemy) & set(sufi))
    rp, rs = residuals(cat=ptolemy, stars=stars), residuals(cat=sufi, stars=stars)
    theta = stars.index(THETA_ERI)
    rest = np.arange(len(stars)) != theta
    over = [k for k in np.flatnonzero(rest) if rp[k] <= OVER_BRIGHT]
    kept = [k for k in over if sufi[stars[k]][0] <= ptolemy[stars[k]][0]]
    low, high = interval(k=len(kept), n=len(over))
    print(f"shared stars {len(stars)}; theta Eri residuals Ptolemy {rp[theta]:+.2f}, al-Sufi {rs[theta]:+.2f} mag")
    print(f"over-bright (Ptolemy residual <= {OVER_BRIGHT}): {len(over)}; al-Sufi kept {len(kept)}")
    print(f"keep share {len(kept) / len(over):.2f}, 95% CI {low:.2f}-{high:.2f}")
    zp, zs = rp / rp[rest].std(), rs / rs[rest].std()
    rho = float(np.corrcoef(zp[rest], zs[rest])[0, 1])
    excess = float(kurtosis(np.concatenate([zp[rest], zs[rest]])))
    df = 6 / excess + 4 if excess > 0 else np.inf
    corner = np.array([zp[theta], zs[theta]])
    n = int(rest.sum())
    print(
        f"theta Eri z: Ptolemy {corner[0]:+.2f}, al-Sufi {corner[1]:+.2f}; rho {rho:.3f}; excess kurtosis {excess:.2f}"
    )
    beyond = int(np.sum((zp[rest] <= corner[0]) & (zs[rest] <= corner[1])))
    print(f"other stars at or beyond theta Eri in both: {beyond}")
    p_normal = float(multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf(corner))
    p_t = t_tail(rho=rho, df=df, corner=corner, rng=np.random.default_rng(seed=0)) if np.isfinite(df) else p_normal
    for label, p1 in (("normal", p_normal), (f"t (df {df:.1f})", p_t)):
        print(f"{label}: per star {p1:.2e}; any of {n} stars {1 - (1 - p1) ** n:.4f}")
    p_any = 1 - (1 - max(p_normal, p_t)) ** n
    verdict = "pass" if p_any < LINES[0] else "fail" if p_any >= LINES[1] else "inconclusive"
    print(f"verdict on the larger chance {p_any:.4f}: {verdict}")


if __name__ == "__main__":
    main()
