"""Run the frozen T11b test (probe.md "Cause battery"): GALEX NUV − G against same-colour stars, and BANYAN Σ.

GALEX GR6/7 sources mutually nearest a DR4 star within 3″; 50+ controls within 0.1 in BP−RP, cone widened to 2°. BANYAN
Σ runs from a pinned upstream commit on DR4 astrometry and RV. Args: CACHE_DIR GAIA_DIR BANYAN_DIR|- [SID]"""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy import units as u
from astropy.coordinates import SkyCoord
from astroquery.mast import Catalogs

SID = 6733428488637673984
MATCH_ARCSEC = 3.0
DCOLOUR = 0.1
MIN_CONTROLS = 50
COVER_DEG = 2 / 60  # a GALEX source in each quadrant this close shows the star lies inside a tile
RADII_DEG = (0.25, 0.5, 1.0, 2.0)
ACTIVE_PCT = 1.0
MEMBER_PROB = 0.9
COLS = [
    "source_id",
    "ra",
    "dec",
    "phot_g_mean_mag",
    "bp_rp",
    "pmra",
    "pmra_error",
    "pmdec",
    "pmdec_error",
    "parallax",
    "parallax_error",
    "radial_velocity",
    "radial_velocity_error",
]


def _gaia(gaia_dir: Path) -> pd.DataFrame:
    return pd.concat(pq.read_table(p, columns=COLS).to_pandas() for p in sorted(gaia_dir.glob("GaiaSource_*.parquet")))


def _galex(cache: Path, *, ra: float, dec: float, radius: float) -> pd.DataFrame:
    f = cache / f"galex_{ra:.5f}_{dec:.5f}_{radius}.csv"
    if not f.exists():
        t = Catalogs.query_region(SkyCoord(ra, dec, unit="deg"), radius=radius * u.deg, catalog="Galex")
        t[["ra", "dec", "nuv_mag"]].to_pandas().to_csv(f, index=False)
    return pd.read_csv(f).dropna()


def _match(cache: Path, *, gaia: pd.DataFrame, star: pd.Series, radius: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    galex = _galex(cache, ra=float(star.ra), dec=float(star.dec), radius=radius)
    g = gaia[np.hypot((gaia.ra - star.ra) * math.cos(math.radians(star.dec)), gaia.dec - star.dec) < radius]
    g = g.dropna(subset=["bp_rp"])
    gc, xc = SkyCoord(g.ra.values, g.dec.values, unit="deg"), SkyCoord(galex.ra.values, galex.dec.values, unit="deg")
    idx, sep, _ = gc.match_to_catalog_sky(xc)
    back, _, _ = xc.match_to_catalog_sky(gc)
    mutual = back[idx] == np.arange(len(g))
    return galex, g.assign(nuv=galex.nuv_mag.values[idx])[(sep.arcsec < MATCH_ARCSEC) & mutual]


def _nuv(cache: Path, *, gaia: pd.DataFrame, star: pd.Series) -> None:
    i = 0
    while True:
        radius = RADII_DEG[i]
        galex, m = _match(cache, gaia=gaia, star=star, radius=radius)
        ctrl = m[(m.source_id != star.source_id) & ((m.bp_rp - star.bp_rp).abs() < DCOLOUR)]
        if len(ctrl) >= MIN_CONTROLS or i == len(RADII_DEG) - 1:
            break
        i += 1
    colour = (ctrl.nuv - ctrl.phot_g_mean_mag).to_numpy()
    print(f"  GALEX: {len(galex)} sources within {radius}°; {len(ctrl)} same-colour controls (BP−RP within {DCOLOUR})")
    if len(ctrl) < MIN_CONTROLS:
        print(f"  → under {MIN_CONTROLS} controls; untestable")
        return
    line = float(np.percentile(colour, ACTIVE_PCT))
    me = m[m.source_id == star.source_id]
    if me.empty:
        dx = (galex.ra - star.ra) * math.cos(math.radians(star.dec))
        dy = galex.dec - star.dec
        near = np.hypot(dx, dy) < COVER_DEG
        if len({(bool(a > 0), bool(b > 0)) for a, b in zip(dx[near], dy[near], strict=True)}) < 4:
            print(f"  star: no GALEX source within {MATCH_ARCSEC}″ and none in every quadrant within 2′; not covered")
            return
        faint = float(np.percentile(galex.nuv_mag, 95))
        print(
            f"  star: no GALEX source within {MATCH_ARCSEC}″; NUV fainter than about {faint:.2f} (field's 95th "
            f"percentile), NUV − G > {faint - star.phot_g_mean_mag:.2f}; controls' 1st percentile {line:.2f} "
            f"→ {'cannot be NUV-ACTIVE' if faint - star.phot_g_mean_mag > line else 'limit too shallow to test'}"
        )
        return
    x = float(me.nuv.iloc[0] - star.phot_g_mean_mag)
    pct = float((colour < x).mean() * 100)
    print(
        f"  star NUV {me.nuv.iloc[0]:.2f}, NUV − G {x:.2f}; controls' 1st percentile {line:.2f}, star at {pct:.1f}th "
        f"→ {'NUV-ACTIVE' if x < line else 'normal'}"
    )


def _banyan(banyan_dir: Path, *, star: pd.Series) -> None:
    spec = importlib.util.spec_from_file_location("banyan_core", banyan_dir / "core.py")
    if spec is None or spec.loader is None:
        raise FileNotFoundError(banyan_dir / "core.py")
    core = importlib.util.module_from_spec(spec)
    np.chararray = SimpleNamespace(strip=np.char.strip)  # pinned BANYAN Σ calls np.chararray.strip
    spec.loader.exec_module(core)
    rv = {} if pd.isna(star.radial_velocity) else {"rv": star.radial_velocity, "erv": star.radial_velocity_error}
    out = core.membership_probability(
        ra=star.ra,
        dec=star.dec,
        pmra=star.pmra,
        pmdec=star.pmdec,
        epmra=star.pmra_error,
        epmdec=star.pmdec_error,
        plx=star.parallax,
        eplx=star.parallax_error,
        **rv,
    )
    prob = float(out["YA_PROB"].iloc[0, 0])
    best = out["BEST_HYP"].iloc[0, 0]
    print(
        f"  BANYAN Σ (RV {'used' if rv else 'absent'}): young-association probability {prob:.3f}, best hypothesis "
        f"{best} → {'MEMBER' if prob > MEMBER_PROB else 'not a member'}"
    )


def main() -> None:
    """Print the NUV call and the BANYAN Σ membership call."""
    cache, gaia_dir, banyan_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cache.mkdir(parents=True, exist_ok=True)
    sid = int(sys.argv[4]) if len(sys.argv) > 4 else SID
    gaia = _gaia(gaia_dir)
    star = gaia[gaia.source_id == sid].iloc[0]
    print(f"T11b star {sid}: G {star.phot_g_mean_mag:.2f}, BP−RP {star.bp_rp:.3f}, parallax {star.parallax:.3f} mas")
    _nuv(cache, gaia=gaia, star=star)
    if sys.argv[3] == "-":
        print("  BANYAN Σ: not run")
        return
    _banyan(banyan_dir, star=star)


if __name__ == "__main__":
    main()
