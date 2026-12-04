"""List which archives hold the 2017 star (catalogue names, frame counts and dates only, no measured values).

Coverage for the cause tests the battery could not run: spectra (lithium, v sin i, RV), post-2018 Ks, UV, ingress edge.
Usage: alt_coverage.py"""

import warnings

import astropy.units as u
import pyvo
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

RA, DEC = 278.2758693, -36.1203545
POS = SkyCoord(RA, DEC, unit="deg")
ESO_TAP = "https://archive.eso.org/tap_obs"
MAST_TAP = "https://mast.stsci.edu/vo-tap/api/v0.1/caom"


def _vizier() -> None:
    viz = Vizier(row_limit=5)
    tables = viz.query_region(POS, radius=3 * u.arcsec)
    print(f"VizieR: {len(tables)} tables with a row within 3 arcsec")
    for name in tables.keys():
        meta = tables[name].meta.get("description", "")
        print(f"  {name}: {len(tables[name])} row(s); {meta[:90]}")


def _eso() -> None:
    q = (
        "SELECT instrument_name, dataproduct_type, obs_collection, COUNT(*) AS n, MIN(t_min) AS t0, MAX(t_min) AS t1 "
        "FROM ivoa.ObsCore WHERE INTERSECTS(s_region, POINT('ICRS', {ra}, {dec})) = 1 "
        "GROUP BY instrument_name, dataproduct_type, obs_collection"
    ).format(ra=RA, dec=DEC)
    rows = pyvo.dal.TAPService(ESO_TAP).search(q).to_table()
    print(f"ESO ObsCore products covering the position: {len(rows)} groups")
    for r in rows:
        print(
            f"  {r['instrument_name']} {r['dataproduct_type']} {r['obs_collection']}: {r['n']} (MJD {r['t0']:.0f}-{r['t1']:.0f})"
        )


def _mast() -> None:
    q = (
        "SELECT obs_collection, instrument_name, COUNT(*) AS n, MIN(t_min) AS t0, MAX(t_min) AS t1 FROM ivoa.obscore "
        f"WHERE CONTAINS(POINT('ICRS', s_ra, s_dec), CIRCLE('ICRS', {RA}, {DEC}, 0.2)) = 1 "
        "GROUP BY obs_collection, instrument_name"
    )
    rows = pyvo.dal.TAPService(MAST_TAP).search(q).to_table()
    print(f"MAST observations centred within 0.2 deg: {len(rows)} groups")
    for r in rows:
        print(f"  {r['obs_collection']} {r['instrument_name']}: {r['n']} (MJD {r['t0']:.0f}-{r['t1']:.0f})")


def main() -> None:
    """Print each archive's coverage, carrying on past one archive's failure."""
    warnings.simplefilter("ignore")
    for fn in (_vizier, _eso, _mast):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - one archive down must not hide the others' coverage
            print(f"{fn.__name__}: failed: {type(e).__name__}: {str(e)[:200]}")


if __name__ == "__main__":
    main()
