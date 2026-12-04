"""Cut SkyMapper DR4 i-band images of 6733428488637673984 before, inside and after its 2017 occultation (exploratory).

Three 100 s Main Survey frames, the only i-band set spanning the event (cached in OUT_DIR); the star's aperture flux
is read against the field's brightest other star's, so nights compare. Usage: skymapper_cutouts.py OUT_DIR"""

import sys
from pathlib import Path

import astropy.units as u
import httpx
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

RA, DEC = 278.27585, -36.12034
URL = "https://api.skymapper.nci.org.au/public/siap/dr4/get_image"
IMAGES = {"before": "20160326173622-21", "inside": "20170525151015-21", "after": "20170809121647-21"}
SIZE = 0.0166  # degrees, about one arcminute
R_AP, R_IN, R_OUT = 4, 7, 11  # pixels (0.5 arcsec each): aperture and sky annulus


def cutout(out: Path, *, name: str) -> tuple[np.ndarray, WCS, float]:
    """Return one cached cutout's pixels, its WCS and its MJD."""
    path = out / f"skymapper_i_{name}.fits"
    if not path.exists():
        params = {"image": IMAGES[name], "format": "fits", "pos": f"{RA},{DEC}", "size": f"{SIZE},{SIZE}"}
        r = httpx.get(URL, params=params, timeout=180, follow_redirects=True)
        r.raise_for_status()
        path.write_bytes(r.content)
    with fits.open(path) as h:
        return h[0].data.astype(float), WCS(h[0].header), float(h[0].header["MJD-OBS"])


def _flux(img: np.ndarray, *, x: float, y: float) -> float:
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - x, yy - y)
    sky = np.median(img[(r >= R_IN) & (r < R_OUT)])
    return float(np.sum(img[r < R_AP] - sky))


def main() -> None:
    """Print the star's flux relative to the field's brightest star on each night."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    gal = SkyCoord(ra=RA * u.deg, dec=DEC * u.deg).galactic
    print(f"star at l {gal.l.deg:.2f}, b {gal.b.deg:.2f}")
    for name in IMAGES:
        img, wcs, mjd = cutout(out, name=name)
        x, y = wcs.world_to_pixel_values(RA, DEC)
        edge = R_OUT + 1
        inner = img[edge:-edge, edge:-edge]
        py, px = np.unravel_index(np.nanargmax(np.where(np.hypot(*np.indices(inner.shape)[::-1] - np.array(
            [[[x - edge]], [[y - edge]]])) > 2 * R_OUT, inner, -np.inf)), inner.shape)  # fmt: skip
        ref = _flux(img, x=float(px + edge), y=float(py + edge))
        star = _flux(img, x=float(x), y=float(y))
        print(f"{name}: MJD {mjd:.3f}, star at pixel ({x:.1f}, {y:.1f}); star / reference star {star / ref:.3f}")


if __name__ == "__main__":
    main()
