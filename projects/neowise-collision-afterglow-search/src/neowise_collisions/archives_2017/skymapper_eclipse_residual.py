"""Locate the light left at 6733428488637673984 in SkyMapper's in-eclipse i frame (exploratory).

Lists every 4-sigma local peak within 8 arcsec each night with its offset and aperture flux, placing the residual on the
star or a neighbour. Usage: skymapper_eclipse_residual.py OUT_DIR (skymapper_cutouts.py's cached cutouts)."""

import sys
from pathlib import Path

import numpy as np

from neowise_collisions.archives_2017.skymapper_cutouts import DEC, IMAGES, RA, _flux, cutout

PIX = 0.5  # arcsec per SkyMapper pixel
REACH = 16  # pixels searched around the star
SIGMA = 4.0


def main() -> None:
    """Print each night's peaks near the star and the in-eclipse flux at its position against normal."""
    out = Path(sys.argv[1])
    stars: dict[str, float] = {}
    for name in IMAGES:
        img, wcs, mjd = cutout(out, name=name)
        x, y = wcs.world_to_pixel_values(RA, DEC)
        sky = float(np.median(img))
        sd = 1.4826 * float(np.median(np.abs(img - sky)))
        peaks = []
        for j in range(2, img.shape[0] - 2):
            for i in range(2, img.shape[1] - 2):
                v = img[j, i]
                if (
                    np.hypot(i - x, j - y) < REACH
                    and v == img[j - 2 : j + 3, i - 2 : i + 3].max()
                    and v - sky > SIGMA * sd
                ):
                    peaks.append((float(np.hypot(i - x, j - y)) * PIX, (v - sky) / sd, _flux(img, x=i, y=j)))
        star = _flux(img, x=float(x), y=float(y))
        stars[name] = star
        print(f"{name}: MJD {mjd:.3f}, aperture flux at the star {star:.0f}; peaks (offset arcsec, peak sigma, flux):")
        for p in sorted(peaks):
            print(f'  {p[0]:.1f}"  {p[1]:.1f} sigma  {p[2]:.0f}')
    print(
        f"in-eclipse flux at the star / mean of before and after: {stars['inside'] / np.mean([stars['before'], stars['after']]):.4f}"
    )


if __name__ == "__main__":
    main()
