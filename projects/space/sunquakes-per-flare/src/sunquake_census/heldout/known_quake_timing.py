"""Print a saved egression map's site peak per frame and band, as a multiple of the pre-onset 99.9th percentile, to
check a catalogued quake's timing and band against its published values. Usage: known_quake_timing.py MAP_NPZ"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from sunquake_census.method.acoustic_holography import SITE_MM
from sunquake_census.method.time_distance_egression import CADENCE, MM_PER_DEG, STEP_DEG


def main() -> None:
    """Print the site series of each band and its peak frame and UT time."""
    path = Path(sys.argv[1])
    z = np.load(path)
    i_fl, pre = int(z["i_fl"]), int(z["pre"])
    onset = datetime.strptime(path.stem.split("_", 1)[1], "%Y-%m-%dT%H%M%S")
    n = z["5-7"].shape[1]
    yy, xx = np.indices((n, n)) - n / 2
    site = np.hypot(yy, xx) * STEP_DEG * MM_PER_DEG <= SITE_MM
    for name in ("5-7", "3-5"):
        a = z[name].astype(np.float64)
        ref = float(np.percentile(a[:pre], 99.9))
        series = {f: float(a[i_fl + f][site].max()) / ref for f in range(-5, 31)}
        top = max(series, key=lambda f: series[f])
        at = onset + timedelta(seconds=top * CADENCE)
        print(f"{name} mHz peak {series[top]:.2f} at frame {top:+d} ({at:%H:%M:%S} UT)")
        print(" ".join(f"{f:+d}:{v:.2f}" for f, v in series.items()))


if __name__ == "__main__":
    main()
