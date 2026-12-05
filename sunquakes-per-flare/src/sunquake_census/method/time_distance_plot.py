"""Plot the X9.3 time-distance diagram (azimuthal mean Doppler change against distance and time) at two clips.
Usage: time_distance_plot.py TD_NPY OUT_PNG   (TD_NPY from reproduce_2017_flare.py)"""

import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

td = np.load(sys.argv[1])
t = np.arange(td.shape[0]) * 0.75 - 13 * 0.75  # minutes from 11:55:30 frame index ~13
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a, clip in zip(ax, [300, 60], strict=False):
    a.imshow(
        np.clip(td, -clip, clip).T,
        aspect="auto",
        origin="lower",
        cmap="gray",
        extent=[t[0], t[-1], 0, td.shape[1] * 0.36],
    )
    a.set_xlabel("min after 11:55 TAI")
    a.set_ylabel("distance Mm (approx)")
    a.set_title(f"azimuthal mean dV, clip {clip:d} m/s")
plt.savefig(sys.argv[2], dpi=90)
