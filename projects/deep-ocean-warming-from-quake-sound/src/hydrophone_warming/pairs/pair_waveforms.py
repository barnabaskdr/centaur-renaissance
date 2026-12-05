"""Overlay P (GSI 1-3 Hz) and T (H08S1 1.5-2.5 Hz) waveforms of one confirmed Nias repeater pair, aligned on origin
time."""

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime, read
from probe_common import containers

wf = containers.Store(Path(sys.argv[1]))
out = sys.argv[2]
evs = [("20180419T133435", UTCDateTime("2018-04-19T13:34:35")), ("20211112T083230", UTCDateTime("2021-11-12T08:32:30"))]
fig, ax = plt.subplots(2, 1, figsize=(10, 6))
for (tag, _), col in zip(evs, ["k", "tab:red"], strict=False):
    for k, (sta, band, rel) in enumerate(
        [("GE.GSI.BHZ", (1, 3), (-60, 120)), ("IM.H08S1.EDH", (1.5, 2.5), (-400, 500))]
    ):
        st = read(io.BytesIO(wf.read(f"{sta}.{tag}.mseed")))
        tr = st[0]
        tr.detrend("demean")
        tr.taper(0.05)
        tr.filter("bandpass", freqmin=band[0], freqmax=band[1], corners=4, zerophase=True)
        t = tr.times() + rel[0]
        x = tr.data / np.abs(tr.data).max()
        ax[k].plot(t, x, col, lw=0.6, label=tag)
        ax[k].set_title(f"{sta} {band[0]}-{band[1]} Hz, 0 = predicted arrival (P: iasp91; T: 1.51 km/s)")
ax[0].set_xlim(-10, 60)
ax[1].set_xlim(-50, 200)
for a in ax:
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out, dpi=110)
print("wrote", out)
