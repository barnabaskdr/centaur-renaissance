"""Fetch one South Sandwich event at South Atlantic island stations; show T phase in 1.5-2.5 and 2-4 Hz."""

import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.filter import envelope

out = sys.argv[1]
ot = UTCDateTime(sys.argv[2])
elat, elon = float(sys.argv[3]), float(sys.argv[4])
targets = [
    ("RESIF", "G", "TRIS", "*", "BHZ"),
    ("IRIS", "G", "TRIS", "*", "BHZ"),
    ("IRIS", "IM", "H09N1", "*", "HHZ"),
    ("IRIS", "IM", "H10N1", "*", "EDH"),
    ("IRIS", "II", "SHEL", "00", "BHZ"),
    ("IRIS", "II", "ASCN", "00", "BHZ"),
]
got = {}
for dc, net, sta, loc, cha in targets:
    if sta in got:
        continue
    try:
        c = Client(dc)
        inv = c.get_stations(
            network=net, station=sta, location=loc, channel=cha, starttime=ot, endtime=ot + 60, level="response"
        )
        s = inv[0][0]
        dist_m, az, baz = gps2dist_azimuth(elat, elon, s.latitude, s.longitude)
        tT = dist_m / 1000 / 1.51
        t0, t1 = ot + tT - 900, ot + tT + 600
        st = c.get_waveforms(net, sta, loc, cha, t0, t1)
        st.merge(fill_value=0)
        tr = st[0]
        nbytes = sum(len(t.data) * 4 for t in st)
        tr.detrend("demean")
        tr.taper(0.02)
        try:
            tr.remove_response(inventory=inv, output="VEL" if cha != "EDH" else "DEF")
        except Exception as e:
            print(sta, "response removal failed:", e)
        got[sta] = (tr, tT, dist_m / 1000, dc)
        print(
            f"{dc} {net}.{sta}.{tr.stats.location}.{cha}: dist {dist_m / 1000:.0f} km, pred T (1.51 km/s) {tT:.0f} s, "
            f"fs {tr.stats.sampling_rate} Hz, npts {tr.stats.npts}, ~{nbytes / 1e6:.2f} MB decoded"
        )
    except Exception as e:
        print(f"{dc} {net}.{sta}.{cha}: FAILED {type(e).__name__}: {str(e)[:200]}")

fig, axes = plt.subplots(len(got) * 2, 1, figsize=(10, 3.2 * len(got) * 2))
axes = np.atleast_1d(axes)
for i, (sta, (tr, _t_pred, dkm, _dc)) in enumerate(got.items()):
    tt = tr.times() - 900  # seconds relative to predicted T arrival
    for band in [(1.5, 2.5), (2.0, 4.0)]:
        f = tr.copy()
        f.filter(
            "bandpass", freqmin=band[0], freqmax=min(band[1], 0.45 * f.stats.sampling_rate), corners=4, zerophase=True
        )
        env = envelope(f.data)
        k = max(1, int(5 * f.stats.sampling_rate))
        env_s = np.convolve(env, np.ones(k) / k, mode="same")
        noise = np.median(env_s[(tt > -850) & (tt < -300)])
        sig = env_s[(tt > -100) & (tt < 200)]
        peak = sig.max()
        tpk = tt[(tt > -100) & (tt < 200)][sig.argmax()]
        mr = env_s[(tt > 0) & (tt < 200)].mean() / env_s[(tt > -850) & (tt < -300)].mean()
        print(f"  {sta} {band[0]}-{band[1]} Hz: mean-envelope ratio [0,200]/[-850,-300] = {mr:.2f};", end="")
        print(
            f" envelope SNR (peak in [-100,200] s / median noise [-850,-300] s) = {peak / noise:.1f}, peak at {tpk:+.0f} s from predicted"
        )
    ax = axes[2 * i]
    ax.plot(tt, env_s, lw=0.6)
    ax.axvline(0, color="r", ls="--", lw=0.8)
    ax.set_title(f"{tr.id} 2-4 Hz smoothed envelope, {dkm:.0f} km, 0 = predicted T at 1.51 km/s")
    ax.set_xlim(tt[0], tt[-1])
    ax2 = axes[2 * i + 1]
    ax2.specgram(
        tr.data,
        NFFT=int(10.24 * tr.stats.sampling_rate),
        Fs=tr.stats.sampling_rate,
        noverlap=int(5 * tr.stats.sampling_rate),
        cmap="viridis",
        xextent=(tt[0], tt[-1]),
    )
    ax2.set_ylim(0.5, min(8, 0.5 * tr.stats.sampling_rate))
    ax2.set_ylabel("Hz")
    ax2.axvline(0, color="r", ls="--", lw=0.8)
    ax2.set_xlabel("s relative to predicted T arrival")
fig.tight_layout()
fig.savefig(out, dpi=110)
print("wrote", out)
