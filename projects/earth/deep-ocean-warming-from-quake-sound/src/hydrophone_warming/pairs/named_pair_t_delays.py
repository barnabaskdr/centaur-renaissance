"""T-wave CC and delay for named event pairs at several hydrophone elements; P lag supplied from the P scan."""

import csv
import io
import sys
from pathlib import Path

import numpy as np
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from probe_common import containers
from probe_common.seismic import xcorr

c = Client("IRIS")
wf = Path(sys.argv[1])
held = containers.Store(wf)
# (t1, lat1, lon1, t2, P lag in s from the P scan)
PAIRS = [
    ("2018-01-06T10:26:39.180", "2025-12-02T13:16:24.210", 0.390),
    ("2015-12-20T02:48:02.520", "2023-09-05T14:58:03.819", 1.268),
    ("2018-04-19T13:34:35.040", "2021-11-12T08:32:30.158", 0.031),
]
ELEMS = ["H08S1", "H08S2", "H08S3", "H08N1", "H08N2", "H08N3"]
CAT = "comcat_nias_h08.csv"
if len(sys.argv) > 2 and sys.argv[2] == "ssand":
    PAIRS = [("2015-08-26T13:51:35.570", "2021-12-07T15:55:53.710", -0.432)]
    ELEMS = ["H10N1", "H10N2", "H10N3", "H10S1", "H10S2", "H10S3"]
    CAT = "comcat_ssand_h10.csv"
ev = {}

with open(wf.parent / CAT) as fh:
    for r in csv.DictReader(fh):
        ev[r["time"][:23]] = (float(r["latitude"]), float(r["longitude"]))


for t1s, t2s, plag in PAIRS:
    t1, t2 = UTCDateTime(t1s), UTCDateTime(t2s)
    la, lo = ev[t1s]
    print(f"pair {t1s} / {t2s}, P lag {plag:+.3f} s")
    for el in ELEMS:
        try:
            s = c.get_stations(network="IM", station=el, channel="EDH", starttime=t1, endtime=t1 + 1)[0][0]
        except Exception:
            print(f"  {el}: no station epoch")
            continue
        dkm = gps2dist_azimuth(la, lo, s.latitude, s.longitude)[0] / 1000
        tt = dkm / 1.51
        trs = []
        for t in (t1, t2):
            f = wf / f"IM.{el}.EDH.{t.strftime('%Y%m%dT%H%M%S')}.mseed"
            try:
                if f.name in held:
                    trs.append((read(io.BytesIO(held.read(f.name)))[0], t))
                    continue
                if not f.exists():
                    st = c.get_waveforms("IM", el, "*", "EDH", t + tt - 400, t + tt + 500)
                    st.merge(fill_value=0)
                    st.write(str(f), format="MSEED")
                trs.append((read(str(f))[0], t))
            except Exception as e:
                print(f"  {el} {t.date}: no data ({type(e).__name__})")
                break
        if len(trs) < 2:
            continue
        for band in [(1.5, 2.5), (2.0, 4.0), (3.0, 6.0)]:
            w = []
            snr = []
            for tr, t in trs:
                x = tr.copy()
                x.detrend("demean")
                x.taper(0.02)
                x.filter("bandpass", freqmin=band[0], freqmax=band[1], corners=4, zerophase=True)
                sig = x.slice(t + tt - 20, t + tt + 180).data.astype(float)
                noi = x.slice(t + tt - 350, t + tt - 50).data.astype(float)
                w.append(sig)
                snr.append(np.sqrt(np.mean(sig**2)) / np.sqrt(np.mean(noi**2)))
            n = min(map(len, w))
            sr = trs[0][0].stats.sampling_rate
            cc, lag = xcorr(w[0][:n], w[1][:n], int(10 * sr))
            print(
                f"  {el} {dkm:.0f} km {band}: min SNR {min(snr):.1f}, T CC {cc:.2f}, raw lag {lag / sr:+.3f} s, P-corrected {lag / sr - plag:+.3f} s"
            )
