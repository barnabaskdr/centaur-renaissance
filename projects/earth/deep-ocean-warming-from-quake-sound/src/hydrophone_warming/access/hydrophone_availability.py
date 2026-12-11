"""Probe open availability of IMS hydrophones at EarthScope: one 60 s snippet per sampled year."""

from obspy import UTCDateTime
from obspy.clients.fdsn import Client

c = Client("IRIS")
for sta in ["H10N1", "H10S1", "H08S1", "H11S1", "H01W1"]:
    row = []
    for y in [2005, 2008, 2011, 2014, 2017, 2020, 2023, 2025, 2026]:
        t = UTCDateTime(f"{y}-06-15T12:00:00") if y < 2026 else UTCDateTime("2026-09-15T12:00:00")
        try:
            st = c.get_waveforms("IM", sta, "*", "EDH", t, t + 60)
            row.append(f"{y}:{sum(tr.stats.npts for tr in st)}")
        except Exception:
            row.append(f"{y}:none")
    print(sta, " ".join(row))
