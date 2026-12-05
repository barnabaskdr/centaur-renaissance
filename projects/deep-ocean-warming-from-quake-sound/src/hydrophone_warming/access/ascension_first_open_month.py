"""Find the first month of open H10N1 data at EarthScope (monthly snippets 2014-2017)."""

from obspy import UTCDateTime
from obspy.clients.fdsn import Client

c = Client("IRIS")
for y in [2014, 2015, 2016, 2017]:
    row = []
    for m in [1, 3, 5, 7, 9, 11]:
        t = UTCDateTime(f"{y}-{m:02d}-15T12:00:00")
        try:
            c.get_waveforms("IM", "H10N1", "*", "EDH", t, t + 30)
            row.append(f"{m}:y")
        except Exception:
            row.append(f"{m}:n")
    print(y, " ".join(row))
