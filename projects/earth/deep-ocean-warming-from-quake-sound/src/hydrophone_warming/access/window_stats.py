"""Print basic stats of cached hydrophone windows (zeros fraction, rms, length)."""

import sys
from pathlib import Path

import numpy as np
from obspy import read

for f in sorted(Path(sys.argv[1]).glob(sys.argv[2])):
    if not f.stat().st_size:
        print(f.name, "EMPTY")
        continue
    st = read(str(f))
    tr = st[0]
    x = tr.data.astype(float)
    print(
        f"{f.name}: {tr.stats.starttime} fs {tr.stats.sampling_rate} n {tr.stats.npts} zeros {np.mean(x == 0):.3f} std {x.std():.1f} loc {tr.stats.location!r}"
    )
