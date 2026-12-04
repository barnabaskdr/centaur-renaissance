"""Read one unTimely HEALPix-k5 Parquet partition in place on anonymous S3 (column + row filter) and time it."""

import sys
import time

import astropy.units as u
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as pfs
from astropy_healpix import HEALPix

ra0, de0 = float(sys.argv[1]), float(sys.argv[2])
pix = int(HEALPix(nside=32, order="nested").lonlat_to_healpix(ra0 * u.deg, de0 * u.deg))
k0 = pix // 1024
s3 = pfs.S3FileSystem(anonymous=True, region="us-west-2")
path = f"nasa-irsa-wise/unwise/neo7/catalogs/time_domain/healpix_k5/unwise-neo7-time_domain-healpix_k5.parquet/healpix_k0={k0}/healpix_k5={pix}/"
t0 = time.time()
d = ds.dataset(path, filesystem=s3, format="parquet")
print("pixel", pix, "files", len(d.files), "schema cols", len(d.schema.names))
w = 0.0007
flt = (
    (pc.field("ra") > ra0 - w / np.cos(np.radians(de0)))
    & (pc.field("ra") < ra0 + w / np.cos(np.radians(de0)))
    & (pc.field("dec") > de0 - w)
    & (pc.field("dec") < de0 + w)
)
t = d.to_table(columns=["ra", "dec", "flux", "dflux", "band", "MJDMEAN", "primary"], filter=flt)
print("rows", t.num_rows, "seconds", round(time.time() - t0, 1))
t = t.to_pandas().sort_values(["MJDMEAN", "band"])
t = t[t.primary == 1]
t["mag"] = 22.5 - 2.5 * np.log10(t.flux.clip(lower=1e-3))
print(t[["MJDMEAN", "band", "mag"]].round(3).to_string(index=False))
