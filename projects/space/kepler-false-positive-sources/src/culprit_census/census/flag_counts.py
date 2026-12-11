"""Count the cumulative table's false-positive flags and how many centroid-offset false positives have a KOI neighbour
within 30 arcsec in the nearest-neighbour table.
Arguments: NNS_FITS CUMULATIVE_CSV"""

import csv
import sys

import numpy as np
from astropy.table import Table

nns = Table.read(sys.argv[1])
with open(sys.argv[2]) as fh:
    rows = list(csv.DictReader(fh))
fp = [r for r in rows if r["koi_disposition"] == "FALSE POSITIVE"]
print("KOIs", len(rows), "FP", len(fp))
for f in ["koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"]:
    print(f, sum(r[f] == "1" for r in fp))
co = [r for r in fp if r["koi_fpflag_co"] == "1"]
co_only_like = [r for r in co if r["koi_fpflag_nt"] == "0"]
print("FP with CO flag and NT=0:", len(co_only_like))
nnk = np.array(nns["nn_koi"])
kic = np.array(nns["kic"])
d = np.array(nns["nn_dist"])
covered = set(nnk.tolist())
fpk = {int(r["kepid"]) for r in fp}
cok = {int(r["kepid"]) for r in co}
print(
    "FP host kepids", len(fpk), "in nns", len(fpk & covered), "| CO host kepids", len(cok), "in nns", len(cok & covered)
)
nb = {}
for k, dd in zip(nnk, d, strict=False):
    if dd > 0:
        nb[k] = nb.get(k, 0) + 1
c = [nb.get(k, 0) for k in cok]
print("CO hosts neighbours within 30as: median", np.median(c), "zero", sum(x == 0 for x in c))
print(
    "gaia-only fnames among neighbours",
    sum(1 for f, k in zip(nns["fname"], kic, strict=False) if "gaia" in str(f)),
    "example",
    [f for f in nns["fname"] if "gaia" in str(f)][:2],
)
