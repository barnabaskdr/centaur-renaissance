"""Sentinel-1 InSAR pilot over fields A and B (the deep plan's milestone 4): 17 sequential May-October 2025 pairs of
burst 106_225827 IW1+IW2, processed free by ASF HyP3 (ISCE2, 5x1 looks, 20 m), then each ring's and control's centre
motion against its surround. Rule and line: cause.md's freeze of 2026-12-03. Run from the probe folder, in order:
lab.py run boreal-forest-ring-map scripts/insar_pilot.py submit|fetch|measure (submit and fetch need a token)"""

import csv
import io
import math
import os
import sys
import time
import zipfile

import numpy as np
import rasterio
from httpx import Client
from pyproj import Transformer
from scipy.stats import mannwhitneyu

API = "https://hyp3-api.asf.alaska.edu"
SEARCH = "https://api.daac.asf.alaska.edu/services/search/param"
NAME = "boreal-rings-insar-pilot"
OUT = "data/insar"
KEEP = {"_unw_phase.tif": "phase.tif", "_corr.tif": "corr.tif", "_conncomp.tif": "conncomp.tif",
        ".README.md.txt": "README.txt"}  # fmt: skip
DATES = ("20250505", "20250511", "20250517", "20250523", "20250529", "20250604", "20250610", "20250622",
         "20250704", "20250716", "20250728", "20250809", "20250821", "20250902", "20250914", "20250926",
         "20251008", "20251020")  # fmt: skip
SIX = 6  # the first six pairs are 6 days apart (S1A and S1C alternating), the rest 12
MM_PER_RAD = 55.465763 / (4 * math.pi)  # Sentinel-1 C-band wavelength in mm over 4 pi
CORE, SURROUND = 0.5, (1.4, 1.8)  # centre disc and surround annulus in radii, as dome_matched.py's dome
MIN_PX = 4  # valid 20 m pixels each region needs


def _client() -> Client:
    return Client(timeout=120, headers={"Authorization": f"Bearer {os.environ['EARTHDATA_BEARER_TOKEN']}"})


def _bursts() -> dict[str, list[str]]:
    params = {"dataset": "SLC-BURST", "polarization": "VV", "relativeOrbit": 106, "start": "2025-05-01",
              "end": "2025-10-25", "fullBurstID": "106_225827_IW1,106_225827_IW2", "output": "csv"}  # fmt: skip
    rows = csv.DictReader(io.StringIO(Client(timeout=60).get(SEARCH, params=params).text))
    by: dict[str, list[str]] = {}
    for r in rows:
        by.setdefault(r["Granule Name"].split("_")[3][:8], []).append(r["Granule Name"])
    return {d: sorted(by[d]) for d in DATES}


def submit() -> None:
    """Submit the 17 sequential pairs as one named batch."""
    b = _bursts()
    if any(len(v) != 2 for v in b.values()):
        raise SystemExit(f"expected IW1 and IW2 on every date: {b}")
    jobs = [{"job_type": "INSAR_ISCE_MULTI_BURST", "name": NAME,
             "job_parameters": {"reference": b[r], "secondary": b[s], "apply_water_mask": False, "looks": "5x1"}}
            for r, s in zip(DATES, DATES[1:])]  # fmt: skip
    with _client() as c:
        r = c.post(f"{API}/jobs", json={"jobs": jobs})
        r.raise_for_status()
        print(
            f"submitted {len(r.json()['jobs'])} jobs; credits left {c.get(f'{API}/user').json()['remaining_credits']}"
        )


def fetch() -> None:
    """Download each finished pair's phase, coherence, components and README; report jobs still running."""
    os.makedirs(OUT, exist_ok=True)
    with _client() as c:
        jobs = c.get(f"{API}/jobs", params={"name": NAME}).json()["jobs"]
        for j in jobs:
            if j["status_code"] != "SUCCEEDED":
                print(f"{j['job_id']}: {j['status_code']}")
                continue
            ref = j["job_parameters"]["reference"][0].split("_")[3][:8]
            sec = j["job_parameters"]["secondary"][0].split("_")[3][:8]
            folder = f"{OUT}/{ref}_{sec}"
            if os.path.isdir(folder):
                continue
            blob = c.get(j["files"][0]["url"], follow_redirects=True).content
            os.makedirs(folder)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                for n in z.namelist():
                    for suffix, short in KEEP.items():
                        if n.endswith(suffix):
                            with open(f"{folder}/{short}", "wb") as f:
                                f.write(z.read(n))
            print(f"{ref}-{sec}: fetched")
            time.sleep(1)


def _pair(folder: str, circles: list[dict]) -> list[tuple[float, float] | None]:
    """Each circle's (centre coherence, centre minus surround motion toward the satellite in mm), or None."""
    with rasterio.open(f"{folder}/phase.tif") as ds:
        phase, t, crs = ds.read(1).astype(float), ds.transform, ds.crs
    with rasterio.open(f"{folder}/corr.tif") as ds:
        corr = ds.read(1).astype(float)
    with rasterio.open(f"{folder}/conncomp.tif") as ds:
        comp = ds.read(1).astype(int)  # HyP3 writes components as float32
    to = Transformer.from_crs(4326, crs, always_xy=True)
    out: list[tuple[float, float] | None] = []
    for c in circles:
        x, y = to.transform(c["lon"], c["lat"])
        r = c["d"] / 2
        col, row = ~t * (x, y)
        span = int(SURROUND[1] * r / t.a) + 2
        r0, c0 = int(row) - span, int(col) - span
        if r0 < 0 or c0 < 0 or r0 + 2 * span >= phase.shape[0] or c0 + 2 * span >= phase.shape[1]:
            out.append(None)
            continue
        win = np.s_[r0 : r0 + 2 * span + 1, c0 : c0 + 2 * span + 1]
        rows, cols = np.mgrid[win]
        px, py = t * (cols + 0.5, rows + 0.5)
        rr = np.hypot(np.asarray(px) - x, np.asarray(py) - y) / r
        ok = (comp[win] > 0) & np.isfinite(phase[win]) & (corr[win] > 0)
        core, ring = ok & (rr < CORE), ok & (rr >= SURROUND[0]) & (rr < SURROUND[1])
        if core.sum() < MIN_PX:
            out.append(None)
            continue
        own = np.bincount(comp[win][core]).argmax()
        ring &= comp[win] == own
        core &= comp[win] == own
        if core.sum() < MIN_PX or ring.sum() < MIN_PX:
            out.append(None)
            continue
        # HyP3 burst guide: negative unwrapped phase is motion towards the sensor
        toward = -(np.median(phase[win][core]) - np.median(phase[win][ring])) * MM_PER_RAD
        out.append((float(np.median(corr[win][core])), float(toward)))
    return out


def measure() -> None:
    """Apply the frozen kill checks and, if the pilot survives, compare rings' summed motion with controls'."""
    rows = list(csv.DictReader(open("data/trough.csv")))
    circles = [{"kind": r["kind"], "lat": float(r["lat"]), "lon": float(r["lon"]), "d": float(r["d"])} for r in rows]
    folders = [f"{OUT}/{a}_{b}" for a, b in zip(DATES, DATES[1:])]
    if missing := [f for f in folders if not os.path.isdir(f)]:
        raise SystemExit(f"{len(missing)} pairs not fetched: {missing}")
    got = [_pair(f, circles) for f in folders]
    ring = [i for i, c in enumerate(circles) if c["kind"] == "ring"]
    ctl = [i for i, c in enumerate(circles) if c["kind"] == "control"]
    six = got[:SIX]
    rc = [i for i in ring if any(g[i] is not None for g in six)]
    coh = np.median([np.median([v[0] for g in six if (v := g[i]) is not None]) for i in rc])
    spread = []
    for k, g in enumerate(got):
        m = np.array([v[1] for i in ctl if (v := g[i]) is not None])
        spread.append(1.4826 * np.median(np.abs(m - np.median(m))))
        cr = np.median([v[0] for i in ring if (v := g[i]) is not None])
        print(f"{DATES[k]}-{DATES[k + 1]}: {sum(g[i] is not None for i in ring)} rings, centre coherence {cr:.2f};"
              f" {len(m)} controls, motion spread {spread[-1]:.1f} mm")  # fmt: skip
    noise = float(np.median(spread[:SIX]))
    print(f"kill checks over the 6-day pairs: rings' median centre coherence {coh:.2f} (line 0.30),"
          f" controls' median motion spread {noise:.1f} mm (line 3.0)")  # fmt: skip
    if coh < 0.30 or noise > 3.0:
        print("killed: the pilot cannot see centimetre motion under this cover")
        return
    tot: dict[int, float] = {}
    for i in range(len(circles)):
        vals = [v[1] for g in got if (v := g[i]) is not None]
        if len(vals) == len(got):
            tot[i] = sum(vals)
    a, b = [tot[i] for i in ring if i in tot], [tot[i] for i in ctl if i in tot]
    p = mannwhitneyu(a, b, alternative="two-sided").pvalue
    print(f"May-October summed centre-minus-surround motion toward the satellite: rings median {np.median(a):+.1f}"
          f" mm ({len(a)} valid in all pairs), controls {np.median(b):+.1f} mm ({len(b)});"
          f" two-sided P {p:.2g}")  # fmt: skip


if __name__ == "__main__":
    {"submit": submit, "fetch": fetch, "measure": measure}[sys.argv[1]]()
