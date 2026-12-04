"""Confirmation of the InSAR pilot's sinking ring centres on summer 2024: track 4 (bursts 006735-006737 IW3, another
ascending orbit at steeper incidence) and the pilot's track 106, each processed free by ASF HyP3 as the pilot was.
Rule and line: cause.md's insar-confirm freeze of 2026-12-03. Run from the probe folder, in order:
lab.py run boreal-forest-ring-map scripts/insar_confirm.py submit|fetch|measure (submit and fetch need a token)"""

import csv
import io
import os
import sys
import time
import zipfile

import numpy as np
from httpx import Client
from scipy.stats import mannwhitneyu

from scripts.insar_pilot import API, KEEP, SEARCH, _client, _pair

NAME = "boreal-rings-insar-confirm"
OUT = "data/insar-confirm"
SETS = {
    "t004-2024": ("004_006735_IW3,004_006736_IW3,004_006737_IW3", 3,
                  ("20240602", "20240614", "20240626", "20240708", "20240720", "20240801", "20240813", "20240906",
                   "20240918", "20240930", "20241012", "20241024")),
    "t106-2024": ("106_225827_IW1,106_225827_IW2", 2,
                  ("20240504", "20240516", "20240528", "20240609", "20240621", "20240703", "20240715", "20240727",
                   "20240808", "20240901", "20240913", "20240925", "20241007", "20241019")),
}  # fmt: skip


def _bursts(ids: str, dates: tuple[str, ...]) -> dict[str, list[str]]:
    params = {"dataset": "SLC-BURST", "polarization": "VV", "start": "2024-05-01", "end": "2024-10-31",
              "fullBurstID": ids, "output": "csv"}  # fmt: skip
    by: dict[str, list[str]] = {}
    for r in csv.DictReader(io.StringIO(Client(timeout=60).get(SEARCH, params=params).text)):
        by.setdefault(r["Granule Name"].split("_")[3][:8], []).append(r["Granule Name"])
    return {d: sorted(by.get(d, [])) for d in dates}


def submit() -> None:
    """Submit both sets' sequential pairs, named by set."""
    with _client() as c:
        for key, (ids, n, dates) in SETS.items():
            b = _bursts(ids, dates)
            if any(len(v) != n for v in b.values()):
                raise SystemExit(f"{key}: expected {n} bursts on every date: {b}")
            jobs = [{"job_type": "INSAR_ISCE_MULTI_BURST", "name": f"{NAME}-{key}",
                     "job_parameters": {"reference": b[r], "secondary": b[s], "apply_water_mask": False,
                                        "looks": "5x1"}}
                    for r, s in zip(dates, dates[1:])]  # fmt: skip
            r = c.post(f"{API}/jobs", json={"jobs": jobs})
            r.raise_for_status()
            print(f"{key}: submitted {len(r.json()['jobs'])} jobs")
        print(f"credits left {c.get(f'{API}/user').json()['remaining_credits']}")


def fetch() -> None:
    """Download each finished pair's phase, coherence, components and README; report jobs still running."""
    with _client() as c:
        for key in SETS:
            os.makedirs(f"{OUT}/{key}", exist_ok=True)
            for j in c.get(f"{API}/jobs", params={"name": f"{NAME}-{key}"}).json()["jobs"]:
                if j["status_code"] != "SUCCEEDED":
                    print(f"{key} {j['job_id']}: {j['status_code']}")
                    continue
                ref = j["job_parameters"]["reference"][0].split("_")[3][:8]
                sec = j["job_parameters"]["secondary"][0].split("_")[3][:8]
                folder = f"{OUT}/{key}/{ref}_{sec}"
                if os.path.isdir(folder):
                    continue
                blob = c.get(j["files"][0]["url"], follow_redirects=True).content
                os.makedirs(folder)
                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    for name in z.namelist():
                        for suffix, short in KEEP.items():
                            if name.endswith(suffix):
                                with open(f"{folder}/{short}", "wb") as f:
                                    f.write(z.read(name))
                print(f"{key} {ref}-{sec}: fetched")
                time.sleep(1)


def measure() -> None:
    """Apply the frozen kill checks per set, then test rings' summed motion away from the satellite against controls."""
    rows = list(csv.DictReader(open("data/trough.csv")))
    circles = [{"kind": r["kind"], "lat": float(r["lat"]), "lon": float(r["lon"]), "d": float(r["d"])} for r in rows]
    ring = [i for i, c in enumerate(circles) if c["kind"] == "ring"]
    ctl = [i for i, c in enumerate(circles) if c["kind"] == "control"]
    for key, (_, _, dates) in SETS.items():
        folders = [f"{OUT}/{key}/{a}_{b}" for a, b in zip(dates, dates[1:])]
        if missing := [f for f in folders if not os.path.isdir(f)]:
            raise SystemExit(f"{key}: {len(missing)} pairs not fetched: {missing}")
        got = [_pair(f, circles) for f in folders]
        cohs, spread = [], []
        for k, g in enumerate(got):
            m = np.array([v[1] for i in ctl if (v := g[i]) is not None])
            spread.append(1.4826 * np.median(np.abs(m - np.median(m))))
            cohs.append(np.median([v[0] for i in ring if (v := g[i]) is not None]))
            print(f"{key} {dates[k]}-{dates[k + 1]}: {sum(g[i] is not None for i in ring)} rings, centre coherence"
                  f" {cohs[-1]:.2f}; {len(m)} controls, motion spread {spread[-1]:.1f} mm")  # fmt: skip
        coh, noise = float(np.median(cohs)), float(np.median(spread))
        print(f"{key} kill checks over all pairs: rings' median centre coherence {coh:.2f} (line 0.30), controls'"
              f" median motion spread {noise:.1f} mm (line 3.0)")  # fmt: skip
        if coh < 0.30 or noise > 3.0:
            print(f"{key}: void, the set cannot see millimetre motion")
            continue
        tot = {i: sum(v[1] for g in got if (v := g[i]) is not None) for i in range(len(circles))
               if all(g[i] is not None for g in got)}  # fmt: skip
        a, b = [tot[i] for i in ring if i in tot], [tot[i] for i in ctl if i in tot]
        p = mannwhitneyu(a, b, alternative="less").pvalue
        print(f"{key} summed centre-minus-surround motion toward the satellite: rings median {np.median(a):+.1f} mm"
              f" ({len(a)} valid in all pairs), controls {np.median(b):+.1f} mm ({len(b)}); one-sided P (rings move"
              f" away more) {p:.2g}")  # fmt: skip


if __name__ == "__main__":
    {"submit": submit, "fetch": fetch, "measure": measure}[sys.argv[1]]()
