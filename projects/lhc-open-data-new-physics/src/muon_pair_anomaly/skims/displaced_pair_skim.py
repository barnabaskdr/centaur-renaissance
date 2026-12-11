"""Skim 2016H DoubleMuon NanoAOD (record 30555) for displaced muon pairs: the two leading loose muons of each validated
event that fired a displaced or no-vertex dimuon trigger, both over DXY_SIG transverse impact significance, with a pair
mass in MASS. One Parquet file per input file in OUT, so a stopped run resumes; `displaced_pair_skim.py N`
runs N files at once. Prints only the total event count, never a mass spectrum, so the scan stays blind."""

import http.client
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import uproot
from uproot.source.http import HTTPSource

from muon_pair_anomaly.skims.tight_pair_skim import DL, FILES, GOLDEN, MASS_MU, _good

OUT = Path("dl/data/skim_disp2_2016H")
TRIGGERS = ["HLT_DoubleMu23NoFiltersNoVtxDisplaced", "HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx"]
MU = ["pt", "eta", "phi", "charge", "pfRelIso04_all", "looseId", "dxy", "dxyErr"]
DXY_SIG = 3.0  # skim floor; the frozen scan cut sits above it
MASS = (4.0, 90.0)  # GeV, wider than the scan's outermost sidebands
STEP = 500_000


def _chunk(ev: ak.Array, *, golden: dict, triggers: list[str]) -> pa.Table:
    ev = ev[_good(ak.to_numpy(ev["run"]), lumi=ak.to_numpy(ev["luminosityBlock"]), golden=golden)]
    bits = {t: ak.to_numpy(ev[t]) for t in triggers}
    fired = np.logical_or.reduce(list(bits.values()))
    ev = ev[fired]
    loose = ev["Muon_looseId"] & (ev["Muon_pt"] > 3)
    mu = {k: ev[f"Muon_{k}"][loose] for k in MU if k != "looseId"}
    two = ak.num(mu["pt"]) >= 2
    # NanoAOD muons are pT-ordered, so columns 0 and 1 are the two leading loose muons.
    mu = {k: np.stack([ak.to_numpy(v[two][:, i]) for i in (0, 1)], axis=1).astype(np.float64) for k, v in mu.items()}
    sig = np.abs(mu["dxy"]) / mu["dxyErr"]
    p = [
        (
            mu["pt"][:, i] * np.cos(mu["phi"][:, i]),
            mu["pt"][:, i] * np.sin(mu["phi"][:, i]),
            mu["pt"][:, i] * np.sinh(mu["eta"][:, i]),
            np.sqrt((mu["pt"][:, i] * np.cosh(mu["eta"][:, i])) ** 2 + MASS_MU**2),
        )
        for i in (0, 1)
    ]
    px, py, pz, e = (p[0][j] + p[1][j] for j in range(4))
    mass = np.sqrt(np.maximum(e**2 - px**2 - py**2 - pz**2, 0.0))
    keep = (sig[:, 0] > DXY_SIG) & (sig[:, 1] > DXY_SIG) & (mass > MASS[0]) & (mass < MASS[1])
    cols = {"mass": mass, "dimu_pt": np.hypot(px, py), "os": mu["charge"][:, 0] * mu["charge"][:, 1] < 0}
    for k, t in enumerate(TRIGGERS):  # a path missing from a file never fired there
        cols[f"hlt{k}"] = bits[t][fired][two] if t in bits else np.zeros(len(mass), dtype=bool)
    for i in (0, 1):
        for k in ("pt", "eta", "phi", "pfRelIso04_all"):
            cols[f"mu{i}_{k}"] = mu[k][:, i].astype(np.float32)
        cols[f"mu{i}_dxysig"] = sig[:, i].astype(np.float32)
    return pa.table({k: v[keep] for k, v in cols.items()})


def _one(line: str, *, golden: dict) -> str:
    url = line.split()[0]
    dest = OUT / (Path(url).stem + ".parquet")
    if dest.exists():
        return f"have {dest.name}"
    t0 = time.time()
    local = DL / Path(url).name
    parts: list[pa.Table] = []
    for attempt in range(4):
        try:
            f = uproot.open(local) if local.exists() else uproot.open(url, timeout=120, handler=HTTPSource)
            with f:
                tree = f["Events"]
                triggers = [t for t in TRIGGERS if t in tree]  # a menu change can drop a path from a file
                branches = ["run", "luminosityBlock", *triggers, *(f"Muon_{k}" for k in MU)]
                parts = [
                    _chunk(ev, golden=golden, triggers=triggers)
                    for ev in tree.iterate(branches, step_size=STEP, library="ak")
                ]
            break
        except (OSError, IndexError, http.client.HTTPException) as err:  # IndexError: uproot's single-range fallback
            if attempt == 3:
                raise
            print(f"retry {Path(url).name}: {err}", flush=True)  # the portal's multipart replies sometimes come short
            time.sleep(30)
    tmp = dest.with_suffix(".tmp")
    pq.write_table(pa.concat_tables(parts), tmp)
    tmp.rename(dest)
    return f"got {dest.name} in {time.time() - t0:.0f} s"


def main() -> None:
    """Skim every file not yet on disk, then print the total number of kept pairs."""
    OUT.mkdir(exist_ok=True)
    golden = json.loads(GOLDEN.read_text())
    lines = FILES.read_text().split("\n")[:-1]
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        for msg in pool.map(lambda x: _one(x, golden=golden), lines):
            print(msg, flush=True)
    print(f"displaced pairs kept: {pq.read_table(OUT, columns=['mass']).num_rows}")


if __name__ == "__main__":
    main()
