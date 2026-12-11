"""Skim DoubleMuon NanoAOD (2016H record 30555, or 2016G record 30522) into one Parquet row per validated event with
two tight muons and a clean jet: the two leading tight muons, the leading jet (pT > 30 GeV, |eta| < 2.4, jetId >= 2,
Delta R > 0.4 from both muons) and the jet count. `jet_pair_skim.py H|G N` runs N files at once into
data/skim_jet_2016{H,G}/, resuming per file; it prints only file and event totals, so no mass spectrum is read."""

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

from muon_pair_anomaly.skims.tight_pair_skim import GOLDEN, MASS_MU, STEP, TRIGGER, _good

MU = ["pt", "eta", "phi", "charge", "pfRelIso04_all", "tightId", "ip3d"]
JET = ["pt", "eta", "phi", "jetId", "btagDeepFlavB"]
JET_PT, JET_ETA, JET_DR = 30.0, 2.4, 0.4  # GeV; the clean-jet selection the yield count used
MASS = (4.0, 90.0)  # GeV, kept pair masses; the scan's sidebands span 5-75.7 GeV
BRANCHES = ["run", "luminosityBlock", TRIGGER] + [f"Muon_{k}" for k in MU] + [f"Jet_{k}" for k in JET]


def _chunk(ev: ak.Array, *, golden: dict) -> pa.Table:
    ev = ev[_good(ak.to_numpy(ev["run"]), lumi=ak.to_numpy(ev["luminosityBlock"]), golden=golden)]
    tight = ev["Muon_tightId"]
    two = ak.sum(tight, axis=1) >= 2
    ev = ev[two]
    mu = {k: ev[f"Muon_{k}"][tight[two]][:, :2] for k in MU if k != "tightId"}  # NanoAOD muons are pT-ordered
    jets = (ev["Jet_pt"] > JET_PT) & (abs(ev["Jet_eta"]) < JET_ETA) & (ev["Jet_jetId"] >= 2)
    for i in (0, 1):
        dphi = (ev["Jet_phi"] - mu["phi"][:, i] + np.pi) % (2 * np.pi) - np.pi
        jets = jets & ((ev["Jet_eta"] - mu["eta"][:, i]) ** 2 + dphi**2 > JET_DR**2)
    p = {}
    for i in (0, 1):
        pt, eta, phi = (ak.to_numpy(mu[k][:, i]).astype(np.float64) for k in ("pt", "eta", "phi"))
        p[i] = (pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), np.sqrt((pt * np.cosh(eta)) ** 2 + MASS_MU**2))
    px, py, pz, e = (p[0][j] + p[1][j] for j in range(4))
    mass = np.sqrt(np.maximum(e**2 - px**2 - py**2 - pz**2, 0.0))
    nj = ak.to_numpy(ak.sum(jets, axis=1))
    keep = (nj >= 1) & (mass > MASS[0]) & (mass < MASS[1])
    j0 = {k: ak.to_numpy(ak.firsts(ev[f"Jet_{k}"][jets]))[keep] for k in ("pt", "eta", "phi", "btagDeepFlavB")}
    cols = {
        "mass": mass[keep],
        "dimu_pt": np.hypot(px, py)[keep],
        "os": (ak.to_numpy(mu["charge"][:, 0] * mu["charge"][:, 1]) < 0)[keep],
        "trigger": ak.to_numpy(ev[TRIGGER]).astype(bool)[keep],
        "n_jet": nj[keep].astype(np.int16),
    }
    for i in (0, 1):
        for k in ("pt", "eta", "phi", "pfRelIso04_all", "ip3d"):
            cols[f"mu{i}_{k}"] = ak.to_numpy(mu[k][:, i]).astype(np.float32)[keep]
    for k, v in j0.items():
        cols[f"jet0_{k}"] = v.astype(np.float32)
    return pa.table(cols)


def _one(line: str, *, golden: dict, out: Path) -> str:
    url = line.split()[0]
    dest = out / (Path(url).stem + ".parquet")
    if dest.exists():
        return f"have {dest.name}"
    t0 = time.time()
    parts: list[pa.Table] = []
    for attempt in range(4):
        try:
            with uproot.open(url, timeout=120, handler=HTTPSource) as f:
                parts = [_chunk(ev, golden=golden) for ev in f["Events"].iterate(BRANCHES, step_size=STEP)]
            break
        except (OSError, IndexError, http.client.HTTPException) as err:  # the portal's multipart replies come short
            if attempt == 3:
                return f"failed {Path(url).name}: {err}"
            print(f"retry {Path(url).name}: {err}", flush=True)
            time.sleep(30)
    tmp = dest.with_suffix(".tmp")
    pq.write_table(pa.concat_tables(parts), tmp)
    tmp.rename(dest)
    return f"got {dest.name} in {time.time() - t0:.0f} s"


def main() -> None:
    """Skim every file of one period not yet on disk, then print file and event totals."""
    period, n = sys.argv[1], int(sys.argv[2])
    files = Path(f"dl/data/doublemuon_2016{period}_files.txt")
    out = Path(f"dl/data/skim_jet_2016{period}")
    out.mkdir(exist_ok=True)
    golden = json.loads(GOLDEN.read_text())
    lines = files.read_text().split("\n")[:-1]
    with ThreadPoolExecutor(n) as pool:
        for msg in pool.map(lambda x: _one(x, golden=golden, out=out), lines):
            print(msg, flush=True)
    have = len(list(out.glob("*.parquet")))
    rows = pq.read_table(out, columns=["os"]).num_rows if have else 0
    print(f"step: {have} of {len(lines)} files skimmed, {rows} events with two tight muons and a clean jet")


if __name__ == "__main__":
    main() if len(sys.argv) == 3 and sys.argv[1] in ("H", "G") else sys.exit("usage: jet_pair_skim.py H|G N")
