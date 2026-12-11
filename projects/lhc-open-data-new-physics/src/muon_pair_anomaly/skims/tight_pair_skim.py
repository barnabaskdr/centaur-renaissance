"""Skim 2016H DoubleMuon NanoAOD (record 30555) over HTTPS range reads into one Parquet row per event with two tight
muons: the two leading tight muons' kinematics, isolation and IP3D, the dimuon mass and pT, and the Upsilon trigger.
Validated lumi sections only (Cert_271036-284044 Legacy2016). Rows go to data/skim_2016H/, one file per input file,
so a stopped run resumes; `tight_pair_skim.py N` runs N files at once. Prints counts outside 9-10.6 GeV only (blind)."""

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

FILES = Path("dl/data/doublemuon_2016H_files.txt")
GOLDEN = Path("dl/data/Cert_2016_golden.json")
OUT = Path("dl/data/skim_2016H")
DL = Path("dl/data/dl")  # a whole-file download, for a file whose range reads keep failing
TRIGGER = "HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx"
MU = ["pt", "eta", "phi", "charge", "pfRelIso04_all", "tightId", "ip3d"]
MASS_MU = 0.1056584  # GeV
BLIND = (9.0, 10.6)  # GeV; the signal region stays unread until the analysis is frozen
STEP = 500_000


def _good(run: np.ndarray, *, lumi: np.ndarray, golden: dict[str, list[list[int]]]) -> np.ndarray:
    ok = np.zeros(len(run), bool)
    for r in np.unique(run):
        sel = run == r
        for lo, hi in golden.get(str(int(r)), []):
            ok[sel] |= (lumi[sel] >= lo) & (lumi[sel] <= hi)
    return ok


def _chunk(ev: dict, *, golden: dict) -> pa.Table:
    keep = _good(ak.to_numpy(ev["run"]), lumi=ak.to_numpy(ev["luminosityBlock"]), golden=golden)
    tight = ev["Muon_tightId"][keep]
    mu = {k: ev[f"Muon_{k}"][keep][tight] for k in MU if k != "tightId"}
    two = ak.num(mu["pt"]) >= 2
    mu = {k: v[two][:, :2] for k, v in mu.items()}  # NanoAOD muons are pT-ordered
    trig = ev[TRIGGER][keep][two]
    p = {}
    for i in (0, 1):
        pt, eta, phi = (ak.to_numpy(mu[k][:, i]).astype(np.float64) for k in ("pt", "eta", "phi"))
        p[i] = (pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), np.sqrt((pt * np.cosh(eta)) ** 2 + MASS_MU**2))
    px, py, pz, e = (p[0][j] + p[1][j] for j in range(4))
    cols = {
        "mass": np.sqrt(np.maximum(e**2 - px**2 - py**2 - pz**2, 0.0)),
        "dimu_pt": np.hypot(px, py),
        "os": ak.to_numpy(mu["charge"][:, 0] * mu["charge"][:, 1]) < 0,
        "trigger": ak.to_numpy(trig).astype(bool),
    }
    for i in (0, 1):
        for k in ("pt", "eta", "phi", "pfRelIso04_all", "ip3d"):
            cols[f"mu{i}_{k}"] = ak.to_numpy(mu[k][:, i]).astype(np.float32)
    return pa.table(cols)


def _one(line: str, *, golden: dict) -> str:
    url = line.split()[0]
    dest = OUT / (Path(url).stem + ".parquet")
    if dest.exists():
        return f"have {dest.name}"
    t0 = time.time()
    branches = ["run", "luminosityBlock", TRIGGER] + [f"Muon_{k}" for k in MU]
    local = DL / Path(url).name
    parts: list[pa.Table] = []
    for attempt in range(4):
        try:
            f = uproot.open(local) if local.exists() else uproot.open(url, timeout=120, handler=HTTPSource)
            with f:
                parts = [
                    _chunk(ev, golden=golden) for ev in f["Events"].iterate(branches, step_size=STEP, library="ak")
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
    """Skim every file not yet on disk, then print event counts outside the blinded window."""
    OUT.mkdir(exist_ok=True)
    golden = json.loads(GOLDEN.read_text())
    lines = FILES.read_text().split("\n")[:-1]
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        for msg in pool.map(lambda x: _one(x, golden=golden), lines):
            print(msg, flush=True)
    m = pq.read_table(OUT, columns=["mass"])["mass"].to_numpy()
    print(
        f"events with two tight muons, outside {BLIND[0]}-{BLIND[1]} GeV: {int(((m < BLIND[0]) | (m > BLIND[1])).sum())}"
    )


if __name__ == "__main__":
    main()
