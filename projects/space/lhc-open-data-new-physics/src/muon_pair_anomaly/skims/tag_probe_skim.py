"""Skim SingleMuon 2016H NanoAOD (record 30563) for trigger tag-and-probe: validated events that fired an isolated
single-muon path with at least two loose muons, keeping the two leading muons and the dimuon trigger bits the scans
use. One Parquet file per input file in OUT, so a stopped run resumes; `tag_probe_skim.py N` runs N files at once."""

import http.client
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import uproot
from uproot.source.http import HTTPSource

from muon_pair_anomaly.skims.tight_pair_skim import GOLDEN, _good

RECORD = 30563  # SingleMuon Run2016H UL2016_MiniAODv2_NanoAODv9-v1
FILES = Path("dl/data/singlemuon_2016H_files.txt")
OUT = Path("dl/data/skim_tagprobe_2016H")
TAGS = ["HLT_IsoMu24", "HLT_IsoTkMu24"]
PROBES = ["HLT_DoubleMu23NoFiltersNoVtxDisplaced", "HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx"]
MU = ["pt", "eta", "phi", "charge", "pfRelIso04_all", "tightId", "looseId", "dxy", "dxyErr"]
STEP = 500_000


def _file_list() -> str:
    with urllib.request.urlopen(f"https://opendata.cern.ch/api/records/{RECORD}", timeout=120) as reply:
        record = json.loads(reply.read())
    files = [f for index in record["metadata"]["_file_indices"] for f in index["files"]]
    eos = "https://opendata.cern.ch/eos/opendata/cms/"
    return "".join(
        f"{f['uri'].replace('root://eospublic.cern.ch//eos/opendata/cms/', eos)} {f['size']}\n" for f in files
    )


def _chunk(ev: ak.Array, *, golden: dict, paths: list[str]) -> pa.Table:
    ev = ev[_good(ak.to_numpy(ev["run"]), lumi=ak.to_numpy(ev["luminosityBlock"]), golden=golden)]
    bits = {t: ak.to_numpy(ev[t]) if t in paths else np.zeros(len(ev), dtype=bool) for t in TAGS + PROBES}
    ev = ev[bits[TAGS[0]] | bits[TAGS[1]]]
    loose = ev["Muon_looseId"] & (ev["Muon_pt"] > 5)
    mu = {k: ev[f"Muon_{k}"][loose] for k in MU if k != "looseId"}
    two = ak.num(mu["pt"]) >= 2
    cols = {t: ak.to_numpy(ev[t][two]) if t in paths else np.zeros(int(ak.sum(two)), dtype=bool) for t in TAGS + PROBES}
    for i in (0, 1):
        for k, v in mu.items():
            col = ak.to_numpy(v[two][:, i])
            cols[f"mu{i}_{k}"] = col if k == "tightId" else col.astype(np.int8 if k == "charge" else np.float32)
    return pa.table(cols)


def _one(line: str, *, golden: dict) -> str:
    url = line.split()[0]
    dest = OUT / (Path(url).stem + ".parquet")
    if dest.exists():
        return f"have {dest.name}"
    t0 = time.time()
    parts: list[pa.Table] = []
    for attempt in range(4):
        try:
            with uproot.open(url, timeout=120, handler=HTTPSource) as f:
                tree = f["Events"]
                paths = [t for t in TAGS + PROBES if t in tree]  # a menu change can drop a path from a file
                branches = ["run", "luminosityBlock", *paths, *(f"Muon_{k}" for k in MU)]
                parts = [_chunk(ev, golden=golden, paths=paths) for ev in tree.iterate(branches, step_size=STEP)]
            break
        except (OSError, IndexError, http.client.HTTPException) as err:  # IndexError: uproot's single-range fallback
            if attempt == 3:
                raise
            print(f"retry {Path(url).name}: {err}", flush=True)
            time.sleep(30)
    tmp = dest.with_suffix(".tmp")
    pq.write_table(pa.concat_tables(parts), tmp)
    tmp.rename(dest)
    return f"got {dest.name} in {time.time() - t0:.0f} s"


def main() -> None:
    """Skim every file not yet on disk, then print the number of kept events."""
    OUT.mkdir(exist_ok=True)
    if not FILES.exists():
        FILES.write_text(_file_list())
    golden = json.loads(GOLDEN.read_text())
    lines = FILES.read_text().split("\n")[:-1][: int(sys.argv[2]) if len(sys.argv) > 2 else None]
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        for msg in pool.map(lambda x: _one(x, golden=golden), lines):
            print(msg, flush=True)
    print(f"tag-probe events kept: {pq.read_table(OUT, columns=['mu0_pt']).num_rows}")


if __name__ == "__main__":
    main()
