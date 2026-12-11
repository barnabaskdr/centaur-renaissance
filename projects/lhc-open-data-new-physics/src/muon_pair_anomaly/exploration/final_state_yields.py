"""Count 2016H DoubleMuon events in the candidate scan final states, 5-80 GeV, to choose the first scan by yield.
Arguments: N, the first N files of data/doublemuon_2016H_files.txt to read over HTTPS; counts scale to all 28.
Prints totals only, never a mass spectrum, so no scan window is read before its freeze."""

import http.client
import json
import sys
import time

import awkward as ak
import numpy as np
import uproot
from uproot.source.http import HTTPSource

from muon_pair_anomaly.skims.tight_pair_skim import FILES, GOLDEN, _good

MASS_MU = 0.1056584  # GeV
WINDOW = (5.0, 80.0)  # GeV
BTAG_M = 0.2489  # DeepJet medium working point, UL2016 post-VFP
TRIG = {
    "iso": ["HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL", "HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ"],
    "novtx": ["HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx"],
    "displaced": ["HLT_DoubleMu23NoFiltersNoVtxDisplaced", "HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx"],
}
MU = ["pt", "eta", "phi", "charge", "pfRelIso04_all", "tightId", "looseId", "dxy", "dxyErr"]
BRANCHES = (
    ["run", "luminosityBlock"]
    + [f"Muon_{k}" for k in MU]
    + [
        "Photon_pt",
        "Photon_eta",
        "Photon_phi",
        "Photon_mvaID_WP90",
        "Jet_pt",
        "Jet_eta",
        "Jet_phi",
        "Jet_jetId",
        "Jet_btagDeepFlavB",
    ]
    + sorted({t for ts in TRIG.values() for t in ts})
)


def _p4(pt: ak.Array, *, eta: ak.Array, phi: ak.Array, m: float) -> tuple[ak.Array, ...]:
    return pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), np.sqrt((pt * np.cosh(eta)) ** 2 + m**2)


def _mass(*parts: tuple[ak.Array, ...]) -> ak.Array:
    px, py, pz, e = (sum(p[i] for p in parts) for i in range(4))
    return np.sqrt(np.maximum(e**2 - px**2 - py**2 - pz**2, 0.0))


def _any(ev: ak.Array, *, names: list[str]) -> ak.Array:
    return np.logical_or.reduce([ak.to_numpy(ev[n]) for n in names])


def _count(ev: ak.Array, *, golden: dict) -> dict[str, int]:
    ev = ev[_good(ak.to_numpy(ev["run"]), lumi=ak.to_numpy(ev["luminosityBlock"]), golden=golden)]
    out = {}
    pairs = {
        "tight": ev["Muon_tightId"] & (ev["Muon_pt"] > 3),
        "loose": ev["Muon_looseId"] & (ev["Muon_pt"] > 3),
    }
    m = {k: ev[f"Muon_{k}"][pairs["tight"]] for k in MU}
    two = ak.num(m["pt"]) >= 2
    e2 = ev[two]
    m = {k: v[two][:, :2] for k, v in m.items()}
    p0 = _p4(m["pt"][:, 0], eta=m["eta"][:, 0], phi=m["phi"][:, 0], m=MASS_MU)
    p1 = _p4(m["pt"][:, 1], eta=m["eta"][:, 1], phi=m["phi"][:, 1], m=MASS_MU)
    mmm = _mass(p0, p1)
    os_ = m["charge"][:, 0] * m["charge"][:, 1] < 0
    hard = (m["pt"][:, 0] > 17) & (m["pt"][:, 1] > 8)
    iso = (m["pfRelIso04_all"][:, 0] < 0.15) & (m["pfRelIso04_all"][:, 1] < 0.15)
    anti = (m["pfRelIso04_all"][:, 0] > 0.55) & (m["pfRelIso04_all"][:, 1] > 0.55)
    win = (mmm > WINDOW[0]) & (mmm < WINDOW[1])
    jets = (e2["Jet_pt"] > 30) & (abs(e2["Jet_eta"]) < 2.4) & (e2["Jet_jetId"] >= 2)
    for i in (0, 1):  # a non-isolated muon sits inside its own jet, so drop jets within 0.4 of either muon
        dphi = (e2["Jet_phi"] - m["phi"][:, i] + np.pi) % (2 * np.pi) - np.pi
        jets = jets & ((e2["Jet_eta"] - m["eta"][:, i]) ** 2 + dphi**2 > 0.16)
    nj = ak.sum(jets, axis=1)
    nb = ak.sum(jets & (e2["Jet_btagDeepFlavB"] > BTAG_M), axis=1)
    anti_base = _any(e2, names=TRIG["novtx"]) & os_ & hard & anti & win
    out["anti-isolated pairs (reference)"] = int(ak.sum(anti_base))
    out["anti-isolated pairs + jet"] = int(ak.sum(anti_base & (nj >= 1)))
    out["anti-isolated pairs + b jet"] = int(ak.sum(anti_base & (nb >= 1)))
    pho = (e2["Photon_pt"] > 10) & (abs(e2["Photon_eta"]) < 2.5) & e2["Photon_mvaID_WP90"]
    g = ak.firsts(e2["Photon_pt"][pho]), ak.firsts(e2["Photon_eta"][pho]), ak.firsts(e2["Photon_phi"][pho])
    has_g = ~ak.is_none(g[0])
    mmg = _mass(p0, p1, _p4(ak.fill_none(g[0], 0.0), eta=ak.fill_none(g[1], 0.0), phi=ak.fill_none(g[2], 0.0), m=0.0))
    iso_base = _any(e2, names=TRIG["iso"]) & os_ & hard & iso
    out["isolated pairs + photon, m(mumugamma) 5-80"] = int(ak.sum(iso_base & has_g & (mmg > 5) & (mmg < 80)))
    m = {k: ev[f"Muon_{k}"][pairs["loose"]] for k in MU}
    two = ak.num(m["pt"]) >= 2
    e2 = ev[two]
    m = {k: v[two][:, :2] for k, v in m.items()}
    p0 = _p4(m["pt"][:, 0], eta=m["eta"][:, 0], phi=m["phi"][:, 0], m=MASS_MU)
    p1 = _p4(m["pt"][:, 1], eta=m["eta"][:, 1], phi=m["phi"][:, 1], m=MASS_MU)
    mmm = _mass(p0, p1)
    sig = abs(m["dxy"]) / m["dxyErr"]
    base = _any(e2, names=TRIG["displaced"]) & (m["charge"][:, 0] * m["charge"][:, 1] < 0) & (mmm > 5) & (mmm < 80)
    for cut in (3, 5):
        out[f"displaced pairs, both |dxy|/err > {cut}"] = int(ak.sum(base & (sig[:, 0] > cut) & (sig[:, 1] > cut)))
    return out


def main() -> None:
    """Count each final state on the first N files and print totals scaled to the full 28-file run."""
    n = int(sys.argv[1])
    golden = json.loads(GOLDEN.read_text())
    lines = FILES.read_text().split("\n")[:-1]
    total: dict[str, int] = {}
    counts: list[dict[str, int]] = []
    for line in lines[:n]:
        for attempt in range(4):
            try:
                with uproot.open(line.split()[0], timeout=120, handler=HTTPSource) as f:
                    counts = [
                        _count(ev, golden=golden)
                        for ev in f["Events"].iterate(BRANCHES, step_size=500_000, library="ak")
                    ]
                break
            except (OSError, IndexError, http.client.HTTPException) as err:  # the portal's multipart replies come short
                if attempt == 3:
                    raise
                print(f"retry: {err}", flush=True)
                time.sleep(30)
        for c in counts:
            for k, v in c.items():
                total[k] = total.get(k, 0) + v
    for k, v in total.items():
        print(f"{k}: {v} in {n} files, about {round(v * len(lines) / n)} in 2016H")


if __name__ == "__main__":
    main()
