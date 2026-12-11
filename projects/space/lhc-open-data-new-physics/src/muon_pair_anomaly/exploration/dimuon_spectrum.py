"""Count events, list branches and compute the opposite-sign dimuon mass spectrum from one NanoAOD file."""

import sys
import zlib

import awkward as ak
import numpy as np
import uproot

path = sys.argv[1]
a = 1
b = 0
with open(path, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 24), b""):
        a = zlib.adler32(chunk, a)
print("adler32", format(a & 0xFFFFFFFF, "08x"))
f = uproot.open(path)
print("keys", f.keys())
t = f["Events"]
print("events", t.num_entries)
names = t.keys()
print("n_branches", len(names))
prefixes = sorted({n.split("_")[0] for n in names})
print("collections", len(prefixes), prefixes)
hlt = [n for n in names if n.startswith("HLT_")]
print("n_HLT_paths", len(hlt))
print("lumi_tree", f["LuminosityBlocks"].num_entries, "runs", np.unique(f["Runs"]["run"].array(library="np")))
ev = t.arrays(
    [
        "Muon_pt",
        "Muon_eta",
        "Muon_phi",
        "Muon_charge",
        "Muon_tightId",
        "Muon_pfRelIso04_all",
        "nMuon",
        "run",
        "luminosityBlock",
        "HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ",
    ]
)
print("runs_in_events", np.unique(ak.to_numpy(ev.run)))
print("lumiblocks", len(np.unique(ak.to_numpy(ev.run) * 100000 + ak.to_numpy(ev.luminosityBlock))))
sel = ev.Muon_tightId & (ev.Muon_pfRelIso04_all < 0.15) & (abs(ev.Muon_eta) < 2.4) & (ev.Muon_pt > 10)
mu = ak.zip({"pt": ev.Muon_pt[sel], "eta": ev.Muon_eta[sel], "phi": ev.Muon_phi[sel], "q": ev.Muon_charge[sel]})
two = ak.num(mu) == 2
m = mu[two]
os_ = (m.q[:, 0] * m.q[:, 1]) < 0
m = m[os_]
lead = m.pt[:, 0] > 20
m = m[lead]
p0, p1 = m[:, 0], m[:, 1]
mass = np.sqrt(2 * p0.pt * p1.pt * (np.cosh(p0.eta - p1.eta) - np.cos(p0.phi - p1.phi)))
mass = ak.to_numpy(mass)
print("events_trigger_fired", int(ak.sum(ev.HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ)))
print("events_exactly2_tight_iso_OS_lead20", len(mass))
for lo, hi, lab in [
    (2.9, 3.3, "Jpsi"),
    (9.2, 10.6, "Upsilon"),
    (60, 120, "Z_window"),
    (120, 1e9, "above120"),
    (300, 1e9, "above300"),
]:
    print(lab, int(((mass > lo) & (mass < hi)).sum()))
zm = mass[(mass > 80) & (mass < 100)]
print("Z_median_80_100", round(float(np.median(zm)), 2))
h, e = np.histogram(np.log10(mass[mass > 1]), bins=40, range=(0, 3))
print("log10_mass_hist_edges_0_3_40bins")
for i in range(40):
    print(f"{10 ** e[i]:8.2f}-{10 ** e[i + 1]:8.2f} {h[i]:7d} " + "#" * int(60 * h[i] / max(h)))
print("max_mass", round(float(mass.max()), 1))
