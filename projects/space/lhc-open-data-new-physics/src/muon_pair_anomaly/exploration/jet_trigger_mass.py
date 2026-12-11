"""Per leading-jet soft-drop-mass bin, which 2016 jet triggers fire in the arXiv 2603.23593 boosted-dijet selection."""

import sys

import awkward as ak
import numpy as np
import uproot

t = uproot.open(sys.argv[1])["Events"]
names = set(t.keys())
nomass = ["HLT_PFHT900", "HLT_PFHT800", "HLT_PFJet450", "HLT_AK8PFJet450", "HLT_AK8PFJet500"]
mass = ["HLT_AK8PFJet360_TrimMass30", "HLT_AK8PFHT700_TrimR0p1PT0p03Mass50", "HLT_AK8PFHT650_TrimR0p1PT0p03Mass50"]
nomass = [b for b in nomass if b in names]
mass = [b for b in mass if b in names]
print("no-mass triggers", nomass)
print("mass-threshold triggers", mass)
br = [
    "FatJet_pt",
    "FatJet_eta",
    "FatJet_msoftdrop",
    "FatJet_jetId",
    "FatJet_tau1",
    "FatJet_tau2",
    "Muon_pt",
    "Muon_eta",
    "Muon_tightId",
    "Muon_pfRelIso04_all",
    "Electron_pt",
    "Electron_eta",
    "Electron_cutBased",
]
ev = t.arrays(br + nomass + mass)
fg = ((ev.FatJet_jetId & 2) > 0) & (abs(ev.FatJet_eta) < 2.5) & (ev.FatJet_pt > 450) & (ev.FatJet_msoftdrop > 55)
muv = ak.sum(ev.Muon_tightId & (ev.Muon_pfRelIso04_all < 0.15) & (ev.Muon_pt > 30) & (abs(ev.Muon_eta) < 2.4), axis=1)
elv = ak.sum((ev.Electron_cutBased >= 3) & (ev.Electron_pt > 15) & (abs(ev.Electron_eta) < 2.5), axis=1)
sel = ak.to_numpy((ak.sum(fg, axis=1) >= 2) & (muv == 0) & (elv == 0))
m0 = ak.to_numpy(ak.firsts(ev.FatJet_msoftdrop[fg]))[sel]
nm = np.zeros(len(ev), bool)
mm = np.zeros(len(ev), bool)
for b in nomass:
    nm |= ak.to_numpy(ev[b])
for b in mass:
    mm |= ak.to_numpy(ev[b])
nm, mm = nm[sel], mm[sel]
print(
    "selected",
    int(sel.sum()),
    "no-mass fired",
    int(nm.sum()),
    "only mass-threshold fired",
    int((mm & ~nm).sum()),
    "neither",
    int((~mm & ~nm).sum()),
)
print("lead msd bin | events | frac no-mass trigger | frac only mass-threshold | frac neither")
for lo in range(55, 305, 25):
    w = (m0 >= lo) & (m0 < lo + 25)
    k = int(w.sum())
    if k:
        print(
            f"{lo:4d}-{lo + 25:4d} | {k:5d} | {nm[w].mean():.3f} | {(mm & ~nm)[w].mean():.3f} | {(~mm & ~nm)[w].mean():.3f}"
        )
