"""Dijet and boosted-dijet spectra from one JetHT 2016 NanoAOD file, with per-stage CPU timing."""

import os
import platform
import sys
import time
import zlib

import awkward as ak
import numpy as np
import uproot

path = sys.argv[1]
t0 = time.perf_counter()
a = 1
with open(path, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 24), b""):
        a = zlib.adler32(chunk, a)
print("adler32", format(a & 0xFFFFFFFF, "08x"), "checksum_s", round(time.perf_counter() - t0, 2))
print("host", platform.machine(), platform.platform(), "cpus", os.cpu_count())
f = uproot.open(path)
t = f["Events"]
n = t.num_entries
names = t.keys()
print("events", n, "branches", len(names), "lumis", f["LuminosityBlocks"].num_entries)
print("FatJet branches", [x for x in names if x.startswith("FatJet_")][:60])
hlt = [x for x in names if x.startswith("HLT_PFHT") or x.startswith("HLT_PFJet") or x.startswith("HLT_AK8")]
print("jet triggers present", len(hlt), hlt[:40])

ak4 = ["Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass", "Jet_jetId"]
ak8 = [
    "FatJet_pt",
    "FatJet_eta",
    "FatJet_phi",
    "FatJet_mass",
    "FatJet_msoftdrop",
    "FatJet_tau1",
    "FatJet_tau2",
    "FatJet_jetId",
    "FatJet_btagDDBvLV2",
    "FatJet_particleNet_HbbvsQCD",
]
ak8 = [b for b in ak8 if b in names]
lep = ["Muon_pt", "Muon_eta", "Muon_tightId", "Muon_pfRelIso04_all", "Electron_pt", "Electron_eta", "Electron_cutBased"]
trig = [
    b
    for b in [
        "HLT_PFHT900",
        "HLT_PFHT800",
        "HLT_PFJet450",
        "HLT_AK8PFJet450",
        "HLT_AK8PFJet360_TrimMass30",
        "HLT_AK8PFHT700_TrimR0p1PT0p03Mass50",
    ]
    if b in names
]

t1 = time.perf_counter()
ev = t.arrays(ak4 + ak8 + lep + trig + ["run", "luminosityBlock"])
t_read = time.perf_counter() - t1
print(f"read {len(ak4 + ak8 + lep + trig) + 2} branches, {n} events: {t_read:.2f} s, {1e6 * t_read / n:.2f} us/event")


def mass(p0, p1):
    """Return the invariant mass of two massless jets."""
    px = p0.pt * np.cos(p0.phi) + p1.pt * np.cos(p1.phi)
    py = p0.pt * np.sin(p0.phi) + p1.pt * np.sin(p1.phi)
    pz = p0.pt * np.sinh(p0.eta) + p1.pt * np.sinh(p1.eta)
    e = np.sqrt((p0.pt * np.cosh(p0.eta)) ** 2 + p0.m**2) + np.sqrt((p1.pt * np.cosh(p1.eta)) ** 2 + p1.m**2)
    return np.sqrt(np.maximum(e**2 - px**2 - py**2 - pz**2, 0))


# AK4 dijet: tight ID (bit 2), |eta|<2.5, pT>30, leading two, |delta eta|<1.3
t2 = time.perf_counter()
good = ((ev.Jet_jetId & 2) > 0) & (abs(ev.Jet_eta) < 2.5) & (ev.Jet_pt > 30)
j = ak.zip({"pt": ev.Jet_pt[good], "eta": ev.Jet_eta[good], "phi": ev.Jet_phi[good], "m": ev.Jet_mass[good]})
two = ak.num(j) >= 2
jj = j[two]
j0, j1 = jj[:, 0], jj[:, 1]
mjj = ak.to_numpy(mass(j0, j1))
deta = ak.to_numpy(abs(j0.eta - j1.eta))
t_dijet = time.perf_counter() - t2
print(f"dijet compute: {t_dijet:.2f} s, {1e6 * t_dijet / n:.2f} us/event")
print("events >=2 good AK4", int(ak.sum(two)))
sel = deta < 1.3
print("dijet |deta|<1.3", int(sel.sum()))
if "HLT_PFHT900" in ev.fields:
    ht900 = ak.to_numpy(ev.HLT_PFHT900[two])
    print("of which HLT_PFHT900 fired", int((sel & ht900).sum()))
    # trigger plateau is not established here; report spectrum for all and for HT900
edges = [500, 700, 900, 1100, 1300, 1500, 1700, 2000, 2400, 3000, 4000, 6000, 8000]
h, _ = np.histogram(mjj[sel], bins=edges)
print("mjj (AK4, |deta|<1.3) counts per bin:")
for lo, hi, c in zip(edges[:-1], edges[1:], h, strict=True):
    print(f"  {lo:5d}-{hi:5d} GeV {c:8d}")
print("max mjj", round(float(mjj[sel].max()), 1))

# Boosted dijet per arXiv 2603.23593: two AK8, pT>450, |eta|<2.5, tight ID, msd>55, lepton veto
t3 = time.perf_counter()
fg = ((ev.FatJet_jetId & 2) > 0) & (abs(ev.FatJet_eta) < 2.5) & (ev.FatJet_pt > 450) & (ev.FatJet_msoftdrop > 55)
nfat = ak.sum(fg, axis=1)
muv = ak.sum(ev.Muon_tightId & (ev.Muon_pfRelIso04_all < 0.15) & (ev.Muon_pt > 30) & (abs(ev.Muon_eta) < 2.4), axis=1)
elv = ak.sum((ev.Electron_cutBased >= 3) & (ev.Electron_pt > 15) & (abs(ev.Electron_eta) < 2.5), axis=1)
bsel = (nfat >= 2) & (muv == 0) & (elv == 0)
F = ev[bsel]
fgs = fg[bsel]
msd = F.FatJet_msoftdrop[fgs]
tau21 = (F.FatJet_tau2 / np.maximum(F.FatJet_tau1, 1e-6))[fgs]
t_boost = time.perf_counter() - t3
print(f"boosted compute: {t_boost:.2f} s")
print("boosted-dijet events (2 AK8 pT>450 msd>55, lepton veto)", int(ak.sum(bsel)))
m0 = ak.to_numpy(msd[:, 0])
both = ak.to_numpy((tau21[:, 0] < 0.45) & (tau21[:, 1] < 0.45))
print("  both tau21<0.45", int(both.sum()))
for lo, hi in [(55, 90), (90, 120), (120, 140), (140, 180), (180, 300)]:
    w = (m0 >= lo) & (m0 < hi)
    print(f"  lead msd {lo}-{hi}: all {int(w.sum())}, both tau21<0.45 {int((w & both).sum())}")
tot = time.perf_counter() - t0
print(
    f"total wall {tot:.2f} s; analysis-only (read+compute) {t_read + t_dijet + t_boost:.2f} s = "
    f"{1e6 * (t_read + t_dijet + t_boost) / n:.2f} us/event"
)
