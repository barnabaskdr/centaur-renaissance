"""Time reading a branch subset of one remote JetHT NanoAOD file over HTTPS, without downloading the whole file."""

import sys
import time

import uproot
import uproot.source.http

url = sys.argv[1]
br = [
    "Jet_pt",
    "Jet_eta",
    "Jet_phi",
    "Jet_mass",
    "Jet_jetId",
    "FatJet_pt",
    "FatJet_eta",
    "FatJet_phi",
    "FatJet_msoftdrop",
    "FatJet_tau1",
    "FatJet_tau2",
    "FatJet_jetId",
    "HLT_PFHT900",
]
t0 = time.perf_counter()
f = uproot.open(url, timeout=120, handler=uproot.source.http.HTTPSource)
t = f["Events"]
n = t.num_entries
comp = sum(t[b].compressed_bytes for b in br)
total = sum(t[b].compressed_bytes for b in t)
print(
    "events", n, "branch-subset compressed MB", round(comp / 1e6, 1), "all-branch compressed MB", round(total / 1e6, 1)
)
ev = t.arrays(br, entry_stop=300000)
dt = time.perf_counter() - t0
print(f"streamed {len(br)} branches for 300000 events in {dt:.1f} s")
