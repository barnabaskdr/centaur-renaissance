"""Compressed bytes of an analysis branch subset versus the whole file, from a local NanoAOD file."""

import sys

import uproot

t = uproot.open(sys.argv[1])["Events"]
sets = {
    "dijet+boosted (13 br)": [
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
    ],
    "all Jet_*": [b for b in t if b.startswith("Jet_")],
    "all FatJet_*": [b for b in t if b.startswith("FatJet_")],
}
tot = sum(t[b].compressed_bytes for b in t)
print("events", t.num_entries, "total compressed MB", round(tot / 1e6, 1), "bytes/event", round(tot / t.num_entries))
for k, br in sets.items():
    c = sum(t[b].compressed_bytes for b in br)
    print(f"{k}: {c / 1e6:.1f} MB = {100 * c / tot:.1f}% of file, {c / t.num_entries:.0f} bytes/event")
