# Window and turn-on test: frozen rule, 2026-12-11

Question: is the near-2σ excess in displaced window 8 (SR 17.32–20.40 GeV), seen in all four displaced samples (2016H and 2016G, opposite and same sign), trigger sculpting the quintic sideband fit cannot follow? The Δφ < 2.0 cut puts a kinematic shoulder at 2·√(17·8)·sin(1) = 19.6 GeV, inside that SR, and the 23 GeV leg of `HLT_DoubleMu23NoFiltersNoVtxDisplaced` turns on across the low sideband. Jet-pair window 10 (SR 20.40–24.02 GeV, 2016H opposite sign, `HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx` only) is refitted the same way and reported, outside the verdict.

Frozen before any tag-and-probe efficiency is read. The four displaced window-8 spectra and the jet-pair window-10 spectrum were read earlier, so this test is post hoc on those spectra; only the turn-on is new data.

## Turn-on measurement

- Data: SingleMuon Run2016H NanoAOD, record 30563, golden JSON, events firing `HLT_IsoMu24` or `HLT_IsoTkMu24` with at least two loose muons over 5 GeV (`skims/tag_probe_skim.py`).
- Pairs: the two leading loose muons, opposite sign, mass 81–101 GeV.
- Tag: tight ID, pT > 27 GeV, relative isolation < 0.15, |η| < 2.4. Each muon in turn may be the tag.
- Probe: the other muon, binned in pT at 8, 10, …, 30, 35, 40, 50, 80, 200 GeV.
- Efficiency: the fraction of tag-probe pairs whose event fired the path set: the OR of both displaced paths for the displaced windows, `HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx` alone for the jet-pair window.
- Per-leg efficiency: the bin's event efficiency divided by the square root of the event efficiency for probes above 40 GeV (tag and probe both on their plateau), clipped to [0.001, 1]. An event's efficiency is the product of its two muons' leg efficiencies.

## Refit

For each sample, the window's events after its frozen cuts (displaced: `displaced_scan.CUTS`, |Δφ| < 2.0; jet-pair: `jet_pair_scan.CUTS`, its trigger, |Δφ| < 2.0, the Υ mask from `choice.json`):

1. Plain background b₀: the frozen quintic sideband fit (`cathode._sr_bkg`) on the observed masses.
2. Turn-on background b₁: the same fit on the efficiency-corrected spectrum (each event weighted 1/ε, realised as the mean of 20 Poisson resamplings scaled back), then multiplied by the SR events' mean efficiency, Σn/Σ(1/ε).
3. r = b₁/b₀. The logged best row (n, b, σ_b) of each sample becomes (n, r·b, r·σ_b) and its local Z is recomputed with the frozen `cathode._z`. The rows: 2016H from `out/scan2_{os,ss}.log` window 8; 2016G the best FPR < 1 row of `out/run2016g/{os,ss}.jsonl` window 8; jet-pair the best row of `out/upsilon_diag/confirm_os_2016H.jsonl` window 10.

Applying the inclusive ratio to the CATHODE working point assumes the turn-on distorts the selected and inclusive spectra alike; a pass therefore shows the turn-on can account for the excess, not that it does at every working point.

## Verdict

- **Pass** (sculpting explains it): every one of the four displaced samples has rescaled local Z < 1.0.
- **Fail**: any displaced sample keeps rescaled local Z ≥ 1.0. The excess then stays an unexplained systematic, and the null stands as it is.
- **Inconclusive**: any probe-pT bin from 15 to 30 GeV, for either path set, holds fewer than 50 probes.

The Δφ shoulder at 38.7 GeV (2·23·sin 1) lies above window 8 and is not tested here. The turn-on's effect on the injection reach is a separate step after this verdict.

Code: `src/muon_pair_anomaly/skims/tag_probe_skim.py`, `src/muon_pair_anomaly/trigger/turn_on_refit.py`; output `out/turn_on/`.
