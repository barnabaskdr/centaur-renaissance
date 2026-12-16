# A machine-learning hunt for displaced muon-pair resonances in CMS open data

**Barnabás Kádár**, Independent researcher, United Kingdom  
ORCID: [https://orcid.org/0009-0009-3699-6907](https://orcid.org/0009-0009-3699-6907)  

## Abstract

Long-lived particles could leave pairs of muons that start away from the collision point, and searches for them usually assume a model. I scanned such pairs at 9–50.2 GeV in 8.74 fb⁻¹ of 2016 CMS open data with a machine-learning method that assumes none, and found no significant excess. The largest is a local 1.95σ, where 4.27σ was needed. A rerun on a second 2016 period, designed afterwards, also found nothing. The search is weak. One of its two triggers needs three muons and alone let in about half the pairs, a fact I found only after reading every result. Limits on two simulated benchmarks are indicatively 35–265 times weaker than CMS's own. A second scan, of non-isolated pairs beside a jet, gave a global 3.18σ in one period that the other did not repeat.

## Question

Long-lived particles can leave displaced muon pairs [1], and the CMS and LHCb collaborations, among others, have searched for them with analyses built around benchmark signals [2, 3]. Weak supervision instead trains a classifier to tell a mass window from its neighbours, with no signal model [4, 5]. It has been applied to 2016 CMS open data for prompt muon pairs around the Υ [6], and CMS reports pursuing it on prompt pairs [7]. Searches on 19 October 2026 of arXiv and of the INSPIRE records citing [5] and [6] found no such scan of displaced pairs in data.

## Data and triggers

I used the CMS Run2016H DoubleMuon data [8], 28 files, filtered by the list of validated runs [9], 8.74 fb⁻¹ by the CMS calibration [10]. The pair is the two leading loose muons. They must have pT above 17 and 8 GeV, each a transverse impact parameter |dxy| more than 5 times its error σ, and an angle |Δφ| below 2.0. That leaves 19,273 opposite-sign pairs, the target, and 13,324 same-sign pairs, the control (Figure 1).

Events enter through either of two triggers. `HLT_DoubleMu23NoFiltersNoVtxDisplaced` needs two muons above 23 GeV, each with |dxy| above 0.01 cm [11]. `HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx` needs three muons, one above 15 GeV and two above 5 GeV [12]. The second alone let in 45% of the opposite-sign and 50% of the same-sign pairs at 9–50.2 GeV.

I took it for a two-muon trigger when the scans were frozen, and found the error in CMS's trigger menus after all results were read. The scans were not rerun without it. Their counts stand, but the null says little about two-muon signals too soft or too little displaced for the first trigger.

![Figure 1](fig/fig2_spectrum.png)

**Figure 1.** Mass spectra of the selected pairs. The shaded band spans the signal regions, and dotted lines mark where the Δφ cut begins to remove pairs, at 19.6 GeV for muons of 17 and 8 GeV and at 38.7 GeV for two of 23 GeV.

## Method

The scan follows CATHODE [5], written anew. In each mass window, neural networks (masked autoregressive flows [13]) learn the sideband pairs' total pT and each muon's impact significance and isolation. They generate imitation background inside the window, and boosted decision trees [14] learn to tell it from the window's real pairs. At each of seven classifier cuts a fifth-order polynomial, fitted to the sideband pairs that survive, predicts the count in the window. The significance is the asymptotic one of Cowan et al. [15].

Twenty overlapping windows run from 9–10.6 to 42.6–50.2 GeV. The lowest two hold the Υ and never count. Twenty windows at seven cuts are 140 trials, so a global 3σ needs a local 4.27σ. The rule was frozen before the opposite-sign pairs were scanned.

### AI use

The pipeline and this text were drafted by Claude (Anthropic, Opus 5.5) under my direction, and I checked every fact and number against the run logs. I am responsible for every claim. The session transcripts are not kept.

## Checks

On the selection of Gambhir et al. [6], prompt pairs of non-isolated muons in the same data, the pipeline recovers the Υ at 5.70σ, 114 events against 39.3 ± 7.1. At the cut where they published 5.7σ it gives 5.10σ. This check covers the code alone.

A later check, frozen on 10 December, looked for the J/ψ from B-hadron decays, a known displaced source below the scan's mass range. It stood at a local 63.25σ in 2016H and 58.42σ in 2016G before any classifier cut. The selection and fit therefore see a displaced resonance. The classifier is not tested, since the fit alone finds the peak.

The first frozen version had no Δφ cut, and its same-sign control reached a global 4.5σ at 26.1–30.7 GeV, probably a fit failure, though I did not demonstrate that. The cut was then chosen on same-sign pairs, before the opposite-sign scan. The same-sign rerun, with a highest local 2.49σ outside the Υ, is thus a consistency check and no longer an untuned control.

The fit also predicts too much. Over the eighteen windows outside the Υ, before any classifier cut, opposite-sign counts fall below it by 0.53 standard deviations on average. This was not corrected, and it could hide an excess.

## Result

No opposite-sign window outside the Υ comes near 4.27σ (Figure 2). The largest excess is a local 1.95σ at 17.3–20.4 GeV, 43 events against 25.5 ± 5.8.

![Figure 2](fig/fig1_scan.png)

**Figure 2.** The 20 windows for opposite-sign pairs and the same-sign control, each at the cut that gives its largest excess. Top: observed over expected events, with the fit's ±1σ as a band. Bottom: the local significance of that excess. An open triangle marks a window with a deficit at every cut, shown in the top panel as an open circle at the loosest cut. The dashed line is the local significance that a global 3σ requires, and the shaded windows overlap the Υ states.

A rerun on Run2016G [16], 7.65 fb⁻¹, was designed after this null and frozen before any 2016G spectrum was read. It lowers each significance by a calibration measured on 2016H same-sign pairs. The highest is then a local 2.13σ at 14.7–17.3 GeV, again no candidate. The 17.3–20.4 GeV window sits near 2σ in both charges and both periods. The samples were not combined under a frozen rule, a trigger-efficiency test did not explain the feature, and it remains unexplained.

## What the scan could have found

I planted artificial narrow resonances in the opposite-sign pairs of each period at five masses, under five random seeds, with a grid frozen on 9 December. At 300 selected events every one was found at a global 3σ. At 150 events, all those with |dxy|/σ of 20–200 were found, but those of 5–20 in at most two of five seeds. The planted decays are simplified, and these counts hold only for pairs that already passed a trigger.

The null was then turned into limits on two CMS simulations of a Higgs-like boson H decaying to two long-lived scalars X, one to two muons and the other to two jets [17, 18]. Table 1 gives them at 95% confidence, at the simulated lifetimes only and with no systematic uncertainties. CMS's search constrains a slightly different quantity, so the limits are halved for the comparison. It is indicative only. On 97.6 fb⁻¹, CMS excludes rates 35 to 265 times lower [2, 19].

**Table 1.** Upper limits on two benchmarks, from both periods together.

| m(H), m(X), cτ | This scan, H → XX → 2μ2j | This scan, on CMS's quantity | CMS |
|---|---|---|---|
| 125 GeV, 20 GeV, 130 mm | 60.8 fb | 30.4 fb | 0.41–0.87 fb |
| 200 GeV, 50 GeV, 200 mm | 79.5 fb | 39.8 fb | 0.15–0.27 fb |

Part of the gap is the smaller data set, and part is the price of assuming no model. A classifier trained on the second benchmark's own simulation tightens its limits by a factor of 2.0 to 2.8. At the first benchmark both sit at the smallest size tested, 50 events, so no factor can be given.

## Muon pairs beside a jet

A second scan, frozen on 9 December, kept 2016H pairs of non-isolated muons with a jet of pT above 30 GeV, all from the three-muon trigger. It missed the known Υ, its positive control, so the run was void. Two jet features were hiding the peak. I dropped them, masked the Υ from the sidebands and froze the rule again, on data already read.

On 2016G that version recovered the Υ and crossed its line. The window at 20.40–24.02 GeV held 154 events against 89.1 ± 8.5, a local 4.41σ and a global 3.18σ, neither calibrated. The excess already stood at a local 2.55σ with no classifier cut, which points to the background fit. The same pipeline, frozen again and run on 2016H, found 90 events against 105.0 ± 9.7 at the same cut, where the 2016G excess would add about 74. The 2016H pairs had been read before, so that check is not blind, but it leaves no candidate.

Planted signals of 300 events were found in at least four of five seeds, and of 150 events only at 12 GeV. A plain count of events in each window does nearly as well, so here the method adds little.

## Limits of this work

The scan covers pairs with both muons above about 23 GeV and displaced by more than 0.01 cm, plus whatever a third muon lets in. The 2016G rerun, the benchmark limits, the J/ψ check and the jet-pair scan were all designed after the first null. The 2016H significances are asymptotic and uncalibrated. No common-vertex fit was used, heavy-flavour decays were not studied as a background, and classifier shaping of the mass spectrum was not excluded.

A sharper search would drop the three-muon trigger, correct the fit's bias and fit a common vertex. Even then, CMS's dedicated analysis on more data would reach further for the models it covers. What this scan adds is a first look, without a model, at pairs that analysis was not built for.

## Data and code

This work uses CMS Open Data, released under CC0: Run2016H [8], Run2016G [16] and the simulations [17, 18]. Neither the experiment(s) (CMS) nor CERN endorse any works, scientific or otherwise, produced using these data. The code, logs, frozen rules with their OpenTimestamps proofs, and a 15 MB skim that reruns the scan are on Zenodo [20] and at [github.com/barnabaskdr/centaur-renaissance](https://github.com/barnabaskdr/centaur-renaissance/tree/main/projects/space/lhc-open-data-new-physics).

## References

[1] J. Alimena et al., *Searching for long-lived particles beyond the Standard Model at the Large Hadron Collider*, J. Phys. G 47, 090501 (2020), doi:10.1088/1361-6471/ab4574.

[2] CMS Collaboration, *Search for long-lived particles decaying to a pair of muons in proton-proton collisions at √s = 13 TeV*, J. High Energy Phys. 05, 228 (2023), doi:10.1007/JHEP05(2023)228.

[3] LHCb Collaboration, *Search for A′→μ⁺μ⁻ decays*, Phys. Rev. Lett. 124, 041801 (2020), doi:10.1103/PhysRevLett.124.041801.

[4] E. M. Metodiev, B. Nachman and J. Thaler, *Classification without labels: learning from mixed samples in high energy physics*, J. High Energy Phys. 10, 174 (2017), doi:10.1007/JHEP10(2017)174.

[5] A. Hallin, J. Isaacson, G. Kasieczka, C. Krause, B. Nachman, T. Quadfasel, M. Schlaffer, D. Shih and M. Sommerhalder, *Classifying anomalies through outer density estimation*, Phys. Rev. D 106, 055006 (2022), doi:10.1103/PhysRevD.106.055006.

[6] R. Gambhir, R. Mastandrea, B. P. Nachman and J. Thaler, *Isolating unisolated Upsilons with anomaly detection in CMS open data*, Phys. Rev. Lett. 135, 021902 (2025), doi:10.1103/vvv3-5kkl.

[7] T. A. Vami for the CMS Collaboration, *Model-independent searches and anomaly detection at the CMS experiment*, ICHEP 2026 proceedings, arXiv:2609.31739 (2026).

[8] CMS Collaboration, *DoubleMuon primary dataset in NANOAOD format from RunH of 2016* (/DoubleMuon/Run2016H-UL2016_MiniAODv2_NanoAODv9-v1/NANOAOD), CERN Open Data Portal (2024), doi:10.7483/OPENDATA.CMS.UZD7.Z50M.

[9] CMS Collaboration, *CMS list of validated runs for 13TeV proton-proton collision data taken in 2016*, CERN Open Data Portal, https://opendata.cern.ch/record/14220.

[10] CMS Collaboration, *Precision luminosity measurement in proton-proton collisions at √s = 13 TeV in 2015 and 2016 at CMS*, Eur. Phys. J. C 81, 800 (2021), doi:10.1140/epjc/s10052-021-09538-2.

[11] CMS Collaboration, *Search for long-lived particles decaying to leptons with large impact parameter in proton-proton collisions at √s = 13 TeV*, Eur. Phys. J. C 82, 153 (2022), doi:10.1140/epjc/s10052-022-10027-3.

[12] A. Castaneda on behalf of the CMS Collaboration, *Triggering with displaced muons in CMS*, talk at Triggering Discoveries in High Energy Physics II, Puebla (2018), https://indico.cern.ch/event/659612/contributions/2862494/.

[13] G. Papamakarios, T. Pavlakou and I. Murray, *Masked autoregressive flow for density estimation*, arXiv:1705.07057.

[14] T. Finke, M. Hein, G. Kasieczka, M. Krämer, A. Mück, P. Prangchaikul, T. Quadfasel, D. Shih and M. Sommerhalder, *Tree-based algorithms for weakly supervised anomaly detection*, Phys. Rev. D 109, 034033 (2024), doi:10.1103/PhysRevD.109.034033.

[15] G. Cowan, K. Cranmer, E. Gross and O. Vitells, *Asymptotic formulae for likelihood-based tests of new physics*, Eur. Phys. J. C 71, 1554 (2011), doi:10.1140/epjc/s10052-011-1554-0.

[16] CMS Collaboration, *DoubleMuon primary dataset in NANOAOD format from RunG of 2016* (/DoubleMuon/Run2016G-UL2016_MiniAODv2_NanoAODv9-v2/NANOAOD), CERN Open Data Portal (2024), doi:10.7483/OPENDATA.CMS.ZQS3.LGLP.

[17] CMS Collaboration, *HTo2LongLivedTo2mu2jets, MH 125 GeV, MFF 20 GeV, cτ 130 mm, 13 TeV simulation* (/HTo2LongLivedTo2mu2jets_MH-125_MFF-20_CTau-130mm_TuneCP5_13TeV-pythia8/RunIISummer20UL16NanoAODv9-106X_mcRun2_asymptotic_v17-v2/NANOAODSIM), CERN Open Data Portal (2024), doi:10.7483/OPENDATA.CMS.XS24.EK28.

[18] CMS Collaboration, *HTo2LongLivedTo2mu2jets, MH 200 GeV, MFF 50 GeV, cτ 200 mm, 13 TeV simulation* (/HTo2LongLivedTo2mu2jets_MH-200_MFF-50_CTau-200mm_TuneCP5_13TeV-pythia8/RunIISummer20UL16NanoAODv9-106X_mcRun2_asymptotic_v17-v2/NANOAODSIM), CERN Open Data Portal (2024), doi:10.7483/OPENDATA.CMS.GZ2B.R8BR.

[19] CMS Collaboration, HEPData record for *Search for long-lived particles decaying to a pair of muons in proton-proton collisions at √s = 13 TeV*, version 2, Figures 14 and 15 (2023), doi:10.17182/hepdata.129518.

[20] B. Kádár, *Code, rules and logs for: A machine-learning hunt for displaced muon-pair resonances in CMS open data*, Zenodo (2026), doi:10.5281/zenodo.25104864.
