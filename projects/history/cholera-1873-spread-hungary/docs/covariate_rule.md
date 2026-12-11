# What carries the Munkács gradient: the frozen rule

Frozen in git before the first fit, on 2026-11-14. The 99-town sample shows onset day rising with straight-line distance from Munkács (rho +0.386, p below 0.001) while distance from Pest orders nothing. This tests whether that gradient is distance itself or one of the things distance stands in for: rail access, river access, or town size.

**Data.** `out/diffusion_1873.tsv` as `build_diffusion.py` writes it, one row per dated, geocoded settlement. No row is added, dropped or re-dated for this test.

**Outcome.** `day`, the onset's days from 1 December 1872, signed, as the file already holds it.

**Covariates, fixed here.** `gc_km_seed`, straight-line kilometres from Munkács. `on_rail_1872`, 1 where a railway open on 31 December 1872 passes within 8 km. `river`, 1 where a Duna or Tisza stem passes within 10 km. `log_pop`, base-ten log of the gazette's `Lakosság száma`, which exists only for the 56 chartered towns of `data/gazette_towns.yaml`.

**Models.** Ordinary least squares by `numpy.linalg.lstsq`, with t statistics from the residual variance and the normal equations; no new dependency. Model A is `day ~ gc_km_seed + on_rail_1872 + river` on all 99 towns. Model B adds `log_pop` on the 56 towns that have one. Both are reported with the simple `day ~ gc_km_seed` fit beside them, so the change in the distance coefficient is readable.

**Outcome, fixed in advance.** Distance carries the gradient if its coefficient in Model A keeps p below 0.01 and its magnitude falls by less than a third against the simple fit. A covariate carries part of it if that covariate's own coefficient reaches p below 0.05 and the distance coefficient's magnitude falls by more than a third when it enters. Prediction: distance survives at p below 0.01 with its coefficient within 20 per cent of the simple fit; rail access takes a negative coefficient of 5 to 20 days and does not reach p below 0.05 at n = 99; river access and town size reach nothing. If instead distance falls below p 0.01 once the covariates enter, the gradient is a proxy for them and the probe's claim narrows to "the north-east was first", with no diffusion mechanism measurable from this sample.
