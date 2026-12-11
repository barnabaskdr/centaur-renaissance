# County onsets from the gazette's Kimutatás: the frozen rule

Frozen before page 412 is read, on 2026-12-10. The 99-town sample puts onset +0.325 days later per km from Munkács (Model A, p 0.0009). This tests that gradient out of sample on the county rows that follow the town rows in the same ministry table, *Budapesti Közlöny Melléklapja*, 28 December 1873 (7/52), page 412, none of which any fit has used.

**Transcription.** Every county (*vármegye*, *szék*, *vidék*) row on page 412 is transcribed from the page image into `data/gazette_counties.yaml`, in the shape of `data/gazette_towns.yaml`: `county`, `printed` (the "A betegség kiütése napja" fraction as set), `onset` (months 10-12 read as 1872, 1-9 as 1873) and `ceased`. A row whose date cannot be read is kept with `onset: null`, never guessed. Croatia-Slavonia and the Military Frontier, if printed, are kept but left out of the fit, as the town sample has no row there.

**County point, fixed here.** The county seat as of 1873, geocoded by the same route as the towns (`geocode_onsets.py`, settlement name and county), not a centroid: no 1873 county boundary file is in hand, and a seat is where a county physician first reported from. `gc_km_seed` is straight-line km from Munkács to the seat. `seat_rail` is 1 where a railway open on 31 December 1872 passes within 8 km of the seat, computed by `build_diffusion.py`'s rule.

**Outcome.** `day`, the county onset's days from 1 December 1872, signed.

**Models.** OLS as in `docs/covariate_rule.md`: the simple `day ~ gc_km_seed` and `day ~ gc_km_seed + seat_rail` on every dated county.

**Control (void if it fails).** A county's printed onset is its first case anywhere, so it should not fall after the earliest dated gazette town of that county. If more than 20 per cent of counties with both a dated row and a dated town in `data/gazette_towns.yaml` have the county onset later by over 7 days, the column does not mean what this rule assumes, and the test is void.

**Decision, fixed in advance.** Pass: the simple fit's distance coefficient is positive with p below 0.05. Fail: p at or above 0.05, or a negative coefficient. Prediction: pass, with the coefficient between +0.15 and +0.50 days per km and the county onsets earlier than the town fit's line (mean residual against `day = 99.933 + 0.275 × km`, the 99-town simple fit, below zero), since a county reports its first village before its towns; `seat_rail` takes a negative coefficient and does not reach p below 0.05. A pass replicates the front on units the town fit never saw; a fail confines the gradient to the 99-town sample. County units cannot separate rail from road (kill criterion two), so no channel claim rests on `seat_rail`. Pászka 2024's counts of villages hit per county are not part of this test; any use of them is exploratory.
