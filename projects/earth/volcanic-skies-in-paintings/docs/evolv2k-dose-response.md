# eVolv2k dose-response test, frozen 2026-12-07

Frozen before any sky colour is set against an eVolv2k dose (`src/painted_skies/eruptions/sulfur_dose_response.py`).

- **Question:** the pooled test asked whether six chosen eruptions redden painted skies. A dose-response test asks it of every ice-core eruption at once: if sulfur in the stratosphere reddens skies, bigger injections should redden them more.
- **Dose:** eVolv2k version 4 (Sigl and Toohey 2024, doi:10.1594/PANGAEA.971968; `dl/evolv2k/evolv2k_v4.tab`, sha256 468deb97903816df…), every eruption 1700–1900. A painting's dose is the summed sulfur injection (Tg S) of eruptions one to three years before its year, the pooled test's after window. Paintings after 1900, which eVolv2k does not cover, are left out.
- **Sample:** every painting in `within_painter.load` (sky mask `clipseg_sky.py`, one named painter), from painters with paintings in at least three distinct years.
- **Statistic:** the slope of sky log R/G on dose after removing each painter's own straight line in year from both, which cancels painter level and drift.
- **Null:** the same slope with every eruption year shifted by k years round the 1700–1900 circle, for every k from −60 to 60 with |k| ≥ 4; one-sided p is the share of shifts with a slope at least as large, counting the observed one. Interval: 2,000 painter bootstrap resamples, seed 20261124.
- **Line:** **pass** (skies redden with dose) if the slope is positive, p < 0.05 and the bootstrap 95% lower bound is above zero; otherwise **fail**. **Void** if fewer than 50 painters have paintings both with and without a dose.
- **Reach:** the run also reports the slope and p with +0.02 and +0.05 log R/G added at Tambora's dose, scaled linearly in dose; these do not change the call.
