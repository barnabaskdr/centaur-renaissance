# Horizon-band test, frozen 2026-12-07

Frozen before any horizon-band colour is set against an eruption (`src/painted_skies/measure/horizon_band.py` measures, `src/painted_skies/eruptions/horizon_tests.py` tests).

- **Question:** the earlier tests read the whole sky in 500 px thumbnails. Zerefos et al. read the sky near the horizon, where a stratospheric veil reddens light most. Does the horizon band, measured at full resolution, show what the whole sky did not?
- **Measure:** the CLIPSeg sky mask of `clipseg_sky.py` (same prompt, cut-off and top-reaching rule), on Commons images at 1280 px and Tate images at Tate's largest public size. The horizon band is, in each image column with at least four sky pixels, the lowest quarter of that column's sky pixels. The value is the median log red-to-green ratio over the band. Images are streamed and dropped.
- **Samples:** every Commons landscape of the earlier tests, one named painter each; and a new museum sample, every Tate oil painting dated 1700–1900 plus the Tate works matched to Zerefos et al. 2007 Table B1, painter from Tate's artist id. A painting needs a sky of at least 5% of the image.
- **Validity check (not a claim):** Spearman's rho of horizon log R/G with Zerefos et al.'s log R/G on the matched works, one-sided permutation p (10,000, seed 20261124); agrees if rho > 0 and p < 0.05; void under 30 works.
- **Test 1, pooled:** the frozen six-eruption painter contrast of `pooled_eruptions.py` (after minus the mean of before and placebo), on horizon log R/G, Commons and Tate together, one-sided sign-flip p.
- **Test 2, dose-response:** the frozen eVolv2k rule of `docs/evolv2k-dose-response.md` (within-painter detrended slope on summed sulfur injection one to three years before, circular shifts, painter bootstrap), on horizon log R/G, Commons and Tate together.
- **Line:** each test is held to α = 0.025 (0.05 split over the two). The horizon band **reddens with eruptions** if either test passes: pooled p < 0.025; or dose slope > 0, shift p < 0.025 and the bootstrap 97.5% lower bound above zero. Otherwise **fail**: the horizon band shows no eruption signal either. Void rules are those of each frozen test (30 painter-eruption pairs, 50 painters at and away from a dose).
- **Reported, not called:** the dose-response on the Tate sample alone, the independent museum check.

## Amendment 2026-12-08: one identity per painter (exploratory)

Written after the frozen tests failed and before this rerun, so its result is exploratory. The frozen run keyed painters as `wd:` Wikidata creators and `tate:` Tate artist ids, so a painter held in both counted twice, a painting held in both could count twice, and the Tate works in Zerefos et al.'s table entered a test of their claim.

- **Painter identity:** a Tate artist whose name, normalised as `referee_checks.py` does (accents stripped, lower case, tokens sorted), equals a label or alias in `out/creator_labels.json` of exactly one Wikidata creator in the Commons rows takes that creator's key.
- **Duplicates:** a Tate work is dropped when its painter, so unified, has a Commons painting of the same year; this drops every possible duplicate and some distinct works.
- **Zerefos et al.'s works:** every Tate accession in `out/zerefos/tate_match.csv` is dropped. The agreement check stays as frozen.
- **Tests and line:** unchanged: pooled and dose-response on Commons and Tate together, each at p < 0.025.
