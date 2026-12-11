# Settlement onsets from county returns: the frozen rule

Frozen in git before any hit is read, on 2026-11-14. It tests whether the county returns printed in county-seat papers multiply the onset sample enough for a diffusion fit, after 50 towns from the narrative press left no detectable distance gradient.

**Hits.** Arcanum Újságok under the author's subscription, by hand in his browser, the query `TEXT=("kiütése napja" OR "kiütés napja") AND DATE=(1873-01-01--1874-06-30)`, 46 hits, read in result order. The phrase is the per-settlement field of an official return ("the day the disease broke out"), so the query is aimed at the tabulated series, not at narrative reports. Every hit's snippet is read; a hit whose snippet shows a return is opened and read in full.

**Onset.** As `docs/onset_rule.md`: a stated day is grade A, a stated part of a month grade B. A return's "kiütése napja" column is a stated day and is grade A. A place already in `out/onsets_1873.tsv` keeps its earliest date of its best grade, and a return that contradicts an earlier press date is recorded with the return's date, since the return is the authority's own.

**Place.** The settlement must lie in the 1873 Kingdom of Hungary with Transylvania, not Croatia–Slavonia. A return's county heading settles a name shared with another settlement; a name that the heading cannot settle is recorded with `ambiguous` and is not geocoded by hand without a second article naming its district.

**Record.** Every settlement onset the returns give goes into `out/onsets_1873.tsv` in the existing shape, with the paper, issue date, page and a one-line paraphrase naming the return. `searches.yaml` takes the query row. Then `geocode_onsets.py` and `build_diffusion.py` are re-run and the join's rank tests are reported again on the enlarged sample.

**Outcome, fixed in advance.** The returns are worth harvesting if they add at least 20 new dated settlements, which would take the sample past 70 and the on-network subset past 35. Prediction: the 46 hits hold 8 to 15 distinct returns, most of them Kolozs, Bihar and Upper Hungary counties, and add 30 to 80 settlements; the lag-against-rail-distance statistic keeps its positive sign and reaches p below 0.05 on the enlarged sample. If fewer than 20 settlements are added, the press route is exhausted at about 50 towns and the probe's next source is the county archives' own sanitary files, which no session can read.
