# Matched quiet windows: the frozen false-positive test

Frozen in git before any of these windows is queried in Arcanum. It measures how often the storm reading (`fulltext_rule.md`, `fulltext_rule_11_40.md`) confirms a Hungarian aurora site on nights when the geomagnetic record says none should be seen there, so the 8 storms with a new site can be read against a measured false-positive rate.

**Windows.** The 24 rows of `data/quiet_windows.yaml`, picked by `src/press_auroras/analysis/quiet_windows.py` (seed 20261208) from the 3-hourly aa series before any query: three per storm that kept a new site (1882-10, 1882-11, 1892-02, 1892-08, 1898-09, 1903-10, 1905-11, 1909-09). Each has a pseudo-onset day D within 45 days of its storm's calendar date, in the storm's year or the one before or after, with the 24-hour running mean of aa (the quantity whose storm maximum is aa*) below 20 nT throughout D−1 to D+5. No window's query range D−1 to D+14 overlaps another's or the range of any of the 40 storms already read. The 2026-10 bulk listing of all 1860–1899 "éjszaki fény" and 1880–1899 "északi fény" hits was tallied by month, and only February 1872 and November 1882 were read from it; none of these windows falls in either month.

**Query.** The storms' own, unchanged: `TEXT=("északi fény" OR "éjszaki fény" OR sarkfény OR "sarki fény") DATE=(D−1--D+14)` in Arcanum ADT, sorted by date, 100 per page, in the author's logged-in browser.

**Reading.** As for the storms. Every hit's snippet is classified with the kinds of `storms_top10_sightings.tsv` (first-hand, probable, uncertain, first-hand or reprint, reprint, foreign, general, figurative), and every hit not plainly foreign, general or figurative on its snippet is opened and read in full, recording place, night, time, sky and colour, and whether it is first-hand.

**Confirmed site.** Unchanged: a place inside the Kingdom of Hungary where the full text puts an observed aurora on a night from D to D+4, reported first-hand rather than reprinted, and not a figurative use. A confirmed site here is a false positive of the method whatever caused it: a fire or sunset glow taken for an aurora, a misdated report, or a real sporadic aurora on a quiet night (Silverman 2003); its cause is recorded but it counts.

**Outcome, fixed in advance.** The false-positive rate is the share of the 24 windows with at least one confirmed site, set against the storms' 8 of 39.

- **Pass** (the storm sites stand clear of noise): at most 1 of 24 windows (4%).
- **Fail** (the reading cannot tell storm nights from quiet ones): 4 or more of 24 (17% or more, near the storms' 21%). The storm sites then need independent confirmation night by night before the paper counts them.
- **Inconclusive:** 2 or 3 of 24.

A window whose query returns no hit counts as a window without a site. If Arcanum access ends before all 24 are read, the windows read so far are reported with the fail line scaled (a fail needs at least one in six of those read, a pass none in the first twelve); fewer than 12 read is void.

**Prediction.** 0 of 24, with 1 possible from a fire glow or a sporadic aurora; quiet windows should mostly return figurative, polar-travel and explainer hits.

Any change in what the paper claims is the author's call.
