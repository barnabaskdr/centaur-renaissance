# Fireballs in the 1900s press: the frozen rule

Frozen in git before any 1900s hit is read, on the author's pick of 19 November 2026 ("Read the 1900s next"). Three
decades are counted: 10 primary events in the 1930s, 33 in the 1880s and 48 in the 1890s. The 1900s are the first
decade that Az Időjárás, which begins in 1897, covers in every year, so this rule asks two questions: is 30-odd
events a decade the press's ordinary yield, and does the meteorological journal, read for every year, still hold
only a small share of the press's fireballs.

**Reading.** 1900-01-01 to 1909-12-31, in Arcanum by hand in the browser, 100 hits per page, in two queries run in
this order, as the 1880s and 1890s were: first `TEXT=(tűzgömb OR tűzgolyó OR meteorkő)`, then
`TEXT=(meteor OR "égi tünemény" OR aerolit OR hullócsillag) NOT TEXT=(tűzgömb OR tűzgolyó OR meteorkő)`, whose
hits the first query did not return. A year whose query Arcanum refuses as one window is read in shorter windows,
recorded in the search log. First pass over each: every hit at snippet level. Second pass, under the author's
subscription: every unflagged sighting whose snippet has a date but no place is opened in full, in a window of a
few days around its paper date. Ball-flagged unplaced sightings are not opened. Shower notes are not events unless
one named bright meteor is described at a named place.

**An event, ball lightning, distinct events and territory** are defined exactly as in `docs/fireball_rule_1880s.md`, so
the four decades are counted alike. Events go in `out/fireball_events_1900s.tsv` with the same columns, `wide` in
the note column for a hit the second query alone reached, and `src/press_fireballs/decade_event_count.py
out/fireball_events_1900s.tsv` prints the counts.

**The journal check.** Az Időjárás vols. 4-13 (1900-1909) are fetched from met.hu by `src/press_fireballs/idojaras_fireball_pages.py`
and every page searched, with spaces removed, for its terms and for each primary event's place. A primary event is
in the journal when an item there reports a sighting at one of its places within three days of its date.

**The catalogue question.** Every domestic event is checked against the Meteoritical Bulletin Database's entries
for the historic kingdom's territory dated 1900-1909, and any event sharing a place and a year with a catalogued
meteorite is recorded with that entry's own date and observed-fall flag, as Nagy-Vázsony and Nagy-Borové were.

**Outcome, fixed in advance.**

- **25 or more primary events**: 30-odd a decade is the ordinary yield of the daily press over four decades, and
  the catalogue claim stands at about 130 fireballs the museum record misses.
- **10 to 24**: the yield varies with the decade, and the catalogue is real but uneven.
- **Fewer than 10**: the first kill criterion fires for this decade.
- **Az Időjárás holds three quarters or more of the primary events**: the second kill criterion is met for the
  first decade the journal fully covers, since the press would add little to the journal from 1900 on. Under a
  quarter: the press is the main record even where the journal runs.

Prediction: 25 to 50 primary events, and Az Időjárás holding under a quarter of them. The 1900s query's raw hit
count (873) sits above the 1890s' (733) on a larger corpus, and the journal held none of 1897-1899's 13 primary
events. Any verdict change is the author's.
