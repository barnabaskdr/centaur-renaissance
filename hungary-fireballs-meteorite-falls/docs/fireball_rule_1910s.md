# Fireballs in the 1910s press: the frozen rule

Frozen in git before any 1910s hit is read, on the author's pick of 21 November 2026 ("Read the 1910s"). Five decades
are counted: 37 primary events in the 1870s, 33 in the 1880s, 48 in the 1890s, 39 in the 1900s and 10 in the 1930s.
The 1910s sit between the 30-odd decades and the 1930s' 10, and four of their years are the war, so this rule asks
two questions: does the daily press still give 25-odd events a decade, and does the drop to the 1930s begin here.

**Reading.** 1910-01-01 to 1919-12-31, in Arcanum by hand in the browser, 100 hits per page, one calendar year at a
time, in two queries run in this order, as the 1870s and 1900s were: first `TEXT=(tűzgömb OR tűzgolyó OR
meteorkő)`, then `TEXT=(meteor OR "égi tünemény" OR aerolit OR hullócsillag) NOT TEXT=(tűzgömb OR tűzgolyó OR
meteorkő)`, whose hits the first query did not return. A year Arcanum refuses as one window is read in shorter
windows, recorded in the search log. First pass over each: every hit at snippet level, into
`out/fireball_<year>_narrow_pass1.tsv` and `out/fireball_<year>_wide_pass1.tsv`. Second pass, under the author's
subscription: every unflagged sighting whose snippet has a date but no place is opened in full, in a window of a few
days around its paper date. Ball-flagged unplaced sightings are not opened. Shower notes are not events unless one
named bright meteor is described at a named place. A wartime use of the words for shells, flares, searchlights or
aircraft is not a sighting.

**An event, ball lightning, distinct events and territory** are defined exactly as in `docs/fireball_rule_1880s.md`, so
the six decades are counted alike: `hungary` is a place inside today's borders, `successor` elsewhere in the
kingdom, Croatia-Slavonia and Fiume included, for every year of the decade, 1919 too. Events go in
`out/fireball_events_1910s.tsv` with the same columns, `wide` in the note column for a hit the second query alone
reached, and `src/press_fireballs/decade_event_count.py out/fireball_events_1910s.tsv` prints the counts.

**The journal check.** Az Időjárás vols. 14-23 (1910-1919) are fetched from met.hu by `src/press_fireballs/idojaras_fireball_pages.py`
and every page searched, with spaces removed, for its terms and for each primary event's place, as for the 1900s. A
primary event is in the journal when an item there reports a sighting at one of its places within three days of its
date.

**The catalogue question.** Every domestic event is checked against the Meteoritical Bulletin Database's entries
for the historic kingdom's territory dated 1910-1919, read in the author's Chrome, and any event sharing a place and
a year with a catalogued meteorite is recorded with that entry's own date and observed-fall flag.

**Outcome, fixed in advance.**

- **25 or more primary events**: 30-odd a decade is the daily press's yield from the 1870s to the 1910s, and the
  drop to the 1930s' 10 comes after 1920.
- **10 to 24**: the yield falls in the 1910s, and the drop to the 1930s begins with the war decade.
- **Fewer than 10**: the first kill criterion fires for this decade.
- **Az Időjárás holds three quarters or more of the primary events**: the second kill criterion is met for the
  1910s. Under a quarter: the press is the main record here too.

Prediction: 15 to 40 primary events, fewer in 1915-1919 than in 1910-1914, and Az Időjárás holding under a quarter of
them. The decade's raw narrow hit count (713) is below the 1900s' (873) on a larger corpus, and wartime papers were
thinner and censored. Any verdict change is the author's.
