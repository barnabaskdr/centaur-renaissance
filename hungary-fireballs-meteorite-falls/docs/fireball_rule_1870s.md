# Fireballs in the 1870s press: the frozen rule

Frozen in git before any 1870s hit is read, on the author's pick of 20 November 2026 ("Read the 1870s first"). Four
decades are counted: 10 primary events in the 1930s, 33 in the 1880s, 48 in the 1890s and 39 in the 1900s. The 1870s
come before Mócs 1882 and before either fireball journal's run, so this rule asks two questions: does the daily
press still give 25-odd events a decade when it was thinner, and how much of it does Természettudományi Közlöny,
which begins in 1869, already hold.

**Reading.** 1870-01-01 to 1879-12-31, in Arcanum by hand in the browser, 100 hits per page, one calendar year at a
time, in two queries run in this order, as the 1900s were: first `TEXT=(tűzgömb OR tűzgolyó OR meteorkő)`, then
`TEXT=(meteor OR "égi tünemény" OR aerolit OR hullócsillag) NOT TEXT=(tűzgömb OR tűzgolyó OR meteorkő)`, whose
hits the first query did not return. A year Arcanum refuses as one window is read in shorter windows, recorded in
the search log. First pass over each: every hit at snippet level, into `out/fireball_<year>_narrow_pass1.tsv` and
`out/fireball_<year>_wide_pass1.tsv`. Second pass, under the author's subscription: every unflagged sighting whose
snippet has a date but no place is opened in full, in a window of a few days around its paper date. Ball-flagged
unplaced sightings are not opened. Shower notes are not events unless one named bright meteor is described at a
named place.

**An event, ball lightning, distinct events and territory** are defined exactly as in `docs/fireball_rule_1880s.md`, so
the five decades are counted alike: `hungary` is a place inside today's borders, `successor` elsewhere in the
kingdom, Croatia-Slavonia and Fiume included. Events go in `out/fireball_events_1870s.tsv` with the same columns,
`wide` in the note column for a hit the second query alone reached, and `src/press_fireballs/decade_event_count.py
out/fireball_events_1870s.tsv` prints the counts.

**The journal check.** Természettudományi Közlöny is searched in Arcanum narrowed to its
collection with `meteor OR tűzgömb OR tűzgolyó OR "égi tünemény"` over the decade, as the 1890s were, every hit
read in the result list and every hit naming a place opened. A primary event is in the journal when an item there
reports a sighting at one of its places within three days of its date. Az Időjárás does not exist yet.

**The catalogue question.** Every domestic event is checked against the Meteoritical Bulletin Database's entries
for the historic kingdom's territory dated 1870-1879, read in the author's Chrome, and any event sharing a place and
a year with a catalogued meteorite is recorded with that entry's own date and observed-fall flag.

**Outcome, fixed in advance.**

- **25 or more primary events**: 30-odd a decade is the daily press's yield back to the 1870s, and the catalogue
  spans five decades.
- **10 to 24**: the yield falls with the thinner press, and the 1870s join the catalogue as a sparser decade.
- **Fewer than 10**: the first kill criterion fires for this decade, and the catalogue starts in 1880.
- **Természettudományi Közlöny holds three quarters or more of the primary events**: the second kill criterion is
  met for the 1870s. Under a quarter: the press is the main record here too.

Prediction: 15 to 35 primary events, and the journal holding under a quarter of them. The 1860s ran 17.5 hits per
10,000 "azonban" against the 1890s' 8.4, so the term rate was high, but the press was smaller and fewer local
papers ran; 1882-1883 gave the 1880s' densest years. Any verdict change is the author's.
