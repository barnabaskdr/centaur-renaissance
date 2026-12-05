# Fireballs in the 1930s press, reread the full way: the frozen rule

Frozen in git before any hit of this reread is read, as the 1920s outcome requires ("the 1930s are still reread the
full way before the fall's size is stated"). Seven decades are counted: 37 primary events in the 1870s, 33 in the
1880s, 48 in the 1890s, 39 in the 1900s, 40 in the 1910s, 15 in the 1920s, all read under both queries with a
full-text second pass, and 10 in the 1930s from the narrow query alone, read at snippet level in the free tier with
its 12 unplaced sightings opened afterwards. This rule asks one question: read the same way as the 1920s, how many
primary events do the 1930s give, and so how large is the fall after 1920?

**Reading.** 1930-01-01 to 1939-12-31, in Arcanum by hand in the browser, 100 hits per page, one calendar year at a
time, in two queries run in this order, as the 1920s were: first `TEXT=(tűzgömb OR tűzgolyó OR meteorkő)`, then
`TEXT=(meteor OR "égi tünemény" OR aerolit OR hullócsillag) NOT TEXT=(tűzgömb OR tűzgolyó OR meteorkő)`. The narrow
query is read afresh, not taken from the 2026-11-07 reading, so both decades are read alike. A year Arcanum refuses as
one window is read in shorter windows, recorded in the search log `docs/searches-1930s.yaml`. First pass over each: every
hit at snippet level, into `out/fireball_<year>_narrow_pass1.tsv` and `out/fireball_<year>_wide_pass1.tsv`, and every
wide page is screened a second time. Second pass, under the author's subscription: every dated, unflagged sighting with
no place or a doubtful one is opened in full, in a window of a few days around its paper date. Ball-flagged unplaced
sightings are not opened. Shower notes are not events unless one named bright meteor is described at a named place.
A use of the words for fireworks, flares, searchlights, aircraft, films, stage shows, cinemas or companies is not a
sighting.

**An event, ball lightning, distinct events and territory** are defined exactly as in `docs/fireball_rule_1880s.md`:
`hungary` is a place inside today's borders, `successor` elsewhere in the pre-1920 kingdom, Croatia-Slavonia and
Fiume included, for every year of the decade, whatever its sovereignty after November 1938. Events go in
`out/fireball_events_1930s_full.tsv` with the same columns, `wide` in the note column for a hit the second query alone
reached; the 2026-11-07 table `out/fireball_events_1930s.tsv` stays as it is, for comparison.
`src/press_fireballs/decade_event_count.py out/fireball_events_1930s_full.tsv` prints the counts.

**The journal check.** Az Időjárás vols. 34-43 (1930-1939) are fetched from met.hu by `src/press_fireballs/idojaras_fireball_pages.py`
and searched as for the 1920s. A primary event is in the journal when an item there reports a sighting at one of its
places within three days of its date.

**The catalogue question.** Every domestic event is checked against the Meteoritical Bulletin Database's entries for
the pre-1920 kingdom's territory dated 1930-1939, read in the author's Chrome, and any event sharing a place and a year
with a catalogued meteorite (Kisgyőr 1932 among them) is recorded with that entry's own date and observed-fall flag.

**Outcome, fixed in advance.**

- **25 or more primary events**: the 1930s are back at the pre-war press yield, so the 1920s' 15 is a post-war dip,
  not a lasting fall, and the catalogue covers 1870-1939 at about the pre-war rate.
- **10 to 24**: the fall after 1920 holds, and its size is stated as the mean of the 1920s and 1930s against the
  1870s-1910s mean of 39.4 primary events a decade.
- **Fewer than 10**: the press record thins further, and the first kill criterion fires for the decade.
- **Az Időjárás holds three quarters or more of the primary events**: the second kill criterion is met for the 1930s.
  Under a quarter: the press is the main record here too.
- **Beside the outcome**: how many of the 2026-11-07 reading's 10 events this reading finds, and how many new events
  the wide query alone gives.

Prediction: 15 to 30 primary events, of which the 2026-11-07 reading's 10 are a subset, and Az Időjárás holding under
half. The narrow query's raw count (1,192) is above the 1920s' (861), and in the 1880s the wide query multiplied the
narrow one's yield several times. Any verdict change is the author's.
