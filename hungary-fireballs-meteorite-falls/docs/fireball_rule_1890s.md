# Fireballs in the 1890s press: the frozen rule

Frozen in git before any 1890s hit is read, on the row's third-decade step. Two decades are counted: the 1930s
gave 10 primary events and the 1880s, read under both the narrow and the wide query, 37. This rule asks whether
30-odd events a decade is the usual yield of the daily press or the 1880s were unusual, and it brings the
Nagy-Vázsony case inside a frozen window: the iron the world database holds as a find of 1890 sits in the
village over which Budapesti Hírlap reports a bolide on 17 January 1890, a year outside the 1880s rule.

**Reading.** 1890-01-01 to 1899-12-31, in Arcanum by hand in the browser, 100 hits per page, in two queries run
in this order, as the 1880s were: first `TEXT=(tűzgömb OR tűzgolyó OR meteorkő)`, then
`TEXT=(meteor OR "égi tünemény" OR aerolit OR hullócsillag) NOT TEXT=(tűzgömb OR tűzgolyó OR meteorkő)`, whose
hits the first query did not return. First pass over each: every hit at snippet level. Second pass, under
The author's subscription: every unflagged sighting whose snippet has a date but no place is opened in full, in a
window of a few days around its paper date. Ball-flagged unplaced sightings are not opened. Shower notes are
not events unless one named bright meteor is described at a named place.

**An event, ball lightning, distinct events and territory** are defined exactly as in `docs/fireball_rule_1880s.md`,
so the three decades are counted alike. Events go in `out/fireball_events_1890s.tsv` with the same columns,
`wide` in the note column for a hit the second query alone reached, and
`src/press_fireballs/decade_event_count.py out/fireball_events_1890s.tsv` prints the counts.

**The catalogue question.** Every domestic event is checked against the world database's 13 entries for today's
Hungary and the decade's catalogued falls, and any event sharing a place and a year with a catalogued meteorite
is recorded with that entry's own date and observed-fall flag, as the Nagy-Vázsony row was.

**Outcome, fixed in advance.**

- **25 or more primary events**: 30-odd a decade is the ordinary yield of the daily press, the 1880s were not a
  freak, and the probe's claim becomes a press catalogue of a hundred-odd fireballs the museum record misses.
- **10 to 24**: the yield varies with corpus size as the mention rates already suggest, and the catalogue is
  real but smaller than the 1880s promised.
- **Fewer than 10**: the first kill criterion fires for this decade and the 1880s look like a single rich
  decade, which weakens the series claim.
- **A second place-and-year coincidence with a catalogued meteorite**: the Nagy-Vázsony case is a pattern rather
  than a one-off, and the match against the museum catalogues gains a method.

Prediction: 15 to 25 primary events and no second catalogue coincidence. The 1890s mention rate is 8.4 hits per
10,000 occurrences of `azonban` against the 1930s' 5.0 and the 1860s' 17.5, so the decade should fall between the
two already read; the catalogued record for the whole historic kingdom is thin enough that one coincidence in
three decades is what chance allows. Any verdict change is the author's.
