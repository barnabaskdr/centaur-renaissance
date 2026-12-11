# Fireballs in the 1920s press: the frozen rule

Frozen in git before any 1920s hit is read, on the author's pick of 22 November 2026 ("Read the 1920s"). Six decades
are counted: 37 primary events in the 1870s, 33 in the 1880s, 48 in the 1890s, 39 in the 1900s, 40 in the 1910s and
10 in the 1930s. The 1930s' 10 came from the narrow query alone, at snippet level in the free tier, while the other
five were read under both queries and a full-text second pass, so the drop after 1920 may be the method and not the
press. This rule asks two questions: does the daily press still give 25-odd events a decade in the 1920s, read the
full way, and so is the 1930s' 10 a reading artefact rather than a fall in the record.

**Reading.** 1920-01-01 to 1929-12-31, in Arcanum by hand in the browser, 100 hits per page, one calendar year at a
time, in two queries run in this order, as the 1900s and 1910s were: first `TEXT=(tűzgömb OR tűzgolyó OR
meteorkő)`, then `TEXT=(meteor OR "égi tünemény" OR aerolit OR hullócsillag) NOT TEXT=(tűzgömb OR tűzgolyó OR
meteorkő)`, whose hits the first query did not return. A year Arcanum refuses as one window is read in shorter
windows, recorded in the search log. First pass over each: every hit at snippet level, into
`out/fireball_<year>_narrow_pass1.tsv` and `out/fireball_<year>_wide_pass1.tsv`, and every wide page is screened a
second time, since the 1910s' first screen dropped items. Second pass, under the author's subscription: every unflagged
sighting whose snippet has a date but no place is opened in full, in a window of a few days around its paper date.
Ball-flagged unplaced sightings are not opened. Shower notes are not events unless one named bright meteor is
described at a named place. A use of the words for fireworks, flares, searchlights, aircraft, films or stage shows is
not a sighting.

**An event, ball lightning, distinct events and territory** are defined exactly as in `docs/fireball_rule_1880s.md`, so
the seven decades are counted alike: `hungary` is a place inside today's borders, `successor` elsewhere in the
pre-1920 kingdom, Croatia-Slavonia and Fiume included, for every year of the decade, the Hungarian-language press of
the successor states included. Events go in `out/fireball_events_1920s.tsv` with the same columns, `wide` in the note
column for a hit the second query alone reached, and `src/press_fireballs/decade_event_count.py out/fireball_events_1920s.tsv` prints
the counts.

**The journal check.** Az Időjárás vols. 24-33 (1920-1929) are fetched from met.hu by `src/press_fireballs/idojaras_fireball_pages.py`
and every page searched, with spaces removed, for its terms, for items headed "Meteor." and for each primary event's
place, as for the 1910s. A primary event is in the journal when an item there reports a sighting at one of its places
within three days of its date.

**The catalogue question.** Every domestic event is checked against the Meteoritical Bulletin Database's entries
for the pre-1920 kingdom's territory dated 1920-1929, read in the author's Chrome, and any event sharing a place and a
year with a catalogued meteorite is recorded with that entry's own date and observed-fall flag.

**Outcome, fixed in advance.**

- **25 or more primary events**: the daily press gives 30-odd a decade from the 1870s to the 1920s, and the 1930s'
  10 is the narrow, snippet-only reading, so the 1930s are reread the full way before any decline is claimed.
- **10 to 24**: the yield falls after the war, with the borders of 1920 shrinking the `hungary` press, and the 1930s
  are still reread the full way before the fall's size is stated.
- **Fewer than 10**: the first kill criterion fires for this decade.
- **Az Időjárás holds three quarters or more of the primary events**: the second kill criterion is met for the
  1920s. Under a quarter: the press is the main record here too.

Prediction: 20 to 45 primary events and Az Időjárás holding under half of them. The decade's raw narrow hit count
(861) is above the 1910s' (713), the post-1920 `hungary` territory is the old kingdom's core where most earlier events
already fell, and Az Időjárás's share rose to a third in the 1910s. Any verdict change is the author's.
