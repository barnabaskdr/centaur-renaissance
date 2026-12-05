# Fireballs in the 1880s press: the frozen rule

Frozen in git before any 1880s hit is read. The author chose a second decade after the 1930s passed the first kill criterion by one event (`docs/fireball_rule.md`, `probe.md`). This rule re-runs that test on 1880–1889 with the same query, event definition and line, so the two decades are counted alike.

**Reading.** Query `TEXT=(tűzgömb OR tűzgolyó OR meteorkő) AND DATE=(1880-01-01--1889-12-31)`, in Arcanum by hand in the browser, 100 hits per page. First pass: every hit is read at snippet level. Second pass, under the author's subscription as the 1930s second pass was: every unflagged sighting whose snippet has a date but no place is opened in full, in a window of a few days around its paper date. Ball-flagged unplaced sightings are not opened, as they cannot change the primary count.

**An event, ball lightning and distinct events** are defined exactly as in `docs/fireball_rule.md`: a specific sky phenomenon seen at a named place, with a date; the same `ball` flag clauses; one event id for reports within one day in one region, syndicated copies included. A fall with a sighting counts as an event; a stone find with no sighting does not.

**Territory.** `hungary` is a place inside today's borders, the 1930s rule's primary territory, so the two decades' primary counts cover the same ground. `successor` is a place elsewhere in the 1880s Kingdom of Hungary, Croatia-Slavonia and Fiume included. `foreign`, `unplaced` and `none` keep their 1930s meanings.

**Known falls.** The Mócs fall of 3 February 1882 (Kolozs county, `successor`) is one event however many papers carry it. Each event is also checked against the falls the probe's comparison sets list for the decade (Papp's reviews, the 1951 and 1969 catalogues), noted in the event table's note column.

**Outcome, fixed in advance.** Events go in `out/fireball_events_1880s.tsv`, with the 1930s table's columns, and `src/press_fireballs/decade_event_count.py out/fireball_events_1880s.tsv` prints the counts. The first kill criterion is met for the 1880s if fewer than 10 distinct `hungary` events without the `ball` flag have both a date and a place. Prediction: not met, with 10 to 20, since the neighbouring decades' hits per 10,000 "azonban" (17.5 in the 1860s, 8.4 in the 1890s) are above the 1930s' 5.0; the 1880s control was not counted. Any verdict change is the author's.
