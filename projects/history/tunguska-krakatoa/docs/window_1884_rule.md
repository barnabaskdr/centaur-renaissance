# Frozen rule: how far into 1884 did Hungary keep seeing the glow?

Frozen 2026-11-14, before any 1884 query was run. The 1883 window closed at 31 December and has cleared its line at 11 placed nights, but the afterglows ran on into 1884: Természettudományi Közlöny's January issue dates the Herény spectrum to 5 December and says the phenomenon stopped with the cold of 6 December, while a Sopron report of 6 February 1884 shows it back. This pass asks how long the Kingdom kept reporting it.

## Source and queries

Arcanum Újságok under the subscription, issues dated 1884-01-01 to 1884-04-30, with the 1883 window's Hungarian query carried over verbatim in ADT's own syntax, `TEXT=(légtünemény OR esthajnal OR derengés OR "veres ég" OR "vörös ég") AND DATE=(1884-01-01--1884-04-30)`, and a second query for the wording the 1883 reports actually used: `TEXT=("fénytünemény" OR "égi tünemény" OR alkonypír) AND DATE=(1884-01-01--1884-04-30)`. The bare `A OR B AND DATE=(…)` form silently drops the date filter, so both queries keep the explicit `TEXT=(…)`. Természettudományi Közlöny's 1884 volume is read where its own index entries for the glow point. Hits are screened on their snippets and every candidate opened in full; verse, fiction, fires, aurorae and metaphor are dismissed unopened.

## What counts

A **placed 1884 night** is defined exactly as in the 1883 window rule: a calendar night plus a named place inside the Kingdom, the report describing the afterglow, green sun or Bishop's ring. A night already counted in 1883 is not counted again. Records go to `data/sightings.yaml` with the 1884 issue date, and each is marked in its note as belonging to this extension rather than to the frozen 1883 window, so the 11 nights of the 1883 result stay separable.

## The line, fixed in advance

This pass cannot fire or clear a kill criterion: both are stated over one window, and 1883's is already cleared. Its result is the **last placed night in the Kingdom** and the count of placed 1884 nights, which is what an ESWD-style entry or a note on the aerosol's residence time would need.

- **5 or more placed 1884 nights, the last in February or later**: the Hungarian record covers the glow's decay and not just its peak, and the catalogue's claim widens from a November arrival to a four-month passage.
- **1 to 4**: the press lost interest after the November peak, and 1884 is a footnote to the 1883 window.
- **None**: the phenomenon, or its reporting, ends with 1883 in Hungary, which is itself the dating result.

Prediction: 2 to 6 placed nights, the last in February. Novelty fades from a newspaper faster than aerosol from the stratosphere, and the February Sopron report already looks like a straggler rather than a series.
