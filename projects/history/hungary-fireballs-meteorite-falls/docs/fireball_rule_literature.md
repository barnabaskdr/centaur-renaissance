# Is the press catalogue already published? The last two kill tests, frozen

Frozen on 2026-11-23, after seven decades (1870-1939) were counted and before any source below is read.

**Searches.** (1) `projects/research/src/lit.py` against OpenAlex and Crossref, each query in English and, where the API
takes it, Hungarian: "historical fireball catalogue Hungary", "fireball newspaper reports Hungary 19th century",
"meteorite fall Carpathian Basin historical", "tűzgömb észlelések történeti", and author Papp Gábor on meteorites.
(2) MCSE's *Meteor* (the Hungarian amateur astronomers' monthly), in Arcanum and EPA as each holds it, for
`TEXT=(tűzgömb OR tűzgolyó) AND TEXT=(korabeli OR újság OR sajtó OR régi)` over every year held. (3) Tokody and Dudich
1951 in Arcanum, Hungaricana and the national library catalogue, read if any holds it. Every hit is logged in
`searches.yaml` and any work relied on in `literature.yaml`.

**Outcome, fixed in advance.**

- **Third kill criterion met** if a published work lists Hungarian fireballs or falls drawn from the period press for at
  least one whole decade of 1870-1939. That goes to the author as a kill card.
- **Second kill criterion met** if the works found, with Az Időjárás and the catalogues, hold three quarters or more of
  any decade's primary events. Under that, the press catalogue is new for that decade.
- **Neither met**: the catalogue is unpublished, and each work found is recorded with the events it shares with ours.
