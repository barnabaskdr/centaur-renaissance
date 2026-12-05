# Fireballs in the 1930s press: the frozen rule

Frozen in git before the reading past the first twenty hits. It tests the first kill criterion: "a decade's reading yields fewer than about 10 distinct domestic events with a date and a place".

**Reading.** Query `tűzgömb OR tűzgolyó OR meteorkő`, `DATE=(1930-01-01--1939-12-31)`, in the Arcanum free tier, by hand in the browser, one results page at a time. Every hit the free tier shows is read at snippet level. If the free tier stops showing hits, the reading stops there and the shortfall is reported. Nothing behind the subscription is read.

**An event** is a report of a specific sky phenomenon seen at a named place, with a date: the sighting's date if given, or the paper's date when the snippet says it was recent. Foreign meteorite news, explanations, fiction, military fire, folk apparitions, hoaxes and stone finds with no sighting are not events.

**Territory.** Each event is `hungary` (a place inside the country's 1930s borders), `successor` (a place in the lost territories) or `foreign`. Only `hungary` meets "domestic" in the primary count. `hungary` plus `successor` is reported as a secondary count, as the earlier sample's four events included a Romanian one.

**Ball lightning.** An event is flagged `ball` if the snippet has a storm, thunder or lightning (`zivatar`, `vihar`, `villám`, `gömbvillám`), or the object entered a building or rolled along the ground, or lasted for minutes.

**Distinct.** Reports in `out/fireball_events_1930s.tsv` share an event id when their dates are within one day and their places lie in one region. Syndicated copies are one event. The Szentes report of 3 April 1935 is one event with the Orosháza–Kompolt fireball, as the record already assumes.

**Outcome, fixed in advance.** The criterion is met, so the probe's kill case holds, if fewer than 10 distinct `hungary` events without the `ball` flag have both a date and a place. `src/press_fireballs/decade_event_count.py out/fireball_events_1930s.tsv` prints the counts from the event table; flagged and secondary counts are reported beside the primary one. Any verdict change is the author's.
