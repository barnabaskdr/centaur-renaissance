# Triangulating the best-witnessed bolides: frozen

Frozen on 2026-11-23, after the seven decade tables were final, before any report was reread for a direction.

**Which events qualify.** The pool is every primary event (`territory` `hungary`, `ball` `no`) in the tables the
decade counts used: `out/fireball_events_1870s.tsv` to `out/fireball_events_1920s.tsv` and
`out/fireball_events_1930s_full.tsv`. An event's stations are the distinct settlements its `place` column names
(split on `,`, `;`, `-` and "and"; a county or region name is not a station). Events are ranked by station count,
then by date; the first twelve with at least three stations are the set, whatever their decade. Each station is
geocoded once (OSM Nominatim, the severe-weather geocoder's rule, a miss placed by hand). An event whose two farthest
stations lie under 50 km apart leaves the set and the next one in rank takes its place, since a short baseline cannot
separate bearings.

**What is read.** For each event in the set, Arcanum is searched by hand, no language facet, from the event date to
14 days after, for each station's name beside a meteor word (`meteor`, `tűzgömb`, `tűzgolyó`, `bolid`, `aerolit`,
`hullócsillag`). Every report that places a witness at a station is read in full. Per station it codes: the compass
point (8 points) where the bolide vanished or burst, the compass direction it travelled, its height in the sky where
stated, and whether a detonation was heard. A report giving only "a bright meteor" codes nothing.

**Method.** Each coded vanishing point is a bearing line from its station, carried as a ±22.5° sector. The end point
is the overlap of the sectors; the track is the circular mean of the stated travel directions.

**What counts as a path.** At least two stations with vanishing bearings at least 30° apart, whose sectors overlap
in an area under 2,500 km², and at least two stated travel directions agreeing within 45°. Where a detonation was
heard, the end point must lie within 100 km of every station hearing it; one lying farther fails the path.

**Prediction.** Paths for 3 to 6 of the 12: most reports give a compass point for the sky region, fewer give where the
light vanished.

**After the result.** Whatever the count, the paths join the 1870-1939 catalogue write-up as one table (end-point
area, track, stations), drafted next for the author's review; under two paths, the write-up says the press supports
end points only rarely and lists the coded bearings without areas.
