# Frozen rule: does the Kingdom's non-Magyar press add placed glow nights?

Frozen 2026-12-07, before any glow query was run in the sources below; only their reachability, holdings and file layout were checked. The collection closed on 15 November at 12 placed 1883–84 nights from the Hungarian- and German-language press and the Society's monthly. The note says the Kingdom's Slovak, Romanian, Serbian and Croatian papers were not read and that no German-language paper was searched for 1884. This pass reads what of them is openly reachable, as a census of its own. It never re-scores the 1883 window's frozen line, and its rows go to `data/census_1884.yaml`, not `data/sightings.yaml`, so the closed counts stay as they are.

## Sources, queries and window

Issues dated 1883-11-01 to 1884-04-30, except where noted. `src/krakatoa_glows/census_search.py` runs every query and prints each hit's paper, issue date and context; it runs once, and its log is the pass's record.

- **Slovak (and Czech-language) papers of the Kingdom** in the Slovak National Library's DIKDA (`dikda.snk.sk`, Kramerius 7, public OCR), pages whose issue falls in the window, with three full-text queries:
  - K1 `úkaz* AND (nebi OR nebe OR nebo OR nebeský OR nebeskom OR nebeské OR obloh*)`
  - K2 `(červánk* OR žiar* OR zor*) AND (večer* OR ráno OR západ* OR východ*)`
  - K3 `Krakat* OR Sund*`
- **Romanian:** *Gazeta Transilvaniei* (Brassó), the Kingdom's main Romanian paper. Every issue of 1884-01-01 to 1884-04-30 in the Deva county library's scans, and every issue of the window in the Cluj university library's DSpace (its 1883 run is incomplete), is read through its OCR text layer with the regular expression R1 `fenomen|ceriu|cerul|amurg|aurora|apus\w* soarelui|lumin\S* ro[sș]|ro[sș]e?[aă]?t[ia]|Krakat|Sunda`, case-insensitive.
- **German-language papers of the Kingdom, 1884:** ANNO's search API with the 1883 German rule's H1 and H2 verbatim, issues dated 1884-01-01 to 1884-04-30, keeping only papers published in the Kingdom.
- **Croatian and Serbian:** the Croatian national library's `dnc.nsk.hr` and Matica srpska's `digitalna.bms.rs` timed out from this machine on 2026-12-07. Each is tried once more when the script runs; one still unreachable is recorded as unread, not as empty.

Hits are screened on their context. Verse, fiction, fires, aurorae, foreign places and metaphor are dismissed there; every remaining candidate is read on its page image or full OCR page.

## What counts

A **placed night** is the 1883 window rule's: a calendar night (a dawn dated by its morning) and a named place inside the Lands of the Hungarian Crown in their 1883 borders, the report describing the afterglow, green sun or Bishop's ring. The place is the paper's town unless a correspondent elsewhere is named. A Julian date (marked old style, or paired with a Gregorian one) is converted to Gregorian; a report whose calendar cannot be told is dated as printed and flagged. Croatia-Slavonia's places are tallied apart from the Kingdom proper. Wire copy printed by several papers is one report.

A **new pair** is a placed place-night pair not already in `data/sightings.yaml`. Undated reports, reprints of foreign sightings and daytime halos are recorded uncounted.

## The line, fixed in advance

- **5 or more new pairs, at 3 or more places not in the closed collection:** the census widens materially, and the paper's count becomes Kingdom-wide rather than Hungarian-language.
- **1 to 4 new pairs:** a thin addition; the closed collection stands as the result, with the new pairs as a supplement.
- **None:** the Hungarian- and German-language press carried the Kingdom's record, which the note can then say outright for the sources read.

Prediction: 0 to 3 new pairs. The Slovak and Romanian papers reachable are weeklies or thrice-weekly papers that printed wire copy, and *Gazeta Transilvaniei*'s full 1884 run starts after the November peak.

## Amendment, 2026-12-07

The first run was void: DIKDA refuses a highlight fragment over 120 characters, so the script stopped at its first query before printing any hit. The fragment is now 120 characters and a failure at one source is logged without stopping the others. The queries, sources, window and line are unchanged.

The second run's DIKDA step was void as well, since DIKDA also caps snippets × fragment length at 300 characters; it now asks for two snippets per page. Its Gazeta and ANNO output was set aside unread, and the third run's log is the census.
