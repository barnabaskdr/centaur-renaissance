# Reading rules for the 1883 press (copied from probe.md, where each was committed before the reads it governs)

The two Arcanum queries Q1 and Q2 were first run on 2026-11-02 for a snippet-level read of the same window (Q1 51 hits, Q2 72); the rule below was frozen on 2026-11-13, after that snippet read, and committed with the first four Váczi Közlöny rows already read in full.

## Reading rule, 1883 Hungarian-language press (frozen 2026-11-13, committed with the first four rows)

- Window: the 1883 afterglows, issues dated 1883-11-01 to 1883-12-31. Queries: Q1 `égbolt OR alkonypir OR "világos éjszak"` (the snippet probe's) and Q2 `"északi fény" OR "égi tünemény" OR alkonypír OR "esti pir" OR "vörös fény"`; every hit of both is opened in full under the subscription and read by hand.
- A placed night is one evening or morning date, worked out from the article's own day words against the issue date, on which the article reports the afterglow seen at a named place inside the Kingdom of Hungary. "Nálunk", "városunkban" or an unplaced local report counts as the paper's town; a relayed report from another place counts for that place; foreign places are logged but not counted.
- Wire copies and repeats are merged on (place, night). Each record goes to `data/sightings.yaml` with paper, issue date, page, night, place, time, sky direction and colours.
- The first kill criterion below is applied to the number of distinct nights carrying at least one placed report; the distinct (place, night) count is recorded beside it.

## Reading rule for the German-language press, 1883 (frozen 2026-11-14, before any German 1883 query was run)

- Source: German-language papers published in the Kingdom of Hungary (Pester Lloyd, Neues Pester Journal, Pressburger Zeitung, Oedenburger Zeitung, Agramer Zeitung, Temesvarer Zeitung, Kronstädter Zeitung and any other the queries return), issues dated 1883-11-01 to 1883-12-31, in Arcanum under the subscription and in ANNO. Queries: H1 `Dämmerungserscheinung* OR Himmelserscheinung* OR Purpurgluth OR Purpurlicht` and H2 `Abendröthe OR Morgenröthe OR Himmelsröthe OR "rothes Licht" OR "rothe Licht"`, each ANDed with the date range. Corrected 2026-11-14, before any hit was read: the first draft used the modern -röte spelling, which 1883 print does not carry, so every H2 term returned 0 in ANNO against 30 for `Abendröthe`. Every hit in a paper of the Kingdom is opened in full; hits in Austrian, Bohemian or German papers are skipped, and verse, fiction or fires may be dismissed on the snippet.
- A placed night is defined exactly as in the 1883 window rule, the day-word dating and the "nálunk" clause included. Nights already counted are not counted again; each new record goes to `data/sightings.yaml` with paper, issue date, page, night, place, time, direction and colours.
- Line: the 1883 window clears its kill criterion only at 10 or more distinct placed nights. It stands at 9, so one new night suffices. Prediction: 0 to 2 new nights, since the German papers of 1908 carried only wire copy.
- Deviation, carried over from the 1908 German rule: ANNO's reading view and OCR text endpoint sit behind a Cloudflare check, so ANNO hits are listed through its search API (`src/krakatoa_glows/anno_hit_search.py`) and read from their pages' IIIF crops, and H1 and H2 run over the whole of ANNO with only the Kingdom's papers kept.

## Reading rule for the wide 1883 query (frozen 2026-11-14, before the query was run)

- Source: Arcanum Újságok under the subscription, issues dated 1883-11-01 to 1883-12-31, the same window as Q1 and Q2. Query Q3: `légtünemény OR esthajnal OR derengés OR "veres ég" OR "vörös ég"`, the words a local afterglow report could use that Q1 and Q2 do not carry.
- The hits are screened on their snippets for a sky word, as the 1908 Q3 pass was, and every candidate is opened in full. A snippet that is plainly verse, fiction, a fire or an unrelated red light is dismissed unopened.
- A placed night is defined exactly as in the 1883 window rule. Nights already counted are not counted again; each new record goes to `data/sightings.yaml`.
- Line: unchanged. The 1883 window clears its kill criterion at 10 or more distinct placed nights and stands at 9, so one new night suffices. Prediction: 0 to 2 new nights, since Q1 and Q2 already caught the national roundups.

## Decided while reading or at revision (not frozen in advance)

- A report that a glow was seen "since" a date fixes only that date unless it names the nights after it.
- Observations printed only in foreign journals (Nedanócz, Konkoly) fall outside the sources read and are not counted.
- Daytime halos and Bishop's rings are recorded but not counted, although the 1884 rule (`docs/window_1884_rule.md`) names Bishop's rings among reports to count: the Arad halo of 28 January 1884 is set apart (`alt` in `data/sightings.yaml`).
- The Debrecen item of 29 November repeats the Budapest wire, Buda hills included, and is merged into it (`alt`; decided 2026-11-29 at revision, after the counts were known, against the frozen merge on place and night).
- Gothard's 5 December spectrum, a signed note in the Society's national monthly that names no place, is placed at Herény, where Nemzet's item reprinted in Bácska puts his spectroscope, and set apart (`alt`; decided 2026-11-29 at revision, after the counts were known, against the frozen rule placing an unplaced report at its paper's town).
- The Vistuk dawn of 1 November, second-hand and twenty days before any other date, is set apart (`alt`).
- Lakits's Budapest evening is counted from his dated original in the Society's monthly rather than from Nemzet's undated quotation.
- Hits dismissed on the snippet as verse, fiction, a fire or an unrelated red light were not opened (the deviation recorded in probe.md's full-text read).
