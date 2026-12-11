# 1896 coverage from the county papers: the frozen rule

Frozen in git before any 1896 county paper is read. The national roundups gave a usable statement for 80 of 413 districts, under the line of 83 (`docs/coverage_rule.md`, `probe.md`), and 65 of the 80 were incidents, so the roundups cannot tell a calm district from an unreported one. The author chose to code from local papers. This rule tests whether the county press closes that gap on a pilot set of counties before any wider reading.

**Pilot counties and papers.** Nine counties whose own papers Arcanum holds for the 1896 polls, spread across the Great Plain, Transdanubia, the north and the south:

| County | Papers |
|---|---|
| Csongrád | Szegedi Napló, Vásárhely és Vidéke, Hódmezővásárhely, Szentes és Vidéke |
| Békés | Békésmegyei Közlöny, Orosházi Közlöny |
| Csanád | Maros (Makó) |
| Hajdú | Debreczen, Debreczeni Ellenőr, Szoboszló és Vidéke |
| Tolna | Tolnavármegye |
| Baranya | Pécsi Figyelő, Mohács és Vidéke |
| Sopron | Sopron, Soproni Ujság |
| Bars | Bars |
| Torontál | Torontál |

The county list is fixed now. A listed paper that turns out to have no issue in the window is recorded as missing, and the county stays in the pilot.

**Window and reading.** Every issue of each listed paper dated 26 October to 15 November 1896 is opened in the author's Arcanum session, by hand in the browser, and every column on the general election read in full. The national roundups' rows already in `out/coverage_1896.tsv` count too, so the outcome is the two sources together.

**Usable statement** is defined exactly as in `docs/coverage_rule.md`: a passage that names a constituency and says how its 1896 poll went beyond the result, either as an incident (the same list of types) or as an explicit calm statement. A bare result, candidate list or vote count is not usable. A district counts once however many papers cover it.

**Denominator.** The pilot counties' constituencies as in force at the 1896 election, taken from the district schedule of the 1877 redistricting act (1877. évi XXII. törvénycikk) and checked against the 1896 results lists. Free royal towns inside a county's borders that elected their own member count with that county. The list is written into the results file before the first paper is opened. Districts outside the pilot that a pilot paper covers are recorded, but they count in no outcome.

**Outcome, fixed in advance.**

- The kill criterion's line, a fifth, applied to the pilot: it fires for the pilot if fewer than a fifth of the pilot districts get a usable statement from the papers and roundups together.
- The census line: the county press can carry a district census only if at least half the pilot districts get a usable statement. Between a fifth and a half, the criterion does not fire but the local route is reported as too thin to scale without more sources.
- Also recorded, without bearing on the outcome: covered districts with an incident, with a calm statement only, and covered by the local press alone (not by the roundups).
- Prediction: 50% to 80% of pilot districts covered, and at least a third of the covered ones calm, since a county weekly reports every poll in its own county.
- Any verdict change is the author's.

**Record.** Each pilot district goes into `results/county_1896.tsv` with the columns of `out/coverage_1896.tsv` plus `county`. A district with no usable statement gets a row with class `none`.

**Deviation, 2026-11-13, before any county paper was opened: the denominator's source.** The 1877. évi XXII. törvénycikk cited above is a civil-procedure law, not a district schedule, and the 1874. évi XXXIII. törvénycikk (§113) leaves the districts as they stood without listing them. The pilot list is instead the union of two sources: the constituency items Wikidata takes from the archontology *Képviselők és főrendek a dualizmus kori Magyarországon* (Wikidata query of 2026-11-13: instance of electoral district, Hungary, dissolved 1918, by `P131` county), and the Pester Lloyd table "Das neue Abgeordnetenhaus" of 1 November 1896 (Arcanum, `PesterLloyd_1896_11`, pages 12–13), which lists by county, and then by town, the seats polled so far. The table adds three seats the Wikidata items lack (Nagymarton, Hajdúböszörmény, Uzdin). Every other pilot seat in the table is in the Wikidata list. The lines follow: 62 districts, so the kill line fires below 13 covered (a fifth is 12.4), and the census line needs 31.

| County | Districts |
|---|---|
| Csongrád (7) | Szegvár, Tápé, Csongrád, Hódmezővásárhely, Szeged I, Szeged II, Szentes |
| Békés (6) | Gyoma, Orosháza, Békés, Békéscsaba, Gyula, Szarvas |
| Csanád (3) | Battonya, Nagylak, Makó |
| Hajdú (7) | Debrecen I, Debrecen II, Debrecen III, Hajdúnánás, Hajdúszoboszló, Nádudvar, Hajdúböszörmény |
| Tolna (6) | Bonyhád, Kölesd, Paks, Pincehely, Szakcs, Szekszárd |
| Baranya (8) | Dárda, Mohács, Pécsvárad, Sásd, Siklós, Szalánta, Szentlőrinc, Pécs |
| Sopron (7) | Csorna, Eszterháza, Lövő, Kismarton, Szabadbáránd, Nagymarton, Sopron |
| Bars (4) | Aranyosmarót, Léva, Újbánya, Körmöcbánya |
| Torontál (14) | Nagykomlós, Lovrin, Nagyszentmiklós, Pancsova, Párdány, Szentgyörgy, Törökbecse, Törökkanizsa, Uzdin, Zichyfalva, Zsombolya, Újozora, Nagybecskerek, Nagykikinda |

> **Open question.** Did the free royal town of Ruszt (Sopron county) elect its own member in 1896? Neither source lists it. Is Újozora (in Wikidata only) a separate 1896 seat from Uzdin (in the table only)?

If the pilot papers name a pilot-county seat missing from this list, the outcome is reported both on the 62 and with that seat added. The list is not edited.
