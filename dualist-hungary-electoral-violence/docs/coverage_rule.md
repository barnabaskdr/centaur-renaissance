# 1896 district coverage from the national roundups: the frozen rule

Frozen in git before any 1896 article is read in full. It tests the first kill criterion, "coding one election leaves fewer than about a fifth of constituencies with any usable incident or explicit no-incident statement", on the cheapest source the snippet reading found: the national dailies' election roundups.

**Papers and issues.** Budapesti Hírlap, Pesti Hírlap (both independent of party) and Egyetértés (Independence Party opposition), every issue dated 29 October to 6 November 1896. In each, every column that reports the general election's polls district by district is read in full, by hand in the author's Arcanum session. Local papers are not read in this test.

**Usable statement.** A passage that names a constituency (by its official name or its seat town) and says something about how the 1896 poll went there beyond the result: an incident (violence, brawl, riot, troops or gendarmes called or used, shooting, injury or death, arrest, bribery or treating, intimidation, a poll suspended, adjourned or annulled, a protest or complaint lodged) or an explicit statement that the poll was calm or orderly ("nyugodtan", "rendben", "csendben", "minden zavar nélkül" or the like). A bare result, candidate list or vote count is not usable. A district counts once however many papers or statements cover it.

**Denominator.** The 413 constituencies of Hungary proper in 1896 (Croatia–Slavonia sent delegates, not elected members).

**Outcome, fixed in advance.** The criterion fires, and the probe is killed on the author's call, if fewer than 83 constituencies (a fifth of 413) get a usable statement. With 83 or more it does not fire. Prediction: 120–220, since the roundups walk the country and many items pair results with an incident or a "calm" note. Also recorded, without bearing on the outcome: how many of the covered districts get an incident and how many only a calm statement, and how many are covered only by the opposition paper.

**Record.** Each covered district goes into `results/coverage_1896.tsv`: district, paper, issue date, page, statement class (incident or calm), incident type, one-line paraphrase.
