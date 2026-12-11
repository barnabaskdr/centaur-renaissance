# Press onset against first register death: the frozen rule

Frozen in git before any place-level Arcanum query is read. `scripts/press_compare.py` applies it to the hand-read `out/press_onsets.tsv`.

**Places.** The 18 localities with a dated cholera death in `out/hpdt_cholera.log`, Ocna Mures and Ocna Mureș counted as one.

**Register date.** The first cholera death on or after 1 May 1873 in `out/hpdt_causes.tsv`, using `hpdt_cholera.py`'s pattern and Julian shift. May 1873 is where Mádai 1983 opens the second wave's arrivals. Ocna Dej's 9 August 1872 death and Ocna Mureș's 9 January 1873 death are outside it; any press report near them is listed apart and enters no count.

**Name.** Each place's 1873 Hungarian name and its spellings come from a cited source, recorded in `searches.yaml`, before its first query. A snippet counts for a place only if the name cannot be another settlement; a shared name (Orsova, Akna, Újvár) needs the county or a qualifier in the snippet.

**Search.** Arcanum free tier, by hand, window 1873-05-01 to 1874-01-31. For each spelling, `(kolera OR cholera) AND <name> AND (fellépett OR kiütött OR "első eset" OR kitört)`, and the same query without the verbs when that returns under 40 hits, so a report using another verb is still read. Snippets only.

**Grades.**

- A: the snippet gives the day cholera began or the first case at the place.
- B: the snippet gives a part of a month for that start: `eleje` counts as the 5th, `közepe` the 15th, `vége` the 25th.
- C: the snippet reports cholera present at the place with no start date. The press date is the paper's date, an upper bound on onset only.
- Nothing else counts: county-level reports, rumours denied in the snippet, or a place named only as free of cholera.

Each place takes its earliest date of its best grade, A before B before C.

**Measure.** Gap = press date minus register date, in days. A and B places agree when the absolute gap is at most 7 days. The output gives places found by grade, each gap, the median A/B gap, and the agreeing count; C places are listed with their bound and enter neither the median nor the count.

**Reading, fixed in advance.** The press route passes this check if at least 9 of the 18 places have an A or B date and at least half of those agree. A place with no A or B date is a miss, not an exclusion. Below that it fails for Transylvania's small places. Neither outcome fires a kill criterion by itself, and the register is the comparison, not the truth: a parish can miss the first death, and a press date can precede it.
