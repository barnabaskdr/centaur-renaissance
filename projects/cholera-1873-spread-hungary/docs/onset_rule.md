# Second-wave settlement onsets from full reports: the frozen rule

Frozen in git before any full article is read. It tests the first two kill criteria on the 1873 wave: "extracting one wave yields fewer than about 30 settlements with an onset date" and "nearly every onset date the press gives is for a county rather than a settlement".

**Hits.** Arcanum Újságok under the author's subscription, by hand in his browser, the query `(kolera OR cholera) AND (fellépett OR kiütött OR "első eset" OR kitört)` over publication dates 1873-04-15 to 1873-11-30, read in date order, oldest first. Each hit's article is read in full on its page, and every onset it reports is recorded, not only the one the hit matched.

**Onset.** A report that cholera began, broke out or had its first case at a place on a given day (grade A) or in a given part of a month (grade B: `eleje` the 5th, `közepe` the 15th, `vége` the 25th, a bare month the 15th). A report of cholera present with no start date, a rumour the text denies, or a place named only as free of cholera is not an onset. The place must lie in the 1873 Kingdom of Hungary with Transylvania, not Croatia–Slavonia. Pest, Buda and Óbuda count as one place.

**Level.** A settlement onset names a town, village or puszta. A county onset names only a county, district or region. A place name shared with another settlement counts only when the text or the paper's town settles which.

**Record.** `out/onsets_1873.tsv`: place, level, county, onset date, grade, paper, issue date, page, one-line paraphrase. A place keeps its earliest date of its best grade.

**Outcome, fixed in advance.** Reading stops as soon as 30 distinct settlements have an A or B onset, and the first criterion does not fire. If every hit is read with fewer than 30, it fires. The second criterion fires if fewer than a tenth of the distinct places with an A or B onset at the stop are settlements. Prediction: the stop comes within the first 150 hits, and more than half the dated places are settlements. Any verdict change is the author's.
