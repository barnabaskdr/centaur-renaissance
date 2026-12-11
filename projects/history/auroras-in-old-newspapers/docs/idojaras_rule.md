# Az Időjárás for named observers: the frozen rule

Frozen in git on 5 December 2026, before any page of *Az Időjárás* is opened for this question (the author's pick that day). The paper's Caveats name the Institute's journal as an unconsulted record; this read asks whether it names observers for the press sites, and whether it already holds them.

**Items.** The fifteen aa* top-40 storms with onset from 1897 on (out/aah_rerank.log): ranks 2, 3, 9, 11, 12, 13, 15, 22, 23, 24, 29, 30, 33, 36 and 37. For each, *Az Időjárás* is searched in Arcanum by hand in the author's browser with the storm's original four-spelling query, restricted to the journal, from onset−1 to six months after onset (the journal printed observations months late), and every hit is read in full. If Arcanum does not hold the journal for a storm's year, that storm is recorded as unread.

**Recorded per hit.** Each Hungarian place with an aurora observation, its night and time, and the observer's name if printed.

**Outcomes, fixed in advance.**

1. *Named observers.* A counted correspondent site in `data/sightings.yaml` (Kécske, Sárospatak, Sátoraljaújhely, Liptószentmiklós, Kalocsa, Tolcsva) whose place and night match an *Az Időjárás* observation with a named observer is reclassed as a named-observer site, so it counts under the rule as written. The headline count is how many top-ten storms keep an own-town or named-observer site with Szeged left out; it stands at 2 and meets the bar at 3, which only Sátoraljaújhely (October 1903) can supply.
2. *Already recorded.* Each of the 24 sites from 1897 on that *Az Időjárás* already reports on its night is marked `in_idojaras: true`; the paper then calls it new to Réthly–Berkes but present in the Institute's journal.
3. *Institutional sites.* A Hungarian place the journal reports on a storm night in its window (onset to four days after) that neither the press sites nor Réthly–Berkes hold is listed apart, as an institutional site, and is not added to the press count.

**Prediction.** Réthly and Berkes drew on *Az Időjárás*, so most of its observations should already be in their entries: 0 or 1 correspondent sites gain a named observer, Sátoraljaújhely probably not, so the top-ten count stays at 2. No kill criterion rests on this read; any change to the verdict or the paper's framing is the author's.

**Amendment, 5 December 2026, before any page is read.** Arcanum Újságok does not hold *Az Időjárás*: its title facets for the 1903 window and its collection index list no such title. The 1897–1918 annual volumes are open as PDFs in the MTA Library's REAL-J repository (real-j.mtak.hu, eprints 9058–9079). Each storm's window is therefore searched in those volumes' text layer, with the same four spellings plus their inflected stems (`északi fény`, `éjszaki fény`, `sarkfény`, `sarki fény`, matched case- and accent-insensitively across line breaks), and every hit page is read in full from its scan. Because OCR can miss a word, each window's monthly observation summaries are also skimmed for aurora entries. Everything else in the rule is unchanged.
