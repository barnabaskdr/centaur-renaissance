# Frozen rule: do the Academy's free journal volumes place nights the press missed?

Frozen 2026-11-14, before any volume was opened, on the author's rethink of the decision card. The press is read out in both windows, both outside-the-press checks are done, and Az Időjárás 1908 was read in Arcanum on 2026-11-13, so this pass turns to the one body of contemporary Hungarian science writing never opened: the full year volumes in REAL-J, free and complete, where the editor printed readers' reports.

## Sources

Read in this order, each the whole year volume as a searchable PDF:

1. `Természettudományi Közlöny` 1883, `real-j.mtak.hu/6578` (86 MB). Only its December piece is known, and that through the three papers that reprinted it; the volume's own `Apróbb közlemények` and `Levélszekrény` were never read. Reading the 1884 volume's January issue is what produced Vistuk and Herény, so this is the likeliest place for more 1883 nights.
2. `Természettudományi Közlöny` 1884, `real-j.mtak.hu/6579` (76 MB), the rest of the year beyond the January issue already read.
3. `Természettudományi Közlöny` 1908, `real-j.mtak.hu/6603` (203 MB), the same channel for the bright nights.
4. `Mathematikai és Természettudományi Értesítő` for 1883, 1884 and 1908, the Academy's own proceedings, where a station report or a Konkoly or Lakits paper would appear. Read only if 1 to 3 place a night, since on their own the proceedings carry papers rather than reports.

Each volume is fetched to `refdata/`, recorded in `manifest.yaml` with its URL, size and sha256, and searched for the terms the press pass used (`alkonypír`, `esthajnal`, `égi tünemény`, `északi fény`, `derengés`, `vörös fény`, `világos éjszaka`) before any page is read by hand.

## What counts

Unchanged from the 1883 window rule and the 1908 rule: a **placed night** is a calendar night plus a named place inside the Kingdom whose record describes the afterglow, green sun or Bishop's ring, and a **placed site** for 1908 is a named place with the bright night described. A paper discussing the phenomenon in general, a foreign observation reprinted, and an undated summary of "the past days" all count for nothing. Each new record goes to `data/sightings.yaml` with the volume and page in place of a paper.

## The decision, fixed in advance

- **1 or more new placed 1883 nights**: the 1883 half gains its first source outside the press and the newspapers both, and the next step is the yearbook or promotion, on the author's call.
- **3 or more new placed 1908 sites, or any site south of 47°N**: the 1908 half is alive again and its own kill line is back in reach.
- **Nothing new in either window**: every reachable Hungarian source is spent, the probe rests on 12 placed 1883 nights and 6 placed 1908 sites, and the only step left is the Budapest or Edinburgh yearbook.

Prediction: 1 to 3 new 1883 nights, 0 new 1908 sites. The 1884 volume gave two records for one issue read, and the 1883 volume covers the weeks when the glow was the talk of the country; 1908's bright nights lasted one night, and Az Időjárás, the closer source, carried nothing. Whatever the count, the pass stops at the result and reports.
