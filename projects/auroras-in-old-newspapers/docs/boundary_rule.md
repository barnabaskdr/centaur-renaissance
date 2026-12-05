# New sites against known visibility edges: the frozen rule

Frozen in git before any boundary source is read. It tests the last open kill criterion: "the new sites move no storm's equatorward boundary beyond Love et al. 2025 or the Lockwood compilation", for the 8 storms whose 24 full-text sites are in `probe.md`'s two full-text tables.

**Boundary sources.** For each storm, the Lockwood 2025 compilation if its records can be opened, else peer-reviewed papers on that storm whose DOI or arXiv ID is retrieved this session and logged in `literature.yaml`, found with `lit.py` searches logged in `searches.yaml`. A storm with no such source is untested.

**Frame.** Geographic latitude inside the European sector, 10°W to 40°E, so no historical magnetic-field model is needed. A source's European-sector edge is the lowest geographic latitude of an aurora observation it reports in that sector for the storm's nights (onset day to four days after). A source that gives only magnetic latitudes, or no European sites, leaves that storm untested.

**Moves the edge.** A Hungarian site moves its storm's edge if its geographic latitude is lower than that edge by at least 0.2° (about 20 km, the town-centre precision of the press reports). Site latitudes are the towns' centres, taken from GeoNames or Wikipedia coordinates and recorded in the record.

**Outcome, fixed in advance.** The criterion fires, leaving only a data note below the field-journal bar, if no tested storm has its edge moved and at least 4 of the 8 storms are tested. With fewer than 4 tested the result is inconclusive. Prediction: it fires, because the great storms of 1882, 1903 and 1909 were seen in Italy or further south, and Hungary lies at 45.8–49.5°N. Any verdict change is the author's.
