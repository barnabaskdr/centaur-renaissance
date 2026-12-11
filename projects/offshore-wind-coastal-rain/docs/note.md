# No sea rain change detected beside eight offshore wind farms

## Abstract

A regional climate model projects that a full build-out of North Sea wind farms would cut coastal rain by 10–12%, and rain observed near built farms covers two UK coastal stations. Over the sea 3–40 km from eight northwest European farms opened 2008–2019, satellite rain downwind changed by −1.1% after opening (placebo band −3.0% to +2.1%). A drying of about 3% is not ruled out, while simulated changes of 5% are detected in 95% or more of placebo draws, and of 3% in about half to three quarters. It was the fifth of six event studies, each designed after the one before and frozen before its rain near a farm was read, and was weighted most only after the results. A coastal gauge fall of 43.6% is inconclusive, since a later control found falls of up to 53.1% on coasts with no farm. On coastal land the placebo bands are ±19% or wider, too wide to test the projected drying. In the sixth, over the farms themselves, where the model projects wetting, satellite rain changed by +0.3% against upwind (band −1.8% to +1.6%).

**Keywords:** offshore wind farms; precipitation; North Sea; Baltic Sea; event study

**Barnabás Kádár**, Independent researcher, United Kingdom  
ORCID: [https://orcid.org/0009-0009-3699-6907](https://orcid.org/0009-0009-3699-6907)  

## 1 Introduction

Akhtar et al. (2026) simulated offshore wind build-out over the Northwest European shelf with a regional climate model. For a post-2050 build-out filling every identified development zone, rain fell by 10–12% on the coasts of Germany, the Netherlands and the United Kingdom and rose over the farm areas. Their earlier model of large proposed North Sea farms gave about 5% more rain over the farms (Akhtar et al., 2022). Turbine wakes slow the wind for tens of kilometres downstream (Platis et al., 2018; Siedersleben et al., 2018), which wind-farm parametrizations represent (Fischereit et al., 2022). Other models found rain changes from a giant US farm (Fiedler and Bukovsky, 2011) but little from the European farms then planned (Vautard et al., 2014) or a large US build-out (Pryor et al., 2020). A 1 km model of the Southern Bight found local gains and losses that cancel over the domain (Ivanova et al., 2026). Observations near farms cover humidity (Adkins and Sescu, 2022) and single wake-fog cases at sea (Hasager et al., 2013). Stations beside Walney and Burbo Bank showed significant onshore changes of about 11% of the average or less after construction (Al Fahel and Archer, 2020), and searches in November and December 2026 found no test over the sea or across many farms. Built farms are smaller, but their openings can be tested.

## 2 Data and method

Farm polygons, opening years (the first year of production) and capacities came from EMODnet Human Activities. Gauge rain on land came from E-OBS daily grids (v33.0e; Cornes et al., 2018). Radar rain came from DWD's RADOLAN for the German Bight from 2006, KNMI's gauge-adjusted Dutch radar from 2008 and EURADCLIM gauge-adjusted European radar for 2013–2022 (Overeem et al., 2023). Satellite rain came from GPM IMERG Final (v7, 0.1°; Huffman et al., 2023) for 2001–2024. Daily wind direction is the geostrophic wind of a plane fitted each day to E-OBS sea-level pressure over 10°W–12°E, 50–62°N, one direction for the whole domain, and days under 5 m/s are dropped. Before any farm was read, it recovered Scotland's windward rain, the west coast 3.5 times wetter than the east under westerly flow. Checked after the results against the daily 10 m wind at five KNMI North Sea stations, it lies within 45°, the sectors' half-width, on 80% to 92% of days.

Each test compares rain downwind of a farm with rain upwind (or, on a coast, onshore days with offshore days), after opening against before, as a percent of the before rain (Fig. 1). It is judged against a placebo distribution, either the same footprint moved to places at least 50 km from every producing farm in the EMODnet layer, or false years (Table 1). The pooled null draws one placebo place or false year per event, averages the events, and repeats 10,000 times. The E-OBS tests move each opening to every earlier year whose windows end before the farm was built, so a change confined to recent years lies outside their null. The KNMI test permutes which of an event's years count as after. The two-sided p is the share of pooled null draws at least as far from zero as the observed change, and p below 0.05 is a detected change. There is no correction across the six tests, and only the sixth was named primary when frozen. Each test's rules, event list and script were written down with the script's SHA-256 before its rain near a farm was read. Rampion and Horns Rev III enter both the EURADCLIM and IMERG tests. That record is in the deposit, dated by a private version history that can be inspected on request. The first coastal run started minutes before its record was committed. Rule changes forced by data gaps were made on data masks alone.

The satellite test takes each farm of at least 150 MW that opened 2006–2020, merged with farms of its year within 20 km. It drops an event when another farm opened within 40 km in its span, leaving eight (Fig. 2b). Before is the four years ending two years before opening, and after the four years from the year after. Its rings are sea cells 3–40 km from the footprint and more than 3 km from any farm. The downwind and upwind sectors span 45° either side of the day's flow, by bearing from the footprint's centre in 15° bins of flow direction, and need 80% of their cells valid. The statistic is downwind minus upwind mean daily rain, wet and dry days together, after minus before, as a percent of the before upwind mean. Its placebo places overlap, so they are far fewer independent samples than their count. The sixth test replaces its downwind ring with the footprint, sea cells within 3 km of a farm polygon. Its upwind rain had already been read but its footprint rain had not, and its polygons were refetched from EMODnet on 7 December 2026, after EMODnet changed the file. The radar tests use the same statistic. RADOLAN covers the Borkum cluster (2015) and Nordergründe (2017), before from 2006 and after to 2024. EURADCLIM covers Rampion (2018), Beatrice, Horns Rev III and Hornsea 1 (2019), after windows of three or four years to 2022. The E-OBS coast test compares onshore with offshore days on coastal cells within 150 km. It covers Hornsea 2, Seagreen, Triton Knoll, Hollandse Kust Noord and East Anglia One, ten before years ending two years before opening, two to five after years to 2025. The KNMI test does the same on land 3–40 km from the farm minus land 60 km or more from any farm, for Borssele, Luchterduinen and Hollandse Kust Noord.

![Figure 1](fig/fig1_design.png)

**Figure 1.** The design. (a) Rain downwind against upwind of a farm (or onshore against offshore days), after opening against before. (b) The same footprint at farm-free places, or false opening years, gives the placebo distribution.

## 3 Results

Only the coastal gauge test detected a change (Table 1, Fig. 2a). The satellite test, with the most events and the narrowest band, is weighted most, a choice made after the results.

**Table 1.** Pooled change in downwind (or onshore) rain, or in the last row footprint rain, after farm openings, against placebo 95% bands.

| Test | Rain | Where | Events | Placebo | Change | Placebo band | p |
|---|---|---|---|---|---|---|---|
| Coast | E-OBS gauges | UK and Dutch coasts | 5 | false years | −43.6% | −19.1% to +33.6% | 0.005 |
| Coast minus farm-free coast (post hoc) | E-OBS gauges | UK and Dutch coasts | 5 | false years | −17.1% | −33.0% to +46.2% | 0.436 |
| Radar at sea | RADOLAN | German Bight | 2 | moved footprint, 69 and 137 places | −6.8% | −8.3% to +7.5% | 0.088 |
| Coast | KNMI radar | Dutch coast | 3 | permuted years | +11.7% | −18.2% to +19.8% | 0.228 |
| Radar at sea | EURADCLIM | North Sea and Channel | 4 | moved footprint, 2,609–2,942 places | +7.9% | −9.9% to +9.2% | 0.086 |
| Satellite at sea | IMERG | North Sea, Irish Sea, Channel, Kattegat, Baltic | 8 | moved footprint, 2,232–2,573 places | −1.1% | −3.0% to +2.1% | 0.416 |
| Satellite over the farms | IMERG | as above | 8 | moved footprint, 2,232–2,573 places | +0.3% | −1.8% to +1.6% | 0.742 |

A post hoc wind, ERA5's daily 850 hPa wind over 54–58°N, 4°W–2°E (Hersbach et al., 2020), gives −7.2% (band −12.0% to +7.5%, p = 0.192) for RADOLAN, +8.9% (−10.1% to +8.9%, p = 0.059) for EURADCLIM and +0.8% (−2.5% to +2.4%, p = 0.501) for IMERG. The coastal tests were not rerun.

On the coasts near the five largest farms with an opening year, all opened 2020–2023, rain on onshore days fell 43.6% against offshore days (p = 0.005, treating as independent five farms whose coastal cells overlap and whose after windows all fall in 2021–2025). A post hoc control took 515 coastal cells anywhere in the pressure domain with no farm within 150 km, over each farm's years and the same compass sectors, which on coasts facing another way are not onshore flow. Their rain changed by between +0.4% and −53.1% over the five farms' windows, and the farm-minus-control difference of −17.1% lies inside its false-year band. Rain under onshore flow fell on farm-free coasts in the 2020s, which the frozen false-year null could not hold, and a band this wide neither attributes the remaining −17.1% to the farms nor rules out the projected effect. The sea tests' placebo places are farm-free sea over the same years, so a regional change is in their null.

The three sea tests disagree in sign, and none reaches its line. The eight IMERG changes, −6.4% to +7.0%, each lie inside their own placebo band (Fig. 2b). Over the farms the change was +0.3% (p = 0.742), from −2.2% to +2.8% by event.

Sensitivity was measured after the results by scaling after-window downwind rain at placebo places. A change of ±5% was detected in 95% (wetter) and 99% (drier) of draws and ±3% in 52% and 77%. With the change on only 80% of assigned days, the lowest share the station check put within the sector, ±5% is detected in 81% and 95% of draws. This models a diluted signal, not one carried into the upwind sector. Without the three events where an older farm within 40 km ran through both windows (Horns Rev II and III beside Horns Rev I, Rødsand II beside Nysted), the pooled change is −3.0% against a band of −3.5% to +3.1% (p = 0.076), and the three opened 2015–2019 give −4.3% (−5.0% to +3.3%, p = 0.053). Neither rules out a drying of about 3%.

Further post hoc checks leave the satellite result unchanged. Placebo places matched to the farm's distance from the coast give −1.1% (p = 0.45), and −2.5% (p = 0.23) at 3–10 km over the five events with cells there, −0.6% (p = 0.68) at 10–20 km and −1.4% (p = 0.42) at 20–40 km. The five events whose windows straddle IMERG's 2014 change of inputs give −2.3% (p = 0.17), and the other three +0.9% (p = 0.69), though the Helgoland farms' before and after windows lie either side of it. The per-event changes scatter no more than chance would (Q = 9.6 on 7 degrees of freedom).

![Figure 2](fig/fig2_bands.png)

**Figure 2.** (a) Pooled change in downwind (or onshore) rain after farm openings for each downwind or coastal test, with its placebo 95% band shaded. (b) The eight IMERG openings at sea, each with the 2.5–97.5% range of its own placebo places.

## 4 Discussion

Outside the North Sea the sector's accuracy is unchecked, and only the satellite test's power was measured. Comparing with Akhtar et al. (2026), scaled to capacity or on their model rain, needs their model or data. They predict more rain over farm areas, where the sixth test found no change, though its cells also hold open sea. Their earlier 5% gain (Akhtar et al., 2022) is for far larger farms, so this band does not test it. On coastal land the bands, ±19% at best, are wider than the 10–12% decrease modelled for a far larger build-out.

IMERG over the sea is not adjusted to gauges, and its cells are about 11 by 6.5 km. The radar tests do not mask turbine echoes, which read as rain near a farm (Ghimire and Krajewski, 2020), so EURADCLIM's wet lean cannot be read as a farm effect, and they bound a drying only. Horns Rev II and Rødsand II measure a farm added beside an older one, and later farms 40–84 km away opened inside three events' after windows. One regional wind serves seas from the Channel to the Baltic, checked against stations only in the Dutch North Sea and at 10 m, not hub height, and the sectors are not rotated for the turn between them. The coastal tests rest on few events, Borssele's ring is mostly estuary, and the E-OBS station network changes over time.

Over the sea beside eight farms, satellite rain showed no change as they opened, though a drying of about 3% is not ruled out, and radar tests on six openings detected none. On coasts the tests are inconclusive, and a test of the projected change must wait for larger farms or longer after windows.

## Data and code availability

The scripts, frozen rules and every aggregate result are in this folder of the centaur-renaissance repository (https://github.com/barnabaskdr/centaur-renaissance/tree/offshore-wind-coastal-rain-v1/offshore-wind-coastal-rain) and on Zenodo at [doi:10.5281/zenodo.24916653](https://doi.org/10.5281/zenodo.24916653). The data are open from EMODnet Human Activities (https://ows.emodnet-humanactivities.eu/wfs), ECA&D for E-OBS (https://knmi-ecad-assets-prd.s3.amazonaws.com/ensembles/data/Grid_0.1deg_reg_ensemble/), DWD for RADOLAN (https://opendata.dwd.de/climate_environment/CDC/grids_germany/daily/radolan/), KNMI (https://dataplatform.knmi.nl and [https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/daggegevens/](https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/daggegevens/)) NASA GES DISC (https://doi.org/10.5067/GPM/IMERGDF/DAY/07) and the Copernicus Climate Change Service for ERA5 (https://doi.org/10.24381/cds.bd0915c6). E-OBS comes from the EU-FP6 project UERRA, the Copernicus Climate Change Service and the data providers in ECA&D.

## AI use

I chose the question and made every decision recorded here. Claude Code (Anthropic, Claude Opus 5.5) wrote and ran the analysis code and drafted this text; I checked every number against the output files and every reference against its source, and I am responsible for the note. Session transcripts are not kept.

## References

Adkins, K. A., and Sescu, A. (2022). Wind farms and humidity. *Energies*, 15, 2603. https://doi.org/10.3390/en15072603

Al Fahel, N., and Archer, C. L. (2020). Observed onshore precipitation changes after the installation of offshore wind farms. *Bulletin of Atmospheric Science and Technology*, 1, 179–203. https://doi.org/10.1007/s42865-020-00012-7

Akhtar, N., Geyer, B., and Schrum, C. (2022). Impacts of accelerating deployment of offshore windfarms on near-surface climate. *Scientific Reports*, 12, 18307. https://doi.org/10.1038/s41598-022-22868-9

Akhtar, N., Elizalde, A., Geyer, B., and Schrum, C. (2026). Projected impacts of future offshore wind farms on coastal precipitation over the Northwest European Shelf. *Communications Earth & Environment*, 7, 651. https://doi.org/10.1038/s43247-026-03852-x

Cornes, R. C., van der Schrier, G., van den Besselaar, E. J. M., and Jones, P. D. (2018). An ensemble version of the E-OBS temperature and precipitation data sets. *Journal of Geophysical Research: Atmospheres*, 123, 9391–9409. https://doi.org/10.1029/2017JD028200

Fiedler, B. H., and Bukovsky, M. S. (2011). The effect of a giant wind farm on precipitation in a regional climate model. *Environmental Research Letters*, 6, 045101. https://doi.org/10.1088/1748-9326/6/4/045101

Fischereit, J., Brown, R., Larsén, X. G., Badger, J., and Hawkes, G. (2022). Review of mesoscale wind-farm parametrizations and their applications. *Boundary-Layer Meteorology*, 182, 175–224. https://doi.org/10.1007/s10546-021-00652-y

Ghimire, G. R., and Krajewski, W. F. (2020). Hydrologic implications of wind farm effect on radar-rainfall observations. *Geophysical Research Letters*, 47, e2020GL089188. https://doi.org/10.1029/2020GL089188

Hasager, C. B., Rasmussen, L., Peña, A., Jensen, L. E., and Réthoré, P.-E. (2013). Wind farm wake: the Horns Rev photo case. *Energies*, 6, 696–716. https://doi.org/10.3390/en6020696

Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146, 1999–2049. https://doi.org/10.1002/qj.3803

Huffman, G. J., Stocker, E. F., Bolvin, D. T., Nelkin, E. J., and Tan, J. (2023). GPM IMERG Final Precipitation L3 1 day 0.1 degree x 0.1 degree V07. NASA GES DISC. https://doi.org/10.5067/GPM/IMERGDF/DAY/07

Ivanova, T., Palatos-Plexidas, A., Porchetta, S., Helsen, J., and van Beeck, J. (2026). Precipitation response to wind farms represented in WRF over the Southern Bight of the North Sea. *Journal of Physics: Conference Series*, 3224, 022033. https://doi.org/10.1088/1742-6596/3224/2/022033

Overeem, A., van den Besselaar, E. J. M., van der Schrier, G., Meirink, J. F., and van der Plas, E. (2023). EURADCLIM: the European climatological high-resolution gauge-adjusted radar precipitation dataset. *Earth System Science Data*, 15, 1441–1464. https://doi.org/10.5194/essd-15-1441-2023

Platis, A., Siedersleben, S. K., Bange, J., Lampert, A., Bärfuss, K., et al. (2018). First in situ evidence of wakes in the far field behind offshore wind farms. *Scientific Reports*, 8, 2163. https://doi.org/10.1038/s41598-018-20389-y

Pryor, S. C., Barthelmie, R. J., and Shepherd, T. J. (2020). 20% of US electricity from wind will have limited impacts on system efficiency and regional climate. *Scientific Reports*, 10, 541. https://doi.org/10.1038/s41598-019-57371-1

Siedersleben, S. K., Lundquist, J. K., Platis, A., Bange, J., Bärfuss, K., et al. (2018). Micrometeorological impacts of offshore wind farms as seen in observations and simulations. *Environmental Research Letters*, 13, 124012. https://doi.org/10.1088/1748-9326/aaea0b

Vautard, R., Thais, F., Tobin, I., Bréon, F.-M., de Lavergne, J.-G. D., Colette, A., Yiou, P., and Ruti, P. M. (2014). Regional climate model simulations indicate limited climatic impacts by operational and planned European wind farms. *Nature Communications*, 5, 3196. https://doi.org/10.1038/ncomms4196
