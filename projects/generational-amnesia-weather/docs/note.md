# Do Central European weather records judge extremes against living memory?

**Barnabás Kádár**, Independent researcher, United Kingdom  
ORCID: <https://orcid.org/0009-0009-3699-6907>  

## Abstract

Chinese chronicles appear to judge droughts and floods against living memory, recording an extreme after a long quiet spell as worse than it was. I tested whether Central European documentary summer temperature indices (1500–1854) rate a summer after a long spell without a comparable one as more extreme than an independent measure of its size warrants. The excess is set against the same comparison run forwards. Against an Alpine tree-ring series, Switzerland, the Czech lands and the Low Countries pass (p = 0.018 to 0.030), but none survives correction for the 24 permutation tests. Against oak δ18O from the Czech lands, which explains a quarter of the Czech index, every difference is negative and no region passes. Memory-free simulated indices pass 58% to 80% of the time against a benchmark carrying earlier summers as the Alpine series does, enough to produce its passes. Against the oak they pass 14% of the time, so its negatives stand, though it would detect a bias of the Alpine size only 39% of the time. The indices show no robust sign of memory bias, and every Czech-oak interval excludes a bias of the Alpine size. Neither Song et al.'s data, where random-phase copies gain as much, nor five European hydroclimate indices, three barely tracking their benchmark, show memory behind the trailing-window optimum they read as generational amnesia.

## Introduction

People judge weather against what they remember. Pfister (2009) argued that a quiet twentieth century eroded Swiss memory of natural disasters, and Moore et al. (2019) that the last few years of weather set how remarkable a temperature anomaly seems. Song et al. (2026) found that Yellow River chronicles agree with tree-ring evidence only over windows of 20 to 40 years, and read this as generational amnesia.

European ordinal temperature indices (scores from −3 to +3, assigned by modern historians from chronicles, letters and diaries; Brázdil et al., 2005; Nash et al., 2021) are calibrated against instruments and used to extend temperature series back to 1500 (Dobrovolný et al., 2010). The records can disagree on an extreme, as for 1540 (Wetter et al., 2014; Büntgen et al., 2015b). Battipaglia et al. (2010) compared the extreme summers of these indices with tree-ring density, but no one has asked whether their disagreements follow the time since the last comparable summer. If the sources judged summers against memory, the indices would overstate extremes after quiet spells.

## Data

**Indices.** Germany (1500–1760, Glaser and Riemann, 2009), Switzerland (1506–1816) and the Czech lands (1500–1854) from Dobrovolný et al. (2010), van Engelen et al.'s (2001) Low Countries summer classes to 1705, the Carpathian Basin index (Bartholy et al., 2004), Wroclaw from DOCU-CLIM (Burgdorf et al., 2023), Zafra (Fernández-Fernández et al., 2017) and Poland (Kilar, 2010).

**Sizes.** The Alpine June–August temperature series of Büntgen et al. (2011), with Büntgen et al. (2006) as a check. Czech and Bavarian oak latewood δ18O, rebuilt from Büntgen et al.'s (2021) raw samples as the yearly mean of sample deviations. Torbenson et al. (2023) calibrate it on station temperature sums with R² 0.487. Treydte et al.'s (2023, 2024) oak δ18O site chronologies from Lainzer Tiergarten (Vienna), Fontainebleau and Niepołomice, from 1600 or 1629.

Oak δ18O also records drought. With summer rainfall at Prague-Klementinum held fixed (Klein Tank et al., 2002; Menne et al., 2012), the three oak series' correlations with summer temperature fall from +0.40, +0.40 and +0.37 to +0.34, +0.34 and +0.28.

## Method

A summer's index (the mean of its June–August scores, a single summer score, or the Low Countries' May–September class) is regressed on the benchmark's standardised size with a cubic. The residual is signed by the size's direction, so a positive value means a summer rated more extreme than its size warrants. The memory gap is the number of years back to the most recent summer whose benchmark size has the same sign and is at least as large, among summers with an index, capped at 20. The placebo gap looks forward the same way. Tested summers have a size of at least 1 standard deviation and lie 20 years inside both ends of the record.

The memory slope is the least-squares slope of the signed residual on log(gap), with the absolute size and a linear year term as controls, and the statistic is the memory slope minus the placebo slope. Its one-sided p value comes from 2,000 permutations of calibration residuals in blocks of ten summers on record, and its interval from 2,000 bootstrap resamples of tested summers, singly and in ten-year blocks (Künsch, 1989). A region passes at p < 0.05.

The placebo removes artefacts symmetric in time, but not one-way ones such as tree-ring persistence or a record growing denser.

Each test's script, data and pass line were frozen, with its date, before it ran, and fixes after crashes changed no rule, though the window test's second crash followed its first printed result. The oak test was designed after the Alpine results, and the difference test after the first tree-ring test. The 24 permutation tests are six Alpine difference tests, nine regional and seven oak tests, and two null tests of the REACHES index of North China (Wang et al., 2018) against two temperature fields (PAGES Asia2k Members et al., 2013; King et al., 2021). The first instrumental run was void under its own placebo rule and was refrozen once. The raw Low Countries classes (KNMI, 2007) and Carpathian Basin June values were seen before their tests were frozen. Calibration R² values, Table 2 and the first simulations came after these tests and were not preregistered. Two later simulations were frozen on 8 December 2026, one rerun after a fix voided its first run, and their script entered the record only with that fix.

## Results

| Region | Size | Tested | Memory minus placebo (95% CI) | 10-year block CI | p |
|---|---|---|---|---|---|
| Switzerland | Alpine | 76 | +0.287 (+0.093 to +0.510) | +0.077 to +0.493 | 0.018 |
| Czech lands | Alpine | 62 | +0.271 (+0.048 to +0.485) | +0.117 to +0.421 | 0.025 |
| Low Countries | Alpine | 54 | +0.383 (+0.021 to +0.733) | −0.173 to +0.773 | 0.030 |
| Germany | Alpine | 68 | +0.148 (−0.061 to +0.392) | −0.094 to +0.368 | 0.11 |
| Carpathian Basin, any month | Alpine | 26 | +1.00 (+0.03 to +2.21) | | 0.011 |
| Carpathian Basin | Alpine | 14 | +1.22 | | 0.070 |
| Czech lands | Czech oak | 63 | −0.189 (−0.527 to +0.146) | −0.469 to +0.164 | 0.86 |
| Germany | Czech oak | 68 | −0.196 (−0.472 to +0.066) | −0.441 to +0.044 | 0.87 |
| Switzerland | Czech oak | 78 | −0.117 (−0.426 to +0.193) | −0.442 to +0.171 | 0.77 |
| Carpathian Basin | Lainzer Tiergarten | 14 | +0.319 | | 0.40 |
| Carpathian Basin, any month | Lainzer Tiergarten | 18 | +0.59 (−0.30 to +3.05) | | 0.14 |
| Low Countries | Fontainebleau | 19 | −0.206 (−0.933 to +0.633) | | 0.74 |

**Table 1.** Memory-minus-placebo slope per log year in each index's own units (the Low Countries' 1–9 classes, the others −3 to +3). p values are from the frozen runs, and rows with a block interval take both intervals from one post-hoc rerun. Switzerland on Czech oak and the Carpathian Basin with any month were reported only.

**Alpine benchmark.** Three regions pass (Table 1, Figure 2). The Carpathian Basin fails (p = 0.070). With Büntgen et al.'s (2006) series instead, only Switzerland passes (+0.246, p = 0.032), while Germany gives +0.174 (p = 0.067) and the Czech lands −0.028 (p = 0.55).

**Local benchmark.** The Czech oak explains 24.5% of the Czech index, against 8.0% for the Alpine series, both fitted in-sample. On the Czech, German and Swiss indices the difference is negative (Figures 1 and 2), and the German block interval reaches only +0.044. The Carpathian (14 summers) and Low Countries (19) oak tests have little power. No region passes against oak, against a line of at least two of four.

| Region and size | Frozen design | Cap 10 years | Cap 30 years | Prewhitened size | Source-density control |
|---|---|---|---|---|---|
| Switzerland, Alpine | +0.287 (0.020) | +0.368 (0.019) | +0.279 (0.019) | −0.029 (0.60) | +0.307 (0.021) |
| Czech lands, Alpine | +0.271 (0.020) | +0.317 (0.032) | +0.243 (0.024) | −0.036 (0.62) | +0.270 (0.027) |
| Germany, Alpine | +0.148 (0.10) | +0.239 (0.050) | +0.136 (0.11) | −0.010 (0.55) | +0.148 (0.10) |
| Low Countries, Alpine | +0.383 (0.029) | +0.465 (0.022) | +0.195 (0.14) | −0.180 (0.60) | +0.383 (0.029) |
| Czech lands, Czech oak | −0.189 (0.85) | −0.269 (0.87) | −0.201 (0.86) | −0.135 (0.76) | −0.198 (0.85) |
| Germany, Czech oak | −0.196 (0.87) | −0.170 (0.79) | −0.177 (0.87) | −0.247 (0.88) | −0.196 (0.87) |
| Switzerland, Czech oak | −0.117 (0.75) | −0.142 (0.76) | −0.171 (0.85) | −0.150 (0.77) | −0.139 (0.77) |

**Table 2.** Memory minus placebo (block-permutation p) with the gap capped at 10 or 30 years, the size replaced by its first-order autoregression residual, and the share of the previous 20 years with an index as a control, all from one post-hoc rerun.

**Robustness.** The Swiss and Czech Alpine passes hold under other caps and a record-density control, the Low Countries' fails with a 30-year cap (p = 0.14), and none survives prewhitening (Table 2). The Alpine series' lag-one correlation is +0.67, the Czech oak's +0.10. Prewhitening also redefines size and drops summers.

**Calibration and power.** I built 400 memory-free synthetic indices per benchmark strength, with index errors as persistent as the real residual's (+0.06 to +0.14) or with benchmark noise persistent at 0 to 0.6. Each run used 500 block permutations. The test passed 2.5% to 7% of the time, near its nominal 5%. A memory effect of 0.28 index units per log year, the Swiss and Czech Alpine size, added to synthetic indices on the Czech oak's gaps passed in 39% of runs, an upper bound since simulated gaps are exact. Against benchmarks matched to each series' lag-one correlation and R², memory-free indices passed 80% of the time on the Swiss Alpine row, 64% on the Czech, 58% on Büntgen et al. (2006) and 14% on the Czech oak.

![Figure 1](fig/fig1_summers.png)

**Figure 1.** Tested summers in the four primary regions on local oak (count in parentheses). Each point is a summer's rating error, the index minus what oak δ18O predicts, positive when rated more extreme, against years since the last comparable summer (top, memory) or to the next (bottom, placebo). Hollow points, with none within 20 years, sit at the cap, jittered. Lines are fits on log years.

![Figure 2](fig/fig2_benchmarks.png)

**Figure 2.** Memory-minus-placebo slope per region against the Alpine series and the nearest oak δ18O chronology (Czech oak; Fontainebleau for the Low Countries, Lainzer Tiergarten for the Carpathian Basin), with bootstrap 95 % intervals from the frozen runs (Table 1's come from a rerun) where at least 19 summers were tested; the dashed line marks no difference.

**Other tests.** The Kőszeg May–July reconstruction (Kiss et al., 2011), a frozen control built from vine and grain dates, is clean (+0.147, p = 0.21, 24 tested). Its interval (−0.191 to +0.510) cannot exclude an artefact of the passes' size. Against Central European instruments after 1780 (Dobrovolný et al., 2010), with monthly indices and the memory slope alone, the Czech lands show no slope (−0.009, 95% CI −0.120 to +0.104, 212 months) and Switzerland a negative one (−0.257, −0.455 to −0.058, 64 months). Poland, Wroclaw and Zafra, with 5 to 8 tested summers each, fail (p = 0.75 to 1.00), as does Wroclaw on Niepołomice oak (+0.005, p = 0.42, 16 tested, reported only).

## The window test of Song et al.

Song et al. (2026) re-standardise a tree-ring hydroclimate index over the w years before each year and find its rank correlation (Kendall τ) with chroniclers' drought and flood classes peaks at 20 to 40 years. A trailing window also filters slow variation, so two tests were frozen on 7 December 2026, after those above. The first reruns their data with forward windows, a direction no memory can use. Their result reproduces: τ = 0.190 over 208 years, highest at w = 18 with a 5.4% gain (Figure 3). Forward windows stay below the whole-period τ at every length, most at short ones (0.073 against a trailing 0.188 at w = 10), but the trailing-minus-forward gain in τ, +0.021 (95% CI −0.046 to +0.103), includes zero, so the test is inconclusive. Memory-free series with persistent tree-ring noise peaked at 14 to 40 years in 27% to 40% of runs, below the frozen 50% line for persistence mimicking the optimum. A later frozen simulation put chance at 30%. Yet 66% of random-phase copies of their series gained at least 5.4%, so such a gain is not evidence of memory. The forward deficit at short windows fits memory or a dating offset.

The second set five DOCU-CLIM indices to 1799, Czech annual (Dobrovolný et al., 2015) and Swiss summer precipitation (Pfister, 1992) and three Spanish rogation indices (Tejedor et al., 2019), against the Old World Drought Atlas within 1° of each site (Cook et al., 2015). A Low Countries sixth had too few years. Pooled, the trailing-minus-forward gain in τ was +0.011 (95% CI −0.022 to +0.041) while forward windows also gained (+0.014), which the frozen line calls not specific to memory. Read after the run, only the Swiss and northeast Spanish indices track the atlas (τ 0.344 and 0.165), and on both trailing windows beat forward ones in sign (+0.001 against −0.019, +0.052 against −0.002). The pooled forward gain comes from the three that barely track it (τ ≤ 0.024).

![Figure 3](fig/fig3_song_window.png)

**Figure 3.** Rank correlation of each documentary record with its tree-ring benchmark after re-standardising the benchmark over the past (blue) or future (orange) w years. The first panel is Song et al.'s Yellow River record, the others the European indices. The shading marks the frozen 14–40 year band, Song et al.'s 20–40 widened to take in the peak at 18.

## Discussion

The effect appears only against the Alpine series, not the better-fitting Czech oak. The smallest of the 24 p values, 0.011 (a reported-only Carpathian variant), does not survive Holm or Bonferroni correction. The three Alpine passes share one size series, and the Swiss and Czech indices one compilation.

Ring width carries too much slow variance (Franke et al., 2013), the Alpine series more than harvest dates or instruments (Ludescher et al., 2020), and has exaggerated Central European cooling (Büntgen et al., 2015a). A series carrying part of earlier summers, as the Alpine one does far more than the oak, mimics memory after a quiet run, enough to account for the Alpine passes.

Against Czech oak every interval excludes the Alpine size, though the test detects it only 39% of the time. Memory could also enter through the compilers, whose ratings differ (Adamson et al., 2022), and the test cannot separate them from the chroniclers. Song et al.'s optimum is no larger than random-phase series reach. A firmer test needs a local size measure tracking the record over centuries, and indices coded from written judgements alone.

## Acknowledgements

Claude (Anthropic, Claude Opus 5.5) located the data, wrote the analysis scripts and drafted this text, and a second instance reviewed it. The session logs are kept. I fixed each test's design before it ran, checked every number against the scripts and every source against its original, and edited the text. I am responsible for every claim. I acknowledge the data providers in the ECA&D project (Klein Tank et al., 2002; <https://www.ecad.eu>). The Low Countries indices are courtesy of the Royal Netherlands Meteorological Institute.

## Data availability

All series are open. NOAA's paleoclimate archive holds Dobrovolný et al. (2010, <https://doi.org/10.25921/w3yg-xe03>), Büntgen et al. (2011, <https://www.ncei.noaa.gov/pub/data/paleo/treering/reconstructions/europe/buentgen2011europe.txt>), Büntgen et al. (2021, <https://doi.org/10.25921/n4k0-bc86>), Treydte et al. (2023, <https://doi.org/10.25921/rt6p-df91>; its ISONET sites at <https://doi.org/10.5880/GFZ.4.3.2023.001>), Kiss et al. (2011, <https://doi.org/10.25921/jpc2-3w53>), the IMGW Polish indices (Kilar, 2010), Asia2k (<https://doi.org/10.25921/bcb0-gw86>), King et al. (2021, <https://doi.org/10.25921/vey7-kx38>) and the Old World Drought Atlas (Cook et al., 2015, <https://www.ncei.noaa.gov/pub/data/paleo/treering/reconstructions/europe/owda.nc>), accessed 24 November to 7 December 2026. Song et al.'s series are their article's Supplementary Data 1. DOCU-CLIM is at <https://doi.org/10.48620/167>, GHCN-Daily (station EZE00100082) at <https://doi.org/10.7289/V5D21VHZ>, and KNMI's Low Countries file (KNMI, 2007) in the Internet Archive. The frozen rules, their hashes and dates, the scripts and the manifest are deposited at Zenodo (DOI to follow).

## References

Adamson GCD, Nash DJ and Grab SW (2022) Quantifying and reducing researcher subjectivity in the generation of climate indices from documentary sources. *Climate of the Past* 18: 1071–1081. https://doi.org/10.5194/cp-18-1071-2022

Bartholy J, Pongrácz R and Molnár Z (2004) Classification and analysis of past climate information based on historical documentary sources for the Carpathian basin. *International Journal of Climatology* 24: 1759–1776. https://doi.org/10.1002/joc.1106

Battipaglia G, Frank D, Büntgen U, et al. (2010) Five centuries of Central European temperature extremes reconstructed from tree-ring density and documentary evidence. *Global and Planetary Change* 72: 182–191. https://doi.org/10.1016/j.gloplacha.2010.02.004

Brázdil R, Pfister C, Wanner H, et al. (2005) Historical climatology in Europe – the state of the art. *Climatic Change* 70: 363–430. https://doi.org/10.1007/s10584-005-5924-1

Büntgen U, Frank DC, Nievergelt D, et al. (2006) Summer temperature variations in the European Alps, A.D. 755–2004. *Journal of Climate* 19: 5606–5623. https://doi.org/10.1175/JCLI3917.1

Büntgen U, Tegel W, Carrer M, et al. (2015b) Commentary to Wetter et al. (2014): Limited tree-ring evidence for a 1540 European 'megadrought'. *Climatic Change* 131: 183–190. https://doi.org/10.1007/s10584-015-1423-1

Büntgen U, Tegel W, Nicolussi K, et al. (2011) 2500 years of European climate variability and human susceptibility. *Science* 331: 578–582. https://doi.org/10.1126/science.1197175

Büntgen U, Trnka M, Krusic PJ, et al. (2015a) Tree-ring amplification of the early nineteenth-century summer cooling in Central Europe. *Journal of Climate* 28: 5272–5288. https://doi.org/10.1175/JCLI-D-14-00673.1

Büntgen U, Urban O, Krusic PJ, et al. (2021) Recent European drought extremes beyond Common Era background variability. *Nature Geoscience* 14: 190–196. https://doi.org/10.1038/s41561-021-00698-0

Burgdorf A-M, Brönnimann S, Adamson G, et al. (2023) DOCU-CLIM: A global documentary climate dataset for climate reconstructions. *Scientific Data* 10: 402. https://doi.org/10.1038/s41597-023-02303-y

Cook ER, Seager R, Kushnir Y, et al. (2015) Old World megadroughts and pluvials during the Common Era. *Science Advances* 1: e1500561. https://doi.org/10.1126/sciadv.1500561

Dobrovolný P, Moberg A, Brázdil R, et al. (2010) Monthly, seasonal and annual temperature reconstructions for Central Europe derived from documentary evidence and instrumental records since AD 1500. *Climatic Change* 101: 69–107. https://doi.org/10.1007/s10584-009-9724-x

Dobrovolný P, Brázdil R, Trnka M, et al. (2015) Precipitation reconstruction for the Czech Lands, AD 1501–2010. *International Journal of Climatology* 35: 1–14. https://doi.org/10.1002/joc.3957

Fernández-Fernández MI, Gallego MC, Domínguez-Castro F, et al. (2017) The climate in Zafra from 1750 to 1840: temperature indexes from documentary sources. *Climatic Change* 141: 671–684. https://doi.org/10.1007/s10584-017-1910-7

Franke J, Frank D, Raible CC, et al. (2013) Spectral biases in tree-ring climate proxies. *Nature Climate Change* 3: 360–364. https://doi.org/10.1038/nclimate1816

Glaser R and Riemann D (2009) A thousand-year record of temperature variations for Germany and Central Europe based on documentary data. *Journal of Quaternary Science* 24: 437–449. https://doi.org/10.1002/jqs.1302

Kilar P (2010) IMGW 500 year Poland temperature and precipitation indices. IGBP PAGES/World Data Center for Paleoclimatology Data Contribution Series 2010-135. NOAA/NCDC Paleoclimatology Program [data set]. https://www.ncei.noaa.gov/access/paleo-search/study/10433

King JM, Anchukaitis KJ, Tierney JE, et al. (2021) A data assimilation approach to last millennium temperature field reconstruction using a limited high-sensitivity proxy network. *Journal of Climate* 34: 7091–7111. https://doi.org/10.1175/JCLI-D-20-0661.1

Kiss A, Wilson R and Bariska I (2011) An experimental 392-year documentary-based multi-proxy (vine and grain) reconstruction of May–July temperatures for Kőszeg, West-Hungary. *International Journal of Biometeorology* 55: 595–611. https://doi.org/10.1007/s00484-010-0367-4

Klein Tank AMG, Wijngaard JB, Können GP, et al. (2002) Daily dataset of 20th-century surface air temperature and precipitation series for the European Climate Assessment. *International Journal of Climatology* 22: 1441–1453. https://doi.org/10.1002/joc.773

KNMI (2007) Antieke waarnemingen: nederland_wi_zo, winter and summer indices 751–2000 [data set]. Archived at https://web.archive.org/web/20250525050351/https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/daggegevens/antieke_wrn/nederland_wi_zo.zip

Künsch HR (1989) The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics* 17: 1217–1241. https://doi.org/10.1214/aos/1176347265

Ludescher J, Bunde A, Büntgen U and Schellnhuber HJ (2020) Setting the tree-ring record straight. *Climate Dynamics* 55: 3017–3024. https://doi.org/10.1007/s00382-020-05433-w

Menne MJ, Durre I, Vose RS, et al. (2012) An overview of the Global Historical Climatology Network-Daily database. *Journal of Atmospheric and Oceanic Technology* 29: 897–910. https://doi.org/10.1175/JTECH-D-11-00103.1

Moore FC, Obradovich N, Lehner F, et al. (2019) Rapidly declining remarkability of temperature anomalies may obscure public perception of climate change. *Proceedings of the National Academy of Sciences* 116: 4905–4910. https://doi.org/10.1073/pnas.1816541116

Nash DJ, Adamson GCD, Ashcroft L, et al. (2021) Climate indices in historical climate reconstructions: A global state of the art. *Climate of the Past* 17: 1273–1314. https://doi.org/10.5194/cp-17-1273-2021

PAGES Asia2k Members, Cook ER, Krusic PJ, et al. (2013) Tree-ring reconstructed summer temperature anomalies for temperate East Asia since 800 C.E. *Climate Dynamics* 41: 2957–2972. https://doi.org/10.1007/s00382-012-1611-x

Pfister C (1992) Monthly temperature and precipitation in central Europe 1525–1979: quantifying documentary evidence on weather and its effects. In: Bradley RS and Jones PD (eds) *Climate since A.D. 1500*. London: Routledge, pp.92–117.

Pfister C (2009) Die „Katastrophenlücke" des 20. Jahrhunderts und der Verlust traditionalen Risikobewusstseins. *GAIA* 18: 239–246. https://doi.org/10.14512/gaia.18.3.10

Song S, Hu B, Findley DM, et al. (2026) Archival and palaeoenvironmental documentation of extreme climate events reveals generational amnesia in collective memory. *Nature Communications* 17: 11327. https://doi.org/10.1038/s41467-026-78922-x

Tejedor E, de Luis M, Barriendos M, et al. (2019) Rogation ceremonies: a key to understanding past drought variability in northeastern Spain since 1650. *Climate of the Past* 15: 1647–1664. https://doi.org/10.5194/cp-15-1647-2019

Torbenson MCA, Büntgen U, Esper J, et al. (2023) Central European agroclimate over the past 2000 years. *Journal of Climate* 36: 4429–4441. https://doi.org/10.1175/JCLI-D-22-0831.1

Treydte K, Liu L, Padrón RS, et al. (2023) European tree-ring oxygen isotope network from 1600–2013 CE. NOAA National Centers for Environmental Information [data set]. https://doi.org/10.25921/rt6p-df91

Treydte K, Liu L, Padrón RS, et al. (2024) Recent human-induced atmospheric drying across Europe unprecedented in the last 400 years. *Nature Geoscience* 17: 58–65. https://doi.org/10.1038/s41561-023-01335-8

van Engelen AFV, Buisman J and IJnsen F (2001) A millennium of weather, winds and water in the Low Countries. In: Jones PD, Ogilvie AEJ, Davies TD, et al. (eds) *History and Climate*. Boston, MA: Springer, pp.101–124. https://doi.org/10.1007/978-1-4757-3365-5_6

Wang P-K, Lin K-HE, Liao Y-C, et al. (2018) Construction of the REACHES climate database based on historical documents of China. *Scientific Data* 5: 180288. https://doi.org/10.1038/sdata.2018.288

Wetter O, Pfister C, Werner JP, et al. (2014) The year-long unprecedented European heat and drought of 1540 – a worst case. *Climatic Change* 125: 349–363. https://doi.org/10.1007/s10584-014-1184-2
