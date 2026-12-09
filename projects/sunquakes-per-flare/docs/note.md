# From-scratch sunquake detectors fail held-out tests

**Barnabás Kádár**, Independent researcher, United Kingdom  
ORCID: [0009-0009-3699-6907](https://orcid.org/0009-0009-3699-6907)  

## Abstract

Sunquakes, helioseismic waves some solar flares launch, are catalogued from holography maps a person vets, and cycle 25 has only single-event studies. I built holography detectors from scratch on public SDO/HMI Dopplergrams and tested them against a cycle-24 catalogue under rules frozen before they met held-out flares. Each flare was paired with a quiet window at the same position. No detector reached the frozen line of 80% recovery at a 5% false-alarm rate. The best variant detected 2 of 7 held-out strong flares, and a second detected 9 of 12 weaker flares while firing on 5 of 13 quiet windows. The samples were too small for a good detector to pass reliably. Post hoc, flares scored above their own flare-free window in 14 of 15 development pairs and all 9 scored weak held-out pairs, which separates flare windows from quiet ones but not sunquakes from flares without them.

## Introduction

Sunquakes were first seen after an X-class flare in 1996 (Kosovichev & Zharkova 1998), and holography egression maps imaged the same source soon after (A.-Donea et al. 1999). Cycle-24 catalogues were built with a person checking each map (Buitrago-Casas et al. 2015; Sharykin & Kosovichev 2020; Chen & Zhao 2021). Cycle 25 has single-event studies (Kosovichev et al. 2023) but no catalogue. A machine-learning detector on egression maps exists as a prototype with no published metrics (Mercea et al. 2023). I tested several automated detectors against the Sharykin and Kosovichev list.

## Data and method

HMI 45 s Dopplergrams (`hmi.V_45s`; Scherrer et al. 2012; Schou et al. 2012) were downloaded anonymously from JSOC for two-hour windows starting 55 minutes before each flare onset. Only frames with QUALITY 0 were kept, a window needed at least 155 of them, and gaps were filled linearly. Each window was remapped to a tracked 360 × 360 pixel heliographic patch at 0.03° per pixel and band-passed. Egression power came from acoustic holography in the 5–7 mHz band with a 15–45 Mm pupil (Lindsey & Braun 2000). Its Green's function was computed once, as the centre-to-ring cross-covariance of a quiet 255 Mm patch at disk centre in the frames of the X9.3 flare of 2017 September 6, and reused for every window. Macrae et al. (2018) instead tested one flare's egression power for statistical significance and confirmed it with directional holography and a time–distance diagram. On the 2011 February 15 X2.2 sunquake this pipeline found egression in the published band and place (Chen & Zhao 2021) but peaking late, so the tests below judge it, not holography. Each pixel's power was divided by its pre-onset mean, smoothed over 5 Mm. A window's score is the mean of the ten brightest pixels' peaks within the map's valid centre, about ±25″, from 5 frames before onset to 30 after, divided by the pre-onset 99.9th percentile of all pixels.

The rows are the 80 holography detections in Table 1 of Sharykin and Kosovichev's 113 flares. Sixty lay within 800″ of disk centre, had a position within 150″ of the table's distance and were outside the development region, and a seeded draw split them into 30 development and 30 held-out rows. Each flare was paired with a null at the same Carrington position 12–72 hours away, with no flare listed in the Heliophysics Events Knowledgebase (Hurlburt et al. 2012; NOAA SWPC flare records) in the window and no flare in the region from an hour before it. A test passed if at least 80% of scored flares were detected and fewer than 5% of scored nulls fired. It was inconclusive with fewer than 25 usable windows on a side for the first test, and with fewer than 6 scored flares or nulls for the strong and weak tests. Rows share several active regions and some windows overlap in time, yet the exact binomial 95% intervals below treat windows as independent.

## Results

**A time-distance stack.** A delay-and-sum of annulus signals at measured ray travel times in the 5–7 mHz band, frozen and run on the development rows, detected 1 of 21 usable flares (95% interval 0–24%) with 1 of 20 nulls firing. Its frozen verdict was inconclusive, with fewer than 25 usable windows on a side. A mid-run amendment counted windows lacking Carrington keywords as unusable.

**Holography on strong flares.** On the development windows holography put 9 of 21 flares above the highest null. The best of 144 variants (band, map statistic, site radius, scoring span) was the score above, centred on the largest Doppler jump. It put 12 of 21 above that null (AUC 0.87), 11 of them at class M4.7 or above, a class cut also chosen after seeing these scores. Frozen at a threshold of 1.92 and run on held-out flares of class M4.7 or above, it detected 2 of 7 (4–71%) with none of 8 nulls firing (0–37%), against 11 of 12 in development. The frozen scorer counted 3 of 9 because two windows were mapped twice, one detected and one missed. Part of the drop from development may come from the site rule placing the map away from the quake.

**Holography on weaker flares.** Centring on the catalogued flare position instead raised the development count from 12 to 15 of 19 flares at the highest development null (1.76). Frozen with that threshold, the 21 held-out flares below M4.7 gave 12 scored flares and 13 scored nulls. Nine flares were detected (43–95%) and 5 nulls fired (14–68%) (Figure 1).

![Figure 1](fig/fig1_weak.png)

**Figure 1.** Egression ratio (egression power over its pre-onset level) of the held-out flares below M4.7 (blue) and their quiet nulls (orange) under the frozen detector, threshold from the development nulls dashed. Lines join a flare to its own null, and unjoined points lack a scored partner.

The checks below were added after the tests and were not frozen. In all 9 weak held-out pairs where a flare and its own null both scored, the flare was higher (sign test p = 0.004), as in 14 of 15 development pairs. The strong held-out pairs were not compared. Since every null is flare-free, this separates flare windows from quiet ones. Flare-driven changes in the HMI line profile can raise egression without a sunquake (J. C. Martínez Oliveros et al. 2014), and testing that needs flares without one as controls, as below. Null scores show no clear relation to distance from disk centre (Spearman −0.14) or year (+0.18).

A last frozen test asked whether the flare-minus-null score ranks sunquakes above flares without one. It set 8 unseen sunquakes from Chen & Zhao (2021) and Buitrago-Casas et al. (2015) against 22 eligible flares in Sharykin and Kosovichev's table without a holography detection. The 2013 November 7 M2.4 flare is on both lists. A one-sided Mann–Whitney test at p < 0.05 needed 6 quakes and 10 controls. 7 quakes but only 9 controls scored, so it is inconclusive. Beside it, 2 of 7 quakes (95% interval 4–71%) and 1 of 9 controls (0–48%) exceeded 0.395, the 95th percentile of development null pairs.

A detector with a true recovery of 90% and false alarms of 2% would pass the strong test (6 of 7 needed, no null firing) with probability 0.72 and the weak test (10 of 12, no null firing) with probability 0.68.

## Discussion

Strong-flare recovery fell after a wide variant search, and quiet windows reached weak flares' levels. Seven held-out strong flares cannot settle a recovery rate, and Sharykin and Kosovichev's table has no unseen usable strong flare left. The quake-versus-flare test spent the unseen catalogued sunquakes within reach, so telling sunquakes from flares without them needs another catalogue.

## Acknowledgements

HMI data are courtesy of NASA/SDO and the HMI science team. Flare times and positions are from NOAA SWPC records served by the Heliophysics Events Knowledgebase.

## Data availability

The HMI Dopplergrams are public from JSOC (http://jsoc.stanford.edu, series `hmi.V_45s`). The code, window lists and logs are deposited on Zenodo at [doi:10.5281/zenodo.25020454](https://doi.org/10.5281/zenodo.25020454).

## Disclosure Statements

The GAI tool used was Claude Opus 5.5, through Claude Code (Anthropic 2026). It wrote the pipeline and tests under my direction and drafted this text, and I checked every number against the logs and am responsible for every claim.

## References

- Anthropic 2026, Claude Code, an agentic coding tool running Anthropic's Claude Opus models, https://www.anthropic.com/claude-code
- Buitrago-Casas, J. C., et al. 2015, Solar Physics, 290, 3151, doi:10.1007/s11207-015-0786-9
- Chen, R., & Zhao, J. 2021, ApJ, 908, 182, doi:10.3847/1538-4357/abd240
- Donea, A.-C., Braun, D. C., & Lindsey, C. 1999, ApJL, 513, L143, doi:10.1086/311915
- Hurlburt, N., et al. 2012, Solar Physics, 275, 67, doi:10.1007/s11207-010-9624-2
- Kosovichev, A. G., & Zharkova, V. V. 1998, Nature, 393, 317, doi:10.1038/30629
- Kosovichev, A. G., Sadykov, V. M., & Stefan, J. T. 2023, ApJ, 958, 160, doi:10.3847/1538-4357/acf9eb
- Lindsey, C., & Braun, D. C. 2000, Solar Physics, 192, 261, doi:10.1023/A:1005227200911
- Macrae, C., Zharkov, S., Zharkova, V. V., et al. 2018, A&A, 619, A65, doi:10.1051/0004-6361/201832896
- Martínez Oliveros, J. C., Lindsey, C., Hudson, H. S., & Buitrago Casas, J. C. 2014, Solar Physics, 289, 809, doi:10.1007/s11207-013-0358-9
- Mercea, V., Paraschiv, A. R., Lacatus, D. A., Marginean, A., & Besliu-Ionescu, D. 2023, Solar Physics, 298, 4, doi:10.1007/s11207-022-02081-7
- Scherrer, P. H., et al. 2012, Solar Physics, 275, 207, doi:10.1007/s11207-011-9834-2
- Schou, J., et al. 2012, Solar Physics, 275, 229, doi:10.1007/s11207-011-9842-2
- Sharykin, I. N., & Kosovichev, A. G. 2020, ApJ, 895, 76, doi:10.3847/1538-4357/ab88d1
