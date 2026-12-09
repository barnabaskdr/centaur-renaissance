# Who is to blame? Hijacked victimhood in six populist leaders' speeches

**Barnabás Kádár**, Independent researcher, United Kingdom  
ORCID: [https://orcid.org/0009-0009-3699-6907](https://orcid.org/0009-0009-3699-6907)  

## Abstract

Some populist leaders cast the national majority as the victim of marginalised groups and the elites said to serve them, a strategy called hijacked victimhood, described from Orbán and Trump. I measured it in 1,636 speeches by Orbán, Trump, Erdoğan, Putin, Bolsonaro and Modi, coded by a language model under two codebooks taken from that account. Under the strict codebook (a marginalised group or its elite enablers as the villain), the model codes 41% of Orbán's speeches and 19% of Trump's first-term and 39% of his 2025 speeches, against 1–6% for the other four. Removing the codebook's named examples raised Bolsonaro's to near Trump's first-term share in a check on 40 speeches. Under a broad codebook that also counts foreign powers and domestic elites, Erdoğan (60%) and Bolsonaro (49%) come close to Orbán (64%). Orbán's and Trump's strict counts hold with names masked. The coder agreed with trained coders on a related German task only under their own instructions, and with a second model family that itself failed that task. No human has checked these speeches for false positives, so every share is one model's reading.

**Keywords:** hijacked victimhood; populism; political rhetoric; large language models; text annotation; comparative politics

## Introduction

Claims of victimhood have become a resource of the powerful (Chouliaraki, 2024), and populists in office keep claiming it (Meijen and Vermeersch, 2023). Barton Hronešová and Kreiss (2024) describe one such strategy they call hijacked victimhood. A leader casts a dominant group as the victim of marginalised groups, migrants, sexual minorities or the left, and of the elites said to enable them. They showed it by close reading of Orbán's speeches from 2018 to 2022 and Trump's from 2020. A single-case study has since applied it to Sara Duterte (Buenavista Morallo, 2026), and Voit et al. (2025) coded victimhood claims across German party manifestos. A qualitative comparison names victimhood narratives as a tool shared by populist leaders in five countries, without rates or the victimiser's identity (Logu, 2025), but no study I found has measured the strategy across leaders on a common scale.

Comparative work on populist speech, such as the Global Populism Database (Hawkins, 2009; Hawkins et al., 2019), grades how populist a leader sounds rather than whom the leader blames, and Rakovics and Boda (2025) traced migration themes in Orbán's English speeches. Victimhood has been read in populist humiliation narratives (Homolar and Löfflmann, 2021) in single speeches by Trump and Erdoğan (Al-Ghazzi, 2021) and one country at a time, as in the AKP's religious populism (Yilmaz, 2024; Arısan, 2022). Automated coding has stayed inside one legislature or speaker. A classifier of collective victimhood narratives covered 4.2 million US congressional speeches and the Northern Ireland Assembly (Craig, 2025), and a weaponised-victimhood tagger one US politician's speeches, with no reported agreement (Butcher and De La Iglesia, 2025).

This paper compares six populist leaders who differ in region and language. The project began as a test of whether Orbán borrowed Trump's framing, a design that failed its frozen lines and was dropped, and the comparison here was set one leader at a time, without preregistration. It asks whether Orbán and Trump, the cases the concept was built on, use the strategy more often than the others, and whether the others' difference lies in whom they blame.

## Data

| Leader | Source | Window | Speeches |
|---|---|---|---|
| Orbán | abouthungary.hu, the government's English pages (Wayback) | 2019 Q3–2025 | 576 |
| Trump | American Presidency Project, spoken addresses and remarks | 2017–21, 2025 | 505 |
| Bolsonaro | gov.br Planalto speech pages, Portuguese (Wayback) | 2019–22 | 80 |
| Erdoğan | tccb.gov.tr speeches, Turkish | 2018–25 | 160 |
| Putin | en.kremlin.ru transcripts, English (Wayback list pages) | 2018–25 | 155 |
| Modi | pmindia.gov.in speeches, English | 2018–25 | 160 |

Erdoğan's, Putin's and Modi's samples were drawn in seeded random order from the dated list of speeches, five a quarter, keeping texts of at least 1,500 characters. Bolsonaro's were drawn twenty a year, since his archived pages carry only the year. Orbán's 576 are a pilot of about five a quarter and every other dated captured page in the window, so later years weigh more. Both Orbán samples predate a fetcher fix and come from the 695 of 775 pages then dated (711 after it). Trump's 505 are a pilot of 105 and 200 speeches from each term, so 2025 weighs far more than its share of his speeches, and Table 1 reports his terms apart.

Orbán's frame is the 775 Wayback captures of his offline site. Putin's is 1,937 transcripts from archived Kremlin list pages, and Bolsonaro's the archived speech pages. Which pages were captured depends on crawl timing, not tested against content. Orbán's, Putin's and Modi's texts are government English renderings, Erdoğan's were coded in Turkish and Bolsonaro's in Portuguese.

## Coding

Strategic victimhood (SV) is a claim that the in-group, or the leader standing for it, is harmed or faces harm. The strict codebook counts a speech as hijacked victimhood (HV) when an SV claim names a marginalised group as the victimiser, or an elite cast as that group's enabler, with the in-group framed as righteous. Aggression by a foreign state alone is not HV. Its named examples come from the source paper's two cases, such as migrants and LGBTQ people as groups and Brussels, Soros and Democrats as enablers. The broad codebook follows the source paper's own table of victimisers, which also lists "Great Powers". It counts a dominant group claiming victimhood against marginalised groups or against elites, institutions, opponents or foreign powers.

Claude Sonnet 5.5, called through the Claude Code command line at default sampling settings, coded each whole speech once under each codebook, with no tools, the speech fenced as data and the leader named in the prompt. No speech was recoded for stability. A speech is HV if any passage in it is. Each validation step and its pass line was frozen before its labels were drawn, with two exceptions. The Turkish recall hand codes were frozen after the coder ran. The Putin sample was begun before its freeze was recorded, and its run was duplicated under one seed, labelling 160 transcripts of which the final sample's 155 are scored. One frozen scoring script read the wrong strict-label path and was corrected after its labels were written, changing no label. Language models beat crowd workers on several annotation tasks (Gilardi et al., 2023), but their agreement with experts varies by task (Ziems et al., 2024; Ornstein et al., 2025) and by how closely they follow a codebook (Halterman and Keith, 2025). They have also been used to code populism in Trump's speeches (Chalkidis et al., 2026).

The first check failed. On 300 German manifesto passages coded by Voit et al.'s trained coders, the model under this paper's SV definition reached only Krippendorff's (2004) α = 0.40 against them, below the frozen line of κ = 0.6. With Voit et al.'s own instructions it reached α = 0.66 (recall 0.76, precision 0.88), where their coders agreed with each other at Fleiss' κ = 0.6, and it became the coder on that basis. This checks the SV step only, on Voit et al.'s construct, since they do not code who the victimiser is. Of the 28 speeches Barton Hronešová and Kreiss cite, all of which they read as HV, the broad codebook marked 26 and the strict 23. A local open-weights model (Qwen3.8-27B; Yang et al., 2025) failed both manifesto checks (α = 0.16 and 0.30), but on 80 speeches from Orbán, Trump, Erdoğan and Putin it agreed with Claude at α = 0.74 strict and 0.67 broad. That is agreement between models, not validation, and Putin's 20 speeches, which both coded 0, raise it.

Three checks followed a cold read, none preregistered. On 40 speeches per leader with the leader's name and country masked, and the party for Orbán, Erdoğan and Modi, the strict codes agreed with the census at κ = 0.86 and the broad at 0.89. Orbán's and Trump's strict counts held, and Bolsonaro's rose from 2 to 6 of 40. With the named examples also removed, agreement was κ = 0.81, Bolsonaro's count 8 and Trump's 11. Every Orbán page carries a headline footer naming him, and the census coded it. Cutting it from 80 pages lost 1 strict code, gained 2, and gained 6 broad ones.

## Results

### How often

| Leader | Speeches | Strict HV | Broad HV |
|---|---|---|---|
| Orbán | 576 | 0.41 (0.37–0.45) | 0.64 (0.60–0.67) |
| Trump, first term | 285 | 0.19 (0.15–0.24) | 0.39 (0.33–0.44) |
| Trump, 2025 | 220 | 0.39 (0.33–0.46) | 0.61 (0.54–0.67) |
| Bolsonaro | 80 | 0.06 (0.03–0.14) | 0.49 (0.38–0.60) |
| Erdoğan | 160 | 0.02 (0.01–0.05) | 0.60 (0.52–0.67) |
| Putin | 155 | 0.01 (0.00–0.05) | 0.10 (0.06–0.16) |
| Modi | 160 | 0.01 (0.00–0.03) | 0.09 (0.06–0.15) |

**Table 1.** Share of speeches coded HV, with Wilson (1927) 95% intervals that treat speeches as independent. Trump's split by term was added during review.

![Figure 1](fig/fig1_shares.png)

**Figure 1.** Share of each leader's sampled speeches the model coded hijacked victimhood under the strict codebook (circles) and the broad codebook (diamonds), with Wilson 95% intervals, unadjusted for length. Sample sizes are in parentheses.

In a logistic model on the held-out samples (448 Orbán, 400 Trump) holding log length and event type (rally, interview, press, speech, other) fixed, Trump's odds of a strict HV speech are 0.47 times Orbán's (0.31–0.72). The other four have 1 to 5 strict HV speeches each, too few for an odds ratio. Their frozen lines asked for a strict share between 0.10 and 0.90, and all four failed, which ended each as a strict series.

A check added after the results were read, and not preregistered, takes 2019–20 alone, the one window all six share. There the strict shares are 39% for Orbán (31 of 79), 24% for Trump and 0–5% for the others. Trump's length-adjusted odds are 0.30 times Orbán's, with a rough interval of 0.12–0.68 from resampling only 8 quarters. Under the broad codebook Erdoğan (65%) and Bolsonaro (55%) are level with Orbán (56%) there.

### Who is blamed

Under the broad codebook Bolsonaro matches Orbán with length held fixed (odds ratio 0.81, 0.48–1.37), while Putin and Modi stay low under both.

Twenty random broad HV speeches per leader were read. For Erdoğan, 16 of 20 claim that Turkey or its people are wronged. Across the 20 the villains are foreign powers (8), the old secular establishment, coup-makers or the main opposition (8) and terrorist groups (3), never a marginalised group, as close readings of his discourse found (Al-Ghazzi, 2021; Arısan, 2022). Three of the four misses are solidarity with Palestinians, so part of his broad share is not in-group grievance. For Bolsonaro, 19 of 20 claim that Brazil, Brazilians, Christians, families or his government are wronged. His villains are domestic elites (14), mostly the left, the press and the courts, then foreign critics of Brazil's Amazon policy (4), and once the landless movement and indigenous land claims. One of his passages is a governor's words in a recorded meeting.

In the model's coding, Erdoğan and Bolsonaro voice majority grievance near Orbán's rate but blame elites and foreigners.

### Change over time

Orbán's strict share shows no trend over 2019–25: +0.005 a year (95% −0.021 to +0.030) on the 448 held-out speeches, 3 to 89 a half-year, and +0.023 (−0.022 to +0.068) on the pilot sample, balanced by quarter. It is highest in his mostly radio interviews, 100 of 175 held-out.

Trump's rose. Strict HV appears in 41 of 200 first-term speeches in the held-out sample and 76 of 200 from 2025. With length and event type held fixed, the second term's odds are 2.17 times the first's (1.28–3.67). The rise is in press exchanges, 18 of 96 first-term and 48 of 129 in 2025. The 2025 archive holds almost no rallies. The pilot found almost no HV before mid-2018, so a trend through the first term would look the same.

## Limits

No human coder has checked these labels, and a closed model's labels cannot be regenerated exactly (Palmer et al., 2023). The only human labels on this task are the source paper's 28 positives, so recall is checked but the false-positive rate, on which every share rests, is not. The precision reads, the Turkish recall check and the hand codes for the source-paper check's 15 uncited speeches were made by a second Claude model (Opus), so their agreement with the coder may be inflated.

The strict codebook was built from Orbán's and Trump's villains and the prompt names the leader, so it may favour those two. Masking kept their counts, but removing the examples brought Bolsonaro near Trump's first term, so the gap between them may be the codebook's. The broad codebook over-counts. On 15 speeches outside the source paper it marked 4 of the 12 that a separate read coded negative, so the broad shares are upper bounds. A codebook built on two Western cases may miss forms of collective victimhood (Bar-Tal et al., 2009; Noor et al., 2017) such as Hindu-nationalist majority grievance (Chatterji et al., 2019).

The unit is the whole speech, so one passage counts as much as a speech built on the theme. Only the Turkish coding was checked by language, with no Portuguese check and no check on who speaks in Bolsonaro's transcripts. Event type was coded only for Orbán and Trump, so Putin's and Modi's low shares may partly reflect what their archives publish.

## Acknowledgements

Claude Sonnet 5.5 (Anthropic) coded every speech. Claude Opus 5.5 (Anthropic) drafted the codebooks from the source paper, made the precision and recall reads, wrote the analysis code and drafted this text. Qwen3.8-27B provided the second-family agreement check. I designed the study, chose each step, and checked every fact and number in the text against the logged outputs. I am responsible for every claim. The model's labels cannot be regenerated exactly and the session transcripts are not kept, but the kept labels, code and logs reproduce every statistic.

## Statements and Declarations

**Declaration of conflicting interests.** The author declares no potential conflicts of interest with respect to the research, authorship and/or publication of this article.

**Funding.** The author received no financial support for the research, authorship and/or publication of this article.

**Ethical considerations.** The study analyses public speeches by heads of government and involves no human participants.

### Data availability

The speeches come from [https://abouthungary.hu](https://abouthungary.hu), [https://www.presidency.ucsb.edu](https://www.presidency.ucsb.edu) (Woolley and Peters, n.d.), [https://www.gov.br/planalto](https://www.gov.br/planalto), [https://www.tccb.gov.tr](https://www.tccb.gov.tr), [http://en.kremlin.ru](http://en.kremlin.ru) and [https://www.pmindia.gov.in](https://www.pmindia.gov.in), the archived ones through the Wayback Machine (https://web.archive.org). Voit et al.'s coded manifesto passages are at [https://osf.io/hc9rv](https://osf.io/hc9rv) under CC BY 4.0. Kremlin transcripts are reused under Creative Commons Attribution 4.0 (www.kremlin.ru), and Planalto pages are published under Creative Commons Atribuição-SemDerivações 3.0. American Presidency Project texts remain subject to its terms, so the deposit holds only their identifiers, dates and lengths, as it does for the other archives. The scripts, codebooks, prompts, capture lists without speech text, labels and logs will be deposited at Zenodo on submission.

## References

Al-Ghazzi O (2021) We will be great again: Historical victimhood in populist discourse. *European Journal of Cultural Studies* 24(1): 45–59. https://doi.org/10.1177/1367549420985851

Arısan M (2022) Populism, victimhood and Turkish foreign policy under AKP rule. *Turkish Studies* 23(5): 681–700. https://doi.org/10.1080/14683849.2022.2106131

Bar-Tal D, Chernyak-Hai L, Schori-Eyal N, et al. (2009) A sense of self-perceived collective victimhood in intractable conflicts. *International Review of the Red Cross* 91(874): 229–258. https://doi.org/10.1017/s1816383109990221

Barton Hronešová J and Kreiss D (2024) Strategically hijacking victimhood: A political communication strategy in the discourse of Viktor Orbán and Donald Trump. *Perspectives on Politics* 22(3): 717–735. https://doi.org/10.1017/s1537592724000239

Buenavista Morallo A (2026) Hijacked victimhood: The political communication strategy of Vice President Sara Duterte in Congress hearings. *KOME* 14(1). https://doi.org/10.17646/kome.of.34

Butcher S and De La Iglesia B (2025) Mapping weaponised victimhood: A machine learning approach. In: *Proceedings of the 17th International Joint Conference on Knowledge Discovery, Knowledge Engineering and Knowledge Management*, pp. 216–223. https://doi.org/10.5220/0013673600004000

Chalkidis I, Brandl S and Aslanidis P (2026) Identifying fine-grained forms of populism in political discourse: A case study on Donald Trump's presidential campaigns. In: *Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics*, pp. 919–936. https://doi.org/10.18653/v1/2026.eacl-long.40

Chatterji AP, Hansen TB and Jaffrelot C (eds) (2019) *Majoritarian State: How Hindu Nationalism is Changing India*. Oxford: Oxford University Press. https://doi.org/10.1093/oso/9780190078171.001.0001

Chouliaraki L (2024) *Wronged: The Weaponization of Victimhood*. New York: Columbia University Press. https://doi.org/10.7312/chou19328

Craig C (2025) *Collective Victimhood Narratives in Legislative Speeches from the United States and Northern Ireland*. PhD Thesis, Trinity College Dublin, Ireland. https://hdl.handle.net/2262/111466

Gilardi F, Alizadeh M and Kubli M (2023) ChatGPT outperforms crowd workers for text-annotation tasks. *Proceedings of the National Academy of Sciences* 120(30): e2305016120. https://doi.org/10.1073/pnas.2305016120

Halterman A and Keith KA (2025) Codebook LLMs: Evaluating LLMs as measurement tools for political science concepts. *Political Analysis* 34(2): 188–204. https://doi.org/10.1017/pan.2025.10017

Hawkins KA (2009) Is Chávez populist? Measuring populist discourse in comparative perspective. *Comparative Political Studies* 42(8): 1040–1067. https://doi.org/10.1177/0010414009331721

Hawkins KA, Aguilar R, Castanho Silva B, et al. (2019) Global Populism Database. Harvard Dataverse. https://doi.org/10.7910/DVN/LFTQEZ

Homolar A and Löfflmann G (2021) Populism and the affective politics of humiliation narratives. *Global Studies Quarterly* 1(1): ksab002. https://doi.org/10.1093/isagsq/ksab002

Krippendorff K (2004) Reliability in content analysis: Some common misconceptions and recommendations. *Human Communication Research* 30(3): 411–433. https://doi.org/10.1093/hcr/30.3.411

Logu K (2025) Mechanisms of democratic erosion: Analysing populist rhetoric across international contexts. *International Journal of Innovative Research and Scientific Studies* 8(3): 607–620. https://doi.org/10.53894/ijirss.v8i3.6586

Meijen J and Vermeersch P (2023) Populist memory politics and the performance of victimhood: Analysing the political exploitation of historical injustice in Central Europe. *Government and Opposition* 59(3): 932–950. https://doi.org/10.1017/gov.2023.10

Noor M, Vollhardt JR, Mari S, et al. (2017) The social psychology of collective victimhood. *European Journal of Social Psychology* 47(2): 121–134. https://doi.org/10.1002/ejsp.2300

Ornstein JT, Blasingame EN and Truscott JS (2025) How to train your stochastic parrot: Large language models for political texts. *Political Science Research and Methods* 13(2): 264–281. https://doi.org/10.1017/psrm.2024.64

Palmer A, Smith NA and Spirling A (2023) Using proprietary language models in academic research requires explicit justification. *Nature Computational Science* 4(1): 2–3. https://doi.org/10.1038/s43588-023-00585-1

Rakovics Z and Boda Z (2025) Shaping migration discourse: A text analysis of Prime Minister Viktor Orbán's speeches. *Central and Eastern European Migration Review*. https://doi.org/10.54667/ceemr.2025.22

Voit M, Köhler L, Matern S, et al. (2025) Victimhood claims in German political manifestos. *Political Psychology* 47(3). https://doi.org/10.1111/pops.70088

Wilson EB (1927) Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association* 22(158): 209–212. https://doi.org/10.1080/01621459.1927.10502953

Woolley JT and Peters G (n.d.) The American Presidency Project. Santa Barbara: University of California, Santa Barbara. https://www.presidency.ucsb.edu

Yang A, Li A, Yang B, et al. (2025) Qwen3 technical report. arXiv:2505.09388. https://arxiv.org/abs/2505.09388

Yilmaz I (2024) Multi-layered religious populist victimhood discourses in AKP's Turkey. SSRN. https://doi.org/10.2139/ssrn.4675238

Ziems C, Held W, Shaikh O, et al. (2024) Can large language models transform computational social science? *Computational Linguistics* 50(1): 237–291. https://doi.org/10.1162/coli_a_00502
