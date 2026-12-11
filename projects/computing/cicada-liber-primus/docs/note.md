# What the unsolved Liber Primus pages are not

**Barnabás Kádár**, Independent researcher, United Kingdom  
ORCID: [0009-0009-3699-6907](https://orcid.org/0009-0009-3699-6907)  

## Abstract

The Liber Primus is a runic book Cicada 3301 released in 2014. Fifty-six of its pages, 12,956 runes, remain unread. Their ciphertext holds 86 adjacent repeated runes where 1,000 shuffles of the same runes give a mean of 447 and a minimum of 388, and no other lag departs from chance. For an additive key independent of the plaintext, the doublet rate cannot fall below the plaintext's rarest difference step. On the solved English that floor is 0.0078, above the observed 0.0066 by less than sampling error, and in page-length stretches of 19th-century English never below 0.0106. Named key streams, rotor-like and historical ciphers and English running keys predict far more doublets or the wrong IoC. Over about six hundred rounds, key searches ran beside a difference-permuted null and mostly a planted-key control. None found a decryption the record could tell from chance. What remains is a key with no lag-1 structure from a source not tested, combined with a step that skips or redraws most would-be doublets.

## The text

The Liber Primus, the end of Cicada 3301's third recruitment puzzle, is 75 pages in the 29-rune Anglo-Saxon futhorc, each rune paired with a prime (the Gematria Primus). Solvers read the first 17 pages and two short pages near the end. The solved sections use Atbash, a shift, Vigenère with in-book words and, on page 56, a key stream of φ(p) over the primes. Each but Atbash adds a key rune modulo 29, and all leave some F runes unenciphered as interrupters.

I use the iddqd transcription (revision f2267b0), whose rune stream is identical to the cicada-solvers copy at all 15,933 positions and differs from scream314's (2023) at five. Its segments 7–15 hold the 56 unsolved pages. As a check, I read the 75 page images glyph by glyph with templates trained on lines whose counts agree with iddqd, so the check shares iddqd's labels. On the pages holding them the templates read 13,025 of 13,045 runes, every one equal to iddqd, and the five places where the two transcriptions differ read as iddqd's. On the image-read pairs the doublet share is 0.0068, as in iddqd on the same pairs. "Solved plaintext" means the six plain and Atbash-deciphered sections, 2,058 runes with an index of coincidence (IoC) of 1.79 × 29.

## The doublet shortage

The unsolved runes contain 86 places where a rune follows itself, a rate of 0.0066 against 1/29 = 0.0345 (Figure 1a). Over lags 1–60, lag 1 gives z −17.3, and lags 2–60 have a z mean of +0.03 with a standard deviation of 0.91 (Figure 1b). The rate is the same in every segment (chi-square 5.24, p 0.62), the gaps between doublets are geometric (coefficient of variation 0.94), and the same inside words and across word breaks (0.0063, 0.0079). The surviving doublets' runes are uniform (chi-square 27.8, df 28), and the 28 non-zero lag-1 differences are near flat (chi-square 41.2, df 27, p 0.039). Shuffle nulls are the standard test of an unsolved cipher (Bean 2021). Solvers have long read the shortage as each rune depending on the one before (SpiderPuck n.d.; CicadaSolvers 2021). Zhang (2026) counts the same 86, and 2026 public records reach a skip-or-redraw reading (Wedin 2026; Dukotah 2026; RiskAverseTech 2026; murphyaidan 2026), as agent workspaces probe the text (FlareZ123 2026). This note adds the bound below and the search record.

![Figure 1](fig/fig1_doublets.png)

*Figure 1. (a) Doubled runes on the unsolved pages (orange) against 1,000 shuffles of the runes within each segment (grey). (b) Equal runes at each lag above or below the shuffle expectation, in standard deviations; lag 1 in orange. The pooled shuffle in the text gives mean 447; these give 445.*

The rest of the ciphertext is flat. Column IoC is 0.99–1.01 × 29 at every period from 1 to 30, and rune frequencies have IoC 0.9999 × 29. Two batteries, of 23 and 16 statistics, were calibrated on known ciphers and run against doublet-matched and bigram-exact nulls at family-wise levels of 1% and 0.5%. Covering bigrams, sums, entropy, compression, linear complexity and isomorphs, they find nothing beyond first-order structure. The 23-statistic battery's one departure, an excess of wide runes at line starts (z +7.11), tracks glyph width and is the typesetting (below).

## Which keys the shortage disfavours

For c = p + k mod 29, a doublet needs the key difference to cancel the plaintext difference. If the key ignores the plaintext, the doublet rate is the overlap of the plaintext's and the key's difference distributions, which cannot fall below the plaintext's rarest difference step. On the solved English that floor is 0.0078, 16 of 2,052 pairs (95% bootstrap interval 0.0044–0.0117), above the observed 0.0066 (exact interval 0.0053–0.0082). A key at the floor gives 86 or fewer doublets with probability 0.07, and 0.31 once the floor's own error is included (`out/bounds/floor_interval_2026-12-05.out`). At the unsolved pages' length, in 1,354 windows from 295 Gutenberg texts by authors born 1800–1899, the floor runs 0.0106–0.0212. No window lets a key at its floor reach 86 doublets with probability 0.05, under a rule frozen before the texts were read, though after the count was known (`out/bounds/period_english_floor_2026-12-07.out`). The bound is decisive only against keys whose steps are spread out. Named numeric streams predict 0.032–0.065, and the key-difference distribution best fitting the observed differences gives 0.0173. The floor stays above the observed rate in Latin, Old English and eight modern languages (0.0085–0.0208), and under Atbash, reversal or prime-value reordering of an English plaintext. Finnish, one text, reaches 0.0052, and the key fitting it fails four other statistics.

The same argument bounds the doublet rate of ciphertext autokey over an additive key (0.0115), a transposition before the key (0.0156 or more), XOR on the 5-bit rune index (0.0131), multiplication in Z29\* (0.0068 or more, level with the image-read 0.0068) and homophones that redraw (0.0155–0.0219). Hill, bifid, rotor-like, convolution and Chaocipher constructions give about 0.034, historical cipher machines 0.034–0.040 and VIC-type hand ciphers up to 0.085. None of 75 single-bug mutations of a model of the solved pages' tool reaches the observed rate.

Two constructions pass the doublet test and fail others. A mixed-alphabet Alberti disk can meet the doublet rate, but every variant keeps bigram structure the pages lack. Two English rune streams summed, as in a running-key cipher (Griffing 2006), give IoC 1.0576 against the observed 0.9999, 96.8 standard deviations away.

These bounds assume a plaintext like the solved English or the other languages measured. The unsolved pages' word layer may not, since two-rune words make up 0.159 of words against 0.202–0.295 in 14 English texts. They say nothing of a key that reads the plaintext or ciphertext. That leaves a key with no lag-1 structure, generated numerically, by a hash or from a source not in hand, plus a step that skips or redraws about 81% of would-be doublets. Held-out accuracy separating skip from redraw is 0.485 and 0.545, chance level. The solved keyed sections do not avoid doublets, so the step is new in the unsolved pages.

## Searches

Most searches scored decryptions with a rune-trigram model trained only on the solved plaintext, as on historical ciphers (Megyesi et al. 2020, 2023), and the rest by IoC. They used a skip-aware beam that also recovers doublet-skip keys. Each ran beside the same search on difference-permuted text and, in most rounds, a key planted in solved text that had to clear the hit line. The hit line, −4.50 bits per rune, was set after the first null maxima (−5.06 to −4.93) were seen. The plant tests the pipeline, not power against a plaintext unlike the solved one. Some plants were recovered only in part, 22 rounds reached no decision and 12 were void. Run blind over 466–498 variants per section, the method ranks the true key first for all five enciphered solved sections. On the unsolved pages every section's best variant lies inside its null range.

Table 1 lists the main key sources. Each row's real maximum lies within 0.05 bits per rune of its null maximum, a margin read off the results. The few searches that touched the hit line were judged chance or without power there. Each null is one search, so no p-value attaches.

*Table 1. Key searches on the unsolved pages. Counts are decryptions or keys as each family ledger logs them, and a row's maxima may come from different sub-searches. Scores are mean trigram log-probabilities in bits per rune over the first 200 runes of a segment; higher is more English-like.*

| Key source | Decryptions | Real max | Null max |
|---|---|---|---|
| Hashes of 495 in-book seeds, chain offsets 0–31 | 95,040 | −4.915 | −4.890 |
| 3301's own files, every offset | 312 | −4.927 | −4.930 |
| RC4 and `openssl enc` | 55,440 | −4.925 | −4.908 |
| Ubuntu 12.04 and Mac generators, seeded from the book or the clock | 22,968 | −4.915 | −4.940 |
| Text-dependent compositions of the solved methods | 8,174 | −5.156 | −5.134 |
| Words, lines and sentences of outside texts as repeating keys | about 100,000 | −4.895 | −4.864 |
| The book's numbers, seeds and squares | over 76,000 | −4.923 | −4.921 |
| Affine substitution before a key | 175,392 | −4.912 | −4.877 |
| Doublets deleted after enciphering | 292,968 | −4.794 | −4.810 |

Outside texts, including those 3301 quoted, also ran as streams at every offset (real −4.841, null −4.887). OutGuess with 5,295 in-book keys extracted only the known 2014 payloads, and page 40's quoted speech tags match no key stream in over 51 million positions. Word lengths, which a rune-for-rune cipher preserves, match no known text among 39 local and 9,954 Project Gutenberg texts.

A null search does not prove a source absent. The best of T wrong decryptions scores like a single decryption with part of its key correct. A partial key therefore shows only above a floor that rises from half a key with scattered errors at T = 10² to three quarters at T = 10⁹, and from 0.3 to 0.5 for errors in blocks (Figure 2a). Across the 43 families in the calibration log, real and null maxima lie within 0.05 bits per rune of equality (Figure 2b), and a few later families sit up to 0.07 above their nulls, short of the line. Hash, generator and stream keys give no partial credit, since a neighbouring seed shares 0.026–0.042 of key runes.

![Figure 2](fig/fig4_closeness.png)

*Figure 2. (a) Mean trigram score of a single decryption against the share of its key that is correct (band: one standard deviation). (b) Each search family's best score on the unsolved pages against its best on difference-permuted ciphertext; the line marks equality.*

## Two side constraints

**Prime sums.** Solvers noted that solved lines sum to primes (scream314 2023). Of the 72 solved sentences, 47.2% have a prime Gematria sum, against 15.1% when the same words are reshuffled into sentences of the same sizes (p < 0.0001 with sentences as the unit). The share varies by section, from 1.00 in the Parable to 0.14 in a borrowed koan, so the test's unit overstates its precision. Words and transcription lines are at chance, and one wrong key rune per sentence removes the effect. On the unsolved pages it may not apply.

**Layout.** On the unsolved pages, lines were broken by pixel width in a proportional face, not by rune count. Total-fit, minimum-raggedness breaking (Knuth and Plass 1981) reproduces 0.826 of breaks against 0.687 for greedy filling. Adding a fitted 15 px to every rune's width lifts held-out reproduction from 0.819 to 0.903. The solved pages are undecided (0.578 against 0.517). No cost family reaches 0.95, so no program is identified. The rune face matches none of 261 public runic fonts, and only Primus, a 2020 tracing of the book, reproduces it.

## Leads closed

The community's period-13 anomaly on pages 54–55 replicates exactly (column IoC 1.379, z +4.16) but is the largest cell of a scan of its size, with global p 0.64–0.70. The line-start excess falls below its null once rune count and width are matched. A page-head coincidence excess, tested under a rule written down before the run, was not confirmed (rank 58 of 61, and 61 of 61 after a later plaintext correction). Page 48's 121 runes, read as an 11 × 11 square of primes, have a first row and column summing to 563 and 569, the dimensions of an image in 3301's 2016 hint. Found after the fact, its rows, columns, borders and 14 reading orders, as keys and grilles, give nothing.

## Method and AI use

Each round's decision rule was written into the round ledger before its runs, and every result is logged beside the script that made it. Claude Code (Anthropic 2026), mostly running Claude Opus 5.5 with Claude Opus 5 and Claude Sonnet 5 in some sessions, wrote and ran the searches, controls and statistics under rules I set, and drafted this note from the project record. I checked every number against the logs and take responsibility for the text.

## Data and code

Code, ledgers, round rules and logs: [github.com/barnabaskdr/centaur-renaissance](https://github.com/barnabaskdr/centaur-renaissance/tree/main/projects/computing/cicada-liber-primus). The page images and transcription are the community's (cicada-solvers 2024) and are not redistributed.

## References

- Anthropic (2026). Claude Code [software]. https://claude.com/claude-code
- Bean, R. W. (2021). Cryptodiagnosis of "Kryptos K4". *Proceedings of HistoCrypt 2020*, 25–33. https://doi.org/10.3384/ecp183153
- CicadaSolvers (2021). Solving session recap, November 15, 2021. https://pastebin.com/Yjv3xXGq
- cicada-solvers (2024). iddqd: Liber Primus transcription and page images. https://github.com/cicada-solvers/iddqd
- Dukotah (2026). cicada3301. https://github.com/Dukotah/cicada3301
- FlareZ123 (2026). liber-primus. https://github.com/FlareZ123/liber-primus
- Griffing, A. R. (2006). Solving the running key cipher with the Viterbi algorithm. *Cryptologia* 30(4), 361–367. https://doi.org/10.1080/01611190600789117
- Knuth, D. E., and Plass, M. F. (1981). Breaking paragraphs into lines. *Software: Practice and Experience* 11(11), 1119–1184. https://doi.org/10.1002/spe.4380111102
- Megyesi, B., Esslinger, B., Fornés, A., Kopal, N., Láng, B., Lasry, G., de Leeuw, K., Pettersson, E., Wacker, A., and Waldispühl, M. (2020). Decryption of historical manuscripts: the DECRYPT project. *Cryptologia* 44(6), 545–559. https://doi.org/10.1080/01611194.2020.1716410
- Megyesi, B., Sikora, J., Fornmark, F., Waldispühl, M., Kopal, N., and Mikhalev, V. (2023). Historical language models in cryptanalysis: case studies on English and German. *Proceedings of HistoCrypt 2023*, 120–129. https://doi.org/10.3384/ecp195701
- murphyaidan (2026). liberprimus. https://github.com/murphyaidanbusiness-ux/liberprimus
- RiskAverseTech (2026). cicada-ioc. https://github.com/RiskAverseTech/cicada-ioc
- scream314 (2023). cicada3301. https://github.com/scream314/cicada3301
- SpiderPuck (n.d.). Cicada 3301 Liber Primus ideas. https://pastebin.com/CxYrRfzx
- Wedin, J. (2026). liber-primus. https://github.com/jens-wedin/liber-primus
- Zhang, L. Y. (2026). LiberPrimusAnalysis. https://github.com/Leo-Y-Zhang/LiberPrimusAnalysis
