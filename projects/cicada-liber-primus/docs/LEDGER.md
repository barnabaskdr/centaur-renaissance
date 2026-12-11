# Liber Primus LP2: a negative-results ledger (draft, 2026-10-29)

The probe's results kept in publishable form; it is published only once the results are more substantial. Every number comes from `probe.md`, which wins on any conflict.

Each row is a cipher hypothesis about the 56 unsolved LP2 pages, the statistic that tests it, its null, and the logged result. The scripts live in this folder (shared modules in `src/liber_primus/core/`, one subpackage per method family, file names carrying the roadmap item) and the logs in `out/`, in the same method folders, which each script rewrites when run. Transcription: rtkd/iddqd commit f2267b0, whose rune stream equals cicada-solvers/iddqd (2024-10-12) at all 15,933 positions. "Solved plaintext" means the six plain and Atbash sections, deciphered: 2,058 runes, IoC 1.79 × 29.

## What the text itself shows

| Fact | Statistic | Null | Result |
|---|---|---|---|
| Doublets are rare | adjacent equal runes | 1,000 rune shuffles | 86 against mean 447 (min 388) |
| Rare at a constant rate | per-segment counts; gaps between doublets | constant-rate simulation; geometric gaps | chi-square 5.24 (p 0.62); gap CV 0.94 against 1.00 |
| The solved prose was written to prime sums | share of solved sentences whose Gematria sum is prime | 10,000 reshuffles of the same words into sentences | 0.472 against 0.151 (sd 0.042), p < 0.0001; translation lines 0.468 against 0.146; the borrowed koan story 0.14 |
| Only lag 1 is affected | coincidence rate at lags 1–60 | binomial from rune frequencies | lag 1 z −17.3; lags 2–60 z mean +0.03, sd 0.91 |
| Words do not matter | doublet rate inside words vs across breaks | — | 0.0063 against 0.0079 (1/29 = 0.0345) |
| Doublet runes are unremarkable | rune values of the 86 doublets; F beside them | uniform; any-pair F rate | chi-square 27.8 (df 28); 5 of 86 against 0.069 |
| Non-zero steps are flat | lag-1 difference shape, d 1–28 | uniform | chi-square 41.2 (df 27, p 0.039) |
| No periodic structure | column IoC at periods 1–30 | — | 0.99–1.01 × 29 throughout |
| Nothing else departs from randomness | 23 statistics (bigram, sums, prime values, entropy, compression, linear complexity over GF(29), positions) | doublet-matched texts with the same layout; family-wise 1% | 22 inside the line; English under a page-56 key with the skip rule departs at z +11.90 |
| Nothing beyond first-order structure | conditional mutual information at lags 2–3, three-term linear forms, repeated bigrams at periods 2–60; context vectors, isomorphs, gaps, word positions | bigram-exact shuffles; doublet-matched texts; family-wise 0.5% each | 0 of 16 depart; largest \|z\| 2.57 and 1.48 |
| Line starts favour wide runes | rune at line starts | as above | z +7.11; tracks glyph width (rho 0.728); within width classes p 0.10, so it is the typesetting |
| The prime constraint is on clauses and sentences, not layout | prime share of solved words, comma clauses and transcription lines | rune shuffles keeping unit lengths; word reshuffles keeping clause sizes | clauses 0.402 against 0.151 (p < 0.001); words 0.262 against 0.248 (p 0.185); lines 0.126 against 0.175 |
| Word lengths look like English | unsolved word lengths against the solved text, five English texts and geometric lengths | chi-square | solved text 140.2; other English 97–1,253; geometric 1,149 |
| Lag-5 echo in long words (descriptive) | within-word lag-5 matches by word length | 200 simulated chains with the real frequencies and doublet rate | 10+ runes 0.0625 against 0.0349 (p < 0.005); 6–7 runes p 0.28; LP1 p 0.245 |

## Families excluded

The table of excluded cipher families is in `docs/LEDGER-families.md`, continued in `docs/LEDGER-families-2.md` and `docs/LEDGER-families-3.md`.

## Our transcription from the page images

The 75 page JPEGs are read glyph by glyph with templates trained on lines whose rune counts agree with iddqd. Large initials and runes joined to the border vine are read separately.

- **On the unsolved pages** it reads 13,025 of 13,045 runes, every one equal to iddqd; the other 20 it set aside (`transcription/d1_transcribe_2026-10-29.out`).
- **The statistics hold on the images.** The doublet share (0.0068 on image-read pairs) and the flat column IoC (0.964–1.049) are properties of the page images.
- **Two sources compared.** At the five places iddqd and scream314 differ, the images side with iddqd.
- **One error shared by both.** Page 8 line 7 shows BELIEUE where both have the I and E swapped, in a plain section.
- **Unread elsewhere:** 108 runes of solved-section text set in a smaller font or in a two-rune line. Four large first runes were read differently by the templates, and the images, checked by eye, show iddqd's.

## The pages 54–55 period-13 anomaly

The column IoC of the difference stream at period 13 replicates exactly (1.3792) on our transcription, and a second transcription matches it rune for rune. It is not the page layout: no line holds 13 runes. It does not survive the scan that found it. Over 56 pages × periods 2–20 the largest z is +3.52 against a null maximum mean of +3.77 (p 0.64). Over the 48 adjacent page pairs, 54–55 at period 13 is the top cell, but the global p is 0.70.

## What remains open

A key with no lag-1 structure, from a source outside 3301's published artefacts and the 2014 Ubuntu toolkit seeded from the book, plus a step that skips or redraws on would-be doublets about 81% of the time. Outside texts named by the community, their words and lines, and the leads' numbers and phrases are now tested too. Liber Aleph, Gibson's Agrippa and Gödel, Escher, Bach are tested too. The one family #008.7 reopened, a mixed-alphabet Alberti disk whose key steps by one value, is closed again by round #009: every variant's ciphertext keeps the plaintext's bigram structure, which the unsolved pages lack, and its searches find nothing above their nulls. Keys through XOR or multiplication and homophonic redraws are bounded out, and what 3301 itself quoted or used in 2012–14 (Britannica's slice, Tennyson, Blake's Europe, the rune poem, its stage lines and numbers) finds nothing either. Neither do new readings of 3301's loose ends, or the solved pages' tool with any one of eleven plausible bugs. Statistics on the text alone cannot separate this from a cipher whose step is never zero; progress needs the key source, as page 56's prime stream was. Round #015 adds two handles. The solved prose's prime sentence sums give a test of any candidate plaintext that no trigram model provides. The 2016 hint singles out page 48's square, whose borders as plain repeating keys fail, which leaves open how the square is meant to be used. Rounds #016 and #017 add that the prime constraint sits on clauses and sentences, not words or lines, and that one wrong key rune per sentence removes it, so it can locate key errors. Page 48's rows, columns and centred block as keys, grilles or walking directions find nothing either. Doublets deleted rather than skipped are now searched under every K family. Round #018 tested both descriptive leads: the lag-5 echo inside long words is the match excess alone, with no English difference pattern and no lag-10 echo, and the F share after particular runes does not replicate on held-out pages. The prime gate, extended over whole segments of 6,512 real searches, passes none and is unrelated to the trigram score, so it is an independent check; at p < 0.001 it needs more sentences than one segment holds. Round #019 calibrates closeness: a single decryption's trigram score rises steadily with the share of key correct, but a large search's best wrong decryption already scores like a key half right, and every family's real maximum sits where its null does. Hash, generator and stream keys give no partial credit at all. Round #020 finds that scoring whole segments lowers the level a partial key must reach from 60% to 50% of the key, that no family gains from it, and that free hill-climbing turns any ciphertext English-like, so a near-miss is only measurable for a constrained key. Round #021 tried what 3301 could have taken from cryptography's history: none of the historical machines that change alphabet per letter lowers doublets on runes, a reflector cannot exist on an odd alphabet, and the keys its own tradition suggests (Liber AL's cipher line, Agrippa's squares, Trithemius's progressive keys, Soyga's tables, the cypherpunk texts and the common constants) find nothing above their nulls. Round #022 adds the VIC family of hand ciphers, which raise doublets or leave them at chance, and all 812 affine substitutions before a key; the deficit therefore needs an explicit check in 3301's tool. Round #024 formalises closeness: each search now has a floor, the share of key it would have to see, which rises from about half to three quarters of a scattered key between 10² and 10⁹ decryptions, and a branching decoder can test any substitution before a key blind to that substitution. Round #026 finds that the pages' lines were broken by pixel width in a proportional face, not by character count, so software that measured glyph widths set the layout.

## Caveats

- The page images are 2,400 × 3,600 px, and all 58 LP2 pages carry a 400 dpi density: 6 × 9 inches, the US trade-paperback size. The left margin does not alternate between odd and even pages (p 0.166), so they were set as single pages, not as a bound book's spreads.
- The English statistics come from 2,058 runes of solved plaintext. Latin, Old English and three pre-encodings of English keep the additive-key bound above the observed rate; other languages or pre-encodings are untested.
- Trigram decryption scores use a model trained on that small corpus.
- 3301's files carry no key material in their headers: two timestamps (January 2012, January 2014), GIMP, LEADTOOLS and LAME strings. The pages' rune face is one consistent digital font matching none of 261 public runic fonts; only Primus, a 2020 tracing of the book, reproduces it.
