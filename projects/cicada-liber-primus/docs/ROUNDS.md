# Cicada 3301: round index

One row per round, added when it is recorded; the bet's design is `notes/ROADMAP.md`.

Rounds are numbered in the order they ran, zero-padded so `#007` never matches `#072`; an item is `#055.1`. Script and output filenames keep the old letters (`bh1_periods.py` is #055.1). Each round's rules, committed before its runs, and its results are its `# Round NNN` section of `docs/rounds/<NN0>-<NN9>.md`, ten rounds a file, linked as `docs/rounds/590-599.md#round-593`; a new round appends its section, and a round ending in 0 starts the next file. Older scripts and records that name `docs/rounds/NNN.md` mean that section. `# Round 000` holds the first rounds, before the numbering. The joint results of #013 and #014 are in `# Round 013`, and of #016 and #017 in `# Round 016`.

| # | Old letter | Thread | Topic |
|---|---|---|---|
| [#001](rounds/000-009.md#round-001) | A | Statistics | pages 54–55 |
| [#002](rounds/000-009.md#round-002) | B | Statistics | pages 0–53, cheap side tests |
| [#003](rounds/000-009.md#round-003) | C | Planning | a contribution with or without a solve |
| [#004](rounds/000-009.md#round-004) | D | Bounds | after rounds #001–#003 |
| [#005](rounds/000-009.md#round-005) | P | Makers | narrow the makers' profile to constrain the method |
| [#006](rounds/000-009.md#round-006) | E | Keys | hypotheses from 3301's toolkit |
| [#007](rounds/000-009.md#round-007) | S | Statistics | departures from randomness besides the doublets |
| [#008](rounds/000-009.md#round-008) | K | Keys | outside key sources |
| [#009](rounds/000-009.md#round-009) | L | Bounds | mixed-alphabet Alberti disk |
| [#010](rounds/010-019.md#round-010) | M | Keys | in-puzzle key sources nobody has tried |
| [#011](rounds/010-019.md#round-011) | N | Bounds | non-additive operations and homophones |
| [#012](rounds/010-019.md#round-012) | K′ | Keys | running keys over every offset, and GEB's koans |
| [#013](rounds/010-019.md#round-013) | Q | Keys | 3301's loose ends as instructions |
| [#014](rounds/010-019.md#round-014) | R | Bounds | a bug in 3301's own tool |
| [#015](rounds/010-019.md#round-015) | T | Statistics | questions from the information landscape |
| [#016](rounds/010-019.md#round-016) | U | Bounds | round #015's new questions and the community's remaining families |
| [#017](rounds/010-019.md#round-017) | V | Bounds | more community rows and the 2016 sentence read literally |
| [#018](rounds/010-019.md#round-018) | W | Bounds | the questions rounds #016 and #017 raised |
| [#019](rounds/010-019.md#round-019) | X | Calibration | how close is each search? |
| [#020](rounds/020-029.md#round-020) | Y | Calibration | making partial keys visible |
| [#021](rounds/020-029.md#round-021) | Z | Bounds | hypotheses from cryptography history |
| [#022](rounds/020-029.md#round-022) | AA | Bounds | the questions round #021 raised |
| [#023](rounds/020-029.md#round-023) | AB | Bounds | the questions round #022 raised |
| [#024](rounds/020-029.md#round-024) | AC | Calibration | a formal gradient of closeness |
| [#025](rounds/020-029.md#round-025) | AD | Keys | the substitution-blind search and Playfair framing |
| [#026](rounds/020-029.md#round-026) | AE | Keys | open questions from rounds #023 to #025 |
| [#027](rounds/020-029.md#round-027) | AF | Layout | the layout and wrong-key questions from rounds #024 and #026 |
| [#028](rounds/020-029.md#round-028) | AG | Layout | what the line starts and the balanced breaking mean |
| [#029](rounds/020-029.md#round-029) | AH | Layout | width and measure behind the line breaks |
| [#030](rounds/030-039.md#round-030) | AI | Layout | locating the line-start excess |
| [#031](rounds/030-039.md#round-031) | AJ | Layout | the two halves of the unsolved pages |
| [#032](rounds/030-039.md#round-032) | AK | Layout | segment 15 |
| [#033](rounds/030-039.md#round-033) | AL | Layout | calibrating the line-start test |
| [#034](rounds/030-039.md#round-034) | AM | Layout | synthetic calibration of the line-start test |
| [#035](rounds/030-039.md#round-035) | AN | Layout | the plaintext's own line-start signal |
| [#036](rounds/030-039.md#round-036) | AO | Layout | cycling, the segment slice and a line-number key |
| [#037](rounds/030-039.md#round-037) | AP | Layout | the fine match on uncycled texts, and whole words at line starts |
| [#038](rounds/030-039.md#round-038) | AQ | Layout | the fine match at distinct positions, and word length at line starts |
| [#039](rounds/030-039.md#round-039) | AR | Layout | the test's reach, the typesetting rule and the doublet survivors |
| [#040](rounds/040-049.md#round-040) | AS | Layout | restarts at structural starts, the spacing of survivors and the missed breaks |
| [#041](rounds/040-049.md#round-041) | AT | Layout | a short-word rule and a narrower measure for the line breaks, and state in the survival step |
| [#042](rounds/040-049.md#round-042) | AU | Layout | advance widths, line-final words and uneven paragraphs |
| [#043](rounds/040-049.md#round-043) | AV | Layout | pages under advance widths, the shape of the advance and the word space |
| [#044](rounds/040-049.md#round-044) | AW | Layout | the bearing measured on the page images |
| [#045](rounds/040-049.md#round-045) | AX | Layout | which widths set the lines |
| [#046](rounds/040-049.md#round-046) | AY | Layout | were the lines broken before encipherment? |
| [#047](rounds/040-049.md#round-047) | AZ | Layout | why part 1 does not fit, and a measure per page |
| [#048](rounds/040-049.md#round-048) | BA | Layout | what is on part 1's pages besides the text |
| [#049](rounds/040-049.md#round-049) | BB | Layout | part 1 at part 2's leading, and without its unfound lines |
| [#050](rounds/050-059.md#round-050) | BC | Layout | part 1's own width rule, its raggedness and its line pairing |
| [#051](rounds/050-059.md#round-051) | BD | Statistics | doublets across line breaks and at segment starts |
| [#052](rounds/050-059.md#round-052) | BE | Statistics | doublets across sentence ends, a key restart at sentence starts, and the boundary sample size |
| [#053](rounds/050-059.md#round-053) | BF | Statistics | sentence-final runes, survivors modulo a period, and pooled breaks |
| [#054](rounds/050-059.md#round-054) | BG | Statistics | the size of #053.2's exclusion and survivors' place in the drawn line |
| [#055](rounds/050-059.md#round-055) | BH | Text | are LP2's periods real punctuation, and whose prose is it like |
| [#056](rounds/050-059.md#round-056) | BI | Text | #055.1's power, the final-word shift in English, where LP2's periods fall, and other marks |
| [#057](rounds/050-059.md#round-057) | BJ | Text | random periods, the position profile, line-ending periods and word-length alternation |
| [#058](rounds/050-059.md#round-058) | BK | Text | word order per segment, the length distribution, run-level heterogeneity and the joins |
| [#059](rounds/050-059.md#round-059) | BL | Text | the missing final-word shift per segment, in 3301's signed messages, and at quotation marks |
| [#060](rounds/060-069.md#round-060) | BM | Text | text kinds without the final-word shift, simple word transpositions, and the opening quotes |
| [#061](rounds/060-069.md#round-061) | BN | Text | periods off by a word, where a transposition would land the final word, and keyed orders by sentence length |
| [#062](rounds/060-069.md#round-062) | BO | Text | function-word signatures, 3301's pooled alternation, and what a scramble costs the scorer |
| [#063](rounds/060-069.md#round-063) | BP | Text | short-word neighbours, where LP2's lengths differ, and jittered separators |
| [#064](rounds/060-069.md#round-064) | BQ | Text | English without short words, Latin, per-segment erasure and lags |
| [#065](rounds/060-069.md#round-065) | BR | Text | merged articles, run lengths without articles, and 3301's article rate |
| [#066](rounds/060-069.md#round-066) | BS | Text | the article-free fit on other English, which short words must go, and 3301's sentence lengths |
| [#067](rounds/060-069.md#round-067) | BT | Text | LP2's nearest text, the two-rune share across English, and sentence lengths across prose |
| [#068](rounds/060-069.md#round-068) | BU | Bounds | how long a repeating key must be, and a repeating key under a doublet skip rule |
| [#069](rounds/060-069.md#round-069) | BV | Bounds | an empirical key-length bound, a summed lag scan, and the length estimate under the skip rule |
| [#070](rounds/070-079.md#round-070) | BW | Audit | a coverage audit of 3301's own methods, LP1's ciphertext as a key, and one simple preparation step |
| [#071](rounds/070-079.md#round-071) | BX | Audit | page images as keys, trimmed English against the scorer, and natural registers |
| [#072](rounds/070-079.md#round-072) | — | Keys | the searches' head-only assumption, and book codes into quoted texts |
| [#073](rounds/070-079.md#round-073) | — | Review | the parked threads and what is left |
| [#074](rounds/070-079.md#round-074) | — | Keys | time-seeded generators, and the remaining held texts as book codes |
| [#075](rounds/070-079.md#round-075) | — | Keys | the KOAN's source book, a skip-aware time-seed prefilter, and 3301's Liber AL edition |
| [#076](rounds/070-079.md#round-076) | — | Keys | the sacred-texts.com shelves 3301 drew from, and a two-skip time-seed prefilter |
| [#077](rounds/070-079.md#round-077) | — | Keys | every held text's book codes under the corrected rule, most likely first |
| [#078](rounds/070-079.md#round-078) | — | Review | the open cells after #074–#077, and a shared book-code engine |
| [#079](rounds/070-079.md#round-079) | — | Keys | Wilson's The New Inquisition |
| [#080](rounds/080-089.md#round-080) | — | Audit and keys | what the doublet bound alone excludes, and the named numeric streams without skips |
| [#081](rounds/080-089.md#round-081) | — | Keys | pairs of 3301's artefacts combined as keystreams |
| [#082](rounds/080-089.md#round-082) | — | Keys | #080's reopened families over the named numeric streams |
| [#083](rounds/080-089.md#round-083) | — | Review | the open cells after #079–#082 |
| [#084](rounds/080-089.md#round-084) | — | Keys | XOR with overflow skips, and within-word rune orders, over the named numeric streams |
| [#085](rounds/080-089.md#round-085) | — | Keys | Latin and Old English plaintexts under the named numeric streams |
| [#086](rounds/080-089.md#round-086) | — | Keys | the compositions and 3301's own texts under the Latin and Old English scorers |
| [#087](rounds/080-089.md#round-087) | — | Keys | columnar transposition, then an additive named stream |
| [#088](rounds/080-089.md#round-088) | — | Review | the open space after #084–#087 |
| [#089](rounds/080-089.md#round-089) | — | Keys | the named streams past offset 4,095, and sums of two named streams |
| [#090](rounds/090-099.md#round-090) | — | Keys | stream pairs past offset 4,095, and products of two named streams |
| [#091](rounds/090-099.md#round-091) | — | Keys | a named stream as an autokey table, and one key value per word |
| [#092](rounds/090-099.md#round-092) | — | Keys | one shift per word from the texts 3301 used or quoted |
| [#093](rounds/090-099.md#round-093) | — | Review | the open space after #089–#092 |
| [#094](rounds/090-099.md#round-094) | — | Keys | within-word differences, which cancel any per-word shift (no power) |
| [#095](rounds/090-099.md#round-095) | — | Keys | within-word differences rebuilt with a marginal scorer, for the named streams |
| [#096](rounds/090-099.md#round-096) | — | Keys | the texts 3301 used or quoted as running keys under any per-word shift |
| [#097](rounds/090-099.md#round-097) | — | Keys | per-word shift plus a named running key, with page 56's F interrupters |
| [#098](rounds/090-099.md#round-098) | — | Review | the open space after #094–#097 |
| [#099](rounds/090-099.md#round-099) | — | Keys | the 13 texts under any per-word shift, with page 56's F interrupters |
| [#100](rounds/100-109.md#round-100) | — | Power | named streams with interrupters on whole segments; three marginal hits reviewed as chance |
| [#101](rounds/100-109.md#round-101) | — | Method | a line per segment from permuted copies; #100 rerun, no hits |
| [#102](rounds/100-109.md#round-102) | — | Method | null centre follows 1/√length; the line's tail does not |
| [#103](rounds/100-109.md#round-103) | — | Review | the open space after #099–#102 |
| [#104](rounds/100-109.md#round-104) | — | Keys | the 13 texts on whole segments; gate failed (prefilter missed long texts), not a test |
| [#105](rounds/100-109.md#round-105) | — | Method | the prefilter's top list scaled with stream length |
| [#106](rounds/100-109.md#round-106) | — | Keys | the 13 texts on whole segments with the scaled top list; no hits |
| [#107](rounds/100-109.md#round-107) | — | Method | a line per stream: no hits, no power gained |
| [#108](rounds/100-109.md#round-108) | — | Review | the open space after #104–#107 |
| [#109](rounds/100-109.md#round-109) | — | Language | named streams on whole segments under a Latin word model; no hits |
| [#110](rounds/110-119.md#round-110) | — | Language | named streams on whole segments under an Old English word model; no hits |
| [#111](rounds/110-119.md#round-111) | — | Method | prefilter length under Latin and Old English: 30 and 45 runes hold planted keys |
| [#112](rounds/110-119.md#round-112) | — | Keys | the 13 texts under the Latin model; stopped unfinished for a faster scorer |
| [#113](rounds/110-119.md#round-113) | — | Review | run time before the language searches; compile the scorer first |
| [#114](rounds/110-119.md#round-114) | — | Keys | the 13 texts under the Latin model, compiled scorer (20 min); no hits |
| [#115](rounds/110-119.md#round-115) | — | Keys | the 13 texts under the Old English model; no hits |
| [#116](rounds/110-119.md#round-116) | — | Keys | Atbash-pre-encoded English: named streams and the 13 texts; no hits |
| [#117](rounds/110-119.md#round-117) | — | Keys | reversed English: named streams and the 13 texts; no hits |
| [#118](rounds/110-119.md#round-118) | — | Review | after the language and pre-encoding searches; the English model is the weakest test |
| [#119](rounds/110-119.md#round-119) | — | Keys | named streams and the 13 texts under English with *Pride and Prejudice* added; margin doubled; no hits |
| [#120](rounds/120-129.md#round-120) | — | Keys | Atbash and reversed English under the larger model; margins doubled; no hits |
| [#121](rounds/120-129.md#round-121) | — | Keys | English pre-encoded by E6's prime-value reordering; no hits |
| [#122](rounds/120-129.md#round-122) | — | Keys | the 183 tier-3 held texts as running keys under any per-word shift; no hits |
| [#123](rounds/120-129.md#round-123) | — | Review | after the pre-encodings and the held library; 3301's artefacts next |
| [#124](rounds/120-129.md#round-124) | — | Keys | 3301's own files, whole, and LP1's ciphertext as running keys, on the GPU; no hits |
| [#125](rounds/120-129.md#round-125) | — | Power | planted keys in byte streams: gate holds, but JPEG repeats crowd the prefilter |
| [#126](rounds/120-129.md#round-126) | — | Keys | 3301's JPEGs rerun with a top list four times longer; no hits |
| [#127](rounds/120-129.md#round-127) | — | Keys | sums, differences and products of two named streams, rerun on whole segments; no hits |
| [#128](rounds/120-129.md#round-128) | — | Review | the whole-segment searches never modelled the doublet skip; measure it first |
| [#129](rounds/120-129.md#round-129) | — | Power | keys that skip on would-be doublets: 27 of 40 found, gate failed; a skip-aware search comes next |
| [#130](rounds/130-139.md#round-130) | — | Search | a skip-aware rescorer: equal to #114 with skips off; 39 of 40 skipping keys found; #119's rerun comes next |
| [#131](rounds/130-139.md#round-131) | — | Keys | #119 rerun with the skip search: no hits; gate 18 of 20, two misses lost at the prefilter |
| [#132](rounds/130-139.md#round-132) | — | Power | candidate-list length: 64 already holds 39 of 40; the misses are a tail no longer list reaches |
| [#133](rounds/130-139.md#round-133) | — | Review | after the skip search: the prefilter tail first, then the artefacts with the skip search |
| [#134](rounds/130-139.md#round-134) | — | Power | the prefilter tail: about 1 in 7, not early skips; a second window catches 98 of 100 text keys |
| [#135](rounds/130-139.md#round-135) | — | Keys | #119 rerun with a two-window skip search: no hit, gate 20 of 20, coverage 0.99 of skipping keys |
| [#136](rounds/130-139.md#round-136) | — | Power | the skip search on 3301's byte streams: all 40 planted keys found at the fixed list; the artefact rerun uses scale 4 |
| [#137](rounds/130-139.md#round-137) | — | Calibration | a joint closeness score: no gain over trigrams; keys right in stretches are seen at 30% of the key |
| [#138](rounds/130-139.md#round-138) | — | Review | the author's order stands; #139 is the red-team blind test over five unmodelled mechanisms |
| [#139](rounds/130-139.md#round-139) | — | Power | a red-team test: a second key layer is missed outright; spelling, double skips and backwards reading are near misses |
| [#140](rounds/140-149.md#round-140) | — | Search | the held texts re-spelt three ways give no hit (gate 20 of 20); a best 100-rune window sees stretch-correct keys from 10% against 20% |
| [#141](rounds/140-149.md#round-141) | — | Inventory | the solved text read as instructions: all covered or bounded except two layers it names, shedding a CIRCUMFERENCE/DIVINITY layer (next) and a per-word sign |
| [#142](rounds/140-149.md#round-142) | — | Bound | the layer is not bounded out, because the held-text key model itself misses five fingerprint statistics; which key families fit is now the first question |
| [#143](rounds/140-149.md#round-143) | — | Review | #142 moves one test ahead of the author's order: which key families the fingerprint admits, since it re-weights every search; the rest of his order stands |
| [#144](rounds/140-149.md#round-144) | — | Bound | no family pruned: the reference random key failed, because the setting left F in clear; with F enciphered, raw text keys without a per-word shift fail bigram IoC, as a diagnostic |
| [#145](rounds/140-149.md#round-145) | — | Bound | 23 of 58 key families pruned: a held text needs a per-word shift or a flattening transform; word-length and running-sum keys are ruled out |
| [#146](rounds/140-149.md#round-146) | — | Bound | the circumference layer passes over every admitted family: the fingerprint cannot see it, so the layer search is queued, about 2 h before a speedup |
| [#147](rounds/140-149.md#round-147) | — | Bound | 15 key families fail in English, Latin and Old English alike; the rest of #145's pruning depends on the plaintext language |
| [#148](rounds/140-149.md#round-148) | — | Review | the per-word sign (#141's last uncovered instruction) goes first, then the layer search's measured cost; the rest of the author's order stands |
| [#149](rounds/140-149.md#round-149) | — | Bound | a per-word sign passes under every rule and base: like the layer, only a search can test it |
| [#150](rounds/150-159.md#round-150) | — | Power | planted controls: the present search mostly finds a per-word sign but misses the circumference layer (1 of 16), so the layer needs its own search |
| [#151](rounds/150-159.md#round-151) | — | Power | given the layered key at each phase, the search finds every planted layer (16 of 16); the full layer search is costed next |
| [#152](rounds/150-159.md#round-152) | — | Search | the layer search timed: one stream's 21 phases give no hit, and the full family projects to up to 41 h, so it waits on the author's go and a speedup |
| [#153](rounds/150-159.md#round-153) | — | Review | the author's speedups run first; under his new 30-minute cap the layer search then runs in timed parts, not on a go |
| [#154](rounds/150-159.md#round-154) | — | Search | the layer search tied to the segment start: fast enough for one 16-minute part, but it misses 3 of 8 FIRFUMFERENFE controls, so no unsolved search ran |
| [#155](rounds/150-159.md#round-155) | — | Search | with skip-aware phases the tied search passes its check (7 of 8 per layer); over the 64 forward held streams it finds nothing, gate 20 of 20, in 42 minutes |
| [#156](rounds/150-159.md#round-156) | — | Power | a per-word sign is covered only under the prime rule (21 of 24); index parity 14 and sum parity 18 of 24, so a sign-aware rescorer comes next |
| [#157](rounds/150-159.md#round-157) | — | Power | a rescorer that chooses each word's sign decrypts every signed key it reaches, but the unsigned prefilter still drops index- and sum-parity keys, so prefilter recall comes next |
| [#158](rounds/150-159.md#round-158) | — | Power | no candidate list up to 16× holds the signed keys' offsets for every rule (GP-sum parity 20 of 24), so the prefilter itself must handle the sign |
| [#159](rounds/150-159.md#round-159) | — | Review | one round late (due at #158; next review #163): the sign-aware prefilter goes first, then timing at the run's concurrency; his order stands |
| [#160](rounds/160-169.md#round-160) | — | Power | a prefilter that also chooses each word's sign keeps the signed keys; with it at 4 lists every sign rule is covered (22 to 24 of 24), so the signed search of the held texts is next |
| [#161](rounds/160-169.md#round-161) | — | Search | no held text or named stream is the key with a per-word sign (seven parts, gates 20 of 20); φ(prime) streams duplicate prime ones under the free per-word shift |
| [#162](rounds/160-169.md#round-162) | — | Power | the tied search's window B buried a control by merging start passes by their maximum; keeping each pass's own list finds 8 of 8 per layer, so #155 is rerun |
| [#163](rounds/160-169.md#round-163) | — | Review | the φ(prime) check, then #155 rerun with the fix, then the signed prefilter checked for the same flaw; his order stands; next review #168 |
| [#164](rounds/160-169.md#round-164) | — | Saving | φ(prime) scores exactly as prime (a constant the in-word differences cancel); dropped, 51 forward streams remain |
| [#165](rounds/160-169.md#round-165) | — | Search | #155 rerun with the fixed tied search over the 51 forward streams: no hit in four parts, gates 20 of 20; the named streams with the layer remain untested |
| [#166](rounds/160-169.md#round-166) | — | Hash | page 56's hash matches no address of the 3,255 onions tor2web gateways served and the Wayback Machine captured in 2014–2016, nor a 50-page sample; front pages next |
| [#167](rounds/160-169.md#round-167) | — | Hash | no archived onion front page from LP2's release to 2016 (1,346 of 1,347 hosts) hashes to page 56's value; BLAKE-512 and Whirlpool next |
| [#168](rounds/160-169.md#round-168) | — | Review | his archive request first (BLAKE-512 and Whirlpool, the pre-release hosts, then the downloads with his yes), then the signed-prefilter and named-layer checks; his order stands; next review #173 |
| [#169](rounds/160-169.md#round-169) | — | Hash | no archived onion address or front page (1,393 kept, pre-release hosts included) hashes to page 56's value under BLAKE-512 or Whirlpool either; Gwern's archive declined, no Ahmia dump found |
| [#170](rounds/170-179.md#round-170) | — | Power | the signed prefilter's free sign lowers 9 of 24 unsigned controls' ranks, but only #161 used it and its claim covers signed keys alone; nothing rerun |
| [#171](rounds/170-179.md#round-171) | — | Search | no named number stream with a tied CIRCUMFERENCE or DIVINITY layer decrypts any unsolved segment; gate 19 of 20 |
| [#172](rounds/170-179.md#round-172) | — | Power | #171's two lost controls are prefilter near-misses (ranks 68 and 97 against 64); scorer and bookkeeping sound, #165 stands; a doubled window A folded into rank 4 |
| [#173](rounds/170-179.md#round-173) | — | Review | the deep-web route has no source left in hand; the periodic-layer detector first, as a cheap bound on the layer searches; his order stands; next review #178 |
| [#174](rounds/170-179.md#round-174) | — | Bound | a column test cannot see a CIRCUMFERENCE or DIVINITY layer (0% power, calibrated); the layer searches keep their ranks |
| [#175](rounds/170-179.md#round-175) | — | Search | the layer at any phase over the forward held streams and named streams: no hit in eight parts (one 0.011 margin reviewed as chance), every gate passed; the plain layer is closed on these families |
| [#176](rounds/170-179.md#round-176) | — | Outside | frame audit and cold read: seven untested items in six directions fill the outside list; a chain whose doublets are the plaintext F's is killed by the F share |
| [#177](rounds/170-179.md#round-177) | — | Outside | every repeated drawing is a pixel-identical stamp, so no per-page count can carry a key; the five-dot figure is one figure in three orientations |
| [#178](rounds/170-179.md#round-178) | — | Review | his orders kept; #175's remaining parts, then his item 6 as #180; #069's partial skip rate folded into the F-neighbourhood round; the outside list needs no refill; next review #183 |
| [#179](rounds/170-179.md#round-179) | — | Outside | void: the raw-mode chain loses nothing to its controls and shows nothing, but F in clear has no power, since a chance c = 0 looks like a clear F; one follow-up queued |
| [#180](rounds/180-189.md#round-180) | — | Search | his item 6: 3301's files and images as the key with each word's sign free, in 16 parts on the GPU: no hit, every gate passed (316 of 320 controls); the closest segment 0.016 below its line |
| [#181](rounds/180-189.md#round-181) | — | Search | the every-rune mod-28 chain, with its own gate and the held texts: no hit, gates full; the all-clear-F form was already excluded by the F share; the chain direction is closed |
| [#182](rounds/180-189.md#round-182) | — | Outside | the unsolved runes read directly as data (base 29, base-28 steps): no file signature, no byte structure (max \|z\| 2.41 of 144), gate 8 of 8; only compressed or encrypted data stays open |
| [#183](rounds/180-189.md#round-183) | — | Review | his orders kept; #180's remaining parts on the GPU with the doublet mechanism (#184) beside it on the CPU; the outside list needs no refill; next review #188 |
| [#184](rounds/180-189.md#round-184) | — | Search | a doublet check on the unreduced sum p ± k (one slip that gives 19% survival at key values below about 20): survivors use 28 of 29 rune values, no block; excluded, gate passed |
| [#185](rounds/180-189.md#round-185) | — | Outside | the pages as decoy filler: void, the glibc-LCG control had no power (hand-like and deck decoys found 10 of 10); real values within \|z\| 1.95; one follow-up with powered program controls |
| [#186](rounds/180-189.md#round-186) | — | Search | tier-3 texts with the skip search: no hit in 760 segment results (closest 0.011 below its line); gates 1,899 of 1,900 |
| [#187](rounds/180-189.md#round-187) | — | Search | the named-stream pairs with the skip search, 8 parts on the GPU: no hit in 64 segment tests, gates 160 of 160, closest 0.012 below its line |
| [#188](rounds/180-189.md#round-188) | — | Review | his orders kept; #186 and #187 wait for #180's GPU run; #189, the F neighbourhood, runs on the CPU; the outside list is refilled at #193 by a new cold read; next review #193 |
| [#189](rounds/180-189.md#round-189) | — | Outside | the F neighbourhood: plants show the X F X triples have no power at any allowed share of clear F's; F·F, the one statistic with power, was already seen (4, as with no clear F's); no blind test, description only |
| [#190](rounds/190-199.md#round-190) | — | Search | English pre-encoded by Atbash, reversal and prime reordering, with the skip search, 13 parts on the GPU: no hit in 104 segment tests, gates 260 of 260, closest 0.018 below its line |
| [#191](rounds/190-199.md#round-191) | — | Outside | the solved pages' instructions as procedures: all four covered or bounded; the deficit at page-order lag 1 only excludes any keying order but page order, for a skipping tool too |
| [#192](rounds/190-199.md#round-192) | — | Search | Latin and Old English plaintext with the skip search, 10 parts on the GPU: no hit in 80 segment tests, gates 200 of 200, closest 0.019 below its line |
| [#193](rounds/190-199.md#round-193) | — | Review | his orders kept; a new cold read's ten proposals: nine already tested, one partly (a doublet-free chain under a rarely changing outer layer), which joins the outside list beside the classifier; next review #198 |
| [#194](rounds/190-199.md#round-194) | — | Outside | a cipher-type classifier over 14 families: void (own held-out admitted 76–94%, 90% needed); reported only, the 81%-skip key admits 7 of 8 segments and every other family none, each failing on the doublet share |
| [#195](rounds/190-199.md#round-195) | — | Bound | which period carries the column-IoC edge: void (4 of 10 skipping periodic plants found, 9 needed); no test past \|z\| 2.85 over 270; the edge leaves the queue |
| [#196](rounds/190-199.md#round-196) | — | Bound | the Old English prune of the prime and φ(prime) streams holds with Þ, Ð and Æ split too (letter by letter fails its reference); page 56's method stays pruned for Old English |
| [#197](rounds/190-199.md#round-197) | — | Outside | the chain under a rarely changing outer key: #181's tests find 0 of 10 and 0 of 18 plants (bare 1.64–1.80), whose doublet share matches the pages'; the form stays open, its follow-up (doublets kept in place) to the main queue |
| [#198](rounds/190-199.md#round-198) | — | Review | his orders kept; a second-tier cold read: of ten proposals five tested or covered, four partly and one untested; the outside list takes reordered runs, page-start blocks, two-stream choice and a full seed sweep; next review #203 |
| [#199](rounds/190-199.md#round-199) | — | Search | #181's chain tests with doublets kept in place: two-layer plants found 10/10 and 18/18 in both parts; no hit, so the chain under a rarely changing outer key is excluded for #181's keys |
| [#200](rounds/200-209.md#round-200) | — | Outside | short runs reordered after a doublet-free stage: undecidable by coincidences (best-case plants found 2 of 10); real lags 61–1,000 flat (z −3.27 to +3.34); leaves the list |
| [#201](rounds/200-209.md#round-201) | — | Outside | doublets at block joins counted from page starts, n 2–12: no hit (gate 10/10; smallest p 0.07 at n 8); the block direction leaves the list |
| [#202](rounds/200-209.md#round-202) | — | Outside, idle main slot | a choice between two key streams per rune: no hit (gate 9/10); only 239 pairs pass the rate bound (all 40 printed are word-length pairs), and their 11 position matches are at chance; the direction leaves the list |
| [#203](rounds/200-209.md#round-203) | — | Review | his orders kept; a third cold read, told the twenty earlier proposals: of ten, three tested, six partly and one untested (corrected before #207: the mixed-order chain was already tested by the one-rune positional row); six joined the outside list beside the seed sweep, five after the correction; next review #208 |
| [#204](rounds/200-209.md#round-204) | — | Outside | doublets per sentence and per line against the best of N key offsets: void (plants 0/10 for both kinds); the follow-up tests survival by unit length |
| [#205](rounds/200-209.md#round-205) | — | Outside, idle main slot | the same plaintext twice, by word-length windows between and within segments: no hit (gate 10/10; best 18/40 against null 19/40); the plaintext-reuse direction leaves the list |
| [#206](rounds/200-209.md#round-206) | — | Outside, idle main slot | doublets in the longest units, against the best of N key offsets: excluded for sentences (gate 10/10; p 0.097); void for lines, parked |
| [#207](rounds/200-209.md#round-207) | — | Outside, idle main slot | the book's own layout counts and the hash's base-29 digits as repeating keys: no hit under the skip or F rule (max −4.946; control −4.012); the in-book key-source direction leaves the list |
| [#208](rounds/200-209.md#round-208) | — | Review | his orders kept; #204–#207 closed sentence-level selection, plaintext reuse and in-book counts; the outside list keeps three items, so no cold read; next review #213 |
| [#209](rounds/200-209.md#round-209) | — | Outside, idle main slot | keys through their prime values, repeating and running, skip and F rules: no hit (max −4.888 against null −4.889); the key-mapping direction leaves the list |
| [#210](rounds/210-219.md#round-210) | — | Outside, idle main slot | keys from each segment's end and over boustrophedon lines, skip rule: no hit in any form (max −4.901); the encoding-order direction leaves the list |
| [#211](rounds/210-219.md#round-211) | — | Outside, idle main slot | the cost of the 32-bit seed sweep: 5.8 CPU hours at offset 0 for Perl drand48 and glibc rand; prefilter finds 11 of 20 plants; the sweep runs in parts as #212 |
| [#212](rounds/210-219.md#round-212) | — | Outside, idle main slot | every 32-bit seed of Perl drand48 and glibc rand at offset 0, in 32 parts: 47 of 64 plants found, no hit; excluded at offset 0 |
| [#213](rounds/210-219.md#round-213) | — | Review | his orders kept; #180 done with no hit; a fourth cold read, told the thirty earlier proposals: of ten, five tested and five partly; all five joined the outside list (corrected before #217: the discrete-log chain is excluded by the F share, so six tested and four partly); next review #218 |
| [#214](rounds/210-219.md#round-214) | — | Outside, idle main slot | periods and long lags in each segment alone: no segment departs (p 0.289 and up); periodic plants 10 of 10 |
| [#215](rounds/210-219.md#round-215) | — | Outside, idle main slot | 3301's signature integers, fingerprint and key IDs as keys: no hit (max −4.939 against null −4.952); the modulus waits for a download yes |
| [#216](rounds/210-219.md#round-216) | — | Outside, idle main slot | the key also advancing at word, sentence or line breaks, or every separator: no hit in any form; controls all reach the line |
| [#217](rounds/210-219.md#round-217) | — | Outside, idle main slot | Solitaire on 31 cards keyed by 33,769 in-book phrases: no hit; controls 5 of 5 in all eight parts |
| [#218](rounds/210-219.md#round-218) | — | Review | his orders kept; #186 split into 96 parts; a fifth cold read: a doublet-keeping operation is excluded over ordinary spelling (solved plaintext 0.0234 doublets against 0.0066) and joins the outside list over doublet-free spelling, beside survivors at numerals; next review #223 |
| [#219](rounds/210-219.md#round-219) | — | Outside, idle main slot | a doublet-keeping operation over doublet-free spelling: excluded, since 12 of 63 inside-word survivors fill a word's first pair, where the solved text has 0 of 33 (p 0.0037) |
| [#220](rounds/220-229.md#round-220) | — | Outside, idle main slot | survivors beside numerals and odd glyphs: untestable, only 7 rune pairs have a mark between them (power 0.022) |
| [#221](rounds/220-229.md#round-221) | — | Review, brought forward | his orders kept; a sixth cold read with #219's fact: of ten, one untested and nine partly; nine join the outside list, the OEIS sweep parked for a download; next review #226 |
| [#222](rounds/220-229.md#round-222) | — | Outside, idle main slot | a ciphertext autokey at lags up to 3,000 or page-aligned: excluded in every segment (smallest p 0.020; plants 10 of 10) |
| [#223](rounds/220-229.md#round-223) | — | Outside, idle main slot | a small-offset fix for would-be doublets: excluded, the steps beside zero are flat (max z 1.48, p 0.357; power ≥ 0.997) |
| [#224](rounds/220-229.md#round-224) | — | Outside, idle main slot | a keyword restarted at each word under a free per-word shift: excluded for any keyword (p 0.254; plants 10 of 10) |
| [#225](rounds/220-229.md#round-225) | — | Outside, idle main slot | section headings as cribs: untestable, no unsolved segment opens with a heading's word lengths |
| [#226](rounds/220-229.md#round-226) | — | Review | his orders kept; #186 runs at 17 minutes a part; the outside list keeps five items in its ranking, so no cold read; next review #231 |
| [#227](rounds/220-229.md#round-227) | — | Outside, idle main slot | a Gromark-style key by cancellation: void, the plants found 4 of 10 (the gate needed 8); the real p 0.960; rerun parked |
| [#228](rounds/220-229.md#round-228) | — | Outside, idle main slot | phrase keys with C, K, Q, V or Z as F, as the converter wrote CIRCUMFERENCE: no hit (max −4.890 against null −4.894) |
| [#229](rounds/220-229.md#round-229) | — | Outside, idle main slot | a ± sign per key position from parity, primality, Legendre symbols or the page-56 hash's bits: no hit (best −4.917) |
| [#230](rounds/230-239.md#round-230) | — | Outside, idle main slot | in-book keys added in Latin or Elder Futhark rune order, three forms each: no hit (best −4.890) |
| [#231](rounds/230-239.md#round-231) | — | Review | his orders kept; a seventh cold read, told sixty earlier proposals: of ten, one tested, seven partly and two untested; nine join the outside list after the φ(prime) index jump; next review #236 |
| [#232](rounds/230-239.md#round-232) | — | Outside, idle main slot | a prime or φ(prime) stream whose index jumps by the plaintext or ciphertext rune: no hit (best −4.917) |
| [#233](rounds/230-239.md#round-233) | — | Outside, idle main slot | the ciphertext's clauses, sentences and lines are not prime-summed beyond chance: no checksum |
| [#234](rounds/230-239.md#round-234) | — | Outside, idle main slot | runes in clear that the doublet check skips: the doublets' values do not follow English (ρ −0.171; plants 0.76–0.94); excluded; the lag-2 test void |
| [#235](rounds/230-239.md#round-235) | — | Outside, idle main slot | word-by-word running keys from the solved pages and 14 texts: no hit (−5.005 against null −4.953) |
| [#236](rounds/230-239.md#round-236) | — | Review | orders kept, one breach disclosed (#186 part 4 ran 31.5 minutes beside outside rounds; long outside rounds now wait between parts); ranking stands; next review #241 |
| [#237](rounds/230-239.md#round-237) | — | Outside, idle main slot | numbers written out as words: excluded by word lengths (564 one- and two-rune words; number words have none) |
| [#238](rounds/230-239.md#round-238) | — | Outside, idle main slot | a zero step at a key-chosen rare rune: the doublets do not sit at rare-rune places (ratio −8.50 against −5.57); excluded |
| [#239](rounds/230-239.md#round-239) | — | Outside, idle main slot | spelling conventions by word lengths: letter by letter fits best (lead 64.4), perhaps only because the pages' words are long; a rescoring under it is queued |
| [#240](rounds/240-249.md#round-240) | — | Outside, idle main slot | page 56's stream restarted at each sentence, starts 0–9,999: no hit (real −4.710, null −4.739) |
| [#241](rounds/240-249.md#round-241) | — | Review | orders kept; #239's spelling lead is weak (3301's own digraph-spelt pages fit nearly as well), but the cheap rescore stays first; next review #246 |
| [#242](rounds/240-249.md#round-242) | — | Outside, idle main slot | text streams and number keys rescored under letter-by-letter spelling: no hit (streams −4.884 against null −4.895) |
| [#243](rounds/240-249.md#round-243) | — | Outside, idle main slot | selector-spliced named streams: no hit; one real head at −4.496 reviewed as chance, nulls reach the line too |
| [#244](rounds/240-249.md#round-244) | — | Outside, idle main slot | a linear recurrence over GF(29) by Berlekamp–Massey on cribs: void (2 of 5 plants) |
| [#245](rounds/240-249.md#round-245) | — | Review | one round early, the outside list empty; an eighth cold read: of ten, one tested, two parked for downloads, seven join the outside list; next review #250 |
| [#246](rounds/240-249.md#round-246) | — | Outside, idle main slot | a key from the page grid: the rune above and a shift per column excluded; a shift per line void, rerun queued |
| [#247](rounds/240-249.md#round-247) | — | Outside, idle main slot | the long-word lag-5 matches are spread over the words (p 0.215), not concentrated in data tokens |
| [#248](rounds/240-249.md#round-248) | — | Outside, idle main slot | one shift per line, without adjacent pairs: excluded (z +0.75, plant +4.41) |
| [#249](rounds/240-249.md#round-249) | — | Outside, idle main slot | segments and pages folded on themselves: excluded in eight forms (z −1.52 to +0.58) |
| [#250](rounds/250-259.md#round-250) | — | Review | orders kept; #186's part 6 inside the cap at 23.4 minutes; ranking stands; next review #255 |
| [#251](rounds/250-259.md#round-251) | — | Outside | group keystreams mod 3301 and 1033, and Blum–Blum–Shub: real max −4.901 against null −4.886, excluded |
| [#252](rounds/250-259.md#round-252) | — | Outside | 3301's 26 signed messages as running keys: real max −4.916 against null −4.933, excluded |
| [#253](rounds/250-259.md#round-253) | — | Outside | word- or sentence-interleaved halves under the named streams: real max −4.943 against null −4.937, excluded |
| [#254](rounds/250-259.md#round-254) | — | Outside | five two-rune non-linear recurrences, 1,143 cycles: real max −4.933 against null −4.938, excluded |
| [#255](rounds/250-259.md#round-255) | — | Review | orders kept; a ninth cold read: of ten, one struck as untestable, nine join the outside list; next review #260 |
| [#256](rounds/250-259.md#round-256) | — | Outside | a rune inserted in a share of words: q 0.315 improves the fit but the shape fails (p 0.001), excluded |
| [#257](rounds/250-259.md#round-257) | — | Outside | inverse move-to-front coding: rank-stream IoC and named streams give nothing, excluded |
| [#258](rounds/250-259.md#round-258) | — | Outside | a codebook layer: restarted groups excluded; an 8-rune excess passes on both bases, spike or tail queued |
| [#259](rounds/250-259.md#round-259) | — | Outside | a walk on a rune grid: step vectors flat on both layouts, excluded for uneven keys |
| [#260](rounds/260-269.md#round-260) | — | Review | orders kept; #258's spike-or-tail test first; next review #265 |
| [#261](rounds/260-269.md#round-261) | — | Outside | #258's 8-rune excess is the tail, not a spike: the codebook excluded in both forms |
| [#262](rounds/260-269.md#round-262) | — | Outside | one bit per rune in four projections, 5-, 7- and 8-bit frames: nothing, excluded |
| [#263](rounds/260-269.md#round-263) | — | Outside | keys consumed per Latin letter (primers, translation): real max −5.047 against null −5.056, excluded |
| [#264](rounds/260-269.md#round-264) | — | Outside | `web2` words file as running key: real max −4.950 against null −4.935, excluded |
| [#265](rounds/260-269.md#round-265) | — | Review | orders kept; page starts next; next review #270 |
| [#266](rounds/260-269.md#round-266) | — | Outside | φ(prime) stream at page starts: real max −4.938 against null −4.872, excluded |
| [#267](rounds/260-269.md#round-267) | — | Outside | runes shuffled inside words, then an LP1 key: word share 0.235 against null 0.265, excluded |
| [#268](rounds/260-269.md#round-268) | — | Review, brought forward | the outside list empty; a tenth cold read: of ten, four partly, five untested, one parked for downloads; nine join the outside list; next review #273 |
| [#269](rounds/260-269.md#round-269) | — | Outside | key by word length and position: largest group z +2.51 against line +4.66, excluded |
| [#270](rounds/270-279.md#round-270) | — | Outside | glued short words: gate failed (plants' fit p 0.000), no decision; a block-resampled follow-up parked |
| [#271](rounds/270-279.md#round-271) | — | Outside | running-sum feedback reset per sentence or clause: real max −5.132 against null −5.125, excluded |
| [#272](rounds/270-279.md#round-272) | — | Outside | page and segment Gematria totals: no prime excess, no multiples of 1033 or 3301; no tuned signal |
| [#273](rounds/270-279.md#round-273) | — | Review | orders kept; drifting depth next; next review #278 |
| [#274](rounds/270-279.md#round-274) | — | Outside | drifting depth between segments: control 14.8 below the line 24.0, beyond a ciphertext-only test; real max 21.8 |
| [#275](rounds/270-279.md#round-275) | — | Outside | line-start indicators: real max −5.213 against null −5.198, excluded |
| [#276](rounds/270-279.md#round-276) | — | Outside | stacked solved-page keys: real max −4.966 against null −4.956, excluded |
| [#277](rounds/270-279.md#round-277) | — | Outside | solved sentences as cribs: φ plant failed under the skip rule, no decision; period z 10.39 against null 11.09 |
| [#278](rounds/270-279.md#round-278) | — | Review | orders kept; an eleventh cold read: of ten, one tested, four partly, five untested; nine join the outside list after the automaton key; next review #283 |
| [#279](rounds/270-279.md#round-279) | — | Outside | linear cellular-automaton keys from in-book seeds: real max −4.934 against null −4.951, excluded |
| [#280](rounds/280-289.md#round-280) | — | Outside | a message at prime or Fibonacci positions: real max z 3.43 against line 5.30, excluded |
| [#281](rounds/280-289.md#round-281) | — | Outside | base-29 digits of a/3301 and a/1033: real max −5.013 against null −5.011, excluded |
| [#282](rounds/280-289.md#round-282) | — | Outside | turning grille: five square rune counts, none a square block; excluded as typeset, run reading parked |
| [#283](rounds/280-289.md#round-283) | — | Review | orders kept; φ(prime) by columns next; next review #288 |
| [#284](rounds/280-289.md#round-284) | — | Outside | φ(prime) read by columns at widths 2–60: real max −5.002 against null −4.972, excluded |
| [#285](rounds/280-289.md#round-285) | — | Outside | transposed plaintext under φ(prime), unigram-scored: real max −5.254 against line −4.773, excluded |
| [#286](rounds/280-289.md#round-286) | — | Outside | cycle-walking on Gematria prime values: real max −5.005 against null −4.948, excluded |
| [#287](rounds/280-289.md#round-287) | — | Outside | Hagelin lug-count key: predicted IoC 1.004 or more against measured 0.9999, killed |
| [#288](rounds/280-289.md#round-288) | — | Review | orders kept; a twelfth cold read: of ten, four tested, three partly, three untested; six join the outside list; next review #293 |
| [#289](rounds/280-289.md#round-289) | — | Outside | stream-set exponents c = p^e + k: real max −4.967 against null −4.981, excluded (run while #288's cold read was out) |
| [#290](rounds/290-299.md#round-290) | — | Outside | Mersenne digits: the digit check failed on a units digit, no decision; real max −4.961 against null −4.936; re-run queued |
| [#291](rounds/290-299.md#round-291) | — | Outside | Collatz trajectories from in-book numbers: real max −5.027 against null −5.011, excluded |
| [#292](rounds/290-299.md#round-292) | — | Outside | #290 re-run, check corrected and passing: Mersenne digits excluded (−4.961 against −4.936) |
| [#293](rounds/290-299.md#round-293) | — | Review | orders kept; keyword-mixed alphabets over φ(prime) next; next review #298 |
| [#294](rounds/290-299.md#round-294) | — | Outside | keyword-mixed alphabets over φ(prime): real max −4.924 against null −4.966, excluded |
| [#295](rounds/290-299.md#round-295) | — | Outside | number words as a running key: predicted IoC 1.078 or more against 0.9999, killed |
| [#296](rounds/290-299.md#round-296) | — | Outside | page 56's key over filtered primes: real max −4.947 against null −4.978, excluded; the Hill layer deferred to #298 |
| [#297](rounds/290-299.md#round-297) | — | Review, brought forward | orders kept; the Hill layer and the melody parked; a thirteenth cold read: of ten, three tested, four partly, three untested; six join the outside list; next review #302 |
| [#298](rounds/290-299.md#round-298) | — | Outside | doublet survival against word length: slope −0.000055 against line 0.000678 (plant power 0.83); one redraw per word excluded |
| [#299](rounds/290-299.md#round-299) | — | Outside | in-book numbers modulo successive primes: real max −4.966 against null −4.937, excluded |
| [#300](rounds/300-309.md#round-300) | — | Outside | sentence-initial word lengths: D −0.048 (interval −0.507 to +0.440) against references −1.394 to −0.363; no decision |
| [#301](rounds/300-309.md#round-301) | — | Outside | a prime seed below 30,000 per sentence (drand48, glibc, SHA-256): real max −4.450 against null −4.402, 9 of 9 plants; excluded |
| [#302](rounds/300-309.md#round-302) | — | Review | orders kept; a fourteenth cold read: of ten, two tested, five partly, three untested; six join the outside list, two parked; next review #307 |
| [#303](rounds/300-309.md#round-303) | — | Outside | word lengths as a letter code: lag-1 MI z −0.25 against English up to 21.36, plants 78–119; excluded |
| [#304](rounds/300-309.md#round-304) | — | Outside | base-29 digits of 3301#, 1033#, 3301^3301, 3301^1033, 2^3301: real max −4.987 against null −4.947, excluded |
| [#305](rounds/300-309.md#round-305) | — | Outside | a hash of the last n cipher runes as key: n = 3 excluded (real z 0.35, plant 10.06); n = 4, 5 no power, no decision |
| [#306](rounds/300-309.md#round-306) | — | Outside | successive primes (or p − 1) as concatenated base-29 numerals: real max −4.977 against null −4.985, excluded |
| [#307](rounds/300-309.md#round-307) | — | Review | orders kept; four outside items runnable, no cold read; next review #312 |
| [#308](rounds/300-309.md#round-308) | — | Outside | the runes as an arithmetic-coded file under the repeat model: 0 of 72 real candidates with a header (null 2 of 1,440); excluded |
| [#309](rounds/300-309.md#round-309) | — | Outside | φ(S) or p_S of the running cipher prime-value total as key: real max −5.104 against null −5.149, excluded |
| [#310](rounds/310-319.md#round-310) | — | Outside | the solved words' Gematria sums as concatenated base-29 numerals: real max −4.989 against null −4.960, excluded |
| [#311](rounds/310-319.md#round-311) | — | Outside | runes at the solved word sums as coordinates: IoC z 24.58 crossed, reviewed as repeated positions (176 distinct of 506; z 0.16 with positions kept); IoC no decision, order arm excluded |
| [#312](rounds/310-319.md#round-312) | — | Review | orders kept; a fifteenth cold read: of ten, four tested, four partly, two untested; six join the outside list; next review #317 |
| [#313](rounds/310-319.md#round-313) | — | Outside | a·p_n and a·φ(p_n) mod 29, a = 2–27, skip rule: −4.972 against null −4.941; excluded |
| [#314](rounds/310-319.md#round-314) | — | Outside | random nulls after each rune, word-length fit: q̂ 0.095 (99% 0.070–0.120) against implied 0.10 and references 0.000–0.020, but fit p < 0.0001; no decision |
| [#315](rounds/310-319.md#round-315) | — | Outside | each unit keyed at the previous unit's sum (φ(p), p, primers; four unit kinds): −5.087 against null −5.089; excluded without skips |
| [#316](rounds/310-319.md#round-316) | — | Outside | base-29 addition with carries of φ(p), p or a primer: −4.999 against null −4.986; excluded without skips |
| [#317](rounds/310-319.md#round-317) | — | Review | orders kept; three outside items runnable, no cold read; next review #322 |
| [#318](rounds/310-319.md#round-318) | — | Outside | each sentence keyed by its own prime sum, self-consistency count: gate failed (chance matches in half of all units; plant 15 against shuffles up to 20); real 90 against mean 89.0; no decision |
| [#319](rounds/310-319.md#round-319) | — | Outside | φ(p), p and primers in Unicode code-point rune order, skip rule: −4.998 against null −4.999; excluded |
| [#320](rounds/320-329.md#round-320) | — | Outside | one null per word, length fit: gate failed (plant 0.770 for 0.5, half-split bias); real r̂ 0.325, fit p < 0.0001; no decision |
| [#321](rounds/320-329.md#round-321) | — | Review | orders kept; a sixteenth cold read: of ten, four tested, three partly, three untested; five join the outside list, one parked; next review #326 |
| [#322](rounds/320-329.md#round-322) | — | Outside | two streams alternating by position, each half by unigrams: best −4.961 against line −4.657 (plant −4.257, null max −5.057); excluded without skips |
| [#323](rounds/320-329.md#round-323) | — | Outside | a solved key reversed from the segment end plus another forwards: −4.973 against null −4.952; excluded without skips |
| [#324](rounds/320-329.md#round-324) | — | Outside | Python 3 `random.seed` on 503 in-book seeds, two mappings, skip rule: −4.973 against null −4.989; excluded |
| [#325](rounds/320-329.md#round-325) | — | Outside | XOR on rune code-point offsets, key advancing past non-runes and doublets: control −4.021; no real head decodes consistently at any kept offset; excluded |
| [#327](rounds/320-329.md#round-327) | — | Outside | Rule 30's centre column (5-bit or byte groups, straight or inverted), skip rule: −4.967 against null −4.989; excluded (ran during #326's cold read) |
| [#326](rounds/320-329.md#round-326) | — | Review | orders kept; a seventeenth cold read: of ten, three tested, five partly, two untested; six join the outside list, one parked; next review #331 |
| [#328](rounds/320-329.md#round-328) | — | Outside | words merged across unmarked line breaks: spanning-word excess D 0.119 (99% −0.951 to 1.098); unmarked breaks 0.708 against 0.496; no decision |
| [#330](rounds/330-339.md#round-330) | — | Outside | in-word share of line breaks against Σ(L − 1) / Σ L: X −0.117 unsolved, −0.299 solved; D 0.182 (99% 0.058 to 0.314), plant 0.224; supported as a statistic, mechanism open |
| [#331](rounds/330-339.md#round-331) | — | Review | orders kept; #330's dropped-mark reading noted against #320's parked length fit; no cold read (five outside items); next review #336 |
| [#332](rounds/330-339.md#round-332) | — | Outside | each doublet's second rune deleted, then φ(p_n) and p_n under the skip rule: −5.009 against null −4.985 (control −4.035); excluded |
| [#333](rounds/330-339.md#round-333) | — | Outside | Java `Random(hashCode)` `nextInt(29)`, PHP `mt_srand(crc32)` `mt_rand(0, 28)` (7.1+ and PHP 5's twist) on 503 seeds, skip rule: −4.984 against null −4.994; excluded (PHP 5 unchecked) |
| [#334](rounds/330-339.md#round-334) | — | Outside | a count-keeping layer under φ(p_n): IoC of model-free skip decrypts at offsets to 4,999; real max 1.279 against null 1.304, line 1.611 (plant 1.918 at its offset); excluded |
| [#335](rounds/330-339.md#round-335) | — | Outside | logistic (r 4, 3.99) and tent (μ 1.9999) maps from 0.3301, 0.1033, 0.761, digits ⌊29·frac(10^k·x)⌋, skip rule: −4.914 against null −4.894 (control −4.106); excluded |
| [#337](rounds/330-339.md#round-337) | — | Outside | merges or layout: solved breaks merged at f 0.585 give E 2.660 against unmerged 1.735; unsolved 1.871; T1 0.136 (−0.948 to 1.198), T2 −0.789 (−1.868 to 0.224); no decision, leans layout |
| [#338](rounds/330-339.md#round-338) | — | Outside | spanning words as size-biased draws: merged share m̂ 0.145 (0.023 to 0.275) unsolved, 0.124 (−0.263 to 0.556) solved; m* 0.276; supported and excluded as the whole cause, both marginal |
| [#336](rounds/330-339.md#round-336) | — | Review | orders kept; an eighteenth cold read: of ten, one untested-and-ready, eight partly, one untested without references; all ten join the outside list; next review #341 |
| [#339](rounds/330-339.md#round-339) | — | Outside | each word keyed by the previous cipher word's first or last five runes: IoC 0.9988–1.0016 against null max 1.0048, line 1.388 (plant 1.772); excluded |
| [#340](rounds/340-349.md#round-340) | — | Outside | even-length word share for a padded digraphic layer: 0.498 unsolved against 0.543 solved, D −0.044 (−0.109 to 0.025) against plant 0.213; excluded |
| [#341](rounds/340-349.md#round-341) | — | Review | orders kept; no cold read (eight outside items); next review #346 |
| [#342](rounds/340-349.md#round-342) | — | Outside | a Latin-letter layer before rune spelling: fits the unsolved word lengths better than rune-spelt English for 8 of 8 texts (Blake χ² 53.4 against 557.6); supported, confounded with any lengthening; shape and decode follow-ups queued |
| [#343](rounds/340-349.md#round-343) | — | Outside | the Latin layer's shape on the solved base: χ² 274.9, worst of five (S 179.9, binomial 54.5, one per word 47.7, compound 115.2); no model fits (all p < 0.01); no decision, Latin not favoured |
| [#344](rounds/340-349.md#round-344) | — | Outside | a Latin layer under φ(p), p and the primers by column IoC of Latin-spelt decrypts: plant failed (top at 5,211, not 1,234); real top 2.825 is the decoder's vowel-pair artefact, not language; no decision; a two-letter-rune share follow-up queued |
| [#345](rounds/340-349.md#round-345) | — | Outside | a Latin layer under φ(p), p and the primers by the two-letter-rune share of decrypts: real min 0.095 against null 0.105, line 0.055 (plant 0.005 at its key); excluded |
| [#346](rounds/340-349.md#round-346) | — | Review | orders kept; no cold read (six outside items); next review #351 |
| [#347](rounds/340-349.md#round-347) | — | Outside | Polybius coordinate addition over 5 × 6 and 6 × 5 Gematria grids, both empty-cell rules, φ(p), p and primers with the skip rule: control −4.012, real max −5.063 against null −4.972; excluded; a keyed-grid follow-up queued |
| [#348](rounds/340-349.md#round-348) | — | Outside | a check rune every m runes (L + ⌊L/m⌋, m 5–10) against the identity and #314's binomial law: plant recovered m 6 but failed its fit gate (p 0.0002, the half-split confound); no decision; a missing-length test queued |
| [#349](rounds/340-349.md#round-349) | — | Outside | the missing length under a check rune every m runes: words of exactly m runes appear at 0.93–1.53 times the solved share for every m 5–10 (plant 0 of 272.0); excluded, settling #348 |
| [#350](rounds/350-359.md#round-350) | — | Outside | a catalogue or litany by the lag-1 autocorrelation of words per unit: unsolved −0.075 (p 0.82), below every reference (0.057–0.251), plant 0.524; no decision (the rule left below-range open); retired as answered |
| [#351](rounds/350-359.md#round-351) | — | Review | orders kept; no cold read (four outside items); next review #356 |
| [#352](rounds/350-359.md#round-352) | — | Outside | a short keyword under φ(p), p and the primers by rune column IoC at periods 2–30: plant failed (top at index 7,106, not 1,234; long periods' small columns dominate); run stopped; no decision; a per-period z follow-up queued |
| [#353](rounds/350-359.md#round-353) | — | Outside | the inner keyword with per-period z: plant failed again (z 5.73 at index 9,462); diagnostic: the skip decoder recovers 0.300 of a flattened inner text at the true key, so both plants were doomed; no decision; a period-aware decoder parked |
| [#354](rounds/350-359.md#round-354) | — | Outside | cycle-walking mod 32 or 31, both directions, φ(p) and p mod M and the primers with the skip rule: control −4.453, real max −4.928 against null −4.949; excluded |
| [#355](rounds/350-359.md#round-355) | — | Outside | Ruby 2.6 `Random.new(seed)` keys on #333's seeds, two mappings, skip rule: control −4.027, real max −5.001 against null −4.989; excluded; .NET, R, MATLAB and Mathematica parked for want of a reference |
| [#329](rounds/320-329.md#round-329) | — | Outside | page 56's stream from book-number primes (after 3301·1033, 3301², 1033², 3301, 845145127, 1595277641): real −4.935 against null −4.942; excluded |
| [#356](rounds/350-359.md#round-356) | — | Review | his new order takes the top of the queue; no cold read, the outside list now above three; next review #361 |
| [#357](rounds/350-359.md#round-357) | — | Outside | a null-aware decoder under φ(p), p and the primers: control −4.422 at its true offset, real max −4.684 against null −4.625; excluded |
| [#358](rounds/350-359.md#round-358) | — | Outside | the surviving doublets as a signal: no message (one crossing reviewed as the uniform null's fault), no repeating key; the restart arm void, its plant misaligned, follow-up queued |
| [#359](rounds/350-359.md#round-359) | — | Outside | an inner keyword with a period-aware skip decoder: plants z 14.48 and 11.90, real max 5.50 against null 5.90, line 8.90; excluded under φ(p) and p, the primers without power |
| [#360](rounds/360-369.md#round-360) | — | Outside | key restarts at doublets, a plant per alignment: both plants found their index but missed the line (−4.666, −4.828), their own chance doublets the cause; real −5.081 and −5.098; no decision, parked |
| [#361](rounds/360-369.md#round-361) | — | Review | orders kept; the modulus, Polybius grid and melody reordered by direction; no cold read; a plant now runs through its decoder before rules are fixed; next review #366 |
| [#362](rounds/360-369.md#round-362) | — | Outside | #359's decoder under φ(n) and the prime gaps: plants z 12.44 and up, real max 6.29 against null 6.17, line 9.30; excluded; key-indexed keywords dropped, needing a branch at every rune |
| [#363](rounds/360-369.md#round-363) | — | Outside | 3301's public-key moduli as keys, four forms, skip and F rules: real −5.017 against null −5.012 and −4.964, control −4.012; excluded |
| [#364](rounds/360-369.md#round-364) | — | Outside | A keyed Polybius grid |
| [#365](rounds/360-369.md#round-365) | — | Power | the 30-rune prefilter finds 87 of 100 plants, the beam 100; no rerun |
| [#366](rounds/360-369.md#round-366) | — | Review | orders kept; a nineteenth cold read: of ten, four untested, six partly (one of them parked); nine join the outside list; the melody ran as #367; next review #371 |
| [#367](rounds/360-369.md#round-367) | — | Outside | the tracks melodies as keys: pyin notes, intervals, durations; excluded |
| [#368](rounds/360-369.md#round-368) | — | Outside | the skip rule lifted at prime running sums: excluded as a strict gate, highest share 0.383; two forms checked next |
| [#369](rounds/360-369.md#round-369) | — | Follow-up | prime line sums: 28 of 82, p 0.0019 position-matched, 0.046 over 24 forms; the skip beam is rate-free, so nothing reopens; thread closed |
| [#370](rounds/370-379.md#round-370) | — | Outside | primes indexed by the solved word sums: excluded, −5.015 against null −4.964 |
| [#371](rounds/370-379.md#round-371) | — | Review | orders kept; no cold read (seven outside items); next review #376 |
| [#372](rounds/370-379.md#round-372) | — | Outside | a chain on plaintext pair sums: 1 of 58 sums fits the doublet counts; decoded next |
| [#373](rounds/370-379.md#round-373) | — | Follow-up | the pair-sum chain decoded: no valid decode on any head; excluded |
| [#374](rounds/370-379.md#round-374) | — | Outside | fillers at prime positions: doublets at chance on every counter; excluded |
| [#375](rounds/370-379.md#round-375) | — | Outside | the key swapped, not skipped: excluded, −4.989 against null −5.037 |
| [#376](rounds/370-379.md#round-376) | — | Review | orders kept; no cold read (four outside items); next review #381 |
| [#377](rounds/370-379.md#round-377) | — | Outside | number squares as Hill matrices: excluded, −4.910 against null −4.911 |
| [#378](rounds/370-379.md#round-378) | — | Outside | the skip rule exempt for a rune class: no decision, 43% of random classes fit; no search changes |
| [#379](rounds/370-379.md#round-379) | — | Outside | the closing mark choosing the stream: excluded, the full stop closes about 95% of the runes |
| [#380](rounds/380-389.md#round-380) | — | Outside | a multi-tap plaintext autokey: excluded key-free by repeats for any tap set of span to 13 |
| [#381](rounds/380-389.md#round-381) | — | Review | orders kept; a twentieth cold read: of ten, one struck, four parked, five join the outside list; next review #386 |
| [#382](rounds/380-389.md#round-382) | — | Outside | an integrated numeric key: excluded, −4.928 against null −4.893 |
| [#383](rounds/380-389.md#round-383) | — | Outside | a half-word key: excluded for a key on most words; mild excess, p 0.023 uncorrected |
| [#384](rounds/380-389.md#round-384) | — | Outside | pointer-chase reading: excluded, z 2.10 inside the null maxima |
| [#385](rounds/380-389.md#round-385) | — | Outside | unit keyed by a hash of the previous unit |
| [#386](rounds/380-389.md#round-386) | — | Review | orders kept; a twenty-first cold read: of ten, two struck, two parked, six join the outside list; next review #391 |
| [#387](rounds/380-389.md#round-387) | — | Outside | one key rune per word of a book: excluded, 333 of 336 forms by predicted IoC, three by search |
| [#388](rounds/380-389.md#round-388) | — | Outside | a rotating fold to 29 symbols: excluded, page IoC 0.9869 |
| [#389](rounds/380-389.md#round-389) | — | Outside | unit IoC against the doublet shortage: the shortage accounts for it; deck keys no decision |
| [#390](rounds/390-399.md#round-390) | — | Outside | a filler after a rune class: no decision; the two-sample fit undoes the failure recorded against random nulls |
| [#391](rounds/390-399.md#round-391) | — | Review | orders kept; no cold read; the insertion retest takes in #320's parked follow-up and adds #256 and #270; next review #396 |
| [#392](rounds/390-399.md#round-392) | — | Outside | insertion laws under a two-sample fit: no law fails; the shape failures came from taking 506 words as exact |
| [#393](rounds/390-399.md#round-393) | — | Outside | technical plaintext: excluded on word shape, short share 0.27–0.32 against 0.193 |
| [#394](rounds/390-399.md#round-394) | — | Outside | a Jefferson cylinder: excluded from the stream start, best z 3.86 against a line of 4 |
| [#395](rounds/390-399.md#round-395) | — | Outside | word-list substitution: excluded on word shape over web2, 0 of 7 in all 32 cells |
| [#396](rounds/390-399.md#round-396) | — | Review | orders kept; a twenty-second cold read: of ten, none struck, two parked, eight join the outside list; next review #401 |
| [#397](rounds/390-399.md#round-397) | — | Outside | line-justification fill: excluded, line-width sd 73.6 against 20.6 at most when filled |
| [#398](rounds/390-399.md#round-398) | — | Outside | a doublet changing the key state: excluded, −4.934 against −4.938 |
| [#399](rounds/390-399.md#round-399) | — | Outside | rank exclusion |
| [#400](rounds/400-409.md#round-400) | — | Outside | equal-sum word swap |
| [#401](rounds/400-409.md#round-401) | — | Review | scheduled review |
| [#402](rounds/400-409.md#round-402) | — | Outside | derived prime streams |
| [#403](rounds/400-409.md#round-403) | — | Outside | deck keys |
| [#404](rounds/400-409.md#round-404) | — | Outside | free sentence offset |
| [#405](rounds/400-409.md#round-405) | — | Outside | Blum–Blum–Shub on the PGP moduli |
| [#406](rounds/400-409.md#round-406) | — | Review | review and twenty-third cold read |
| [#407](rounds/400-409.md#round-407) | — | Outside | book-pointer chain |
| [#408](rounds/400-409.md#round-408) | — | Outside | keyed overprint |
| [#409](rounds/400-409.md#round-409) | — | Outside | XOR differential chain |
| [#410](rounds/410-419.md#round-410) | — | Outside | RSA counter keystream |
| [#411](rounds/410-419.md#round-411) | — | Review | scheduled review |
| [#412](rounds/410-419.md#round-412) | — | Outside | Trithemian word table |
| [#413](rounds/410-419.md#round-413) | — | Outside | per-rune affine |
| [#414](rounds/410-419.md#round-414) | — | Outside | reverse onion |
| [#415](rounds/410-419.md#round-415) | — | Outside | summed texts |
| [#416](rounds/410-419.md#round-416) | — | Review | review and twenty-fourth cold read |
| [#417](rounds/410-419.md#round-417) | — | Outside | key times the last step |
| [#418](rounds/410-419.md#round-418) | — | Outside | salted re-keying runs |
| [#419](rounds/410-419.md#round-419) | — | Outside | Self-decimated prime stream |
| [#420](rounds/420-429.md#round-420) | — | Outside | RSA private exponents of successive primes |
| [#421](rounds/420-429.md#round-421) | — | Review | review and twenty-fifth cold read |
| [#422](rounds/420-429.md#round-422) | — | Outside | Key dealt centre-out or outside-in |
| [#423](rounds/420-429.md#round-423) | — | Outside | one-rune proclitics: supported on word shape, no search changes |
| [#424](rounds/420-429.md#round-424) | — | Outside | All-or-nothing package per segment |
| [#425](rounds/420-429.md#round-425) | — | Outside | each word as a base-29 integer: prime product and base 27 fit on word shape |
| [#426](rounds/420-429.md#round-426) | — | Review | scheduled review |
| [#427](rounds/420-429.md#round-427) | — | Outside | word integers under the named streams |
| [#428](rounds/420-429.md#round-428) | — | Outside | hash-iteration rune orders |
| [#429](rounds/420-429.md#round-429) | — | Outside | Elliptic-curve multiples as the key |
| [#430](rounds/430-439.md#round-430) | — | Outside | Coordinate addition beyond 5 × 6 |
| [#431](rounds/430-439.md#round-431) | — | Review | review and twenty-sixth cold read |
| [#432](rounds/430-439.md#round-432) | — | Outside | Zero key terms removed |
| [#433](rounds/430-439.md#round-433) | — | Outside | Word-level CBC |
| [#434](rounds/430-439.md#round-434) | — | Outside | Per-rune hash of each prime |
| [#435](rounds/430-439.md#round-435) | — | Outside | Ciphertext feedback with cycling lags |
| [#436](rounds/430-439.md#round-436) | — | Review | Review: no cold read, queues unchanged |
| [#437](rounds/430-439.md#round-437) | — | Outside | A key indexed by occurrence count |
| [#438](rounds/430-439.md#round-438) | — | Outside | Rolling plaintext feedback |
| [#439](rounds/430-439.md#round-439) | — | Outside | A substitution sandwich |
| [#440](rounds/440-449.md#round-440) | — | Outside | A word-wise progressive key |
| [#441](rounds/440-449.md#round-441) | — | Review | Review: twenty-seventh cold read |
| [#442](rounds/440-449.md#round-442) | — | Outside | Multiplicative orders as the prime stream |
| [#443](rounds/440-449.md#round-443) | — | Outside | A geometric key per word |
| [#444](rounds/440-449.md#round-444) | — | Outside | A Lucas–Lehmer squaring stream |
| [#445](rounds/440-449.md#round-445) | — | Outside | A Burrows–Wheeler layer |
| [#446](rounds/440-449.md#round-446) | — | Review | Review: no cold read, queues unchanged |
| [#447](rounds/440-449.md#round-447) | — | Outside | The stream index in Gray-code or bit-reversed order |
| [#448](rounds/440-449.md#round-448) | — | Outside | One rune split into two after the doublet stage |
| [#449](rounds/440-449.md#round-449) | — | Outside | Riemann zeta zeros as the key |
| [#450](rounds/450-459.md#round-450) | — | Outside | A keyed Latin-table chain |
| [#451](rounds/450-459.md#round-451) | — | Review | Review: twenty-eighth cold read |
| [#452](rounds/450-459.md#round-452) | — | Outside | Summed wheels or a periodic key, lag comb |
| [#453](rounds/450-459.md#round-453) | — | Outside | Interrupter as the doublet fix |
| [#454](rounds/450-459.md#round-454) | — | Outside | Generalised totients of primes |
| [#455](rounds/450-459.md#round-455) | — | Outside | A key read downward, or bouncing |
| [#456](rounds/450-459.md#round-456) | — | Review | Review: no cold read |
| [#457](rounds/450-459.md#round-457) | — | Outside | A running product under a book modulus |
| [#458](rounds/450-459.md#round-458) | — | Outside | Overflow and float artefacts as the key |
| [#459](rounds/450-459.md#round-459) | — | Outside | Key from the running plaintext total |
| [#460](rounds/460-469.md#round-460) | — | Outside | A chain anchored on a bigram gap |
| [#461](rounds/460-469.md#round-461) | — | Review | Review: twenty-ninth cold read |
| [#462](rounds/460-469.md#round-462) | — | Outside | The stream enters mid-segment |
| [#463](rounds/460-469.md#round-463) | — | Outside | Chain steps from a table of primes |
| [#464](rounds/460-469.md#round-464) | — | Outside | Fractional parts of roots |
| [#465](rounds/460-469.md#round-465) | — | Outside | Pohlig–Hellman on the prime values |
| [#466](rounds/460-469.md#round-466) | — | Review | Review: no cold read |
| [#467](rounds/460-469.md#round-467) | — | Outside | Per-prime invariants other than φ |
| [#468](rounds/460-469.md#round-468) | — | Outside | A Feistel network at segment level |
| [#469](rounds/460-469.md#round-469) | — | Outside | RSW time-lock on the moduli |
| [#470](rounds/470-479.md#round-470) | — | Outside | a book under the prime stream |
| [#471](rounds/470-479.md#round-471) | — | Review | orders kept; thirtieth cold read: nine join, one parked |
| [#472](rounds/470-479.md#round-472) | — | Outside | decimal concatenated primes in groups |
| [#473](rounds/470-479.md#round-473) | — | Outside | a continuant key over named streams |
| [#474](rounds/470-479.md#round-474) | — | Outside | a generator reseeded at every rune |
| [#475](rounds/470-479.md#round-475) | — | Outside | sentence keys from a unit sum |
| [#476](rounds/470-479.md#round-476) | — | Review | orders kept; prefilters tuned on plants |
| [#477](rounds/470-479.md#round-477) | — | Outside | a discrete-log stream |
| [#478](rounds/470-479.md#round-478) | — | Outside | Early Modern spelling as the plaintext |
| [#479](rounds/470-479.md#round-479) | — | Outside | Middle English as the plaintext |
| [#480](rounds/480-489.md#round-480) | — | Outside | constructed languages as the plaintext |
| [#481](rounds/480-489.md#round-481) | — | Review | orders kept; shape tests must pass English first |
| [#482](rounds/480-489.md#round-482) | — | Outside | named streams under trained constructed-language models |
| [#483](rounds/480-489.md#round-483) | — | Outside | running composition in the affine group |
| [#484](rounds/480-489.md#round-484) | — | Outside | a book by moving-window sum |
| [#485](rounds/480-489.md#round-485) | — | Outside | Möbius per-rune map |
| [#486](rounds/480-489.md#round-486) | — | Review | orders kept; thirty-first cold read: six join, three parked, one struck |
| [#487](rounds/480-489.md#round-487) | — | Outside | Prime stream in Perl string sort |
| [#488](rounds/480-489.md#round-488) | — | Outside | Skip rule lifted by word class |
| [#489](rounds/480-489.md#round-489) | — | Outside | φ over Gematria-smooth integers |
| [#490](rounds/490-499.md#round-490) | — | Outside | Doublet check per content-defined chunk |
| [#491](rounds/490-499.md#round-491) | — | Review | orders kept; no cold read |
| [#492](rounds/490-499.md#round-492) | — | Outside | Carry generators mod 29 |
| [#493](rounds/490-499.md#round-493) | — | Outside | Plaintext-clocked multiplier |
| [#494](rounds/490-499.md#round-494) | — | Outside | Key from a compressed text |
| [#495](rounds/490-499.md#round-495) | — | Review | his order done; thirty-second cold read: eight join, one parked, one struck |
| [#496](rounds/490-499.md#round-496) | — | Outside | Coarse view of a finer ring |
| [#497](rounds/490-499.md#round-497) | — | Outside | Decimated prime stream |
| [#498](rounds/490-499.md#round-498) | — | Outside | Doublets, outside |
| [#499](rounds/490-499.md#round-499) | — | Outside | Named streams, outside |
| [#500](rounds/500-509.md#round-500) | — | Review | the outside list stands; four runnable items fill #501 to #504; next review #505 |
| [#501](rounds/500-509.md#round-501) | — | Outside | Geminating spelling: already readable |
| [#502](rounds/500-509.md#round-502) | — | Outside | Stop-and-go clocking, outside |
| [#503](rounds/500-509.md#round-503) | — | Outside | Totient feedback, outside |
| [#504](rounds/500-509.md#round-504) | — | Outside | Word-scaled prime template, outside |
| [#505](rounds/500-509.md#round-505) | — | Review | thirty-third cold read: six join, three parked, one struck; next review #510 |
| [#506](rounds/500-509.md#round-506) | — | Outside | Pre-differenced plaintext, outside |
| [#507](rounds/500-509.md#round-507) | — | Outside | Digit-reversed primes, outside |
| [#508](rounds/500-509.md#round-508) | — | Order | the q and doublet link with no key: two null forms excluded, two left |
| [#509](rounds/500-509.md#round-509) | — | Outside | ciphers that resemble LP2: 94 surveyed, 19 texts measured; no new key-free handle; LP2 alone has lag-1-only suppression; three small gaps and outside contact await his order |
| [#510](rounds/510-519.md#round-510) | — | Outside | a maker's slip: one or two jumps or stalls in a head cost little, reach 0.944 and 0.933; past exclusions hold |
| [#511](rounds/510-519.md#round-511) | — | Outside | a deck moved by each plaintext rune: gives LP2's r1, r2 and IoC, but LP2's isomorphs 474 lie below all 200 simulations, lowest 487: excluded, thin margin |
| [#512](rounds/510-519.md#round-512) | — | Outside | repeated bigrams to period 2,000 and by segment: top z 4.13 at 142, line 4.92; 0 of 8 segments over; excluded on the whole stream |
| [#513](rounds/510-519.md#round-513) | — | Outside | one key sheet reused from each page start: index z 0.19, grid z 1.16; excluded; GEE form void |
| [#514](rounds/510-519.md#round-514) | — | the author | non-obvious statistics and runes as geometry: 57 statistics from three research reports flag nothing; largest |z| 2.82 against 4.73; eight of 13 plant kinds reached, generators not |
| [#515](rounds/510-519.md#round-515) | — | the author | dots as geometry: no structure on the page or the stream, largest |z| 3.02 against 4.24; pixel flags are rendering, every row's dots share one height; lines and circles go undetected |
| [#516](rounds/510-519.md#round-516) | — | the author | the book as one designed object: 150 figures mapped by place and orientation; no step at art, segment or cluster boundaries (z 1.37 against 3.41), no mirror symmetry (1.29 against 3.37), no shared sheet under reversal (2.00 against 3.56); ciphers that all read flat stay unseen |
| [#517](rounds/510-519.md#round-517) | — | the author | what #516 left open: no skip-rule change at section boundaries (z 2.20 against 4.65); no key shared by a short section where plants reach it (3.49 against 3.80 on 25–31, a chance fit on drop-one); a joint key profile now reaches sections of 5 to 16 pages; additive streams stay inseparable |
| [#518](rounds/510-519.md#round-518) | — | the author | what #517 left open, by a two-time-pad beam under a four-gram model: no shared key within a section (z 2.82 against 3.81), no palindromic key per page (3.49 against 4.00) or per section (2.32 against 4.34), no key running on across sections (4.09 against 5.17); power holds for English-like plaintext, almost none for the solved pages' style |
| [#519](rounds/510-519.md#round-519) | — | the author | #518 under a model matched to the solved pages' style: solved-style plant pairs gain (z 2.26 against 1.22) but reach no section (1 of 20 solved, 0 of 80 Burton plants) and English-like power falls; real stage not run, #518 stands |
| [#520](rounds/520-529.md#round-520) | — | the author | word lengths across 33 language texts: the gate to pick English from the solved pages fails; LP2 is excluded from King James English (z −5.89), Chaucer and Beowulf, and fits Burton's learned prose (0.05); fewer two-rune words, more long ones than the solved pages |
| [#521](rounds/520-529.md#round-521) | — | the author | cribs pinned inside the depth beam: 69 cribs at 116 word-length placements, no clearance (2.86 against 5.43); plants reach a per-page key on solved and Burton-style text at 16 runes or more |
| [#522](rounds/520-529.md#round-522) | — | the author | composed prime streams and prime-machine state: no hit in 64 searches (−4.935 against null −4.970), five forms outside the IoC band; excluded |
| [#523](rounds/520-529.md#round-523) | — | the author | OEIS sequences of 60+ terms as keys: no hit (−4.541 against null −4.503); excluded |
| [#524](rounds/520-529.md#round-524) | — | the author | R, .NET and MATLAB seeded keys: no hit (−4.990 against null −4.983); excluded, Mathematica untested |
| [#525](rounds/520-529.md#round-525) | — | Outside | word-block diffusion (prefix sums, Pascal) under a stream: no hit in 352 searches (−4.926 against null −4.897); excluded |
| [#526](rounds/520-529.md#round-526) | — | Outside | a key grown from the solved text, 1,078 streams: no hit (−4.892 against null −4.890); excluded |
| [#527](rounds/520-529.md#round-527) | — | the author | three pages decoded jointly under one key (Mason): 304 triple tests, no clearance (2.66 against 5.20); plants reach about half of solved-style and novel keys, no Burton-style ones |
| [#528](rounds/520-529.md#round-528) | — | the author | cribs under a key running on across a section's pages: 116 placements against the other sections, no clearance (3.49 against 5.64); 16-rune plants reach the key on novel and Burton-style text |
| [#529](rounds/520-529.md#round-529) | — | the author | the prime check's unit on the solved pages: sentences (0.472 against 0.149) and clauses (0.462 against 0.154) pass at p 0.0001, words and lines do not |
| [#530](rounds/530-539.md#round-530) | — | the author | word-length fits on the parked corpora: 7 of 8 excluded (Agrippa −5.50 to Sanskrit −17.79); the English Poetic Edda fits marginally (−3.12) and its stream search finds no hit |
| [#531](rounds/530-539.md#round-531) | — | the author | parked key sources under the skip rule: wamerican as running key (16 searches) and beacon and block values by SHA-512 (2,432) give 0 hits; RAND's digits as a pad (24, addendum) 0 hits |
| [#532](rounds/530-539.md#round-532) | — | the author | Burton or fused English: word lengths cannot tell fused plain English from unfused learned prose (failed gate); LP2 fits THE/AND/OF/HE fused (−1.21) as well as Burton (0.05), not random fusing (−3.57) |
| [#533](rounds/530-539.md#round-533) | — | the author | Depth test on fused plaintext: #518's model clears 38 of 80 fused plants against 60 as written; a fused-trained model clears 48 but fails its controls (page fold 4.22 against 4.05); calibrated, it passes them and clears 39, so no real stage |
| [#534](rounds/530-539.md#round-534) | — | the author | fused cribs: 345 fused cribs at 776 placements under #518's model; page restart no clearance (5.54 against 6.37); run-on controls gate failed, as one control partner sets its own bar (6.72), so not run |
| [#535](rounds/530-539.md#round-535) | — | #534 follow-up | run-on fused cribs on an independent control's bar: #534's control placement 6.72 is over the bar of 6.47, so the gate fails, no real stage, and the thread is parked |
| [#536](rounds/530-539.md#round-536) | — | Review | the author's order, the queue empty: thirty-fourth cold read, ten join, none parked or struck; they run from Next in order; next review #541 |
| [#537](rounds/530-539.md#round-537) | — | Outside | a balanced key dealt without replacement: rune-count dispersion has no power over English (0.01 and 0.00), so it is parked unscored |
| [#538](rounds/530-539.md#round-538) | — | Outside | bilingual interlinear plaintext: gate failed, as the Old English mixtures cannot tell plain English apart; Latin alone follows as #539 |
| [#539](rounds/530-539.md#round-539) | — | #538 follow-up | English–Latin interleaves: a quarter or three quarters Latin excluded; half-and-half at the edge, under models that cannot tell plain English apart; scorer follow-up parked |
| [#540](rounds/540-549.md#round-540) | — | Outside | a 5-bit hash keystream whose overflow writes nulls: 95,040 decodes, real max −4.921 against null −4.872; excluded for #004.2's seeds |
| [#541](rounds/540-549.md#round-541) | — | Review | #536's order kept, the outside numbers also as #540's null keystream; parked list unchanged; next review #546 |
| [#542](rounds/540-549.md#round-542) | — | Outside | machine tokens: no 8-rune bump (R 1.239 against 1.347, power 0.81); no word over 14 runes, which raises whether insertion laws fit LP2's tail |
| [#543](rounds/540-549.md#round-543) | — | #542 question | LP2's 14-rune ceiling: per-rune insertion from the solved base excluded (P 0.002); one per word or Burton-like prose fit; #540's null key loses its solved-base length support |
| [#544](rounds/540-549.md#round-544) | — | Outside | a de Bruijn key, B(29, 3) and B(29, 4), every offset: real max −4.839 against null −4.901; excluded |
| [#545](rounds/540-549.md#round-545) | — | Outside | the 2012–2013 puzzle numbers as prime-stream starts, generator seeds and hash seeds: real max −4.895 against null −4.913; excluded |
| [#546](rounds/540-549.md#round-546) | — | Review | #536's order stands; parked list unchanged; time the largest piece; next review #551 |
| [#547](rounds/540-549.md#round-547) | — | Outside | coreutils `shuf -r` keystreams over 3301's files and the held texts: real max −4.917 against null −4.919; excluded |
| [#548](rounds/540-549.md#round-548) | — | Outside | XOR on 5-bit letter codes: bounded by #004.4 and the coincidence rows; page-head XOR depth ranks 52, 4 and 9 of 61; excluded |
| [#549](rounds/540-549.md#round-549) | — | Outside | keys read from the page images' luminance: 584 of 900 streams excluded by IoC, 316 searched with real max −4.950 against null −4.964; excluded |
| [#550](rounds/550-559.md#round-550) | — | Outside | bash `$RANDOM` and mawk 1.3.3 over every seed, gawk and BWK awk at default and in-book seeds: no hit; excluded |
| [#551](rounds/550-559.md#round-551) | — | Review | The outside list spent: thirty-fifth cold read, nine join, one struck (an Ave Maria word code, #258's test); they run from Next in order; next review #556 |
| [#552](rounds/550-559.md#round-552) | — | Outside | A progressive keyword by lag-m difference IoC: p 0.781; excluded when one keyword and step run through the book (pooled plants 10 of 10), no power per segment (5 of 20) |
| [#553](rounds/550-559.md#round-553) | — | Outside | A Pollard-rho map x² + c on 3301's RSA moduli and 3301·1033: −4.901 against null −4.874, no hit; excluded |
| [#554](rounds/550-559.md#round-554) | — | Outside | RC4 and Spritz over a 29-rune state, keyed by in-book phrases: −4.904 against null −4.928, no hit; excluded |
| [#555](rounds/550-559.md#round-555) | — | Outside | 3301's files and the held texts as base-29 numbers: −4.891 against null −4.888, no hit; excluded |
| [#556](rounds/550-559.md#round-556) | — | Review | #551's order stands; parked list unchanged; plant the unit the statistic decides on; next review #561 |
| [#557](rounds/550-559.md#round-557) | — | Outside | A multiplicative lagged-Fibonacci key primed by in-book phrases: −4.941 against null −4.900, no hit; excluded |
| [#558](rounds/550-559.md#round-558) | — | Outside | A word-level plaintext autokey under page 56's streams: −4.940 against null −4.875, no hit; excluded |
| [#559](rounds/550-559.md#round-559) | — | Outside | An LCG modulo 29^k from the book's numbers, top digit: −4.906 against null −4.896, no hit; excluded |
| [#560](rounds/560-569.md#round-560) | — | Outside | Rune Poem key queues (names, stanzas, shared) under page 56's streams: best −4.512, under the line and not language; excluded |
| [#561](rounds/560-569.md#round-561) | — | Review | #551's order stands; parked list unchanged; check a beam's width on plants first; next review #566 |
| [#562](rounds/560-569.md#round-562) | — | Outside | Perl CPAN generators (MT, ISAAC, Math::Prime::Util) at in-book seeds, MT over every 32-bit seed: best −4.808 against null −4.811; excluded |
| [#563](rounds/560-569.md#round-563) | — | Review, brought forward | Next empty; a thirty-sixth cold read: of ten, none struck, one parked, nine join Next; next review #568 |
| [#564](rounds/560-569.md#round-564) | — | Outside | interrupted key restarting at a rare cipher bigram: largest z 2.88 against a line of 4.26, plants 12 of 20; excluded |
| [#565](rounds/560-569.md#round-565) | — | Outside | page 56's hash as a base-29 fraction: −4.929 against null −4.860; excluded |
| [#566](rounds/560-569.md#round-566) | — | Outside | polynomial Weyl and golden-hash keys, 90 streams: −4.916 against null −4.903; excluded |
| [#567](rounds/560-569.md#round-567) | — | Outside | Gaussian-prime direction and coordinate keys, 40 streams: −4.935 against null −4.944; excluded |
| [#568](rounds/560-569.md#round-568) | — | Review | #563's order stands, five items left; parked list unchanged; no new practice; next review #573 |
| [#569](rounds/560-569.md#round-569) | — | Outside | Pythagorean-triple tree keys, 21 streams: −4.915 against null −4.942; excluded |
| [#570](rounds/570-579.md#round-570) | — | Outside | base-29 multiplication by 187 book constants: degenerate maxima left the ruled test without power; addendum −4.671 against −4.600; excluded, layered form parked |
| [#571](rounds/570-579.md#round-571) | — | the author | the 2013 shell's gapped prime list and its missing primes as keys, 12 streams: −4.974 against null −4.984; excluded |
| [#572](rounds/570-579.md#round-572) | — | the author | fused plaintext under depth: #533's uncut gain is a lift every longer partner gets (0.053 sd on plants and unrelated pairs, t −0.01); no calibrated test of #518's design reaches past 38 of 80 |
| [#573](rounds/570-579.md#round-573) | — | Review | his order stands, one item left; a power gain is checked on unrelated pairs under the same change first; next review #578 |
| [#574](rounds/570-579.md#round-574) | — | #511's deck, made firm | share at or below LP2's T10: Burton 0.0365, the others under 0.01; the plain deck stands for Burton-style prose |
| [#575](rounds/570-579.md#round-575) | — | the deck's long isomorphs | LP2 35 shared 20-rune windows, share 0.373: stands; none informative, so no key search; parked |
| [#576](rounds/570-579.md#round-576) | — | Mathematica's seeded generators | 37,325 keys, real −4.969 vs null −4.962, no hits: excluded |
| [#577](rounds/570-579.md#round-577) | — | Mathematica's ExampleData texts as running keys | 602 streams, real −4.891 vs null −4.886, no hits: excluded |
| [#578](rounds/570-579.md#round-578) | — | Review | Wolfram's word lists join Next as #579; parked list unchanged; outside-runtime keys are shape-checked; next review #583 |
| [#579](rounds/570-579.md#round-579) | — | Wolfram's word lists as running keys | four streams, real −4.897 vs null −4.883, no hits: excluded; the Wolfram order is done |
| [#580](rounds/580-589.md#round-580) | — | Rethink | thirty-seventh cold read and an outside-work scan: nine constructions join as five outside rounds, one parked; next review #585 |
| [#581](rounds/580-589.md#round-581) | — | Outside | the onion shell's prime list as a position selector, 146 cells: −4.834 against null −4.848; excluded |
| [#582](rounds/580-589.md#round-582) | — | Outside | textbook and Lehmer generators, in-book seeds and every `ran1`/`ran2` idum: −4.828 against null −4.838 at best; excluded |
| [#583](rounds/580-589.md#round-583) | — | Outside | running CRC-32 and Adler-32 plaintext feedback, 16 forms: −5.040 against null −5.065; excluded |
| [#584](rounds/580-589.md#round-584) | — | Outside | runtime generators (GLib, MSVCRT, macOS, V8, VB) over every seed or state: no hit, plants 245 of 384; excluded |
| [#585](rounds/580-589.md#round-585) | — | Review | three texts at book offsets runs as #586, then a cold read; plant floors fixed before a sweep; next review #590 |
| [#586](rounds/580-589.md#round-586) | — | Outside | three of #415's texts summed at book offsets, 372,768 set-heads: −4.906 against null −4.934; excluded |
| [#587](rounds/580-589.md#round-587) | — | Outside | thirty-eighth cold read: nine join as five outside rounds, BSD `random()` struck; next review #590 |
| [#588](rounds/580-589.md#round-588) | — | Outside | Blum–Micali orbits on four book primes, 120 streams: −4.906 against null −4.935; excluded |
| [#589](rounds/580-589.md#round-589) | — | Outside | phrase-seeded Perl randlib and Java `SHA1PRNG`, 1,003 keys: −4.999 against null −4.966; excluded; #324's prefilter found 6 of 10 plants, so five rounds rerun in full |
| [#590](rounds/590-599.md#round-590) | — | Review | the prefilter rerun runs first as #591; a prefilter is measured on ten plants first; next review #595 |
| [#591](rounds/590-599.md#round-591) | — | Main | #324, #333, #355, #524 and #576 rerun with no prefilter, 47,824 keys: no hit; their exclusions hold in full |
| [#592](rounds/590-599.md#round-592) | — | Outside | phrase-keyed Salsa20, ChaCha20 and PBKDF2, 72,432 keys: −4.922 against null −4.924; excluded |
| [#593](rounds/590-599.md#round-593) | — | Outside | an order-29 Dirichlet character as the key, 9,660 streams: −4.813 against null −4.858; excluded |
| [#594](rounds/590-599.md#round-594) | — | Outside | sweepable generators, second set: 73 keys at 195 in-book seeds, and every state of xorshift32, SHR3, Borland and Delphi and 2³¹ Go seeds: −4.792 against null −4.792; excluded |
| [#595](rounds/590-599.md#round-595) | — | Review | queues empty: #596 is a thirty-ninth cold read; the inversive generator mod 3301 or 1033 returns to Later on #594's measured sweep cost; skip draws seeded per plant; next review #600 |
| [#596](rounds/590-599.md#round-596) | — | Outside | a thirty-ninth cold read: all ten join, two readings struck on expected IoC (largest prime factor, binary primes mod 29); six outside rounds queued under Next; next review #600 |
| [#597](rounds/590-599.md#round-597) | — | Outside | λ, σ and sopfr mod 29 and binary-concatenated primes as keys, 47 streams: −4.898 against null −4.893; excluded |
| [#598](rounds/590-599.md#round-598) | — | Outside | a phonemic English plaintext through CMUdict, two forms, seven texts: none inside the unsolved word shape, power under 0.7; no decision, and sound spelling moves every text away (shorter words) |
| [#599](rounds/590-599.md#round-599) | — | Outside | the 2014 release's file sizes, CRC-32s, gzip times and onion addresses as seeds, 46,716 keys across every coded generator and hash stream: −4.919 against null −4.890; excluded |
| [#600](rounds/600-609.md#round-600) | — | Review | queues unchanged; #601 takes Life, Rule 110 and Mandelbrot in an idle main slot; two practices carried forward (check a rebuilt runtime against a reference, log from the first full run); next review #605 |
| [#601](rounds/600-609.md#round-601) | — | Outside | Life (6 patterns, 75 page bitmaps), Rule 110 (3 seeds) and Mandelbrot escape times, 451 readouts: 424 struck on expected IoC, 27 searched at −4.918 against null −4.957; excluded |
