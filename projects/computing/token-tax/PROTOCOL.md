# The EU language token tax: protocol

The EU's 24 official languages have equal status, but language model providers charge per token, and the same
text splits into more tokens in some languages than in others. Users of those languages pay more for the same
request.

This study measures what the same content costs in tokens and money in each of the 24 EU official languages on
language models as of November 2026. It covers the text a user sends, and what the model writes back, including hidden
reasoning that is billed but not shown. Hungarian gets more detail, across legal, parliamentary and
encyclopedic text.

It only measures cost. Output quality, safety, political behaviour, legal fitness, cache behaviour under real
traffic and total cost of ownership are out of scope.

I expect every non-English EU language to cost more than English in input and visible output, hidden reasoning
to show a smaller gap, and Hungarian not to be the most expensive. The full predictions are under
[Expected results](#expected-results).

## Registration

| Record | What it fixes | Where and when |
|---|---|---|
| Protocol | This document as registered, SHA-256 `2f013fb2a9f22deeec1faab0d1a8f8f90ffa7e59efad1198c985fea069c61467` | OSF Registries, [10.17605/OSF.IO/5E9UJ](https://doi.org/10.17605/OSF.IO/5E9UJ), 2026-11-26, before any measurement |
| Sample manifest | `work/01-corpus/manifest.sha256`: one SHA-256 per sample file and source file. Its own hash is `2a309d39ca0617813e683b7c21ca5ed635a7d97744f57df3deeb39d343dceff3`, identical when rebuilt from scratch on 2026-10-19 | Attached to the registration |
| Results | Results, code, manifest and task file | Zenodo, one DOI per version |
| Updates | Input counts rerun each quarter on the models then current under the [rule](#models), outside the registered comparison | Zenodo, new versions of the same record |

Only the OSF timestamps prove when each record was made, since the author can change git commit dates.

## AI use

I wrote the code with Claude Code on Claude Opus 5 and 5.5 and read every script before running it. No
generative AI produced the measurements, which are tokeniser and API calls, and no model scores, selects or
interprets anything. The task instructions outside English were machine-drafted by `deepseek/deepseek-v4-pro` on
2026-10-15, and the three administrative tasks on 2026-11-21, as recorded per language in `data/tasks.yaml`.
I checked the Hungarian set by hand.

Claude Opus 5.5 drafted this document. I edited it and checked every fact. I do not keep the session
transcripts, but anyone can reproduce the results from the code and its history, the tokeniser revisions, the
model IDs and the dated outputs.

## Shared rules

- Every figure records its measurement date, the model ID resolved that day, the tokeniser revision SHA and
  the price date. Promotional prices are marked.
- Closed models run through each vendor's batch interface, which costs half as much and does not change token
  counts. Open models run as ordinary requests through OpenRouter at the cheapest provider, and I record which
  provider served them and at what precision. These are reported as hosted results.
- Outside the effort test, every model runs at medium reasoning effort, or at its default where it offers no medium level, which
  puts DeepSeek-V4-Pro-0813 at high and leaves reasoning off on Mistral Small 2603. The level is set per model
  in `params.yaml` and sent in every request, so a vendor changing its default does not change the run. Open
  models decode at temperature 0.7, and closed models get no temperature, since their APIs reject or ignore it.
  The request bodies are in `src/token_tax/generation.py`. Each language runs once, and Hungarian runs three
  times.
- The output limit is 8,000 tokens, answer plus reasoning, so answers end on their own. An answer that hits it
  is recorded as truncated and left out of length ratios, but never counted as a refusal.
- Spending stops at $60 on Anthropic's models and at $20 on all others. Before each
  wave (one run, language and model), the runner reserves its worst case, an input bound plus the full output
  limit on every request, against that model's cap. If that does not fit, it drops languages in the order
  fixed in `params.yaml`, Maltese first. English, Hungarian and every model are kept. The two side tests run after
  the main run, so a short budget drops them first.
- The only hand scoring is a check of 20 randomly drawn outputs for task completion.

The result is null if no model's output premium over English is larger than its input premium, and if pricing
per document ranks the models in the same order as pricing per token. A null result is published in full with
the same tables, and the sample, tasks and rules stay as registered.

## Prior work

| Source | Measured | Open |
|---|---|---|
| [Ovcharov, Tokenizer Tax](https://arxiv.org/abs/2605.24718) | Input fertility, 25 European languages, ten models, GPT-4o among them | Claude and Gemini; output |
| [The Invisible Language Tax](https://arxiv.org/abs/2609.39001) | Input premiums, seven 2026 tokenisers including Claude's counter, on NTREX | Output |
| [ellamind Tokenization Tax Report 2026](https://www.ellamind.com/blog/tokenization-tax-report-2026) | 20 tokenisers, 12 languages, input | Hungarian; output |
| [AppForge](https://appforge.hu/en/blog/hungarian-language-llm-benchmark/) | 12 models on one Hungarian business text: input 1.50 to 2.23 times English | Other languages; output |
| [mmPISA-bench](https://arxiv.org/abs/2606.07069) | GPT-5.1 and Claude Opus 4.5, 43 languages including Hungarian; output length by language in figures | Current models; hidden reasoning; released outputs |
| [Language Equality has a Price](https://arxiv.org/abs/2608.01395) | Nine models, 30 languages, dialogue games: the median non-English language costs 31% more than English | Input and output pooled; hidden reasoning; vendor counters |
| [Long CoT across languages](https://arxiv.org/abs/2508.14828) | Reasoning length differs by language on open models | Billed cost per EU language |
| [The Price of Thought](https://arxiv.org/abs/2510.08098) | Negotiation games across languages; open models reason in English, and reasoning and answer tokens are summed | Reasoning apart from the answer; billed cost per EU language |
| [Racka](https://arxiv.org/abs/2601.01244) | Adapted Hungarian tokeniser: 3.13 to 1.66 tokens per word against Qwen3-4B (−46.96%) on its validation set | Validation set not public |
| [Made in Hungary](https://arxiv.org/abs/2609.18284) | Qwen3-4B outperforms Racka under recommended settings | Tokeniser cost |
| [Zhu and Wang](https://arxiv.org/abs/2610.04295) | Prospective protocol, three open models, no results yet | Closed models |
| [Mind the Cap](https://arxiv.org/abs/2608.04160) | The output cap moves multilingual gaps by up to 57 points | Sets the high output limit here |

This study adds all 24 EU languages on current closed models, counted with the vendors' own counters, output
length against English with billed hidden reasoning as a separate part, and cost per whole document with its
share of the context window. The hidden-reasoning part is the one nobody has published.

## Seen before registration

The text sample (step 01) and the clembench table (step 08) were made before registration. No tokeniser has
counted the sample and no model has answered from it. While adding the administrative tasks on 2026-11-21, a
Claude session read the English character lengths of the 20 sampled acts, to apply the length limit, and the
first 100 characters of one Hungarian act, its Official Journal header. None of the results below used the registered sample, and the expected results were
written after them.

- **Open tokenisers on other text.** Five tokenisers on 400 OPUS-100 English–Hungarian pairs gave Hungarian
  1.21 to 1.72 times the English count (EuroLLM-22B lowest, PULI-LlumiX highest). On 25 PISA items in 21 EU
  languages from mmPISA-bench, Hungarian ranked 2nd to 6th, and Greek was highest on four of five tokenisers.
- **One open reasoning model.** On the same 25 items, Qwen3-4B (4-bit, local) gave visible Hungarian answers
  1.74 times the English length and thinking 1.14 times as long, and the thinking was mostly in English.
- **Hidden reasoning in public logs (step 08).** In
  [clembench's multilingual runs](https://github.com/clembench/clembench-multilingual-runs) (13 games, GPT-5.4
  and Opus 4.8, episodes paired with English), the median EU language pays 1.20 times English in billed
  hidden-reasoning tokens per call on both models, against 1.28 and 1.42 in visible output and 1.38 and 1.49 in input. Hungarian pays
  1.25 and 1.13.
- **Output limit.** In a trial on a long Hungarian task with an earlier lineup, four models stopped
  mid-answer at 2,500 tokens, and the longest complete answer was 4,577 tokens.

## Data

| Source | Text type | Unit | Use |
|---|---|---|---|
| [NTREX-128](https://github.com/MicrosoftTranslator/NTREX), commit `468c6b6`, CC BY-SA 4.0 | News | All 1,997 sentences in 123 articles, translated from English by people | Ratios; cost per article; output tasks. Turkish, Chinese and Korean appear here only, as comparators outside the EU table |
| [DGT-TM 2026](https://joint-research-centre.ec.europa.eu/language-technology-resources/dgt-translation-memory_en), volume 1, CC BY 4.0 | Legal | 2,000 translation units from acts from 2022 on, when full Irish translation began | Ratios |
| EUR-Lex via CELLAR | Legal | The 20 lowest-keyed acts from 2022 on that the DGT volume has in all 24 languages, whole | Ratios; cost per act; administrative output tasks, on acts of at most 10,000 English characters |
| [ParlaMint 5.0](http://hdl.handle.net/11356/2004), Hungarian corpus, CC BY 4.0 | Parliamentary, Hungarian | Whole speeches, lowest-keyed first, up to 2 MB of text | Cost per speech |
| [Hungarian Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), 2023-11-01 dump, CC BY-SA 3.0 | Encyclopedic, Hungarian | Whole articles, lowest-keyed first, up to 2 MB of text | Cost per article |

**Selection.** Text types are never pooled. Each unit's key is `sha256(seed|source|unit_id)`, with the seed in `params.yaml`, and the
language never enters it. Parallel sources choose units on the English side and every language takes the same IDs. A
unit missing in one language is listed in `missing.jsonl` and kept for the others. Text is NFC-normalised UTF-8, and sizes and gaps per language
are in `meta.json`.

## Models

**Rule.** Counting covers every current general-purpose tier of the three closed vendors, each open family's
current flagship, and the Hungarian and EU-built models below. Generation uses each closed vendor's mid-price
model, four open models, and Anthropic's two higher tiers, which give one vendor's tiers side by side. The IDs were resolved on 2026-11-17 and are fixed in `params.yaml`. A model
withdrawn before the run is replaced under the rule and recorded as a deviation.

| Origin | Counted (input side) | Also generated (output side) |
|---|---|---|
| Anthropic | claude-fable-5-2, claude-opus-5-5, claude-sonnet-5-5 | claude-fable-5-2, claude-opus-5-5, claude-sonnet-5-5 |
| OpenAI | gpt-6.2-astra, gpt-6.2-sol | gpt-6.2-sol |
| Google | gemini-4-carbon, gemini-4-argon, gemini-4-hydrogen | gemini-4-hydrogen |
| China | GLM-5.3, Kimi-K3.1-Pro, DeepSeek-V4-Pro-0813, DeepSeek-V4.1-Flash, Qwen3.8-27B | DeepSeek-V4-Pro-0813, Qwen3.8-27B |
| US | gpt-oss-120b (gpt-oss-20b shares its tokeniser), Llama-4-Maverick, Gemma-4-12B | gpt-oss-120b |
| EU | Mistral-Small-4-119B-2603, EuroLLM-22B, Teuken-7B | Mistral Small 2603 |
| Hungary | Racka-4B, PULI-LlumiX, PULI-GPT-3SX | |
| Check only | Qwen3-4B (Racka's base model) | |

Open tokenisers run locally from Hugging Face at a recorded revision. Closed models are counted only by their
vendor's endpoint for that ID (Anthropic `count_tokens`, OpenAI `responses/input_tokens`, Gemini
`countTokens`). No other tokeniser stands in. A model without a working counter is reported as unavailable, and
a counter that turns out to be billed is reported with its cost as a deviation.

## Metrics

**Input.** Tokens are counted per unit. Closed counters receive joined units in chunks of up to 20,000
characters, minus an empty-message baseline counted once per model.

| Metric | Definition |
|---|---|
| Ratio to English | A language's tokens over English tokens for the same units, per model and source (NTREX, DGT, EUR-Lex); also over units present in every language |
| Fertility | Tokens per whitespace-delimited word; not reported for Chinese and Korean |
| Tokens per document | Mean tokens in a whole NTREX article, EUR-Lex act, ParlaMint speech or Wikipedia article |
| Cost per document | Tokens per document × input list price on the price date, labelled buy (priced API) or self-host (tokens only) |
| Context share | Tokens per document over the model's advertised context window. Arithmetic only: usable context is not tested |
| Cache prices | Cache write and read rates, shown beside input and output prices. No hit rate is assumed |
| Rank change | Whether any two priced models swap order between per-token and per-document price |

**Output.** Each language gets thirteen tasks, with the same document and task in every language. Ten are
instructions over one NTREX article each, to summarise in three sentences, write a headline, explain to a
ten-year-old, list the key facts, reply by email, continue the article, rewrite a paragraph formally, ask three
questions, give pros and cons, and write a short thread. Three are administrative tasks over one short EUR-Lex
act each, to explain the act to a citizen, answer a citizen's question about it in a letter from a public
office, and list its obligations and who must meet them. Instructions are in the language measured, in the
informal second person. Article and act tasks are reported separately.

**Side tests.** Two smaller tests run beside the main run. In the English-instruction test, every generated
model answers the Hungarian tasks under the English instruction plus "Answer in Hungarian.", which tests
whether the instruction's language moves the bill. In the effort test, English and Hungarian run at low and at
high effort on Claude Sonnet 5.5, GPT-6.2 Sol and Gemini 4 Hydrogen.

Where an OpenRouter provider returns reasoning text without a reasoning count, the visible answer is counted
with the model's own tokeniser and the rest of the billed output is taken as reasoning. Anthropic bills thinking
inside its output count, so Claude's visible answer is counted with Anthropic's counting endpoint in the same way. An answer enters a
length ratio only if it ended before the limit, a language identifier agrees it is in the requested language,
and its visible part has at least 20 tokens. Failures are reported as counts per language and model.

| Metric | Definition |
|---|---|
| Generated length ratio | Visible plus billed reasoning tokens against English for the same task and model, as a total and as its two parts |
| Output cost per task | Output tokens × the output price actually billed |
| Trace class | Full trace, summary or unavailable. The language a model reasons in is not claimed, and an unavailable trace is never classed as English |
| Run-to-run spread | Hungarian only, from its three runs: the share of each trace class and the spread of lengths |
| Instruction-language effect | Hungarian generated length under the English instruction over that under the Hungarian one, same task and model, as a total and as its two parts |
| Effort effect | Hungarian generated length ratio to English at low, medium and high effort, per model, as a total and as its two parts |

## Expected results

- On non-adapted open tokenisers, Hungarian needs 1.2 to 1.8 times the English count on news, and more on
  legal text. The closed vendors' counters fall in the same range.
- The fertility ordering follows Ovcharov's, with English lowest and Maltese, Greek, Uralic and Baltic highest. Hungarian is
  not the most expensive EU language.
- Racka's tokeniser cuts Hungarian tokens substantially against Qwen3-4B, by less than 47% on legal and
  parliamentary text. PULI-LlumiX, with a Llama-3-size vocabulary, does not cut them.
- Visible output ratios are about as large as input ratios. Hidden-reasoning ratios are smaller than visible
  ones on the closed models, as in the clembench table, and vary more between models.
- At least one pair of models changes rank when priced per document.
- Under the English instruction, Hungarian answers are about as long, and the reasoning part is shorter.
- Reasoning grows with effort in both languages. Whether the Hungarian premium grows with it is exploratory,
  so no direction is predicted.
- The three Claude tiers, all at medium effort, are compared on generated-length ratio and its reasoning part.
  This comparison is exploratory, so no direction is predicted. Mistral Small 2603 runs without reasoning, so
  it has no reasoning part and is left out of every hidden-reasoning comparison.

## Checks

1. **Harness.** Before any sample text is read, every tokeniser must give zero tokens for empty text and the
   same count in batches as one at a time, and fixed probe strings are round-tripped and failures recorded. The
   code reading vendor answers is tested on fixed responses. A failure is a code fault and stops the work until
   fixed.
2. **Racka.** Racka against Qwen3-4B on each Hungarian source, reported beside the published −46.96% with a
   ±5-point band. Racka's validation documents are not public, so a figure outside the band is reported as a
   finding and stops nothing.
3. **Ordering.** The EU fertility ordering is compared with Ovcharov's on the tokenisers both studies share. A
   different ordering is reported and leaves the other results standing.

## Deviations

Every change after registration is added here with its date and reason.

- **2026-11-26, registration recorded.** The Registration table's Protocol row was filled in with the DOI and
  the registered file's hash, so this file no longer hashes to that value. The copy on OSF is the registered one,
  and it differs from this repository's first commit only in that row.
- **2026-11-27, hand check widened.** The check of task completion was extended from the registered 20 drawn
  outputs to 60, continuing the same seeded order, because 20 left the completion rate's interval wide. The
  registered 20 are reported apart from the 40 added after the first results were read.
- **2026-11-30, repeat runs and English instructions in every language.** After a cold read, the whole main run
  was repeated twice (`axis1.repeat_runs`, Hungarian once per repeat) so that output ratios carry run-to-run
  intervals, and the English-instruction test was extended from Hungarian to every output language, to measure
  how much the machine-drafted instructions drive answer length. Budget caps rose to 120 (Anthropic) and 60 (other)
  US dollars to cover them. Both were added after the first results were read and are reported as such.
- **2026-12-09, input metrics completed.** The registered ratio over units present in every language is now computed
  for the closed counters on legal segments, by recounting chunks built only from those units. Two exploratory
  measures were added after a cold read: fertility grouped by language family, to test the typological clause of the
  ordering prediction on every tokeniser, and the inputs' length in characters against English, to set the output
  length ratios against the inputs'. Both came after the first results were read. Gemini 4 Argon has no all-unit
  ratio: Google withdrew it from the count endpoint before the recount, so its legal-segment figures stay on the per-
  language shared units.
- **2026-12-10 to 2026-12-11, three open-model arms.** After the main results were read, three exploratory arms
  tested whether reasoning in English avoids the premium: Qwen3-4B thinking on 30 further NTREX articles in every
  language, the same model asked in English to answer in each language, and gpt-oss-20b as a second model family.
  Each arm's rule was time-stamped before its outputs were generated. They are reported as exploratory.
- **2026-12-13, interval rule set by simulation.** Percentile intervals over ten documents ran narrow, so a
  simulation refitting each model's document and run variation set the interval level at which a gap is read. Its
  rule was time-stamped after the results were read, and every gap read under it is reported as such.
- **2026-12-17, reporting corrections.** The preprint of 2026-12-03 gave the recount check the wrong sign and
  scored seven of the eight registered predictions. Version 2 corrects the sign and scores all eight. No
  measurement changed.
