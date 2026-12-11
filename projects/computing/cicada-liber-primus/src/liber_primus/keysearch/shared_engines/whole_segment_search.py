"""The whole-segment key search from #116 on, shared by each round's driver: named streams and a text family as running
keys under any per-word shift with page 56's F interrupters, by #114's compiled programmes under an English word
model; 3 permuted copies per segment set #104's lines, 20 planted controls gate the run. A Run names the model, text
family, forms, Atbash negation and scorer.
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache, partial

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition import retranscribed_texts as r140
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.artefact_keys import published_image_bytes as bx1
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.book_codes_and_word_keys import tiered_book_codes as r77
from liber_primus.keysearch.layer_search import circumference_divinity_layer as r152
from liber_primus.keysearch.layer_search import tied_phase_layer as r154
from liber_primus.keysearch.named_numeric_streams import late_offset_pairs as r89
from liber_primus.keysearch.named_numeric_streams import pair_sums_and_products as r90
from liber_primus.keysearch.page_level import solved_page_ciphertext_keys as bw2
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96
from liber_primus.keysearch.per_word_shift import text_streams_whole_segments as r104
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import compiled_prefilter as r114
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

COPIES, ALPHA = 3, 0.01
# Four workers keep free memory above half on the home Mac; six took it to 44%.
CHUNK, SPLIT, WORKERS_GPU = 131_072, 100_000, 4
# LEDGER's share of would-be doublets the key skips on; a skip run's controls use it
SKIP_Q = 0.81
MODELS = {"solved", "reversed", "pooled", "reversed-pooled", "prime-pooled", "latin", "oldenglish"}
# #192: a language model's text is cut into chunks shaped like the solved segments, so controls plant held-out chunks
LANGUAGES = {"latin": e6.latin_text, "oldenglish": e6.old_english}
REVERSED, POOLED = {"reversed", "reversed-pooled"}, {"pooled", "reversed-pooled", "prime-pooled"}
SIGN_RULES = ("sign by index", "sign by prime", "sign by sum")
PRIMES = np.array(lp.primes(lp.N))
ORDER = sorted(range(lp.N), key=lambda i: (lp.primes(lp.N)[i] % lp.N, i))


@dataclass(frozen=True, slots=True)
class Run:
    model: str
    texts: str
    forms: tuple[str, ...]
    negate: bool
    label: str
    gpu: bool
    scale: int = 1
    skip: bool = False
    windows: int = 1
    # #154's layer tied to the segment start, on the text family's keys and controls
    tied: bool = False
    # #161: each word's key sign free in the search, and the controls planted with #150's sign rules
    signs: bool = False
    named: bool = True
    # #175: the layer at any phase, not tied to the segment start, in the search and the controls
    anywhere: bool = False


def sub(model: str) -> list[int]:
    """Return the rune substitution a model's words go through: rarest_step_bound.py's prime-value order, or none."""
    return [ORDER.index(r) for r in range(lp.N)] if model == "prime-pooled" else list(range(lp.N))


@cache
def plaintexts(model: str) -> list[list[list[int]]]:
    """Return each solved segment as the model sees it: reversed or prime-substituted when the model is."""
    segs = lp.plain_segments()
    if model in LANGUAGES:
        ws, ends = LANGUAGES[model](), np.cumsum([0] + [len(s) for s in segs])
        return [ws[a:b] for a, b in itertools.pairwise(ends)]
    segs = [[w[::-1] for w in ws[::-1]] for ws in segs] if model in REVERSED else segs
    s = sub(model=model)
    return [[[s[r] for r in w] for w in ws] for ws in segs]


@cache
def word_model(model: str, *, excl: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return #095's log2 tables of the model's solved words without segment excl, plus its extra text."""
    u, b, t = np.full(lp.N, 0.1), np.full((lp.N, lp.N), 0.1), np.full((lp.N, lp.N, lp.N), 0.1)
    s = sub(model=model)
    extra = e6.english() if model in POOLED else []
    if model in LANGUAGES:
        extra = LANGUAGES[model]()[sum(map(len, lp.plain_segments())) :]
    extra = [[s[r] for r in (w[::-1] if model in REVERSED else w)] for w in extra]
    for w in [w for n, ws in enumerate(plaintexts(model=model)) if n != excl for w in ws] + extra:
        for i, c in enumerate(w):
            u[c] += 1
            if i:
                b[w[i - 1], c] += 1
            if i > 1:
                t[w[i - 2], w[i - 1], c] += 1
    u, b, t = u / u.sum(), b / b.sum(axis=1, keepdims=True), t / t.sum(axis=2, keepdims=True)
    return np.log2(u), np.log2(0.7 * b + 0.3 * u), np.log2(0.6 * t + 0.3 * b[None] + 0.1 * u)


def use(model: str) -> None:
    """Point the shared scorer at the model; call once per process, before any table is cached."""
    if model not in MODELS:
        raise ValueError(f"unknown English model {model}")
    r95.word_model = lambda excl: word_model(model=model, excl=excl)  # ty: ignore[invalid-assignment]  — see docstring


@cache
def text_streams(texts: str) -> dict[str, np.ndarray]:
    """Return the text family's streams: held, tier3, artefacts, images, pairs (#089, #090), spelling or layer."""
    if texts == "held":
        out = r96.streams()
        if part := os.environ.get("HELD_PART", ""):
            i, n = map(int, part.split("/"))
            out = {name: out[name] for name in sorted(out)[i::n]}
        return out
    if texts == "pairs":
        out = r89.pairs() | r90.products()
        if part := os.environ.get("PAIRS_PART", ""):
            i, n = map(int, part.split("/"))
            out = {name: out[name] for name in sorted(out)[i::n]}
        return out
    if texts == "images":
        return {name: k for name, k in _artefacts().items() if ".jpg " in name}
    if texts == "artefacts":
        out, part = _artefacts(), os.environ.get("ARTEFACT_PART", "")
        if part:
            i, n = map(int, part.split("/"))
            out = {name: out[name] for name in sorted(out)[i::n]}
        return out
    if texts == "spelling":
        return r140.streams()
    if texts == "layer":
        return r152.streams()
    if texts == "forward":
        return r154.forward()
    if texts == "tier3admitted":
        # φ(prime) is prime less one, which a free per-word shift absorbs
        keep = tuple(x for x in r152.TRANSFORMS if x != "phi(prime)")
        out = {n: k for n, k in text_streams(texts="tier3").items() if n.rsplit(" :: ", 1)[1] in keep}
        i, n = map(int, os.environ["TIER3_PART"].split("/"))
        return {name: out[name] for name in sorted(out)[i::n]}
    if texts != "tier3":
        raise ValueError(f"unknown text family {texts}")
    out = {}
    for name, ws in r77.tiers()[2].items():
        for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
            for t, k in k1.transforms(ws=w).items():
                if len(k) > r91.HEAD:
                    out[f"{name}{direction} :: {t}"] = k.astype(np.int64)
    return out


def _artefacts() -> dict[str, np.ndarray]:
    jpegs = sorted(p for p in bx1.ASSETS.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg"))
    files = {**{str(f.relative_to(bx1.ASSETS)): f.read_bytes() for f in jpegs}, **e4.byte_files()}
    out = {}
    # whole files, held as bytes (about 200 million runes); jobs widen one stream at a time for the scorer
    for name, b in files.items():
        a = np.frombuffer(b, dtype=np.uint8)
        out[f"{name} mod"] = a % lp.N
        out[f"{name} reject"] = a[a < 232] % lp.N
    out |= {name: (np.array(xs) % lp.N).astype(np.uint8) for name, xs in e4.hint_numbers().items()}
    out |= {name: k.astype(np.uint8) for name, k in bw2.streams().items()}
    seen, uniq = set(), {}
    for name, k in out.items():
        if len(k) > r91.HEAD and (key := k.tobytes()) not in seen:
            seen.add(key)
            uniq[name] = k
    return uniq


def streams(family: str, texts: str) -> dict[str, np.ndarray]:
    """Return the named streams or the text family's."""
    return r95.streams() if family == "named" else text_streams(texts=texts)


def _exact_best(
    c: np.ndarray, *, widx: np.ndarray, k: np.ndarray, form: str, offs: np.ndarray, g: np.ndarray, excl: int
):
    cand = offs[g >= g.max() - gs.TOL]
    sc = r114.programme_at(c=c, widx=widx, k=k, form=form, offs=cand, excl=excl)
    j = int(np.argmax(sc))
    return float(sc[j]), int(cand[j])


def top(n: int) -> int:
    """Return #105's top-list length for a stream with n offsets."""
    return max(r99.TOP, int(np.ceil(r99.TOP * n / 10_000)))


def search_gpu(
    family: str, c: np.ndarray, widx: np.ndarray, k: np.ndarray, excl: int, forms: tuple[str, ...], scale: int
) -> tuple[float, str]:
    """Return search's result with the GPU choosing candidates and #114 scoring every one near a cut."""
    best, kx, n = (-99.0, ""), gs.key(k=k), len(k) - len(c)
    for form in forms:
        if family == "named":
            offs = np.arange(min(r95.OFFSETS, n))
            sc, o = _exact_best(
                c=c,
                widx=widx,
                k=k,
                form=form,
                offs=offs,
                excl=excl,
                g=gs.scores(c=c, widx=widx, k=kx, form=form, offs=offs, excl=excl),
            )
        else:
            pre = gs.scores(c=c[: r99.PRE], widx=widx[: r99.PRE], k=kx, form=form, offs=np.arange(n), excl=excl)
            t = top(n=n) * scale
            cand = np.flatnonzero(pre >= np.partition(pre, n - t)[n - t] - gs.TOL)
            ex = r114.programme_at(c=c[: r99.PRE], widx=widx[: r99.PRE], k=k, form=form, offs=cand, excl=excl)
            offs = np.sort(cand[np.argsort(-ex, kind="stable")[:t]])
            sc, o = _exact_best(
                c=c,
                widx=widx,
                k=k,
                form=form,
                offs=offs,
                excl=excl,
                g=gs.scores(c=c, widx=widx, k=kx, form=form, offs=offs, excl=excl),
            )
        if sc > best[0]:
            best = (sc, f"{form} offset {o}")
    return best


def search(
    family: str, c: np.ndarray, widx: np.ndarray, k: np.ndarray, excl: int, forms: tuple[str, ...], scale: int
) -> tuple[float, str]:
    """Return the family's best whole-segment score over the forms."""
    best = (-99.0, "")
    for form in forms:
        n = len(k) - len(c)
        if family == "named":
            offs = np.arange(min(r95.OFFSETS, n))
            sc = r114.programme(c=c, widx=widx, k=k, form=form, lo=0, hi=len(offs), excl=excl)
        else:
            pre = np.concatenate(
                [
                    r114.programme(
                        c=c[: r99.PRE], widx=widx[: r99.PRE], k=k, form=form, lo=a, hi=min(a + CHUNK, n), excl=excl
                    )
                    for a in range(0, n, CHUNK)
                ]
            )
            offs = np.sort(np.argsort(-pre)[: top(n=n) * scale])
            sc = r114.programme_at(c=c, widx=widx, k=k, form=form, offs=offs, excl=excl)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), f"{form} offset {int(offs[j])}")
    return best


def _search(run: Run):
    if run.tied:
        return partial(r154.search_tied, windows=run.windows, back=sk.SLACK, anywhere=run.anywhere)
    return (
        partial(sk.search_skip, windows=run.windows, signs=run.signs) if run.skip else search_gpu if run.gpu else search
    )


def word_signs(p: np.ndarray, *, widx: np.ndarray, rule: str) -> np.ndarray:
    """Return red_team_sign_layer.py's per-word key sign, set by each word's first rune or its GP sum."""
    first = {w: int(p[t]) for t, w in reversed(list(enumerate(widx)))}
    total = np.bincount(widx, weights=PRIMES[p]).astype(np.int64)
    if rule == "sign by index":
        minus = {w: r % 2 == 1 for w, r in first.items()}
    elif rule == "sign by prime":
        minus = {w: PRIMES[r] % 4 == 3 for w, r in first.items()}
    else:
        minus = {w: total[w] % 2 == 1 for w in first}
    return np.array([-1 if minus[w] else 1 for w in widx])


def _work(item: tuple[Run, str, str, list[tuple]]) -> list[tuple]:
    run, family, name, texts = item
    use(model=run.model)
    k = np.asarray(streams(family=family, texts=run.texts)[name], dtype=np.int64)
    rows = []
    for i, copy, c, widx in texts:
        if len(k) > len(c) + r99.TOP:
            sc, desc = _search(run=run)(family=family, c=c, widx=widx, k=k, excl=-1, forms=run.forms, scale=run.scale)
            rows.append((name, i, copy, sc, desc))
    return rows


def plant(item: tuple[Run, int, str, int, str, int, str, int, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return a control's ciphertext, word index, unlayered key stream and planted key's name."""
    run, seed, family, seg, kname, off, form, woff, wname = item
    use(model=run.model)
    k, named = np.asarray(streams(family=family, texts=run.texts)[kname], dtype=np.int64), r95.streams()
    p, widx = r100.whole(words=plaintexts(model=run.model)[seg])
    sign, kk = r91.FORMS[form]
    free = sub(model=run.model)[lp.F]
    kc = k
    if run.tied:
        # controls alternate FIRFUMFERENFE and DIVINITY by seed, each starting with the segment unless anywhere
        layer = r154.LAYERS[seed // 2 % 2]
        q = int(np.random.default_rng((175, seed)).integers(len(layer))) if run.anywhere else (-off) % len(layer)
        kname = f"{kname} + {layer} copy {q}"
        kc = r154.copies(k=k, layer=layer)[q]
    sgn = np.ones(len(p), dtype=np.int64)
    if run.signs:
        rule = SIGN_RULES[seed % len(SIGN_RULES)]
        kname, sgn = f"{kname} {rule}", word_signs(p=np.asarray(p), widx=np.asarray(widx), rule=rule)
    # built as the search sees it, after any negation: a plaintext F stays an F, as in the real cipher
    c, j, rng = [], off, np.random.default_rng((3301, seed))
    for t, r in enumerate(p):
        if r == free:
            c.append(lp.F)
            continue
        x = int(sign * (r + kk * sgn[t] * kc[j] + named[wname][widx[t] + woff]) % lp.N)
        while run.skip and c and x == c[-1] and rng.random() < SKIP_Q:
            j += 1
            x = int(sign * (r + kk * sgn[t] * kc[j] + named[wname][widx[t] + woff]) % lp.N)
        c.append(x)
        j += 1
    return np.array(c), widx, k, kname


def _control(item: tuple[Run, int, str, int, str, int, str, int, str]) -> tuple[float, str]:
    run, seed, family, seg, _, off, form, _, _ = item
    c, widx, k, kname = plant(item)
    sc, desc = _search(run=run)(family=family, c=c, widx=widx, k=k, excl=seg, forms=run.forms, scale=run.scale)
    return sc, f"control {seed}: segment {seg} {run.model}, {family} {kname} {form} offset {off} → {desc}"


def setup(run: Run) -> tuple[list, dict, list]:
    """Return the segments with their permuted copies, each segment's length change and the control plans."""
    rng = np.random.default_rng(3301)
    segs, named = lp.segments(), r95.streams()
    texts, diffs = [], {}
    for i in lp.UNSOLVED:
        c, widx = r100.whole(words=segs[i][0])
        if len(c) >= r91.HEAD:
            c = -c % lp.N if run.negate else c
            diffs[i] = len(c) - len(segs[i][0])
            texts.append((i, -1, c, widx))
            texts += [(i, j, np.array(dshuffle(c=c, rng=rng), dtype=np.int64), widx) for j in range(COPIES)]
    plan, wnames = [], list(named)
    for s in range(r95.CONTROLS):
        family = ("named", "text")[s % 2]
        ks = streams(family=family, texts=run.texts)
        seg = int(rng.choice(r100.CONTROL_SEGMENTS))
        # a skip run's key needs room for the skips
        n = sum(map(len, lp.plain_segments()[seg])) * (2 if run.skip else 1)
        fit = [name for name in ks if len(ks[name]) > n + r99.TOP]
        kname = fit[rng.integers(len(fit))]
        top = min(r95.OFFSETS, len(ks[kname]) - n) if family == "named" else len(ks[kname]) - n
        off = int(rng.integers(top))
        # a one-form run draws no form, which keeps #116's and #120's control plans
        form = run.forms[rng.integers(len(run.forms))] if len(run.forms) > 1 else run.forms[0]
        plan.append(
            (run, s, family, seg, kname, off, form, int(rng.integers(1_000)), wnames[rng.integers(len(wnames))])
        )
    return texts, diffs, plan


def main(run: Run) -> None:
    """Run the search and print the lines, the controls, the gate and the best real decryptions."""
    texts, diffs, plan = setup(run=run)
    named, texts_ks = r95.streams(), text_streams(texts=run.texts)
    print(f"python {sys.version.split()[0]}; named {len(named)}, texts {len(texts_ks)}; segments {diffs}", flush=True)
    jobs = [(run, "named", n, texts) for n in named] if run.named else []
    jobs += [(run, "text", n, [t]) for n in texts_ks if len(texts_ks[n]) > SPLIT for t in texts]
    jobs += [(run, "text", n, texts) for n in texts_ks if len(texts_ks[n]) <= SPLIT]
    # GPU workers share one device, but the CPU rescorer takes most of the time, so most cores run one
    with ProcessPoolExecutor(max_workers=WORKERS_GPU if run.gpu else 12) as pool:
        cf = [pool.submit(_control, p) for p in plan]
        wf = [pool.submit(_work, job) for job in jobs]
        ctrl, rows = [f.result() for f in cf], [r for f in wf for r in f.result()]
    maxima = {i: np.array([max(r[3] for r in rows if r[1] == i and r[2] == j) for j in range(COPIES)]) for i in diffs}
    lines = r104.pooled_lines(maxima=maxima, diffs=diffs, q=1 - ALPHA / len(diffs))
    hits = 0
    for i in diffs:
        best = max((r for r in rows if r[1] == i and r[2] == -1), key=lambda r: r[3])
        hit = best[3] > lines[i]
        hits += hit
        print(
            f"   segment {i}: copy maxima {np.round(maxima[i], 3).tolist()}, line {lines[i]:.3f}; "
            f"real max {best[3]:.3f} ({best[0]} {best[4]}); hit {hit}"
        )
    top = max(lines.values())
    passed = sum(sc > top for sc, _ in ctrl)
    for sc, desc in ctrl:
        print(f"   {sc:.3f} {desc}; margin over the highest line {sc - top:.3f}")
    print(
        f"power gate: {passed} of {r95.CONTROLS} controls above the highest line {top:.3f}; test: {passed >= r95.GATE}"
    )
    print(f"{run.label}: searches {len(rows)}; real hits {hits} of {len(diffs)} segments")
    for r in sorted((r for r in rows if r[2] == -1), key=lambda r: r[3], reverse=True)[:6]:
        print(f"   {r[3]:.3f} {r[0]} | segment {r[1]} {r[4]}")
