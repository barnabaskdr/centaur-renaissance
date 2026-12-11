"""Roadmap #008: outside key-source leads from community discussion and web research, under the roadmap's prior rule.
Leads: #008.1 cribs, .2 texts as keystreams, .3 repeating keys, .4 deterministic schemes, .5 the book's numbers, .6
new seeds, .7 the mixed-alphabet bound, decrypted with b_skipdec's beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.shared_engines.outside_key_sources
"""

import html
import re
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import body, english, words
from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.core.cipher_family_search import known_plain
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.hash_and_cipher_keys import era_stream_ciphers as e3
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.prng_era_generators import ubuntu_libc_generators as e2b
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines.book_number_keys import B60, base60_pages, hex2014
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

RAW = lp.RAW
KT = RAW / "keytexts"
HEAD = 200
HIT = -4.50
PRE = 30
KW_TOP = 2
GEN_LEN = 2000
PRIMES = np.array(lp.primes(lp.N))
DWH = bytes.fromhex(
    "36367763ab73783c7af284446c59466b4cd653239a311cb7116d4618dee09a8425893dc7500b464fdaf1672d7bef5e891c6e227"
    "4568926a49fb4f45132c2a8b4"
)
PRIMERS = ("DIVINITY", "CIRCUMFERENCE", "FIRFUMFERENFE", "INSTAR", "TRUTH", "KOAN", "WELCOME", "INTUS", "KNOWTHIS")
PHRASES = (
    "LIBER PRIMUS IS THE WAY",
    "THE WAY OF WHAT IS TO COME",
    "LET ANOTHER CONTINUE THIS",
    "THE ENLIGHTENED MAN",
    "A KABBALAH",
    "A POSTLUDE",
    "QUAERENDO INVENIETIS",
    "FOR EVERYTHING THAT LIVES IS HOLY",
    "SEEK AND YOU WILL BE FOUND",
    "THE PATH LIES EMPTY",
)
NUMBERS = {
    "3301 509 503": [3301, 509, 503],
    "563 569 1136": [563, 569, 1136],
    "parable digits": [int(d) for d in "1595277641"],
    "parable line sums": [1259, 1031, 1229],
    "2016-17 message sums": [3001, 2819, 2579, 2131],
}
SEED_INTS = sorted({x for v in NUMBERS.values() for x in v} | {1595277641, 3301509503, 9133, 742, 491, 619})


def _strip_html(t: str) -> str:
    t = re.sub(r"(?is)<(script|style).*?</\1>", " ", t)
    return html.unescape(re.sub(r"<[^>]+>", " ", t))


def _between(t: str, *, a: str, b: str, nth: int = 1) -> str:
    i = -1
    for _ in range(nth):
        i = t.index(a, i + 1)
    return t[i : t.index(b, i + len(a))]


def _koan() -> str:
    t = (RAW / "cicada3301" / "2013.md").read_text(encoding="utf-8")
    return " ".join(re.findall(r"S: (.*?)<CRLF>", _between(t, a="C: KOAN", b="g. DH"))[1:])


def gut(name: str) -> str:
    """Return a Gutenberg body without its START line."""
    return body(name).split("\n", 1)[1]


@cache
def raw_texts() -> dict[str, str]:
    """Return each round #008 text as plain text."""
    urizen = (KT / "urizen.txt").read_text(encoding="utf-8")
    urizen = re.sub(r"\{\{[^{}]*\}\}|\[\[File:[^\]]*\]\]|\[Plate[^\]]*\]|<[^>]+>|\[\[|\]\]", " ", urizen)
    aug = (KT / "auguries.txt").read_text(encoding="utf-8")
    red = (KT / "redbook_cipher_key.txt").read_text(encoding="utf-8")
    return {
        "Blake, Marriage of Heaven and Hell + Song of Liberty": gut("pg45315.txt"),
        "Blake, Songs of Innocence and of Experience": gut("pg1934.txt"),
        "Blake, Poems (Gutenberg 574)": gut("pg574.txt"),
        "Blake, Book of Urizen": urizen,
        "Blake, Auguries of Innocence": aug[aug.index("To see a World") :],
        "Crowley, Liber AL": _strip_html((KT / "wb_engccxx.htm").read_text(encoding="latin-1")),
        "Mumonkan (Senzaki and Reps)": _strip_html((KT / "wb_mumonkan.htm").read_text(encoding="latin-1")),
        "Emerson, Self-Reliance": _between(gut("pg2944.txt"), a="SELF-RELIANCE", b="COMPENSATION", nth=2),
        "Guest, Mabinogion": gut("pg5160.txt"),
        "Matthew (KJV)": _between(
            gut("pg10.txt"), a="The Gospel According to Saint Matthew", b="The Gospel According", nth=2
        ),
        "Yeats, Poems (Gutenberg 38877)": gut("pg38877.txt"),
        "Jung, Red Book draft (csrkd)": red,
        "2013 KOAN": _koan(),
    }


@cache
def texts() -> dict[str, list[list[int]]]:
    """Return each round #008 text as rune words, with the solved Liber Primus plaintext."""
    out = {k: [w for w in words(v) if w] for k, v in raw_texts().items()}
    out["solved Liber Primus"] = [w for ws in lp.plain_segments() for w in ws]
    return out


def transforms(ws: list[list[int]]) -> dict[str, np.ndarray]:
    """Return #008.2's seven key streams of one word list."""
    flat = np.array([r for w in ws for r in w])
    return {
        "rune": flat,
        "prime": PRIMES[flat] % lp.N,
        "phi(prime)": (PRIMES[flat] - 1) % lp.N,
        "word GP sum": np.array([PRIMES[w].sum() % lp.N for w in ws]),
        "word length": np.array([len(w) % lp.N for w in ws]),
        "running sum": np.cumsum(flat) % lp.N,
        "step": np.diff(flat) % lp.N,
    }


@cache
def text_streams() -> dict[str, np.ndarray]:
    """Return every #008.2 stream, forwards and reversed."""
    out = {}
    for name, ws in texts().items():
        for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
            for t, k in transforms(ws=w).items():
                out[f"{name}{direction} :: {t}"] = k.astype(np.int64)
    return out


def number_lists() -> dict[str, list[int]]:
    """Return #008.5's repeating keys."""
    md = lp.SCREAM.read_text(encoding="utf-8")
    sq = [
        [int(x) for x in re.findall(r"\d+", blk)][:25]
        for blk in (
            _between(md, a="Numbers:", b="ᚠᚩᛚᛚᚩᚹ"),
            _between(md, a="KNOW THIS:\n    434", b="Outguess"),
        )
    ]
    out = {k: [x % lp.N for x in v] for k, v in NUMBERS.items()}
    out["KNOW THIS square 1"] = [x % lp.N for x in sq[0]]
    out["KNOW THIS square 2"] = [x % lp.N for x in sq[1]]
    out["KNOW THIS squares summed"] = [(a + b) % lp.N for a, b in zip(sq[0], sq[1], strict=True)]
    variants = {"page 56 hash": DWH, "page 56 hash + 2014 hex strings": DWH + b"".join(hex2014())}
    for i, h in enumerate(hex2014()):
        variants[f"page 56 hash xor 2014 hex string {i + 1}"] = bytes(a ^ b for a, b in zip(DWH, h, strict=False))
    for name, b in variants.items():
        out[f"{name} mod"] = [x % lp.N for x in b]
        out[f"{name} reject"] = [x % lp.N for x in b if x < 232]
    return out


def keyword_lists() -> dict[str, list[int]]:
    """Return #008.3's words (3+ runes) and lines (60 runes or fewer) from the texts and the 2015-2017 messages."""
    out: dict[str, list[int]] = {}
    lines: list[str] = []
    for ws in texts().values():
        for w in ws:
            if len(w) >= 3:
                out.setdefault(lp.latin(w).replace(" ", ""), w)
    lines += [ln for t in raw_texts().values() for ln in t.splitlines()]
    for y in ("2015", "2016", "2017"):
        t = (RAW / "cicada3301" / f"{y}.md").read_text(encoding="utf-8")
        lines += re.findall(r"^    (.+)$", t, re.M)
    for ln in lines:
        r = [x for w in words(ln) for x in w]
        if 3 <= len(r) <= 60:
            out.setdefault("|" + lp.latin(r).replace(" ", ""), r)
    return out


def encipher(plain: list[int], *, k: np.ndarray, off: int, rate: float = 0.81) -> list[int]:
    """Encipher c = p + k under the skip rule, skipping a would-be doublet's key at the given rate."""
    out, j = [], off
    for pr in plain:
        c = (pr + int(k[j % len(k)])) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < rate:
            c = (pr + int(k[j % len(k)])) % lp.N
            j += 1
        out.append(c)
    return out


def cyclic_search(c: list[int], *, k: list[int], model: lp.NGram) -> tuple[float, str]:
    """Return the best beam score of a repeating key over its prefilter's top offsets and both signs."""
    kk = np.array(k)
    idx = (np.arange(len(kk))[:, None] + np.arange(PRE)[None, :]) % len(kk)
    best = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * kk[idx]) % lp.N)
        for off in np.argsort(-pre)[:KW_TOP]:
            sc, p = decrypt(c, k=k, off=int(off), sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def _work_stream(item: tuple[str, np.ndarray]) -> list[tuple]:
    name, k = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c=c, k=k, model=d2.MODEL)
        null, _ = e4.search(c=cn, k=k, model=d2.MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def _work_cyclic(item: tuple[str, list[int]]) -> list[tuple]:
    name, k = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = cyclic_search(c=c, k=k, model=d2.MODEL)
        null, _ = cyclic_search(c=cn, k=k, model=d2.MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def _gen_keys(seed: int | bytes):
    sb = seed if isinstance(seed, bytes) else str(seed).encode()
    for name, k in d2.keys(sb):
        yield f"D2 {name}", k
    for name, k in e3.keys(sb):
        yield f"E3 {name}", k
    if isinstance(seed, int):
        for name, k in e2.keys(seed=seed):
            yield f"E2 {name}", k
    for name, k in e2b.keys(seed=seed):
        yield f"E2b {name}", k


def _work_seed(seed: int | bytes) -> list[tuple]:
    rows = []
    for name, k in _gen_keys(seed=seed):
        for i, c, cn in d2.CIPHERS:
            sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
            scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
            rows.append((sc, scn, f"{seed if isinstance(seed, int) else seed[:40]!r} {name}", i, desc))
    return rows


def seeds() -> list[int | bytes]:
    """Return #008.6's new seeds: numbers, then phrases in three spellings."""
    ph = {*PHRASES, *(ln.upper() for ln in _koan().split(". ")), DWH.hex()}
    out: set[bytes] = set()
    for p in ph:
        out |= {p.encode(), p.lower().encode(), p.replace(" ", "").encode()}
    return [*SEED_INTS, *sorted(out)]


def report(label: str, *, rows: list[tuple], ctrl: float) -> None:
    """Print one family's result under the shared D rule."""
    real = np.array([r[0] for r in rows])
    null = np.array([r[1] for r in rows])
    print(
        f"{label}: searches {len(rows)}; control {ctrl:.3f} (reaches line {ctrl >= HIT}); real max {real.max():.3f}, "
        f"null max {null.max():.3f}; real hits {int((real >= HIT).sum())}, null hits {int((null >= HIT).sum())}; "
        f"trials clause {real.max() > null.max()}"
    )
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")
    sys.stdout.flush()


def _locate(seg_words: list[list[int]], *, pattern: list[str]) -> int:
    pos = 0
    for n in range(len(seg_words) - len(pattern) + 1):
        if all(lp.latin(seg_words[n + m]).replace(" ", "") == pattern[m] for m in range(len(pattern))):
            return pos
        pos += len(seg_words[n])
    raise ValueError(pattern)


def cribs() -> list[tuple[str, int, int, list[int]]]:
    """Return (crib, segment, position, plaintext runes) for #008.1's two speech tags by page 40's quotation marks."""
    md = lp.SCREAM.read_text(encoding="utf-8")
    page = _between(md, a="## 57.jpg - 40.jpg", b="## 58.jpg")
    marks = [(ln, m) for ln in map(str.strip, page.splitlines()) for m in re.finditer('"', ln)]
    before = [re.split('[•"]', ln[: m.start()])[-3:-1] for ln, m in marks[0::2]]  # marks alternate open, close
    after = [re.split('[•"]', ln[m.end() :])[1:3] for ln, m in marks[1::2]]
    segs = lp.segments()
    out = []
    for crib, tags in (("HE SAID", before), ("HE ANSWERED", after)):
        need = [len(w) for w in words(crib)]
        for tag in (t for t in tags if [len(w) for w in t] == need):
            pat = [lp.latin([lp.IDX[ch] for ch in w]).replace(" ", "") for w in tag]
            for i in lp.UNSOLVED:
                try:
                    pos = _locate(seg_words=segs[i][0], pattern=pat)
                except ValueError:
                    continue
                out.append((crib, i, pos, [r for w in words(crib) for r in w]))
    return out


def lookup(frag: np.ndarray, *, k: np.ndarray) -> list[int]:
    """Return key offsets where frag appears in k, exactly or with one interior key element skipped."""
    n = len(frag)
    if len(k) < n + 1:
        return []
    w = np.lib.stride_tricks.sliding_window_view(k, n + 1)
    hits = set(np.flatnonzero((w[:, :n] == frag).all(axis=1)).tolist())
    for t in range(1, n):
        ok = (w[:, :t] == frag[:t]).all(axis=1) & (w[:, t + 1 :] == frag[t:]).all(axis=1)
        hits |= set(np.flatnonzero(ok).tolist())
    return sorted(hits)


def all_streams() -> dict[str, np.ndarray]:
    """Return #008.1's streams: #008.2 texts, #006.4 artefacts, #008.5 numbers tiled, #008.6 generators' first draws."""
    out = dict(text_streams())
    out |= {f"E4 {n}": k for n, k in e4.streams().items()}
    out |= {f"K5 {n}": np.resize(np.array(v), GEN_LEN) for n, v in number_lists().items()}
    for s in seeds() + e2.seeds():
        for name, k in _gen_keys(seed=s):
            out[f"K6 {s if isinstance(s, int) else s[:40]!r} {name}"] = np.array(k[:GEN_LEN])
    return out


def k1(model: lp.NGram) -> None:
    """Look up each crib's key fragment in every stream, after a planted control."""
    segs = lp.segments()
    streams = all_streams()
    total = sum(len(k) for k in streams.values())
    print(f"K1: streams {len(streams)}, key positions {total}")
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    key = text_streams()["Blake, Book of Urizen :: phi(prime)"]
    ctrl_c = encipher(plain=plain[3], k=key, off=1234)
    frag = (np.array(ctrl_c[50:60]) - np.array(plain[3][50:60])) % lp.N
    print(
        f"   control: segment 4 under Urizen phi(prime) at 1234, 10-rune crib at 50 → offsets {lookup(frag, k=key)[:5]}"
    )
    for crib, i, pos, p in cribs():
        c = [r for w in segs[i][0] for r in w]
        n = len(p)
        expect = 2 * total * n * float(lp.N) ** -n
        print(
            f"   {crib} at segment {i} rune {pos} ({lp.latin(c[pos : pos + n])}); expected false matches {expect:.3g}"
        )
        for sign in (1, -1):
            frag = (sign * (np.array(c[pos : pos + n]) - np.array(p))) % lp.N
            print(f"      sign {sign:+d} key fragment {frag.tolist()}")
            for name, k in streams.items():
                for off in lookup(frag, k=k):
                    sc, dec = decrypt(c[pos : pos + HEAD], k=list(k), off=off, sign=sign, model=model)
                    print(f"      match {name} offset {off}: next {HEAD} runes {sc:.3f} :: {lp.latin(dec[:30])}")
    sys.stdout.flush()


def autokey(c: list[int], *, primer: list[int], sign: int) -> list[int]:
    """Decrypt c = p + sign*k with k the primer, then the plaintext itself."""
    k, out = list(primer), []
    for ci in c:
        p = (ci - sign * k[len(out)]) % lp.N
        out.append(p)
        k.append(p)
    return out


def pointer(c: list[int], *, g: np.ndarray, source: np.ndarray) -> list[int]:
    """Pick each plaintext rune from source at the running sum of g over the ciphertext runes."""
    return [int(x) for x in source[np.cumsum(g[np.array(c)]) % len(source)]]


def k4(model: lp.NGram) -> None:
    """Score #008.4's deterministic schemes on each segment head against the same schemes on permuted ciphertext."""
    segs = lp.segments()
    p56 = known_plain(segs, i=16)
    c56 = [r for w in segs[16][0] for r in w]
    primers = {"page 56 plaintext": p56, "page 56 Atbash": [28 - r for r in p56], "page 56 ciphertext": c56}
    primers |= {w: [r for x in words(w) for r in x] for w in PRIMERS}
    source = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    schemes: dict[str, Callable[[list[int]], list[int]]] = {
        f"autokey {n} {s:+d}": (lambda c, pr=pr, s=s: autokey(c, primer=pr, sign=s))
        for n, pr in primers.items()
        for s in (1, -1)
    }
    schemes["pointer prime"] = lambda c: pointer(c, g=PRIMES, source=source)
    schemes["pointer phi"] = lambda c: pointer(c, g=PRIMES - 1, source=source)
    rows = []
    for name, f in schemes.items():
        for i, c, cn in d2.CIPHERS:
            rows.append((model.score(f(c)), model.score(f(cn)), name, i, lp.latin(f(c)[:30])))
    real = np.array([r[0] for r in rows])
    null = np.array([r[1] for r in rows])
    print(
        f"K4: schemes {len(schemes)} × segments {len(d2.CIPHERS)}; real max {real.max():.3f}, null max "
        f"{null.max():.3f}; hits (≥ {HIT} and above every null) {int(((real >= HIT) & (real > null.max())).sum())}"
    )
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} :: {r[4]}")
    print(f"   solved English reference score {model.score(source[:HEAD]):.3f}")
    coords(model=model)


def coords(model: lp.NGram) -> None:
    """Decode pages 49-51 as (page, word) coordinates into the first four pages' plaintext words."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    pages = text[text.index("\n\n", text.index("Page")) :].split("%")
    seg0 = lp.plain_segments()[0]
    sizes = [len([w for w in re.split(r"[-.&§$,/]+", p) if any(ch in lp.IDX for ch in w)]) for p in pages[:4]]
    starts = np.r_[0, np.cumsum(sizes)]
    b60 = base60_pages()
    pairs = [(v // 60, v % 60) for p in ("49", "50", "51") for v in b60[p]]
    got = [seg0[starts[a] + b] for a, b in pairs if a < 4 and b < sizes[a] and starts[a] + b < len(seg0)]
    flat = [r for w in got for r in w]
    rng = np.random.default_rng(49)
    null = []
    for _ in range(200):
        sh = [
            (int(a), int(b)) for a, b in zip(rng.permutation([a for a, _ in pairs]), [b for _, b in pairs], strict=True)
        ]
        g2 = [seg0[starts[a] + b] for a, b in sh if a < 4 and b < sizes[a] and starts[a] + b < len(seg0)]
        null.append(model.score([r for w in g2 for r in w]))
    sc = model.score(flat)
    print(
        f"K4 coordinates: page sizes {sizes}; {len(pairs)} pairs, {len(got)} land on a word; score {sc:.3f}, "
        f"page-shuffled max {max(null):.3f} (hit {sc >= HIT and sc > max(null)})"
    )
    print(f"   {' '.join(lp.latin(w).replace(' ', '') for w in got[:40])}")
    print(f"   base-60 digits seen: {''.join(sorted({B60[a] for a, _ in pairs}))}")


def k7() -> None:
    """Anneal a mixed alphabet to minimise the rarest step of π(p) on the solved English and Pride and Prejudice."""
    rng = np.random.default_rng(7)
    sets = {
        "solved English": [r for ws in lp.plain_segments() for w in ws for r in w],
        "Pride and Prejudice": [r for w in english() for r in w][:200_000],
    }
    big = {}
    for name, s in sets.items():
        b = np.zeros((lp.N, lp.N))
        np.add.at(b, (np.array(s[:-1]), np.array(s[1:])), 1)
        big[name] = b / b.sum()

    def rare(pi: np.ndarray, b: np.ndarray) -> float:
        d = (pi[None, :] - pi[:, None]) % lp.N
        return float(np.bincount(d.ravel(), weights=b.ravel(), minlength=lp.N).min())

    def both(pi: np.ndarray) -> float:
        return max(rare(pi, b) for b in big.values())

    best_pi, best = np.arange(lp.N), 1.0
    for _ in range(20):
        pi = rng.permutation(lp.N)
        cur, temp = both(pi), 0.002
        for _ in range(6000):
            a, b = rng.choice(lp.N, 2, replace=False)
            q = pi.copy()
            q[[a, b]] = q[[b, a]]
            v = both(q)
            if v < cur or rng.random() < np.exp((cur - v) / temp):
                pi, cur = q, v
            temp *= 0.999
        if cur < best:
            best_pi, best = pi, cur
    shares = {n: rare(best_pi, b) for n, b in big.items()}
    print(
        f"K7: annealed π, 20 restarts × 6000 swaps: rarest step {shares} (needs both < 0.0066 to reopen); "
        f"reopens {all(v < 0.0066 for v in shares.values())}; π {best_pi.tolist()}"
    )


def ioc_column(streams: dict[str, np.ndarray]) -> None:
    """Print each #008.2 stream's simulated ciphertext IoC on the solved English under the skip rule."""
    plain = [r for ws in lp.plain_segments() for w in ws for r in w]
    rows = []
    for name, k in streams.items():
        if len(k) > len(plain) + 200:
            rows.append((lp.ioc(encipher(plain=plain, k=k, off=0)), name))
    print(f"K2 simulated IoC × 29 under the skip rule on {len(plain)} solved runes (unsolved pages 0.9999):")
    for v, n in sorted(rows, reverse=True)[:8]:
        print(f"   {v:.3f} {n}")
    print(f"   ... lowest {min(rows)[0]:.3f}; streams above 1.03: {sum(v > 1.03 for v, _ in rows)} of {len(rows)}")


def controls() -> dict[str, float]:
    """Plant segment 4 under one key of each family and return the search score each reaches."""
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    m = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    p = plain[3][:HEAD]
    k2 = text_streams()["Blake, Book of Urizen :: phi(prime)"]
    kw = keyword_lists()["ENERGY"]
    k5 = number_lists()["KNOW THIS squares summed"]
    k6 = dict(d2.keys(b"LIBER PRIMUS IS THE WAY"))["sha256 chain reject"]
    return {
        "K2": e4.search(c=encipher(plain=p, k=k2, off=4000), k=k2, model=m)[0],
        "K3": cyclic_search(c=encipher(plain=p, k=np.array(kw), off=2), k=kw, model=m)[0],
        "K5": cyclic_search(c=encipher(plain=p, k=np.array(k5), off=7), k=k5, model=m)[0],
        "K6": d2.best_over(encipher(plain=p, k=np.array(k6), off=5), k=k6, model=m)[0],
    }


def main() -> None:
    """Run the controls and every #008 key-source family, then report each family's hits."""
    model = d2.MODEL
    ts = text_streams()
    print(f"python {sys.version.split()[0]}; segments {len(d2.CIPHERS)} (200-rune heads); hit at ≥ {HIT}")
    for name, ws in texts().items():
        print(f"   text {name}: {sum(len(w) for w in ws)} runes, {len(ws)} words")
    ctrl = controls()
    print(f"controls: {ctrl}")
    k7()
    k4(model=model)
    k1(model=model)
    ioc_column(streams=ts)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work_stream, ts.items(), chunksize=2) for r in rs]
        report(label="K2 texts as keystreams", rows=rows, ctrl=ctrl["K2"])
        nl = number_lists()
        rows = [r for rs in pool.map(_work_cyclic, nl.items()) for r in rs]
        report(label="K5 numbers as repeating keys", rows=rows, ctrl=ctrl["K5"])
        sd = seeds()
        rows = [r for rs in pool.map(_work_seed, sd, chunksize=2) for r in rs]
        report(label=f"K6 new seeds ({len(sd)}) through D2/E2/E2b/E3", rows=rows, ctrl=ctrl["K6"])
        kw = keyword_lists()
        rows = [r for rs in pool.map(_work_cyclic, kw.items(), chunksize=64) for r in rs]
        report(label=f"K3 words and lines as repeating keys ({len(kw)})", rows=rows, ctrl=ctrl["K3"])


if __name__ == "__main__":
    main()
