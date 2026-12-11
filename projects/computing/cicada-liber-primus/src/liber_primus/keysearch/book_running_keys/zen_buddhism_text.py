"""Roadmap #075.1 and #075.3: the 1959 Peter Pauper Zen Buddhism as #008.2 keystreams (heads and #072.1's windows) and
#074.2 book codes, and 3301's book-of-the-law.com Liber AL edition compared with ours, rerun only if its letters
differ.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.zen_buddhism_text
"""

import difflib
import html
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_codes_and_word_keys import word_sum_book_codes as r74
from liber_primus.keysearch.book_running_keys import mid_window_streams as r72
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

ZEN = k1.KT / "zen_buddhism.txt"
FETCHED = k1.KT / "bookofthelaw.html"
OURS = k1.KT / "wb_engccxx.htm"
CHAPTERS = ("I", "II", "III")
PUBLISHED = "https:--www.dropbox.com-s-r7sgeb5dtmzj14s-3301"


def zen() -> str:
    """Return the book's text with page-number lines dropped and line-end hyphens joined."""
    t = re.sub(r"(?m)^\s*\d+\s*$", "", ZEN.read_text(encoding="utf-8"))
    return re.sub(r"(?<=[a-z])-[ \t]*\n\s*(?=[a-z])", "", t)


def koan_share(text: str) -> float:
    """Return the share of the 2013 KOAN's runes found in order around the book's hermit passage."""
    kr = [r for w in words(text=k1._koan()) for r in w]
    i = text.index("hermit")
    tr = [r for w in words(text=text[i - 200 : i + 800]) for r in w]
    sm = difflib.SequenceMatcher(None, kr, tr, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(kr)


def _clean(s: str) -> str:
    s = re.sub(r"(?is)<SUP>.*?</SUP>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def fetched_verses() -> dict[tuple[str, int], str]:
    """Return book-of-the-law.com's verses: from each 'AL c.v:' to its comment header or the next verse."""
    t = FETCHED.read_text(encoding="latin-1")
    out = {}
    for m in re.finditer(r"<B>AL (I{1,3})\.(\d+):", t):
        ends = [j for j in (t.find(x, m.end()) for x in ("THE OLD COMMENT", "THE NEW COMMENT", "<B>AL ")) if j > 0]
        out[(m[1], int(m[2]))] = _clean(t[m.end() : min(ends)]).strip('"')
    return out


def our_verses() -> dict[tuple[str, int], str]:
    """Return wb_engccxx.htm's verses; an unnumbered paragraph continues the verse before it."""
    t = OURS.read_text(encoding="latin-1")
    t = t[: t.index("<h3>THE COMMENT")]
    out = {}
    for ch, part in zip(CHAPTERS, re.split(r'<h3 class="heading">Chapter I+</h3>', t)[1:], strict=True):
        key = None
        for para in part.split("<p>")[1:]:
            s = _clean(para)
            m = re.match(r"(\d+)\.\s*(.*)", s, re.S)
            if m:
                key = (ch, int(m[1]))
                out[key] = m[2]
            elif s and key:
                out[key] += " " + s
    return out


def letters(s: str) -> str:
    """Return the upper-case letters of a string with everything else removed."""
    return re.sub(r"[^A-Z]", "", s.upper())


def decode(verses: dict[tuple[str, int], str]) -> str:
    """Decode the 2013 book code: chapter:verse:character, spaces not counted; bare digits stand for themselves."""
    t = (k1.RAW / "cicada3301" / "2013.md").read_text(encoding="utf-8")
    block = k1._between(t, a="Here is a book code", b="Good luck")
    out = []
    for tok in re.findall(r"(?m)^\s*(I{1,3}:\d+:\d+|\d)\s*$", block):
        if ":" not in tok:
            out.append(tok)
            continue
        ch, v, n = tok.split(":")
        s = re.sub(r"\s", "", verses.get((ch, int(v)), ""))
        out.append(s[int(n) - 1] if int(n) <= len(s) else "?")
    return "".join(out)


def edition() -> bool:
    """Compare the two editions; return whether any verse's letters differ."""
    ours, theirs = our_verses(), fetched_verses()
    print(f"#075.3 verses: ours {len(ours)}, book-of-the-law.com {len(theirs)}")
    shared = sorted(set(ours) & set(theirs))
    diff = [k for k in shared if letters(ours[k]) != letters(theirs[k])]
    print(f"   shared {len(shared)}; letters differ in {len(diff)}; only ours {sorted(set(ours) - set(theirs))}")
    print(f"   only book-of-the-law.com {sorted(set(theirs) - set(ours))}")
    for k in diff[:8]:
        a, b = letters(ours[k]), letters(theirs[k])
        ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != "equal"]
        print(f"   {k[0]}.{k[1]}: {[(o[0], a[o[1] : o[2]], b[o[3] : o[4]]) for o in ops[:4]]}")
    for name, vs in (("ours", ours), ("book-of-the-law.com", theirs)):
        d = decode(vs)
        agree = sum(x.lower() == y.lower() for x, y in zip(d, PUBLISHED, strict=False))
        print(f"   2013 code under {name}: {d!r}; agrees with the published decode on {agree} of {len(PUBLISHED)}")
    return bool(diff)


def _work(item: tuple[str, np.ndarray]) -> list[tuple]:
    return k1._work_stream(item) + r72._work(item)


def streams(name: str, ws: list[list[int]], ctrl: float) -> None:
    """Search a text forwards and reversed as keystreams on the heads and windows."""
    items = {}
    for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
        for t, k in k1.transforms(ws=w).items():
            items[f"{name}{direction} :: {t}"] = k.astype(np.int64)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, items.items()) for r in rs]
    k1.report(label=f"#075 {name}: #008.2 streams on heads and mid windows", rows=rows, ctrl=ctrl)


def book_codes(name: str, *, ws: list[list[int]], rng) -> None:
    """Test a text as a word-level and letter-level book code against shuffles."""
    segs = lp.segments()
    sums = {i: np.array([t3.gsum(w) for w in segs[i][0]]) for i in lp.UNSOLVED if sum(map(len, segs[i][0])) >= 200}
    flat = np.array([r for w in ws for r in w])
    for level in ("word", "letter"):
        rows = []
        for i, s in sums.items():
            for way, v in r74.ways(s=s, n=len(ws) if level == "word" else len(flat)).items():
                if len(v) < 3:
                    continue
                if level == "word":
                    real, null = r72.cell(idx=v, words=ws, rng=rng)
                else:
                    real, null = r74.letter_cell(idx=v, flat=flat, rng=rng)
                rows.append((real, null, i, way, len(v)))
        hits = [r for r in rows if r[0] >= k1.HIT and r[0] > r[1]]
        top = max(rows)
        print(
            f"#075 {name} {level} book code: cells {len(rows)}; real max {top[0]:.3f}; "
            f"beat every shuffle {sum(r[0] > r[1] for r in rows)}; hits {len(hits)}"
        )
        for r in sorted(rows, reverse=True)[:3]:
            print(f"   {r[0]:.3f} (shuffle max {r[1]:.3f}) segment {r[2]}, {r[3]}, items {r[4]}")
    sys.stdout.flush()


def main() -> None:
    """Run the Zen Buddhism searches and, if its letters differ, the Liber AL edition."""
    rng = np.random.default_rng(3301)
    zt = zen()
    print(f"python {sys.version.split()[0]}; shuffles {r72.SHUFFLES}; KOAN rune share {koan_share(text=zt):.3f}")
    run = {"Zen Buddhism (Peter Pauper 1959)": [w for w in words(text=zt) if w]}
    if edition():
        text = " ".join(v for _, v in sorted(fetched_verses().items()))
        run["Liber AL (book-of-the-law.com)"] = [w for w in words(text=text) if w]
    r74.controls(ts={r74.CONTROL: r74.texts()[r74.CONTROL]}, rng=rng)
    ctrl = k1.controls()["K2"]
    for name, ws in run.items():
        print(f"text {name}: {sum(map(len, ws))} runes, {len(ws)} words")
        streams(name=name, ws=ws, ctrl=ctrl)
        book_codes(name=name, ws=ws, rng=rng)


if __name__ == "__main__":
    main()
