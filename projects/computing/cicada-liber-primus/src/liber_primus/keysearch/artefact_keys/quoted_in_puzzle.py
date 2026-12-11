"""Roadmap #010: what 3301 itself quoted or used in 2012-14 and no earlier track ran, through round #008's families
under its committed rule. Texts: the Britannica slice, The Lady of Shalott, Europe a Prophecy, the rune poem. Lines:
the solved translation and every set-off stage line. Numbers, 2013 dataset streams past #006.4's window, new seeds.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.quoted_in_puzzle
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

C3 = k1.RAW / "cicada3301"
DATA = C3 / "assets" / "2013" / "cicados" / "DATA"
TRANSLATION = k1.RAW / "iddqd" / "liber-primus__translation" / "liber-primus__translation.txt"
STREAM_BYTES = 65_536
WHITESPACE = {
    "whitespace 2012": [0, 2, 3, 5, 7, 11, 13, 1, 1, 2, 11, 0, 7, 0, 5, 0, 3, 2],
    "whitespace 2013 hello": [5, 3, 2, 2, 3, 5],
    "whitespace 2014 message": [2, 3, 5, 7, 11, 13, 17, 23, 29, 31, 37],
    "whitespace 2015": [5, 3, 2, 5, 7],
}
PHRASES = (
    "GOOD WORK ULTIMATE TRUTH IS THE ULTIMATE ILLUSION",
    "TO BELIEVE TRUTH IS TO DESTROY POSSIBILITY",
    "LET THE TEXT GUIDE YOU",
    "BEWARE FALSE PATHS",
    "A LAW UNTO YOURSELF",
    "TO BELONG IS DEATH",
    "THE I IS THE VOICE OF THE CIRCUMFERENCE",
    "IN TWENTY-NINE VOLUMES KNOWLEDGE WAS ONCE CONTAINED",
)
_ORIGINAL_TEXTS = k1.raw_texts
_ORIGINAL_NUMBERS = k1.number_lists
_ORIGINAL_KEYWORDS = k1.keyword_lists


def _wikisource(name: str) -> str:
    return (k1.KT / f"{name}.txt").read_text(encoding="utf-8")


@cache
def raw_texts() -> dict[str, str]:
    """Return round #010's texts, plus Urizen for the controls."""
    eb = k1.gut("pg31447.txt")
    return {
        "Blake, Book of Urizen": _ORIGINAL_TEXTS()["Blake, Book of Urizen"],
        "Britannica 1911, Chitral to Cincinnati": eb[eb.index("CHITRAL") :],
        "Tennyson, The Lady of Shalott (1843)": _wikisource("shalott"),
        "Blake, Europe a Prophecy": _wikisource("europe_preludium") + "\n" + _wikisource("europe_prophecy"),
        "Anglo-Saxon rune poem (Dickins 1915)": _wikisource("runepoem"),
    }


def stage(year: int) -> str:
    """Return the text of the stage file for a year."""
    return (C3 / f"{year}.md").read_text(encoding="utf-8")


def set_off_lines() -> list[str]:
    """Return the indented, tabbed, bulleted and fenced lines of the 2012-2017 stage records."""
    out = []
    for y in range(2012, 2018):
        fenced = False
        for ln in stage(year=y).splitlines():
            if ln.strip().startswith("```"):
                fenced = not fenced
                continue
            if fenced or re.match(r"^(    |\t|\* )", ln):
                toks = re.findall(r"[A-Za-z]+", ln)
                if len(toks) >= 2 and max(len(t) for t in toks) <= 15:
                    out.append(ln)
    return out


def translation_lines() -> list[str]:
    """Return the lines of the solved translation."""
    return list(re.findall(r"^[\d.]+\t+(.+)$", TRANSLATION.read_text(encoding="utf-8"), re.M))


def keyword_lists() -> dict[str, list[int]]:
    """Return #008.3's words and lines from round #010's texts, plus the translation and stage lines."""
    out = _ORIGINAL_KEYWORDS()
    for ln in translation_lines() + set_off_lines():
        r = [x for w in words(ln) for x in w]
        if 3 <= len(r) <= 60:
            out.setdefault("|" + lp.latin(r).replace(" ", ""), r)
    return out


def book_codes(year: int) -> list[int]:
    """Return the book-code numbers quoted in a year stage file."""
    t = stage(year=year)
    return [int(x) for m in re.findall(r"^\s+(?:[\w.\[\]]+:)?(\d+(?::\d+)+)\s*$", t, re.M) for x in m.split(":")]


def offsets() -> list[tuple[int, int]]:
    """Return the dataset and offset pairs published in the 2013 stage file."""
    t = stage(year=2013)
    pairs = {(int(d), int(o)) for d, o in re.findall(r"\b(1[37]), offset (\d+)", t)}
    pairs |= {(17, int(o)) for o in re.findall(r"actually (\d+)", t)}
    pairs |= {(int(d), int(o)) for d, o in re.findall(r"Dataset:(\d+)\s+Offset:(\d+)", t)}
    return sorted(pairs)


def blob03() -> bytes:
    """Return the bytes of the third blob in the Liber Primus stage file."""
    t = (C3 / "liber_primus.md").read_text(encoding="utf-8").splitlines()
    end = next(i for i, ln in enumerate(t) if ln.strip() == "814fc7fe637fffd9")
    return bytes.fromhex("".join(ln.strip() for ln in t[end - 3 : end + 1]))


def number_lists() -> dict[str, list[int]]:
    """Return #008.5's keys plus round #010's numbers."""
    t13 = stage(year=2013)
    new = {
        "2014 column order": [2, 8, 9, 1, 12, 13, 11, 4, 5, 7, 3, 0, 6, 10],
        "2014 period-7 key": [int(d) for d in "1736254"],
        "2012 subreddit sequence": [10, 2, 14, 7, 19, 6, 18, 12, 7, 8, 17, 0, 19, 7, 14, 18, 14, 19, 13, 0, 1, 2, 0],
        "OpenPuff password digits": [int(d) for d in "33011033"],
        "DIVINITY interrupter indices": [48, 74, 84, 132, 159, 160, 250, 421, 443, 465, 514],
        "FIRFUMFERENFE interrupter indices": [49, 56],
        "2013 access codes": [int(x) for x in re.findall(r"\b[A-Z]{2}: (\d{4})\b", t13)],
        "2013 dataset offsets": [o for _, o in offsets()],
        **WHITESPACE,
        **{f"{y} book codes": book_codes(year=y) for y in (2012, 2013, 2014)},
    }
    blobs = {"LP blob 03": blob03()}
    blobs |= {
        f"2013 XOR data {i + 1}": bytes.fromhex(h)
        for i, h in enumerate(re.findall(r"(?<![-\w])[0-9a-f]{44,48}(?!\w)", t13))
    }
    for name, b in blobs.items():
        new[f"{name} mod"] = list(b)
        new[f"{name} reject"] = [x for x in b if x < 232]
    control = {"KNOW THIS squares summed": _ORIGINAL_NUMBERS()["KNOW THIS squares summed"]}  # the #008.5 control's key
    return control | {k: [x % lp.N for x in v] for k, v in new.items() if v}


def byte_streams() -> dict[str, np.ndarray]:
    """Return the key streams read from the 2013 datasets at their published offsets."""
    out = {}
    for d, o in offsets():
        b = np.frombuffer((DATA / f"560.{d}").read_bytes()[o : o + STREAM_BYTES], dtype=np.uint8).astype(np.int64)
        if len(b) < k1.GEN_LEN:
            continue  # the local 560.13 is 134 bytes, so its published offsets lie past its end
        out[f"560.{d} @ {o} mod"] = b % lp.N
        out[f"560.{d} @ {o} reject"] = b[b < 232] % lp.N
    return out


def seeds() -> list[int | bytes]:
    """Return round #010's new seeds: numbers, then phrases in #008.6's three spellings."""
    t13 = stage(year=2013)
    tests = re.findall(r"^\* (.+)$", k1._between(t13, a="* There is no truth", b="* All things are true\n"), re.M)
    ints = {33011033, 1736254, *[int(x) for x in re.findall(r"\b[A-Z]{2}: (\d{4})\b", t13)], *[o for _, o in offsets()]}
    out: set[bytes] = set()
    for p in {*PHRASES, *(s.upper() for s in tests), "ALL THINGS ARE TRUE"}:
        out |= {p.encode(), p.lower().encode(), p.replace(" ", "").encode()}
    return [*sorted(ints), *sorted(out)]


def all_streams() -> dict[str, np.ndarray]:
    """Return the text, byte, number-list and seeded key streams to search."""
    out = k1.text_streams() | byte_streams()
    out |= {f"K5 {n}": np.resize(np.array(v), k1.GEN_LEN) for n, v in number_lists().items() if v}
    for s in seeds():
        for name, k in k1._gen_keys(seed=s):
            out[f"K6 {s if isinstance(s, int) else s[:40]!r} {name}"] = np.asarray(k)[: k1.GEN_LEN]
    return out


k1.raw_texts = raw_texts
k1.number_lists = number_lists  # ty: ignore[invalid-assignment]  — deliberate override
k1.keyword_lists = keyword_lists  # ty: ignore[invalid-assignment]  — deliberate override
k1.all_streams = all_streams  # ty: ignore[invalid-assignment]  — deliberate override


def main() -> None:
    """Print the text and offset inventory, then search every quoted line, number and seed."""
    model = d2.MODEL
    print(f"python {sys.version.split()[0]}; segments {len(d2.CIPHERS)} (200-rune heads); hit at ≥ {k1.HIT}")
    for name, ws in k1.texts().items():
        print(f"   text {name}: {sum(len(w) for w in ws)} runes, {len(ws)} words")
    print(f"   offsets {offsets()}; blob 03 {len(blob03())} bytes")
    ctrl = k1.controls()
    print(f"controls: {ctrl}")
    k1.k1(model=model)
    ts = k1.text_streams() | byte_streams()
    k1.ioc_column(streams=ts)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_stream, ts.items(), chunksize=2) for r in rs]
        k1.report(label="M K2 texts and 2013 dataset streams as keystreams", rows=rows, ctrl=ctrl["K2"])
        nl = number_lists()
        rows = [r for rs in pool.map(k1._work_cyclic, nl.items()) for r in rs]
        k1.report(label=f"M K5 numbers as repeating keys ({len(nl)})", rows=rows, ctrl=ctrl["K5"])
        sd = seeds()
        rows = [r for rs in pool.map(k1._work_seed, sd, chunksize=2) for r in rs]
        k1.report(label=f"M K6 new seeds ({len(sd)}) through D2/E2/E2b/E3", rows=rows, ctrl=ctrl["K6"])
        kw = keyword_lists()
        rows = [r for rs in pool.map(k1._work_cyclic, kw.items(), chunksize=64) for r in rs]
        k1.report(label=f"M K3 words and lines as repeating keys ({len(kw)})", rows=rows, ctrl=ctrl["K3"])


if __name__ == "__main__":
    main()
