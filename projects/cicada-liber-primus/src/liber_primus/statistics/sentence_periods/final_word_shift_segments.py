"""Roadmap #059: the period-final word shift per unsolved segment with leave-one-out, in 3301's clearsigned messages,
and the marks beside LP2's quotation marks.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.final_word_shift_segments
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.forensics.image_files import signature_times as p3
from liber_primus.statistics.sentence_periods import doublets_at_sentence_ends as be
from liber_primus.statistics.sentence_periods import final_word_shift_power as bi
from liber_primus.statistics.sentence_periods import word_length_at_periods as bh

YEARS = range(2012, 2018)
LATE = 2014
MIN_WORDS = 3
CARRIED = 0.95
NO_SHIFT = 0.5
ALPHA = 0.01


def per_segment(texts: list[str]) -> None:
    """Print the period-final shift per unsolved segment with leave-one-out."""
    rows = {i: bh.words(seg=texts[i]) for i in lp.UNSOLVED}
    rows = {i: r for i, r in rows.items() if sum(len(w) for w, _, _ in r) > be.MIN_RUNES}

    def diff(rs) -> tuple[float, float, int]:
        fin = np.array([len(w) for w, _, e in rs if e])
        oth = np.array([len(w) for w, _, e in rs if not e])
        return float(fin.mean() - oth.mean()), bi.chi(final=fin, other=oth), len(fin)

    print("BL1 period-final shift per unsolved segment:")
    for i, r in rows.items():
        d, p, n = diff(r)
        print(f"   segment {i}: finals {n}; difference {d:+.2f}; p {p:.3f}")
    drops = {i: diff([x for j, r in rows.items() if j != i for x in r])[0] for i in rows}
    print("   pooled with one segment dropped: " + ", ".join(f"{i} {d:+.2f}" for i, d in drops.items()))
    print(f"   carried by one segment {max(drops.values()) >= CARRIED}")


def messages(lower: bool) -> dict[int, list[str]]:
    """Return each year's deduplicated clearsigned bodies; with lower, only sentences with a lower-case word count."""
    out: dict[int, list[str]] = {}
    seen = set()
    for y in YEARS:
        for b in p3.BLOCK.findall((lp.RAW / "cicada3301" / f"{y}.md").read_text(encoding="utf-8")):
            body = b.split("-----BEGIN PGP SIGNATURE-----")[0].split("\n\n", 1)[-1]
            body = re.sub(r"^\s*- ", "", body, flags=re.M)
            if body.strip() in seen:
                continue
            seen.add(body.strip())
            chunks = re.split(r"\n\s*\n", body) if lower else [body]
            out.setdefault(y, []).extend(chunks)
    return out


def shift(lower: bool) -> None:
    """Print the period-final word shift in the clearsigned messages."""
    fin: dict[int, list[int]] = {}
    oth: dict[int, list[int]] = {}
    for y, chunks in messages(lower=lower).items():
        for c in chunks:
            for s in re.split(r"[.!?]", c):
                toks = re.findall(r"\S+", s)
                alpha = [t for t in toks if re.fullmatch(r"[A-Za-z']+", t)]
                if lower:
                    alpha = [t for t in alpha if any(ch.islower() for ch in t)]
                if len(alpha) < MIN_WORDS:
                    continue
                ws = [w for w in e6.words(text=" ".join(alpha)) if w]
                fin.setdefault(y, []).append(len(ws[-1]))
                oth.setdefault(y, []).extend(len(w) for w in ws[:-1])
    label = "lower-case words, paragraphs split (ad hoc)" if lower else "as committed"
    print(f"BL2 3301's clearsigned messages, {label}:")
    for name, ys in (("2012-2017", YEARS), (f"{LATE}-2017", range(LATE, 2018))):
        f = np.array([x for y in ys for x in fin.get(y, [])])
        o = np.array([x for y in ys for x in oth.get(y, [])])
        if len(f) < 5:
            print(f"   {name}: {len(f)} sentences, too few")
            continue
        d, p = float(f.mean() - o.mean()), bi.chi(final=f, other=o)
        print(f"   {name}: sentences {len(f)}; difference {d:+.2f}; p {p:.2g}")
        if name == "2012-2017" and not lower:
            habit, writes = d < NO_SHIFT and p >= ALPHA, d > 0 and p < ALPHA
            print(f"   writer's habit (no shift) {habit}; 3301 writes the shift {writes}")


def quotes(texts: list[str]) -> None:
    """Print the marks beside LP2 quotation marks."""
    print("BL3 marks beside LP2's quotation marks:")
    for i in lp.UNSOLVED:
        s = re.sub(r"\s", "", texts[i])
        for j, c in enumerate(s):
            if c != '"':
                continue
            before, after = s[max(0, j - 12) : j], s[j + 1 : j + 13]
            near = "." in before.split("-")[-1] or "." in after.split("-")[0]
            kind = ["rune" if x in lp.IDX else x for x in (s[j - 1], s[j + 1] if j + 1 < len(s) else "$")]
            print(f"   segment {i} at {j}: before {kind[0]!r}, after {kind[1]!r}; period within a word {near}")


def main() -> None:
    """Run the per-segment, clearsigned and quotation tests."""
    texts = be.texts()
    print(f"python {sys.version.split()[0]}")
    per_segment(texts=texts)
    shift(lower=False)
    shift(lower=True)
    quotes(texts=texts)


if __name__ == "__main__":
    main()
