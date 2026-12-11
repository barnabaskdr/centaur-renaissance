"""Round #207: the book's own layout counts (runes and words per line, runes per word, runes, words and lines per page,
runes per sentence, the solved words' Gematria sums; raw and running sums) and the page-56 hash as base-29 digits,
as repeating keys through #008.5's cyclic search under the skip and F rules, with its K5 control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.named_numeric_streams.book_layout_counts
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

RUNE = f"[{lp.RUNES}]+"


def pages() -> list[str]:
    """Return the iddqd master's 74 pages in order, split on '$' segments and '%' pages."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    return [p for seg in body.split("$") for p in seg.split("%") if re.search(RUNE, p)]


def counts() -> dict[str, list[int]]:
    """Return the book's layout counts: per line, word, page and sentence, and solved Gematria sums."""
    ps = pages()
    lines = [ln for p in ps for ln in p.split("/") if re.search(RUNE, ln)]
    book = "%".join(ps)
    pv = lp.primes(lp.N)
    return {
        "runes per line": [sum(map(len, re.findall(RUNE, ln))) for ln in lines],
        "words per line": [len(re.findall(RUNE, ln)) for ln in lines],
        "runes per word": [len(w) for w in re.findall(RUNE, book)],
        "runes per page": [sum(map(len, re.findall(RUNE, p))) for p in ps],
        "words per page": [len(re.findall(RUNE, p)) for p in ps],
        "lines per page": [sum(bool(re.search(RUNE, ln)) for ln in p.split("/")) for p in ps],
        "runes per sentence": [n for s in book.split(".") if (n := sum(map(len, re.findall(RUNE, s))))],
        "solved words' Gematria sums": [sum(pv[r] for r in w) for ws in lp.plain_segments() for w in ws if w],
    }


def keys() -> dict[str, list[int]]:
    """Return the counts and running sums mod 29, and the page-56 hash as base-29 digits."""
    out = {}
    for name, xs in counts().items():
        out[name] = [x % lp.N for x in xs]
        out[f"{name}, running sum"] = [int(x) % lp.N for x in np.cumsum(xs)]
    n, digits = int.from_bytes(k1.DWH, "big"), []
    while n:
        n, d = divmod(n, lp.N)
        digits.append(d)
    out["page 56 hash, base 29, little-endian"] = digits
    out["page 56 hash, base 29, big-endian"] = digits[::-1]
    return out


def main() -> None:
    """Search each layout key as a repeating key under the skip rule, then the F rule, and report."""
    ks = keys()
    print(f"python {sys.version.split()[0]}; keys {len(ks)}: { {n: len(k) for n, k in ks.items()} }", flush=True)
    ctrl = k1.controls()["K5"]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, ks.items()) for r in rs]
        k1.report(label=f"#207 the book's numbers as repeating keys, skip rule ({len(ks)})", rows=rows, ctrl=ctrl)
        rows = [r for rs in pool.map(t21._work_f, ks.items()) for r in rs]
        k1.report(label=f"#207 the book's numbers as repeating keys, F rule ({len(ks)})", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
