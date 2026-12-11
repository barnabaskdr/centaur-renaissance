"""Roadmap #008 for its three untested books (Liber Aleph, Gibson's Agrippa, Gödel, Escher, Bach): #008.1's cribs,
#008.2's keystreams and #008.3's words and lines, under round #008's rule. The books are local copies converted to
text in raw/keytexts; Urizen stays in the text set because the planted controls use it.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.untested_books
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

BOOKS = {
    "geb.txt": "Hofstadter, Gödel, Escher, Bach",
    "liber_aleph.txt": "Crowley, Liber Aleph",
    "agrippa.txt": "Gibson, Agrippa",
}
_ORIGINAL = k1.raw_texts


def books() -> dict[str, str]:
    """Return the books present in raw/keytexts, plus Urizen for the controls."""
    out = {"Blake, Book of Urizen": _ORIGINAL()["Blake, Book of Urizen"]}
    for f, name in BOOKS.items():
        if (k1.KT / f).exists():
            out[name] = (k1.KT / f).read_text(encoding="utf-8")
    return out


k1.raw_texts = books  # ty: ignore[invalid-assignment]  — deliberate override
k1.all_streams = k1.text_streams  # ty: ignore[invalid-assignment]  — deliberate override


def main() -> None:
    """Report which books are present, then run the crib, keystream and word-and-line searches."""
    model = d2.MODEL
    print(f"python {sys.version.split()[0]}; segments {len(d2.CIPHERS)} (200-rune heads); hit at ≥ {k1.HIT}")
    for f, name in BOOKS.items():
        print(f"   {name}: {'present' if (k1.KT / f).exists() else 'MISSING, not tested'}")
    for name, ws in k1.texts().items():
        print(f"   text {name}: {sum(len(w) for w in ws)} runes, {len(ws)} words")
    ctrl = k1.controls()
    print(f"controls: {ctrl}")
    k1.k1(model=model)
    ts = k1.text_streams()
    k1.ioc_column(streams=ts)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_stream, ts.items(), chunksize=2) for r in rs]
        k1.report(label="K2 books as keystreams", rows=rows, ctrl=ctrl["K2"])
        kw = k1.keyword_lists()
        rows = [r for rs in pool.map(k1._work_cyclic, kw.items(), chunksize=64) for r in rs]
        k1.report(label=f"K3 book words and lines as repeating keys ({len(kw)})", rows=rows, ctrl=ctrl["K3"])


if __name__ == "__main__":
    main()
