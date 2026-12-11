"""Fetch the parked plaintext corpora into refdata: Middle and Early Modern English and constructed languages. Every
file is data for word-length fits and n-gram counts, never executed. A corpus already held is skipped.
Usage: lab.py run cicada-liber-primus liber_primus.plaintext.fetch_corpora
"""

import sys
import time
import urllib.request

from liber_primus.core import gematria as lp

OUT = lp.RAW / "corpora"
GUTENBERG = {
    "middle": (22120, 42083, 46853, 54281, 17179, 43660, 43661, 44833, 266),
    "early": (2270, 779, 811, 56375, 42607, 6930, 10800, 39960, 7182),
    "esperanto": (8224, 11307, 11511, 17482, 17945, 20006, 24145, 24525),
    "interlingua": (15949,),
}
OTHER = {
    "lojban/jbo_tatoeba.tsv.bz2": "https://downloads.tatoeba.org/exports/per_language/jbo/jbo_sentences.tsv.bz2",
    "interlingua/ina_tatoeba.tsv.bz2": "https://downloads.tatoeba.org/exports/per_language/ina/ina_sentences.tsv.bz2",
    "esperanto/epo_tatoeba.tsv.bz2": "https://downloads.tatoeba.org/exports/per_language/epo/epo_sentences.tsv.bz2",
    "tokipona/tok_tatoeba.tsv.bz2": "https://downloads.tatoeba.org/exports/per_language/tok/tok_sentences.tsv.bz2",
    "lojban/jbowiki.xml.bz2": "https://dumps.wikimedia.org/jbowiki/latest/jbowiki-latest-pages-articles.xml.bz2",
    "interlingua/iawiki.xml.bz2": "https://dumps.wikimedia.org/iawiki/latest/iawiki-latest-pages-articles.xml.bz2",
}


def get(url: str, *, path) -> None:
    """Download a URL to the path unless it exists, then wait two seconds."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "corpus-fetch"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
        print(f"{path.relative_to(OUT)}: {path.stat().st_size}", flush=True)
    except OSError as e:
        print(f"{url}: {e}", flush=True)
    time.sleep(2)


def main() -> None:
    """Fetch every Gutenberg and other corpus file."""
    for group, ids in GUTENBERG.items():
        for n in ids:
            get(f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt", path=OUT / group / f"pg{n}.txt")
    for name, url in OTHER.items():
        get(url, path=OUT / name)


if __name__ == "__main__":
    sys.exit(main())
