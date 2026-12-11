"""Roadmap #169: page 56's deep-web hash under BLAKE-512 and Whirlpool. `addresses` hashes #166's address forms, `fetch
i/n` keeps every host's front page (#167's from the release on, else its earliest) in the store, and `pages` hashes
each kept page's four forms under all five functions; each step reports planted BLAKE-512 and Whirlpool.
Usage: lab.py run cicada-liber-primus liber_primus.dwh.blake_whirlpool_search STEP [SHARD]
"""

import re
import sys
import time
import urllib.error
from concurrent.futures import ProcessPoolExecutor

from probe_common import containers

from liber_primus.core import gematria as lp
from liber_primus.dwh import blake_whirlpool as r169
from liber_primus.dwh import wayback_hash_search as r166
from liber_primus.dwh import wayback_root_hashes as r167

PAGES = r166.STORE / "pages"


def _all(b: bytes) -> dict[str, str]:
    return r166._hashes(b) | {"blake512": r169.blake512(b), "whirlpool": r169.whirlpool(b)}


def _planted(items: dict[str, bytes], *, targets: set[str]) -> list[tuple[str, str]]:
    return [(name, algo) for name, b in items.items() for algo, h in _all(b).items() if h in targets]


def _control(name: str, b: bytes) -> set[str]:
    return {r169.blake512(b), r169.whirlpool(b)}


def addresses() -> None:
    """Hash every address form under BLAKE-512 and Whirlpool against page 56's value and two planted targets."""
    forms = sorted({f for r in r166._rows() for f in r166._forms(r["original"])})
    plant = forms[len(forms) // 2]
    targets, found, t0 = _control(plant, plant.encode()) | {r166.TARGET}, [], time.time()
    for f in forms:
        b = f.encode()
        found += [(f, a) for a, h in (("blake512", r169.blake512(b)), ("whirlpool", r169.whirlpool(b))) if h in targets]
    control = sorted(x for x in found if x[0] == plant) == [(plant, "blake512"), (plant, "whirlpool")]
    print(f"address forms {len(forms)}; control found {control}; {time.time() - t0:.0f} s")
    print(f"hits on page 56's hash: {[x for x in found if x[0] != plant]}")


def fronts() -> list[dict]:
    """Return #167's root captures plus each remaining host's earliest root capture, sorted by host."""
    best = {lp.must(r166.HOST.match(r["original"].lower()))[1]: r for r in r167.roots()}
    for r in r166._rows():
        if r["statuscode"] != "200" or r["mimetype"] != "text/html" or not r["urlkey"].endswith(")/"):
            continue
        host = lp.must(r166.HOST.match(r["original"].lower()))[1]
        if host not in best or (best[host]["timestamp"] < r167.RELEASE and r["timestamp"] < best[host]["timestamp"]):
            best[host] = r
    return [best[h] for h in sorted(best)]


def fetch(i: int, n: int) -> None:
    """Keep slice i/n of the front pages' archived bytes in the store, skipping pages already kept."""
    PAGES.mkdir(parents=True, exist_ok=True)
    kept = set(containers.names(PAGES))
    picks, t0, done = fronts()[i::n], time.time(), 0
    print(f"front pages {len(fronts())}; part {i}/{n} keeps {len(picks)}", flush=True)
    for k, r in enumerate(picks):
        out = PAGES / f"{r['timestamp']}_{lp.must(r166.HOST.match(r['original'].lower()))[1]}.html"
        if out.name in kept:
            continue
        try:
            out.write_bytes(r166._get(f"https://web.archive.org/web/{r['timestamp']}id_/{r['original']}"))
            done += 1
        except (RuntimeError, urllib.error.HTTPError) as err:
            print(f"   skipped {r['timestamp']} ({err})", flush=True)
        if k % 20 == 19:
            print(f"   {k + 1} done, {time.time() - t0:.0f} s", flush=True)
    print(f"kept {done} new pages; {(time.time() - t0) / max(1, len(picks)):.1f} s per capture")


def _page(page: tuple[str, bytes]) -> list[tuple[str, str, str]]:
    items = r166._texts(page[1])
    return [(page[0], k, a) for k, b in items.items() for a, h in _all(b).items() if h == r166.TARGET]


def pages() -> None:
    """Hash each kept page's four forms under all five functions, with planted targets on the first page."""
    paths = list(containers.members(PAGES, "*.html"))
    first = r166._texts(paths[0][1])
    name = next(iter(first))
    control = _planted(first, targets=_control(name, first[name])) == [(name, "blake512"), (name, "whirlpool")]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as pool:
        hits = [h for found in pool.map(_page, paths, chunksize=8) for h in found]
    print(f"kept pages {len(paths)}; control found {control}; {time.time() - t0:.0f} s")
    print(f"hits on page 56's hash: {hits}")


if __name__ == "__main__":
    vectors = r169.check()
    print(f"test vectors passed: {vectors}", flush=True)
    if not all(vectors.values()):
        raise ValueError("failed check: all(vectors.values())")
    if sys.argv[1] == "addresses":
        addresses()
    elif sys.argv[1] == "fetch":
        fetch(*map(int, lp.must(re.fullmatch(r"(\d+)/(\d+)", sys.argv[2])).groups()))
    else:
        pages()
