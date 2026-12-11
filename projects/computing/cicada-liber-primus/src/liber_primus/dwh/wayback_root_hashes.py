"""Roadmap #167: page 56's deep-web hash against one Wayback root capture per onion host, the earliest 200 html capture
of the host's front page dated from LP2's release (2014-05-02) on, in hosts' sorted order sliced i/n by the
argument; #166's fetch, rewrite undoing, hashes and planted control.
Usage: lab.py run cicada-liber-primus liber_primus.dwh.wayback_root_hashes SHARD
"""

import re
import sys

from liber_primus.core import gematria as lp
from liber_primus.dwh import wayback_hash_search as r166

RELEASE = "20140502"


def roots() -> list[dict]:
    """Return each host's earliest root capture from the release on, sorted by host."""
    best: dict[str, dict] = {}
    for r in r166._rows():
        if r["statuscode"] != "200" or r["mimetype"] != "text/html" or not r["urlkey"].endswith(")/"):
            continue
        if r["timestamp"] < RELEASE:
            continue
        host = lp.must(r166.HOST.match(r["original"].lower()))[1]
        if host not in best or r["timestamp"] < best[host]["timestamp"]:
            best[host] = r
    return [best[h] for h in sorted(best)]


if __name__ == "__main__":
    i, n = map(int, lp.must(re.fullmatch(r"(\d+)/(\d+)", sys.argv[1])).groups())
    picks = roots()
    print(f"root captures {len(picks)}; part {i}/{n} fetches {len(picks[i::n])}", flush=True)
    r166.hash_captures(picks=picks[i::n], total=len(picks))
