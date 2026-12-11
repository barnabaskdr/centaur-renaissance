"""Round #355: Ruby 2.6 `Random.new(seed)` streams as `rand(29)` or `(rand * 29).floor`, from the system Ruby itself,
on #333's seeds (phrases as big-endian integers and as `String#sum`), through #324's prefilter and skip beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.ruby_random_streams
"""

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.prng_era_generators.python_seed_streams import INTS, LENGTH, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

RUBY = f"""STDIN.each_line do |s|
  a = Random.new(s.to_i); b = Random.new(s.to_i)
  puts (Array.new({LENGTH}) {{ a.rand(29) }}).join(' ')
  puts (Array.new({LENGTH}) {{ (b.rand * 29).floor }}).join(' ')
end
"""


def seeds() -> list[tuple[str, int]]:
    """Return the labelled integer seeds, phrases as big-endian integers and as byte sums."""
    out = []
    for seed in [*d2.seeds(), *INTS]:
        if isinstance(seed, bytes):
            label = seed.decode("latin-1")[:30]
            out += [(f"{label} bytes", int.from_bytes(seed, "big")), (f"{label} sum", sum(seed) & 0xFFFF)]
        else:
            out.append((str(seed)[:30], seed))
    return out


def keys() -> tuple[list[str], np.ndarray]:
    """Return the names and key array from the system Ruby for every seed and mapping."""
    ss = seeds()
    res = subprocess.run(
        ["/usr/bin/ruby", "-e", RUBY],
        input="\n".join(str(s) for _, s in ss),
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [list(map(int, ln.split())) for ln in res.stdout.splitlines()]
    names = [f"{label} {m}" for label, _ in ss for m in ("rand(29)", "floor(rand*29)")]
    return names, np.array(rows, dtype=np.int64)


def _work(item: tuple[int, list[int], list[int], list[str], np.ndarray]) -> tuple:
    i, c, cn, names, ks = item
    r, n = search(c=c, names=names, ks=ks, model=d2.MODEL), search(c=cn, names=names, ks=ks, model=d2.MODEL)
    return r[0], n[0], "ruby seeds", i, r[1]


def main() -> None:
    """Run the planted control, then search the heads and permuted copies and report."""
    names, ks = keys()
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=ks[names.index("3301 rand(29)")], off=0)
    ctrl = search(c=plant, names=names, ks=ks, model=HELD)[0]
    print(f"python {sys.version.split()[0]}; keys {len(names)} of length {ks.shape[1]}; control {ctrl:.3f}", flush=True)
    items = [(i, list(c), list(cn), names, ks) for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, items))
    k1.report(label=f"#355 Ruby-seeded keys, skip rule ({len(rows)} heads)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
