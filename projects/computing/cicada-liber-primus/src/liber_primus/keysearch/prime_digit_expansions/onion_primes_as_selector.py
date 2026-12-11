"""Round #581: the 2013 onion shell's printed primes, and the primes it leaves out, as a selector: from each unsolved
segment start and page start, read the runes at index p or p - 1 (phi(p)), under every constant shift both ways, and
score trigram fit and IoC against the same selection on difference-permuted copies. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.onion_primes_as_selector
"""

import os

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import onion_shell_primes as r571
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
NULLS, MIN_LEN, IOC_LINE = 200, 40, 1.3


def starts() -> list[tuple[str, list[int]]]:
    """Every unsolved segment's rune stream from its start and from each of its page starts, to the segment's end."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    segs = text[text.index("\n\n", text.index("Page")) :].split("$")[:-1]
    out = []
    for i in lp.UNSOLVED:
        pages = [[lp.IDX[c] for c in pg if c in lp.IDX] for pg in segs[i].split("%")]
        whole = [r for pg in pages for r in pg]
        out.append((f"seg {i} start", whole))
        at = 0
        for n, pg in enumerate(pages):
            if n and len(whole) - at >= MIN_LEN:
                out.append((f"seg {i} page {n}", whole[at:]))
            at += len(pg)
    return out


def readouts(sel: np.ndarray) -> np.ndarray:
    """Return every constant-shift readout of a selection, added and negated."""
    shifts = np.arange(N)[:, None]
    return np.vstack([(sel[None] + shifts) % N, (shifts - sel[None]) % N])


def cell(stream: list[int], idx: list[int], model: lp.NGram, rng: np.random.Generator) -> dict:
    """Score one stream's selection by trigram fit and IoC against its permuted copies."""
    c = np.array(stream, dtype=np.int64)
    ix = np.array([j for j in idx if j < len(c)], dtype=np.int64)
    real = c[ix]
    nulls = [np.array(dshuffle(c=c, rng=rng), dtype=np.int64)[ix] for _ in range(NULLS)]
    tri = float(model.score_batch(readouts(real)).max())
    ntri = np.array([model.score_batch(readouts(x)).max() for x in nulls])
    io, nio = lp.ioc(real), np.array([lp.ioc(x) for x in nulls])
    return {
        "n": len(ix),
        "tri": tri,
        "tri_null": float(ntri.max()),
        "ioc": io,
        "ioc_null": float(nio.max()),
        "hit": (tri >= d2.HIT and tri > ntri.max()) or (io >= IOC_LINE and io > nio.max()),
    }


def selectors() -> dict[str, list[int]]:
    """Return the prime index lists as p and phi(p) selectors."""
    ls = r571.lists()
    forms = (("p", 0), ("phi(p)", 1))
    return {f"{name} primes, {form}": [p - d for p in ps] for name, ps in ls.items() for form, d in forms}


def main() -> None:
    """Run the STAGE (control or real) over every selector and start."""
    stage = os.environ["STAGE"]
    rng = np.random.default_rng(seed=581)
    sel = selectors()
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    host = dict(starts())["seg 8 start"]
    for name, idx in sel.items():
        planted = list(host)
        ix = [j for j in idx if j < len(planted)]
        for j, x in zip(ix, d2.plain[3], strict=False):
            planted[j] = (x + 7) % N
        r = cell(stream=planted, idx=idx, model=held, rng=rng)
        print(
            f"control seg 4 plaintext +7 planted in seg 8, {name}: n {r['n']}, tri {r['tri']:.3f} "
            f"(null {r['tri_null']:.3f}), ioc {r['ioc']:.3f} (null {r['ioc_null']:.3f}); hit {r['hit']}",
            flush=True,
        )
    if stage != "real":
        return
    rules_clean("581")
    rows = []
    for where, stream in starts():
        for name, idx in sel.items():
            r = cell(stream=stream, idx=idx, model=d2.MODEL, rng=rng)
            if r["n"] >= MIN_LEN:
                rows.append((f"{where}, {name}", r))
    print(
        f"cells {len(rows)}; trigram max {max(r['tri'] for _, r in rows):.3f}; "
        f"hits {sum(bool(r['hit']) for _, r in rows)}",
        flush=True,
    )
    for label, r in sorted(rows, key=lambda x: x[1]["tri_null"] - x[1]["tri"])[:5]:
        print(
            f"  {label}: n {r['n']}, tri {r['tri']:.3f} (null {r['tri_null']:.3f}), "
            f"ioc {r['ioc']:.3f} (null {r['ioc_null']:.3f})",
            flush=True,
        )
    for label, r in sorted(rows, key=lambda x: x[1]["ioc_null"] - x[1]["ioc"])[:5]:
        print(f"  ioc {label}: n {r['n']}, ioc {r['ioc']:.3f} (null {r['ioc_null']:.3f})", flush=True)


if __name__ == "__main__":
    main()
