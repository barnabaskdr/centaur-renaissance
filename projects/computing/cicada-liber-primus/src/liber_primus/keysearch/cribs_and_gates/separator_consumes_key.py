"""Round #216: the key also uses up one value at each word break, sentence mark, line break, or separator character,
under #008.2's stream search and b_skipdec's skip beam with the advance applied, on 200-rune heads beside permuted
copies; running and repeating keys as in #210, with one planted control per form.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.cribs_and_gates.separator_consumes_key
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM

HEAD, PRE, TOP, SPAN, HIT = d2.HEAD, 30, 8, 65_536, k1.HIT
WORD = set('-.&%§,;:"')
FORMS = ("word breaks", "sentence marks", "line breaks", "every separator character")
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def advances() -> dict[int, dict[str, np.ndarray]]:
    """Return, per unsolved segment and form, the extra key steps before each of the head's runes."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :].split("$")
    out = {}
    for i in lp.UNSOLVED:
        rows, seen = [], []
        for ch in body[i]:
            if ch in lp.IDX:
                rows.append(
                    [any(s in WORD for s in seen), "." in seen, "/" in seen, sum(not s.isspace() for s in seen)]
                )
                seen = []
            else:
                seen.append(ch)
        a = np.array(rows[:HEAD], dtype=np.int64)
        a[0] = 0
        out[i] = {f: a[:, j] for j, f in enumerate(FORMS)}
    return out


ADV = advances()


def decrypt(
    c: list[int], *, k: np.ndarray, off: int, sign: int, adv: np.ndarray, model: lp.NGram
) -> tuple[float, tuple]:
    """Decrypt by skip beam with the key index advanced at every separator."""
    beams = [(0.0, off, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j0, p in beams:
            j = j0 + int(adv[i])
            opts = [((ci - sign * k[j % len(k)]) % lp.N, j + 1)]
            if i and ci != c[i - 1]:
                q = (ci - sign * k[(j + 1) % len(k)]) % lp.N
                if (q + sign * k[j % len(k)]) % lp.N == c[i - 1]:
                    opts.append((q, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    sc, _, p = beams[0]
    return sc / len(c), p


def search(c: list[int], k: np.ndarray, adv: np.ndarray, span: int, model: lp.NGram) -> tuple[float, str]:
    """Return the best score and decrypt over the key windows of a stream with the advance applied."""
    g = np.arange(PRE) + np.cumsum(adv[:PRE])
    n = min(span, len(k) - int(g[-1]) - 1)
    if n <= 0:
        return -99.0, ""
    win = k[np.arange(n)[:, None] + g[None, :]]
    best = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * win) % lp.N)
        for off in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c=c, k=k, off=int(off), sign=sign, adv=adv, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def encipher(plain: list[int], *, k: np.ndarray, off: int, adv: np.ndarray) -> list[int]:
    """Encipher with the key index advanced at each separator position."""
    out, j = [], off
    for i, pr in enumerate(plain):
        j += int(adv[i])
        c = (pr + int(k[j % len(k)])) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + int(k[j % len(k)])) % lp.N
            j += 1
        out.append(c)
    return out


def keys() -> dict[str, tuple[np.ndarray, int]]:
    """Return the running and repeating keys, each with its span."""
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
    run = r95.streams() | {"solved text, indices": plain} | k1.text_streams()
    rep = k1.number_lists() | {w: runes(w) for w in k1.PRIMERS}
    out = {f"running {n}": (np.asarray(k, dtype=np.int64), SPAN) for n, k in run.items()}
    out |= {
        f"repeating {n}": (np.resize(np.asarray(k, dtype=np.int64), len(k) + 3 * HEAD), len(k)) for n, k in rep.items()
    }
    return out


def _work(item: tuple[str, str, np.ndarray, int]) -> list[tuple]:
    form, name, k, span = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = search(c=c, k=k, adv=ADV[i][form], span=span, model=d2.MODEL)
        null, _ = search(c=cn, k=k, adv=ADV[i][form], span=span, model=d2.MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def main() -> None:
    """Run the planted controls, then every key and separator form on the heads and copies."""
    ks = keys()
    print(
        f"python {sys.version.split()[0]}; forms {len(FORMS)}; keys {len(ks)}; head advances "
        f"{ {f: [int(ADV[i][f].sum()) for i, _, _ in d2.CIPHERS] for f in FORMS} }",
        flush=True,
    )
    k2 = k1.text_streams()["Blake, Book of Urizen :: phi(prime)"]
    ctrl = {}
    for f in FORMS:
        c = encipher(plain=PLAIN[3][:HEAD], k=k2, off=4000, adv=ADV[8][f])
        ctrl[f] = search(c=c, k=k2, adv=ADV[8][f], span=SPAN, model=HELD)[0]
    print(f"controls: {ctrl}", flush=True)
    jobs = [(f, n, k, span) for f in FORMS for n, (k, span) in ks.items()]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_work, jobs, chunksize=4))
    for f in FORMS:
        fr = [r for job, rs in zip(jobs, rows, strict=True) if job[0] == f for r in rs]
        k1.report(label=f"#216 advance at {f}, skip rule ({len(fr)} searches)", rows=fr, ctrl=ctrl[f])


if __name__ == "__main__":
    main()
