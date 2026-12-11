"""Round #576: #524's follow-up, keys from Mathematica's SeedRandom on #355's seeds and phrases, through #324's skip
beam behind #524's three-window prefilter. Wolfram Engine runs itself: its five seedable generators, integer seeds
unreduced and phrases also as string seeds, five mappings, two of them seeded RandomPrime[3301] streams.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.mathematica_seed_random
"""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators.python_seed_streams import LENGTH
from liber_primus.keysearch.prng_era_generators.ruby_random_streams import seeds
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

METHODS = ("ExtendedCA", "MersenneTwister", "Legacy", "Rule30CA", "Congruential")
MAPS = ("RandomInteger", "Floor29", "RandomChoice", "RandomPrime mod 29", "phi RandomPrime mod 29")
WL = f"""methods = {{{", ".join(f'"{m}"' for m in METHODS)}}};
seed[l_] := If[StringTake[l, 1] == "i", ToExpression[StringDrop[l, 2]],
  FromCharacterCode[FromDigits[#, 16] & /@ StringPartition[StringDrop[l, 2], 2], "ISO8859-1"]];
Do[s = seed[l]; Do[
    SeedRandom[s, Method -> m]; Print[StringRiffle[RandomInteger[{{0, 28}}, {LENGTH}], " "]];
    SeedRandom[s, Method -> m]; Print[StringRiffle[Floor[29 RandomReal[1, {LENGTH}]], " "]];
    SeedRandom[s, Method -> m]; Print[StringRiffle[RandomChoice[Range[0, 28], {LENGTH}], " "]];
    SeedRandom[s, Method -> m]; q = RandomPrime[3301, {LENGTH}];
    Print[StringRiffle[Mod[q, 29], " "]]; Print[StringRiffle[Mod[EulerPhi[q], 29], " "]], {{m, methods}}],
  {{l, Select[ReadList[$ScriptCommandLine[[-1]], String], StringLength[#] > 1 &]}}]
"""
WINDOWS = (0, 30, 60)


def wl_seeds() -> list[tuple[str, str]]:
    """Integer seeds as i:<n>; each phrase also as s:<latin-1 hex>, since SeedRandom takes a string itself."""
    out = [(label, f"i:{s}") for label, s in seeds()]
    out += [(f"{p.decode('latin-1')[:30]} string", f"s:{p.hex()}") for p in d2.seeds() if isinstance(p, bytes)]
    return out


def keys() -> tuple[list[str], np.ndarray]:
    """Return the names and key array from Wolfram Engine for every seed, generator and mapping."""
    ss = wl_seeds()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "seeds.txt").write_text("\n".join(x for _, x in ss) + "\n")
        (Path(d) / "keys.wls").write_text(WL)
        res = subprocess.run(
            ["wolframscript", "-file", str(Path(d) / "keys.wls"), str(Path(d) / "seeds.txt")],
            capture_output=True,
            text=True,
            check=True,
        )
    rows = [list(map(int, ln.split())) for ln in res.stdout.splitlines() if ln.strip()]
    names = [f"{label} {m} {f}" for label, _ in ss for m in METHODS for f in MAPS]
    if len(rows) != len(names) or any(len(r) != LENGTH or min(r) < 0 or max(r) > 28 for r in rows):
        raise SystemExit(f"{len(rows)} key rows for {len(names)} names, or a row out of shape")
    return names, np.array(rows, dtype=np.int64)


_NAMES: list[str] = []
_KS = np.zeros((0, LENGTH), dtype=np.int64)


def _init(names: list[str], ks: np.ndarray) -> None:
    global _NAMES, _KS
    _NAMES, _KS = names, ks


def search(c: list[int], names: list[str], ks: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """#524's search: prefilter three windows, a later one at offsets up to a tenth past it; decrypt from the start."""
    out, a = (-99.0, ""), np.array(c)
    for sign in (1, -1):
        cand = set()
        for w in WINDOWS:
            for o in range(w, w + w // 10 + 1):
                pre = model.score_batch((a[w : w + PRE][None, :] - sign * ks[:, o : o + PRE]) % lp.N)
                cand |= {int(j) for j in np.argsort(-pre)[:TOP]}
        for j in cand:
            sc, p = decrypt(c, k=ks[j], off=0, sign=sign, model=model)
            if sc > out[0]:
                out = (sc, f"{names[j]} sign {sign:+d} :: {lp.latin(p[:30])}")
    return out


def _work(item: tuple[int, list[int], list[int]]) -> tuple:
    i, c, cn = item
    r, n = search(c=c, names=_NAMES, ks=_KS, model=d2.MODEL), search(c=cn, names=_NAMES, ks=_KS, model=d2.MODEL)
    return r[0], n[0], "Mathematica seeds", i, r[1]


def main() -> None:
    """Run ten planted controls per method, then (unless CONTROLS_ONLY) search the heads."""
    _init(*keys())
    print(f"{len(_NAMES)} keys; 3301 ExtendedCA: {_KS[_NAMES.index('3301 ExtendedCA RandomInteger')][:12].tolist()}")
    rng, ctrl = np.random.default_rng(576), []
    for m in METHODS:
        idx = [j for j, n in enumerate(_NAMES) if f" {m} " in n]
        runs = []
        for _ in range(10):
            j, s = int(rng.choice(idx)), int(rng.integers(0, len(PLAIN[3]) - d2.HEAD))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=_KS[j], off=0)
            runs.append(search(c=plant, names=_NAMES, ks=_KS, model=HELD)[0])
        ctrl += runs
        r = sorted(round(x, 3) for x in runs)
        print(f"controls {m}: {sum(x >= k1.HIT for x in r)} of 10 reach the line, {r[0]} to {r[-1]}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    rules_clean("576")
    with ProcessPoolExecutor(max_workers=8, initializer=_init, initargs=(_NAMES, _KS)) as pool:
        rows = list(pool.map(_work, [(i, list(c), list(cn)) for i, c, cn in d2.CIPHERS]))
    k1.report(label=f"#576 Mathematica seeded keys, skip rule ({len(rows)} heads)", rows=rows, ctrl=max(ctrl))


if __name__ == "__main__":
    sys.exit(main())
