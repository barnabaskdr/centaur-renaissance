"""Round #524: #355's follow-up, keys from R, .NET and MATLAB generators on #355's seeds, through #324's skip beam
behind a three-window prefilter. R and .NET run in their own runtimes; MATLAB's twister is numpy's RandomState with
seed 0 read as 5489, checked against MathWorks' printed examples. Seeds are reduced below 2^31 (2^32 for MATLAB).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.language_runtime_generators
"""

import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators.python_seed_streams import LENGTH
from liber_primus.keysearch.prng_era_generators.ruby_random_streams import seeds
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

R_CODE = f"""for (s in as.numeric(readLines(file("stdin")))) {{
  set.seed(s); cat(sample(0:28, {LENGTH}, replace = TRUE), "\\n")
  set.seed(s); cat(floor(runif({LENGTH}) * 29), "\\n")
}}"""
CS_CODE = f"""using System;
string? line;
while ((line = Console.ReadLine()) != null) {{
    int s = int.Parse(line);
    var a = new Random(s); var b = new Random(s);
    var x = new int[{LENGTH}]; var y = new int[{LENGTH}];
    for (int i = 0; i < {LENGTH}; i++) {{ x[i] = a.Next(29); y[i] = (int)(b.NextDouble() * 29); }}
    Console.WriteLine(string.Join(" ", x)); Console.WriteLine(string.Join(" ", y));
}}
"""
DOTNET = lp.WORK / "r524_dotnet"
# MathWorks' rng page: rng(2,"twister"), rand(1,5); and rng(1,"twister"), randi(10,3,3) in column order.
MATLAB_CHECK = {2: [0.4360, 0.0259, 0.5497, 0.4353, 0.4204]}
MATLAB_RANDI = {1: [5, 8, 1, 4, 2, 1, 2, 4, 4]}


def _rows(out: str) -> list[list[int]]:
    return [list(map(int, ln.split())) for ln in out.splitlines() if ln.strip()]


def r_keys(ss: list[int]) -> list[list[int]]:
    """Return R's key rows for the seeds by running Rscript."""
    res = subprocess.run(
        ["Rscript", "-e", R_CODE], input="\n".join(map(str, ss)), capture_output=True, text=True, check=True
    )
    return _rows(res.stdout)


def dotnet_keys(ss: list[int]) -> list[list[int]]:
    """Return .NET's key rows for the seeds by building and running a small console project."""
    DOTNET.mkdir(parents=True, exist_ok=True)
    (DOTNET / "r524.csproj").write_text(
        '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        "<TargetFramework>net10.0</TargetFramework><Nullable>enable</Nullable></PropertyGroup></Project>"
    )
    (DOTNET / "Program.cs").write_text(CS_CODE)
    subprocess.run(["dotnet", "build", "-c", "Release", "-v", "q", "--nologo"], cwd=DOTNET, check=True)
    dll = DOTNET / "bin" / "Release" / "net10.0" / "r524.dll"
    res = subprocess.run(
        ["dotnet", str(dll)], input="\n".join(map(str, ss)), capture_output=True, text=True, check=True
    )
    return _rows(res.stdout)


def matlab_rand(seed: int, *, n: int) -> np.ndarray:
    """Return n MATLAB-style uniform draws from numpy's RandomState, seed 0 read as 5489."""
    return np.random.RandomState(seed or 5489).random_sample(n)


def matlab_keys(ss: list[int]) -> list[list[int]]:
    """Check the MATLAB twister against the printed examples, then return the key rows."""
    for seed, want in MATLAB_CHECK.items():
        if np.round(matlab_rand(seed, n=len(want)), 4).tolist() != want:
            raise SystemExit(f"MATLAB twister check failed at seed {seed}")
    for seed, want in MATLAB_RANDI.items():
        if np.ceil(matlab_rand(seed, n=len(want)) * 10).astype(int).tolist() != want:
            raise SystemExit(f"MATLAB randi check failed at seed {seed}")
    out = []
    for s in ss:
        u = matlab_rand(s, n=LENGTH)
        out += [(np.ceil(u * 29) - 1).astype(int).tolist(), np.floor(u * 29).astype(int).tolist()]
    return out


def keys() -> tuple[list[str], np.ndarray]:
    """Return the names and key array for R, .NET and MATLAB over all seeds."""
    ss = seeds()
    s31 = [s % 2**31 for _, s in ss]
    s32 = [s % 2**32 for _, s in ss]
    names, rows = [], []
    for runtime, maps, got in (
        ("R", ("sample", "floor(runif*29)"), r_keys(s31)),
        (".NET", ("Next(29)", "NextDouble*29"), dotnet_keys(s31)),
        ("MATLAB", ("randi(29)-1", "floor(rand*29)"), matlab_keys(s32)),
    ):
        names += [f"{runtime} {label} {m}" for label, _ in ss for m in maps]
        rows += got
    if len(rows) != len(names):
        raise SystemExit(f"{len(rows)} key rows for {len(names)} names")
    return names, np.array(rows, dtype=np.int64)


_NAMES, _KS = keys()
WINDOWS = (0, 30, 60)


def search(c: list[int], names: list[str], ks: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Prefilter three windows, a later one at key offsets up to a tenth past it for skips; decrypt from the start."""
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
    return r[0], n[0], "runtime seeds", i, r[1]


def main() -> None:
    """Run ten planted controls per runtime, then (unless CONTROLS_ONLY) search the heads."""
    rng, ctrl = np.random.default_rng(524), []
    for runtime in ("R", ".NET", "MATLAB"):
        idx = [j for j, n in enumerate(_NAMES) if n.startswith(f"{runtime} ")]
        runs = []
        for _ in range(10):
            j, s = int(rng.choice(idx)), int(rng.integers(0, len(PLAIN[3]) - d2.HEAD))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=_KS[j], off=0)
            runs.append(search(c=plant, names=_NAMES, ks=_KS, model=HELD)[0])
        ctrl += runs
        r = sorted(round(x, 3) for x in runs)
        print(f"controls {runtime}: {sum(x >= k1.HIT for x in r)} of 10 reach the line, {r[0]} to {r[-1]}", flush=True)
    for name in ("R 3301 sample", ".NET 3301 Next(29)", "MATLAB 3301 randi(29)-1"):
        print(f"{name}: {_KS[_NAMES.index(name)][:12].tolist()}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_work, [(i, list(c), list(cn)) for i, c, cn in d2.CIPHERS]))
    k1.report(label=f"#524 R, .NET and MATLAB seeded keys, skip rule ({len(rows)} heads)", rows=rows, ctrl=max(ctrl))


if __name__ == "__main__":
    sys.exit(main())
