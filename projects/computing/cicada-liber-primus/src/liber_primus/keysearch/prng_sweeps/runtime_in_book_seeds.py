"""Round #602, in-book stage: Haskell StdGen (random 1.1 and 1.2), OCaml Random (4.14 and 5.5), Erlang's AS183 `random`
and SBCL's Mersenne Twister, each run in its own runtime at #355's in-book seeds (and its default state), read as an
integer below 29 and as floor(29x), through #591's full beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.runtime_in_book_seeds
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators.phrase_seeded_generators import search
from liber_primus.keysearch.prng_era_generators.python_seed_streams import LENGTH
from liber_primus.keysearch.prng_era_generators.ruby_random_streams import seeds
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

CHUNK = 2000  # #591's batch of keys per beam job
WORK = lp.WORK / "r602_rt"
HS_ENVS = lp.WORK / "r602_hs"
OPAM_SWITCH = "r602-ocaml4"
HS = f"""import System.Random
main :: IO ()
main = getContents >>= mapM_ one . lines
one :: String -> IO ()
one l = do
  let g = mkStdGen (read l :: Int)
  putStrLn (unwords (map show (take {LENGTH} (randomRs (0, 28 :: Int) g))))
  putStrLn (unwords (map (show . (floor :: Double -> Int) . (* 29)) (take {LENGTH} (randoms g :: [Double]))))
"""
ML = f"""let row f = print_endline (String.concat " " (List.init {LENGTH} (fun _ -> string_of_int (f ()))))
let () =
  try
    while true do
      let l = String.trim (input_line stdin) in
      let start () = if l <> "default" then Random.init (int_of_string l) in
      start (); row (fun () -> Random.int 29);
      start (); row (fun () -> int_of_float (29.0 *. Random.float 1.0))
    done
  with End_of_file -> ()
"""
ERL = f"""main(_) -> loop().
loop() ->
  case io:get_line("") of
    eof -> ok;
    L -> one(string:trim(L)), loop()
  end.
start("default") -> erase(random_seed);
start(L) -> S = list_to_integer(L), random:seed(S, S, S).
row(F) -> io:format("~s~n", [lists:join(" ", [integer_to_list(F()) || _ <- lists:seq(1, {LENGTH})])]).
one(L) ->
  start(L), row(fun() -> random:uniform(29) - 1 end),
  start(L), row(fun() -> trunc(29 * random:uniform()) end).
"""
LISP = f"""(defun start (l) (if (string= l "default") (make-random-state nil) (sb-ext:seed-random-state (parse-integer l))))
(defun row (f) (format t "~{{~a~^ ~}}~%" (loop repeat {LENGTH} collect (funcall f))))
(loop for l = (read-line *standard-input* nil) while l do
  (let ((st (start l))) (row (lambda () (random 29 st))))
  (let ((st (start l))) (row (lambda () (floor (* 29 (random 1d0 st)))))))
"""


def _signed(s: int, *, bits: int) -> int:
    s %= 1 << bits
    return s - (1 << bits) if s >= 1 << (bits - 1) else s


def build() -> dict[str, list[str]]:
    """Write and build each program; return the command that runs it, reading one seed per line."""
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "r.hs").write_text(HS)
    (WORK / "r.ml").write_text(ML)
    (WORK / "r.erl").write_text("-module(r).\n-export([main/1]).\n-compile(nowarn_deprecated_function).\n" + ERL)
    (WORK / "r.lisp").write_text(LISP)
    out: dict[str, list[str]] = {}
    for v in ("11", "12"):
        exe = WORK / f"hs{v}"
        env = HS_ENVS / f"env{v}"
        subprocess.run(["ghc", "-O1", f"-package-env={env}", "-outputdir", str(WORK / f"o{v}"), "-o", str(exe),
                        str(WORK / "r.hs")], check=True, capture_output=True)  # fmt: skip
        out[f"Haskell random 1.{v[1]}"] = [str(exe)]
    subprocess.run(["/opt/homebrew/bin/ocamlopt", "-o", str(WORK / "ml5"), str(WORK / "r.ml")], check=True, cwd=WORK)
    out["OCaml 5.5"] = [str(WORK / "ml5")]
    opam = ["opam", "exec", f"--switch={OPAM_SWITCH}", "--"]
    subprocess.run([*opam, "ocamlopt", "-o", str(WORK / "ml4"), str(WORK / "r.ml")], check=True, cwd=WORK)
    out["OCaml 4.14"] = [str(WORK / "ml4")]
    subprocess.run(["erlc", "-o", str(WORK), str(WORK / "r.erl")], check=True)
    out["Erlang random"] = ["erl", "-noshell", "-pa", str(WORK), "-run", "r", "main", "go", "-s", "init", "stop"]
    out["SBCL"] = ["sbcl", "--script", str(WORK / "r.lisp")]
    return out


def keys() -> dict[str, tuple[list[str], np.ndarray]]:
    """Return each runtime's key names and keys at the in-book seeds, plus its default state where it has one."""
    ss = seeds()
    out = {}
    for rt, cmd in build().items():
        if rt.startswith("Haskell"):
            lines = [(label, str(_signed(s, bits=64))) for label, s in ss]
        elif rt.startswith("OCaml"):
            lines = [("default", "default"), *((label, str(_signed(s, bits=63))) for label, s in ss)]
        else:
            lines = [("default", "default"), *((label, str(s)) for label, s in ss)]
        res = subprocess.run(cmd, input="\n".join(v for _, v in lines) + "\n", capture_output=True, text=True,
                             check=True)  # fmt: skip
        rows = [list(map(int, ln.split())) for ln in res.stdout.splitlines() if ln.strip()]
        names = [f"{rt} {label} {m}" for label, _ in lines for m in ("int", "floor(29x)")]
        if len(rows) != len(names) or any(len(r) != LENGTH for r in rows):
            raise SystemExit(f"{rt}: {len(rows)} rows for {len(names)} keys")
        out[rt] = (names, np.array(rows, dtype=np.int64))
    return out


def _beam(item: tuple[str, int, list[int], list[int], list[str], np.ndarray]) -> tuple[str, int, tuple, tuple]:
    src, i, c, cn, names, ks = item
    return src, i, search(c=c, names=names, ks=ks, model=d2.MODEL), search(c=cn, names=names, ks=ks, model=d2.MODEL)


def _plant(item: tuple[str, list[str], np.ndarray, int]) -> tuple[str, float]:
    src, names, ks, j = item
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=ks[j], off=0)
    return src, search(c=plant, names=names, ks=ks, model=HELD)[0]


def main() -> None:
    """Build every runtime's keys, run two plants each, then beam-search all keys on the heads."""
    t = time.time()
    ks = keys()
    print(f"python {sys.version.split()[0]}; seeds {len(seeds())}; keys { ({s: len(n) for s, (n, _) in ks.items()}) }")
    distinct = {s: len({tuple(r) for r in k}) for s, (_, k) in ks.items()}
    print(f"distinct keys {distinct}", flush=True)
    rng = np.random.default_rng(602)
    plants = [(s, n, k, int(j)) for s, (n, k) in ks.items() for j in rng.choice(len(n), size=2, replace=False)]
    jobs = [
        (s, i, list(c), list(cn), n[a : a + CHUNK], k[a : a + CHUNK])
        for s, (n, k) in ks.items()
        for i, c, cn in d2.CIPHERS
        for a in range(0, len(n), CHUNK)
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        ctrls = list(pool.map(_plant, plants))
        print(f"controls {[(s, round(v, 3)) for s, v in ctrls]}; found {sum(v >= d2.HIT for _, v in ctrls)} of 12")
        if os.environ.get("CONTROLS_ONLY"):
            return
        parts = list(pool.map(_beam, jobs))
    for src, (names, _) in ks.items():
        rows = []
        for i, _, _ in d2.CIPHERS:
            mine = [(r, n) for s, h, r, n in parts if s == src and h == i]
            real, null = max((r for r, _ in mine), key=lambda x: x[0]), max(n[0] for _, n in mine)
            rows.append((real[0], null, src, i, real[1]))
        k1.report(label=f"#602 {src} at in-book seeds ({len(names)} keys)", rows=rows,
                  ctrl=max(v for s, v in ctrls if s == src))  # fmt: skip
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
