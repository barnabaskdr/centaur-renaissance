"""Compare hand codes with the paper's labels and with a transparent lexicon baseline.
Arguments: ROOT   (the probe folder)"""

import csv
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
LEX = re.compile(
    r"\b(Brussels|Soros|migrant|migration|immigra|gender|liberal|progressive|globalist|the left|left-wing|radical|"
    r"mob|cancel culture|open society|invasion|replace|LGBT|woke|lobi|cinsiyetsiz|İslam düşmanlığı)",
    re.I,
)
rows = list(csv.DictReader((ROOT / "out" / "hand_codes.csv").open()))
out: list[dict] = []
for r in rows:
    txt = next((ROOT / "out" / "texts").glob(f"{int(r['i']):02d}-*.txt")).read_text()
    body = txt.split("\n\n", 1)[1]
    body = body.split("Related articles")[0]
    words = len(body.split())
    hits = len(LEX.findall(body))
    r["words"], r["lex_per_1k"] = words, round(1000 * hits / max(words, 1), 2)
    out.append(r)
known = [r for r in out if r["label"] != "random"]
print(
    "paper-cited items:",
    len(known),
    "hand HV=1:",
    sum(int(r["hv"]) for r in known),
    "hand SV=1:",
    sum(int(r["sv"]) for r in known),
)
rnd = [r for r in out if r["label"] == "random"]
for leader in ["orban", "trump", "erdogan", "putin"]:
    g = [r for r in rnd if r["leader"] == leader]
    print(f"random {leader}: n={len(g)} SV={sum(int(r['sv']) for r in g)} HV={sum(int(r['hv']) for r in g)}")
print("i leader label hv words lex_per_1k")
for r in sorted(out, key=lambda r: -r["lex_per_1k"]):
    print(r["i"], r["leader"], r["label"], r["hv"], r["words"], r["lex_per_1k"])
thr = 1.0
tp = sum(1 for r in out if r["lex_per_1k"] >= thr and r["hv"] == "1")
fp = sum(1 for r in out if r["lex_per_1k"] >= thr and r["hv"] == "0")
fn = sum(1 for r in out if r["lex_per_1k"] < thr and r["hv"] == "1")
tn = len(out) - tp - fp - fn
po = (tp + tn) / len(out)
pa = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / len(out) ** 2
print(
    f"lexicon >= {thr}/1k words vs hand HV: tp={tp} fp={fp} fn={fn} tn={tn} agreement={po:.2f} kappa={(po - pa) / (1 - pa):.2f}"
)
