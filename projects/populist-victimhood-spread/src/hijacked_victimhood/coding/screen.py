"""Print keyword-screened paragraphs of the given sample texts, numbered, for hand coding.
Arguments: FILE …"""

import re
import sys

KW = re.compile(
    r"victim|threat|attack|enem|Brussels|Soros|migra|immigra|replace|elite|oppress|destroy|gender|liberal|the left|"
    r"globalis|radical|mob|cancel|Christian|sovereign|dictat|mağdur|zulüm|saldırı|terör|batı|islamofobi|göç|emperyal|"
    r"sömür|NATO|West|Nazi|russophob|torn|Great Power|Trianon|suffer|harm|danger|invasion|occup|humiliat|hate|persecut|rig|stolen|tarih|düşman|haçlı|kuşat",
    re.I,
)
for f in sys.argv[1:]:
    with open(f) as fh:
        paras = fh.read().split("\n\n")
    print("=====", f, paras[0])
    for n, p in enumerate(paras[1:], 1):
        if KW.search(p):
            print(f"[{n}] {p}\n")
