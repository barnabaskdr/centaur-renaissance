"""Tally hand labels against the snippet documents, per storm."""

import collections
import json
import sys

with open(sys.argv[1]) as fh:
    rows = json.load(fh)
with open(sys.argv[2]) as fh:
    lab = json.load(fh)
by = {"1872": lab["labels"], "1882": lab["labels_1882"], "1921": lab["labels_1921"]}
for y, s in by.items():
    docs = [r for r in rows if r["date"].startswith(y)]
    if not len(docs) == len(s):
        raise ValueError((y, len(docs), len(s)))
    c = collections.Counter(s)
    print(y, "docs", len(docs), dict(sorted(c.items())), "local share %.0f%%" % (100 * c["L"] / len(s)))
