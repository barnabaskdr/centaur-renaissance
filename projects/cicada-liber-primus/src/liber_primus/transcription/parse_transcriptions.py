"""Parse both transcriptions, count segments, pages and runes, and measure agreement between the two sources."""

import difflib
import hashlib
import subprocess

from liber_primus.core import gematria as lp

for repo in ("iddqd", "cicada3301"):
    head = subprocess.run(
        ["git", "-C", str(lp.RAW / repo), "log", "-1", "--format=%H %ci"], capture_output=True, text=True
    )
    print(f"{repo}: {head.stdout.strip()}")
for f in (lp.IDDQD, lp.SCREAM, lp.TRANSLATION):
    print(f"sha256 {hashlib.sha256(f.read_bytes()).hexdigest()} {f.stat().st_size} B {f.relative_to(lp.HERE)}")

segs = lp.segments()
print(f"segments: {len(segs)}")
tot_unsolved_pages = tot_unsolved_runes = 0
for i, (words, pages) in enumerate(segs):
    n = sum(len(w) for w in words)
    status = lp.KNOWN[i].name if i in lp.KNOWN else "unsolved"
    flat = [r for w in words for r in w]
    print(f"seg {i:2d} pages {pages:2d} words {len(words):4d} runes {n:5d} ioc {lp.ioc(flat):.3f} method {status}")
    if i in lp.UNSOLVED:
        tot_unsolved_pages += pages
        tot_unsolved_runes += n
print(f"unsolved segments 7-15: pages {tot_unsolved_pages}, runes {tot_unsolved_runes}")
print(f"all pages (iddqd '%'): {sum(p for _, p in segs)}")

a = [r for w, _ in segs for ww in w for r in ww]
b = lp.scream_stream()
print(f"rune stream lengths: iddqd {len(a)}, scream314 {len(b)}")
sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
match = sum(m.size for m in sm.get_matching_blocks())
print(f"matching runes: {match} ({match / len(a):.4%} of iddqd, {match / len(b):.4%} of scream314)")
ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
print(f"non-equal opcodes: {len(ops)}")
for tag, i1, i2, j1, j2 in ops[:25]:
    print(f"  {tag} iddqd[{i1}:{i2}]={lp.latin(a[i1:i2])[:40]!r} scream[{j1}:{j2}]={lp.latin(b[j1:j2])[:40]!r}")
