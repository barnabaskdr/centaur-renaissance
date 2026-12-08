"""Draw a seeded sample of press hits the model coded and write a blind recoding page (paper, issue and page only) plus
its key, so a human recode gives the human-model agreement the 2026-11-29 cold read asked for; score reads his CSV.
Usage: coder_agreement.py page|page2 | score CSV | score2 CSV (from the probe folder; page2 is the 2026-12-08 redraw)"""

import base64
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from scipy import stats

OUT = Path("out")
SEED, PER_KIND = 20261129, 30
SEED2, STRUCK2, DECOYS2 = 20261208, 60, 15  # second draw, frozen in probe.md 2026-12-08; decoys keep it blind
KEPT, STRUCK = {"event", "placed"}, {"rejected", "not-event"}
WORDS = 'meteor OR tűzgömb OR tűzgolyó OR "égi tünemény" OR hullócsillag'


def _issue(paper: str, *, when: str, file: str) -> tuple[str, str]:
    m = re.match(r"(.*?)\s+((?:\d{4}-)?\d{2}-\d{2})\b", paper)
    if not m:
        return paper, ""
    name, d = m.group(1).strip(), m.group(2)
    if len(d) == 5:
        year = int(re.findall(r"\d{4}", when + " " + file)[0])  # the pass-1 file name always carries the year
        ev = re.search(r"\d{4}-(\d{2})", when)
        d = f"{year + (1 if ev and int(d[:2]) < int(ev.group(1)) else 0)}-{d}"
    return name, d


def _search(day: str) -> str:
    q = f"TEXT=({WORDS}) AND DATE=({day}--{day})"
    lst = base64.b64encode(json.dumps({"query": q, "sort": "DATE"}).encode()).decode()
    return f"https://adt.arcanum.com/hu/search/results/?list={lst}&per_page=100&page=1"


def _hits() -> list[dict[str, str]]:
    rows = []
    for p in sorted(OUT.glob("fireball_1*_pass1.tsv")):
        with p.open(encoding="utf-8", newline="") as fh:
            rows += [dict(r, file=p.name) for r in csv.DictReader(fh, delimiter="\t") if r.get("papers")]
    return rows


def _dated() -> list[dict[str, str]]:
    return [r for r in _hits() if _issue(paper=r["papers"].split(";")[0].strip(), when=r["when"], file=r["file"])[1]]


def _first_draw(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    rng = random.Random(SEED)
    sample = rng.sample([r for r in rows if r["kind"] in KEPT], PER_KIND)
    sample += rng.sample([r for r in rows if r["kind"] in STRUCK], PER_KIND)
    rng.shuffle(sample)
    return sample


def _write(*, sample: list[dict[str, str]], prefix: str, name: str, store: str) -> None:
    items = []
    for i, r in enumerate(sample):
        paper, day = _issue(paper=r["papers"].split(";")[0].strip(), when=r["when"], file=r["file"])
        items.append({"id": f"{prefix}{i:02d}", "papers": paper, "when": day, "url": _search(day)})
    with (OUT / f"{name}_key.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "model", "file", "place", "when"])
        w.writerows([i["id"], "event" if r["kind"] in KEPT else "not", r["file"], r["place"], r["when"]] for i, r in
                    zip(items, sample, strict=True))  # fmt: skip
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", data).replace("'fbrec2'", f"'{store}'").replace("__N__", str(len(items)))
    (OUT / f"{name}.html").write_text(html, encoding="utf-8")
    print(f"wrote {len(items)} items to out/{name}.html and the key to out/{name}_key.tsv")


def page() -> None:
    """Write out/agreement.html and out/agreement_key.tsv from a seeded, kind-balanced sample."""
    _write(sample=_first_draw(_dated()), prefix="h", name="agreement", store="fbrec2")


def page2() -> None:
    """Write out/agreement2.html: a fresh seeded draw of struck rows plus kept decoys, none from the first draw."""
    rows = _dated()
    seen = {id(r) for r in _first_draw(rows)}
    rng = random.Random(SEED2)
    sample = rng.sample([r for r in rows if r["kind"] in STRUCK and id(r) not in seen], STRUCK2)
    sample += rng.sample([r for r in rows if r["kind"] in KEPT and id(r) not in seen], DECOYS2)
    rng.shuffle(sample)
    _write(sample=sample, prefix="k", name="agreement2", store="fbrec3")


def score2() -> None:
    """Print the second draw's and the pooled struck-row miss share with exact 95% intervals."""
    with open(OUT / "agreement2_key.tsv") as fh:
        key = {r["id"]: r["model"] for r in csv.DictReader(fh, delimiter="\t")}
    with open(sys.argv[2]) as fh:
        his = {r["id"]: r["event"] for r in csv.DictReader(fh) if r["event"] in ("event", "not")}
    struck = [i for i in his if key[i] == "not"]
    found = sum(his[i] == "event" for i in struck)
    decoys = [i for i in his if key[i] == "event"]
    print(f"decoys (model kept) read as events: {sum(his[i] == 'event' for i in decoys)} of {len(decoys)}")
    first_found, first_n = 4, 30  # agreement_score.log, first draw's struck rows
    for label, k, n in (("second draw", found, len(struck)), ("pooled", found + first_found, len(struck) + first_n)):
        lo, hi = stats.binomtest(k, n).proportion_ci(confidence_level=0.95)
        print(f"{label}: struck rows read as domestic events {k} of {n} ({k / n:.2f}, 95% CI {lo:.2f}-{hi:.2f})")


# Kept items whose place lies outside present-day Hungary (agreement_key.tsv's place, seed 20261129); the recode
# judged against today's borders, the paper's primary count, while the model kept the historic kingdom.
OUTSIDE_TODAY = {"h04", "h09", "h17", "h20", "h21", "h26", "h30", "h41", "h42", "h46", "h56"}


def score() -> None:
    """Print raw agreement and Cohen's kappa between the model's verdicts and the human CSV."""
    with open(OUT / "agreement_key.tsv") as fh:
        key = {r["id"]: r["model"] for r in csv.DictReader(fh, delimiter="\t")}
    with open(sys.argv[2]) as fh:
        his = {r["id"]: r["event"] for r in csv.DictReader(fh) if r["event"] in ("event", "not")}
    for scope, outside in (("historic kingdom", set()), ("today's Hungary", OUTSIDE_TODAY)):
        pairs = [("not" if i in outside else key[i], v) for i, v in his.items()]
        n = len(pairs)
        po = sum(a == b for a, b in pairs) / n
        pe = sum((sum(a == k for a, _ in pairs) / n) * (sum(b == k for _, b in pairs) / n) for k in ("event", "not"))
        print(f"model scope {scope}: items {n}; agreement {po:.2f}; kappa {(po - pe) / (1 - pe):.2f}")
        for k in ("event", "not"):
            print(f"  model {k}: human event {sum(a == k and b == 'event' for a, b in pairs)}, "
                  f"human not {sum(a == k and b == 'not' for a, b in pairs)}")  # fmt: skip
        print("  disagreements: " + " ".join(i for (i, _), (a, b) in zip(his.items(), pairs, strict=True) if a != b))
    struck = [i for i, v in his.items() if key[i] == "not"]
    found = sum(his[i] == "event" for i in struck)
    lo, hi = stats.binomtest(found, len(struck)).proportion_ci(confidence_level=0.95)
    kinds = Counter(r["kind"] for r in _hits())
    dated = [r for r in _dated() if r["kind"] in STRUCK]  # the frame page() sampled: struck rows with an issue date
    frame = len(dated)
    print(
        f"struck rows read as domestic events by the human: {found} of {len(struck)} ({found / len(struck):.2f}, "
        f"95% CI {lo:.2f}-{hi:.2f}); dated struck frame {frame} of {sum(kinds[k] for k in STRUCK)} struck rows, "
        f"so about {lo * frame:.0f}-{hi * frame:.0f} rows"
    )
    print("  frame decades: " + ", ".join(sorted({r["file"][9:12] + "0s" for r in dated})))
    outside = [(k, n) for k, n in kinds.most_common() if k not in KEPT | STRUCK]
    print(f"  row kinds outside the sampling frame ({sum(n for _, n in outside)}): "
          + ", ".join(f"{k} {n}" for k, n in outside))  # fmt: skip
    with open(sys.argv[2]) as fh:
        for r in csv.DictReader(fh):
            if r.get("date") or r.get("comment") or r.get("sighting") or r.get("place"):
                print(f"{r['id']} ({key.get(r['id'], '?')}): sighting {r.get('sighting') or '-'}; place "
                      f"{r.get('place') or '-'}; issue {r.get('date') or '-'}; {r.get('comment', '')}")  # fmt: skip


TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Fireball recode</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
:root{--bg:#fafaf7;--ink:#191919;--mute:#666;--line:#ddd;--card:#fff;--acc:#257de0;--ok:#2e7d32;--no:#c62828}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--ink:#eee;--mute:#aaa;--line:#333;--card:#1f1f1f}}
body{background:var(--bg);color:var(--ink);font:16px/1.55 system-ui;margin:0 auto;max-width:860px;padding:16px}
p,li{text-align:justify;hyphens:auto}h2{margin-top:28px}.m{color:var(--mute)}a{color:var(--acc)}
.box{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:12px 0}
.it{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:12px 0}
.it.done{border-left:5px solid var(--ok)}.it h3{margin:0 0 6px;font-size:17px}
.q{margin:10px 0 4px;font-weight:600}label{display:inline-block;margin:2px 16px 2px 0}
input[type=text],textarea{width:100%;box-sizing:border-box;font:inherit;background:var(--bg);color:var(--ink);
border:1px solid var(--line);border-radius:4px;padding:4px 6px}button{font:inherit;padding:8px 16px}
code{background:var(--line);padding:0 4px;border-radius:3px}.bar{position:sticky;top:0;background:var(--bg);
padding:8px 0;border-bottom:1px solid var(--line);z-index:1}td,th{padding:4px 8px;vertical-align:top;text-align:left}
table{border-collapse:collapse}tr+tr td{border-top:1px solid var(--line)}</style></head><body lang="en">
<h1>Fireball recode: __N__ newspaper items</h1>

<div class="box"><b>What this is for.</b> The fireball paper counts bright meteors ("fireballs") that old Hungarian
newspapers reported between 1870 and 1939. A model read thousands of newspaper hits and decided, for each one,
whether it reports a real fireball seen in Hungary. A referee asked the obvious question: <i>would a human reading
the same items agree with the model?</i> You are that human. You read __N__ items picked at random, some that the model
kept and some that it threw out, and decide each one yourself. The model's answers are hidden, so you cannot be
nudged. Afterwards I compare your answers with the model's: the share you agree on, and Cohen's kappa (agreement
corrected for luck), go into the paper. Expect about 2 to 3 minutes an item, two to three hours in all; you can stop and come
back, since everything is saved in this browser.</div>

<h2>How to do one item</h2>
<ol>
<li>Log in to Arcanum (adt.arcanum.com) in this browser first.</li>
<li>Click <b>"Open in Arcanum"</b> on the item. It searches every newspaper issue of that one day for the meteor
words below. Look for the paper named on the item in the result list and open it. The search words are highlighted
on the page.</li>
<li>Read the short piece around the highlighted word, usually a few lines in the news column.</li>
<li>Answer the questions under the item. Only the first one is required.</li>
</ol>

<h2>When does an item count?</h2>
<p>Mark <b>"Yes, counts"</b> only when all four hold:</p>
<table>
<tr><td>1.</td><td><b>Something bright crossed the sky</b>: a meteor, fireball or "shooting star" that people saw
fly, often with a trail, colours, sparks, or a bang after it.</td></tr>
<tr><td>2.</td><td><b>It names a place</b> where it was seen (a town or village), and that place lies <b>inside
today's Hungary</b>. Many towns in these papers are now in another country, which does <i>not</i> count:
Kolozsvár (Cluj), Nagyvárad (Oradea), Temesvár (Timișoara), Arad, Marosvásárhely, Brassó, Pozsony (Bratislava),
Kassa (Košice), Szabadka (Subotica), Újvidék (Novi Sad), Zágráb (Zagreb), Ungvár (Uzhhorod) and their regions.
When unsure, type the place into a map.</td></tr>
<tr><td>3.</td><td><b>It gives a date</b>, at least the month ("on the evening of the 14th", "last Tuesday", "in
August"). "Last night" in a dated issue counts too, since the issue gives the day.</td></tr>
<tr><td>4.</td><td><b>It is not ball lightning.</b> Ball lightning is a glowing ball during a thunderstorm. Signs:
storm, thunder or lightning words, the ball entering a house or room, rolling along the ground, lasting minutes.
</td></tr></table>
<p>Mark <b>"No"</b> when any of the four fails: the piece is about a meteor abroad, a meteorite in a museum, an
astronomy lecture, a poem, an advertisement, ball lightning, or it gives no place or no date. Mark <b>"Cannot
find it"</b> when no meteor piece turns up in that paper on that day.</p>

<div class="box"><b>Hungarian words to look for.</b>
Meteor: <code>meteor</code>, <code>tűzgömb</code> (fireball), <code>tűzgolyó</code> (fire ball),
<code>hullócsillag</code> (shooting star), <code>égi tünemény</code> (sky phenomenon), <code>bolida</code>.
Ball lightning signs: <code>gömbvillám</code> (ball lightning), <code>villám</code> (lightning),
<code>zivatar</code> (thunderstorm), <code>mennydörgés</code> (thunder), <code>vihar</code> (storm),
<code>begurult</code> (rolled in), <code>a szobába</code> (into the room).
Dates: <code>tegnap este</code> (last evening), <code>e hó 14-én</code> (on the 14th of this month).</div>

<p class="m"><b>What is interesting.</b> Look out for pieces naming several towns that saw the same fireball:
those are the events whose path can be worked out, and one of them points to where the 1914 Kisvarsány meteorite
fell. A piece saying stones were found after a fireball is the rarest and most valuable kind; note it in the
comment.</p>

<div class="bar"><b id="n"></b> &nbsp; <button id="dl">Download CSV when done</button>
<span class="m">then tell Claude where the file is</span></div>
<div id="list"></div>
<script id="d" type="application/json">__DATA__</script>
<script>
const items=JSON.parse(document.getElementById('d').textContent);
let s={};try{s=JSON.parse(localStorage.getItem('fbrec2')||'{}')}catch(e){}
for(const k in s){if(typeof s[k]==='string')s[k]={event:s[k]}}
const L=document.getElementById('list'),esc=v=>String(v).replace(/[&<>"]/g,c=>'&#'+c.charCodeAt(0)+';'),
q=v=>'"'+String(v||'').replace(/"/g,'""')+'"',
V=[['event','Yes, counts'],['not','No'],['unsure','Cannot find it']];
function save(){try{localStorage.setItem('fbrec2',JSON.stringify(s))}catch(e){}
const n=items.filter(i=>(s[i.id]||{}).event).length;document.getElementById('n').textContent=n+' of '+items.length+
' answered';for(const i of items){const el=document.getElementById('it-'+i.id);
if(el)el.classList.toggle('done',!!(s[i.id]||{}).event)}}
items.forEach((it,k)=>{const d=document.createElement('div');d.className='it';d.id='it-'+it.id;const m=s[it.id]||{};
d.innerHTML='<h3>'+(k+1)+'. '+esc(it.papers)+', issue of '+esc(it.when)+'</h3>'+
'<a target="_blank" rel="noopener" href="'+esc(it.url)+'">Open in Arcanum</a> <span class="m">(that day\\'s issues '+
'with a meteor word)</span>'+
'<div class="q">Does it report a fireball seen in today\\'s Hungary, with a place and a date, not ball lightning?</div>'+
V.map(([v,t])=>'<label><input type="radio" name="'+it.id+'" value="'+v+'"'+(m.event===v?' checked':'')+'> '+t+
'</label>').join('')+
'<div class="q">Optional</div><label style="display:block">Sighting date the piece gives '+
'<input type="text" data-k="sighting" placeholder="e.g. 1905-06-11 evening, or just June"></label>'+
'<label style="display:block">Places it names <input type="text" data-k="place" placeholder="e.g. Szeged, Makó">'+
'</label><label style="display:block">Found it in a different issue? That issue\\'s date '+
'<input type="text" data-k="date" placeholder="YYYY-MM-DD"></label>'+
'<label style="display:block">Comment <textarea data-k="comment" rows="2" '+
'placeholder="anything odd, e.g. stones found, several towns, unsure about the place"></textarea></label>';
for(const el of d.querySelectorAll('[data-k]'))el.value=m[el.dataset.k]||'';
d.addEventListener('input',e=>{const r=s[it.id]=s[it.id]||{};
if(e.target.type==='radio')r.event=e.target.value;else r[e.target.dataset.k]=e.target.value;save()});
L.appendChild(d)});
save();document.getElementById('dl').onclick=()=>{const c='id,event,sighting,place,date,comment\\n'+
items.map(i=>{const r=s[i.id]||{};return [i.id,r.event||'',q(r.sighting),q(r.place),r.date||'',q(r.comment)].join(',')})
.join('\\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([c],{type:'text/csv'}));
a.download='fireball_recode.csv';a.click()};
</script></body></html>"""


if __name__ == "__main__":
    {"page": page, "page2": page2, "score": score, "score2": score2}[sys.argv[1]]()
