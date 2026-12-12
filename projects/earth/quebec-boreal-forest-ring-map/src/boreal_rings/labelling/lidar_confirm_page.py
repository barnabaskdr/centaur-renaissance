"""Build the lidar confirm-or-overturn page: per Figure 4 dot, the smoothed canopy view and the raw canopy-height colour
view (2.5 km, 1000 px each, 2.5 m/px) with Claude's ring calls drawn on; the author only changes what he disputes.
Usage: lidar_confirm_page.py LABELS_JSON OUTDIR [sat] [csv=NAME] (sat: satellite pair; NAME: export, e.g.
ring-siberia-1). Labels: {dot: {"verdict": ring|none|unsure|nodata, "rings": [[px, py, r_px]]}}.

"""

import csv
import json
import os
import re
import sys

from PIL import Image

HALF_KM, N = 1.25, 1000
labels_path, out = sys.argv[1], sys.argv[2]
sat = "sat" in sys.argv[3:]
outside = "outside" in sys.argv[3:]  # outside: blind, with a guide for a labeller new to the project
blind = sat or outside or "blind" in sys.argv[3:]  # blind: no coordinates or literature dots shown
csv_name = next(
    (a[4:] for a in sys.argv[3:] if a.startswith("csv=")), f"ring-{os.path.basename(os.path.normpath(out))}"
)
left, right = ("data/sat-alt", "data/sat") if sat else ("data/lidar-h", "data/lidar")
SAT_LEGEND = """<li><b>Left image:</b> an older satellite capture of the same square from Esri's archive (another year or season,
sometimes snow), picked as the sharp one least like the right image. A ring is a thin circle of a different tone, often
100–300 m across. Wide dark or light blobs are bogs, clear-cuts or water.</li>
<li><b>Right image:</b> today's Esri World Imagery photo.</li>
"""
OUTSIDE_GUIDE = """<div class="lg"><b>What to do.</b> Each view is a 2.5 km square of boreal forest in western Quebec, north
up, from the province's 1 m lidar. Mark every forest ring you see: a closed circle, roughly 50–800 m across, of lower or
sparser trees than the forest just inside and just outside it. Some views hold several rings and many hold none; the
order is shuffled.
<ul>
<li><b>Left image:</b> smoothed canopy height. Tall forest is light, open ground dark; a ring is a thin <b>dark
circle</b>. Wide dark blobs are bogs, clear-cuts or water, not rings.</li>
<li><b>Right image:</b> raw canopy height. White is open ground; grey, then orange, then pink are taller trees. A ring is
a thin white or grey circle.</li>
<li><b>To mark a ring</b>, click its centre, move to its edge and click again (click twice in place for the default size; Esc
cancels), or drag from centre to edge. Click a ring
again to remove it. Hold <b>Space</b> or press <b>H</b> to see under your circles.</li>
<li><b>No ring</b> or <b>Unsure</b> settles a whole view; <b>Looks right ✓</b> records the view as done with the rings
you drew (or none). ↓ or → goes to the next view.</li>
</ul>
Your marks are saved in this browser, so you can stop and come back. At the end press <b>Download CSV</b> and send the
file back.</div>
"""
os.makedirs(f"{out}/img", exist_ok=True)
labels = json.load(open(labels_path))
dots = {r["dot"]: r for r in csv.DictReader(open("data/priors.csv"))}
for f in (
    "data/new-views.json",
    "data/new-views-r3.json",
    "data/new-views-r3b.json",
    "data/new-views-field.json",
    "data/new-views-patch2.json",
    "data/new-views-meta.json",
    "data/new-views-r4.json",
    "data/new-views-r5.json",
    "data/new-views-siberia.json",
    "data/new-views-siberia2.json",
    "data/new-views-siberia3.json",
    "data/new-views-siberia4.json",
    "data/new-views-karelia.json",
    "data/new-views-karelia-k012.json",
    "data/new-views-estonia.json",
    "data/new-views-finland.json",
    "data/new-views-sweden.json",
    "data/new-views-relabel.json",
    "data/new-views-replica.json",
    "data/new-views-district.json",
    "data/new-views-district-band.json",
    "data/new-views-fixed.json",
):  # off-dot rounds
    dots |= {v["view"]: v for v in json.load(open(f))}
views: list[dict] = []
for dot in sorted(labels):
    lab, r = labels[dot], dots[dot]
    if lab["verdict"] != "nodata":
        Image.open(f"{left}/{dot}.png").convert("RGB" if sat else "L").save(f"{out}/img/{dot}h.jpg", quality=88)
        Image.open(f"{right}/{dot}.png").convert("RGB").save(f"{out}/img/{dot}c.jpg", quality=85)
    views.append({"dot": dot, "lat": float(r["lat"]), "lon": float(r["lon"]), **lab})
order = {"ring": 0, "unsure": 1, "none": 2, "nodata": 3}
views.sort(key=lambda v: (order[v["verdict"]], v["dot"]))

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>%CSV%</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6b66;--line:#e2dfd8;--acc:#2f6f5e;--you:#c2410c}
@media (prefers-color-scheme:dark){:root{--bg:#191917;--fg:#ecebe6;--mut:#a3a29c;--line:#34332f;--acc:#7cc4ad;--you:#fb923c}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1800px;padding:16px}
.f{border-top:1px solid var(--line);padding:12px 0} .m{color:var(--mut)} .row{display:flex;gap:8px;user-select:none;-webkit-user-select:none}
.w{position:relative;flex:1;aspect-ratio:1} .w img{width:100%;height:100%;display:block;cursor:crosshair}
.k{position:absolute;border:2px solid #22c55e;border-radius:50%;transform:translate(-50%,-50%);cursor:pointer}
.k.you{border-color:#f97316} .k.maybe{border:2px dashed #facc15} .d{position:absolute;left:50%;top:50%;width:8px;height:8px;margin:-4px;
background:#e879f9;border-radius:50%;pointer-events:none}
button{margin:6px 6px 0 0;padding:5px 10px;border:1px solid var(--line);background:none;color:var(--fg);border-radius:6px}
button.on{background:var(--acc);color:var(--bg)} .ch{color:var(--you);font-weight:600}
.hide .k,.hide .d,.peek .k,.peek .d{display:none} .k:hover{border-color:rgba(255,255,255,.25)!important} .hidedone .f.done{display:none} .lg{color:var(--mut)} .lg b{color:var(--fg)} .lg ul{margin:4px 0 10px;padding-left:20px}
.sw{display:inline-block;width:14px;height:14px;border-radius:50%;vertical-align:-2px} .sw.dot{width:8px;height:8px;background:#e879f9;margin:0 3px}
#bar{position:sticky;top:0;background:var(--bg);padding:8px 0;z-index:2}
</style></head><body><div id="bar"><b>Ring calls, %N% dots</b> · <span id="sum"></span> ·
<button id="tg">Hide circles (H)</button> <button id="hd">Hide done</button> <button id="csv">Download CSV</button></div>
<div class="lg"><b>How to read each view</b> (2.5 km square around one dot, north up)
<ul>
<li><b>Left image:</b> smoothed lidar canopy height. Tall forest is light, open ground is dark. A ring is a thin
<b>dark circle</b>, often 100–300 m across, with lighter forest inside and outside it. Wide dark blobs are bogs,
clear-cuts or water, not rings.</li>
<li><b>Right image:</b> the same area as the raw lidar canopy-height map. White is open ground; grey, then orange, then
pink are taller and taller trees. A ring shows as a thin white or grey circle. (The orange and pink here are tree
heights, not markers.)</li>
</ul>
<b>Markers drawn on both images</b>
<ul>
<li><span class="sw" style="border:2px solid #22c55e"></span> <b>Green circle:</b> a ring Claude is calling. It counts
unless you click it to remove it.</li>
<li><span class="sw" style="border:2px dashed #facc15"></span> <b>Yellow dashed circle:</b> a possible ring Claude was
unsure about. It does not count unless you click it to accept it, which turns it into a counted ring.</li>
<li><span class="sw" style="border:2px solid #f97316"></span> <b>Orange circle:</b> a ring you added or accepted
(click a ring's centre, move to its edge and click again; click twice in place for the default size).</li>
<li><span class="sw dot"></span> <b>Pink dot</b> (centre of the view): where the 1999 map (Figure 4; Figure 5 for
Ontario o-views) puts a ring; on an Ontario view it sits on a Figure 5 dot only for the centre view of its 3×3 block.
It is only a rough position, often 0.5–1 km off, and is not a call by anyone.</li>
</ul>
<b>Status line and buttons</b>: "Claude: ring (2) · confirmed" means you have not changed this view, which counts as
agreeing. Once you change anything it shows "you: …" in orange. <b>No ring</b> and <b>Unsure</b> overrule the whole view;
<b>Back to Claude's</b> undoes your changes there. Hold <b>Space</b> to see under every marker, or hover one to fade it. <b>Hide circles</b> in the top bar (or the H key) hides every marker
so you can see what is under them; press again to bring them back. Views are sorted: Claude's rings first, then
unsure, none, no lidar. A view is <b>done</b> once you change it or press <b>Looks right</b> (which records the view as reviewed: its green rings are the rings, and with none it is empty); <b>Hide done</b> (off at the start) leaves only the rest. Your marks are saved in this browser; press <b>Download CSV</b> at the end. ↓ or → goes to the next view, ↑ or ← to the previous one.</div>
<div id="list"></div>
<script>
const V=%VIEWS%,HK=%HALF%,N=%NPX%,K='ringconfirm-v2:%OUT%';let s={};try{s=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}
const sure=rs=>rs.filter(r=>r[3]!=='maybe');const cur=v=>s[v.dot]||{verdict:v.verdict,rings:v.rings,mine:true};
function save(){try{localStorage.setItem(K,JSON.stringify(s))}catch(e){}}
const DK='ringconfirm-done-v2';let dn={};try{dn=JSON.parse(localStorage.getItem(DK)||'{}')}catch(e){}
function mark(dot){if(dn[dot])return;dn[dot]=1;try{localStorage.setItem(DK,JSON.stringify(dn))}catch(e){}const el=document.getElementById(dot);if(el)el.classList.add('done');const v=V.find(x=>x.dot===dot);if(v)draw(v);sum()}
function set(v,st){st.mine=false;s[v.dot]=st;save();mark(v.dot);draw(v);sum()}
function draw(v){const el=document.getElementById(v.dot),c=cur(v);
 el.querySelector('.st').innerHTML=`${v.his?'you, first pass':'Claude'}: ${v.verdict}${sure(v.rings).length?' ('+sure(v.rings).length+')':''}`+
 (c.mine?' · confirmed':` · <span class="ch">you: ${c.verdict}${sure(c.rings).length?' ('+sure(c.rings).length+')':''}</span>`);
 el.querySelectorAll('button').forEach(b=>b.classList.toggle('on',(!c.mine&&b.dataset.v===c.verdict)||(b.dataset.v==='ok'&&!!dn[v.dot])));
 el.querySelectorAll('.w').forEach(w=>{w.querySelectorAll('.k').forEach(k=>k.remove());
  c.rings.forEach((r,i)=>{const k=document.createElement('div');k.className='k'+(r[3]==='maybe'?' maybe':c.mine?'':' you');
   const p=100/N;k.style.left=r[0]*p+'%';k.style.top=r[1]*p+'%';k.style.width=k.style.height=2*r[2]*p+'%';
   k.onclick=e=>{e.stopPropagation();const rs=r[3]==='maybe'?c.rings.map((q,j)=>j===i?q.slice(0,3):q):
    c.rings.filter((_,j)=>j!==i);set(v,{verdict:sure(rs).length?'ring':'none',rings:rs})};w.appendChild(k)})})}
function sum(){let ch=0,rg=0;V.forEach(v=>{const c=cur(v);if(!c.mine)ch++;rg+=sure(c.rings).length});
 const left=V.filter(v=>!dn[v.dot]&&cur(v).mine).length;document.getElementById('sum').textContent=`${rg} rings, ${ch} views changed by you, ${left} left to look at`}
const L=document.getElementById('list');
V.forEach(v=>{const d=document.createElement('div');d.className='f';d.id=v.dot;
 const img=v.verdict==='nodata'?'<p class="m">No lidar coverage here.</p>':
  `<div class="row"><div class="w"><img src="img/${v.dot}h.jpg" loading="lazy"><div class="d"></div></div>
   <div class="w"><img src="img/${v.dot}c.jpg" loading="lazy"><div class="d"></div></div></div>`;
 d.innerHTML=`<b>${v.dot}</b> <span class="m">${v.lat.toFixed(4)}, ${v.lon.toFixed(4)}</span> · <span class="st"></span>${img}
  <button data-v="none">No ring</button><button data-v="unsure">Unsure</button><button data-v="ok">Looks right ✓</button><button data-v="reset">Back to Claude's</button>`;
 L.appendChild(d);
 let sizing=false;d.querySelectorAll('.w img').forEach(im=>{im.draggable=false;im.onmousedown=e=>{e.preventDefault();if(sizing)return;
  const b=im.getBoundingClientRect(),px=q=>Math.round(q*N/b.width),x=px(e.clientX-b.left),y=px(e.clientY-b.top);
  const g=document.createElement('div');g.className='k you';g.style.left=x*100/N+'%';g.style.top=y*100/N+'%';
  im.parentNode.appendChild(g);let r=30;const size=()=>{g.style.width=g.style.height=2*r*100/N+'%'};size();
  // A drag's size freezes on release; a press or held move within 200 ms resumes it, as trackpads glitch mid-drag.
  let moved=false,armed=false,t=0;sizing=true;const eat=c=>c.stopPropagation();document.addEventListener('click',eat,true);
  const mv=m=>{if(t&&moved&&!(m.buttons&1))return;const dd=px(Math.hypot(m.clientX-e.clientX,m.clientY-e.clientY));if(dd>=6)moved=true;r=dd<6?30:dd;size();
   if(t&&(m.buttons&1)){clearTimeout(t);t=0}};
  const off=held=>{clearTimeout(t);for(const[k,f,c]of L4)document.removeEventListener(k,f,c);g.remove();sizing=false;
   const drop=()=>setTimeout(()=>document.removeEventListener('click',eat,true));
   if(held)document.addEventListener('mouseup',drop,{capture:true,once:true});else drop()};
  const add=held=>{off(held);const c=cur(v);set(v,{verdict:'ring',rings:[...c.rings,[x,y,r]]})};
  const pr=f=>{f.preventDefault();f.stopPropagation();if(t){clearTimeout(t);t=0}else if(armed)add(true)};
  const up=()=>{if(armed)return;clearTimeout(t);t=setTimeout(()=>{t=0;if(moved)add(false);else armed=true},200)};
  const esc=k=>{if(k.key==='Escape')off(false)};
  const L4=[['mousemove',mv,false],['mousedown',pr,true],['mouseup',up,false],['keydown',esc,false]];
  for(const[k,f,c]of L4)document.addEventListener(k,f,c)}});
 if(dn[v.dot]||s[v.dot])d.classList.add('done');
 d.querySelectorAll('button').forEach(b=>b.onclick=()=>{if(b.dataset.v==='ok'){mark(v.dot);return}
  if(b.dataset.v==='reset'){delete s[v.dot];save();draw(v);sum();return}
  set(v,{verdict:b.dataset.v,rings:[]})});draw(v)});
sum();
const tg=document.getElementById('tg');function flip(){const h=document.body.classList.toggle('hide');
 tg.textContent=(h?'Show':'Hide')+' circles (H)';tg.classList.toggle('on',h)}
tg.onclick=flip;const hd=document.getElementById('hd');hd.onclick=()=>hd.classList.toggle('on',document.body.classList.toggle('hidedone'));
function go(d){const vs=[...L.children].filter(x=>x.offsetParent!==null);if(!vs.length)return;
 let i=0;vs.forEach((x,j)=>{if(Math.abs(x.getBoundingClientRect().top)<Math.abs(vs[i].getBoundingClientRect().top))i=j});
 vs[Math.max(0,Math.min(vs.length-1,i+d))].scrollIntoView({block:'start'})}
document.addEventListener('keyup',e=>{if(e.key===' ')document.body.classList.remove('peek')});
document.addEventListener('keydown',e=>{if(e.key===' '){e.preventDefault();document.body.classList.add('peek')}if(e.key==='h'||e.key==='H')flip();
 const d={ArrowDown:1,ArrowRight:1,ArrowUp:-1,ArrowLeft:-1}[e.key];if(d){e.preventDefault();go(d)}});
document.getElementById('csv').onclick=()=>{const rows=[['dot','verdict','source','lon','lat','diameter_m','reviewed']];
 V.forEach(v=>{const c=cur(v),src=c.mine&&!v.his&&!dn[v.dot]?'claude':'barnabas',rv=dn[v.dot]||!c.mine?1:0,dl=HK/111.2,dx=HK/(111.2*Math.cos(v.lat*Math.PI/180));
  const rs=sure(c.rings);if(!rs.length)rows.push([v.dot,c.verdict,src,'','','',rv]);
  rs.forEach(r=>rows.push([v.dot,'ring',src,(v.lon+(2*r[0]/N-1)*dx).toFixed(5),(v.lat-(2*r[1]/N-1)*dl).toFixed(5),
   Math.round(2*r[2]*2*HK*1000/N),rv]))});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\\n')],
 {type:'text/csv'}));a.download='%CSV%.csv';a.click()};
</script></body></html>"""

html = (
    PAGE.replace("%N%", str(len(views)))
    .replace("%VIEWS%", json.dumps(views))
    .replace("%HALF%", str(HALF_KM))
    .replace("%NPX%", str(N))
    .replace("%CSV%", csv_name)
    .replace("%OUT%", os.path.basename(os.path.normpath(out)))  # file:// pages share one localStorage
)
if sat:
    html = re.sub(r"<li><b>Left image:</b>.*?not markers\.\)</li>\n", lambda _: SAT_LEGEND, html, count=1, flags=re.S)
    html = html.replace("No lidar coverage here.", "No imagery here.")
if blind:
    html = re.sub(r"<li><span class=\"sw dot\"></span>.*?not a call by anyone\.</li>\n", "", html, count=1, flags=re.S)
    html = html.replace('<span class="m">${v.lat.toFixed(4)}, ${v.lon.toFixed(4)}</span>', "")
    html = html.replace("v.his?'you, first pass':'Claude'", "v.his?'you, first pass':'start'")
    html = html.replace("</style>", ".d{display:none}</style>", 1)
if outside:
    html = re.sub(r'<div class="lg">.*?</div>\n<div id="list">', lambda _: OUTSIDE_GUIDE + '<div id="list">', html,
                  count=1, flags=re.S)  # fmt: skip
    html = html.replace(f"<b>Ring calls, {len(views)} dots</b>", f"<b>Forest rings, {len(views)} views</b>")
    html = html.replace("Back to Claude's", "Clear view").replace("'you, first pass':'start'", "'':'start'")
open(f"{out}/review.html", "w").write(html)
print(f"✅ {len(views)} views, {sum(len(v['rings']) for v in views)} rings → {out}/review.html")
