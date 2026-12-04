"""Write the local click-to-label page over data/review views; marks stay in localStorage and download as CSV."""

import json
import sys

out = sys.argv[1]
views = json.load(open(f"{out}/views.json"))
items = "".join(
    f'<div class="f" id="{v["dot"]}" data-n="{v["n"]}"><div class="h"><b>{i}.</b> {v["dot"]} · {v["lat"]:.4f}, '
    f'{v["lon"]:.4f}</div><div class="w"><img src="{v["dot"]}.jpg" loading="lazy" width="1008" height="500"></div>'
    '<button data-v="none">No ring</button><button data-v="unsure">Unsure</button>'
    '<button data-v="clear">Clear</button> <span class="s"></span></div>'
    for i, v in enumerate(views, start=1)
)
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Ring labels</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6b66;--line:#e2dfd8;--acc:#2f6f5e}
@media (prefers-color-scheme:dark){:root{--bg:#191917;--fg:#ecebe6;--mut:#a3a29c;--line:#34332f;--acc:#7cc4ad}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1040px;padding:16px}
.f{border-top:1px solid var(--line);padding:12px 0} .h,.s{color:var(--mut)} .w{position:relative;width:1008px;max-width:100%}
img{display:block;width:100%;height:auto;cursor:crosshair} .p{position:absolute;width:14px;height:14px;margin:-9px 0 0 -9px;
border:2px solid #0f0;border-radius:50%;pointer-events:none}
button{margin:6px 6px 0 0;padding:5px 10px;border:1px solid var(--line);background:none;color:var(--fg);border-radius:6px}
button.on{background:var(--acc);color:var(--bg)} #bar{position:sticky;top:0;background:var(--bg);padding:8px 0;z-index:2}
</style></head><body><div id="bar"><b>Ring labels, %N% views</b> · <span id="done"></span> ·
<button id="csv">Download CSV</button></div><p class="h">Left: near-infrared, right: true colour, both 2.5 km across;
the magenta circle is the Figure 4 dot (it may be 0.5–1 km off). Click the centre of every ring you see (rings are thin
light or dark arcs, often interlocking), or press No ring / Unsure. Marks save in this browser.</p>%ITEMS%
<script>
const K='ringlabels-v1';let s={};try{s=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}
function save(){try{localStorage.setItem(K,JSON.stringify(s))}catch(e){}paint()}
function paint(){document.querySelectorAll('.f').forEach(f=>{const m=s[f.id];const w=f.querySelector('.w');
w.querySelectorAll('.p').forEach(p=>p.remove());const n=+f.dataset.n;
f.querySelectorAll('button').forEach(b=>b.classList.toggle('on',!!m&&b.dataset.v===m.v));
if(m&&m.pts){for(const [x,y] of m.pts){for(const off of [0,2*n+8]){const p=document.createElement('div');p.className='p';
p.style.left=((off+2*x)/(4*n+8)*100)+'%';p.style.top=(2*y/(2*n)*100)+'%';w.appendChild(p)}}}
f.querySelector('.s').textContent=m?(m.v==='ring'?m.pts.length+' ring(s)':m.v):''});
document.getElementById('done').textContent=Object.keys(s).length+' marked'}
document.querySelectorAll('.f img').forEach(im=>im.onclick=e=>{const f=im.closest('.f');const n=+f.dataset.n;
const r=im.getBoundingClientRect();let X=(e.clientX-r.left)/r.width*(4*n+8);if(X>=2*n+8)X-=2*n+8;if(X>=2*n)return;
const Y=(e.clientY-r.top)/r.height*2*n;const m=(s[f.id]&&s[f.id].v==='ring')?s[f.id]:{v:'ring',pts:[]};
m.pts.push([Math.round(X/2),Math.round(Y/2)]);s[f.id]=m;save()});
document.querySelectorAll('.f button').forEach(b=>b.onclick=()=>{const id=b.closest('.f').id;
if(b.dataset.v==='clear')delete s[id];else s[id]={v:b.dataset.v};save()});
document.getElementById('csv').onclick=()=>{const rows=[['dot','verdict','px','py']];
document.querySelectorAll('.f').forEach(f=>{const m=s[f.id];if(!m)rows.push([f.id,'','',''])
else if(m.v==='ring')m.pts.forEach(([x,y])=>rows.push([f.id,'ring',x,y]));else rows.push([f.id,m.v,'',''])});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\\n')],
{type:'text/csv'}));a.download='ring-labels-v1.csv';a.click()};paint();
</script></body></html>"""
open(f"{out}/review.html", "w").write(PAGE.replace("%N%", str(len(views))).replace("%ITEMS%", items))
print(f"✅ {out}/review.html")
