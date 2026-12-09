"""Human second coder, frozen in probe.md before any human code is read: per leader (Orbán, Trump), 10 held-set speeches
the model coded strict HV and 10 it did not, shuffled and written blind as plain text with an empty code sheet, then
Cohen's kappa against the model's census labels; `page` writes a static coding page (codes kept in the browser,
downloaded as codes.csv). Arguments: packet OUT_DIR | page OUT_DIR | score CODES_CSV"""

import csv
import json
import random
import re
import sys
from pathlib import Path

from hijacked_victimhood.coding.code_llm import HV_BROAD, HV_STRICT, SV_DEF, _kappa

SEED, PER_CELL, MAX_CHARS, LINE = 2026112040, 10, 12000, 0.6
POOLS = {"orban": Path("out/held_sample.jsonl"), "trump": Path("out/trump_held_sample.jsonl")}
LABELS = {
    "orban": {"strict": Path("out/held_strict_claude.jsonl"), "broad": Path("out/orban_broad_claude.jsonl")},
    "trump": {"strict": Path("out/trump_held_strict_claude.jsonl"), "broad": Path("out/trump_broad_claude.jsonl")},
}
SEEN = [Path("out/qwen_agree_sample.jsonl"), Path("out/precision_sample.jsonl")]
SAMPLE = Path("out/human40_sample.jsonl")
FOOTER = "Related articles"  # kormany.hu's page footer: other posts' titles and teasers, never the speech
COLUMNS = ["n", "sv", "hv_strict", "hv_broad", "note"]
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Victimhood coding</title>
<style>
:root {
  --bg: #f7f6f2; --panel: #ffffff; --ink: #1d1d1b; --muted: #6b6a64; --line: #e2e0d8;
  --yes: #2f7d4f; --yes-bg: #e3f2e8; --no: #9a3b2f; --no-bg: #f6e4e0; --accent: #3a5ba0; --warn: #a86a00;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #161614; --panel: #1f1f1c; --ink: #ecebe6; --muted: #9b9a93; --line: #34332f;
    --yes: #7fd19c; --yes-bg: #1f3a29; --no: #f0a497; --no-bg: #3e2420; --accent: #8fb0ef; --warn: #e5b04a;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.55 -apple-system, system-ui, sans-serif; }
.app { display: grid; grid-template-columns: 210px 1fr 340px; height: 100vh; }
nav { border-right: 1px solid var(--line); overflow-y: auto; padding: 12px 8px; }
nav h1 { font-size: 14px; margin: 4px 8px 4px; }
.progress { font-size: 12px; color: var(--muted); margin: 0 8px 10px; }
.bar { height: 4px; background: var(--line); border-radius: 2px; margin: 0 8px 12px; overflow: hidden; }
.bar i { display: block; height: 100%; background: var(--yes); width: 0; }
.items { display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; padding: 0 4px; }
.items button { border: 1px solid var(--line); background: var(--panel); color: var(--ink); border-radius: 6px;
  padding: 6px 0; font-size: 12px; cursor: pointer; }
.items button.done { background: var(--yes-bg); border-color: var(--yes); }
.items button.part { border-color: var(--warn); }
.items button.cur { outline: 2px solid var(--accent); }
main { overflow-y: auto; padding: 20px 32px 80px; }
main .meta { color: var(--muted); font-size: 13px; margin-bottom: 8px; }
main h2 { margin: 0 0 4px; font-size: 20px; }
.speech { max-width: 760px; }
.speech p { white-space: pre-wrap; margin: 0 0 12px; }
.speech p.other { color: var(--muted); font-size: 13px; }
.speech p.reading { background: var(--yes-bg); border-radius: 4px; }
.speech p[data-t] { cursor: pointer; }
.tts { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; font-size: 12px; }
.tts select, .tts button { background: var(--bg); color: var(--ink); border: 1px solid var(--line); border-radius: 6px; padding: 4px 6px; font-size: 12px; }
.speech .lab { color: var(--muted); font-size: 12px; font-weight: 600; }
body.hideothers .speech p.other { display: none; }
aside { border-left: 1px solid var(--line); background: var(--panel); padding: 16px; overflow-y: auto; }
.q { margin-bottom: 16px; }
.q .label { font-weight: 600; font-size: 14px; }
.q .hint { color: var(--muted); font-size: 12px; }
.choice { display: flex; gap: 6px; margin-top: 6px; }
.choice button { flex: 1; border: 1px solid var(--line); background: var(--bg); color: var(--ink); border-radius: 8px;
  padding: 8px 0; font-size: 14px; cursor: pointer; }
.choice button.on1 { background: var(--yes-bg); border-color: var(--yes); color: var(--yes); font-weight: 600; }
.choice button.on0 { background: var(--no-bg); border-color: var(--no); color: var(--no); font-weight: 600; }
textarea { width: 100%; min-height: 70px; background: var(--bg); color: var(--ink); border: 1px solid var(--line);
  border-radius: 8px; padding: 8px; font: inherit; font-size: 13px; }
.warn { color: var(--warn); font-size: 12px; min-height: 16px; }
.nav2 { display: flex; gap: 6px; margin: 10px 0; }
.nav2 button { flex: 1; padding: 8px 0; border-radius: 8px; border: 1px solid var(--line); background: var(--bg);
  color: var(--ink); cursor: pointer; }
.status { font-size: 12px; color: var(--muted); }
.dl { width: 100%; padding: 10px 0; border-radius: 8px; border: 1px solid var(--accent); background: var(--accent);
  color: var(--bg); font-weight: 600; cursor: pointer; margin-bottom: 6px; }
details { margin-top: 14px; font-size: 13px; }
details p { white-space: pre-wrap; margin: 8px 0; }
kbd { font-size: 11px; border: 1px solid var(--line); border-radius: 3px; padding: 0 4px; }
@media (max-width: 900px) {
  .app { grid-template-columns: 1fr; height: auto; }
  nav, aside { border: 0; }
  main { padding: 16px; }
}
</style>
</head>
<body>
<div class="app">
  <nav>
    <h1>Victimhood coding</h1>
    <div class="progress" id="progress"></div>
    <div class="bar"><i id="barfill"></i></div>
    <div class="items" id="items"></div>
  </nav>
  <main>
    <div class="meta" id="meta"></div>
    <h2 id="title"></h2>
    <div class="tts"><button id="say">▶ Read aloud (r)</button><button id="restart">⟲ From the start</button>
      <audio id="audio" preload="metadata"></audio><select id="rate"><option>0.9</option><option selected>1</option><option>1.15</option>
      <option>1.25</option><option>1.3</option><option>1.5</option><option>1.75</option><option>2</option></select> speed · r pauses and resumes · click a paragraph to read from there</div>
    <div class="speech" id="speech"></div>
  </main>
  <aside>
    <div class="q"><div class="label">Strategic victimhood (SV)</div>
      <div class="hint">In-group harmed by a named agent. <kbd>q</kbd> yes · <kbd>a</kbd> no</div>
      <div class="choice" data-key="sv"></div></div>
    <div class="q"><div class="label">Hijacked victimhood, strict</div>
      <div class="hint">SV against marginalised groups or their elite enablers.
        <kbd>w</kbd> yes · <kbd>s</kbd> no</div>
      <div class="choice" data-key="hv_strict"></div></div>
    <div class="q"><div class="label">Hijacked victimhood, broad</div>
      <div class="hint">Dominant group as victim of minorities, elites, opponents or foreign powers.
        <kbd>e</kbd> yes · <kbd>d</kbd> no</div>
      <div class="choice" data-key="hv_broad"></div></div>
    <div class="warn" id="warn"></div>
    <div class="q"><div class="label">Note</div><textarea id="note" placeholder="Optional"></textarea></div>
    <div class="nav2"><button id="prev">← Prev <kbd>p</kbd></button>
      <button id="next">Next <kbd>n</kbd> →</button></div>
    <div class="nav2"><button id="oth">Hide others' turns <kbd>o</kbd></button></div>
    <button id="dl" class="dl">Download codes.csv</button>
    <div class="status" id="status"></div>
    <details><summary>Codebook</summary><div id="codebook"></div></details>
  </aside>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
const COLS = ["n", "sv", "hv_strict", "hv_broad", "note"];
const KEYS = { q: ["sv", "1"], a: ["sv", "0"], w: ["hv_strict", "1"], s: ["hv_strict", "0"],
  e: ["hv_broad", "1"], d: ["hv_broad", "0"] };
let speeches = [], codes = {}, cur = 1, timer = null;

const esc = v => /[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
function toCsv() {
  const lines = [COLS.join(",")];
  for (const s of speeches) {
    const c = codes[s.n];
    lines.push(COLS.map(k => esc(k === "n" ? String(s.n) : c[k])).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}
const STORE = "human40-v1";
function save() {
  try { localStorage.setItem(STORE, JSON.stringify(codes)); } catch {}
  const done = speeches.filter(s => filled(codes[s.n]) === 3).length;
  document.getElementById("status").textContent =
    "Kept in this browser. " + done + " of 40 done; download when finished.";
}
document.getElementById("dl").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([toCsv()], { type: "text/csv" }));
  a.download = "codes.csv"; a.click();
};
const filled = c => ["sv", "hv_strict", "hv_broad"].filter(k => c[k] !== "").length;
function renderNav() {
  const box = document.getElementById("items"); box.textContent = "";
  let done = 0;
  for (const s of speeches) {
    const b = document.createElement("button"), f = filled(codes[s.n]);
    b.textContent = s.n;
    if (f === 3) { b.classList.add("done"); done++; } else if (f) b.classList.add("part");
    if (s.n === cur) b.classList.add("cur");
    b.onclick = () => go(s.n);
    box.appendChild(b);
  }
  document.getElementById("progress").textContent = done + " of " + speeches.length + " fully coded";
  document.getElementById("barfill").style.width = (100 * done / speeches.length) + "%";
}
function renderCoder() {
  const c = codes[cur];
  for (const el of document.querySelectorAll(".choice")) {
    const k = el.dataset.key; el.textContent = "";
    for (const [v, label] of [["1", "Yes"], ["0", "No"]]) {
      const b = document.createElement("button"); b.textContent = label;
      if (c[k] === v) b.classList.add("on" + v);
      b.onclick = () => set(k, c[k] === v ? "" : v);
      el.appendChild(b);
    }
  }
  document.getElementById("note").value = c.note;
  const w = [];
  if (c.hv_strict === "1" && c.sv === "0") w.push("Strict HV is a kind of SV, but SV is No.");
  if (c.hv_strict === "1" && c.hv_broad === "0") w.push("Strict HV usually also meets broad HV.");
  document.getElementById("warn").textContent = w.join(" ");
}
function renderSpeech() {
  const s = speeches.find(x => x.n === cur);
  document.getElementById("title").textContent = "Speech " + s.n;
  const box = document.getElementById("speech"); box.textContent = "";
  s.paras.forEach((q, i) => {
    const p = document.createElement("p");
    if (q.lab) { const lab = document.createElement("span"); lab.className = "lab"; lab.textContent = q.lab; p.append(lab); }
    p.append(q.t);
    if (q.other) p.classList.add("other");
    if (s.starts[i] != null) p.dataset.t = s.starts[i];
    box.appendChild(p);
  });
  const words = s.paras.map(q => q.t).join(" ").split(/\s+/).length;
  document.getElementById("meta").textContent = "Speech " + s.n + " of " + speeches.length + " · " + s.date +
    " · " + words + " words, about " + Math.max(1, Math.round(words / 250)) + " min";
  document.querySelector("main").scrollTop = 0;
  const au = document.getElementById("audio");
  au.src = s.starts.length ? "audio/" + s.n + ".m4a" : "";
  au.playbackRate = Number(document.getElementById("rate").value);
  au.preservesPitch = true;
  document.querySelector(".tts").style.display = s.starts.length ? "" : "none";
  setButton();
}
// Audio rendered offline by human_check_audio.py: one file per speech, the leader's turns only, with paragraph start times.
const au = document.getElementById("audio");
let shown = null;
function setButton() { document.getElementById("say").textContent = (au.paused ? (au.currentTime > 0 ? "▶ Resume" : "▶ Read aloud") : "❚❚ Pause") + " (r)"; }
function toggleRead() { if (!au.src) return; if (au.paused) au.play(); else au.pause(); }
au.onplay = au.onpause = au.onended = setButton;
au.ontimeupdate = () => {
  const ps = [...document.querySelectorAll(".speech p[data-t]")].filter(p => Number(p.dataset.t) <= au.currentTime + 0.05);
  const p = ps[ps.length - 1] || null;
  if (p === shown) return;
  if (shown) shown.classList.remove("reading");
  shown = p;
  if (p) { p.classList.add("reading"); p.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
};
document.getElementById("say").onclick = toggleRead;
document.getElementById("restart").onclick = () => { au.currentTime = 0; au.play(); };
document.getElementById("speech").onclick = e => {
  const p = e.target.closest("p[data-t]"); if (!p) return;
  au.currentTime = Number(p.dataset.t); au.play();
};
document.getElementById("rate").onchange = e => { au.playbackRate = Number(e.target.value); };
function render() { renderNav(); renderCoder(); }
function go(n) {
  if (n < 1 || n > speeches.length) return;
  au.pause(); shown = null; cur = n; renderSpeech(); render();
  try { localStorage.setItem("human40-cur", n); } catch {}
}
function set(k, v) { codes[cur][k] = v; render(); save(); }
document.getElementById("note").addEventListener("input", e => { codes[cur].note = e.target.value; save(); });
function flipOthers() {
  const h = document.body.classList.toggle("hideothers");
  document.getElementById("oth").textContent = (h ? "Show" : "Hide") + " others' turns (o)";
}
document.getElementById("oth").onclick = flipOthers;
document.getElementById("prev").onclick = () => go(cur - 1);
document.getElementById("next").onclick = () => go(cur + 1);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT" || e.metaKey || e.ctrlKey) return;
  if (KEYS[e.key]) set(...KEYS[e.key]);
  else if (e.key === "o") flipOthers();
  else if (e.key === "r") toggleRead();
  else if (e.key === "n" || e.key === "ArrowRight") go(cur + 1);
  else if (e.key === "p" || e.key === "ArrowLeft") go(cur - 1);
});
(() => {
  const DATA = JSON.parse(document.getElementById("data").textContent);
  const cb = document.getElementById("codebook");
  for (const para of DATA.codebook) {
    const p = document.createElement("p"); p.textContent = para; cb.appendChild(p);
  }
  speeches = DATA.speeches;
  let kept = {}; try { kept = JSON.parse(localStorage.getItem(STORE) || "{}"); } catch {}
  for (const s of speeches) codes[s.n] = Object.assign({ sv: "", hv_strict: "", hv_broad: "", note: "" }, kept[s.n]);
  let saved = 1; try { saved = Number(localStorage.getItem("human40-cur")) || 1; } catch {}
  const firstOpen = speeches.find(s => filled(codes[s.n]) < 3);
  go(firstOpen && saved === 1 ? firstOpen.n : saved);
  save();
})();
</script>
</body>
</html>
"""


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def packet() -> None:
    """Draw the stratified sample; write speeches.txt and an empty codes.csv to OUT_DIR, with no model label."""
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    seen = {r["slug"] for p in SEEN for r in _jsonl(p)}
    rng, rows = random.Random(SEED), []
    for leader, path in POOLS.items():
        hv = {r["slug"]: r["hv"] for r in _jsonl(LABELS[leader]["strict"])}
        for cell in (1, 0):
            pool = sorted(
                (
                    r
                    for r in _jsonl(path)
                    if r["slug"] not in seen and r["chars"] <= MAX_CHARS and hv[r["slug"]] == cell
                ),
                key=lambda r: r["slug"],
            )
            rows += [{"leader": leader, **r} for r in rng.sample(pool, PER_CELL)]
    rng.shuffle(rows)
    SAMPLE.write_text(
        "".join(json.dumps({"n": i + 1, "leader": r["leader"], "slug": r["slug"]}) + "\n" for i, r in enumerate(rows))
    )
    head = f"CODEBOOK\n\n{SV_DEF}\n\n{HV_STRICT}\n\n{HV_BROAD}\n\nCode 1 or 0 per speech in codes.csv. Code only the leader's own words.\n"
    body = "".join(
        f"\n\n{'=' * 30} SPEECH {i + 1} of {len(rows)} {'=' * 30}\n{r['date']}\n\n{r['text']}"
        for i, r in enumerate(rows)
    )
    (out / "speeches.txt").write_text(head + body)
    with (out / "codes.csv").open("w", newline="") as f:
        csv.writer(f).writerows([COLUMNS] + [[i + 1, "", "", "", ""] for i in range(len(rows))])
    print(f"✅ {len(rows)} speeches, {sum(len(r['text']) for r in rows) // 6} words or so, in {out}")


_PREFIX = re.compile(r"^([^.,:]{1,60}?) ?[.:] ")
_LEADER = re.compile(r"^(The President|President Trump|(PM|Prime Minister)( Viktor)? Orbán)$")


def _is_label(pre: str) -> bool:
    # A speaker label is "Q" or capitalised words (initials and "of the and" allowed): "Agent Scott", "Dániel Bohár".
    words = [w.removesuffix(".") for w in pre.split(" ")]
    return pre == "Q" or all(
        w in ("of", "the", "and") or (w[:1].isupper() and all(c.isalpha() or c in "'’-" for c in w)) for w in words
    )


def turns(text: str) -> list[dict]:
    """Split a text into paragraphs with their speaker label and whether they are not the leader's own words."""
    out, other, asked = [], False, False
    for para in re.split(r"\n\n+", text):
        m = _PREFIX.match(para)
        pre = m.group(1) if m else ""
        lab = m.group(0) if m and _is_label(pre) else ""
        if lab:
            other = not _LEADER.match(pre)
        elif asked:
            other = False  # some transcripts leave the answer to a labelled question unlabelled
        asked = bool(lab) and other and para.rstrip().endswith("?")
        # Transcript subject lines ("Russia/China/Iran") end bare; a cut-off turn ends "——", a salutation ",".
        heading = not lab and len(para.split()) < 16 and not re.search(r"[.?!:;,\"”’)\]—-]$", para.strip())
        note = re.match(r"^(NOTE|APP NOTE):|^\[.*\]$", para)
        out.append({"lab": lab, "t": para[len(lab) :], "other": other or heading or bool(note)})
    return out


def packet_speeches(out: Path) -> tuple[list[str], list[dict]]:
    """Return the codebook paragraphs and the speeches, split into turns, from OUT/speeches.txt."""
    parts = re.split(r"\n\n={30} SPEECH (\d+) of \d+ ={30}\n", (out / "speeches.txt").read_text())
    codebook = parts[0].removeprefix("CODEBOOK").strip().split("\n\n")[:-1]
    speeches = [
        {"n": int(n), "date": body.split("\n", 1)[0], "paras": turns(body.split("\n", 1)[1].split(FOOTER)[0].strip())}
        for n, body in zip(parts[1::2], parts[2::2], strict=True)
    ]
    return codebook, speeches


def page() -> None:
    """Write OUT_DIR/code.html: the codebook and speeches embedded, with audio timings if human_check_audio.py ran."""
    out = Path(sys.argv[2])
    codebook, speeches = packet_speeches(out)
    timing = json.loads((out / "audio" / "timing.json").read_text()) if (out / "audio" / "timing.json").exists() else {}
    for s in speeches:
        s["starts"] = timing.get(str(s["n"]), [])
    data = json.dumps({"codebook": codebook, "speeches": speeches}).replace("<", "\\u003c")
    (out / "code.html").write_text(PAGE.replace("__DATA__", data))
    print(f"✅ {len(speeches)} speeches on {out / 'code.html'}")


def score() -> None:
    """Print kappa for SV, strict HV and broad HV, human against model, and the frozen line."""
    sample = _jsonl(SAMPLE)
    with Path(sys.argv[2]).open() as fh:
        human = {int(r["n"]): r for r in csv.DictReader(fh)}
    model = {
        (leader, v): {r["slug"]: r for r in _jsonl(p)} for leader, paths in LABELS.items() for v, p in paths.items()
    }
    res = {}
    for key, variant, field in (("sv", "strict", "sv"), ("hv_strict", "strict", "hv"), ("hv_broad", "broad", "hv")):
        a = [int(human[s["n"]][key]) for s in sample]
        b = [model[(s["leader"], variant)][s["slug"]][field] for s in sample]
        res[key] = _kappa(a, b=b)
        agree = sum(x == y for x, y in zip(a, b, strict=True))
        print(f"{key}: kappa {res[key]:.2f}, human {sum(a)}/40, model {sum(b)}/40, agree {agree}")
    hit = max(res["hv_strict"], res["hv_broad"]) >= LINE
    print(f"line: HV kappa >= {LINE} under strict or broad: {'PASS' if hit else 'FAIL'}")


if __name__ == "__main__":
    {"packet": packet, "page": page, "score": score}[sys.argv[1]]()
