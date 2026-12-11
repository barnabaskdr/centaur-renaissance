"""Roadmap #166: page 56's deep-web hash against the Wayback Machine's 2014-2016 captures of tor2web gateways. `list
[GW …]` pages each gateway's CDX domain match into refdata, `addresses` hashes every onion address form, `pages N`
hashes up to N distinct html captures; fetched values are only hashed and compared, with a planted target.
Usage: lab.py run cicada-liber-primus liber_primus.dwh.wayback_hash_search STEP [ARG ...]
"""

import hashlib
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from liber_primus.core import gematria as lp

TARGET = (
    "36367763ab73783c7af284446c59466b4cd653239a311cb7116d4618dee09a84"
    "25893dc7500b464fdaf1672d7bef5e891c6e2274568926a49fb4f45132c2a8b4"
)
GATEWAYS = ("onion.to", "onion.cab", "onion.city", "onion.link", "onion.direct", "tor2web.org")
STORE = lp.RAW.parent / "dwh"
CDX = "https://web.archive.org/cdx/search/cdx"
FIELDS = ("urlkey", "timestamp", "original", "mimetype", "statuscode", "digest", "length")
# a v2 onion host as a gateway served it: 16 base32 characters before the gateway's domain
HOST = re.compile(r"^(?:https?://)?(?:www\.)?([a-z2-7]{16})\.(?:onion\.)?(" + "|".join(map(re.escape, GATEWAYS)) + ")")
PAUSE = 4.0
_last = [0.0]


def _get(url: str) -> bytes:
    delay = PAUSE
    for _ in range(6):
        # at most one request starts every PAUSE seconds; #167 stopped also sleeping through each response
        time.sleep(max(0.0, _last[0] + PAUSE - time.monotonic()))
        _last[0] = time.monotonic()
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "centaur-renaissance-research/1.0 (hash comparison)"}
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504):
                raise
        except urllib.error.URLError, TimeoutError, http.client.IncompleteRead:
            pass
        delay *= 2
        time.sleep(delay)
    raise RuntimeError(f"gave up on {url}")


def _hashes(b: bytes) -> dict[str, str]:
    return {
        "sha512": hashlib.sha512(b).hexdigest(),
        "blake2b": hashlib.blake2b(b, digest_size=64).hexdigest(),
        "sha3_512": hashlib.sha3_512(b).hexdigest(),
    }


def _match(items: dict[str, bytes], *, targets: set[str]) -> list[tuple[str, str]]:
    return [(name, algo) for name, b in items.items() for algo, h in _hashes(b).items() if h in targets]


def list_gateways(gateways: tuple[str, ...]) -> None:
    """Page each gateway's CDX domain match for 2014-2016 into the store, keeping shape-valid rows."""
    STORE.mkdir(parents=True, exist_ok=True)
    for gw in gateways:
        out, mark, kept, dropped = STORE / f"cdx_{gw}.jsonl", STORE / f"cdx_{gw}.resume", 0, 0
        # a run cut by the hour's cap resumes from the CDX resume key saved after each written page
        key = mark.read_text() if mark.exists() else ""
        if key == "done":
            continue
        with out.open("a" if key else "w") as f:
            while True:
                q = {"url": gw, "matchType": "domain", "from": "2014", "to": "2016", "output": "json"}
                q |= {"fl": ",".join(FIELDS), "limit": "5000", "showResumeKey": "true"}
                if key:
                    q["resumeKey"] = key
                rows, key = json.loads(_get(f"{CDX}?{urllib.parse.urlencode(q)}") or b"[]"), ""
                if rows and rows[0] == list(FIELDS):
                    rows = rows[1:]
                if len(rows) >= 2 and rows[-2] == []:
                    key, rows = rows[-1][0], rows[:-2]
                for r in rows:
                    ok = len(r) == len(FIELDS) and HOST.match(r[2].lower()) and re.fullmatch(r"\d{14}", r[1])
                    if ok:
                        f.write(json.dumps(dict(zip(FIELDS, r, strict=True))) + "\n")
                    kept, dropped = kept + bool(ok), dropped + (not ok)
                f.flush()
                mark.write_text(key or "done")
                print(f"   {gw}: {kept} kept, {dropped} dropped so far", flush=True)
                if not key:
                    break
        print(f"{gw}: {kept} onion rows, {dropped} rows of other shapes dropped", flush=True)


def _rows() -> list[dict]:
    return [json.loads(line) for gw in GATEWAYS for line in (STORE / f"cdx_{gw}.jsonl").open() if line.strip()]


def _forms(original: str) -> list[str]:
    m = lp.must(HOST.match(original.lower()))
    host = f"{m[1]}.onion"
    path = urllib.parse.urlsplit(original).path or "/"
    out = {host, f"{host}/"}
    for scheme in ("http://", "https://"):
        out |= {f"{scheme}{host}", f"{scheme}{host}/", f"{scheme}{host}{path}", f"{scheme}{host}{path.rstrip('/')}"}
    return sorted(out)


def addresses() -> None:
    """Hash every onion address form the listing holds and compare with page 56's value and a planted target."""
    forms = sorted({f for r in _rows() for f in _forms(r["original"])})
    items = {f: f.encode() for f in forms}
    plant = forms[len(forms) // 2]
    control = _match(items, targets={_hashes(plant.encode())["sha512"]})
    hits = _match(items, targets={TARGET})
    hosts = len({f.split("/")[0] for f in forms if "://" not in f})
    print(f"address forms {len(forms)} over {hosts} onion hosts; control found {control == [(plant, 'sha512')]}")
    print(f"hits on page 56's hash: {hits}")


def _texts(body: bytes) -> dict[str, bytes]:
    html = body.decode("utf-8", errors="replace")
    # tor2web gateways rewrote onion links to their own domain and some inserted a banner block before the page
    undone = re.sub(r"\.onion\.(?:to|cab|city|link|direct)", ".onion", html)
    undone = re.sub(r"(?is)<div[^>]*tor2web[^>]*>.*?</div>", "", undone)
    text = re.sub(r"\s+", " ", re.sub(r"(?is)<(script|style).*?</\1>|<[^>]+>", " ", undone)).strip()
    return {"raw": body, "undone": undone.encode(), "text": text.encode(), "text lines": text.lower().encode()}


def pages(n: int) -> None:
    """Fetch up to n distinct-digest html captures and hash their bytes, undone gateway rewrites and visible text."""
    seen, picks = set(), []
    for r in _rows():
        if r["statuscode"] == "200" and r["mimetype"] == "text/html" and r["digest"] not in seen:
            seen.add(r["digest"])
            picks.append(r)
    print(f"distinct html captures {len(picks)}; fetching {min(n, len(picks))}", flush=True)
    hash_captures(picks=picks[:n], total=len(picks))


def hash_captures(picks: list[dict], *, total: int) -> None:
    """Fetch each capture's archived bytes and compare their hashes with page 56's value and a planted target."""
    n, t0, hits, control = len(picks), time.time(), [], None
    for i, r in enumerate(picks):
        try:
            body = _get(f"https://web.archive.org/web/{r['timestamp']}id_/{r['original']}")
        except (RuntimeError, urllib.error.HTTPError) as err:
            print(f"   skipped {r['timestamp']} ({err})", flush=True)
            continue
        items = {f"{r['timestamp']} {r['original']} :: {k}": v for k, v in _texts(body).items()}
        if control is None:
            name = next(iter(items))
            control = _match(items, targets={_hashes(items[name])["sha512"]}) == [(name, "sha512")]
        hits += _match(items, targets={TARGET})
        if i % 10 == 9:
            print(f"   {i + 1} fetched, {time.time() - t0:.0f} s", flush=True)
    per = (time.time() - t0) / max(1, n)
    print(f"control found {control}; hits on page 56's hash: {hits}")
    print(f"{per:.1f} s per capture; all {total} would take about {per * total / 60:.0f} min")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "list":
        list_gateways(gateways=tuple(sys.argv[2:]) or GATEWAYS)
    elif step == "addresses":
        addresses()
    else:
        pages(n=int(sys.argv[2]))
