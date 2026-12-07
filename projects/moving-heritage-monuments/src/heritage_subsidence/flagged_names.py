"""Name every flagged building: Hungary from its own register CSV, the Netherlands from RCE's linked-data endpoint
(the *_relative.csv id is RCE's cultuurhistorisch-objectnummer, not the rijksmonumentnummer the register shows),
England from the NHLE layer. Writes out/flagged_names.csv, worst first. Fetched text is validated, display only.
Run from the probe folder; no arguments."""

import csv
import json
import re
import urllib.parse
import urllib.request

RCE = "https://api.linkeddata.cultureelerfgoed.nl/datasets/rce/cho/services/cho/sparql"
NHLE = (
    "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/"
    "National_Heritage_List_for_England_NHLE_v02_VIEW/FeatureServer/0/query"
)
LINE = re.compile(r"flag line \(0\.5 percentile of null\) (-[\d.]+) mm/yr")
COUNTRIES = (("hu", "out/hungary_monuments_relative.csv", "out/relative.txt"),
             ("nl", "out/netherlands_monuments_relative.csv", "out/relative_nl.txt"),
             ("en", "out/england_monuments_relative.csv", "out/relative_en.txt"))  # fmt: skip
TEXT = re.compile(r"[^\x00-\x1f<>]{1,200}")


def _text(value: object) -> str:
    s = str(value).strip()
    if not TEXT.fullmatch(s):
        raise ValueError(f"unexpected register text {s[:40]!r}")
    return s


def _post(url: str, *, form: dict[str, str], accept: str) -> bytes:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(form).encode(), headers={"Accept": accept})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def dutch(ids: list[str]) -> dict[str, dict]:
    """Return rijksmonumentnummer, original function and address per RCE object number."""
    values = " ".join(f'"{i}"' for i in ids)
    query = f"""PREFIX ceo: <https://linkeddata.cultureelerfgoed.nl/def/ceo#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?cho (SAMPLE(?r) AS ?rm) (SAMPLE(?f) AS ?fn) (SAMPLE(?a) AS ?adr) (SAMPLE(?w) AS ?wp) (SAMPLE(?g) AS ?gem)
WHERE {{ VALUES ?cho {{ {values} }} ?m ceo:cultuurhistorischObjectnummer ?cho ; a ceo:Rijksmonument ;
 ceo:rijksmonumentnummer ?r .
 OPTIONAL {{ ?m ceo:heeftBasisregistratieRelatie ?b . ?b ceo:gemeentenaam ?g .
  OPTIONAL {{ ?b ceo:heeftBAGRelatie ?t . ?t ceo:volledigAdres ?a ; ceo:woonplaatsnaam ?w }} }}
 OPTIONAL {{ ?m ceo:heeftOorspronkelijkeFunctie/ceo:heeftFunctieNaam/skos:prefLabel ?f }} }} GROUP BY ?cho"""
    rows = json.loads(_post(RCE, form={"query": query}, accept="application/sparql-results+json"))["results"][
        "bindings"
    ]
    out = {}
    for row in rows:
        v = {k: _text(x["value"]) for k, x in row.items()}
        if not re.fullmatch(r"\d+", v["rm"]):
            raise ValueError(f"unexpected rijksmonumentnummer {v['rm']!r}")
        place = ", ".join(x for x in (v.get("adr"), v.get("wp")) if x) or v.get("gem", "")
        out[v["cho"]] = {"name": v.get("fn", ""), "place": place, "register": v["rm"],
                         "url": f"https://monumentenregister.cultureelerfgoed.nl/monumenten/{v['rm']}"}  # fmt: skip
    return out


def english(ids: list[str]) -> dict[str, dict]:
    """Return list-entry name and grade per NHLE list entry."""
    form = {"where": f"ListEntry IN ({','.join(ids)})", "outFields": "ListEntry,Name,Grade",
            "returnGeometry": "false", "f": "json"}  # fmt: skip
    out = {}
    for ft in json.loads(_post(NHLE, form=form, accept="application/json"))["features"]:
        a = ft["attributes"]
        entry = str(a["ListEntry"])
        if not re.fullmatch(r"\d{7}", entry) or a["Grade"] not in ("I", "II*", "II"):
            raise ValueError(f"unexpected NHLE row {entry!r}")
        out[entry] = {"name": _text(a["Name"]), "place": "", "register": f"{entry} (grade {a['Grade']})",
                      "url": f"https://historicengland.org.uk/listing/the-list/list-entry/{entry}"}  # fmt: skip
    return out


def main() -> None:
    """Write out/flagged_names.csv, worst first."""
    found = []
    for country, path, log in COUNTRIES:
        with open(log) as fh:
            line = float(LINE.findall(fh.read())[0])
        with open(path) as fh:
            rows = [r for r in csv.DictReader(fh) if r["rel"] and float(r["rel"]) < line]
        key = {"hu": lambda r: r["id"], "nl": lambda r: r["id"].split(".")[0], "en": lambda r: r["id"].split(".")[0]}
        ids = sorted({key[country](r) for r in rows})
        names = {"hu": lambda _: {}, "nl": dutch, "en": english}[country](ids)
        missing = [i for i in ids if country != "hu" and i not in names]
        if missing:
            raise SystemExit(f"❌ {country}: no register row for {missing}")
        for r in rows:
            hit = names.get(key[country](r), {"name": r.get("name", ""), "place": "", "register": r["id"], "url": ""})
            found.append({"country": country, "id": r["id"], "rel_mm_yr": round(float(r["rel"]), 2),
                          "lat": r["lat"], "lon": r["lon"], **hit})  # fmt: skip
        print(f"{country}: {len(rows)} flagged below {line} mm/yr, all named")
    found.sort(key=lambda f: f["rel_mm_yr"])
    with open("out/flagged_names.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(found[0]))
        w.writeheader()
        w.writerows(found)


if __name__ == "__main__":
    main()
