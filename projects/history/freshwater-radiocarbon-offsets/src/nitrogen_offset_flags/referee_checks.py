"""Post-hoc checks cold reads of note.md asked for; none preregistered, the frozen rule unchanged. refs: flags' sources
and collagen; period, inland, uncert: selection, coastal split, noise; audit: Mývatn, herbivores, tissue, contexts;
gorzuvity: dates against the tomb; sayle: Hofstaðir flags against Sayle et al. 2016's per-person FRUITS corrections.
Arguments: refs|period|inland|uncert|audit|local|calib|gorzuvity|sayle HAND_DIR"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from nitrogen_offset_flags.linked_individuals import AFTER_CE, EUROPE, SAME_BP, SAME_KM, TOOTH, cima, individuals, num
from nitrogen_offset_flags.near_baseline_flags import (
    FLAG_PERMIL,
    HERB,
    MIN_HERB,
    RADIUS_KM,
    STEP,
    excess,
    herbivores,
    organic,
)
from nitrogen_offset_flags.wide_baseline_flags import MYVATN

SEED, DRAWS, ANALYTICAL = 20261129, 2000, 0.2  # ‰, a typical one-sigma δ15N measurement error
# The six flagged at Hofstaðir by near_baseline_flags.py, as referee_refs_dedup.log lists them.
FLAGS = ("SUERC-39947", "SUERC-39957", "SUERC-44122", "SUERC-43994", "SUERC-39956", "SUERC-39952")
AGE_ROW = re.compile(r"(SUERC-\d+)†?\s+SK\d+\s+–?([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+) ± \d+")
CORR_ROW = re.compile(r"(SUERC-\d+)\s+(\d+) ± \d+\s+cal AD.*?cal AD \d+–\d+\s+(\d+) ± \d+")
OLD = ("Roman", "Iron", "Bronze", "Neolithic", "Mesolithic", "Copper")
COLS = [
    "source",
    "site",
    "country",
    "lat",
    "lon",
    "bp",
    "sd",
    "n15",
    "d13c",
    "d34s",
    "cn",
    "yield",
    "lab",
    "ref",
    "doi",
]


def _x(hand: Path) -> dict[str, pd.DataFrame]:
    return pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures", "References"],
    )


def _cima_rows(c: pd.DataFrame) -> pd.DataFrame:
    d13 = num(c["IRMS_d13C_Collagen"]).fillna(num(c["AMS_d13C_Collagen"]))
    return pd.DataFrame({"source": "CIMA", "site": c["Site_Name"], "country": c["Modern_Country"], "lat": c["lat"],
                         "lon": c["lon"], "bp": c["bp"], "sd": num(c["C14_unc"]), "n15": c["n15"], "d13c": d13, "d34s": num(c["d34S_Collagen"]),
                         "cn": num(c["Atomic_C_N_Ratio"]), "yield": num(c["Collagen_Yield"]), "lab": c["Sample_ID"],
                         "ref": c["Reference"].astype(str).str[:70], "doi": c["DOI"],
                         "coast": c["Within_15km_from_the_Coast"], "period": c["General_Periods"],
                         "age": c["Age_Category"].astype(str).str.strip(), "element": c["Sampled_Element"],
                         "ctx_lo": num(c["Min_Year_95_perc"]), "ctx_hi": num(c["Max_Year_95_perc"])})  # fmt: skip


def _isoarch_rows(x: dict[str, pd.DataFrame], *, late_only: bool) -> pd.DataFrame:
    m, s = x["Materials"], x["Samples"][["Sample identifier", "Material identifier"]]
    r = x["Radiocarbon measures"].merge(s, on="Sample identifier")
    r["bp"] = pd.to_numeric(r["14C uncalibrated date"], errors="coerce")
    r["sd"] = pd.to_numeric(r["14C uncalibrated date uncertainty"], errors="coerce")
    r = r.sort_values("bp").groupby("Material identifier").first()
    o = x["Organic measures"].merge(s, on="Sample identifier")
    g = o.assign(**{k: pd.to_numeric(o[k], errors="coerce") for k in ("δ13C (‰vpdb)", "δ34S (‰vcdt)", "C:N",
                                                                       "collagen yield (%)")})  # fmt: skip
    g = g.groupby("Material identifier")[["δ13C (‰vpdb)", "δ34S (‰vcdt)", "C:N", "collagen yield (%)"]].mean()
    h = m[(m["Material type"] == "hominin") & m["Material identifier"].isin(r.index)].set_index("Material identifier")
    lo = pd.to_numeric(h["Relative dating - lower limit"], errors="coerce")
    late = (h["Relative dating timescale"] == "BCE/CE") & (lo >= AFTER_CE)
    if not late_only:
        late |= r["bp"].reindex(h.index) < 1450
    eu = h["Latitude"].between(*EUROPE["lat"]) & h["Longitude"].between(*EUROPE["lon"])
    h = h[late & eu]
    refs = x["References"].set_index("Short reference")["DOI"]
    first = h["Short references"].astype(str).str.split(";").str[0].str.strip()
    out = pd.DataFrame({"source": "IsoArcH", "site": h["Location name"], "country": "", "lat": h["Latitude"],
                         "lon": h["Longitude"], "bp": r["bp"].reindex(h.index), "sd": r["sd"].reindex(h.index), "n15": organic(x=x).reindex(h.index),
                         "d13c": g["δ13C (‰vpdb)"].reindex(h.index), "d34s": g["δ34S (‰vcdt)"].reindex(h.index),
                         "cn": g["C:N"].reindex(h.index), "yield": g["collagen yield (%)"].reindex(h.index),
                         "lab": r["14C lab code"].reindex(h.index) + " / " + h.index.astype(str), "ref": first, "doi": first.map(refs),
                         "coast": "", "period": h["Archaeological period"], "age": h["Biological age category"],
                         "element": "", "ctx_lo": lo, "ctx_hi": pd.to_numeric(h["Relative dating - upper limit"],
                                                                              errors="coerce")})  # fmt: skip
    return out.dropna(subset=["lat", "lon", "bp", "n15"])


def _merge(b: pd.DataFrame, *, i: pd.DataFrame) -> pd.DataFrame:
    dup = [
        bool(((np.hypot(b["lat"] - la, (b["lon"] - lo) * np.cos(np.radians(la))) * 111 < SAME_KM)
              & ((b["bp"] - bp).abs() <= SAME_BP)).any())
        for la, lo, bp in zip(i["lat"], i["lon"], i["bp"], strict=True)
    ]  # fmt: skip
    return pd.concat([b, i[~np.array(dup, bool)]], ignore_index=True)


def _frozen(hand: Path, *, x: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return _merge(_cima_rows(cima(hand=hand)), i=_isoarch_rows(x=x, late_only=False))


def _cima_all(hand: Path) -> pd.DataFrame:
    c = pd.read_csv(hand / "cima-humans-29.05.2021-csv.csv", sep=";", low_memory=False, encoding="latin-1")
    c = c[c["Entry_ID"].notna()]
    c = c.assign(lat=num(c["Latitude"]), lon=num(c["Longitude"]), bp=num(c["C14"]), n15=num(c["d15N_Collagen"]))
    c = c[c["n15"].notna() & c["lat"].between(*EUROPE["lat"]) & c["lon"].between(*EUROPE["lon"])]
    return c.drop_duplicates(["Site_Name", "Individual_ID", "Sample_ID"])


def _medieval(period: pd.Series) -> pd.Series:
    p = period.astype(str)
    return p.str.contains("Medieval") & ~p.str.contains("|".join(OLD))


def refs(hand: Path) -> None:
    """Print each flagged individual's source, lab code, δ13C, δ34S and collagen quality, and the screened medians."""
    x = _x(hand=hand)
    t = _frozen(hand=hand, x=x)
    t["excess"] = excess(h=t, herb=herbivores(hand=hand, x=x))
    s = t[t["excess"].notna()]
    f = s[s["excess"] >= FLAG_PERMIL].sort_values("excess", ascending=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(f[["site", "bp", "n15", "d13c", "d34s", "cn", "yield", "lab", "excess"]].round(2).to_string(index=False))
        print(f[["site", "lab", "ref", "doi"]].to_string(index=False))
    for name, g in (("flagged", f), ("screened, not flagged", s[s["excess"] < FLAG_PERMIL])):
        print(f"{name}: {len(g)}; median δ13C {g['d13c'].median():.1f} ‰ ({g['d13c'].notna().sum()} with a value), "
              f"C:N outside 2.9-3.6: {int((~g['cn'].between(2.9, 3.6)).sum() - g['cn'].isna().sum())} "
              f"of {g['cn'].notna().sum()}")  # fmt: skip
    hof = s[s["site"].str.startswith("Hofsta")]
    print(f"Hofstaðir screened {len(hof)}: Spearman of radiocarbon age with excess "
          f"{hof['bp'].corr(hof['excess'], method='spearman'):+.2f}, with δ34S "
          f"{hof['bp'].corr(hof['d34s'], method='spearman'):+.2f} (n {hof['d34s'].notna().sum()})")  # fmt: skip
    for site, g in s.groupby("site"):
        if (g["excess"] >= FLAG_PERMIL).any() and len(g) > 1:
            print(f"{site}: Spearman of excess with δ13C {g['excess'].corr(g['d13c'], method='spearman'):+.2f} "
                  f"(n {g['d13c'].notna().sum()})")  # fmt: skip


def period(hand: Path) -> None:
    """Print the screen on humans selected by archaeological period, ignoring the radiocarbon or 95% date range."""
    x = _x(hand=hand)
    herb = herbivores(hand=hand, x=x)
    frozen = _frozen(hand=hand, x=x)
    c = _cima_all(hand=hand)
    c = individuals(c[c["bp"].notna() & _medieval(c["General_Periods"])])
    t = _merge(_cima_rows(c), i=_isoarch_rows(x=x, late_only=True))
    key = set(zip(frozen["site"], frozen["bp"], strict=True))
    t["new"] = [(s, b) not in key for s, b in zip(t["site"], t["bp"], strict=True)]
    t["excess"] = excess(h=t, herb=herb)
    gone = len(key - set(zip(t["site"], t["bp"], strict=True)))
    for name, g in (("selected by period", t), ("of which not in the frozen set", t[t["new"]])):
        ok = g["excess"].dropna()
        print(f"{name}: {len(g)} individuals, {len(ok)} screened, {int((ok >= FLAG_PERMIL).sum())} flagged")
    print(f"frozen-set individuals the period rule drops: {gone}")
    nf = t[t["new"] & (t["excess"] >= FLAG_PERMIL)]
    print(nf[["source", "site", "bp", "n15", "d13c", "excess"]].round(2).to_string(index=False))


def inland(hand: Path) -> None:
    """Print flag rates for every medieval CIMA human, dated or not, by CIMA's within-15-km-of-the-coast field."""
    x = _x(hand=hand)
    herb = herbivores(hand=hand, x=x)
    c = _cima_all(hand=hand)
    c = individuals(c[_medieval(c["General_Periods"])])
    e = excess(h=c, herb=herb)
    for name in ("No", "Yes"):
        g = e[c["Within_15km_from_the_Coast"] == name].dropna()
        k = int((g >= FLAG_PERMIL).sum())
        sites = c.loc[g.index, "Site_Name"].nunique()
        print(f"coast {name}: {len(g)} screened at {sites} sites, {k} flagged ({k / len(g):.1%}), "
              f"median excess {g.median():+.2f} ‰")  # fmt: skip
    g = e[c["Within_15km_from_the_Coast"] == "No"]
    top = c.loc[g[g >= FLAG_PERMIL].index].groupby("Site_Name").size().sort_values(ascending=False).head(10)
    print("inland flagged by site:", top.to_dict())


def uncert(hand: Path) -> None:
    """Print each flag's chance of clearing the line under noise, flag counts by spacing, and a post-500 baseline."""
    x = _x(hand=hand)
    herb = herbivores(hand=hand, x=x)
    t = _frozen(hand=hand, x=x)
    t["excess"] = excess(h=t, herb=herb)
    s = t[t["excess"].notna()].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    p = []
    for lat, lon, n in zip(s["lat"], s["lon"], s["n15"], strict=True):
        km = np.hypot(herb["lat"] - lat, (herb["lon"] - lon) * np.cos(np.radians(lat))) * 111
        near = herb["n15"][km <= RADIUS_KM].to_numpy()
        base = np.median(rng.choice(near, size=(DRAWS, len(near))), axis=1)
        p.append(float(np.mean(n + rng.normal(0, ANALYTICAL, DRAWS) - base - STEP >= FLAG_PERMIL)))
    s["p_flag"] = p
    print("flags under baseline bootstrap and analytical noise, spacing fixed:")
    print(s[s["excess"] >= FLAG_PERMIL][["site", "bp", "excess", "p_flag"]].round(2).to_string(index=False))
    print(f"expected flags {s['p_flag'].sum():.1f}; individuals with P >= 0.5 {int((s['p_flag'] >= 0.5).sum())}")
    for step in (3.0, 4.0, 4.5, 5.0, 5.5, 6.0):
        k = int((s["excess"] + STEP - step >= FLAG_PERMIL).sum())
        print(f"spacing {step} ‰: {k} of {len(s)} flagged")
    a = pd.read_csv(hand / "cima-animals-29.05.2021-csv.csv", sep=";", low_memory=False, encoding="latin-1")
    a = a[a["Entry_ID"].notna() & (a["Trophic_Category"] == "Herbivorous") & (num(a["Min_Year_95_perc"]) >= AFTER_CE)]
    late = pd.DataFrame({"lat": num(a["Latitude"]), "lon": num(a["Longitude"]), "n15": num(a["d15N_Collagen"])})
    late = late.dropna()
    e = excess(h=t, herb=late)
    print(f"baseline of CIMA herbivores dated after {AFTER_CE} CE ({len(late)} values, MIN_HERB {MIN_HERB}): "
          f"{int(e.notna().sum())} screened, {int((e >= FLAG_PERMIL).sum())} flagged")  # fmt: skip
    both = e.notna() & t["excess"].notna()
    print(f"  on the {int(both.sum())} screened both ways, median shift {(e - t['excess'])[both].median():+.2f} ‰; "
          f"frozen flags kept {int(((e >= FLAG_PERMIL) & (t['excess'] >= FLAG_PERMIL)).sum())}")  # fmt: skip
    print(
        t.assign(late=e)[t["excess"] >= FLAG_PERMIL][["site", "bp", "excess", "late"]].round(2).to_string(index=False)
    )


def _herb_meta(hand: Path, *, x: dict[str, pd.DataFrame]) -> pd.DataFrame:
    a = pd.read_csv(hand / "cima-animals-29.05.2021-csv.csv", sep=";", low_memory=False, encoding="latin-1")
    a = a[a["Entry_ID"].notna() & (a["Trophic_Category"] == "Herbivorous")]
    c = pd.DataFrame({"source": "CIMA", "site": a["Site_Name"], "taxon": a["Species"], "lat": num(a["Latitude"]),
                      "lon": num(a["Longitude"]), "n15": num(a["d15N_Collagen"]),
                      "lo": num(a["Min_Year_95_perc"]), "hi": num(a["Max_Year_95_perc"])})  # fmt: skip
    m = x["Materials"]
    m = m[(m["Material type"] == "animal") & m["Taxon name"].astype(str).str.lower().str.split().str[0].isin(HERB)]
    bce = m["Relative dating timescale"] == "BCE/CE"
    i = pd.DataFrame({"source": "IsoArcH", "site": m["Location name"], "taxon": m["Taxon name"], "lat": m["Latitude"],
                      "lon": m["Longitude"], "n15": m["Material identifier"].map(organic(x=x)),
                      "lo": pd.to_numeric(m["Relative dating - lower limit"], errors="coerce").where(bce),
                      "hi": pd.to_numeric(m["Relative dating - upper limit"], errors="coerce").where(bce)})  # fmt: skip
    return pd.concat([c, i]).dropna(subset=["lat", "lon", "n15"])


def _screen(name: str, *, t: pd.DataFrame, herb: pd.DataFrame) -> None:
    e = excess(h=t, herb=herb).dropna()
    hit = t.loc[e[e >= FLAG_PERMIL].index, "site"].value_counts().to_dict()
    print(f"{name}: {len(t)} individuals, {len(e)} screened, {int((e >= FLAG_PERMIL).sum())} flagged {hit}")


def audit(hand: Path) -> None:
    """Print the 10 km rule on the Mývatn control, each flag's baseline and record, and two restricted reruns."""
    x = _x(hand=hand)
    herb, meta = herbivores(hand=hand, x=x), _herb_meta(hand=hand, x=x)
    t = _frozen(hand=hand, x=x)
    t["excess"] = excess(h=t, herb=herb)
    (la0, la1), (lo0, lo1) = MYVATN
    myv = t[(t["source"] == "CIMA") & t["lat"].between(la0, la1) & t["lon"].between(lo0, lo1)]
    ok = myv["excess"].dropna()
    by = myv.groupby("site")["excess"].agg(["count", lambda v: (v >= FLAG_PERMIL).sum()]).to_dict("index")
    print(f"Lake Mývatn, frozen 10 km rule: {int((ok >= FLAG_PERMIL).sum())} of {len(ok)} screened flagged "
          f"({len(myv)} in the box); by site {by}")  # fmt: skip
    f = t[t["excess"] >= FLAG_PERMIL].sort_values("excess", ascending=False)
    for _, r in f.iterrows():
        km = np.hypot(meta["lat"] - r["lat"], (meta["lon"] - r["lon"]) * np.cos(np.radians(r["lat"]))) * 111
        near = meta[km <= RADIUS_KM]
        print(f"\n{r['site']} {r['lab']} {r['bp']:.0f}±{r['sd']:.0f} BP, context {r['ctx_lo']}-{r['ctx_hi']} CE, age {r['age']}, "
              f"element {r['element']}, excess {r['excess']:+.2f}; {len(near)} herbivores, "
              f"median {near['n15'].median():.2f}")  # fmt: skip
        g = near.groupby(["source", "site"]).agg(n=("n15", "size"), med=("n15", "median"), lo=("lo", "min"),
                                                 hi=("hi", "max"))  # fmt: skip
        print(g.round(2).to_string())
    tooth = t["element"].astype(str).str.match(TOOTH)
    age = t["age"].astype(str).str.lower()
    young = (~age.str.contains("adult") | age.str.contains("non")) & ~age.isin(["", "nan"])
    print(f"tooth samples {int(tooth.sum())}; non-adults {int(young.sum())}")
    _screen(name="adult bone only", t=t[~tooth & ~young], herb=herb)
    pre = (t["source"] == "IsoArcH") & (t["ctx_lo"] < AFTER_CE)
    print(f"IsoArcH kept with a context starting before {AFTER_CE} CE: {int(pre.sum())}")
    _screen(name="without them", t=t[~pre], herb=herb)


def _ranges(*, bp: float, sd: float) -> list[np.ndarray]:
    cal = np.loadtxt("dl/intcal20.14c", delimiter=",", comments="#")[::-1]  # cal BP, 14C BP, 1σ, ...
    years = np.arange(0, 3000)  # cal BP
    mu, sig = np.interp(years, cal[:, 0], cal[:, 1]), np.interp(years, cal[:, 0], cal[:, 2])
    var = sig**2 + sd**2
    p = np.exp(-((bp - mu) ** 2) / (2 * var)) / np.sqrt(var)
    order = np.argsort(p)[::-1]
    keep = np.sort(years[order[: np.searchsorted(np.cumsum(p[order]) / p.sum(), 0.95) + 1]])
    ce = 1950 - keep[::-1]
    return np.split(ce, np.where(np.diff(ce) > 1)[0] + 1)


def calib(hand: Path) -> None:
    """Print each flag's IntCal20 95% highest-density range beside its burial context, with no offset applied."""
    x = _x(hand=hand)
    t = _frozen(hand=hand, x=x)
    t["excess"] = excess(h=t, herb=herbivores(hand=hand, x=x))
    for _, r in t[t["excess"] >= FLAG_PERMIL].sort_values("excess", ascending=False).iterrows():
        span = ", ".join(f"{a[0]}-{a[-1]}" for a in _ranges(bp=r["bp"], sd=r["sd"]))
        print(
            f"{r['site']} {r['lab']} {r['bp']:.0f}±{r['sd']:.0f} BP: {span} CE; context {r['ctx_lo']}-{r['ctx_hi']} CE"
        )


def gorzuvity(hand: Path) -> None:
    """Print each dated Gorzuvity human's 95% range and δ15N excess, and whether pre-1000 CE dates run high in δ15N."""
    h = pd.read_csv(hand / "neena" / "neena_humans-v1.csv", low_memory=False)
    h = h[(h["Site_Name"] == "Gorzuvity") & h["Sample_ID"].notna()]
    t = pd.DataFrame({"ctx": h["Context_ID"], "lab": h["14C_lab_ID"], "bp": num(h["C14"]),
                      "sd": num(h["C14_unc"]), "n15": num(h["d15N_Collagen"]),
                      "lat": num(h["Latitude"]), "lon": num(h["Longitude"])})  # fmt: skip
    a = pd.read_csv(hand / "neena" / "neena_animals-v1.csv", low_memory=False)
    a = a[a["Trophic_Category"] == "Herbivorous"]
    nh = pd.DataFrame({"lat": num(a["Latitude"]), "lon": num(a["Longitude"]), "n15": num(a["d15N_Collagen"])})
    t["excess"] = excess(h=t, herb=pd.concat([herbivores(hand=hand, x=_x(hand=hand)), nh.dropna()]))
    t["latest"] = 0
    for i, r in t.iterrows():
        runs = _ranges(bp=r["bp"], sd=r["sd"])
        t.loc[i, "latest"] = runs[-1][-1]
        span = ", ".join(f"{s[0]}-{s[-1]}" for s in runs)
        print(f"{r['ctx']:<16} {r['lab']} {r['bp']:.0f}±{r['sd']:.0f} BP: {span} CE; "
              f"δ15N {r['n15']:.1f}, excess {r['excess']:+.2f}")  # fmt: skip
    early = t["latest"] < 1000  # the church tomb's context opens at 1000 CE
    print(f"\nmax excess over the 10 km herbivore baseline {t['excess'].max():+.2f}")
    print(f"{len(t)} dated; {int(early.sum())} end before 1000 CE at 95%")
    old, new = t.loc[early, "n15"].median(), t.loc[~early, "n15"].median()
    print(f"median δ15N: predating {old:.2f}, within context {new:.2f}")
    rho, p = spearmanr(t["bp"], t["n15"])
    print(f"Spearman 14C age vs δ15N: rho {rho:+.2f}, p {p:.2f}")


def local(hand: Path) -> None:
    """Print each flag's excess against per-site and per-period herbivore groups, and the count without repeats."""
    x = _x(hand=hand)
    herb, meta = herbivores(hand=hand, x=x), _herb_meta(hand=hand, x=x)
    t = _frozen(hand=hand, x=x)
    t["excess"] = excess(h=t, herb=herb)
    for _, r in t[t["excess"] >= FLAG_PERMIL].sort_values("excess", ascending=False).iterrows():
        km = np.hypot(meta["lat"] - r["lat"], (meta["lon"] - r["lon"]) * np.cos(np.radians(r["lat"]))) * 111
        near = meta[km <= RADIUS_KM]
        med = near[(near["lo"] >= AFTER_CE) & (near["hi"] <= 1500)]
        line = f"medieval-dated {len(med)}: " + (
            f"{r['n15'] - med['n15'].median() - STEP:+.2f}" if len(med) >= MIN_HERB else "-"
        )
        print(f"\n{r['site']} {r['lab']} {r['bp']:.0f} BP frozen {r['excess']:+.2f}; {line}")
        for k, g in near.groupby(["source", "site", "lo", "hi"], dropna=False):
            if len(g) >= MIN_HERB:
                print(f"  {k}: n {len(g)}, excess {r['n15'] - g['n15'].median() - STEP:+.2f}")
    lab = t["lab"].astype(str)
    rep = (t["source"] == "CIMA") & ~lab.isin(["", "nan", "<NA>"]) & t.duplicated(["site", "lab", "bp"])
    print(f"\nCIMA rows repeating a site, lab code and age: {int(rep.sum())}")
    _screen(name="without them", t=t[~rep], herb=herb)


def sayle(hand: Path) -> None:
    """Print each Hofstaðir individual's FRUITS correction and the six flags' standing among the 46."""
    text = (hand / "sayle2016" / "eprints-121200-layout.txt").read_text()
    a = AGE_ROW.findall(text)
    ages = pd.DataFrame({
        "code": [r[0] for r in a], "d13c": [-float(r[1]) for r in a], "d15n": [float(r[2]) for r in a],
        "d34s": [float(r[3]) for r in a], "bp": [int(r[4]) for r in a],
    }).drop_duplicates("code")  # fmt: skip
    k = CORR_ROW.findall(text)
    corr = pd.DataFrame(
        {"code": [r[0] for r in k], "corr_m1": [int(r[1]) for r in k], "corr_m2": [int(r[2]) for r in k]}
    ).drop_duplicates("code")
    t = ages.merge(corr, on="code", validate="one_to_one")
    t["fw_m1"], t["fw_m2"] = t["bp"] - t["corr_m1"], t["bp"] - t["corr_m2"]
    t["flag"] = t["code"].isin(FLAGS)
    c = cima(hand=hand)
    screened = c.loc[c["Site_Name"].astype(str).str.contains("Hofsta"), "bp"].astype(int)
    t["screened"] = t["bp"].isin(screened)
    print(f"Sayle 2016 rows: ages {len(ages)}, corrections {len(corr)}, joined {len(t)}; flags found {t['flag'].sum()}")
    print(f"CIMA Hofstaðir individuals screened {len(screened)}; matched by age {t['screened'].sum()}")
    for m in ("fw_m1", "fw_m2"):
        t[f"rank_{m}"] = t[m].rank(ascending=False, method="min").astype(int)
        f, o = t.loc[t["flag"], m], t.loc[~t["flag"], m]
        u = mannwhitneyu(f, o, alternative="greater")
        rho = spearmanr(t[m], t["d15n"])
        print(f"{m}: flagged median {f.median():.0f} 14C yr vs other {len(o)} median {o.median():.0f}; "
              f"AUC {u.statistic / (len(f) * len(o)):.2f}, one-sided p {u.pvalue:.3f}; "
              f"Spearman with d15N over {len(t)} {rho.statistic:+.2f}")  # fmt: skip
        s = t[t["screened"]]
        ranks = s[m].rank(ascending=False, method="min")[s["flag"]].astype(int)
        print(f"  among the {len(s)} screened: flag ranks {sorted(ranks)}")
    cols = ["code", "bp", "d13c", "d15n", "d34s", "fw_m1", "rank_fw_m1", "fw_m2", "rank_fw_m2", "flag", "screened"]
    print(t.sort_values("fw_m1", ascending=False)[cols].to_string(index=False))


if __name__ == "__main__":
    {
        "refs": refs,
        "period": period,
        "inland": inland,
        "uncert": uncert,
        "audit": audit,
        "local": local,
        "calib": calib,
        "gorzuvity": gorzuvity,
        "sayle": sayle,
    }[sys.argv[1]](hand=Path(sys.argv[2]))
