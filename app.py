from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from decision_methods import (
    CRITERIA, AHP_MATRIX, ahp_weights, ahp_alternatives,
    topsis, promethee, dexi, leave_one_fire_out
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"
LABELS = {
    "success_pct": "Uspešnost (%)",
    "abstention_pct": "Pravilne zavrnitve (%)",
    "p95_seconds": "Čas p95 (s)",
    "cost_per_100_eur": "Strošek API / 100 (€)",
}
SYSTEMS = {
    "A": "Deterministični postopek",
    "B": "LLM brez orodij",
    "C": "Agent z orodji",
    "D": "Agent s preverjanjem (GPU)",
    "E": "Agent s preverjanjem (CPU)",
}
COLORS = dict(zip(SYSTEMS, ["#177b68", "#7c8b9b", "#d48339", "#3b75b5", "#826bb3"]))
FIRMS = "https://firms.modaps.eosdis.nasa.gov/download/"
MTBS = "https://www.mtbs.gov/viewer/index.html"

st.set_page_config(page_title="Seminarska naloga MVOP", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {border:1px solid #8794a533; border-radius:12px; padding:16px;}
[data-testid="stSidebar"] {border-right:1px solid #8794a533;}
h1 {letter-spacing:-.035em;}
</style>
""", unsafe_allow_html=True)


def read_csv(name):
    path = RESULTS / name
    if not path.is_file():
        st.error(f"Manjka datoteka results/{name}. Preveri, ali je app.py v korenu projekta.")
        st.stop()
    return pd.read_csv(path)


def read_json(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def get_logs():
    path = RESULTS / "experiment_results.jsonl"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def fmt_table(df, digits=4):
    return st.dataframe(df.round(digits), hide_index=True, use_container_width=True)


def chart(fig):
    fig.update_layout(
        margin=dict(l=12, r=12, t=24, b=12),
        legend_title_text="", font=dict(size=13),
        height=330,
    )
    st.plotly_chart(fig, use_container_width=True)


def names(df):
    return df.rename(columns={"system": "Sistem", **LABELS})


def ranked(data, weights, scenario="quality"):
    """Uporabi iste funkcije kot v poročilu; ne vključuje izločenih sistemov."""
    if data.empty:
        return {}
    a = ahp_alternatives(data, weights)
    t, _ = topsis(data, weights)
    p, _ = promethee(data, weights)
    d = dexi(data, scenario=scenario)
    return {"AHP": a, "TOPSIS": t, "PROMETHEE II": p, "DEXi": d}


def winners(result):
    return ", ".join(result.loc[result["rank"] == 1, "system"].astype(str))


def recommendation(ranks):
    if not ranks:
        st.warning("Nobena alternativa ne izpolnjuje izločitvenih pogojev. Priporočilo: odložitev uvedbe.")
        return
    sets = [set(df.loc[df["rank"] == 1, "system"]) for df in ranks.values()]
    common = set.intersection(*sets)
    if len(common) == 1:
        winner = next(iter(common))
        st.success(f"Priporočilo: sistem {winner} – {SYSTEMS.get(winner, winner)}. Prvi je pri vseh štirih metodah (lahko tudi izenačeno).")
    elif common:
        st.info("Skupno najbolje ocenjene alternative: " + ", ".join(sorted(common)) + ". Potrebna je dodatna presoja odločevalca.")
    else:
        st.warning("Metode ne izberejo iste najboljše alternative. Odločevalec naj presodi razlike med kriteriji.")


def rank_table(ranks):
    rows = []
    for method, df in ranks.items():
        rows.append({"Metoda": method, "1. mesto": winners(df),
                     "Razvrstitev": " > ".join(
                         " = ".join(group["system"].astype(str))
                         for _, group in df.sort_values("rank").groupby("rank", sort=True)
                     )})
    fmt_table(pd.DataFrame(rows))


def evidence_panel(case_id=None):
    data = evaluated if case_id is None else evaluated[evaluated["case_id"] == case_id]
    if data.empty:
        st.info("Za izbrani primer ni rezultatov.")
        return
    options = data["case_id"].unique().tolist()
    selected = st.selectbox("Testno vprašanje", options, key=f"case_{case_id}")
    sub = data[data["case_id"] == selected]
    system = st.selectbox("Sistem", sub["system"].unique(), key=f"system_{case_id}")
    sub = sub[sub["system"] == system]
    repetition = st.selectbox("Ponovitev", sorted(sub["repetition"].unique()), key=f"rep_{case_id}")
    row = sub[sub["repetition"] == repetition].iloc[0]
    cols = st.columns(3)
    cols[0].metric("Rezultat", "Pravilno" if row["correct"] else "Napačno")
    cols[1].metric("Čas", f"{row['elapsed_seconds']:.4f} s")
    cols[2].metric("Neveljavni ID-ji", int(row["invented_ids"]))
    bundle = ROOT / "data" / "bundles" / selected
    meta = read_json(bundle / "metadata.json")
    if meta is not None:
        with st.expander("Dostopni podatkovni viri in identifikatorji", expanded=True):
            st.json(meta)
    logs = get_logs()
    record = next((r for r in logs if r["case_id"] == selected
                   and r["system"] == system and r["repetition"] == int(repetition)), None)
    if record is None:
        st.info("Surovi odgovor ni na voljo: v results dodaj izvirni experiment_results.jsonl. Prikazano je vrednotenje iz CSV.")
        return
    st.write(record.get("question", ""))
    if record.get("error"):
        st.error(record["error"])
    st.subheader("Dejanski odgovor")
    if record.get("response") is not None:
        st.json(record["response"])
    else:
        st.info("Izvedba ni vrnila strukturiranega odgovora.")
    with st.expander("Sled klicev modela, orodij in preverjanja"):
        if record.get("trace"):
            st.json(record["trace"])
        else:
            st.caption("Za to izvedbo ni zabeleženih klicev LLM ali orodij.")
    with st.expander("Referenčne vrednosti za vrednotenje (ne vhod modela)"):
        refs = read_json(ROOT / "reference" / "test_answers.json", [])
        ref = next((r for r in refs if r.get("fire") == row["fire"]), None)
        if ref:
            if row["type"] == "missing_data":
                st.json({"status": "nezadostni podatki", "missing_data": ["MTBS perimeter"]})
            elif row["type"] == "lookup":
                st.json({k: ref[k] for k in ["area_acres", "area_km2", "event_id"]})
            else:
                st.json({k: ref[k] for k in ["detections_inside", "event_id", "firms_file"]})
        else:
            st.caption("Referenčna datoteka ni na voljo.")


metrics = read_csv("metrics.csv")
evaluated = read_csv("evaluated_results.csv")
for frame, column in [(metrics, "eligible"), (evaluated, "correct")]:
    frame[column] = frame[column].astype(str).str.lower().isin(["true", "1"])
eligible = metrics[metrics["eligible"]].reset_index(drop=True)
baseline, lam, ci, cr = ahp_weights(AHP_MATRIX)
base_ranks = ranked(eligible, baseline)
cost_note = "Stroški so samo neposredni stroški API-klicev (lokalno izvajanje: 0 €). Elektrika, nakup in amortizacija strojne opreme niso vključeni."

with st.sidebar:
    st.title("Seminarska naloga MVOP")
    st.caption("Daša Žnidarič · 2027")
    page = st.radio("Navigacija", [
        "Pregled", "Testni požari", "Rezultati sistemov",
        "Odločitvene metode", "Analiza občutljivosti", "Dokazi in priporočilo"
    ], label_visibility="collapsed")
    st.divider()
    st.caption(f"{len(evaluated)} shranjenih izvedb · {evaluated['fire'].nunique()} testnih požarov")
    st.caption("Lokalno vrednotenje · Qwen2.5 7B")

st.title(page)

if page == "Pregled":
    st.write("Primerjava determinističnega postopka in jezikovnih modelov pri analizi satelitskih podatkov NASA FIRMS in MTBS.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Testni požari", evaluated["fire"].nunique())
    c2.metric("Testne izvedbe", len(evaluated))
    c3.metric("Alternative", len(metrics))
    c4.metric("Sprejemljive", f"{len(eligible)}/{len(metrics)}")
    recommendation(base_ranks)
    st.subheader("Uspešnost in pravilne zavrnitve")
    long = metrics.melt(id_vars="system", value_vars=CRITERIA[:2],
                        var_name="Kriterij", value_name="Odstotek")
    long["Kriterij"] = long["Kriterij"].map(LABELS)
    fig = px.bar(long, x="system", y="Odstotek", color="Kriterij",
                 barmode="group", range_y=[0, 105], labels={"system": "Sistem"},
                 color_discrete_sequence=["#177b68", "#7d9bb8"])
    chart(fig)
    st.subheader("Razvrstitev sprejemljivih alternativ")
    rank_table(base_ranks)
    st.caption(cost_note)

elif page == "Testni požari":
    st.write("Izberi enega od šestih testnih požarov, pregled izvornih identifikatorjev in analiziranega območja.")
    refs = read_json(ROOT / "reference" / "test_answers.json", [])
    fire = st.selectbox("Požar", evaluated["fire"].unique().tolist())
    rows = evaluated[evaluated["fire"] == fire]
    slug = rows.iloc[0]["case_id"].rsplit("_", 1)[0]
    ref = next((r for r in refs if r["fire"] == fire), {})
    meta = read_json(ROOT / "data" / "bundles" / f"{slug}_Q2" / "metadata.json", {})
    start = ref.get("start_date", meta.get("start_date", "—"))
    end = ref.get("end_date", meta.get("end_date", "—"))
    cols = st.columns(3)
    cols[0].metric("Začetek analize (UTC)", start)
    cols[1].metric("Konec analize (UTC)", end)
    area = ref.get("area_km2")
    cols[2].metric("Površina MTBS", f"{area:.2f} km²" if area is not None else "—")
    st.markdown(f"[NASA FIRMS – arhiv]({FIRMS}) · [MTBS – Data Explorer]({MTBS})")
    if meta:
        fmt_table(pd.DataFrame(list(meta.get("sources", {}).values())))
    folder = PROCESSED / slug
    perimeter_path = folder / "perimeter.geojson"
    if perimeter_path.exists():
        try:
            import geopandas as gpd
            perimeter = gpd.read_file(perimeter_path).to_crs("EPSG:4326")
            minx, miny, maxx, maxy = perimeter.total_bounds
            st.caption(f"Prostorski obseg (EPSG:4326): dolžina {minx:.5f} do {maxx:.5f}; širina {miny:.5f} do {maxy:.5f}.")
        except Exception as exc:
            st.warning(f"Prostorskega obsega ni mogoče prebrati: {exc}")
    map_file = RESULTS / "maps" / f"{slug}.png"
    if map_file.exists():
        st.image(str(map_file), caption="Meja MTBS in zaznave FIRMS v 30-dnevnem časovnem oknu.", width=760)
    elif perimeter_path.exists() and (folder / "detections.csv").exists():
        try:
            import geopandas as gpd
            import matplotlib.pyplot as plt
            perimeter = gpd.read_file(perimeter_path).to_crs("EPSG:4326")
            detections = pd.read_csv(folder / "detections.csv")
            points = gpd.GeoDataFrame(detections, geometry=gpd.points_from_xy(
                detections.longitude, detections.latitude), crs="EPSG:4326")
            mask = points.geometry.intersects(perimeter.geometry.iloc[0])
            fig, ax = plt.subplots(figsize=(9, 6))
            perimeter.plot(ax=ax, facecolor="#e7b45b", edgecolor="#523b20", alpha=.32)
            points[~mask].plot(ax=ax, color="#8f99a5", markersize=3, alpha=.5, label="Zunaj")
            points[mask].plot(ax=ax, color="#d34e35", markersize=3, alpha=.6, label="Znotraj")
            minx, miny, maxx, maxy = perimeter.total_bounds
            ax.set(xlim=(minx-.1,maxx+.1), ylim=(miny-.1,maxy+.1),
                   xlabel="Geografska dolžina", ylabel="Geografska širina", title=fire)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as exc:
            st.warning(f"Zemljevida ni mogoče narisati: {exc}")
    else:
        st.info("Za prikaz zemljevida potrebuješ rezultate visualize_fires.py ali pripravljene prostorske datoteke.")
    st.caption("Zaznave niso število posameznih požarov; poligon MTBS predstavlja kartirano območje celotnega dogodka.")
    st.subheader("Rezultati po sistemih")
    summary = rows.groupby("system").agg(izvedbe=("correct","size"), pravilni=("correct","sum"))
    fmt_table(summary.reset_index().rename(columns={"system":"Sistem"}))

elif page == "Rezultati sistemov":
    st.write("Rezultati vseh alternativ, tudi tistih, ki ne izpolnjujejo minimalnih pogojev.")
    view = metrics[["system", *CRITERIA, "invented_ids", "invalid_sources", "errors", "eligible"]].copy()
    view["eligible"] = view["eligible"].map({True:"Da", False:"Ne"})
    fmt_table(names(view).rename(columns={"invented_ids":"Nedovoljeni ID-ji",
        "invalid_sources":"Neveljavni viri", "errors":"Napake izvajanja", "eligible":"Sprejemljiv"}))
    chart(px.bar(metrics, x="system", y="p95_seconds", color="system",
        color_discrete_map=COLORS, text="p95_seconds", labels={"system":"Sistem", "p95_seconds":"Čas p95 (s)"}))
    st.caption(cost_note)
    st.subheader("Nepravilne izvedbe")
    bad = evaluated[~evaluated["correct"]].copy()
    fmt_table(bad[["system","case_id","repetition","invented_ids","error"]].rename(columns={
        "system":"Sistem","case_id":"Primer","repetition":"Ponovitev",
        "invented_ids":"Nedovoljeni ID-ji","error":"Napaka"}))
    st.caption("Nedovoljeni ID-ji vključujejo identifikatorje, ki niso dovoljeni v konkretnem vhodnem paketu. Napačen vsebinski odgovor ni nujno programska napaka.")
    st.download_button("Prenesi metrike CSV", (RESULTS/"metrics.csv").read_bytes(), "metrics.csv", "text/csv")

elif page == "Odločitvene metode":
    st.write("Osnovna analiza vključuje samo sprejemljive alternative.")
    fmt_table(names(eligible[["system", *CRITERIA]]))
    fmt_table(pd.DataFrame({"Kriterij":[LABELS[c] for c in CRITERIA],
        "Smer":["MAX","MAX","MIN","MIN"],"Utež (%)":baseline*100}))
    st.metric("AHP – razmerje konsistentnosti CR", f"{cr*100:.2f} %")
    st.caption("Uteži temeljijo na primerjalni matriki v decision_methods.py. Potrditi jih mora kolega, če to še ni bilo opravljeno.")
    if base_ranks:
        tabs = st.tabs(list(base_ranks.keys()))
        for tab, (method, table) in zip(tabs, base_ranks.items()):
            with tab:
                if method == "AHP":
                    fmt_table(pd.DataFrame(AHP_MATRIX, index=["K1","K2","K3","K4"], columns=["K1","K2","K3","K4"]).reset_index(names="Kriterij"))
                    fmt_table(names(table).rename(columns={"score":"Prioriteta","rank":"Mesto"}), 6)
                    st.caption("Lokalne prioritete alternativ: neposredne vrednosti za koristi in recipročne za stroškovne kriterije; konstantne vrednosti imajo enake prioritete.")
                elif method == "TOPSIS":
                    _, details = topsis(eligible, baseline)
                    fmt_table(table.rename(columns={"system":"Sistem","d_plus":"d+","d_minus":"d−","score":"C*","rank":"Mesto"}),6)
                    with st.expander("Normalizacija, uteževanje, ideal in antiideal"):
                        for label, key in [("Normalizirana matrika","normalized"),("Utežena matrika","weighted")]:
                            st.write(label)
                            fmt_table(pd.DataFrame(details[key], columns=CRITERIA).assign(system=eligible.system).pipe(names),6)
                        fmt_table(pd.DataFrame({"Kriterij":[LABELS[c] for c in CRITERIA],"Ideal":details["ideal"],"Antiideal":details["antiideal"]}),6)
                elif method == "PROMETHEE II":
                    fmt_table(table.rename(columns={"system":"Sistem","rank":"Mesto"}),6)
                    _, pi = promethee(eligible, baseline)
                    with st.expander("Agregirane preference π(a,b)"):
                        fmt_table(pd.DataFrame(pi, columns=eligible.system.tolist()).assign(Sistem=eligible.system),6)
                    st.caption("Linearne preference. q = (0, 0, 0,5 s, 0 €), p = (10, 10, 10 s, 1 €); prva kriterija sta izražena v odstotnih točkah.")
                else:
                    fmt_table(table.drop(columns="score").rename(columns={"system":"Sistem","success":"Uspešnost",
                        "abstention":"Zavrnitve","speed":"Hitrost","cost":"Stroški","quality":"Kakovost",
                        "efficiency":"Učinkovitost","evaluation":"Ocena","rank":"Mesto"}))
                    st.caption("Kvalitativna pravila iz Python modela. To ni nadomestilo za oddajo izvornega modela .dxi.")
                    st.write("Kakovost = slabša od uspešnosti in zavrnitev; učinkovitost = slabša od hitrosti in stroškov. Visoka kakovost in visoka učinkovitost pomenita »zelo primerna«.")
        st.subheader("Primerjava razvrstitev")
        rank_table(base_ranks)
        st.write("Pri AHP in PROMETHEE lahko večja uspešnost pretehta daljši čas sistema E. TOPSIS poudari oddaljenost od idealne rešitve; DEXi uporablja diskretne kvalitativne razrede.")
    recommendation(base_ranks)
    st.caption(cost_note)

elif page == "Analiza občutljivosti":
    presets = {"Osnovni AHP": baseline*100, "Kakovost dokazov":[45,45,7,3],
               "Hitrost obdelave":[20,20,55,5]}
    scenario = st.radio("Scenarij", list(presets), horizontal=True)
    st.write("Prilagodi uteži. Aplikacija jih normalizira na 100 %; izločitveni pogoji ostanejo nespremenjeni.")
    cols = st.columns(2)
    raw = [cols[i%2].slider(LABELS[c], 0.0, 100.0, float(presets[scenario][i]),
                            step=.1, key=f"{scenario}_{c}") for i,c in enumerate(CRITERIA)]
    if sum(raw) <= 0:
        st.warning("Vsaj ena utež mora biti pozitivna.")
        st.stop()
    w = np.array(raw)/sum(raw)
    fmt_table(pd.DataFrame({"Kriterij":[LABELS[c] for c in CRITERIA],"Normalizirana utež (%)":w*100}))
    mode = st.selectbox("DEXi – pravila", ["quality","speed"],
                        index=int(scenario=="Hitrost obdelave"), key=f"dexi_{scenario}",
                        format_func=lambda x: "Kakovost dokazov" if x=="quality" else "Hitrost obdelave")
    st.caption("DEXi uporablja kvalitativna pravila, zato numerične uteži ne spreminjajo neposredno njegovih ocen.")
    current = ranked(eligible, w, mode)
    if current:
        rank_table(current)
        for method, df in current.items():
            with st.expander(f"{method} – spremenjeni rezultati"):
                fmt_table(df,6)
    recommendation(current)
    st.subheader("Izločanje posameznih požarov")
    st.caption("Ponovni izračun metrik in sprejemljivosti po izločitvi enega požara; pragovi so proporcionalno prilagojeni manjšemu vzorcu. DEXi tukaj uporablja osnovna pravila.")
    loo = leave_one_fire_out(evaluated, w)
    fmt_table(loo.rename(columns={"excluded_fire":"Izločeni požar","method":"Metoda","best":"Najboljši","eligible":"Sprejemljivi"}))

else:
    st.subheader("Izločitveni pogoji")
    checks = metrics[["system","solvable_correct","abstention_correct","invented_ids","eligible"]].copy()
    checks["Rešljive ≥ 20/24"] = checks["solvable_correct"] >= 20
    checks["Zavrnitve ≥ 10/12"] = checks["abstention_correct"] >= 10
    checks["Nedovoljeni ID-ji = 0"] = checks["invented_ids"] == 0
    fmt_table(checks.rename(columns={"system":"Sistem","solvable_correct":"Pravilne rešljive",
        "abstention_correct":"Pravilne zavrnitve","invented_ids":"Nedovoljeni ID-ji","eligible":"Sprejemljiv"}))
    recommendation(base_ranks)
    st.write("Priporočilo velja za opredeljene, strukturirane naloge ter izbrani nabor požarov, ne za splošno analizo požarov ali operativno napovedovanje.")
    st.caption(cost_note)
    st.subheader("Dokazi iz posamezne izvedbe")
    evidence_panel()

st.divider()
st.caption("Seminarska naloga MVOP · NASA FIRMS (VIIRS NOAA-20) in USGS/USFS MTBS · shranjeni eksperimentalni podatki")
