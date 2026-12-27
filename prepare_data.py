import pandas as pd
import geopandas as gpd

from config import (
    FIRES,
    FIRMS_DIR,
    MTBS_PATH,
    PROCESSED_DIR,
    CONFIDENCE_FILTER,
    TIME_WINDOW_DAYS,
    TARGET_CRS
)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Izberemo samo zahtevane identifikatorje MTBS
event_ids = ", ".join(
    f"'{fire['event_id']}'" for fire in FIRES
)

mtbs = gpd.read_file(
    MTBS_PATH,
    engine="pyogrio",
    where=f"event_id IN ({event_ids})"
)

mtbs = mtbs.to_crs(TARGET_CRS)

print("Najdenih MTBS zapisov:", len(mtbs))

for fire in FIRES:

    print("\n" + "=" * 60)
    print("Požar:", fire["name"])

    output_dir = PROCESSED_DIR / fire["slug"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # Izbor poligona MTBS
    perimeter = mtbs[
        mtbs["event_id"] == fire["event_id"]
    ].copy()

    if len(perimeter) != 1:
        raise ValueError(
            f"Nepričakovano število MTBS zapisov: "
            f"{fire['name']}"
        )

    if (
        perimeter.geometry.is_empty.any()
        or perimeter.geometry.isna().any()
        or not perimeter.geometry.is_valid.all()
    ):
        raise ValueError(
            f"Neveljavna geometrija: {fire['name']}"
        )

    # Določitev časovnega obdobja
    start_date = pd.Timestamp(
        perimeter.iloc[0]["ig_date"]
    ).normalize()

    end_date = start_date + pd.Timedelta(
        days=TIME_WINDOW_DAYS
    )

    # Branje podatkov NASA FIRMS
    csv_path = (
        FIRMS_DIR
        / f"fire_archive_J1V-C2_{fire['firms_id']}.csv"
    )

    firms = pd.read_csv(csv_path)

    original_count = len(firms)

    # Odstranjevanje identičnih zapisov
    firms = firms.drop_duplicates().copy()

    firms["acq_date"] = pd.to_datetime(
        firms["acq_date"], errors="raise"
    )

    # Filtriranje podatkov
    firms = firms[
        (firms["acq_date"] >= start_date)
        & (firms["acq_date"] < end_date)
        & (firms["confidence"].isin(CONFIDENCE_FILTER))
        & (firms["satellite"] == "N20")
    ].copy()

    # Shranjevanje pripravljenih podatkov
    perimeter.to_file(
        output_dir / "perimeter.geojson",
        driver="GeoJSON",
        index=False
    )

    firms.to_csv(
        output_dir / "detections.csv",
        index=False
    )

    print("Event ID:", fire["event_id"])
    print("Začetek:", start_date.date())
    print(
        "Konec:",
        (end_date - pd.Timedelta(days=1)).date()
    )
    print("Prvotno število zaznav:", original_count)
    print("Po filtriranju:", len(firms))
    print("Površina (akri):", perimeter.iloc[0]["burnbndac"])
    print("Podatki shranjeni:", output_dir)

print("\nPriprava podatkov zaključena.")