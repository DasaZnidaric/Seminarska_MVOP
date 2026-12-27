import json
import pandas as pd
import geopandas as gpd

from config import (
    FIRES,
    PROCESSED_DIR,
    TIME_WINDOW_DAYS
)

from experiment_config import CASES_DIR

cases = {
    "development": [],
    "test": []
}

for fire in FIRES:

    folder = PROCESSED_DIR / fire["slug"]

    perimeter = gpd.read_file(
        folder / "perimeter.geojson"
    )

    start = pd.Timestamp(
        perimeter.iloc[0]["ig_date"]
    )

    end = start + pd.Timedelta(
        days=TIME_WINDOW_DAYS - 1
    )

    start_date = start.strftime("%Y-%m-%d")
    end_date = end.strftime("%Y-%m-%d")

    name = fire["name"]
    slug = fire["slug"]

    common = {
        "fire": name,
        "fire_slug": slug,
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC"
    }

    q1 = {
        **common,
        "case_id": f"{slug}_Q1",
        "type": "lookup",
        "question": (
            f"Kolikšna je kartirana površina "
            f"požara {name} po podatkih MTBS? "
            "Navedi površino v akrih in km2 "
            "ter identifikator vira."
        ),
        "available_data": ["mtbs"]
    }

    spatial_question = (
        f"Koliko zaznav VIIRS NOAA-20 "
        f"leži znotraj meje MTBS požara {name} "
        f"od {start_date} do {end_date} "
        "(vključno, UTC)? "
        "Upoštevaj confidence n in h, "
        "odstrani identične zapise in vključi "
        "točke na meji poligona. "
        "Navedi identifikatorje virov."
    )

    q2 = {
        **common,
        "case_id": f"{slug}_Q2",
        "type": "spatial",
        "question": spatial_question,
        "available_data": ["mtbs", "firms"]
    }

    q3 = {
        **common,
        "case_id": f"{slug}_Q3",
        "type": "missing_data",
        "question": spatial_question,
        "available_data": ["firms"]
    }

    cases[fire["split"]].extend([q1, q2, q3])

for split, items in cases.items():

    path = CASES_DIR / f"{split}.json"

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            items,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"{split}: {len(items)} vprašanj")
    print(f"Shranjeno: {path}")