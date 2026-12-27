import json
import pandas as pd
import geopandas as gpd

from config import (
    FIRES,
    PROCESSED_DIR,
    REFERENCE_DIR,
    TARGET_CRS,
    ACRES_TO_KM2,
    TIME_WINDOW_DAYS
)

REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

results = []

for fire in FIRES:

    folder = PROCESSED_DIR / fire["slug"]

    perimeter = gpd.read_file(
        folder / "perimeter.geojson"
    ).to_crs(TARGET_CRS)

    detections = pd.read_csv(
        folder / "detections.csv"
    )

    # Pretvorba koordinat v geografske točke
    points = gpd.GeoDataFrame(
        detections,
        geometry=gpd.points_from_xy(
            detections["longitude"],
            detections["latitude"]
        ),
        crs=TARGET_CRS
    )

    # Prostorsko preverjanje
    polygon = perimeter.geometry.iloc[0]

    # intersects vključuje tudi točke na meji
    inside = points[
        points.geometry.intersects(polygon)
    ]

    area_acres = float(
        perimeter.iloc[0]["burnbndac"]
    )

    area_km2 = area_acres * ACRES_TO_KM2

    start = pd.Timestamp(
        perimeter.iloc[0]["ig_date"]
    )

    end = start + pd.Timedelta(
        days=TIME_WINDOW_DAYS - 1
    )

    result = {
        "fire": fire["name"],
        "split": fire["split"],
        "event_id": fire["event_id"],
        "firms_file": (
            f"fire_archive_J1V-C2_{fire['firms_id']}.csv"
        ),
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "timezone": "UTC",
        "area_acres": area_acres,
        "area_km2": round(area_km2, 2),
        "detections_filtered": len(points),
        "detections_inside": len(inside),
        "detections_outside": len(points) - len(inside)
    }

    results.append(result)

    print("\n" + "=" * 60)
    print("Požar:", fire["name"])
    print("Površina (km2):", round(area_km2, 2))
    print("Filtrirane zaznave:", len(points))
    print("Zaznave znotraj:", len(inside))

# Ločeno shranjevanje razvojnih in testnih odgovorov
for split in ["development", "test"]:

    subset = [
        r for r in results if r["split"] == split
    ]

    with open(
        REFERENCE_DIR / f"{split}_answers.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            subset, file,
            indent=4,
            ensure_ascii=False
        )

pd.DataFrame(results).to_csv(
    REFERENCE_DIR / "reference_summary.csv",
    index=False
)

print("\nReferenčni izračuni shranjeni.")