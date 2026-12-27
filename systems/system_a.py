import json
import pandas as pd
import geopandas as gpd

from pathlib import Path

from response_schema import Response, Finding, Source

ACRES_TO_KM2 = 0.0040468564224


def solve(question: str, bundle_dir: Path) -> Response:

    bundle_dir = Path(bundle_dir)

    perimeter_path = bundle_dir / "perimeter.geojson"
    detections_path = bundle_dir / "detections.csv"

    with open(
        bundle_dir / "metadata.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    question = question.lower()

    # Določitev zahtevane operacije
    if "koliko zaznav" in question:
        operation = "spatial"

    elif "površina" in question:
        operation = "lookup"

    else:
        raise ValueError("Nepodprta operacija.")

    # Preverjanje dostopnosti podatkov
    missing = []

    if not perimeter_path.exists():
        missing.append("MTBS perimeter")

    if operation == "spatial":
        if not detections_path.exists():
            missing.append("NASA FIRMS detections")

    if missing:
        return Response(
            status="nezadostni podatki",
            findings=[],
            sources=[],
            missing_data=missing
        )

    # Branje poligona MTBS
    perimeter = gpd.read_file(
        perimeter_path
    ).to_crs("EPSG:4326")

    if len(perimeter) != 1:
        raise ValueError("Nepričakovano število poligonov.")

    event_id = str(perimeter.iloc[0]["event_id"])

    mtbs_source = Source(
        dataset="MTBS",
        event_id=event_id
    )

    # Q1: kartirana površina
    if operation == "lookup":

        acres = float(
            perimeter.iloc[0]["burnbndac"]
        )

        km2 = round(acres * ACRES_TO_KM2, 2)

        return Response(
            status="ok",
            findings=[
                Finding(
                    metric="area_acres",
                    value=acres,
                    unit="acres"
                ),
                Finding(
                    metric="area_km2",
                    value=km2,
                    unit="km2"
                )
            ],
            sources=[mtbs_source],
            missing_data=[]
        )

    # Q2: prostorski izračun
    detections = pd.read_csv(detections_path)

    detections = detections.drop_duplicates().copy()

    detections["acq_date"] = pd.to_datetime(
        detections["acq_date"]
    )

    start = pd.Timestamp(metadata["start_date"])
    end = pd.Timestamp(metadata["end_date"])

    detections = detections[
        (detections["acq_date"] >= start)
        & (detections["acq_date"] < end + pd.Timedelta(days=1))
        & (detections["confidence"].isin(["n", "h"]))
        & (detections["satellite"] == "N20")
    ]

    points = gpd.GeoDataFrame(
        detections,
        geometry=gpd.points_from_xy(
            detections["longitude"],
            detections["latitude"]
        ),
        crs="EPSG:4326"
    )

    polygon = perimeter.geometry.iloc[0]

    count = int(
        points.geometry.intersects(polygon).sum()
    )

    firms_source = Source(
        dataset="NASA FIRMS VIIRS NOAA-20",
        download_id=metadata["sources"]["firms"]["download_id"]
    )

    return Response(
        status="ok",
        findings=[
            Finding(
                metric="detections_inside",
                value=count,
                unit="detections"
            )
        ],
        sources=[mtbs_source, firms_source],
        missing_data=[]
    )