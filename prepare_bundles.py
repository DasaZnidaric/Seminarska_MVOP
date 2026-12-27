import json
import shutil

from config import FIRES, PROCESSED_DIR
from experiment_config import CASES_DIR, BASE_DIR

BUNDLES_DIR = BASE_DIR / "data" / "bundles"
BUNDLES_DIR.mkdir(parents=True, exist_ok=True)

fire_config = {
    fire["slug"]: fire for fire in FIRES
}

for split in ["development", "test"]:

    with open(
        CASES_DIR / f"{split}.json",
        encoding="utf-8"
    ) as file:
        cases = json.load(file)

    for case in cases:

        fire = fire_config[case["fire_slug"]]

        source_dir = (
            PROCESSED_DIR / case["fire_slug"]
        )

        bundle_dir = BUNDLES_DIR / case["case_id"]

        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)

        bundle_dir.mkdir(parents=True)

        sources = {}

        if "mtbs" in case["available_data"]:

            shutil.copy2(
                source_dir / "perimeter.geojson",
                bundle_dir / "perimeter.geojson"
            )

            sources["mtbs"] = {
                "dataset": "MTBS",
                "event_id": fire["event_id"]
            }

        if "firms" in case["available_data"]:

            shutil.copy2(
                source_dir / "detections.csv",
                bundle_dir / "detections.csv"
            )

            sources["firms"] = {
                "dataset": "NASA FIRMS VIIRS NOAA-20",
                "download_id": fire["firms_id"]
            }

        metadata = {
            "fire": case["fire"],
            "start_date": case["start_date"],
            "end_date": case["end_date"],
            "timezone": "UTC",
            "sources": sources
        }

        with open(
            bundle_dir / "metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(f"Paket pripravljen: {case['case_id']}")

print("\nPriprava podatkovnih paketov zaključena.")