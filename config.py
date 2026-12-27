from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
FIRMS_DIR = DATA_DIR / "firms"
MTBS_PATH = (
    DATA_DIR / "mtbs" / "mtbs_perimeter_data"
    / "mtbs_perims_DD.shp"
)

PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = BASE_DIR / "reference"

CONFIDENCE_FILTER = ["n", "h"]
TIME_WINDOW_DAYS = 30
TARGET_CRS = "EPSG:4326"
ACRES_TO_KM2 = 0.0040468564224

FIRES = [
    {
        "name": "Moose Fire",
        "slug": "moose",
        "state": "Idaho",
        "event_id": "ID4537511409120220717",
        "firms_id": "868692",
        "split": "development"
    },
    {
        "name": "Bedrock Fire",
        "slug": "bedrock",
        "state": "Oregon",
        "event_id": "OR4397112254620230723",
        "firms_id": "868709",
        "split": "development"
    },
    {
        "name": "Ross Fork Fire",
        "slug": "ross_fork",
        "state": "Idaho",
        "event_id": "ID4381111498020220814",
        "firms_id": "868694",
        "split": "test"
    },
    {
        "name": "Bootleg Fire",
        "slug": "bootleg",
        "state": "Oregon",
        "event_id": "OR4261612142120210706",
        "firms_id": "868696",
        "split": "test"
    },
    {
        "name": "Twentyfive Mile Fire",
        "slug": "twentyfive_mile",
        "state": "Washington",
        "event_id": "WA4797312030420210815",
        "firms_id": "868697",
        "split": "test"
    },
    {
        "name": "Schneider Springs Fire",
        "slug": "schneider_springs",
        "state": "Washington",
        "event_id": "WA4684012114620210804",
        "firms_id": "868710",
        "split": "test"
    },
    {
        "name": "Cooks Peak Fire",
        "slug": "cooks_peak",
        "state": "New Mexico",
        "event_id": "NM3624410503720220417",
        "firms_id": "868699",
        "split": "test"
    },
    {
        "name": "Hermits Peak Fire",
        "slug": "hermits_peak",
        "state": "New Mexico",
        "event_id": "NM3571810539920220406",
        "firms_id": "868700",
        "split": "test"
    }
]