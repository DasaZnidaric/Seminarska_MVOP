import json
import time

from systems.system_a import solve
from experiment_config import CASES_DIR, BASE_DIR

with open(
    CASES_DIR / "development.json",
    encoding="utf-8"
) as file:
    cases = json.load(file)

for case in cases:

    bundle_dir = (
        BASE_DIR
        / "data"
        / "bundles"
        / case["case_id"]
    )

    start = time.perf_counter()

    response = solve(
        case["question"],
        bundle_dir
    )

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 70)
    print("Primer:", case["case_id"])
    print("Vprašanje:", case["question"])

    print("\nOdgovor:")
    print(response.model_dump_json(indent=4))

    print("\nČas izvajanja:", round(elapsed, 6), "s")