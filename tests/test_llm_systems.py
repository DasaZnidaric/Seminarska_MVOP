import json
import time
import ollama

from systems.llm_systems import solve

from experiment_config import (
    BASE_DIR,
    CASES_DIR,
    RESULTS_DIR,
    MODEL,
    NUM_CTX
)

with open(
    CASES_DIR / "development.json",
    encoding="utf-8"
) as file:
    cases = json.load(file)

results = []

for system in ["B", "C", "D", "E"]:

    print("\n" + "#" * 70)
    print("SISTEM:", system)
    print("#" * 70)

    # Ogrevanje modela pred meritvami
    ollama.generate(
        model=MODEL,
        prompt="OK",
        options={
            "num_gpu": 0 if system == "E" else 999,
            "num_ctx": NUM_CTX,
            "num_predict": 1
        },
        keep_alive="10m"
    )

    print(ollama.ps())

    for case in cases:

        bundle_dir = (
            BASE_DIR
            / "data"
            / "bundles"
            / case["case_id"]
        )

        print("\nPrimer:", case["case_id"])

        start = time.perf_counter()

        record = {
            "system": system,
            "case_id": case["case_id"]
        }

        try:

            response, trace = solve(
                system,
                case["question"],
                bundle_dir
            )

            record["response"] = response.model_dump()
            record["trace"] = trace
            record["error"] = None

            print(
                response.model_dump_json(indent=4)
            )

        except Exception as error:

            record["response"] = None
            record["error"] = str(error)

            print("NAPAKA:", error)

        elapsed = time.perf_counter() - start

        record["elapsed_seconds"] = elapsed

        print("Čas:", round(elapsed, 3), "s")

        results.append(record)

        # Sprotno shranjevanje rezultatov
        with open(
            RESULTS_DIR / "development_llm.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

print("\nRazvojni preizkus zaključen.")