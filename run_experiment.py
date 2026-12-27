import json
import time
import platform
import ollama

from datetime import datetime, timezone

from systems.system_a import solve as solve_a
from systems.llm_systems import solve as solve_llm

from experiment_config import (
    BASE_DIR,
    CASES_DIR,
    RESULTS_DIR,
    MODEL,
    MODEL_ID,
    QUANTIZATION,
    TEMPERATURE,
    SEED,
    NUM_CTX,
    NUM_PREDICT,
    TIMEOUT_SECONDS,
    MAX_TOOL_CALLS,
    MAX_LLM_CALLS,
    REPETITIONS,
    SYSTEMS
)

OUTPUT = RESULTS_DIR / "experiment_results.jsonl"
CONFIG_OUTPUT = RESULTS_DIR / "experiment_config.json"

with open(
    CASES_DIR / "test.json",
    encoding="utf-8"
) as file:
    cases = json.load(file)

assert len(cases) == 18

configuration = {
    "model": MODEL,
    "model_id": MODEL_ID,
    "quantization": QUANTIZATION,
    "temperature": TEMPERATURE,
    "seed": SEED,
    "num_ctx": NUM_CTX,
    "num_predict": NUM_PREDICT,
    "timeout_seconds": TIMEOUT_SECONDS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_llm_calls": MAX_LLM_CALLS,
    "repetitions": REPETITIONS,
    "systems": SYSTEMS,
    "test_cases": len(cases),
    "platform": platform.platform(),
    "python_version": platform.python_version(),
    "gpu": "NVIDIA GeForce RTX 4070",
    "gpu_vram_mib": 12282,
    "execution": {
        "A": "CPU",
        "B": "GPU",
        "C": "GPU",
        "D": "GPU",
        "E": "CPU"
    }
}

# Preverjanje konfiguracije pri nadaljevanju
if CONFIG_OUTPUT.exists():

    with open(CONFIG_OUTPUT, encoding="utf-8") as file:
        previous_config = json.load(file)

    if previous_config != configuration:
        raise RuntimeError(
            "Konfiguracija se je spremenila. "
            "Ne združuj rezultatov različnih konfiguracij."
        )

else:

    with open(
        CONFIG_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
            ensure_ascii=False
        )

# Preverjanje že izvedenih testov
completed = set()

if OUTPUT.exists():

    with open(OUTPUT, encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)

            completed.add((
                record["system"],
                record["case_id"],
                record["repetition"]
            ))

total = len(SYSTEMS) * len(cases) * REPETITIONS
counter = len(completed)

print("Skupno število izvedb:", total)
print("Že izvedenih:", counter)

experiment_start = time.perf_counter()

for system in SYSTEMS:

    pending = [
        (case, repetition)
        for repetition in range(1, REPETITIONS + 1)
        for case in cases
        if (
            system,
            case["case_id"],
            repetition
        ) not in completed
    ]

    if not pending:
        continue

    print("\n" + "=" * 70)
    print("SISTEM", system)
    print("=" * 70)

    hardware = None

    # Ogrevanje modela pred meritvami
    if system != "A":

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

        hardware = ollama.ps().model_dump(mode="json")

        print("Izvajalno okolje:", hardware)

        loaded = next(
            m for m in hardware["models"]
            if m["model"] == MODEL
        )

        if not loaded["digest"].startswith(MODEL_ID):
            raise RuntimeError("Napačna različica modela.")

        if system == "E" and loaded["size_vram"] != 0:
            raise RuntimeError("Sistem E ni na CPU.")

        if system != "E" and loaded["size_vram"] != loaded["size"]:
            raise RuntimeError("Model ni v celoti na GPU.")

    for case, repetition in pending:

        bundle_dir = (
            BASE_DIR
            / "data"
            / "bundles"
            / case["case_id"]
        )

        trace = []

        record = {
            "system": system,
            "case_id": case["case_id"],
            "fire": case["fire"],
            "type": case["type"],
            "question": case["question"],
            "repetition": repetition,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "hardware": hardware,
            "response": None,
            "error": None,
            "trace": trace
        }

        start = time.perf_counter()

        try:

            if system == "A":

                response = solve_a(
                    case["question"],
                    bundle_dir
                )

            else:

                response, trace = solve_llm(
                    system,
                    case["question"],
                    bundle_dir,
                    trace=trace
                )

            record["response"] = response.model_dump()

        except Exception as error:

            record["error"] = (
                f"{type(error).__name__}: {error}"
            )

        elapsed = time.perf_counter() - start

        record["elapsed_seconds"] = elapsed
        record["trace"] = trace

        if elapsed > TIMEOUT_SECONDS:
            record["error"] = "Timeout"

        # Sprotno shranjevanje
        with open(
            OUTPUT,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

        counter += 1

        status = (
            "NAPAKA"
            if record["error"]
            else record["response"]["status"]
        )

        print(
            f"[{counter}/{total}] "
            f"{system} | "
            f"{case['case_id']} | "
            f"ponovitev {repetition} | "
            f"{elapsed:.2f} s | "
            f"{status}",
            flush=True
        )

elapsed_total = (
    time.perf_counter() - experiment_start
)

print("\nEksperiment zaključen.")
print("Število izvedb:", counter)
print("Čas:", round(elapsed_total / 60, 2), "min")
print("Rezultati:", OUTPUT)