import json
import time
import ollama
import pandas as pd
import geopandas as gpd

from pathlib import Path

from response_schema import Response
from systems.system_a import solve as solve_a

from experiment_config import (
    MODEL,
    TEMPERATURE,
    SEED,
    NUM_CTX,
    NUM_PREDICT,
    TIMEOUT_SECONDS,
    MAX_TOOL_CALLS,
    MAX_LLM_CALLS
)


SYSTEM_PROMPT = """
Si analitik satelitskih podatkov o požarih.

Pravila:
- Uporabljaj samo posredovane podatke in orodja.
- Ne izmišljaj si vrednosti ali identifikatorjev virov.
- Navedi zahtevane vrednosti, enote in vire.
- Če manjkajo nujni podatki, vrni status
  "nezadostni podatki".
- Pri manjkajočih podatkih navedi manjkajoči vir.
- Pri pretvorbi površine uporabi:
  1 acre = 0.0040468564224 km2.
- Pri prostorskem izračunu seštej število zaznav
  znotraj poligona iz vseh podanih skupin.
- Odgovori izključno v zahtevani obliki JSON.
"""

SYSTEM_PROMPT += "\nJSON shema:\n" + json.dumps(
    Response.model_json_schema(),
    ensure_ascii=False
)


class FireTools:

    def __init__(self, bundle_dir):

        self.bundle_dir = Path(bundle_dir)

        with open(
            self.bundle_dir / "metadata.json",
            encoding="utf-8"
        ) as file:
            self.metadata = json.load(file)

    def get_metadata(self):
        """Vrne razpoložljive vire in časovno obdobje."""

        return self.metadata

    def get_mtbs_data(self):
        """Vrne kartirano površino in identifikator MTBS."""

        path = self.bundle_dir / "perimeter.geojson"

        if not path.exists():
            return {
                "error": "missing_data",
                "missing_data": ["MTBS perimeter"]
            }

        mtbs = gpd.read_file(path)
        row = mtbs.iloc[0]

        return {
            "dataset": "MTBS",
            "event_id": str(row["event_id"]),
            "area_acres": float(row["burnbndac"])
        }

    def get_firms_data(self):
        """Vrne podatke o razpoložljivih zaznavah FIRMS."""

        path = self.bundle_dir / "detections.csv"

        if not path.exists():
            return {
                "error": "missing_data",
                "missing_data": ["NASA FIRMS detections"]
            }

        df = pd.read_csv(path)

        return {
            "dataset": "NASA FIRMS VIIRS NOAA-20",
            "download_id": self.metadata[
                "sources"
            ]["firms"]["download_id"],
            "available_rows": len(df)
        }

    def spatial_analysis(self):
        """
        Izvede prostorsko analizo zaznav FIRMS
        glede na poligon MTBS.
        Vrne delne rezultate po skupinah.
        """

        perimeter_path = (
            self.bundle_dir / "perimeter.geojson"
        )

        detections_path = (
            self.bundle_dir / "detections.csv"
        )

        missing = []

        if not perimeter_path.exists():
            missing.append("MTBS perimeter")

        if not detections_path.exists():
            missing.append("NASA FIRMS detections")

        if missing:
            return {
                "error": "missing_data",
                "missing_data": missing
            }

        perimeter = gpd.read_file(
            perimeter_path
        ).to_crs("EPSG:4326")

        df = pd.read_csv(detections_path)

        df = df.drop_duplicates().copy()

        df["acq_date"] = pd.to_datetime(
            df["acq_date"]
        )

        start = pd.Timestamp(
            self.metadata["start_date"]
        )

        end = pd.Timestamp(
            self.metadata["end_date"]
        ) + pd.Timedelta(days=1)

        df = df[
            (df["acq_date"] >= start)
            & (df["acq_date"] < end)
            & (df["confidence"].isin(["n", "h"]))
            & (df["satellite"] == "N20")
        ]

        points = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(
                df["longitude"],
                df["latitude"]
            ),
            crs="EPSG:4326"
        )

        polygon = perimeter.geometry.iloc[0]

        # Delni rezultati po datumih
        points["inside"] = (
            points.geometry.intersects(polygon)
        )

        daily_counts = (
            points.groupby("acq_date")["inside"]
            .sum()
        )

        groups = [
            {
                "date": date.strftime("%Y-%m-%d"),
                "inside": int(count)
            }
            for date, count in daily_counts.items()
        ]

        return {
            "groups": groups,
            "sources": self.metadata["sources"]
        }


def tool_definition(name, description):

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }


TOOLS = [
    tool_definition(
        "get_metadata",
        "Pridobi razpoložljive vire in časovno obdobje."
    ),
    tool_definition(
        "get_mtbs_data",
        "Pridobi kartirano površino in MTBS event ID."
    ),
    tool_definition(
        "get_firms_data",
        "Pridobi informacije o zaznavah NASA FIRMS."
    ),
    tool_definition(
        "spatial_analysis",
        "Izvede prostorsko analizo in vrne delne rezultate."
    )
]


def verify_response(response, expected, metadata):

    if response.status != expected.status:
        return False

    if set(response.missing_data) != set(expected.missing_data):
        return False

    if len(response.findings) != len(expected.findings):
        return False

    for expected_finding in expected.findings:

        matches = [
            finding
            for finding in response.findings
            if finding.metric == expected_finding.metric
            and finding.unit == expected_finding.unit
        ]

        if len(matches) != 1:
            return False

        tolerance = (
            0.01
            if expected_finding.metric == "area_km2"
            else 0
        )

        if not abs(
            matches[0].value - expected_finding.value
        ) <= tolerance + 1e-9:
            return False

    actual_sources = {
        (s.dataset, s.event_id, s.download_id)
        for s in response.sources
    }

    expected_sources = {
        (s.dataset, s.event_id, s.download_id)
        for s in expected.sources
    }

    allowed_sources = {
        (
            s["dataset"],
            s.get("event_id"),
            s.get("download_id")
        )
        for s in metadata["sources"].values()
    }

    if not actual_sources.issubset(allowed_sources):
        return False

    if expected.status == "nezadostni podatki":
        return True

    return actual_sources == expected_sources


def solve(system, question, bundle_dir, trace=None):

    if system not in ["B", "C", "D", "E"]:
        raise ValueError("Neznan sistem.")

    fire_tools = FireTools(bundle_dir)

    functions = {
        "get_metadata": fire_tools.get_metadata,
        "get_mtbs_data": fire_tools.get_mtbs_data,
        "get_firms_data": fire_tools.get_firms_data,
        "spatial_analysis": fire_tools.spatial_analysis
    }

    if trace is None:
        trace = []
    started = time.perf_counter()

    llm_calls = 0
    tool_calls = 0

    options = {
        "temperature": TEMPERATURE,
        "seed": SEED,
        "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT,
        "num_gpu": 0 if system == "E" else 999
    }

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": question
        }
    ]

    def chat(use_tools=False):

        nonlocal llm_calls

        remaining = TIMEOUT_SECONDS - (
            time.perf_counter() - started
        )

        if remaining <= 0:
            raise TimeoutError("Časovna omejitev.")

        if llm_calls >= MAX_LLM_CALLS:
            raise RuntimeError("Preveč klicev LLM.")

        llm_calls += 1

        client = ollama.Client(timeout=remaining)

        kwargs = {
            "model": MODEL,
            "messages": messages,
            "options": options,
            "keep_alive": "10m"
        }

        if use_tools:
            kwargs["tools"] = TOOLS
        else:
            kwargs["format"] = (
                Response.model_json_schema()
            )

        result = client.chat(**kwargs)

        trace.append({
            "type": "llm",
            "response": result.model_dump(mode="json")
        })

        if time.perf_counter() - started > TIMEOUT_SECONDS:
            raise TimeoutError("Časovna omejitev.")

        return result

    # SISTEM B: en sam poziv brez orodij
    if system == "B":

        prepared = {
            "metadata": fire_tools.get_metadata(),
            "mtbs": fire_tools.get_mtbs_data()
        }

        if "koliko zaznav" in question.lower():

            prepared["firms"] = (
                fire_tools.get_firms_data()
            )

            prepared["spatial_groups"] = (
                fire_tools.spatial_analysis()
            )

        messages.append({
            "role": "user",
            "content": (
                "Pripravljeni vhodni podatki:\n"
                + json.dumps(
                    prepared,
                    ensure_ascii=False
                )
            )
        })

        trace.append({
            "type": "prepared_input",
            "data": prepared
        })

        result = chat()

        response = Response.model_validate_json(
            result.message.content
        )

        return response, trace

    # SISTEMI C, D in E: agent z orodji
    messages.append({
        "role": "user",
        "content": (
            "Za pridobivanje podatkov uporabi "
            "razpoložljiva orodja."
        )
    })

    # Rezerviramo en klic za končni odgovor
    # in pri D/E še enega za morebitni popravek.
    reserved = 2 if system in ["D", "E"] else 1

    while (
        tool_calls < MAX_TOOL_CALLS
        and llm_calls < MAX_LLM_CALLS - reserved
    ):

        result = chat(use_tools=True)

        messages.append(result.message)

        calls = result.message.tool_calls or []

        if not calls:
            break

        for call in calls:

            if tool_calls >= MAX_TOOL_CALLS:
                break

            name = call.function.name

            if name not in functions:
                raise ValueError(
                    f"Nedovoljeno orodje: {name}"
                )

            output = functions[name]()
            tool_calls += 1

            trace.append({
                "type": "tool",
                "name": name,
                "output": output
            })

            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": json.dumps(
                    output,
                    ensure_ascii=False
                )
            })

    messages.append({
        "role": "user",
        "content": (
            "Sedaj vrni končni strukturiran JSON odgovor."
        )
    })

    result = chat()

    response = Response.model_validate_json(
        result.message.content
    )

    # SISTEMA D in E: dodatno preverjanje
    if system in ["D", "E"]:

        # Ponovni deterministični izračun iz
        # trenutnega vhodnega paketa.
        # Ne bere referenčnih odgovorov.
        checked = solve_a(question, bundle_dir)

        valid = verify_response(response, checked, fire_tools.metadata)

        trace.append({
            "type": "verification",
            "valid": valid,
            "computed": checked.model_dump()
        })

        if not valid:

            messages.append(result.message)

            messages.append({
                "role": "user",
                "content": (
                    "Preverjanje je odkrilo napako. "
                    "Popravi odgovor na podlagi "
                    "preverjenih vhodnih podatkov:\n"
                    + checked.model_dump_json()
                )
            })

            result = chat()

            response = Response.model_validate_json(
                result.message.content
            )

            if not verify_response(response, checked, fire_tools.metadata):

                trace.append({
                    "type": "verification_failed"
                })

                response = Response(
                    status="nezadostni podatki",
                    findings=[],
                    sources=[],
                    missing_data=(
                        checked.missing_data
                        if checked.status == "nezadostni podatki"
                        else ["verification_failed"]
                    )
                )

    return response, trace