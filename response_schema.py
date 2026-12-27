from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str
    event_id: str | None = None
    download_id: str | None = None


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: Literal[
        "area_acres",
        "area_km2",
        "detections_inside"
    ]

    value: float
    unit: Literal["acres", "km2", "detections"]


class Response(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "ok",
        "nezadostni podatki"
    ]

    findings: list[Finding] = Field(
        default_factory=list
    )

    sources: list[Source] = Field(
        default_factory=list
    )

    missing_data: list[str] = Field(
        default_factory=list
    )