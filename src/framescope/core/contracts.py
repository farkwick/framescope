from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class TimeSpan(Contract):
    """Half-open interval on the source presentation timeline, in microseconds."""

    start_us: int
    end_us: int

    @model_validator(mode="after")
    def check_order(self):
        if self.end_us <= self.start_us:
            raise ValueError("end_us must be greater than start_us")
        return self


class Finding(Contract):
    topic: str = Field(min_length=1)
    kind: Literal["observation", "inference"]
    data: dict[str, JsonValue]
    span: TimeSpan | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)


class Analysis(Contract):
    analyzer: str = Field(min_length=1)
    version: str = Field(min_length=1)
    findings: tuple[Finding, ...]


class Report(Contract):
    schema_version: Literal["0.1"] = "0.1"
    source: str
    analyses: tuple[Analysis, ...]
