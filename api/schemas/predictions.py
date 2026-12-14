"""Request and response models for the prediction, analytics and response endpoints."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CazaCode = Literal["10", "21", "22", "23", "24", "25", "26", "31", "32", "33", "34", "35",
                   "36", "37", "51", "52", "53", "54", "55", "61", "62", "63", "71", "72",
                   "73", "74"]
CrashType = Literal["vehicle_vehicle", "single_vehicle", "pedestrian", "motorcycle", "truck",
                    "truck_motorcycle", "other"]
PlanId = Literal["current", "relocate_pmedian", "relocate_max_coverage", "expand_to_lrc",
                 "redesign_pmedian"]


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    available: bool
    version: str | None = None
    description: str | None = None


class RiskRequest(BaseModel):
    caza_code: CazaCode = Field(examples=["10"], description="Two-digit caza (district) code")
    week: date = Field(examples=["2019-06-10"],
                       description="Any day of the target week (2016-04 to 2024-07)")


class RiskForecast(BaseModel):
    caza_code: str
    caza: str
    week: date
    expected_reports: float = Field(description="Expected LOCR crash reports that week")
    p_at_least_one: float
    interval80_low: float
    interval80_high: float
    observed_reports: int = Field(description="What LOCR actually recorded")
    out_of_sample: bool = Field(description="True when the model never saw this week")
    risk_rank: int = Field(description="1 = highest expected count among the 26 cazas")


class RiskMap(BaseModel):
    week: date
    model_version: str
    out_of_sample: bool
    districts: list[RiskForecast]


class SeverityRequest(BaseModel):
    caza_code: CazaCode = Field(examples=["53"])
    crash_type: CrashType = Field(examples=["truck_motorcycle"])
    hour: int = Field(ge=0, le=23, description="Hour the report was posted (0-23)")
    day_of_week: int = Field(ge=0, le=6, description="0 = Monday ... 6 = Sunday")
    month: int = Field(ge=1, le=12)
    n_cars: int = Field(1, ge=0, le=10)
    n_bikes: int = Field(0, ge=0, le=10)
    n_trucks: int = Field(0, ge=0, le=10)
    pedestrian: bool = False
    barrier: bool = False
    on_highway: bool = Field(False, description="Report names a highway or motorway")
    precip_mm: float = Field(0.0, ge=0, le=300, description="Rain that day (mm)")
    temperature_c: float = Field(20.0, ge=-15, le=50, description="Mean air temperature that day")


class SeverityPrediction(BaseModel):
    p_fatal: float = Field(description="Probability the crash is fatal, given a casualty")
    base_rate: float = Field(description="Fatal share of casualty crashes, 2016-2018")
    relative_to_average: float
    band: Literal["low", "typical", "elevated", "high"]
    contributions: dict[str, float] = Field(
        description="Log-odds contribution of each input group against an average crash")
    model_version: str


class SimulationRequest(BaseModel):
    plan: PlanId = "current"
    calls_per_year: int = Field(3766, ge=1, le=50_000,
                                description="Default: CAS injury crashes per year 2016-2018")
    units_per_base: int = Field(1, ge=1, le=5)
    reps: int = Field(3, ge=1, le=5)
    seed: int = Field(0, ge=0)
    speed_factor: float = Field(1.0, gt=0.2, le=1.5, description="1 = free-flow speeds")


class SimulationResult(BaseModel):
    model_config = ConfigDict(extra="allow")
    plan: str
    calls_per_year: int
    mean: dict[str, float]
    min: dict[str, float]
    max: dict[str, float]
    model_version: str
