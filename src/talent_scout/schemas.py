from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    role: str = Field(min_length=1, description="Requested job role")
    location: str = Field(min_length=1, description="City, region, or country")
    seniority: str | None = None
    work_arrangement: str | None = None
    currency: str | None = None
    extra_details: str | None = None


class SearchPlan(BaseModel):
    titles: list[str] = Field(min_length=1, max_length=8)
    location: str
    country_code: str = Field(min_length=2, max_length=2)
    days_back: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=30, ge=5, le=100)
    rationale: str


class JobPosting(BaseModel):
    id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    url: str | None = None
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_period: str | None = None
    currency: str | None = None


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_behind: int = Field(ge=0)
    caveat: str | None = None


class SalaryAnalysis(BaseModel):
    currency: str
    period: Literal["year", "month", "week", "day", "hour", "mixed", "unknown"]
    min: float | None = None
    median: float | None = None
    middle_50_low: float | None = None
    middle_50_high: float | None = None
    max: float | None = None
    disclosed_count: int = Field(ge=0)
    disclosed_share: float = Field(ge=0, le=1)


class SkillFinding(BaseModel):
    skill: str
    posting_count: int = Field(ge=0)
    share: float = Field(ge=0, le=1)


class MarketAnalysis(BaseModel):
    relevant_postings: int = Field(ge=0)
    recent_postings_30d: int = Field(ge=0)
    top_employers: list[dict[str, str | int]] = Field(default_factory=list)
    compensation: SalaryAnalysis
    skills: list[SkillFinding] = Field(default_factory=list)
    analysis_notes: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: dict[str, str | list[str]]
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str
    run_notes: dict[str, object]
    analysis: MarketAnalysis
