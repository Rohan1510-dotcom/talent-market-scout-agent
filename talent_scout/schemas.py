"""Pydantic models.

Two kinds of schema live here:
* LLM output schemas (IntakeAssessment, SearchPlan, BatchExtraction, BriefDraft):
  what the model must return via structured output. Field descriptions double as
  instructions to the model.
* The final MarketBrief: assembled by code from the LLM draft plus computed
  statistics, so every number in it comes from the postings, not from the model.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

WorkMode = Literal["remote", "hybrid", "onsite", "any"]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# --------------------------------------------------------------------------- #
# LLM output schemas
# --------------------------------------------------------------------------- #
class IntakeAssessment(BaseModel):
    """Parsed hiring request plus a judgement on whether it is clear enough to search."""

    role: str | None = Field(None, description="Specific job title to research, e.g. 'Data Analyst'. Null if not stated.")
    location: str | None = Field(None, description="City or region as it should be searched, e.g. 'Bangalore', 'Austin, Texas'. Null if not stated.")
    country_code: str | None = Field(None, description="Two-letter ISO country code for the location (e.g. 'in', 'us', 'gb'). Null if unknown.")
    seniority: str | None = Field(None, description="Seniority if stated or clearly implied: junior, mid, senior, lead. Null otherwise.")
    work_mode: WorkMode | None = Field(None, description="remote / hybrid / onsite if stated, otherwise null.")
    currency: str | None = Field(None, description="ISO currency the user wants, if stated. Null otherwise.")
    is_clear: bool = Field(description="True only if role AND location are specific enough to run a meaningful job search.")
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="0-3 short, targeted questions that resolve the ambiguities. Empty when is_clear is true.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Reasonable defaults you assumed for details the user did not give (e.g. 'all seniority levels').",
    )


class SearchPlan(BaseModel):
    """How the agent will search the jobs API."""

    title_variants: list[str] = Field(description="2-4 job titles employers actually use for this role, most common first.")
    location: str = Field(description="Location string for the jobs API. Empty string means the whole country.")
    country_code: str = Field(description="Two-letter ISO country code.")
    max_days_old: int = Field(30, description="Only postings newer than this many days (7-60).")
    target_postings: int = Field(100, description="How many relevant postings we aim to collect (50-300).")
    rationale: str = Field(description="One sentence explaining the plan.")


class PostingExtraction(BaseModel):
    posting_id: str = Field(description="The id exactly as given in the input.")
    is_relevant: bool = Field(description="True if this posting is genuinely for the target role (right function and roughly right level).")
    skills: list[str] = Field(
        default_factory=list,
        description="Concrete skills/tools/qualifications explicitly mentioned in this posting, canonical names (e.g. 'PostgreSQL' not 'Postgres', 'Power BI', 'Excel'). Max 12. No generic fluff like 'team player'.",
    )
    work_mode: WorkMode = Field("any", description="remote / hybrid / onsite if the posting says so, else 'any'.")


class BatchExtraction(BaseModel):
    postings: list[PostingExtraction]


class InsightDraft(BaseModel):
    statement: str = Field(description="One specific finding, quoting the numbers from the cited facts.")
    fact_ids: list[str] = Field(description="IDs of the facts (from the facts table) that support this statement.")


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers and confidence are attached afterwards by code."""

    summary: str = Field(description="2-3 sentences on the market for this role and location, using the facts.")
    insights: list[InsightDraft] = Field(description="4-6 insights covering demand, pay, skills and competition.")
    suggested_title: str = Field(description="Job title to advertise, chosen from the most common titles seen.")
    top_skills: list[str] = Field(description="3-6 skills to lead the job description with, chosen from the skills facts.")
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One line justifying the outlook with the signals.")


# --------------------------------------------------------------------------- #
# Final brief (assembled by code)
# --------------------------------------------------------------------------- #
class Insight(BaseModel):
    statement: str
    confidence: Confidence
    postings_count: int = Field(description="Postings behind this insight (smallest sample among the cited facts).")
    fact_ids: list[str]


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    p25: float
    median: float
    p75: float
    based_on_postings: int


class SkillStat(BaseModel):
    skill: str
    postings: int
    share: float = Field(description="Share of analysed relevant postings mentioning the skill (0-1).")


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: SalaryBand | None
    salary_note: str
    top_skills: list[SkillStat]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_asked: list[QA]
    search_queries: list[str]
    fetch_attempts: int
    postings_fetched: int
    postings_analysed: int
    relevant_postings: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    country_code: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    facts: list[dict] = Field(description="Every computed fact the insights can cite: id, statement, n, confidence.")
    top_employers: list[dict]
    run_notes: RunNotes
