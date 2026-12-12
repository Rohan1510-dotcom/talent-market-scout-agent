"""Typed graph state.

Fields are grouped by the stage that writes them. Fields annotated with a
reducer are *accumulated* across nodes (and across parallel branches) instead of
being overwritten.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def _dedupe_key(p: dict) -> str:
    """Same job reposted under a new id: same normalised title + company + location."""
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()  # noqa: E731
    return f"{norm(p.get('title'))}|{norm(p.get('company'))}|{norm(p.get('location'))}"


def merge_postings(existing: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Reducer: append new postings, dropping duplicates by job id or by title+company+location.

    Being a reducer means several parallel tool calls can each add postings and
    LangGraph merges them safely.
    """
    merged = list(existing or [])
    seen_ids = {p["id"] for p in merged}
    seen_keys = {_dedupe_key(p) for p in merged}
    for p in new or []:
        key = _dedupe_key(p)
        if p["id"] in seen_ids or key in seen_keys:
            continue
        merged.append(p)
        seen_ids.add(p["id"])
        seen_keys.add(key)
    return merged


class ScoutState(TypedDict, total=False):
    # --- 1. Intake: the request and what we parsed from it --------------------
    request: str                     # raw hiring request as typed by the user
    role: str | None                 # e.g. "Data Analyst"
    location: str | None             # e.g. "Bangalore" ("" = whole country)
    country_code: str | None         # ISO country code for the jobs API, e.g. "in"
    seniority: str | None
    work_mode: str | None            # remote / hybrid / onsite / any
    currency: str | None             # currency the user asked for (may differ from local)
    is_clear: bool                   # intake's verdict -> routing decision #1

    # --- 2. Human-in-the-loop clarification ----------------------------------
    pending_questions: list[str]                               # questions for the next pause
    clarifications: Annotated[list[dict], operator.add]        # [{question, answer}], appended per round
    clarify_rounds: int                                        # caps the clarify loop

    # --- 3. Search plan and fetching ----------------------------------------
    search_plan: dict                                          # SearchPlan as dict (user may edit it)
    messages: Annotated[list[AnyMessage], add_messages]        # LLM <-> search_jobs tool conversation
    search_turns: int                                          # LLM turns in the current fetch attempt
    postings: Annotated[list[dict], merge_postings]            # deduplicated raw postings
    search_log: Annotated[list[dict], operator.add]            # every tool call: query, found, errors
    fetch_attempts: int                                        # broadening retries used (0-2)
    relevant_count: int                                        # title-matched postings -> routing decision #2

    # --- 4. Analysis --------------------------------------------------------
    extractions: Annotated[list[dict], operator.add]           # per-posting LLM output, from parallel batches
    stats: dict                                                # deterministic numbers + citable facts

    # --- 5. Output ----------------------------------------------------------
    brief: dict                                                # MarketBrief as JSON
    brief_markdown: str

    # --- Run notes (append-only) -------------------------------------------
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]


class BatchInput(TypedDict):
    """Private state handed to each parallel analyse_batch branch by Send()."""

    batch_id: int
    role: str
    variants: list[str]     # title variants, for the keyword fallback
    postings: list[dict]


@dataclass
class ScoutContext:
    """Per-run settings passed via `context=` (not part of the checkpointed state)."""

    user_id: str = "default"      # namespace for long-term preferences in the Store
    review_plan: bool = True      # enable the second pause (approve / edit search plan)


def initial_state(request: str) -> dict[str, Any]:
    return {"request": request.strip(), "clarify_rounds": 0, "fetch_attempts": 0, "search_turns": 0}
