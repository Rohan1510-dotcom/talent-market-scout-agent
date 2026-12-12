"""Shared run loop for the CLI and the web UI.

`step()` runs the graph until it either pauses at an interrupt() or finishes.
Resuming is just calling `step()` again with Command(resume=...) on the same
thread_id: the checkpointer restores the state and the paused node re-runs,
this time receiving the user's reply from interrupt().
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from langgraph.types import Command

from .state import ScoutContext, initial_state

NODE_LABELS = {
    "intake": "Reading the request",
    "clarify": "Applying your answers",
    "plan_search": "Planning the search",
    "review_plan": "Search plan ready",
    "search_agent": "Model choosing searches",
    "tools": "Fetching postings from the jobs API",
    "check_results": "Checking we have enough postings",
    "broaden": "Too few postings - broadening the search",
    "analyse_batch": "Analysing a batch of postings",
    "aggregate": "Computing pay, skills and demand stats",
    "write_brief": "Writing the brief",
    "finalize": "Rendering and saving preferences",
}


def step(graph, payload: Any, thread_id: str, context: ScoutContext,
         on_progress: Callable[[str, dict], None] | None = None) -> tuple[str, Any]:
    """Returns ("interrupt", interrupt_value) or ("done", final_state)."""
    config = {"configurable": {"thread_id": thread_id}}
    for chunk in graph.stream(payload, config, context=context, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                return "interrupt", update[0].value
            if on_progress:
                on_progress(node, update or {})
    return "done", graph.get_state(config).values


def start_payload(request: str) -> dict:
    return initial_state(request)


def resume_payload(reply: Any) -> Command:
    return Command(resume=reply)


def save_run(state: dict, out_dir: str | Path, transcript: list[dict]) -> Path:
    """Write brief.json, brief.md, postings.json (evidence) and the HITL transcript."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
    ext = {e["posting_id"]: e for e in state.get("extractions", [])}
    evidence = [{**{k: p[k] for k in ("id", "title", "company", "location", "created", "salary_min", "salary_max",
                                      "salary_period", "salary_source", "salary_text", "publisher", "url", "query")},
                 "llm_relevant": ext.get(p["id"], {}).get("is_relevant"),
                 "llm_skills": ext.get(p["id"], {}).get("skills")} for p in state.get("postings", [])]
    (out / "postings.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "transcript.json").write_text(json.dumps({"request": state.get("request"), "pauses": transcript},
                                                    indent=2, ensure_ascii=False), encoding="utf-8")
    return out
