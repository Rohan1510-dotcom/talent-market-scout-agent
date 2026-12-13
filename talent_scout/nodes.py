"""Graph nodes and routing functions.

Each node reads the typed state, does one job, and returns only the fields it
changes. LLM calls go through two small helpers (`structured_call`,
`call_search_llm`) so they can be stubbed in tests and so retry behaviour is
defined in one place. Every LLM call has a deterministic fallback: the run
degrades (and says so in the run notes) instead of crashing.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from . import prompts
from .analysis import LEVELS, canonical_skill, compute_stats, fallback_outlook, scan_skills, title_matches
from .config import (SUPPORTED_COUNTRIES, BATCH_SIZE, MAX_CLARIFY_ROUNDS, MAX_FETCH_RETRIES, MAX_POSTINGS_ANALYSED,
                     MAX_SEARCH_TURNS, MIN_RELEVANT_POSTINGS, MIN_SALARIES_FOR_BAND, get_llm)
from .memory import load_preferences, save_preferences
from .render import render_markdown
from .schemas import (QA, BatchExtraction, BriefDraft, HiringOutlook, Insight, IntakeAssessment, MarketBrief,
                      Recommendations, RunNotes, SalaryBand, SearchPlan, SkillStat)
from .state import BatchInput, ScoutContext, ScoutState
from . import tools
from .tools import search_jobs


# --------------------------------------------------------------------------- #
# LLM helpers
# --------------------------------------------------------------------------- #
def structured_call(schema, system: str, user: str):
    """Structured output via the model's native schema support, retried on malformed output."""
    runnable = get_llm().with_structured_output(schema).with_retry(stop_after_attempt=3)
    result = runnable.invoke([SystemMessage(system), HumanMessage(user)])
    if result is None:
        raise ValueError(f"Model returned no {schema.__name__}")
    return result


def call_search_llm(messages):
    """The model with the jobs tool bound: it decides which searches to run."""
    return get_llm().bind_tools([search_jobs]).invoke(messages)


def _ctx(runtime: Runtime[ScoutContext] | None) -> ScoutContext:
    return (runtime.context if runtime and runtime.context else None) or ScoutContext()


def _store(runtime: Runtime | None):
    return runtime.store if runtime else None


# --------------------------------------------------------------------------- #
# 1. Intake  (+ routing decision #1)
# --------------------------------------------------------------------------- #
def intake(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    ctx = _ctx(runtime)
    prefs = load_preferences(_store(runtime), ctx.user_id)
    clar = state.get("clarifications", [])
    rounds = state.get("clarify_rounds", 0)
    warnings: list[str] = []

    try:
        a: IntakeAssessment = structured_call(
            IntakeAssessment,
            prompts.INTAKE_SYSTEM.format(
                countries=", ".join(f"{k}: {v}" for k, v in SUPPORTED_COUNTRIES.items()),
                preferences=json.dumps(prefs) if prefs else "none"),
            prompts.INTAKE_USER.format(
                request=state["request"],
                clarifications="\n".join(f"Q: {c['question']}\nA: {c['answer']}" for c in clar) or "none"),
        )
    except Exception as exc:  # LLM down: parse "Role, Location" literally and ask for what's missing
        warnings.append(f"Intake LLM call failed ({type(exc).__name__}); parsed the request literally.")
        role, _, location = state["request"].partition(",")
        a = IntakeAssessment(role=role.strip() or None, location=location.strip() or None,
                             country_code=prefs.get("country_code"), is_clear=False)

    country = (a.country_code or "").lower().strip()
    country = country if country in SUPPORTED_COUNTRIES else None

    # Deterministic guards on top of the model's judgement.
    is_clear = bool(a.is_clear and a.role and a.location is not None and country)
    questions = [q.strip() for q in a.clarifying_questions if q.strip()][:3]
    if not is_clear and not questions:
        if not a.role:
            questions.append("Which job title are you hiring for (e.g. 'Data Analyst', 'Civil Engineer')?")
        if a.location is None:
            questions.append("Which city or region should I research?")
        if not country:
            questions.append("Which country is that in? Supported: " + ", ".join(c.upper() for c in SUPPORTED_COUNTRIES) + ".")
        questions = questions[:3] or ["Could you give a more specific job title and location?"]

    update: dict = {"pending_questions": questions if not is_clear else [], "warnings": warnings}

    if not is_clear and rounds < MAX_CLARIFY_ROUNDS:
        update["is_clear"] = False
        return update

    # Clear, or out of clarification rounds: proceed with explicit assumptions.
    assumptions = list(a.assumptions)
    if not is_clear:
        assumptions.append(f"Request was still ambiguous after {rounds} clarification rounds; proceeded with best-guess values.")
    role = a.role or state["request"]
    if not country:
        country = prefs.get("country_code") or "us"
        assumptions.append(f"Country not determined; used {country.upper()}"
                           + (" (your saved preference)." if prefs.get("country_code") else " (default)."))
    local_currency = SUPPORTED_COUNTRIES[country]
    currency = (a.currency or "").upper() or None
    if not currency and prefs.get("currency"):
        currency = prefs["currency"]
        assumptions.append(f"Currency {currency} taken from your saved preferences.")
    if currency and currency != local_currency:
        warnings.append(f"Salaries are reported in {local_currency} (the local currency of the postings); "
                        f"no conversion to {currency} was applied to keep every figure traceable.")
    return {
        **update,
        "is_clear": True,
        "pending_questions": [],
        "role": role,
        "location": a.location or "",
        "country_code": country,
        "seniority": a.seniority,
        "work_mode": a.work_mode or "any",
        "currency": currency,  # None = report in local currency; only explicit choices are remembered
        "assumptions": assumptions,
        "warnings": warnings,
    }


def route_after_intake(state: ScoutState) -> str:
    """Decision #1: pause to ask the user, or go straight to planning."""
    return "plan_search" if state.get("is_clear") else "clarify"


# --------------------------------------------------------------------------- #
# 2. Human-in-the-loop clarification
# --------------------------------------------------------------------------- #
def clarify(state: ScoutState) -> dict:
    """Pause the graph and ask the user. On resume, `interrupt` returns the answers.

    Nothing runs before interrupt(), because the node is re-executed from the
    top when the graph resumes.
    """
    questions = state.get("pending_questions") or []
    answer = interrupt({"type": "clarify", "request": state["request"], "questions": questions})

    if isinstance(answer, dict):
        answers = [str(answer.get(q, "")) for q in questions]
    elif isinstance(answer, (list, tuple)):
        answers = [str(a) for a in answer] + [""] * (len(questions) - len(answer))
    else:  # a single free-text reply covers all questions
        answers = [str(answer)] + [""] * (len(questions) - 1)
    qa = [{"question": q, "answer": (a.strip() or "(no answer)")} for q, a in zip(questions, answers)]
    return {"clarifications": qa, "clarify_rounds": state.get("clarify_rounds", 0) + 1}


# --------------------------------------------------------------------------- #
# 3. Plan, optional plan review, tool-calling search
# --------------------------------------------------------------------------- #
def _clean_plan(plan: dict, state: ScoutState) -> dict:
    titles = []
    for t in plan.get("title_variants") or []:
        t = re.sub(r"\s+", " ", str(t)).strip()
        if t and t.lower() not in {x.lower() for x in titles}:
            titles.append(t)
    return {
        "title_variants": titles[:5] or [state["role"]],
        "location": str(plan.get("location") if plan.get("location") is not None else state.get("location", "")).strip(),
        "country_code": state["country_code"],  # never let the model change the country
        "max_days_old": max(7, min(int(plan.get("max_days_old") or 30), 90)),
        "target_postings": max(MIN_RELEVANT_POSTINGS, min(int(plan.get("target_postings") or 100), MAX_POSTINGS_ANALYSED)),
        "rationale": plan.get("rationale", ""),
    }


def plan_search(state: ScoutState) -> dict:
    try:
        plan = structured_call(
            SearchPlan, prompts.PLAN_SYSTEM,
            prompts.PLAN_USER.format(role=state["role"], location=state.get("location") or "(whole country)",
                                     country_code=state["country_code"], seniority=state.get("seniority") or "any",
                                     work_mode=state.get("work_mode") or "any"),
        ).model_dump()
        warnings = []
    except Exception as exc:
        plan = {"title_variants": [state["role"]], "location": state.get("location", ""), "rationale": "Fallback plan."}
        warnings = [f"Planning LLM call failed ({type(exc).__name__}); searched the role title as given."]
    return {"search_plan": _clean_plan(plan, state), "warnings": warnings}


def review_plan(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Second pause: the user approves or edits the plan before any API calls."""
    if not _ctx(runtime).review_plan:
        return {}
    plan = state["search_plan"]
    reply = interrupt({"type": "review_plan", "plan": plan})
    if not isinstance(reply, dict) or reply.get("action", "approve") == "approve" and len(reply) <= 1:
        return {}
    edited = {**plan, **{k: v for k, v in reply.items() if k in {"title_variants", "location", "max_days_old"}}}
    if isinstance(edited["title_variants"], str):
        edited["title_variants"] = [t for t in edited["title_variants"].split(",")]
    new_plan = _clean_plan(edited, state)
    return {"search_plan": new_plan,
            "assumptions": [f"User edited the search plan: titles={new_plan['title_variants']}, "
                            f"location='{new_plan['location'] or 'whole country'}', last {new_plan['max_days_old']} days."]}


def search_agent(state: ScoutState) -> dict:
    """The model decides which search_jobs calls to make (and whether to retry any)."""
    turns = state.get("search_turns", 0)
    plan = state["search_plan"]
    history = state.get("messages") or []
    new_msgs = []
    if not history:
        new_msgs = [SystemMessage(prompts.SEARCH_SYSTEM.format(plan=json.dumps(plan, indent=2), budget=tools.API_BUDGET)),
                    HumanMessage("Start the search now.")]
    warnings = []
    try:
        ai = call_search_llm(history + new_msgs)
    except Exception as exc:
        ai = None
        warnings.append(f"Search LLM call failed ({type(exc).__name__}).")

    if turns == 0 and (ai is None or not getattr(ai, "tool_calls", None)):
        # Safety net: the model didn't search, so run the plan's queries directly.
        attempt = state.get("fetch_attempts", 0)
        ai = AIMessage(content="", tool_calls=[
            {"name": "search_jobs", "type": "tool_call", "id": f"plan_{attempt}_{i}",
             "args": {"title": t, "location": plan["location"], "max_days_old": plan["max_days_old"],
                      "pages": 3 if i == 0 else 1}}
            for i, t in enumerate(plan["title_variants"])])
        warnings.append("Model did not call the jobs tool; executed the search plan directly.")
    elif ai is None or (ai.tool_calls and turns + 1 >= MAX_SEARCH_TURNS):
        ai = AIMessage(content="Search complete (turn limit reached).")
    return {"messages": new_msgs + [ai], "search_turns": turns + 1, "warnings": warnings}


def route_after_search(state: ScoutState) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "check_results"


def route_after_tools(state: ScoutState) -> str:
    """Hand the results back to the model only if a search failed or came back empty,
    so it can retry with another title. If every search worked there is nothing for
    the model to decide, and skipping that call saves a few seconds per run."""
    tool_results = []
    for msg in reversed(state["messages"]):
        if msg.type != "tool":
            break
        tool_results.append(msg.content)
    if any(r.startswith("ERROR") or r.startswith("Fetched 0 ") for r in tool_results):
        return "search_agent"
    return "check_results"


# --------------------------------------------------------------------------- #
# Routing decision #2: enough postings?
# --------------------------------------------------------------------------- #
def check_results(state: ScoutState) -> dict:
    variants = state["search_plan"]["title_variants"]
    relevant = sum(title_matches(p["title"], variants + [state["role"]]) for p in state.get("postings", []))
    update: dict = {"relevant_count": relevant}
    if relevant < MIN_RELEVANT_POSTINGS and state.get("fetch_attempts", 0) >= MAX_FETCH_RETRIES:
        update["warnings"] = [f"Only {relevant} title-matched postings after {MAX_FETCH_RETRIES} broadened searches "
                              f"(target {MIN_RELEVANT_POSTINGS}); findings are directional."]
    elif relevant < MIN_RELEVANT_POSTINGS and api_budget_used(state):
        update["warnings"] = [f"Only {relevant} title-matched postings and the run's jobs-API budget "
                              f"({tools.API_BUDGET} calls) is spent, so no further broadening; findings are directional."]
    return update


def route_after_check(state: ScoutState):
    """Broaden and fetch again, or fan out one analysis branch per batch (Send API)."""
    if (state["relevant_count"] < MIN_RELEVANT_POSTINGS and state.get("fetch_attempts", 0) < MAX_FETCH_RETRIES
            and not jobs_api_unusable(state)):
        return "broaden"
    sends = make_batches(state)
    return sends or "aggregate"


def api_budget_used(state: ScoutState) -> bool:
    return sum(e.get("live_api_calls", 0) for e in state.get("search_log", [])) >= tools.API_BUDGET


def limit_sentences(text: str, n: int) -> str:
    """Keep at most n sentences (the spec asks for a 2-3 sentence summary)."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", (text or "").strip())
    return " ".join(parts[:n])


def jobs_api_unusable(state: ScoutState) -> bool:
    """Missing/rejected credentials or the run's call budget spent: broadening can't help."""
    log = state.get("search_log", [])
    fatal = ("not set", "HTTP 401", "HTTP 403", "quota used up")
    bad_auth = bool(log) and all(e["returned"] == 0 and any(m in err for err in e["errors"] for m in fatal) for e in log)
    return bad_auth or api_budget_used(state)


def make_batches(state: ScoutState) -> list[Send]:
    variants = state["search_plan"]["title_variants"] + [state["role"]]
    postings = state.get("postings", [])
    # Title-matched postings first, then newest first; cap the total analysed.
    ordered = sorted(postings, key=lambda p: (not title_matches(p["title"], variants), _neg_ts(p.get("created"))))
    ordered = ordered[:MAX_POSTINGS_ANALYSED]
    return [Send("analyse_batch", {"batch_id": i // BATCH_SIZE, "role": state["role"], "variants": variants,
                                   "postings": ordered[i:i + BATCH_SIZE]})
            for i in range(0, len(ordered), BATCH_SIZE)]


def _neg_ts(created: str | None) -> float:
    try:
        return -datetime.fromisoformat((created or "").replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def broaden(state: ScoutState) -> dict:
    """Widen the search deterministically: 1st retry = longer window + generic titles,
    2nd retry = whole country."""
    attempt = state.get("fetch_attempts", 0) + 1
    plan = dict(state["search_plan"])
    if attempt == 1:
        plan["max_days_old"] = min(max(plan["max_days_old"] * 2, 30), 90)
        generic = [re.sub(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|mid[- ]level|entry[- ]level)\b", "", t,
                          flags=re.I).strip() for t in plan["title_variants"] + [state["role"]]]
        plan["title_variants"] = list(dict.fromkeys(plan["title_variants"] + [g for g in generic if g]))[:5]
        note = f"Broadening #1: extended the window to {plan['max_days_old']} days and added generic title variants."
    elif plan["location"]:
        plan["location"] = ""
        note = (f"Broadening #2: searched all of {plan['country_code'].upper()} instead of '{state.get('location')}'; "
                f"figures describe the national market.")
    else:
        plan["max_days_old"] = 90
        note = "Broadening #2: already country-wide, so extended the window to 90 days."
    msg = HumanMessage(prompts.BROADEN_MESSAGE.format(relevant=state["relevant_count"], target=MIN_RELEVANT_POSTINGS,
                                                      attempt=attempt, max_retries=MAX_FETCH_RETRIES,
                                                      plan=json.dumps(plan, indent=2)))
    return {"search_plan": plan, "fetch_attempts": attempt, "search_turns": 0, "messages": [msg], "assumptions": [note]}


# --------------------------------------------------------------------------- #
# 4. Parallel batch analysis + deterministic aggregation
# --------------------------------------------------------------------------- #
def _extract(postings: list[dict], role: str) -> dict[str, dict]:
    """One LLM call over a list of postings -> {posting_id: extraction}. Invented ids are dropped.

    The model sees short ids ("1", "2", ...) instead of the API's job ids. JSearch ids are
    100+ characters, and copying them back made up most of the model's output: output
    length drives latency, and long ids were sometimes mis-copied (= skipped postings).
    """
    short_to_real = {str(i): p["id"] for i, p in enumerate(postings, 1)}
    payload = [{"posting_id": short, "title": p["title"], "company": p["company"],
                "location": p["location"], "description": p["description"]}
               for short, p in zip(short_to_real, postings)]
    result: BatchExtraction = structured_call(BatchExtraction, prompts.ANALYSE_SYSTEM.format(role=role),
                                              json.dumps(payload, ensure_ascii=False))
    out = {}
    for e in result.postings:
        real = short_to_real.get(e.posting_id.strip())
        if real:
            out[real] = {**e.model_dump(), "posting_id": real}
    return out


def analyse_batch(inp: BatchInput) -> dict:
    batch = inp["postings"]
    warnings = []
    try:
        got = _extract(batch, inp["role"])
        skipped = [p for p in batch if p["id"] not in got]
        if got and skipped:  # long batches: the model sometimes skips a few; ask once more for just those
            got.update(_extract(skipped, inp["role"]))
    except Exception as exc:
        got = {}
        warnings.append(f"Analysis batch {inp['batch_id']} failed ({type(exc).__name__}); used keyword fallback for {len(batch)} postings.")

    out = []
    for p in batch:
        if p["id"] in got:
            out.append(got[p["id"]])
        else:  # model skipped this posting: keyword fallback, flagged
            out.append({"posting_id": p["id"], "is_relevant": title_matches(p["title"], inp["variants"]),
                        "skills": scan_skills(p["description"]), "work_mode": "any", "fallback": True})
    missing = len(batch) - len(got)
    if got and missing:
        warnings.append(f"Batch {inp['batch_id']}: model skipped {missing} postings; keyword fallback used for those.")
    return {"extractions": out, "warnings": warnings}


def aggregate(state: ScoutState) -> dict:
    local_currency = SUPPORTED_COUNTRIES[state["country_code"]]
    return {"stats": compute_stats(state.get("postings", []), state.get("extractions", []),
                                   state["search_plan"]["title_variants"], local_currency)}


# --------------------------------------------------------------------------- #
# 5. Structured brief
# --------------------------------------------------------------------------- #
def write_brief(state: ScoutState) -> dict:
    stats = state["stats"]
    facts = {f["id"]: f for f in stats["facts"]}
    location = state.get("location") or f"all of {state['country_code'].upper()}"
    warnings: list[str] = []
    context = (f"requested seniority: {state.get('seniority') or 'all levels'}; "
               f"{stats['relevant_postings']} relevant of {stats['postings_analysed']} analysed postings; "
               f"broadening retries used: {state.get('fetch_attempts', 0)}; "
               f"notes: {'; '.join(state.get('assumptions', [])) or 'none'}")
    try:
        draft: BriefDraft = structured_call(
            BriefDraft, prompts.BRIEF_SYSTEM,
            prompts.BRIEF_USER.format(role=state["role"], location=location, country_code=state["country_code"],
                                      context=context, facts="\n".join(
                                          f"- [{f['id']}] (n={f['n']}, {f['confidence']}) {f['statement']}" for f in facts.values())))
    except Exception as exc:
        draft = None
        warnings.append(f"Brief LLM call failed ({type(exc).__name__}); brief assembled from computed facts only.")

    # Insights: keep only those citing real facts; numbers/confidence come from the facts.
    insights: list[Insight] = []
    for d in (draft.insights if draft else []):
        cited = [facts[i] for i in d.fact_ids if i in facts]
        if not cited:
            continue
        insights.append(Insight(statement=d.statement, fact_ids=[f["id"] for f in cited],
                                postings_count=min(f["n"] for f in cited),
                                confidence=min((f["confidence"] for f in cited), key=LEVELS.index)))
    if len(insights) < 2:  # LLM failed or cited nothing valid: use the key facts directly
        for fid in ("volume.relevant", "salary.range", "recency.last_7_days", "employers.top"):
            if fid in facts and fid not in {i for ins in insights for i in ins.fact_ids}:
                f = facts[fid]
                insights.append(Insight(statement=f["statement"], fact_ids=[fid], postings_count=f["n"], confidence=f["confidence"]))

    # Skills to lead with: must exist in the counted skills.
    counted = {s["skill"]: s for s in stats.get("skills", [])}
    chosen = []
    for s in (draft.top_skills if draft else []):
        c = canonical_skill(s)
        if c in counted and c not in chosen:
            chosen.append(c)
    for s in counted:
        if len(chosen) >= 5:
            break
        if s not in chosen:
            chosen.append(s)
    top_skills = [SkillStat(**counted[s]) for s in chosen[:6]]

    sal = stats.get("salary")
    band = SalaryBand(currency=sal["currency"], p25=sal["p25"], median=sal["median"], p75=sal["p75"],
                      based_on_postings=sal["n"]) if sal and sal.get("band_ok", True) else None
    if band:
        salary_note = (f"Advertise {sal['currency']} {sal['p25']:,}-{sal['p75']:,} (middle 50% of {sal['n']} disclosed "
                       f"salaries); go above the median {sal['currency']} {sal['median']:,} to stand out.")
    elif sal:
        figures = ", ".join(f"{sal['currency']} {v:,}" for v in sal.get("values", []))
        verb = "states" if sal["n"] == 1 else "state"
        salary_note = (f"No band recommended: only {sal['n']} of {stats['relevant_postings']} relevant postings {verb} pay "
                       f"({figures} a year), too few to represent the market (a band needs {MIN_SALARIES_FOR_BAND}). "
                       f"Treat {'it' if sal['n'] == 1 else 'these'} as anecdotal and benchmark with the client's own data.")
    else:
        salary_note = "No relevant posting states pay, so no band can be recommended; benchmark with the client's own data."

    top_titles = stats.get("top_titles") or [{"title": state["role"]}]
    if draft:
        outlook = HiringOutlook(rating=draft.hiring_outlook, reason=draft.outlook_reason)
        summary, title = draft.summary, draft.suggested_title or top_titles[0]["title"]
    else:
        rating, reason = fallback_outlook(stats)
        outlook = HiringOutlook(rating=rating, reason=reason)
        summary = (f"{stats['relevant_postings']} relevant {state['role']} postings were found for {location}. "
                   + (f"Disclosed pay has a median of {sal['currency']} {sal['median']:,} per year. " if band else "")
                   + (f"Most-requested skills: {', '.join(s.skill for s in top_skills[:3])}." if top_skills else ""))
        title = top_titles[0]["title"]

    if stats["relevant_postings"] < MIN_RELEVANT_POSTINGS:
        warnings.append(f"Thin evidence: only {stats['relevant_postings']} relevant postings; treat every insight as directional.")

    all_warnings = state.get("warnings", []) + warnings
    brief = MarketBrief(
        role=state["role"], location=location, country_code=state["country_code"],
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        summary=limit_sentences(summary, 3), insights=insights[:6],
        recommendations=Recommendations(suggested_title=title, salary_band=band, salary_note=salary_note, top_skills=top_skills),
        hiring_outlook=outlook, facts=list(facts.values()), top_employers=stats.get("top_employers", []),
        run_notes=RunNotes(
            questions_asked=[QA(**c) for c in state.get("clarifications", [])],
            search_queries=[f"{s['title']} @ {s['location']} (last {s['max_days_old']}d): {s['returned']} returned"
                            + (f", error: {s['errors'][0]}" if s["errors"] else "") for s in state.get("search_log", [])],
            fetch_attempts=1 + state.get("fetch_attempts", 0),
            postings_fetched=len(state.get("postings", [])),
            postings_analysed=stats["postings_analysed"],
            relevant_postings=stats["relevant_postings"],
            assumptions=list(dict.fromkeys(state.get("assumptions", []))),
            warnings=list(dict.fromkeys(all_warnings)),
        ),
    )
    return {"brief": brief.model_dump(), "warnings": warnings}


def finalize(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Render Markdown and remember preferences for next time (long-term Store)."""
    save_preferences(_store(runtime), _ctx(runtime).user_id,
                     {"currency": state.get("currency"), "country_code": state.get("country_code")})
    return {"brief_markdown": render_markdown(state["brief"])}

