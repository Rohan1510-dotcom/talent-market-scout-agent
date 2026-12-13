"""End-to-end graph tests with the LLM and the jobs API stubbed (no network, no keys).

They prove the wiring: the clarify pause + resume, the plan-review pause,
the broaden loop (max 2 retries), Send fan-out and the structured brief.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage

from talent_scout import nodes, tools
from talent_scout.graph import build_graph
from talent_scout.runner import resume_payload, start_payload, step
from talent_scout.schemas import (BatchExtraction, BriefDraft, InsightDraft, IntakeAssessment, MarketBrief,
                                  PostingExtraction, SearchPlan)
from talent_scout.state import ScoutContext


def fake_structured_call(schema, system, user):
    if schema is IntakeAssessment:
        if "Engineer, Texas" in user and "Clarification so far:\nnone" in user:
            return IntakeAssessment(role=None, location="Texas", country_code="us", is_clear=False,
                                    clarifying_questions=["Which kind of engineer?", "All of Texas or one city?"])
        if "Engineer, Texas" in user:
            return IntakeAssessment(role="Software Engineer", location="Austin, Texas", country_code="us", is_clear=True)
        return IntakeAssessment(role="Data Analyst", location="Bangalore", country_code="in", is_clear=True)
    if schema is SearchPlan:
        return SearchPlan(title_variants=["Data Analyst", "Business Analyst"], location="Bangalore", country_code="in",
                          rationale="test")
    if schema is BatchExtraction:
        items = json.loads(user)
        return BatchExtraction(postings=[PostingExtraction(posting_id=i["posting_id"], is_relevant=True,
                                                           skills=["SQL", "Postgres", "Excel"]) for i in items])
    if schema is BriefDraft:
        return BriefDraft(summary="Test summary.", insights=[
            InsightDraft(statement="Lots of demand.", fact_ids=["volume.relevant"]),
            InsightDraft(statement="Pay is X.", fact_ids=["salary.range", "volume.relevant"]),
            InsightDraft(statement="Hallucinated.", fact_ids=["does.not.exist"]),
        ], suggested_title="Data Analyst", top_skills=["postgresql", "Rust"], hiring_outlook="Competitive",
            outlook_reason="Many employers.")
    raise AssertionError(schema)


def fake_search_llm(messages):
    # First turn of each attempt: call the tool; afterwards: stop.
    if isinstance(messages[-1], AIMessage) or messages[-1].type == "tool":
        return AIMessage(content="done")
    return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": f"c{len(messages)}", "type": "tool_call",
                                              "args": {"title": "Data Analyst", "location": "Bangalore", "pages": 5}}])


def jsearch_api(total_per_query=50, salary_every=3):
    """A fake JSearch: `total_per_query` jobs per distinct query, 10 per page, cursor-paginated."""
    offsets: dict[str, int] = {}
    calls: list[tuple] = []

    def fetch(country, query, window, cursor):
        calls.append((country, query, window, cursor))
        base = offsets.setdefault(query, len(offsets) * 10000)
        start = int(cursor or 0)
        n = max(0, min(10, total_per_query - start))
        now = datetime.now(timezone.utc)
        title = query.split(" in ")[0]
        jobs = [{"job_id": f"j{base + start + i}", "job_title": title, "employer_name": f"Company {base + start + i}",
                 "job_city": "Bangalore", "job_state": "Karnataka",
                 "job_posted_at_datetime_utc": (now - timedelta(days=(start + i) % 20)).isoformat(),
                 "job_description": "SQL and Excel required",
                 "job_min_salary": None if i % salary_every == 0 else 600000 + 10000 * i,
                 "job_max_salary": None if i % salary_every == 0 else 900000 + 10000 * i,
                 "job_salary_period": "YEAR"} for i in range(n)]
        more = start + n < total_per_query
        return {"status": "OK", "data": {"jobs": jobs, "cursor": str(start + n) if more else None}}

    fetch.calls = calls
    return fetch


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(nodes, "structured_call", fake_structured_call)
    monkeypatch.setattr(nodes, "call_search_llm", fake_search_llm)
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)


def run_to_end(graph, request, ctx, replies):
    thread = "t-" + request
    status, value = step(graph, start_payload(request), thread, ctx)
    pauses = []
    while status == "interrupt":
        pauses.append(value["type"])
        status, value = step(graph, resume_payload(replies[value["type"]]), thread, ctx)
    return value, pauses


def test_clear_request_goes_straight_through(stubbed, monkeypatch):
    monkeypatch.setattr(tools, "fetch_jobs_page", jsearch_api())
    state, pauses = run_to_end(build_graph(), "Data Analyst, Bangalore", ScoutContext(review_plan=False), {})
    assert pauses == []
    brief = MarketBrief(**state["brief"])  # validates the schema
    assert brief.run_notes.questions_asked == []
    assert brief.run_notes.relevant_postings == 50
    assert all(i.fact_ids != ["does.not.exist"] for i in brief.insights)          # hallucinated citation dropped
    assert brief.insights[0].confidence == "High" and brief.insights[0].postings_count == 50
    assert [s.skill for s in brief.recommendations.top_skills][:1] == ["PostgreSQL"]  # 'Rust' wasn't in the data
    assert brief.recommendations.salary_band.currency == "INR"
    assert "Talent Market Brief" in state["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes(stubbed, monkeypatch):
    monkeypatch.setattr(tools, "fetch_jobs_page", jsearch_api())
    state, pauses = run_to_end(build_graph(), "Engineer, Texas", ScoutContext(review_plan=True),
                               {"clarify": ["Software", "Austin"], "review_plan": {"action": "approve"}})
    assert pauses == ["clarify", "review_plan"]
    qa = state["brief"]["run_notes"]["questions_asked"]
    assert qa[0] == {"question": "Which kind of engineer?", "answer": "Software"}
    assert state["role"] == "Software Engineer"


def test_too_few_postings_broadens_at_most_twice(stubbed, monkeypatch):
    api = jsearch_api(total_per_query=3)
    monkeypatch.setattr(tools, "fetch_jobs_page", api)
    state, _ = run_to_end(build_graph(), "Data Analyst, Bangalore", ScoutContext(review_plan=False), {})
    assert state["fetch_attempts"] == 2
    assert any(" in " not in query for _, query, _, _ in api.calls)  # 2nd retry searched the whole country
    notes = state["brief"]["run_notes"]
    assert any("Broadening #2" in a for a in notes["assumptions"])
    assert any("directional" in w for w in notes["warnings"])


def test_jobs_api_failure_does_not_crash(stubbed, monkeypatch):
    def boom(*a, **k):
        raise tools.JobsAPIError("HTTP 429: rate limited")

    monkeypatch.setattr(tools, "fetch_jobs_page", boom)
    state, _ = run_to_end(build_graph(), "Data Analyst, Bangalore", ScoutContext(review_plan=False), {})
    brief = state["brief"]
    assert brief["run_notes"]["relevant_postings"] == 0
    assert any("429" in w for w in brief["run_notes"]["warnings"])


def test_large_result_set_is_batched(stubbed, monkeypatch):
    titles = ["Data Analyst", "Analytics Analyst", "Reporting Analyst", "Data Analyst II"]

    def three_searches(messages):
        if messages[-1].type in ("tool", "ai"):
            return AIMessage(content="done")
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": f"c{i}", "type": "tool_call",
                                                  "args": {"title": t, "location": "Bangalore", "pages": 6}}
                                                 for i, t in enumerate(titles)])

    monkeypatch.setattr(nodes, "call_search_llm", three_searches)
    monkeypatch.setattr(tools, "fetch_jobs_page", jsearch_api(total_per_query=60))
    sends = []
    orig = nodes.make_batches
    monkeypatch.setattr(nodes, "make_batches", lambda s: sends.extend(orig(s)) or orig(s))
    state, _ = run_to_end(build_graph(), "Data Analyst, Bangalore", ScoutContext(review_plan=False), {})
    batch = nodes.BATCH_SIZE
    assert len(state["postings"]) == 240 and len(sends) == -(-240 // batch)   # >200 postings -> ceil(240/batch) batches
    assert all(len(s.arg["postings"]) <= batch for s in sends)


def test_model_only_sees_results_again_when_a_search_failed():
    from langchain_core.messages import ToolMessage
    ok = [AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": "a", "args": {}}]),
          ToolMessage("Fetched 43 postings for 'Data Analyst'", tool_call_id="a")]
    assert nodes.route_after_tools({"messages": ok}) == "check_results"           # nothing to decide: skip a call
    failed = ok + [ToolMessage("ERROR fetching 'BI Analyst': HTTP 500", tool_call_id="b")]
    assert nodes.route_after_tools({"messages": failed}) == "search_agent"        # model may retry
    empty = ok[:1] + [ToolMessage("Fetched 0 postings for 'Data Analyst'", tool_call_id="a")]
    assert nodes.route_after_tools({"messages": empty}) == "search_agent"


def test_llm_failure_falls_back(monkeypatch):
    def broken(schema, system, user):
        if schema in (BatchExtraction, BriefDraft):
            raise ValueError("malformed output")
        return fake_structured_call(schema, system, user)

    monkeypatch.setattr(nodes, "structured_call", broken)
    monkeypatch.setattr(nodes, "call_search_llm", fake_search_llm)
    monkeypatch.setattr(tools, "fetch_jobs_page", jsearch_api())
    state, _ = run_to_end(build_graph(), "Data Analyst, Bangalore", ScoutContext(review_plan=False), {})
    brief = MarketBrief(**state["brief"])
    assert brief.hiring_outlook.rating in ("Favourable", "Competitive", "Hard to fill")
    assert len(brief.insights) >= 2
    assert any("keyword fallback" in w for w in brief.run_notes.warnings)


def test_api_budget_caps_live_calls_and_stops_broadening(stubbed, monkeypatch):
    api = jsearch_api(total_per_query=15)
    monkeypatch.setattr(tools, "API_BUDGET", 2)
    monkeypatch.setattr(tools, "fetch_jobs_page", api)
    state, _ = run_to_end(build_graph(), "Data Analyst, Bangalore", ScoutContext(review_plan=False), {})
    assert len(api.calls) <= 2
    assert any("budget" in w for w in state["brief"]["run_notes"]["warnings"])


class _Resp:
    def __init__(self, status, headers=None, body=None):
        self.status_code, self.headers, self._body = status, headers or {}, body or {"status": "OK", "data": {"jobs": []}}
        self.text = str(self._body)

    def json(self):
        return self._body


def test_rate_limit_is_retried_but_spent_quota_is_not(monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test")
    sleeps = []
    monkeypatch.setattr(tools.time, "sleep", sleeps.append)
    replies = iter([_Resp(429, {"Retry-After": "1"}), _Resp(200)])
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: next(replies))
    assert tools.fetch_jobs_page("us", "x", "month", None)["status"] == "OK"   # per-second limit: waited and retried
    assert sleeps == [1.0]

    calls = []
    monkeypatch.setattr(tools.requests, "get",
                        lambda *a, **k: calls.append(1) or _Resp(429, {"X-RateLimit-Requests-Remaining": "0"}))
    with pytest.raises(tools.JobsAPIError, match="quota used up"):
        tools.fetch_jobs_page("us", "x", "month", None)
    assert len(calls) == 1                                                     # monthly quota: no pointless retries


def test_vague_answers_proceed_with_assumptions(stubbed, monkeypatch):
    """A vague answer ("not sure") must not loop forever: after 2 rounds the agent proceeds and says so."""
    def vague_intake(schema, system, user):
        if schema is IntakeAssessment:
            return IntakeAssessment(role="Engineer", location="Texas", country_code="us", is_clear=False,
                                    clarifying_questions=["Which kind of engineer?"])
        return fake_structured_call(schema, system, user)

    monkeypatch.setattr(nodes, "structured_call", vague_intake)
    monkeypatch.setattr(tools, "fetch_jobs_page", jsearch_api())
    state, pauses = run_to_end(build_graph(), "Engineer, Texas", ScoutContext(review_plan=False),
                               {"clarify": "not sure"})
    assert pauses == ["clarify", "clarify"]                                    # at most 2 rounds
    notes = state["brief"]["run_notes"]
    assert len(notes["questions_asked"]) == 2
    assert any("still ambiguous" in a for a in notes["assumptions"])
    assert state["brief"]["summary"]


def test_summary_is_capped_at_three_sentences():
    assert nodes.limit_sentences("One. Two. Three. Four.", 3) == "One. Two. Three."
    assert nodes.limit_sentences("Median is USD 1.5k. Done.", 3) == "Median is USD 1.5k. Done."


def test_model_gets_short_ids_and_answers_map_back(monkeypatch):
    seen = {}

    def fake(schema, system, user):
        items = json.loads(user)
        seen["ids"] = [i["posting_id"] for i in items]
        return BatchExtraction(postings=[PostingExtraction(posting_id="2", is_relevant=True, skills=["SQL"]),
                                         PostingExtraction(posting_id="99", is_relevant=True)])  # 99 doesn't exist

    monkeypatch.setattr(nodes, "structured_call", fake)
    long_ids = ["RTNXRkVX" * 15 + str(i) for i in range(3)]
    postings = [{"id": i, "title": "Data Analyst", "company": "C", "location": "X", "description": "SQL"} for i in long_ids]
    got = nodes._extract(postings, "Data Analyst")
    assert seen["ids"] == ["1", "2", "3"]                     # the model never sees the 120-character ids
    assert list(got) == [long_ids[1]] and got[long_ids[1]]["posting_id"] == long_ids[1]   # mapped back; 99 dropped


def test_brief_has_no_band_when_only_one_posting_states_pay(stubbed, monkeypatch):
    api = jsearch_api()

    def one_salary(*args):
        data = api(*args)
        for job in data["data"]["jobs"]:
            if job["job_id"] != "j1":                                           # only one job states pay
                job["job_min_salary"] = job["job_max_salary"] = None
        return data

    monkeypatch.setattr(tools, "fetch_jobs_page", one_salary)
    state, _ = run_to_end(build_graph(), "Data Analyst, Bangalore", ScoutContext(review_plan=False), {})
    rec = state["brief"]["recommendations"]
    assert rec["salary_band"] is None
    assert "No band recommended" in rec["salary_note"] and "middle 50%" not in rec["salary_note"]
