"""The jobs API (JSearch on RapidAPI) and the LangChain tool the model calls.

JSearch returns live postings that Google for Jobs collects from LinkedIn, Indeed,
Glassdoor, company career sites and other public job boards, with full descriptions and,
when the employer states it, a salary with its pay period.

Design: the tool returns a *short text summary* to the model (so the context
window stays small) while the full postings go straight into graph state via
`Command(update=...)`. Network failures never raise into the graph: timeouts,
5xx and per-second rate limits are retried with backoff (see fetch_jobs_page),
and if they still fail the model receives an error message it can react to
(e.g. try another title).
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import threading
import time
from pathlib import Path
from typing import Annotated

import requests
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from .analysis import extract_salary_from_text
from .config import JOBS_CACHE_HOURS, JOBS_MAX_CALLS_PER_RUN, MAX_PAGES_PER_QUERY, SUPPORTED_COUNTRIES, get_setting

JSEARCH_HOST = "jsearch.p.rapidapi.com"
JSEARCH_URL = f"https://{JSEARCH_HOST}/search-v2"
RESULTS_PER_PAGE = 10          # JSearch returns up to 10 jobs per page; each page is one billed request
RETRYABLE_STATUS = {500, 502, 503, 504}
MAX_ATTEMPTS = 3
DESCRIPTION_CHARS = 2500       # enough for the requirements section; keeps LLM batches small

# Quota protection (the free plan allows 200 requests/month):
#  * identical page requests are served from a local cache for CACHE_HOURS;
#  * each run may make at most API_BUDGET live requests.
CACHE_DIR = Path(__file__).resolve().parent.parent / ".data" / "jobs_cache"
CACHE_HOURS = JOBS_CACHE_HOURS
API_BUDGET = JOBS_MAX_CALLS_PER_RUN
_calls_per_run: dict[str, int] = {}
_budget_lock = threading.Lock()


class JobsAPIError(Exception):
    pass


class BudgetExhausted(JobsAPIError):
    pass


def _clean(text: str | None, limit: int) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    return re.sub(r"\s+", " ", text).strip()[:limit]


_REQUIREMENTS = re.compile(r"(requirements?|qualifications?|skills|what you.{0,20}(bring|need|have)|"
                           r"must have|experience with|about you|who you are)", re.I)


def skills_focused_description(text: str | None, limit: int = DESCRIPTION_CHARS) -> str:
    """Full descriptions run to 12k characters. Keep the opening (role summary) and the
    requirements section, which is where skills are listed."""
    text = _clean(text, 20000)
    if len(text) <= limit:
        return text
    head = text[:600]
    m = _REQUIREMENTS.search(text, 600)
    tail = text[m.start():m.start() + limit - 600] if m else text[600:limit]
    return f"{head} ... {tail}"


def date_window(max_days_old: int) -> str:
    """JSearch filters by bucket, not by day count."""
    for days, bucket in ((1, "today"), (3, "3days"), (7, "week"), (31, "month")):
        if max_days_old <= days:
            return bucket
    return "all"


def normalize_posting(raw: dict, query: str, currency: str = "USD") -> dict:
    """Map a JSearch job onto the small, stable shape the rest of the agent uses."""
    highlights = raw.get("job_highlights") or {}
    quals = " ".join(highlights.get("Qualifications") or [])
    location = raw.get("job_location") or ", ".join(x for x in (raw.get("job_city"), raw.get("job_state")) if x)
    salary = {"salary_min": raw.get("job_min_salary"), "salary_max": raw.get("job_max_salary"),
              "salary_period": (raw.get("job_salary_period") or "").upper() or None,
              "salary_source": "api", "salary_text": None}
    if salary["salary_min"] is None and salary["salary_max"] is None:
        # Most employers state pay only inside the description: parse it from the full text.
        parsed = extract_salary_from_text(raw.get("job_description"), currency)
        salary = {**parsed, "salary_source": "description"} if parsed else {**salary, "salary_source": None}
    return {
        "id": str(raw.get("job_id")),
        "title": _clean(raw.get("job_title"), 200),
        "company": _clean(raw.get("employer_name"), 120) or "Unknown",
        "location": _clean(location, 120),
        "created": raw.get("job_posted_at_datetime_utc"),
        "description": skills_focused_description(f"{quals} {raw.get('job_description') or ''}"),
        **salary,  # salary_min / salary_max / salary_period (YEAR, MONTH, HOUR...) / salary_source / salary_text
        "is_remote": bool(raw.get("job_is_remote")),
        "publisher": raw.get("job_publisher"),
        "url": raw.get("job_apply_link"),
        "query": query,
    }


def fetch_jobs_page(country: str, query: str, window: str, cursor: str | None) -> dict:
    """One page (10 jobs) from JSearch.

    - Timeouts, connection errors and 5xx: retried with backoff (3 attempts in total).
    - 429 rate limit (too many requests per second): waits for Retry-After (max 10 s) and retries.
    - 429 with the monthly quota used up: fails at once with a clear message (retrying can't help).
    - 401/403/404: fail at once.
    """
    key = get_setting("RAPIDAPI_KEY")
    if not key:
        raise JobsAPIError("RAPIDAPI_KEY is not set in .env")
    params = {"query": query, "country": country, "date_posted": window, "num_pages": 1}
    if cursor:
        params["cursor"] = cursor
    headers = {"X-RapidAPI-Key": key, "X-RapidAPI-Host": JSEARCH_HOST}

    last_error = ""
    for attempt in range(MAX_ATTEMPTS):
        wait = 2 * (attempt + 1)  # backoff: 2 s, 4 s
        try:
            resp = requests.get(JSEARCH_URL, headers=headers, params=params, timeout=45)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") not in (None, "OK"):
                    raise JobsAPIError(f"API status {data.get('status')}: {str(data)[:150]}")
                return data
            last_error = f"HTTP {resp.status_code}: {resp.text[:150]}"
            if resp.status_code == 429:
                if resp.headers.get("X-RateLimit-Requests-Remaining") == "0":
                    raise JobsAPIError("HTTP 429: monthly jobs-API quota used up")
                try:
                    wait = min(float(resp.headers.get("Retry-After", wait)), 10)
                except ValueError:
                    pass
            elif resp.status_code not in RETRYABLE_STATUS:
                break  # 401/403/404: retrying won't help
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        except ValueError as exc:  # invalid JSON
            last_error = f"Bad JSON from jobs API: {exc}"
        if attempt < MAX_ATTEMPTS - 1:
            time.sleep(wait)
    raise JobsAPIError(last_error)


def _cache_path(*key) -> Path:
    return CACHE_DIR / (hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24] + ".json")


def get_page(run_id: str, country: str, query: str, window: str, page: int, cursor: str | None) -> tuple[dict, bool]:
    """Cached, budgeted page fetch. Returns (data, served_from_cache)."""
    path = _cache_path(country, query.lower().strip(), window, page)
    if CACHE_HOURS > 0 and path.exists() and time.time() - path.stat().st_mtime < CACHE_HOURS * 3600:
        try:
            return json.loads(path.read_text(encoding="utf-8")), True
        except ValueError:
            pass  # corrupt cache file: refetch
    with _budget_lock:
        used = _calls_per_run.get(run_id, 0)
        if used >= API_BUDGET:
            raise BudgetExhausted(f"per-run jobs API budget of {API_BUDGET} live calls used up")
        _calls_per_run[run_id] = used + 1
    data = fetch_jobs_page(country, query, window, cursor)
    if CACHE_HOURS > 0:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    return data, False


def search_postings(country: str, title: str, location: str, max_days_old: int, pages: int,
                    run_id: str = "default") -> tuple[list[dict], list[str], int]:
    """Fetch up to `pages` pages via cursor pagination. Returns (postings, errors, live_calls)."""
    query = f"{title} in {location}" if location else title
    window = date_window(max_days_old)
    postings, errors, live, cursor = [], [], 0, None
    for page in range(1, pages + 1):
        try:
            data, cached = get_page(run_id, country, query, window, page, cursor)
            live += not cached
        except JobsAPIError as exc:
            errors.append(str(exc))
            break  # keep what earlier pages returned
        body = data.get("data") or {}
        jobs = body.get("jobs") if isinstance(body, dict) else body  # tolerate the older list shape
        currency = SUPPORTED_COUNTRIES.get(country, "USD")
        postings += [normalize_posting(j, title, currency) for j in jobs or [] if j.get("job_id")]
        cursor = body.get("cursor") if isinstance(body, dict) else None
        if not cursor or not jobs:
            break  # last page (short pages can still have a next cursor, so don't stop on those)
    return postings, errors, live


@tool
def search_jobs(
    title: str,
    location: str,
    max_days_old: int = 30,
    pages: int = 3,
    *,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    config: RunnableConfig,
) -> Command:
    """Search live job postings (JSearch / Google for Jobs) for one job title.

    Args:
        title: A job title to search for, e.g. "Data Analyst". One title per call.
        location: City or region, e.g. "Bangalore". Use "" to search the whole country.
        max_days_old: Only return postings newer than this many days (1, 3, 7, 30; above 30 = any age).
        pages: Pages of 10 results to fetch (1-6). Each page costs one API request.
    """
    # The graph owns the search *scope* (country, broadened location/window); the model
    # owns the *queries* (which titles, how many pages, whether to retry).
    plan = state.get("search_plan") or {}
    country = plan.get("country_code") or state.get("country_code") or "us"
    if plan.get("location") == "":
        location = ""  # broadened to the whole country
    pages = max(1, min(int(pages), MAX_PAGES_PER_QUERY))
    max_days_old = max(1, min(max(int(max_days_old), int(plan.get("max_days_old", 1))), 90))

    run_id = (config or {}).get("configurable", {}).get("thread_id", "default")
    postings, errors, live = search_postings(country, title, location, max_days_old, pages, run_id)
    window = date_window(max_days_old)
    log = {"title": title, "location": location or f"all of {country.upper()}", "country": country,
           "max_days_old": max_days_old, "window": window, "returned": len(postings), "errors": errors,
           "live_api_calls": live}

    if errors and not postings:
        summary = f"ERROR fetching '{title}' in '{location}': {errors[0]}. Try a different title or continue."
    else:
        sample = "; ".join(sorted({p["title"] for p in postings})[:6])
        summary = (f"Fetched {len(postings)} postings for '{title}' in '{location or country.upper()}' "
                   f"(posted: {window}). Sample titles: {sample or 'none'}.")
        if errors:
            summary += f" (stopped early: {errors[0]})"

    update = {
        "postings": postings,
        "search_log": [log],
        "messages": [ToolMessage(summary, tool_call_id=tool_call_id)],
    }
    if errors:
        update["warnings"] = [f"Jobs API problem on '{title}': {errors[0]}"]
    return Command(update=update)
