"""Settings, tunable thresholds and the single LLM factory.

Every number that changes agent behaviour lives here so it can be explained
(and tuned) in one place.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def get_setting(name: str, default: str | None = None) -> str | None:
    """Read a setting from the environment, falling back to Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value
    if "streamlit" in sys.modules:  # only when running inside the web UI
        try:
            import streamlit as st

            return st.secrets.get(name, default)
        except Exception:  # no secrets file configured
            return default
    return default


# --- Agent behaviour ---------------------------------------------------------
MAX_CLARIFY_ROUNDS = 2        # after 2 rounds of questions, proceed with stated assumptions
MIN_RELEVANT_POSTINGS = 25    # "enough postings?" threshold
MAX_FETCH_RETRIES = 2         # broaden the search at most twice (spec)
MAX_SEARCH_TURNS = 3          # LLM <-> tool round-trips per fetch attempt (stops runaway loops)
MAX_PAGES_PER_QUERY = 6       # 10 results per page -> at most 60 postings per tool call
MAX_POSTINGS_ANALYSED = 300   # cap to keep cost/latency bounded; most recent kept
BATCH_SIZE = 25               # postings per LLM analysis call (batches run in parallel via Send);
                              # smaller batches finish faster and the model skips fewer postings

# Jobs API quota protection (JSearch free plan: 200 requests/month, 1 request = 10 postings).
JOBS_MAX_CALLS_PER_RUN = int(get_setting("JOBS_MAX_CALLS_PER_RUN", "12") or 12)
JOBS_CACHE_HOURS = float(get_setting("JOBS_CACHE_HOURS", "48") or 48)

# Confidence thresholds: number of postings behind a measurement.
HIGH_CONFIDENCE_MIN = 30
MEDIUM_CONFIDENCE_MIN = 10
# A salary band (median + middle 50%) needs at least this many postings that state pay.
# With fewer, quartiles are meaningless ("middle 50% of 1 salary"), so the brief lists the
# individual figures as anecdotal instead of recommending a band.
MIN_SALARIES_FOR_BAND = 5

# Countries we support and the local currency salaries are reported in. (JSearch covers
# more; these are the ones whose salary magnitudes analysis.CURRENCY_SCALE knows.)
SUPPORTED_COUNTRIES: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD",
    "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP",
    "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD",
    "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}

def missing_keys() -> list[str]:
    """Names of required secrets that are not configured."""
    return [k for k in ("GOOGLE_API_KEY", "RAPIDAPI_KEY") if not get_setting(k)]


# --- LLM ---------------------------------------------------------------------
GEMINI_MODEL = get_setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
LLM_REQUESTS_PER_MINUTE = float(get_setting("LLM_REQUESTS_PER_MINUTE", "10") or 10)
LLM_BURST = int(get_setting("LLM_BURST", "6") or 6)  # calls allowed back-to-back before pacing starts


@lru_cache(maxsize=1)
def get_llm():
    """The one chat model used by every node (Google Gemini, free tier).

    A token-bucket rate limiter keeps us under the free-tier requests-per-minute
    quota without slowing a normal run: the bucket starts full, so up to
    LLM_BURST calls (including the parallel analysis batches) go out at once,
    then it refills at LLM_REQUESTS_PER_MINUTE. That caps the first minute at
    burst + rpm calls. max_retries handles any 429/5xx that still happens.
    """
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = get_setting("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key.")
    limiter = InMemoryRateLimiter(
        requests_per_second=LLM_REQUESTS_PER_MINUTE / 60,
        check_every_n_seconds=0.1,
        max_bucket_size=LLM_BURST,
    )
    limiter.available_tokens = LLM_BURST  # start full: the first calls of a run don't wait
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key,
        max_retries=4,
        timeout=90,
        rate_limiter=limiter,
    )
