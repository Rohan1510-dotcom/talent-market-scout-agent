# Talent Market Scout Agent

**Live demo:** https://talent-market-scout-demo.streamlit.app/ (free tier: if it has been idle, it takes ~30 s to wake up,
and a full run takes about 20-40 seconds)

A human-in-the-loop agent built with **LangGraph + LangChain** that turns a hiring request
("Data Analyst, Bangalore") into an evidence-backed **talent market brief**: how many jobs are
open, what they pay, which skills employers want, and how hard the role will be to hire.

It asks the user for anything it needs, gathers **real job postings** from the JSearch API (Google for Jobs) through
tool calling, analyses them in parallel batches, and writes a structured brief (JSON + Markdown)
where every number traces back to the postings.

- **LLM:** Google Gemini (`gemini-3.5-flash-lite`, free tier), one model for every step
- **Jobs data:** [JSearch](https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch) on RapidAPI (free plan, 200 requests/month,
  no card): live postings from LinkedIn, Indeed, Glassdoor, company career sites and more, with full descriptions
- **Interfaces:** CLI (`cli.py`) and a minimal web UI (`app.py`, Streamlit)

---

## How it works

```mermaid
graph TD
    START([start]) --> intake
    intake -. "clear" .-> plan_search
    intake -. "ambiguous" .-> clarify["clarify ⏸ interrupt()"]
    clarify -- "answers added to state" --> intake
    plan_search --> review_plan["review_plan ⏸ interrupt() (optional)"]
    review_plan --> search_agent["search_agent (LLM + bound tool)"]
    search_agent -. "tool calls" .-> tools["tools: search_jobs @tool → JSearch"]
    tools -. "a search failed or was empty" .-> search_agent
    tools -. "all searches worked" .-> check_results
    search_agent -. "done" .-> check_results
    check_results -. "too few, retries left" .-> broaden
    broaden --> search_agent
    check_results -. "enough / retries used: Send() per batch" .-> analyse_batch["analyse_batch × N (parallel)"]
    check_results -. "nothing to analyse" .-> aggregate
    analyse_batch --> aggregate["aggregate (pure Python stats)"]
    aggregate --> write_brief["write_brief (Pydantic structured output)"]
    write_brief --> finalize["finalize (Markdown + save prefs to Store)"]
    finalize --> END([end])
```

| Node | What it does |
|---|---|
| `intake` | LLM parses the request into role / location / country / seniority / work mode / currency (Pydantic `IntakeAssessment`) and judges whether it is clear. Code guards the verdict (role, location and a supported country must exist). Reads remembered preferences from the Store. |
| `clarify` | **Pause #1.** `interrupt()` shows 1-3 targeted questions. The run resumes with `Command(resume=answers)`, answers are appended to state, and control returns to `intake` to re-assess. Max 2 rounds, then the agent proceeds with explicit assumptions (handles vague answers). |
| `plan_search` | LLM drafts a `SearchPlan`: title variants, location, date window, target postings. |
| `review_plan` | **Pause #2 (optional).** User approves or edits titles / location / window before any API call. |
| `search_agent` ⇄ `tools` | The model, with `search_jobs` bound as a tool, decides which titles to search, how many pages, and whether to retry a failed query. The tool writes postings straight into state (`Command(update=...)`) and returns only a short summary to the model. Results go back to the model only if a search failed or came back empty (so it can retry); otherwise the graph moves straight on, saving an LLM call. |
| `check_results` | **Decision #2:** counts title-matched postings. Fewer than 25 → `broaden` (max 2 retries); otherwise fan out. |
| `broaden` | Retry 1: double the date window and add generic titles (strip seniority). Retry 2: search the whole country. Every broadening is written into the run notes. |
| `analyse_batch` | One parallel branch per 25 postings (LangGraph `Send` API). LLM returns relevance, skills (canonical names) and work mode **per posting id**. Unknown ids are dropped; postings the model skips are re-asked once, then get a keyword fallback. The model sees short ids (1, 2, 3…) mapped back in code: JSearch ids are 100+ characters, and copying them back made batches 4-5× slower. |
| `aggregate` | Pure Python: relevant count, recency, top employers, salary median + middle 50%, disclosure share, skill frequencies (counted once per posting, variants merged). Each result becomes a **fact** with an id, sample size `n` and confidence tag. |
| `write_brief` | LLM writes summary, insights, outlook and recommendations as a `BriefDraft`, **citing fact ids**. Code then attaches the numbers and confidence from the facts, drops insights citing non-existent facts, and assembles the final `MarketBrief`. |
| `finalize` | Renders Markdown from the Pydantic object (template, no LLM) and saves preferences to the long-term Store. |

### State (`talent_scout/state.py`)

`ScoutState` is a `TypedDict`; fields are grouped by the stage that writes them.

| Field | Written by | Purpose |
|---|---|---|
| `request` | input | Raw hiring request |
| `role`, `location`, `country_code`, `seniority`, `work_mode`, `currency` | intake | Parsed request (`location=""` means whole country) |
| `is_clear` | intake | Drives routing decision #1 |
| `pending_questions` | intake | Questions for the next pause |
| `clarifications` *(append reducer)* | clarify | `[{question, answer}]` across rounds, shown in run notes |
| `clarify_rounds` | clarify | Caps the clarify loop at 2 |
| `search_plan` | plan_search / review_plan / broaden | The current plan (the graph owns scope) |
| `messages` *(add_messages)* | search_agent / tools | Model ⇄ tool conversation |
| `search_turns` | search_agent | Caps LLM↔tool round-trips per attempt (3) |
| `postings` *(dedupe reducer)* | tools | Raw postings, deduplicated by id **and** title+company+location |
| `search_log` *(append)* | tools | Every API call: query, count, errors |
| `fetch_attempts` | broaden | Broadening retries used (0-2) |
| `relevant_count` | check_results | Drives routing decision #2 |
| `extractions` *(append)* | analyse_batch | Per-posting LLM output merged from parallel branches |
| `stats` | aggregate | Computed numbers + citable facts |
| `brief`, `brief_markdown` | write_brief / finalize | Final output |
| `assumptions`, `warnings` *(append)* | any | Run notes |

Per-run settings (`user_id`, `review_plan`) are passed as LangGraph **context**, not stored in state.

### Key design decisions

1. **LLM for language, Python for numbers.** The model extracts *what* each posting says; every
   count, median and share is computed in code. Insights must cite fact ids, and the posting count
   and confidence come from those facts. A model can't invent a number that reaches the brief.
2. **Two pauses using `interrupt()` + checkpointer.** The paused node is re-executed on resume, so
   `clarify` and `review_plan` do nothing before `interrupt()`. `InMemorySaver` keeps the thread; the
   CLI and the UI resume with `Command(resume=...)` on the same `thread_id`.
3. **The model decides the queries; the graph decides the scope.** The model picks titles, pages and
   retries, while the country and the broadened location/window are enforced by the tool from the plan,
   so "broaden" always takes effect even if the model repeats an old query.
4. **Small tool results.** The tool sends a one-line summary back to the model and puts the full postings
   into state, keeping the context window small no matter how many postings are fetched.
5. **Every LLM call has a fallback.** Structured output is retried 3× on malformed output; if a step
   still fails, the run degrades (literal request parsing, plan = role title, keyword skill scan,
   brief from facts only) and says so in the run notes, instead of crashing.
6. **Jobs-API quota protection.** The free JSearch plan allows 200 requests a month (1 request = 10
   postings), so identical page requests are served from a local cache (`.data/jobs_cache`, 48 h) and each
   run is capped at 12 live requests (`JOBS_MAX_CALLS_PER_RUN`). When the cap is hit, the graph stops
   broadening and says so in the brief. A typical run uses 8-11 requests.
7. **Long-term memory.** A SQLite-backed LangGraph `Store` remembers the user's currency (only if they
   stated one) and last country across runs and restarts. Scoped by `user_id`.

### Confidence thresholds

Confidence reflects **how many postings sit behind a figure**:

| Tag | Rule | Why |
|---|---|---|
| High | n ≥ 30 | Around 30 observations a median/share stops moving much when a few postings are added or removed |
| Medium | 10 ≤ n < 30 | Directionally useful, but a handful of postings can swing it |
| Low | n < 10 | Anecdotal; shown as directional only |

Salary confidence drops one level when fewer than 25% of relevant postings disclose pay (the sample may
not represent the market). An insight citing several facts gets the **lowest** confidence and the
**smallest** n among them.

### Messy salary data

- Only employer-stated pay counts. JSearch's salary fields are usually empty, so when they are the agent
  parses pay from the description text (`analysis.extract_salary_from_text`): "$143,700/year to $194,400/year",
  "$45-$55 per hour", "₹7-10 LPA", "₹6,00,000 per annum". It only accepts amounts next to a pay word (so
  "$50M in funding" is ignored), skips other currencies, and skips third-party estimates ("market estimate",
  "not disclosed"). The matched sentence is saved per posting in `postings.json` (`salary_text`), so every
  salary in the brief can be traced to the words that produced it.
- Period comes from the API's `job_salary_period`, then the salary's own sentence ("per hour", "per month", "day rate") or, if unstated, from magnitude
  using a per-currency **wage-level** scale (not an exchange rate). Values that could be a day rate or a
  weekly wage are excluded as *ambiguous* rather than guessed; implausible values are excluded.
- Hourly × 2080, daily × 220, weekly × 52, monthly × 12 → annual.
- A salary **band** (median + middle 50%) needs at least 5 postings that state pay (`MIN_SALARIES_FOR_BAND`).
  With fewer, the brief lists the individual figures as anecdotal and recommends no band, because quartiles of
  1-4 numbers describe those employers, not the market. Exclusions are counted and shown in the brief.
- Salaries stay in the postings' local currency. If the user asks for another currency the brief says
  so instead of applying an FX rate that the postings can't back up.

### Edge cases and failures

| Situation | Handling | Test |
|---|---|---|
| More than 200 postings | Up to 300 analysed (title matches and newest first), in parallel batches of 25 via `Send` | `test_large_result_set_is_batched` |
| Niche role / small location | Broaden at most twice (wider window + generic titles, then whole country); low confidence and a warning in the brief | `test_too_few_postings_broadens_at_most_twice` |
| Vague request or vague answer | Up to 3 questions per round, max 2 rounds, then proceed with assumptions listed in run notes | `test_ambiguous_request_pauses_and_resumes`, `test_vague_answers_proceed_with_assumptions` |
| Missing / inconsistent salary | Stated period → wording → magnitude; ambiguous, implausible and foreign-currency figures excluded and counted | `test_annualize_*`, `test_salary_*` |
| Jobs API rate limit (429) | Waits for `Retry-After` and retries; if the monthly quota is used up, stops at once and stops broadening | `test_rate_limit_is_retried_but_spent_quota_is_not` |
| Jobs API timeout / 5xx / auth error | Retried with backoff (timeouts, 5xx); the run continues with what it has and the brief says so | `test_jobs_api_failure_does_not_crash` |
| Malformed LLM output | 3 retries per structured call, then a non-LLM fallback (literal parse, title-only plan, keyword skills, facts-only brief) | `test_llm_failure_falls_back` |
| Model invents a number or skill | Insights must cite fact ids; unknown ids dropped; skills not in the data dropped | `test_clear_request_goes_straight_through` |

### Requirements checklist

| Requirement (assessment) | Where |
|---|---|
| `StateGraph` with a typed state | `talent_scout/graph.py`, `talent_scout/state.py` (table above) |
| Pause via `interrupt()`, resume via `Command(resume=...)` | `nodes.clarify`, `runner.step` / `runner.resume_payload` |
| Checkpointer, same thread on resume | `InMemorySaver` (the current name of `MemorySaver`), compiled in `graph.build_graph`; runs keyed by `thread_id` |
| Conditional edges for both decisions | `route_after_intake` (clarify or skip), `route_after_check` (broaden or analyse) in `graph.py` |
| Jobs API as an `@tool` bound to the model | `tools.search_jobs`, bound in `nodes.call_search_llm` |
| Brief via Pydantic structured output | `schemas.BriefDraft` → `schemas.MarketBrief` |
| Web UI handling the pause | `app.py` (Streamlit) |
| Plan-approval pause | `nodes.review_plan` |
| Parallel batches with `Send` | `nodes.make_batches` → `analyse_batch` |
| Retries / fallback on malformed output | `.with_retry(stop_after_attempt=3)` + fallbacks in every LLM node |
| Long-term `Store` for preferences | `talent_scout/memory.py` (`SqliteStore`) |

The agent logic is built here, not bought: JSearch supplies raw postings only, and every statistic, salary
normalisation and outlook rule is computed in this repo.

---

## Setup

Requires Python 3.10+.

```bash
git clone <this repo> && cd talent-market-scout
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # then fill in the two keys
```

Optional settings: `GEMINI_MODEL`, `LLM_REQUESTS_PER_MINUTE`, `JOBS_MAX_CALLS_PER_RUN` (default 12), `JOBS_CACHE_HOURS` (default 48).

| Key | Where to get it (free) |
|---|---|
| `GOOGLE_API_KEY` | https://aistudio.google.com/apikey |
| `RAPIDAPI_KEY` | Sign up at https://rapidapi.com, open **JSearch** (by OpenWeb Ninja), subscribe to the free **Basic** plan |

## Run

**Web UI** (handles both pauses in the browser):

```bash
streamlit run app.py
```

**CLI:**

```bash
python cli.py "Data Analyst, Bangalore"                     # clear request
python cli.py "Engineer, Texas"                             # triggers clarifying questions
python cli.py "Nurse, Leeds" --no-plan-review               # skip the plan-approval pause
python cli.py "Data Analyst, Pune" --out samples/my_run --user alice
```

Each run writes `brief.json`, `brief.md`, `postings.json` (every posting with the LLM's
per-posting extraction, the evidence trail) and `transcript.json` (questions and answers) to `runs/<slug>/` or `--out`.

**Tests** (no network or keys; the LLM and the API are stubbed):

```bash
pip install -r requirements-dev.txt
pytest -q
```

They cover the clarify pause/resume (including vague answers), plan review, the broaden loop stopping at 2
retries, >200 postings batched via `Send`, API failures and rate limits, malformed LLM output, salary
normalisation and parsing, and skill merging.

### Deploy (Streamlit Community Cloud)

Push the repo to GitHub, create an app at https://share.streamlit.io pointing at `app.py`, and add
`GOOGLE_API_KEY` and `RAPIDAPI_KEY` under *Settings → Secrets*.

## Samples

`samples/` holds two real runs (brief JSON + Markdown, `postings.json` evidence, and `transcript.json` with the questions asked):

| Sample | Pauses | Result |
|---|---|---|
| `data_analyst_bangalore/` | no clarifying questions (clear request); plan approved | 64 relevant postings from 56 employers, outlook Competitive. Lead skills: SQL 59%, Power BI 47%, Python 42%. Only 3 postings state pay, so no band is recommended and the 3 figures are listed as anecdotal |
| `engineer_texas/` | clarify ("Which kind of engineer?", "Which city in Texas?") → *Software*, *Austin*; then plan approval | 51 relevant postings from 38 employers, median USD 165,625 (middle 50% USD 137,538-194,250) from 14 stated salaries (Medium), Java in 41% of postings, outlook Competitive |

The samples were generated before a speed-up; a run now takes about 20-40 seconds and 8-11 jobs-API requests
(cached searches cost none).

## Project layout

```
talent_scout/
  state.py      typed graph state, reducers, run context
  schemas.py    Pydantic models (LLM outputs + final MarketBrief)
  prompts.py    all prompts
  tools.py      JSearch client (cursor paging, cache, per-run budget) + the search_jobs @tool
  analysis.py   deterministic stats: salary normalisation, skill merging, facts, confidence
  nodes.py      graph nodes and routing functions
  graph.py      graph wiring (start here)
  memory.py     long-term Store for preferences
  render.py     Markdown rendering
  runner.py     shared pause/resume loop for CLI and UI
cli.py, app.py  interfaces
tests/          offline tests
```

## Known limitations

- **Description excerpts.** Descriptions run to 12,000 characters, so the LLM sees the opening plus the
  requirements section (2,500 characters). Skills mentioned elsewhere can be missed; shares are lower bounds.
- **Demand, not supply.** Postings measure employer demand. The hiring outlook is inferred from demand
  signals (volume, freshness, number of employers, skill specialisation, pay), not from candidate data.
- **Salary disclosure varies by country.** In the samples 27% of Austin postings state pay but only 5% of
  Bangalore postings do (3 of 64), so no Bangalore band is recommended. The confidence tag and disclosure share make
  this visible. The text parser is regex-based: unusual phrasings are missed (counted as "none"), never guessed.
- **Duplicate detection is heuristic.** Identical title + company + location is treated as one job, which
  can merge genuinely separate openings at large employers (undercounting volume slightly).
- **No currency conversion**: figures stay in the local currency by design.
- **Free-tier limits.** Gemini's free tier allows only a limited number of requests per minute. A token-bucket
  limiter lets a run's first 6 calls go out at once, then paces at 10/minute, and retries absorb any 429. Very
  large runs (300 postings = 12 batches) are therefore paced and take longer. JSearch's 200 requests/month are protected by the
  cache and per-run cap, but the planner can phrase titles/locations differently between runs ("Austin, Texas"
  vs "Austin, TX"), which misses the cache.
- **Title-based search.** JSearch matches the query against the whole posting, so a few off-role jobs come
  back; the per-posting LLM relevance check filters them (e.g. 64 of 88 kept in Bangalore).
- **In-memory checkpoints.** A paused run survives page reloads (UI) but not a server restart.
