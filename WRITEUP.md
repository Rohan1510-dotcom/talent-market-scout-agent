# Talent Market Scout Agent: Write-up

## Architecture

One LangGraph `StateGraph` over a typed `ScoutState` (`talent_scout/state.py`), 12 nodes, with
**routing decided in the graph, not in prompts**:

`intake → (clear? → plan_search : clarify → intake) → review_plan → search_agent ⇄ tools →
check_results → (enough? → Send(analyse_batch) × N : broaden → search_agent) → aggregate → write_brief → finalize`

The core principle is **language for the LLM, numbers for Python**. The LLM interprets the request, picks
search titles, reads each posting (relevance, skills, work mode) and words the brief. Every count, median,
share and quartile is computed in code and stored as a **fact** with an id, a sample size `n` and a
confidence tag. The brief's Pydantic schema makes the model *cite fact ids*; code then attaches the numbers
and confidence from those facts and drops insights citing facts that don't exist. Every number therefore
traces to postings, and each run's `postings.json` holds the posting-level evidence (including the exact
sentence each salary was parsed from).

State is grouped by the stage that writes it, and reducers do the merging: a dedupe reducer on `postings`
lets parallel tool calls add results safely; append-only `extractions` lets parallel `Send` branches merge
without coordination; `assumptions`/`warnings` collect run notes from any node.

`search_jobs` (an `@tool` over JSearch, which aggregates Google for Jobs) is bound to the model, which picks
titles, page counts and retries. The graph keeps control of *scope*: the tool enforces the plan's country and,
after broadening, the wider location/window, so a retry always broadens. The tool returns a one-line summary
to the model and writes postings to state via `Command(update=...)`, keeping the context small at 300+ postings.

## Human-in-the-loop

- **Pause 1, clarify:** `intake` judges clarity with the LLM plus code guards (role, location and a supported
  country must exist). If unclear, `clarify` calls `interrupt()` with 1-3 questions; the UI/CLI resumes with
  `Command(resume=answers)` on the same `thread_id`. The checkpointer restores state, `clarify` re-runs and
  `interrupt()` returns the answers, which are appended to `clarifications`. Control returns to `intake`, so a
  vague answer can trigger one more question; after 2 rounds it proceeds with stated assumptions.
- **Pause 2, plan review (optional):** approve or edit titles/location/window before any API call.
- Pausing nodes do no work before `interrupt()`, because a node restarts from the top on resume.
- **Long-term memory:** a SQLite-backed `Store` remembers stated currency and last country per `user_id`.

## Failure modes (honest)

Found in real runs and fixed:
- **Thin source data.** Adzuna (first choice) returned ~500-character snippets: only 19% of postings named a
  skill. JSearch's full descriptions raised that to 76-86%; only the API client changed.
- **Overstated confidence.** "Java in 5 of 118 postings" was tagged *High* (118 checked). Skill facts now use
  the number of postings mentioning the skill.
- **Salaries hide in text.** JSearch's salary fields were empty on every sample posting, yet ~25% of Austin
  descriptions state pay. A regex parser extracts them; real Indian postings exposed three bugs ("₹7-10 LPA"
  read as 7 to 1,000,000; a "market estimate" counted as pay; "users. 1." read as "Rs. 1").
- **Planner drift** to neighbouring roles ("Business Analyst"); fixed with a synonyms-only rule.

Still weak:
- **Thin salary samples** where disclosure is rare: only 3 of 64 Bangalore postings state pay, so no band is
  recommended (a band needs 5). A test run once recommended a band from a single Coinbase ad (₹66 lakh); now
  such figures are shown only as anecdotal.
  Unusual pay phrasings are missed (counted as "no salary", never guessed).
- **The outlook is demand-side only.** With no supply data, the LLM weighs volume, freshness, employer count
  and pay against a rubric; both samples came out "Competitive", so it may not discriminate well.
- **Run-to-run variance.** The planner picks different synonyms (two Bangalore runs kept 67 vs 54 postings),
  so headline counts depend on the plan; the plan-review pause makes runs comparable.
- **Relevance is LLM-judged**; borderline titles are inconsistent, and the lite model sometimes skips postings
  in a batch (re-asked once, then a flagged keyword fallback). Dedupe can merge genuinely separate openings.

## What's next

1. An evaluation set: hand-labelled postings to measure relevance/skill precision and salary-parse accuracy,
   plus golden requests to regression-test the clarify decision.
2. A supply-side signal (candidate profiles, historical time-to-fill) so the outlook isn't demand-only.
3. Snapshot runs weekly to show whether demand and pay are rising or falling.
4. A persistent checkpointer (SQLite/Postgres) so paused runs survive restarts; FX conversion with a cited rate.
