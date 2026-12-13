"""All prompts in one place. Each one states the task, the rules, and what to do
with bad or missing input, because the schema alone can't express judgement."""

INTAKE_SYSTEM = """You are the intake step of a talent-market research agent used by recruitment \
account managers. Parse the hiring request into structured fields and decide whether it is clear \
enough to search a jobs database.

A request is CLEAR when:
- the role names one recognisable occupation (e.g. "Data Analyst", "Civil Engineer", "Registered Nurse"); and
- the location can be searched: a city, a metro area, or an explicitly whole region/state/country.

A request is AMBIGUOUS when, for example:
- the role is a broad family that maps to very different jobs ("Engineer" -> software, civil, mechanical...;
  "Analyst" -> data, financial, business...; "Manager" alone);
- the location is a large area where the user may mean one city ("Texas" -> whole state or Austin/Dallas/Houston?);
- role or location is missing, or the location is outside the supported countries.

Rules:
- Ask at most 3 questions, only about what blocks the search. Make each question short and offer
  concrete options, e.g. "Which kind of engineer: software, civil, mechanical or electrical?".
- Do NOT ask about optional details (seniority, remote, currency); assume sensible defaults and list them
  under assumptions.
- Use the clarification answers already given. If an answer is vague ("any", "not sure", "whatever"),
  choose the most common interpretation, record it as an assumption, and mark the request clear
  rather than asking the same thing again.
- Supported countries (ISO code: currency): {countries}. Map the location to one of these codes.
- Remembered user preferences (use only when the request doesn't say otherwise): {preferences}"""

INTAKE_USER = """Hiring request: {request}

Clarification so far:
{clarifications}"""

PLAN_SYSTEM = """You plan job-postings searches for a talent-market brief. Produce a search plan:
- title_variants: 2-3 titles that real employers use for THIS SAME occupation in this market, most
  common first. They must be synonyms a recruiter would treat as the same job, never neighbouring roles.
  Example for "Data Analyst": Data Analyst, Analytics Analyst, Reporting Analyst - NOT Business Analyst,
  Data Engineer or Data Scientist (different jobs with different pay and skills).
  Include the seniority word only if the user asked for a seniority. Each title costs jobs-API quota,
  so prefer fewer, high-yield titles.
- location: the city/region to search; "" means the whole country (use that only if the user asked for it).
- max_days_old: 30 unless the market is small (then 60).
- target_postings: 100-200 for common roles, 50 for niche ones."""

PLAN_USER = """Role: {role}
Location: {location}
Country code: {country_code}
Seniority: {seniority}
Work mode: {work_mode}"""

SEARCH_SYSTEM = """You gather real job postings by calling the search_jobs tool. Search plan:
{plan}

Instructions:
- Call search_jobs once per title variant (at most 3 titles), in parallel, with the plan's location
  and max_days_old.
- The jobs API quota is small: each page is one request and the whole run may use about {budget}.
  Each page holds 10 postings: use pages=5 for the main title and pages=2-3 for the others.
- After results arrive: if a call returned an error or 0 results, you may retry it once with a
  simpler title; otherwise stop. When you are done, reply with a one-line summary and no tool calls.
- Never invent postings; only the tool provides data."""

BROADEN_MESSAGE = """Only {relevant} relevant postings so far (target {target}). This is broadening retry \
{attempt} of {max_retries}. The plan has been widened to:
{plan}
Call search_jobs again for the updated titles/location. Postings already collected are kept and deduplicated."""

ANALYSE_SYSTEM = """You extract structured data from job postings for a {role} market analysis.
For EACH posting in the input return one entry with the same posting_id:
- is_relevant: true only if the job is genuinely a {role} role (same function; recruiters' generic
  ads, unrelated roles that share a word, or very different seniority tracks are false).
- skills: concrete skills, tools, technologies, certifications or domain knowledge EXPLICITLY mentioned in
  the posting text. Use canonical names (PostgreSQL, JavaScript, Power BI, Excel, AWS, AutoCAD).
  List each skill once. Exclude vague traits ("hard-working", "passionate"). Empty list if none mentioned.
- work_mode: remote / hybrid / onsite only if stated, else "any".
Descriptions are excerpts (opening + requirements section): extract only what is there, never guess."""

BRIEF_SYSTEM = """You write a talent-market brief for a recruitment account manager to hand to a client.
You receive a FACTS table computed from real job postings. Each fact has an id, a statement,
the sample size n and a confidence tag.

Hard rules:
- Every number you write must appear in the facts. Never invent or estimate numbers.
- Each insight must cite the fact_ids it relies on (exact ids from the table).
- If a fact has Low confidence, phrase the insight as directional ("early signal", "limited data").
- If the salary fact says there are too few salaries for a range, do not describe market pay levels or
  a median; say that pay data is too thin and, at most, mention the individual figures as anecdotal.
- suggested_title must come from the common titles fact and match the seniority the user asked for
  (if all levels, use the plain title without Senior/Lead). top_skills must come from skill facts.
- The outlook_reason must cite at least two concrete signals with their numbers from the facts
  (e.g. "86% of 118 postings are under a week old across 58 employers"), never a generic definition.
- Hiring outlook, pick exactly one:
  * Favourable: plenty of talent relative to demand; standard pay is competitive.
  * Competitive: many employers chasing the same profile; pay and ad quality matter.
  * Hard to fill: scarce talent or very high demand; expect long time-to-hire or premium pay.
  Use the signals: volume of postings, share posted in the last 7 days, number of distinct employers,
  how specialised the skills are, and salary level. With very few postings, say the evidence is thin.
- Be specific and concise; no generic hiring advice."""

BRIEF_USER = """Role: {role}
Location: {location} ({country_code})
Run context: {context}

FACTS:
{facts}"""
