"""Deterministic analysis: everything numeric is computed here, in plain Python.

The LLM extracts *what* each posting asks for (relevance, skills, work mode);
this module turns those per-posting extractions into counts, medians and
shares, and packages them as citable "facts" with a sample size and a
confidence tag. That is how every number in the brief traces back to postings.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from .config import HIGH_CONFIDENCE_MIN, MEDIUM_CONFIDENCE_MIN, MIN_SALARIES_FOR_BAND

# --------------------------------------------------------------------------- #
# Relevance pre-filter (cheap, used for the "enough postings?" decision)
# --------------------------------------------------------------------------- #
_NOISE = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "mid", "level", "i", "ii", "iii",
          "iv", "entry", "graduate", "trainee", "associate", "head", "of", "and", "the", "a", "an", "-", "&"}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9+#]+", (text or "").lower())
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words}


def title_matches(title: str, variants: list[str]) -> bool:
    """True if every core word of any title variant appears in the posting title."""
    title_toks = _tokens(title)
    for v in variants:
        core = _tokens(v) - _NOISE
        if core and core <= title_toks:
            return True
    return False


# --------------------------------------------------------------------------- #
# Salary normalisation
# --------------------------------------------------------------------------- #
# Typical local salary figure relative to the US one for the same job (a wage-level
# scale, NOT an exchange rate: an Indian annual salary of 1,200,000 INR is ~12x a US
# number, not 84x). Only used to pick magnitude thresholds; reported numbers are
# never converted between currencies. Countries that commonly advertise monthly pay
# (SG, ZA, BR, MX, PL) fall into the "monthly" band naturally.
CURRENCY_SCALE = {"USD": 1, "GBP": 0.7, "EUR": 0.7, "CAD": 1.0, "AUD": 1.1, "NZD": 1.0, "CHF": 1.2,
                  "INR": 10, "SGD": 0.9, "ZAR": 6, "BRL": 2, "MXN": 6, "PLN": 2}

HOURS_PER_YEAR = 2080
_API_PERIODS = {"YEAR": "annual", "MONTH": "monthly", "WEEK": "weekly", "DAY": "daily", "HOUR": "hourly"}
DAYS_PER_YEAR = 220

_PERIOD_HINTS = [
    ("hourly", re.compile(r"per hour|/\s?hr\b|/\s?hour|hourly|p/h\b|an hour", re.I)),
    ("daily", re.compile(r"per day|/\s?day\b|daily rate|day rate", re.I)),
    ("monthly", re.compile(r"per month|/\s?month|monthly|p\.?m\.?\b|a month", re.I)),
]


def annualize(amount: float, currency: str, text: str = "", stated_period: str | None = None) -> tuple[float | None, str]:
    """Convert a salary figure to an annual amount.

    Returns (annual_amount or None, period_detected). The period is taken from
    the posting text when it says so; otherwise inferred from magnitude.
    Implausible or ambiguous values return None and are excluded (and counted).
    """
    if not amount or amount <= 0:
        return None, "missing"
    scale = CURRENCY_SCALE.get(currency, 1)
    period = _API_PERIODS.get((stated_period or "").upper())  # the API's own field wins
    if period is None:
        period = next((name for name, rx in _PERIOD_HINTS if rx.search(text or "")), None)
    if period is None:
        if amount < 150 * scale:
            period = "hourly"
        elif amount < 1500 * scale:
            return None, "ambiguous"     # could be a day rate or a weekly wage: don't guess
        elif amount < 15000 * scale:
            period = "monthly"
        else:
            period = "annual"
    factor = {"hourly": HOURS_PER_YEAR, "daily": DAYS_PER_YEAR, "weekly": 52, "monthly": 12, "annual": 1}[period]
    annual = amount * factor
    if not (5_000 * scale <= annual <= 1_000_000 * scale):
        return None, "implausible"
    return round(annual, 2), period


def posting_salary(p: dict, currency: str) -> tuple[float | None, str]:
    """Annual midpoint of a posting's disclosed salary range."""
    lo, hi = p.get("salary_min"), p.get("salary_max")
    values = [v for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not values:
        return None, "missing"
    # Period hints come from the salary's own sentence when we parsed it from text.
    context = p.get("salary_text") or f"{p.get('title', '')} {p.get('description', '')}"
    return annualize(sum(values) / len(values), currency, context, p.get("salary_period"))


# --------------------------------------------------------------------------- #
# Salary stated in the description text (when the API's salary fields are empty)
# --------------------------------------------------------------------------- #
_SYMBOLS = {"$": {"USD", "CAD", "AUD", "NZD", "SGD", "MXN"}, "£": {"GBP"}, "€": {"EUR"}, "₹": {"INR"},
            "rs": {"INR"}, "inr": {"INR"}, "usd": {"USD"}, "gbp": {"GBP"}, "eur": {"EUR"}, "cad": {"CAD"},
            "aud": {"AUD"}, "sgd": {"SGD"}, "zar": {"ZAR"}, "chf": {"CHF"}, "pln": {"PLN"}}
_NUM = r"\d{1,3}(?:[,\s]\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_UNIT = r"\s?(?:k\b|lakhs?\b|lacs?\b|lpa\b)"
_CUR = r"(?:\$|£|€|₹|(?<![a-z])(?:rs\.?|inr|usd|gbp|eur|cad|aud|sgd|zar|chf|pln)\b)"  # 'users. 1' is not Rs. 1
_NOT_EMPLOYER_PAY = re.compile(r"not (?:published|disclosed)|market estimate|glassdoor|ambitionbox|payscale", re.I)
_PER = r"(?:\s?/\s?(?:yr|year|hr|hour|month))?"   # "$143,700/year to $194,400/year"
_CODE = r"(?:\s?(?:inr|usd|gbp|eur|cad|aud|sgd|zar|chf|pln)\b)?"  # "₹6,612,000 INR - ₹6,612,600 INR"
_SALARY_RX = re.compile(
    rf"(?P<cur>{_CUR})\s?(?P<a>{_NUM})(?P<au>{_UNIT})?{_CODE}{_PER}"
    rf"(?:\s?(?:-|–|—|to)\s?(?:{_CUR})?\s?(?P<b>{_NUM})(?P<bu>{_UNIT})?)?"
    rf"|(?P<a2>\d+(?:\.\d+)?)\s?(?:-|–|to)\s?(?P<b2>\d+(?:\.\d+)?)\s?(?P<u2>lpa|lakhs?|lacs?)\b"
    rf"|(?P<a3>\d+(?:\.\d+)?)\s?(?P<u3>lpa)\b",
    re.I)
_SALARY_WORDS = re.compile(r"salary|pay|compensation|base|wage|ctc|package|remuneration|rate|stipend|ote|"
                           r"per (?:hour|year|annum|month)|/\s?(?:hr|hour|yr|year)|annually|hourly|lpa", re.I)
_TEXT_PERIODS = [("HOUR", re.compile(r"per hour|/\s?h(?:ou)?r\b|hourly|an hour|p/h", re.I)),
                 ("MONTH", re.compile(r"per month|/\s?month|monthly|a month|p\.m\.", re.I)),
                 ("YEAR", re.compile(r"per year|per annum|/\s?y(?:ea)?r\b|annual|a year|p\.a\.|lpa|ctc", re.I))]


def _to_number(num: str, unit: str | None) -> float:
    value = float(re.sub(r"[,\s]", "", num))
    unit = (unit or "").strip().lower()
    if unit == "k":
        value *= 1_000
    elif unit:  # lakh / lac / LPA
        value *= 100_000
    return value


def extract_salary_from_text(text: str | None, currency: str) -> dict | None:
    """Find an employer-stated salary in free text, in the posting's local currency.

    Returns {salary_min, salary_max, salary_period, salary_text} or None. The
    matched sentence is kept as `salary_text` so the figure stays traceable.
    Only accepts amounts next to a pay word, to skip things like "$5M in funding".
    """
    text = re.sub(r"\s+", " ", text or "")
    for m in _SALARY_RX.finditer(text):
        window = text[max(0, m.start() - 80):m.end() + 40]
        if not _SALARY_WORDS.search(window) or _NOT_EMPLOYER_PAY.search(window):
            continue  # no pay word nearby, or a third-party estimate rather than the employer's pay
        if m.group("cur"):
            symbol = m.group("cur").lower().rstrip(".")
            if currency not in _SYMBOLS.get(symbol, set()):
                continue  # a different currency: leave it out rather than mix currencies
            unit_a, unit_b = m.group("au"), m.group("bu") or m.group("au")
            if not unit_a and m.group("b"):
                unit_a = m.group("bu")  # "₹7–10 LPA": the unit after the range applies to both ends
            a = _to_number(m.group("a"), unit_a)
            b = _to_number(m.group("b"), unit_b) if m.group("b") else a
        else:
            if currency != "INR":
                continue  # LPA / lakh only make sense for Indian salaries
            a = _to_number(m.group("a2") or m.group("a3"), m.group("u2") or m.group("u3"))
            b = _to_number(m.group("b2"), m.group("u2")) if m.group("b2") else a
        if a <= 0 or b < a:
            continue
        period = next((name for name, rx in _TEXT_PERIODS if rx.search(text[m.start():m.end() + 30])), None)
        return {"salary_min": a, "salary_max": b, "salary_period": period,
                "salary_text": text[max(0, m.start() - 60):m.end() + 30].strip()}
    return None


# --------------------------------------------------------------------------- #
# Skill normalisation: merge spelling variants, count once per posting
# --------------------------------------------------------------------------- #
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "mssql": "SQL Server", "sqlserver": "SQL Server", "microsoftsqlserver": "SQL Server",
    "sql": "SQL", "nosql": "NoSQL", "mongodb": "MongoDB", "mongo": "MongoDB",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "react": "React", "reactjs": "React",
    "vue": "Vue.js", "vuejs": "Vue.js", "angular": "Angular", "angularjs": "Angular",
    "python": "Python", "python3": "Python", "r": "R", "rlanguage": "R", "java": "Java",
    "c#": "C#", "csharp": "C#", "c++": "C++", "cpp": "C++", "golang": "Go", "go": "Go",
    ".net": ".NET", "net": ".NET", "dotnet": ".NET", "aspnet": "ASP.NET",
    "excel": "Excel", "msexcel": "Excel", "microsoftexcel": "Excel", "advancedexcel": "Excel",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "tableau": "Tableau", "looker": "Looker",
    "aws": "AWS", "amazonwebservices": "AWS", "azure": "Azure", "microsoftazure": "Azure",
    "gcp": "Google Cloud", "googlecloud": "Google Cloud", "googlecloudplatform": "Google Cloud",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "ai": "AI", "artificialintelligence": "AI", "nlp": "NLP", "naturallanguageprocessing": "NLP",
    "statistics": "Statistics", "statisticalanalysis": "Statistics",
    "etl": "ETL", "datavisualization": "Data Visualization", "datavisualisation": "Data Visualization",
    "git": "Git", "github": "Git", "cicd": "CI/CD", "ci/cd": "CI/CD",
    "autocad": "AutoCAD", "solidworks": "SolidWorks", "revit": "Revit", "matlab": "MATLAB",
    "communication": "Communication", "communicationskills": "Communication",
    "stakeholdermanagement": "Stakeholder Management", "agile": "Agile", "scrum": "Scrum",
}


def _skill_key(skill: str) -> str:
    return re.sub(r"[\s\-_.]+", "", skill.strip().lower()).replace("skills", "").replace("skill", "")


def canonical_skill(skill: str) -> str | None:
    skill = (skill or "").strip()
    if not skill or len(skill) > 60:
        return None
    key = _skill_key(skill)
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    raw_key = skill.lower().replace(" ", "")
    return SKILL_ALIASES.get(raw_key, skill if not skill.islower() else skill.title())


def scan_skills(text: str) -> list[str]:
    """Keyword fallback used only if the LLM batch fails: known skills found in the text."""
    toks = set(re.findall(r"[a-z0-9+#.]+", (text or "").lower()))
    found = {SKILL_ALIASES[t] for t in toks if t in SKILL_ALIASES and len(t) > 2}
    lowered = (text or "").lower()
    for phrase in ("power bi", "machine learning", "google cloud", "sql server", "data visualization"):
        if phrase in lowered:
            found.add(SKILL_ALIASES[_skill_key(phrase)])
    return sorted(found)


# --------------------------------------------------------------------------- #
# Confidence
# --------------------------------------------------------------------------- #
LEVELS = ["Low", "Medium", "High"]


def confidence_for(n: int) -> str:
    """High >= 30 postings, Medium 10-29, Low < 10 (see README for the reasoning)."""
    if n >= HIGH_CONFIDENCE_MIN:
        return "High"
    if n >= MEDIUM_CONFIDENCE_MIN:
        return "Medium"
    return "Low"


def downgrade(level: str) -> str:
    return LEVELS[max(0, LEVELS.index(level) - 1)]


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _age_days(created: str | None, now: datetime) -> float | None:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 86400)


_COMPANY_SUFFIXES = {"inc", "incorporated", "corp", "corporation", "co", "company", "llc", "llp", "ltd", "limited",
                     "pvt", "private", "plc", "gmbh", "ag", "sa", "bv", "the"}


def employer_key(name: str) -> str:
    """'Oracle Corporation', 'ORACLE' and 'Oracle, Inc.' group as one employer."""
    words = re.findall(r"[a-z0-9]+", name.lower().replace("&", " and "))
    return " ".join(w for w in words if w not in _COMPANY_SUFFIXES) or name.lower()


def core_title(title: str) -> str:
    """'Remote Software Engineer ($300/hr)' / 'Data Analyst | Bangalore, IN' -> the title itself."""
    t = re.sub(r"[\(\[].*?[\)\]]", " ", title or "")            # bracketed notes
    t = re.split(r"\s[-–|/:]\s|\s?[|–]\s?|,", t)[0]             # location / team suffixes
    t = re.sub(r"\b(remote|hybrid|on-?site|urgent(ly)? hiring|new grad(uate)?)\b", " ", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip(" -")
    return t or (title or "").strip()


def _grouped_counts(values: list[str], key) -> Counter:
    """Count values grouped by `key`, labelled with the most common original spelling."""
    groups: dict[str, Counter] = {}
    for v in values:
        groups.setdefault(key(v), Counter())[v] += 1
    return Counter({spellings.most_common(1)[0][0]: sum(spellings.values()) for spellings in groups.values()})


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, med, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, med, q3


def _fmt_money(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


def compute_stats(postings: list[dict], extractions: list[dict], variants: list[str],
                  currency: str, now: datetime | None = None) -> dict:
    """Turn postings + per-posting LLM extractions into numbers and citable facts."""
    now = now or datetime.now(timezone.utc)
    by_id = {e["posting_id"]: e for e in extractions}
    analysed = [p for p in postings if p["id"] in by_id]
    relevant = [p for p in analysed if by_id[p["id"]].get("is_relevant")]
    n = len(relevant)
    facts: list[dict] = []

    def add_fact(fid: str, statement: str, sample: int, conf: str | None = None) -> None:
        facts.append({"id": fid, "statement": statement, "n": sample, "confidence": conf or confidence_for(sample)})

    stats: dict = {"postings_analysed": len(analysed), "relevant_postings": n, "currency": currency}
    add_fact("volume.relevant", f"{n} of {len(analysed)} analysed postings are relevant to the role "
             f"(across {len({employer_key(p['company']) for p in relevant if p['company'] != 'Unknown'})} employers).", n)

    if n == 0:
        stats.update(facts=facts, skills=[], top_employers=[], salary=None, top_titles=[], recency={}, work_mode={})
        return stats

    # Demand & recency ------------------------------------------------------
    ages = [a for a in (_age_days(p.get("created"), now) for p in relevant) if a is not None]
    if ages:
        last7 = sum(a <= 7 for a in ages)
        last30 = sum(a <= 30 for a in ages)
        recency = {"median_age_days": round(statistics.median(ages), 1), "posted_last_7_days": last7,
                   "posted_last_30_days": last30, "dated_postings": len(ages)}
        add_fact("recency.last_7_days", f"{last7} of {len(ages)} relevant postings ({last7/len(ages):.0%}) were posted "
                 f"in the last 7 days; median posting age is {recency['median_age_days']} days.", len(ages))
    else:
        recency = {}
    stats["recency"] = recency

    employers = _grouped_counts([p["company"] for p in relevant if p["company"] and p["company"] != "Unknown"],
                                employer_key)
    top_emp = [{"employer": e, "postings": c} for e, c in employers.most_common(8)]
    stats["top_employers"] = top_emp
    stats["distinct_employers"] = len(employers)
    if top_emp:
        top5 = sum(e["postings"] for e in top_emp[:5])
        add_fact("employers.top", "Top hiring employers: " + ", ".join(f"{e['employer']} ({e['postings']})" for e in top_emp[:5])
                 + f". The top 5 account for {top5/n:.0%} of relevant postings; {len(employers)} distinct employers overall.", n)

    titles = _grouped_counts([core_title(p["title"]) for p in relevant], str.lower)
    stats["top_titles"] = [{"title": t, "postings": c} for t, c in titles.most_common(6)]
    add_fact("titles.common", "Most common advertised titles: " + ", ".join(f"{t} ({c})" for t, c in titles.most_common(4)) + ".", n)

    # Work mode --------------------------------------------------------------
    modes = Counter(by_id[p["id"]].get("work_mode", "any") for p in relevant)
    stats["work_mode"] = dict(modes)
    stated = n - modes.get("any", 0)
    if stated:
        add_fact("work_mode.mix", f"Of {stated} postings that state a work mode: "
                 + ", ".join(f"{m} {c/stated:.0%}" for m, c in modes.most_common() if m != "any") + ".", stated)

    # Compensation -----------------------------------------------------------
    salaries, excluded = [], Counter()
    periods, sources = Counter(), Counter()
    for p in relevant:
        value, period = posting_salary(p, currency)
        if value is None:
            excluded[period] += 1
        else:
            salaries.append(value)
            periods[period] += 1
            sources[p.get("salary_source") or "api"] += 1
    disclosed_share = len(salaries) / n
    stats["salary_exclusions"] = dict(excluded)
    stats["salary_periods"] = dict(periods)
    stats["salary_sources"] = dict(sources)
    disclosure_conf = confidence_for(n)
    source_note = (f"{sources.get('api', 0)} from the API's salary fields, {sources.get('description', 0)} parsed from "
                   f"the description text; " if salaries else "")
    add_fact("salary.disclosure", f"{len(salaries)} of {n} relevant postings ({disclosed_share:.0%}) disclose a usable salary "
             f"({source_note}excluded: {excluded.get('missing', 0)} with none, "
             f"{excluded.get('ambiguous', 0) + excluded.get('implausible', 0)} ambiguous/implausible).", n, disclosure_conf)
    if salaries:
        values = sorted(salaries)
        q1, med, q3 = _quartiles(values)
        enough = len(values) >= MIN_SALARIES_FOR_BAND
        stats["salary"] = {"currency": currency, "p25": round(q1), "median": round(med), "p75": round(q3),
                           "n": len(values), "disclosed_share": round(disclosed_share, 3), "band_ok": enough,
                           "values": [round(v) for v in values[:MIN_SALARIES_FOR_BAND]]}
        conf = confidence_for(len(values))
        if disclosed_share < 0.25:  # few employers disclose -> sample may not represent the market
            conf = downgrade(conf)
        converted = sum(c for k, c in periods.items() if k != "annual")
        conv_note = f"; {converted} converted from hourly/daily/monthly" if converted else ""
        if enough:
            add_fact("salary.range", f"Annual pay (disclosed postings): median {_fmt_money(med, currency)}, middle 50% "
                     f"{_fmt_money(q1, currency)}-{_fmt_money(q3, currency)} ({len(values)} postings{conv_note}).",
                     len(values), conf)
        else:  # too few for quartiles: report the individual figures, clearly anecdotal
            listed = ", ".join(_fmt_money(v, currency) for v in values)
            add_fact("salary.range", f"Only {len(values)} relevant "
                     f"{'postings state' if len(values) > 1 else 'posting states'} pay "
                     f"(annual: {listed}{conv_note}); too few to estimate a market range.", len(values), "Low")
    else:
        stats["salary"] = None

    # Skills -------------------------------------------------------------------
    skill_counts: Counter = Counter()
    with_skills = 0
    for p in relevant:
        skills = {canonical_skill(s) for s in by_id[p["id"]].get("skills", [])} - {None}
        skill_counts.update(skills)  # a set: counted once per posting
        with_skills += bool(skills)
    stats["skills"] = [{"skill": s, "postings": c, "share": round(c / n, 3)} for s, c in skill_counts.most_common(20)]
    stats["postings_with_skills"] = with_skills
    # Some postings name no concrete skill at all; report that so shares are read as lower bounds.
    add_fact("skills.coverage", f"{with_skills} of {n} relevant postings ({with_skills/n:.0%}) name at least one concrete "
             f"skill in the description excerpt analysed; skill shares are lower bounds.", n)
    for s, c in skill_counts.most_common(10):
        fid = "skill." + re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
        # Evidence for a skill claim = the postings that actually mention it.
        add_fact(fid, f"{s} is requested in {c} of {n} relevant postings ({c/n:.0%}).", c)

    stats["facts"] = facts
    return stats


def fallback_outlook(stats: dict) -> tuple[str, str]:
    """Rule-based outlook, used only if the LLM brief step fails."""
    n = stats.get("relevant_postings", 0)
    fresh = (stats.get("recency") or {}).get("posted_last_7_days", 0)
    employers = stats.get("distinct_employers", 0)
    if n == 0:
        return "Hard to fill", "No matching postings were found, so there is no evidence of an active talent market; verify with the client before advertising."
    if n < 10:
        return "Hard to fill", f"Only {n} relevant postings found: a niche profile with a thin talent pool."
    if n >= 100 and employers >= 30:
        return "Competitive", f"{n} postings from {employers} employers are competing for the same profile."
    if fresh >= 0.5 * n:
        return "Competitive", f"{fresh} of {n} postings appeared in the last week: demand is accelerating."
    return "Favourable", f"Moderate demand ({n} postings, {employers} employers) for a widely available profile."
