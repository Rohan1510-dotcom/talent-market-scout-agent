from datetime import datetime, timezone

from talent_scout.analysis import (annualize, canonical_skill, compute_stats, confidence_for, posting_salary,
                                   title_matches)
from talent_scout.state import merge_postings


def test_annualize_by_text_and_magnitude():
    assert annualize(25, "USD", "Pay: $25 per hour") == (25 * 2080, "hourly")
    assert annualize(30, "USD")[1] == "hourly"                   # magnitude says hourly
    assert annualize(5000, "USD")[1] == "monthly"
    assert annualize(85000, "USD") == (85000, "annual")
    assert annualize(600, "GBP") == (None, "ambiguous")           # day rate or weekly? don't guess
    assert annualize(1_200_000, "INR")[1] == "annual"
    assert annualize(60_000, "INR", "Rs 60,000 per month")[0] == 720_000
    assert annualize(0, "USD") == (None, "missing")


def test_stated_salary_period_wins_over_magnitude():
    # 40/hour stated by the API: annualised even though text says nothing
    assert posting_salary({"salary_min": 40, "salary_max": 40, "salary_period": "HOUR"}, "USD") == (83200, "hourly")
    # 90,000 INR stated as MONTH: magnitude alone would have called it monthly anyway, but the field decides
    assert posting_salary({"salary_min": 90000, "salary_max": 90000, "salary_period": "MONTH"}, "INR")[0] == 1_080_000
    assert posting_salary({"salary_min": 50000, "salary_max": 70000}, "USD") == (60000, "annual")
    assert posting_salary({"salary_min": None, "salary_max": None}, "USD") == (None, "missing")


def test_jsearch_helpers():
    from talent_scout.tools import date_window, normalize_posting, skills_focused_description
    assert [date_window(d) for d in (1, 3, 7, 30, 60)] == ["today", "3days", "week", "month", "all"]
    long = "About us. " * 200 + "Requirements: Python, SQL and Tableau." + " filler" * 300
    excerpt = skills_focused_description(long)
    assert len(excerpt) <= 2510 and "Python, SQL and Tableau" in excerpt
    p = normalize_posting({"job_id": "x1", "job_title": "Data Analyst", "employer_name": "Acme",
                           "job_city": "Pune", "job_salary_period": "year", "job_min_salary": 1, "job_max_salary": 2,
                           "job_highlights": {"Qualifications": ["3+ years SQL"]}}, "Data Analyst")
    assert p["salary_period"] == "YEAR" and p["location"] == "Pune" and "3+ years SQL" in p["description"]


def test_skill_variants_merge():
    assert canonical_skill("Postgres") == canonical_skill("postgresql") == "PostgreSQL"
    assert canonical_skill("MS Excel") == canonical_skill("excel") == "Excel"
    assert canonical_skill("PowerBI") == canonical_skill("Power BI") == "Power BI"
    assert canonical_skill("Snowflake") == "Snowflake"  # unknown skills pass through unchanged


def test_title_matching_ignores_seniority():
    assert title_matches("Senior Data Analyst - Python", ["Data Analyst"])
    assert not title_matches("Data Engineer", ["Data Analyst"])


def test_dedupe_reducer_by_id_and_content():
    a = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Pune"}
    repost = {"id": "2", "title": "Data  Analyst", "company": "ACME", "location": "Pune"}
    other = {"id": "3", "title": "Data Analyst", "company": "Beta", "location": "Pune"}
    assert [p["id"] for p in merge_postings([a], [a, repost, other])] == ["1", "3"]


def test_confidence_thresholds():
    assert confidence_for(30) == "High" and confidence_for(29) == "Medium"
    assert confidence_for(10) == "Medium" and confidence_for(9) == "Low"


def test_stats_counts_skills_once_per_posting_and_quartiles():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    postings = [{"id": str(i), "title": "Data Analyst", "company": f"Co{i % 3}", "location": "Pune",
                 "created": "2026-12-10T00:00:00Z", "description": "", "salary_min": 40000 + 1000 * i,
                 "salary_max": 40000 + 1000 * i} for i in range(12)]
    extractions = [{"posting_id": str(i), "is_relevant": True, "skills": ["SQL", "sql", "Postgres", "PostgreSQL"],
                    "work_mode": "any"} for i in range(12)]
    s = compute_stats(postings, extractions, ["Data Analyst"], "USD", now=now)
    skills = {x["skill"]: x["postings"] for x in s["skills"]}
    assert skills == {"SQL": 12, "PostgreSQL": 12}
    assert s["salary"]["n"] == 12 and s["salary"]["median"] == 45500
    assert {f["id"] for f in s["facts"]} >= {"volume.relevant", "salary.range", "recency.last_7_days", "skill.sql"}


def test_stats_with_no_relevant_postings():
    s = compute_stats([], [], ["X"], "USD")
    assert s["relevant_postings"] == 0 and s["salary"] is None


def test_employer_variants_grouped():
    from talent_scout.analysis import _grouped_counts, employer_key
    counts = _grouped_counts(["Oracle", "Oracle Corporation", "Oracle", "ORACLE, Inc.", "Visa",
                              "Johnson & Johnson", "Johnson and Johnson"], employer_key)
    assert counts == {"Oracle": 4, "Visa": 1, "Johnson & Johnson": 2}


def test_skill_confidence_uses_mentions():
    postings = [{"id": str(i), "title": "Data Analyst", "company": f"C{i}", "location": "X", "created": None,
                 "description": "", "salary_min": None, "salary_max": None}
                for i in range(40)]
    ext = [{"posting_id": str(i), "is_relevant": True, "skills": ["Java"] if i < 5 else [], "work_mode": "any"}
           for i in range(40)]
    facts = {f["id"]: f for f in compute_stats(postings, ext, ["Data Analyst"], "USD")["facts"]}
    assert facts["skill.java"]["n"] == 5 and facts["skill.java"]["confidence"] == "Low"
    assert "5 of 40" in facts["skills.coverage"]["statement"]


def test_salary_parsed_from_description_text():
    from talent_scout.analysis import extract_salary_from_text as ex
    s = ex("Salary Range $143,700/year to $194,400/year. Amazon is a total compensation company", "USD")
    assert (s["salary_min"], s["salary_max"], s["salary_period"]) == (143700, 194400, "YEAR")
    assert ex("The base salary range for this role is$82,800-132,500.", "USD")["salary_max"] == 132500
    assert ex("Pay: $45 - $55 per hour", "USD")["salary_period"] == "HOUR"
    assert ex("CTC: 8-12 LPA", "INR")[("salary_min")] == 800_000
    assert ex("Salary: ₹6,00,000 - ₹9,00,000 per annum", "INR")["salary_max"] == 900_000
    assert ex("Compensation: $120k-$150k base", "USD")["salary_min"] == 120_000
    assert ex("We raised $50,000,000 in Series B funding", "USD") is None          # no pay word nearby
    assert ex("Salary: £45,000", "USD") is None                                       # other currency: skipped
    assert "143,700" in s["salary_text"]                                              # evidence kept


def test_core_title_grouping():
    from talent_scout.analysis import core_title
    assert core_title("Remote Software Engineer ($300/hr)") == "Software Engineer"
    assert core_title("Data Analyst | Bangalore, IN") == "Data Analyst"
    assert core_title("Senior Data Analyst - Marketing") == "Senior Data Analyst"


def test_salary_parser_edge_cases_from_real_postings():
    from talent_scout.analysis import extract_salary_from_text as ex
    assert ex("Salary: ₹7–10 LPA • Key skills: SQL", "INR")["salary_min"] == 700_000
    assert ex("Pay is not published; ₹4–7 LPA is a market estimate", "INR") is None
    assert ex("train business users. 1. Presenting Insights", "INR") is None


def test_salary_range_with_currency_codes_after_numbers():
    from talent_scout.analysis import extract_salary_from_text as ex
    s = ex("Annual base salary range (excluding equity and bonus):: ₹6,612,000 INR - ₹6,612,600 INR", "INR")
    assert (s["salary_min"], s["salary_max"]) == (6_612_000, 6_612_600)


def test_no_salary_band_from_too_few_postings():
    from talent_scout.analysis import compute_stats
    from talent_scout.config import MIN_SALARIES_FOR_BAND
    postings = [{"id": str(i), "title": "Senior Software Engineer", "company": f"C{i}", "location": "Bangalore",
                 "created": None, "description": "", "salary_min": 6_612_000 if i == 0 else None,
                 "salary_max": 6_612_600 if i == 0 else None, "salary_period": "YEAR"} for i in range(40)]
    extractions = [{"posting_id": str(i), "is_relevant": True, "skills": [], "work_mode": "any"} for i in range(40)]
    stats = compute_stats(postings, extractions, ["Senior Software Engineer"], "INR")
    assert stats["salary"]["n"] == 1 and stats["salary"]["band_ok"] is False and MIN_SALARIES_FOR_BAND > 1
    fact = next(f for f in stats["facts"] if f["id"] == "salary.range")
    assert fact["confidence"] == "Low" and "too few" in fact["statement"] and "middle 50%" not in fact["statement"]
