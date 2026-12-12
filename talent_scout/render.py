"""Render a MarketBrief (as dict) to client-readable Markdown. Pure templating: no LLM."""

from __future__ import annotations

BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
OUTLOOK = {"Favourable": "🟢 Favourable", "Competitive": "🟠 Competitive", "Hard to fill": "🔴 Hard to fill"}


def render_markdown(b: dict) -> str:
    rec, notes, out = b["recommendations"], b["run_notes"], b["hiring_outlook"]
    lines = [
        f"# Talent Market Brief: {b['role']}, {b['location']}",
        f"*Generated {b['generated_at']} from {notes['relevant_postings']} relevant live job postings "
        f"(JSearch / Google for Jobs, {b['country_code'].upper()}).*",
        "",
        "## Summary",
        b["summary"],
        "",
        f"## Hiring outlook: {OUTLOOK.get(out['rating'], out['rating'])}",
        out["reason"],
        "",
        "## Insights",
        "| # | Insight | Confidence | Postings |",
        "|---|---|---|---|",
    ]
    for i, ins in enumerate(b["insights"], 1):
        lines.append(f"| {i} | {ins['statement']} | {BADGE[ins['confidence']]} | {ins['postings_count']} |")

    lines += ["", "## Recommendations", f"- **Suggested job title:** {rec['suggested_title']}"]
    band = rec.get("salary_band")
    if band:
        lines.append(f"- **Salary band ({band['period']}, {band['currency']}):** {band['p25']:,.0f} - {band['p75']:,.0f} "
                     f"(median {band['median']:,.0f}; {band['based_on_postings']} postings with disclosed pay)")
    lines.append(f"- **Pay guidance:** {rec['salary_note']}")
    if rec["top_skills"]:
        lines.append("- **Lead the job description with:** " + ", ".join(
            f"{s['skill']} ({s['postings']} posting{'s' if s['postings'] != 1 else ''}, {s['share']:.0%})" for s in rec["top_skills"]))

    if b.get("top_employers"):
        lines += ["", "## Top hiring employers", "| Employer | Postings |", "|---|---|"]
        lines += [f"| {e['employer']} | {e['postings']} |" for e in b["top_employers"][:8]]

    lines += ["", "## Evidence (computed facts)", "| Fact | n | Confidence |", "|---|---|---|"]
    lines += [f"| {f['statement']} | {f['n']} | {f['confidence']} |" for f in b["facts"]]

    lines += ["", "## Run notes"]
    if notes["questions_asked"]:
        lines.append("**Clarifying questions**")
        lines += [f"- Q: {qa['question']}  \n  A: {qa['answer']}" for qa in notes["questions_asked"]]
    else:
        lines.append("- No clarifying questions were needed.")
    lines.append(f"- Fetch attempts: {notes['fetch_attempts']} | postings fetched (deduplicated): {notes['postings_fetched']} "
                 f"| analysed: {notes['postings_analysed']} | relevant: {notes['relevant_postings']}")
    lines.append("- Searches run:")
    lines += [f"  - {q}" for q in notes["search_queries"]] or ["  - none"]
    if notes["assumptions"]:
        lines.append("- Assumptions:")
        lines += [f"  - {a}" for a in notes["assumptions"]]
    if notes["warnings"]:
        lines.append("- Warnings:")
        lines += [f"  - {w}" for w in notes["warnings"]]
    lines += ["", "*Confidence: High = 30+ postings behind the figure, Medium = 10-29, Low = under 10 "
              "(salary confidence drops one level when under 25% of postings disclose pay).*"]
    return "\n".join(lines) + "\n"
