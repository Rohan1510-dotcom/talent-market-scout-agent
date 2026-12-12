"""Command-line interface.

    python cli.py "Data Analyst, Bangalore"
    python cli.py "Engineer, Texas" --out samples/engineer_texas
    python cli.py "Nurse, Leeds" --no-plan-review
"""

from __future__ import annotations

import argparse
import re
import sys
import uuid

from talent_scout.config import missing_keys
from talent_scout.graph import build_graph
from talent_scout.memory import clear_preferences, load_preferences, open_store
from talent_scout.runner import NODE_LABELS, resume_payload, save_run, start_payload, step
from talent_scout.state import ScoutContext


def ask_clarifications(payload: dict) -> list[str]:
    print(f"\n🤔 I need a bit more detail about: \"{payload['request']}\"")
    return [input(f"  {i}. {q}\n     > ").strip() for i, q in enumerate(payload["questions"], 1)]


def review_plan(payload: dict) -> dict:
    p = payload["plan"]
    print("\n📋 Proposed search plan")
    print(f"  Titles     : {', '.join(p['title_variants'])}")
    print(f"  Location   : {p['location'] or 'whole country'} ({p['country_code'].upper()})")
    print(f"  Window     : last {p['max_days_old']} days | target ~{p['target_postings']} postings")
    print(f"  Why        : {p.get('rationale', '')}")
    choice = input("Approve? [Enter = yes, e = edit] > ").strip().lower()
    if choice != "e":
        return {"action": "approve"}
    titles = input(f"  Titles (comma-separated) [{', '.join(p['title_variants'])}] > ").strip()
    location = input(f"  Location ('-' = whole country) [{p['location']}] > ").strip()
    days = input(f"  Max days old [{p['max_days_old']}] > ").strip()
    edits: dict = {"action": "edit"}
    if titles:
        edits["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()]
    if location:
        edits["location"] = "" if location == "-" else location
    if days.isdigit():
        edits["max_days_old"] = int(days)
    return edits


def main() -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--out", help="Folder for brief.json / brief.md / postings.json (default: runs/<slug>)")
    ap.add_argument("--user", default="default", help="User id for remembered preferences")
    ap.add_argument("--no-plan-review", action="store_true", help="Skip the plan-approval pause")
    ap.add_argument("--forget", action="store_true", help="Clear remembered preferences first")
    args = ap.parse_args()

    if missing_keys():
        print(f"⚠️  Missing in .env: {', '.join(missing_keys())}. The run will degrade (see README > Setup).")
    store = open_store()
    if args.forget:
        clear_preferences(store, args.user)
    prefs = load_preferences(store, args.user)
    if prefs:
        print(f"🧠 Remembered preferences for '{args.user}': {prefs}")

    graph = build_graph(store=store)
    ctx = ScoutContext(user_id=args.user, review_plan=not args.no_plan_review)
    thread_id = str(uuid.uuid4())
    transcript: list[dict] = []

    def progress(node: str, update: dict) -> None:
        extra = ""
        if node == "check_results":
            extra = f" -> {update.get('relevant_count')} title-matched postings"
        print(f"  • {NODE_LABELS.get(node, node)}{extra}")

    status, value = step(graph, start_payload(args.request), thread_id, ctx, progress)
    while status == "interrupt":
        if value["type"] == "clarify":
            reply = ask_clarifications(value)
            transcript.append({"type": "clarify", "questions": value["questions"], "answers": reply})
        else:
            reply = review_plan(value)
            transcript.append({"type": "review_plan", "plan": value["plan"], "reply": reply})
        status, value = step(graph, resume_payload(reply), thread_id, ctx, progress)

    slug = re.sub(r"[^a-z0-9]+", "_", args.request.lower()).strip("_")[:40]
    out = save_run(value, args.out or f"runs/{slug}", transcript)
    print("\n" + value["brief_markdown"])
    print(f"✅ Saved brief.json, brief.md, postings.json and transcript.json to {out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
