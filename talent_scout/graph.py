r"""Graph wiring. Read this file to see the whole agent at a glance.

START -> intake --(clear?)--> plan_search -> review_plan -> search_agent <-> tools
            ^          \--no--> clarify [interrupt] --/                 |
            \___________________________/                               v
                                       broaden <--(too few)-- check_results
                                          |                       | (enough / retries used up)
                                          v                       v  Send() x N
                                    search_agent            analyse_batch (parallel)
                                                                  v
                                             aggregate -> write_brief -> finalize -> END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from . import nodes
from .state import ScoutContext, ScoutState
from .tools import search_jobs


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState, context_schema=ScoutContext)

    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("review_plan", nodes.review_plan)
    g.add_node("search_agent", nodes.search_agent)
    g.add_node("tools", ToolNode([search_jobs]))
    g.add_node("check_results", nodes.check_results)
    g.add_node("broaden", nodes.broaden)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("aggregate", nodes.aggregate)
    g.add_node("write_brief", nodes.write_brief)
    g.add_node("finalize", nodes.finalize)

    g.add_edge(START, "intake")
    # Decision 1: is the request clear? (clarify loops back to intake to re-assess with the answers)
    g.add_conditional_edges("intake", nodes.route_after_intake, ["clarify", "plan_search"])
    g.add_edge("clarify", "intake")
    g.add_edge("plan_search", "review_plan")
    g.add_edge("review_plan", "search_agent")
    # The model decides: call the jobs tool again, or stop searching.
    g.add_conditional_edges("search_agent", nodes.route_after_search, ["tools", "check_results"])
    # Back to the model only if a search failed or was empty (it may retry); otherwise straight on.
    g.add_conditional_edges("tools", nodes.route_after_tools, ["search_agent", "check_results"])
    # Decision 2: enough postings? broaden (max 2x) or fan out batches with Send.
    g.add_conditional_edges("check_results", nodes.route_after_check, ["broaden", "analyse_batch", "aggregate"])
    g.add_edge("broaden", "search_agent")
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", "finalize")
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer or InMemorySaver(), store=store)
