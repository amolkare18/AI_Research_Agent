"""
graph.py
Defines the LangGraph state schema and wires the nodes/edges together.

Flow:
  orchestrator -> search -> critic -> (conditional)
                                          |-- fail, retries left --> search (retry)
                                          |-- pass, more sub-Qs left --> search (next)
                                          |-- pass, all done --> writer -> END
"""

from typing import TypedDict
from langgraph.graph import StateGraph, END
from langsmith import traceable

from nodes.orchestrator import orchestrator_node
from nodes.search import search_node
from nodes.critic import critic_node, route_after_critic
from nodes.writer import writer_node


class ResearchState(TypedDict):
    session_id: int
    topic: str
    sub_questions: list          # [{id, question, status, critic_reason}]
    current_index: int
    retry_count: dict            # sq_id -> int
    evidence: dict                # sq_id -> list of {snippet, source_url}
    final_report: str


def _traced_node(name: str, fn):
    @traceable(name=name, run_type="chain")
    def _wrapped(state: dict) -> dict:
        return fn(state)

    return _wrapped


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("orchestrator", _traced_node("orchestrator", orchestrator_node))
    graph.add_node("search", _traced_node("search", search_node))
    graph.add_node("critic", _traced_node("critic", critic_node))
    graph.add_node("writer", _traced_node("writer", writer_node))

    graph.set_entry_point("orchestrator")

    graph.add_edge("orchestrator", "search")
    graph.add_edge("search", "critic")

    # Conditional edge: critic decides retry vs next sub-question vs writer
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "retry_search": "search",
            "next_search": "search",
            "writer": "writer",
        },
    )

    graph.add_edge("writer", END)

    return graph.compile()


# Singleton compiled graph, imported by app.py
research_graph = build_graph()
