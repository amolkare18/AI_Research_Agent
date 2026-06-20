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


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("search", search_node)
    graph.add_node("critic", critic_node)
    graph.add_node("writer", writer_node)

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
