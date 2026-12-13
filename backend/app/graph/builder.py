"""LangGraph assembly + Postgres checkpointer.

load_history -> [rewrite_query if history] -> retrieve -> rerank -> check_relevance -> (fallback | prepare_context)
-> generate_answer -> validate_citations -> (finalize | fallback)
"""
import atexit
from functools import lru_cache
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from app.core.config import get_settings
from app.core.providers import LLMProvider, get_llm_provider

from .nodes import make_nodes
from .state import RagState


def build_graph(llm: LLMProvider | None = None, retriever: Callable | None = None, checkpointer: Any = None):
    kwargs = {"retriever": retriever} if retriever else {}
    n = make_nodes(llm or get_llm_provider(), **kwargs)
    g = StateGraph(RagState)
    for name, fn in n.items():
        g.add_node(name, fn)
    g.add_edge(START, "load_history")
    g.add_conditional_edges("load_history", lambda s: "rewrite_query" if s.get("messages") else "retrieve",
                            ["rewrite_query", "retrieve"])
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "check_relevance")
    g.add_conditional_edges("check_relevance", lambda s: "fallback" if s.get("decision_node") else "prepare_context",
                            ["fallback", "prepare_context"])
    g.add_edge("prepare_context", "generate_answer")
    g.add_edge("generate_answer", "validate_citations")
    g.add_conditional_edges("validate_citations", lambda s: "fallback" if s.get("decision_node") else "finalize",
                            ["fallback", "finalize"])
    g.add_edge("finalize", END)
    g.add_edge("fallback", END)
    return g.compile(checkpointer=checkpointer)


def psycopg_url(sqlalchemy_url: str) -> str:
    return sqlalchemy_url.replace("postgresql+psycopg://", "postgresql://", 1)


@lru_cache
def get_checkpointer():
    """Postgres checkpointer (tables created on first use). One shared pool for the process."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(psycopg_url(get_settings().DATABASE_URL), min_size=1, max_size=5, open=True,
                          kwargs={"autocommit": True, "row_factory": dict_row})
    atexit.register(pool.close)
    saver = PostgresSaver(pool)
    saver.setup()
    return saver


@lru_cache
def get_graph():
    return build_graph(checkpointer=get_checkpointer())


def run_chat_turn(conversation_id: str, question: str, filters: dict[str, Any] | None = None, graph=None) -> RagState:
    """Run one turn; the checkpoint thread is the conversation id."""
    g = graph or get_graph()
    return g.invoke({"conversation_id": conversation_id, "question": question, "filters": filters or {}},
                    config={"configurable": {"thread_id": conversation_id}})
