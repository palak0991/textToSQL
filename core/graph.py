"""The retrieve -> generate -> validate -> execute -> repair pipeline as a LangGraph state machine.

 START -> retrieve -> generate --refused / out of retries--------------------------> END
                         |  ^
                generated|  | (retry budget left)
                         v  |
                      validate --blocked by guard (never retried)------------------> END
                         | validated
                         v
                      execute --ok------------------------------------------------> END
                         | db_error (retry budget left)
                         v
                       repair --feeds the DB error back to the LLM--> generate

* retrieve: RAG step. Fetches business definitions + similar solved questions and builds the prompt.
* Each node is a small function over GraphState, so it can be unit-tested, traced, and extended
  (e.g. add a "clarify" or "human_approval" node) without touching the others.
"""
from __future__ import annotations

from typing import Any, Callable, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from sqlalchemy.exc import SQLAlchemyError

from .guard import UnsafeSQLError, validate_sql


class GraphState(TypedDict, total=False):
    question: str
    history: list           # earlier successful Q/SQL pairs (for follow-ups)
    retrieved: dict         # RAG context: glossary + examples + backend used
    messages: list          # conversation sent to the LLM (grows on repair)
    attempts: int           # number of generate calls so far
    sql: str                # raw SQL from the LLM
    safe_sql: str           # validated, LIMIT-capped SQL
    explanation: str
    df: Any                 # pandas DataFrame on success
    status: str             # generated|refused|parse_error|blocked|validated|db_error|ok|llm_error
    error: str
    trace: list             # node names visited, for debugging / the UI


def build_graph(sql_llm, db, max_rows: int, max_retries: int,
                retrieve_fn: Callable[[str], dict], make_messages: Callable[[str, list, dict], list]):
    # ---------------- nodes ----------------
    def retrieve(state: GraphState) -> dict:
        history = state.get("history", [])
        ctx = retrieve_fn(state["question"])
        return {"retrieved": ctx, "messages": make_messages(state["question"], history, ctx),
                "trace": state.get("trace", []) + ["retrieve"]}

    def generate(state: GraphState) -> dict:
        base = {"attempts": state.get("attempts", 0) + 1,
                "trace": state.get("trace", []) + ["generate"]}
        try:
            resp = sql_llm.invoke(state["messages"])
        except Exception as e:
            err_msg = str(e)
            if "Bearer" in err_msg or "api_key" in err_msg.lower() or "auth" in err_msg.lower():
                err_msg = f"LLM API Authentication / Connection Error ({type(e).__name__}): Please verify your API key and provider configuration. ({e})"
            return {**base, "status": "llm_error", "sql": "", "error": err_msg}
        if resp is None:
            return {**base, "status": "parse_error", "sql": "",
                    "error": "The model returned an unparseable response."}
        if not resp.can_answer or not resp.sql.strip():
            return {**base, "status": "refused", "sql": "", "explanation": resp.explanation}
        return {**base, "status": "generated", "sql": resp.sql, "explanation": resp.explanation}

    def validate(state: GraphState) -> dict:
        trace = state["trace"] + ["validate"]
        try:
            safe = validate_sql(state["sql"], db.table_names(), dialect=db.sqlglot_dialect,
                                max_rows=max_rows, schema=db.schema)
        except UnsafeSQLError as e:
            return {"trace": trace, "status": "blocked", "error": str(e)}
        return {"trace": trace, "status": "validated", "safe_sql": safe}

    def execute(state: GraphState) -> dict:
        trace = state["trace"] + ["execute"]
        try:
            df = db.run_query(state["safe_sql"])
        except SQLAlchemyError as e:
            return {"trace": trace, "status": "db_error", "error": str(getattr(e, "orig", e))}
        return {"trace": trace, "status": "ok", "df": df, "error": ""}

    def repair(state: GraphState) -> dict:
        msgs = list(state["messages"])
        if state.get("sql"):
            msgs.append(AIMessage(content=state["sql"]))
            msgs.append(HumanMessage(content=(
                f"That query failed with this database error:\n{state['error']}\n"
                "Fix the query and try again.")))
        else:
            msgs.append(HumanMessage(content=(
                "Your previous response could not be parsed. "
                "Respond again using the required structure.")))
        return {"messages": msgs, "trace": state["trace"] + ["repair"]}

    # ---------------- routing ----------------
    def after_generate(state: GraphState) -> str:
        if state["status"] in ("refused", "llm_error"):
            return END
        if state["status"] == "parse_error":
            return "repair" if state["attempts"] <= max_retries else END
        return "validate"

    def after_validate(state: GraphState) -> str:
        return END if state["status"] == "blocked" else "execute"  # never retry a blocked query

    def after_execute(state: GraphState) -> str:
        if state["status"] == "ok":
            return END
        return "repair" if state["attempts"] <= max_retries else END

    # ---------------- wiring ----------------
    g = StateGraph(GraphState)
    for name, fn in [("retrieve", retrieve), ("generate", generate), ("validate", validate),
                     ("execute", execute), ("repair", repair)]:
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_conditional_edges("generate", after_generate,
                            {"validate": "validate", "repair": "repair", END: END})
    g.add_conditional_edges("validate", after_validate, {"execute": "execute", END: END})
    g.add_conditional_edges("execute", after_execute, {"repair": "repair", END: END})
    g.add_edge("repair", "generate")
    return g.compile()


def mermaid(compiled_graph) -> str:
    return compiled_graph.get_graph().draw_mermaid()
