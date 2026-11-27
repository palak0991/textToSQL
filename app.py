import streamlit as st

from core.chain import QueryResult, Text2SQL
from core.config import get_settings
from core.db import Database
from core.viz import suggest_chart

st.set_page_config(page_title="Chat with your Database", page_icon="🗄️", layout="wide")

SAMPLES = [
    "Top 5 customers by total spend",
    "Monthly revenue for the last 6 months",
    "Which product category has the highest cancellation rate?",
    "How many customers signed up per country?",
]


@st.cache_resource(show_spinner="Connecting...")
def get_services():
    s = get_settings()
    db = Database(s.database_url, s.schema, s.max_rows, s.statement_timeout_ms)
    # Auto-seed demo SQLite database if empty (e.g. fresh cloud deployment)
    if db.dialect == "sqlite" and not db.table_names():
        from seed import seed
        seed(s.seed_database_url)
        db._schema_text = None
    db.describe_schema()
    return s, db, Text2SQL(db, s)


try:
    settings, db, engine = get_services()
except Exception as e:  # missing API key, DB down, no tables ...
    st.error(f"Startup failed: {e}")
    st.info("Check your .env or Streamlit Secrets (API key, LLM_PROVIDER, DATABASE_URL).")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- sidebar ----------------
with st.sidebar:
    st.title("🗄️ Text-to-SQL")
    st.caption(f"Model: `{settings.llm_provider}:{settings.llm_model}`  \n"
               f"DB: `{db.dialect}` · pipeline: `{engine.mode}`  \n"
               f"RAG: `{engine.retriever.backend if engine.retriever else 'off'}`")
    if engine.retriever and engine.retriever.fallback_reason:
        st.warning(f"Embedding fallback to local TF-IDF: {engine.retriever.fallback_reason}")
    summarize = st.toggle("Write a short answer too", value=True,
                          help="Costs one extra LLM call per question.")
    st.markdown("**Try asking**")
    for q in SAMPLES:
        if st.button(q, use_container_width=True):
            st.session_state.pending = q
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    if engine.mode == "graph":
        with st.expander("Pipeline graph (Mermaid)"):
            st.code(engine.graph_mermaid(), language="text")
    with st.expander("Database schema"):
        st.code(db.describe_schema(), language="text")
    st.caption(f"Guardrails: SELECT-only, table allowlist, {settings.max_rows}-row cap, "
               f"{settings.statement_timeout_ms // 1000}s timeout, read-only transaction.")


def render(r: QueryResult, idx: int):
    if r.status == "ok":
        if r.summary:
            st.markdown(r.summary)
        st.caption(r.explanation)
        with st.expander("Generated SQL"):
            st.code(r.sql, language="sql")
        if r.df.empty:
            st.info("The query ran but returned no rows.")
        else:
            st.dataframe(r.df)
            chart = suggest_chart(r.df)
            if chart:
                (st.line_chart if chart.kind == "line" else st.bar_chart)(chart.data)
            st.download_button("Download CSV", r.df.to_csv(index=False),
                               file_name="result.csv", key=f"dl{idx}")
        retry = f" · {r.attempts} attempts" if r.attempts > 1 else ""
        st.caption(f"{len(r.df)} rows · {r.elapsed_s:.1f}s{retry}")
        if r.trace:
            st.caption("Path: " + " → ".join(r.trace))
        ctx = r.retrieved or {}
        if ctx.get("glossary") or ctx.get("examples"):
            with st.expander(f"Retrieved context (RAG · {ctx.get('backend')})"):
                for g in ctx.get("glossary", []):
                    st.markdown(f"**Definition: {g['term']}**  \n{g['definition']}")
                for e in ctx.get("examples", []):
                    tag = "your saved example" if e.get("source") == "user" else "example"
                    st.markdown(f"**Similar {tag}** (score {e['score']}): {e['question']}")
                    st.code(e["sql"], language="sql")
        if engine.retriever and r.raw_sql and not r.df.empty:
            if st.button("👍 Save as a good example", key=f"save{idx}",
                         help="Adds this question and SQL to the example library used for retrieval."):
                engine.retriever.add_example(r.question, r.raw_sql)
                st.success("Saved. Similar future questions will use it.")
    elif r.status == "refused":
        st.info(r.explanation)
    elif r.status == "blocked":
        st.error(f"Blocked by the safety guard: {r.error}")
        with st.expander("Rejected SQL"):
            st.code(r.sql, language="sql")
    else:
        st.error("I couldn't produce a working query for that.")
        st.caption(r.error)


for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render(m["result"], i)

prompt = st.chat_input("Ask a question about your data...") or st.session_state.pop("pending", None)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    history = [{"question": m["result"].question, "sql": m["result"].sql}
               for m in st.session_state.messages
               if m["role"] == "assistant" and m["result"].status == "ok"]
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = engine.ask(prompt, history)
            if summarize and result.status == "ok":
                try:
                    result.summary = engine.summarize(result)
                except Exception:
                    pass
        st.session_state.messages.append({"role": "assistant", "result": result})
        render(result, len(st.session_state.messages) - 1)
