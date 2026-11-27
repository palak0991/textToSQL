import dataclasses
import hashlib
import os
import streamlit as st

from core.chain import QueryResult, Text2SQL, get_api_key_for_provider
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


@st.cache_resource(show_spinner="Connecting to database...")
def get_db():
    s = get_settings()
    db = Database(s.database_url, s.schema, s.max_rows, s.statement_timeout_ms)
    # Auto-seed demo SQLite database if empty (e.g. fresh cloud deployment)
    if db.dialect == "sqlite" and not db.table_names():
        from seed import seed
        seed(s.seed_database_url)
        db._schema_text = None
    db.describe_schema()
    return s, db


try:
    base_settings, db = get_db()
except Exception as e:
    st.error(f"Startup failed: {e}")
    st.info("Check your DATABASE_URL and database connectivity.")
    st.stop()


@st.cache_resource(show_spinner="Initializing AI Engine...")
def get_engine(provider: str, model: str, key_hash: str):
    s = get_settings()
    custom_settings = dataclasses.replace(
        s,
        llm_provider=provider,
        llm_model=model,
    )
    return custom_settings, Text2SQL(db, custom_settings)


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("🗄️ Text-to-SQL")

    providers = ["google_genai", "anthropic", "openai"]
    default_p_idx = providers.index(base_settings.llm_provider) if base_settings.llm_provider in providers else 0

    with st.expander("⚙️ LLM & API Key Configuration", expanded=not bool(get_api_key_for_provider(base_settings.llm_provider))):
        selected_provider = st.selectbox(
            "Provider",
            providers,
            index=default_p_idx,
            format_func=lambda x: {
                "google_genai": "Google Gemini (Free tier available)",
                "anthropic": "Anthropic Claude",
                "openai": "OpenAI"
            }.get(x, x),
            key="llm_provider_select"
        )

        model_options = {
            "google_genai": ["gemini-flash-lite-latest", "gemini-3.8-flash", "gemini-flash-latest", "gemini-2.5-flash"],
            "anthropic": ["claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022", "claude-3-7-sonnet-20250219"],
            "openai": ["gpt-4o-mini", "gpt-4o"],
        }
        current_models = model_options.get(selected_provider, [base_settings.llm_model])
        default_m_idx = 0
        if base_settings.llm_model in current_models:
            default_m_idx = current_models.index(base_settings.llm_model)

        selected_model = st.selectbox("Model", current_models, index=default_m_idx, key="llm_model_select")

        existing_key = get_api_key_for_provider(selected_provider)
        key_input = st.text_input(
            "API Key" + (" (Loaded from secrets/env ✓)" if existing_key else " (Required)"),
            value=existing_key if existing_key else "",
            type="password",
            help="Enter your API key. Keys entered here persist for your session only.",
            key="llm_key_input"
        )
        if key_input and key_input.strip() != existing_key:
            env_var = {"anthropic": "ANTHROPIC_API_KEY", "google_genai": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}[selected_provider]
            os.environ[env_var] = key_input.strip()
            st.rerun()

    active_key = get_api_key_for_provider(selected_provider)
    key_hash = hashlib.sha256(active_key.encode()).hexdigest()[:8] if active_key else "none"

    try:
        settings, engine = get_engine(selected_provider, selected_model, key_hash)
    except Exception as e:
        st.error(f"Engine initialization failed: {e}")
        st.stop()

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


if "messages" not in st.session_state:
    st.session_state.messages = []

# Show a friendly alert if no API key is configured yet
if not active_key and not engine.chat is None:
    key_env = {"anthropic": "ANTHROPIC_API_KEY", "google_genai": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}.get(selected_provider, "API_KEY")
    st.warning(
        f"⚠️ **API Key Required:** No API key found for **{selected_provider}**. "
        f"Please enter your key in the sidebar under **⚙️ LLM & API Key Configuration** "
        f"or add `{key_env}` to your Streamlit Secrets."
    )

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
            try:
                result = engine.ask(prompt, history)
                if summarize and result.status == "ok":
                    try:
                        result.summary = engine.summarize(result)
                    except Exception:
                        pass
            except Exception as e:
                err_msg = str(e)
                if "Bearer" in err_msg or "api_key" in err_msg.lower() or "auth" in err_msg.lower():
                    err_msg = (
                        "API Authentication / Connection Error: Could not connect to the LLM.\n\n"
                        "Please verify your API key in the sidebar under **⚙️ LLM & API Key Configuration** "
                        "or in Streamlit Secrets."
                    )
                result = QueryResult(
                    question=prompt,
                    status="error",
                    error=err_msg,
                    trace=["error"]
                )
        st.session_state.messages.append({"role": "assistant", "result": result})
        render(result, len(st.session_state.messages) - 1)
