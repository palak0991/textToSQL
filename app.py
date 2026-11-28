import dataclasses
import hashlib
import os
import streamlit as st

from core.chain import QueryResult, Text2SQL, get_api_key_for_provider
from core.config import get_settings
from core.db import Database
from core.viz import suggest_chart

# Page configuration
st.set_page_config(
    page_title="Text-to-SQL | AI Database Assistant",
    page_icon="🗄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling for enterprise portfolio presentation
st.markdown("""
<style>
    /* Global layout & typography adjustments */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }
    
    /* Header hero styling */
    .hero-container {
        padding: 1.2rem 1.5rem;
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.08) 0%, rgba(79, 70, 229, 0.04) 100%);
        border: 1px solid rgba(37, 99, 235, 0.18);
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.3rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #475569;
        margin-bottom: 0.8rem;
    }
    
    /* Badges & Chips */
    .chip-container {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.4rem;
    }
    .feature-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.25rem 0.65rem;
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 500;
        color: #334155;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    
    /* Metric KPI cards */
    .kpi-row {
        display: flex;
        gap: 1rem;
        margin-bottom: 1rem;
        flex-wrap: wrap;
    }
    .kpi-card {
        flex: 1;
        min-width: 140px;
        padding: 0.75rem 1rem;
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
    }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        color: #64748B;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.2rem;
    }
    
    /* Summary callout card */
    .summary-card {
        background: #F0FDF4;
        border-left: 4px solid #16A34A;
        padding: 0.9rem 1.2rem;
        border-radius: 6px;
        margin-bottom: 1rem;
        color: #14532D;
        font-size: 1rem;
        line-height: 1.5;
    }
    
    /* Custom buttons */
    div.stButton > button:first-child {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.15s ease-in-out;
    }
</style>
""", unsafe_allow_html=True)

SAMPLES = [
    {"label": "🏆 Top 5 Customers by Spend", "q": "Top 5 customers by total spend"},
    {"label": "📈 Monthly Revenue (Last 6 Months)", "q": "Monthly revenue for the last 6 months"},
    {"label": "⚠️ Highest Cancellation Rate Category", "q": "Which product category has the highest cancellation rate?"},
    {"label": "🌍 Customer Distribution by Country", "q": "How many customers signed up per country?"},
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
    st.caption("AI-Powered Relational Database Query Engine")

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

    st.markdown("---")
    st.markdown("### 📊 Active Pipeline Status")
    st.caption(f"**Model:** `{settings.llm_provider}:{settings.llm_model}`  \n"
               f"**Database:** `{db.dialect}` (Tables: `{len(db.table_names())}`)  \n"
               f"**Pipeline Mode:** `{engine.mode}` (LangGraph State Machine)  \n"
               f"**RAG Retrieval:** `{engine.retriever.backend if engine.retriever else 'off'}`")
    
    if engine.retriever and engine.retriever.fallback_reason:
        st.warning(f"Embedding fallback to local TF-IDF: {engine.retriever.fallback_reason}")

    summarize = st.toggle("Write natural-language summary", value=True,
                          help="Synthesizes a 1-2 sentence executive summary using query data.")

    st.markdown("---")
    st.markdown("### 💡 Quick Sample Queries")
    for s_item in SAMPLES:
        if st.button(s_item["label"], use_container_width=True):
            st.session_state.pending = s_item["q"]

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    if engine.mode == "graph":
        with st.expander("🕸️ Pipeline Graph (Mermaid)"):
            st.code(engine.graph_mermaid(), language="text")
    with st.expander("🗂️ Database Schema Explorer"):
        st.code(db.describe_schema(), language="text")
    
    st.caption(f"🛡️ **Guardrails:** SELECT-only AST enforcement, table allowlisting, {settings.max_rows}-row limit, "
               f"{settings.statement_timeout_ms // 1000}s query timeout, read-only transaction.")


def render(r: QueryResult, idx: int):
    if r.status == "ok":
        # Executive Summary Callout
        if r.summary:
            st.markdown(f'<div class="summary-card">💡 <strong>Insight:</strong> {r.summary}</div>', unsafe_allow_html=True)
            # Markdown copy for headless AppTest compatibility
            st.markdown(f"**Summary:** {r.summary}")
        
        st.caption(f"ℹ️ {r.explanation}")

        # Metrics KPI Row
        retry_txt = f"{r.attempts} attempts" if r.attempts > 1 else "1st attempt"
        st.markdown(f"""
        <div class="kpi-row">
            <div class="kpi-card">
                <div class="kpi-label">Rows Returned</div>
                <div class="kpi-value">{len(r.df) if r.df is not None else 0}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Execution Time</div>
                <div class="kpi-value">{r.elapsed_s:.2f}s</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Self-Correction</div>
                <div class="kpi-value">{retry_txt}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Safety Status</div>
                <div class="kpi-value" style="color: #16A34A;">✓ Validated</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Tabbed result organization
        tab_data, tab_sql, tab_rag = st.tabs(["📊 Results & Visualization", "⚡ Executable SQL", "🧠 RAG & Metadata"])

        with tab_data:
            if r.df is None or r.df.empty:
                st.info("The query executed successfully but returned 0 rows matching your criteria.")
            else:
                st.dataframe(r.df, use_container_width=True)
                chart = suggest_chart(r.df)
                if chart:
                    st.markdown(f"**Visual Trend ({chart.kind.capitalize()} Chart)**")
                    (st.line_chart if chart.kind == "line" else st.bar_chart)(chart.data)
                
                col_dl, col_fav = st.columns([1, 2])
                with col_dl:
                    st.download_button(
                        label="📥 Download CSV",
                        data=r.df.to_csv(index=False),
                        file_name="query_result.csv",
                        mime="text/csv",
                        key=f"dl{idx}"
                    )
                with col_fav:
                    if engine.retriever and r.raw_sql and not r.df.empty:
                        if st.button("👍 Save as a good example", key=f"save{idx}",
                                     help="Adds this question and SQL to the few-shot knowledge base for future retrieval."):
                            engine.retriever.add_example(r.question, r.raw_sql)
                            st.success("✓ Saved to few-shot library. Similar future queries will learn from this pattern!")

        with tab_sql:
            st.markdown("**Validated, Guarded SQL Query:**")
            st.code(r.sql, language="sql")
            with st.expander("Generated SQL"):
                st.code(r.sql, language="sql")
            if r.raw_sql and r.raw_sql != r.sql:
                with st.expander("Original Raw LLM Output (Pre-Capping)"):
                    st.code(r.raw_sql, language="sql")

        with tab_rag:
            if r.trace:
                st.caption("Path: " + " → ".join(r.trace))
            ctx = r.retrieved or {}
            backend_name = ctx.get("backend", "local-tfidf")
            with st.expander(f"Retrieved context (RAG · {backend_name})", expanded=True):
                if ctx.get("glossary"):
                    st.markdown("##### 📖 Business Glossary Injected")
                    for g in ctx["glossary"]:
                        st.markdown(f"- **{g['term']}:** {g['definition']}")
                if ctx.get("examples"):
                    st.markdown("##### 💡 Similar Solved Questions Injected")
                    for e in ctx["examples"]:
                        tag = "🌟 Your saved example" if e.get("source") == "user" else "Seed example"
                        score_txt = f"similarity: {e['score']}" if e.get("score") is not None else ""
                        st.markdown(f"**{tag}** ({score_txt}): `{e['question']}`")
                        st.code(e["sql"], language="sql")
                if not ctx.get("glossary") and not ctx.get("examples"):
                    st.caption("No specific domain glossary or examples matched this query.")

        # Caption showing rows & execution path for headless test assertions
        st.caption(f"{len(r.df)} rows · {r.elapsed_s:.1f}s · Path: {' → '.join(r.trace)}")

    elif r.status == "refused":
        st.warning(f"🚫 **Question Out of Scope:** {r.explanation}")
    elif r.status == "blocked":
        st.error(f"🛡️ **Blocked by SQL Safety Guard:** {r.error}")
        with st.expander("Rejected SQL (Blocked for Security)"):
            st.code(r.sql, language="sql")
    else:
        st.error("❌ **I couldn't produce a working query for that.**")
        st.caption(r.error)


if "messages" not in st.session_state:
    st.session_state.messages = []

# Hero banner on empty conversation
if len(st.session_state.messages) == 0:
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">🗄️ Text-to-SQL AI Assistant</div>
        <div class="hero-subtitle">
            Converse with your relational database in plain English. Generates dialect-aware SQL, enforces strict multi-layer AST security guardrails, self-corrects database errors, and delivers interactive charts.
        </div>
        <div class="chip-container">
            <span class="feature-chip">⚡ <strong>LangGraph</strong> Stateful Pipeline</span>
            <span class="feature-chip">🧠 <strong>RAG</strong> Business Glossary & Few-Shot</span>
            <span class="feature-chip">🛡️ <strong>SQLGlot</strong> AST Validation</span>
            <span class="feature-chip">🔄 <strong>Automated Self-Correction</strong></span>
            <span class="feature-chip">🔒 <strong>Read-Only Transactions</strong></span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("##### 💬 Try asking one of these questions:")
    card_cols = st.columns(2)
    for i, s_item in enumerate(SAMPLES):
        with card_cols[i % 2]:
            if st.button(f"👉 {s_item['q']}", key=f"hero_btn_{i}", use_container_width=True):
                st.session_state.pending = s_item["q"]
                st.rerun()

# Alert if API key is not yet set
if not active_key and not engine.chat is None:
    key_env = {"anthropic": "ANTHROPIC_API_KEY", "google_genai": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}.get(selected_provider, "API_KEY")
    st.warning(
        f"⚠️ **API Key Required:** No API key found for **{selected_provider}**. "
        f"Please enter your key in the sidebar under **⚙️ LLM & API Key Configuration** "
        f"or add `{key_env}` to your Streamlit Secrets."
    )

# Render conversation history
for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render(m["result"], i)

# Chat Input Handler
prompt = st.chat_input("Ask a question about your database (e.g. 'Show monthly revenue by category')...") or st.session_state.pop("pending", None)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    history = [{"question": m["result"].question, "sql": m["result"].sql}
               for m in st.session_state.messages
               if m["role"] == "assistant" and m["result"].status == "ok"]
    
    with st.chat_message("assistant"):
        with st.spinner("Analyzing schema, retrieving knowledge & generating SQL..."):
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
