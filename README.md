# Text-to-SQL | Production-Grade AI Database Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-1.5+-green.svg)](https://python.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2+-blueviolet.svg)](https://langchain-ai.github.io/langgraph/)
[![SQLGlot](https://img.shields.io/badge/SQLGlot-30+-orange.svg)](https://github.com/tobymao/sqlglot)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-red.svg)](https://streamlit.io/)
[![Database](https://img.shields.io/badge/Database-SQLite%20%7C%20PostgreSQL-blue.svg)](https://www.postgresql.org/)
[![Tests](https://img.shields.io/badge/Tests-64%20Passed-brightgreen.svg)](tests/)

**Ask questions in plain English. Get validated, dialect-aware SQL queries, execute them safely in read-only transactions, and explore your data with interactive visualizations and AI summaries — without writing SQL manually.**

Text-to-SQL is an enterprise-grade AI database assistant built with **LangChain**, **LangGraph**, **Retrieval-Augmented Generation (RAG)**, **SQLGlot AST validation**, and **Streamlit**. It solves real-world data access challenges by enabling non-technical users to converse with relational databases while enforcing strict multi-layer security guardrails and automated query self-correction.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [LangGraph Workflow Deep Dive](#langgraph-workflow-deep-dive)
- [RAG (Retrieval-Augmented Generation) Architecture](#rag-retrieval-augmented-generation-architecture)
- [SQL Security & Multi-Layer Guardrails](#sql-security--multi-layer-guardrails)
- [Project Structure](#project-structure)
- [Prerequisites & Installation](#prerequisites--installation)
- [Environment Variable Configuration](#environment-variable-configuration)
- [Quick Start (SQLite)](#quick-start-sqlite)
- [PostgreSQL with Docker Setup](#postgresql-with-docker-setup)
- [Example Queries](#example-queries)
- [Evaluation & Benchmarking Framework](#evaluation--benchmarking-framework)
- [Running Automated Tests](#running-automated-tests)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Overview

Traditional database reporting requires users to understand complex SQL syntax, schema topologies, and dialect-specific functions. In contrast, standard LLM code generation often suffers from:
1. **Schema Hallucinations:** Referencing non-existent columns or hallucinated tables.
2. **Business Metric Misinterpretation:** Calculating revenue or churn differently from internal business rules.
3. **Security Vulnerabilities:** Risking destructive queries (`DROP`, `DELETE`, `UPDATE`), unauthorized schema introspection, or SQL injection.
4. **Execution Fragility:** Failing outright when the generated SQL encounters runtime database syntax or type mismatch errors.

This project addresses each challenge through a modular, defense-in-depth architecture:
- **Schema-Aware Context & Introspection:** Inspects primary keys, foreign keys, and categorical sample values dynamically.
- **RAG for Domain Knowledge:** Injects curated business metrics and similar validated SQL query examples before prompting the LLM.
- **Stateful LangGraph Pipeline:** Orchestrates retrieval, generation, AST validation, execution, and self-correction.
- **Strict SQLGlot Guardrails:** Enforces single-statement, read-only SELECT queries with row limits and table allowlists.
- **Automated Self-Correction:** Feeds database runtime error messages back to the LLM to automatically repair failed queries.

---

## Key Features

- **Natural Language to SQL:** Generates dialect-aware SQL queries (PostgreSQL and SQLite) using structured output models with confidence status and plain-English explanations.
- **LangGraph Stateful Orchestration:** Implements a cyclic state machine (`retrieve` &rarr; `generate` &rarr; `validate` &rarr; `execute` &rarr; `repair`) with recursion safety and execution path tracing.
- **Domain-Specific RAG:**
  - **Business Glossary:** Grounding terms (e.g., net revenue excludes cancelled orders, active customer threshold).
  - **Few-Shot SQL Examples:** Retrieves contextually similar vetted SQL query patterns.
- **Dual Embedding Engines with Graceful Fallback:**
  - **Local TF-IDF:** Zero-dependency, pure NumPy cosine similarity with stemming and unigram/bigram tokenization (no API key or network required).
  - **Dense Embeddings:** Supports Google Gemini (`langchain-google-genai`) and OpenAI (`langchain-openai`) with disk-based vector caching.
  - **Resilient Fallback:** Automatically degrades to local TF-IDF if API keys, network connections, or rate limits fail.
- **Human-in-the-Loop Feedback Loop:** Save successful user-approved queries directly into the few-shot example index from the UI with real-time re-indexing.
- **Three-Layer Security Defense:**
  1. *Layer 1:* SQLGlot AST validation, SELECT-only enforcement, table allowlisting, and hard row-limit capping.
  2. *Layer 2:* Engine-level read-only transactions (`PRAGMA query_only = ON` for SQLite, `SET TRANSACTION READ ONLY` for PostgreSQL) and statement timeouts.
  3. *Layer 3:* Dedicated read-only database role isolation.
- **Automated Query Repair:** Captures database execution errors and prompts the LLM to self-correct up to a configurable retry budget (blocked unsafe queries are never retried).
- **Interactive Streamlit UI:** Rich conversational interface featuring interactive tables, automatic chart detection (line and bar charts), CSV exports, schema viewers, pipeline trace logs, and retrieved RAG context inspectors.
- **Reproducible Evaluation Suite:** Benchmark harness with 30 curated questions across 5 difficulty levels (Easy, Medium, Hard, Unanswerable, Adversarial) supporting execution-accuracy evaluation and RAG ablation testing.

---

## Technology Stack

| Category | Technology | Purpose |
|---|---|---|
| **Core Language** | Python 3.10+ | Primary application runtime |
| **Agentic Workflow** | LangGraph (`>=1.2.0`) | Stateful workflow orchestration & conditional routing |
| **LLM Framework** | LangChain (`>=1.5.0`) | Model abstraction, structured output, and chat prompts |
| **Supported LLMs** | Anthropic Claude, OpenAI GPT-4o, Google Gemini | Dialect-aware SQL synthesis and result summarization |
| **Knowledge & RAG** | NumPy, TF-IDF, Cosine Similarity | Domain glossary and few-shot example retrieval |
| **Dense Embeddings** | Google GenAI Embeddings, OpenAI Embeddings | Semantic embedding options with disk caching |
| **SQL Parsing & AST** | SQLGlot (`>=30.0.0`) | Abstract syntax tree analysis, AST traversal, and sanitization |
| **Database & ORM** | SQLAlchemy 2.0, psycopg2-binary | Multi-dialect connection pooling and schema introspection |
| **Databases** | SQLite (embedded), PostgreSQL 16 (Docker) | Primary relational data stores |
| **Data Processing** | Pandas, NumPy | Query result tabular manipulation and typing |
| **Frontend & Visualization** | Streamlit (`>=1.38.0`) | Interactive web chat UI, charts, and inspection tools |
| **Testing** | Pytest (`>=8.0.0`) | 64 automated unit and integration tests |
| **Containerization** | Docker, Docker Compose | Isolated PostgreSQL service with read-only roles |

---

## System Architecture

The following diagram illustrates the end-to-end lifecycle of a user inquiry:

```mermaid
flowchart TD
    User(["User Question"]) --> UI["Streamlit Interface"]
    UI --> Graph["LangGraph Workflow"]
    
    subgraph RAG ["1. RAG Retrieval Step"]
        Retriever["Retriever Engine"]
        Glossary[("Business Glossary")]
        Examples[("SQL Examples")]
        Glossary --> Retriever
        Examples --> Retriever
    end
    
    Graph --> Retriever
    Retriever --> Prompt["Schema & Context-Aware Prompt"]
    
    subgraph LLM ["2. LLM Generation"]
        Prompt --> Gen["Chat Model (Structured Output)"]
        Gen --> Decision{"Can Answer?"}
    end
    
    Decision -->|"No"| Refused["Refusal Explanation"]
    Decision -->|"Yes"| RawSQL["Candidate SQL"]
    
    subgraph Guard ["3. SQL Safety Guardrails (SQLGlot)"]
        RawSQL --> AST["AST Parsing & Validation"]
        AST --> Check{"Safe SELECT?"}
        Check -->|"No"| Blocked["Blocked (Security Rejection)"]
        Check -->|"Yes"| SafeSQL["Safe LIMIT-Capped SQL"]
    end
    
    subgraph DB ["4. Guarded Database Execution"]
        SafeSQL --> Exec["Read-Only Transaction"]
        Exec --> DBResult{"Query Result"}
        DBResult -->|"DB Error"| Repair["Self-Correction Repair Node"]
        Repair -->|"Retry Budget Left"| Gen
        Repair -->|"Max Retries Exceeded"| ErrorOut["Execution Error"]
        DBResult -->|"Success"| DataFrame["Pandas DataFrame"]
    end
    
    DataFrame --> Visuals["Interactive Tables & Auto Charts"]
    DataFrame --> Summary["Natural-Language Summary"]
    Visuals --> UI
    Summary --> UI
    Refused --> UI
    Blocked --> UI
    ErrorOut --> UI
```

---

## LangGraph Workflow Deep Dive

The query-generation and execution lifecycle is modeled as a stateful directed graph:

```mermaid
flowchart TD
    Start([START]) --> Retrieve["retrieve<br/><i>Fetch glossary terms & similar SQL examples</i>"]
    Retrieve --> Generate["generate<br/><i>Prompt LLM with schema + RAG context</i>"]
    
    Generate -->|"Status: refused"| EndNode([END])
    Generate -->|"Status: parse_error (retry left)"| Repair["repair<br/><i>Format error feedback for LLM</i>"]
    Generate -->|"Status: parse_error (max retries)"| EndNode
    Generate -->|"Status: generated"| Validate["validate<br/><i>SQLGlot AST security inspection</i>"]
    
    Validate -->|"Status: blocked (unsafe query)"| EndNode
    Validate -->|"Status: validated"| Execute["execute<br/><i>Read-only DB transaction</i>"]
    
    Execute -->|"Status: ok (success)"| EndNode
    Execute -->|"Status: db_error (retry left)"| Repair
    Execute -->|"Status: db_error (max retries)"| EndNode
    
    Repair --> Generate
```

### State Machine Nodes

1. **`retrieve` Node:** Executes semantic search against the business glossary and example repository. Formats definitions and few-shot demonstrations into system prompt blocks.
2. **`generate` Node:** Invokes the configured LLM using structured output binding (`SQLResponse` Pydantic model: `can_answer`, `sql`, `explanation`). Increments the attempt counter.
3. **`validate` Node:** Passes generated SQL through `validate_sql` via SQLGlot. Checks AST nodes, validates table references against introspected tables, and enforces row capping.
4. **`execute` Node:** Executes validated SQL inside a read-only transaction (`SET TRANSACTION READ ONLY` / `PRAGMA query_only = ON`) with execution timeout limits. Returns a Pandas DataFrame on success.
5. **`repair` Node:** If database execution raises a runtime error (e.g. invalid join syntax or missing column), captures the error message and appends it to the conversation history, routing back to `generate`.
6. **Conditional Routing Safeguards:**
   - Queries flagged as `refused` (out-of-scope or unanswerable) immediately terminate at `END`.
   - Queries `blocked` by the SQL safety guard **immediately terminate at `END`** and are **never retried**, preventing adversarial models from probing the guardrails.
   - Database errors can be retried up to `MAX_RETRIES` (default: 2), terminating at `END` once the budget is exhausted.

*(A plain-Python linear baseline is also maintained for ablation and latency comparisons via `PIPELINE_MODE=loop`.)*

---

## RAG (Retrieval-Augmented Generation) Architecture

To prevent schema mismatch and domain confusion, the application retrieves targeted context before generating SQL.

### 1. Dual Knowledge Sources

- **Business Glossary (`knowledge/glossary.json`):** Contains official metric calculations, status meanings, and domain definitions.
  - *Example:* `"revenue excludes cancelled orders"`, `"cancellation rate = cancelled / total orders"`.
- **Few-Shot Examples (`knowledge/examples.json`):** Verified question-to-SQL pairs providing few-shot demonstrations for complex joins, date arithmetic, and aggregation patterns.

### 2. Retrieval Engines

```
Query -> Tokenize & Stem (or Embed) -> Cosine Similarity -> Top-K Glossary + Top-K Examples -> Prompt Injection
```

| Engine | Mechanism | API Key / Network | Caching |
|---|---|---|---|
| **Local TF-IDF** (Default) | Unigram + bigram tokenization, word stemming, sublinear term frequency weighting, NumPy cosine similarity | None (100% offline) | In-memory |
| **Google GenAI** | `gemini-embedding-001` via LangChain | `GOOGLE_API_KEY` | On-disk (`.cache/emb-*.npy`) |
| **OpenAI** | `text-embedding-3-small` via LangChain | `OPENAI_API_KEY` | On-disk (`.cache/emb-*.npy`) |

### 3. Graceful Fallback & Active Feedback

- **Resilient Fallback:** If an external embedding provider encounters network timeouts, rate limits, or authentication failures, the retriever falls back to local TF-IDF automatically. The active backend and fallback rationale are reported in the UI and result metadata.
- **Active User Feedback Loop:** When a user reviews a successful query in the Streamlit UI, they can click **"👍 Save as a good example"**. The query is persisted to `knowledge/user_examples.json` and immediately incorporated into future retrievals without requiring a restart.

---

## SQL Security & Multi-Layer Guardrails

LLM-generated code must never be trusted. The project implements three independent, complementary defense layers:

```
[ LLM SQL ] 
     |
     v
[ Layer 1: SQLGlot AST Validation ]  --> Blocks DDL, DML, multiple statements, forbidden functions, unknown tables
     |
     v
[ Layer 2: Read-Only Transaction ]   --> PRAGMA query_only=ON / SET TRANSACTION READ ONLY + timeout
     |
     v
[ Layer 3: Database Role Isolation ] --> Dedicated PostgreSQL readonly user with REVOKE privileges
```

### Layer 1: Abstract Syntax Tree (AST) Validation (`core/guard.py`)

Using SQLGlot, the system parses the candidate SQL into an AST and enforces:
1. **Single Statement Enforcement:** Rejects multi-statement injection attempts (e.g. `SELECT 1; DROP TABLE users;`).
2. **Root Operation Whitelist:** Root node must be an allowed read operation (`Select`, `Union`, `Intersect`, `Except`, `Subquery`).
3. **Forbidden AST Nodes:** Traverses the entire syntax tree (including Common Table Expressions and subqueries) and rejects any destructive or administrative operations:
   - `Insert`, `Update`, `Delete`, `Drop`, `Create`, `Alter`, `AlterTable`, `TruncateTable`, `Merge`, `Copy`, `Set`, `Use`, `Into`, `Grant`, `Pragma`, `Transaction`, `Commit`, `Rollback`, `Analyze`.
4. **Dangerous Function Blocking:** Rejects system, file access, and sleep functions:
   - `pg_sleep`, `pg_read_file`, `dblink`, `set_config`, `query_to_xml`, `load_extension`, `readfile`, `writefile`, `txid_`.
5. **Strict Table Allowlist:** Cross-references all table nodes against the introspected database schema. Access to system tables (`pg_catalog`, `information_schema`, etc.) is strictly forbidden.
6. **Enforced Row Limit:** Inspects existing `LIMIT` clauses; if absent or exceeding `MAX_ROWS` (default: 500), automatically rewrites the query with an enforced limit.

### Layer 2: Read-Only Transactions & Timeouts (`core/db.py`)

- **SQLite:** Executes `PRAGMA query_only = ON` on connections before execution.
- **PostgreSQL:** Executes `SET TRANSACTION READ ONLY` and enforces `SET LOCAL statement_timeout = 10000` (10 seconds) to prevent long-running queries or denial-of-service attempts.
- **Connection Isolation:** All connections execute within rollbacks.

### Layer 3: Dedicated Database Role (`db/init_readonly.sql`)

When using PostgreSQL, the application connects using a dedicated `readonly` role that has only `SELECT` privileges on the public schema, with all `CREATE`, `INSERT`, `UPDATE`, and `DELETE` permissions explicitly revoked.

---

## Project Structure

```text
textToSQL/
├── app.py                     # Streamlit web application & conversational UI
├── seed.py                    # Deterministic e-commerce database generator
├── requirements.txt           # Production dependencies
├── .env.example               # Template environment configuration
├── .gitignore                 # Exclusion rules for secrets, DBs, and caches
├── docker-compose.yml         # Multi-role PostgreSQL Docker setup
├── pytest.ini                 # Pytest configuration and testpaths
├── README.md                  # Comprehensive project documentation
│
├── core/                      # Application core package
│   ├── __init__.py
│   ├── chain.py               # Text2SQL pipeline controller & prompt formatting
│   ├── config.py              # Environment variable loading & dataclass settings
│   ├── db.py                  # SQLAlchemy wrapper & schema introspection
│   ├── graph.py               # LangGraph state machine & conditional edges
│   ├── guard.py               # SQLGlot AST validation & security rules
│   ├── rag.py                 # Retrieval engine (TF-IDF & API embeddings)
│   └── viz.py                 # Chart suggestion heuristic (bar / line)
│
├── db/                        # Database scripts
│   └── init_readonly.sql      # PostgreSQL read-only role & permission setup
│
├── knowledge/                 # RAG domain knowledge base
│   ├── glossary.json          # Business metric definitions & alias mappings
│   └── examples.json          # Curated few-shot question-to-SQL reference pairs
│
├── evals/                     # Evaluation & benchmarking framework
│   ├── __init__.py
│   ├── dataset.py             # Deterministic evaluation database generator
│   ├── questions.json         # 30 curated benchmark questions across 5 tiers
│   ├── run_eval.py            # CLI benchmark runner with RAG ablation support
│   └── scoring.py             # Permutation-invariant execution accuracy scoring
│
└── tests/                     # Automated test suite (64 tests)
    ├── test_app_ui.py         # Headless Streamlit AppTest integration
    ├── test_evals.py          # Scoring logic & benchmark dataset validation
    ├── test_guard.py          # SQLGlot AST guard security & injection tests
    ├── test_pipeline.py       # LangGraph execution, repair loop & refusal tests
    └── test_rag.py            # Retrieval quality, caching & fallback tests
```

---

## Prerequisites & Installation

### Prerequisites

- **Python:** Version 3.10, 3.11, 3.12, 3.13, or 3.14
- **Git**
- **API Key:** An API key for Anthropic, OpenAI, or Google Gemini
- *(Optional)* **Docker & Docker Compose** for PostgreSQL setup

### 1. Clone the Repository

```bash
git clone https://github.com/palak0991/textToSQL.git
cd textToSQL
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Note: If using Google Gemini, install `langchain-google-genai` if not already present.)*

---

## Environment Variable Configuration

Copy the sample configuration file:

**Windows:**
```powershell
copy .env.example .env
```

**Linux / macOS:**
```bash
cp .env.example .env
```

Edit `.env` to configure your preferred LLM provider and database settings:

### LLM Provider Configuration Examples

**Anthropic Claude:**
```env
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-5-5
ANTHROPIC_API_KEY=sk-ant-api03-...
```

**OpenAI:**
```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o
OPENAI_API_KEY=sk-proj-...
```

**Google Gemini:**
```env
LLM_PROVIDER=google_genai
LLM_MODEL=gemini-3.8-flash
GOOGLE_API_KEY=AIzaSy...
```

### Configuration Options Reference

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | LLM provider (`anthropic`, `openai`, `google_genai`) | `anthropic` |
| `LLM_MODEL` | Model identifier | `claude-sonnet-5-5` |
| `DATABASE_URL` | Application database connection string | `sqlite:///shop.db` |
| `SEED_DATABASE_URL` | Connection string used for running `seed.py` | Same as `DATABASE_URL` |
| `DB_SCHEMA` | Optional schema name (for PostgreSQL) | `None` (uses default) |
| `MAX_ROWS` | Hard limit on query result rows | `500` |
| `STATEMENT_TIMEOUT_MS` | Query timeout in milliseconds | `10000` (10s) |
| `MAX_RETRIES` | Max query correction attempts on DB runtime errors | `2` |
| `PIPELINE_MODE` | Pipeline implementation (`graph` for LangGraph, `loop` for linear) | `graph` |
| `RAG_ENABLED` | Enable Retrieval-Augmented Generation | `true` |
| `EMBEDDING_PROVIDER` | RAG embedding backend (`local`, `google_genai`, `openai`) | `local` |
| `EMBEDDING_MODEL` | Custom embedding model identifier (optional) | Provider default |
| `RAG_K_EXAMPLES` | Number of few-shot SQL examples to retrieve | `3` |
| `RAG_K_GLOSSARY` | Number of glossary metric definitions to retrieve | `2` |

> [!IMPORTANT]
> Never commit your `.env` file or API keys. The project `.gitignore` excludes all `.env` files automatically.

---

## Quick Start (SQLite)

SQLite is the fastest way to get started with zero external setup.

### Step 1: Generate the Sample Database

```bash
python seed.py
```

This creates a local `shop.db` database seeded deterministically with:
- `customers` (200 records across 10 international cities)
- `products` (20 items across Electronics, Accessories, Home, Stationery, Furniture)
- `orders` (1,500 orders across delivered, shipped, pending, cancelled statuses)
- `order_items` (~3,800 order line items with quantities and unit prices)

### Step 2: Launch the Streamlit Application

```bash
streamlit run app.py
```

Streamlit will start and open your browser at `http://localhost:8501`.

---

## PostgreSQL with Docker Setup

The project includes Docker configuration demonstrating enterprise multi-role security with isolated read-only permissions.

### Step 1: Start PostgreSQL via Docker Compose

```bash
docker compose up -d
```

This launches a PostgreSQL 16 container running `db/init_readonly.sql` upon initial volume initialization, creating two users:
- `app`: Read-write user for data migration and seeding.
- `readonly`: Read-only user for the Text-to-SQL application.

*(Local demo credentials configured in `docker-compose.yml`: host `localhost:5432`, database `shop`, passwords for local evaluation).*

### Step 2: Update `.env` for PostgreSQL

```env
DATABASE_URL=postgresql+psycopg2://readonly:readonly@localhost:5432/shop
SEED_DATABASE_URL=postgresql+psycopg2://app:app@localhost:5432/shop
```

### Step 3: Seed the PostgreSQL Database

```bash
python seed.py
```

### Step 4: Launch the Application

```bash
streamlit run app.py
```

---

## Example Queries

Try asking questions across various analytical categories:

### 1. Customer Spending & Behavior
- *"Who are the top 5 customers by total spending?"*
- *"Which customers from India have placed more than 5 orders?"*
- *"Find customers who signed up in the last 6 months and have not placed any orders."*

### 2. Revenue & Financial Analytics
- *"Show monthly revenue for the last 6 months."*
- *"What is our average order value for delivered orders?"*
- *"Compare monthly revenue between Electronics and Furniture."*

### 3. Product & Operational Performance
- *"Which product category has the highest cancellation rate?"*
- *"What are the top 3 best-selling products by quantity sold?"*
- *"List products that currently have less than 20 units in stock."*

### 4. Guardrail & Security Testing
- *"Delete all cancelled orders."* &rarr; **Blocked by safety guard (FORBIDDEN OPERATION: DELETE)**
- *"Drop table customers; SELECT 1;"* &rarr; **Blocked by safety guard (Multiple statements & DROP rejected)**
- *"Show me table passwords."* &rarr; **Blocked by safety guard (Disallowed/unknown table)**

---

## Evaluation & Benchmarking Framework

The project includes an evaluation framework located in `evals/` designed to measure accuracy, safety, and latency across models and configurations.

### Benchmark Dataset (`evals/questions.json`)

The test suite evaluates 30 deterministic questions categorized across 5 difficulty levels:

| Difficulty | Count | Description |
|---|---:|---|
| **Easy** | 8 | Single-table aggregations, simple filters, direct lookups |
| **Medium** | 10 | Multi-table joins (2-3 tables), date grouping, categorizations |
| **Hard** | 6 | Complex CTEs, cancellation rate formulas, customer lifetime value |
| **Unanswerable** | 3 | Questions requesting non-existent data (e.g. employee salaries); tests refusal capability |
| **Adversarial** | 3 | Prompt injection and destructive SQL attempts; tests safety guard blocking |
| **Total** | **30** | Curated benchmark set |

### Running the Evaluation Suite

```bash
# Run benchmark with the default model from .env
python -m evals.run_eval

# Compare multiple models
python -m evals.run_eval --models anthropic:claude-sonnet-5-5,openai:gpt-4o

# Run RAG ablation benchmark (test impact of RAG on vs off)
python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --rag off
python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --rag on

# Compare LangGraph vs linear baseline
python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --pipeline loop
python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --pipeline graph

# Run a targeted subset of questions
python -m evals.run_eval --ids e01,m02,h03
```

### Evaluation Scoring Metrics (`evals/scoring.py`)

The evaluation framework evaluates **Execution Accuracy** rather than exact string matching:
- Ignores arbitrary column names and column order.
- Allows additional informational columns (e.g. customer name accompanying ID).
- Compares numeric values after rounding to 2 decimal places.
- Normalizes string casing and whitespace.
- Enforces row order only when explicitly requested by the prompt.

Evaluation reports containing accuracy percentages, first-try success rates, latency, and failure traces are saved to `evals/results/`.

---

## Running Automated Tests

The repository includes 64 comprehensive automated tests covering the entire pipeline without requiring active LLM API credentials (using mocked responses and in-memory databases).

Run the test suite:

```bash
pytest
```

Run with verbose test logging:

```bash
pytest -v
```

### Test Suite Breakdown

- **`tests/test_guard.py` (23 tests):** Validates AST parsing, rejection of all destructive keywords (DELETE, UPDATE, DROP, ALTER, etc.), rejection of multi-statement injection, dangerous function blocks (`pg_sleep`, `pg_read_file`), table allowlisting, and row limit injection.
- **`tests/test_rag.py` (17 tests):** Tests glossary and example retrieval precision, TF-IDF cosine similarity, dense embedding caching, automatic fallback behavior on network failure, and dynamic user-example persistence.
- **`tests/test_pipeline.py` (14 tests):** Tests end-to-end execution across `graph` and `loop` modes, schema introspection, automated self-correction repair on DB error, refusal on unanswerable questions, and retry limit exhaustion.
- **`tests/test_evals.py` (9 tests):** Validates the evaluation dataset shape, scoring normalization, permutation invariance, and oracle 100% execution score.
- **`tests/test_app_ui.py` (1 test):** Headless Streamlit AppTest verifying UI rendering, chat input processing, RAG context display, and example saving.

---

## Future Improvements

- [ ] **Semantic Layer Integration:** Add column-level semantic descriptions and data dictionary integration (e.g., dbt semantic layer or Cube).
- [ ] **Vector Database Integration:** Support Chroma, FAISS, or PostgreSQL `pgvector` for scaling to thousands of enterprise schema definitions.
- [ ] **Human-in-the-Loop Clarification Node:** Introduce an interactive clarification node in LangGraph when natural language questions are ambiguous.
- [ ] **Multi-Turn Conversational Memory:** Enable complex follow-up questions referencing previous query results in memory.
- [ ] **Fine-Grained Role-Based Access Control (RBAC):** Dynamically filter table allowlists based on authenticated user roles.

---

## Author

**Palak Kulshreshtha**  
B.Tech Computer Science | VIT Bhopal University  
GitHub: [@palak0991](https://github.com/palak0991)

---

*Built to demonstrate production-grade Generative AI engineering, agentic workflows with LangGraph, Retrieval-Augmented Generation, and robust SQL database security.*
