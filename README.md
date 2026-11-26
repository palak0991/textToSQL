# Text-to-SQL | AI-Powered Database Assistant

**Ask questions in plain English. Get SQL queries, execute them safely, and understand your data — without writing SQL manually.**

Text-to-SQL is an AI-powered database assistant that converts natural-language questions into SQL queries using Large Language Models (LLMs). It uses schema-aware prompting, Retrieval-Augmented Generation (RAG), and a LangGraph-based workflow to generate, validate, execute, and repair SQL queries.

The application also provides interactive data tables, visualizations, and natural-language summaries through a Streamlit interface.
--
**## Main architecture diagram**
<img width="1938" height="2840" alt="mermaid-diagram" src="https://github.com/user-attachments/assets/b5131f4d-fb5b-4ca4-9f37-c0869aee68d5" />

**2. LangGraph workflow diagram**
<img width="1742" height="2214" alt="mermaid-diagram (2)" src="https://github.com/user-attachments/assets/4ad0858f-6d23-40b0-b24a-e713b1b0ec77" />


## Overview

Traditional database querying requires users to understand SQL syntax, database schemas, and table relationships.

This project simplifies database interaction by allowing users to ask questions such as:

- Which are the top 5 customers by total spending?
- What is the monthly revenue for the last 6 months?
- Which product category has the highest cancellation rate?
- How many customers signed up from each country?

The system understands the database schema, generates an appropriate SQL query, validates it against security rules, executes it in a read-only environment, and presents the results in an understandable format.

## Key Features

### 1. Natural Language to SQL
- Converts plain-English questions into executable SQL queries.
- Uses LLMs through LangChain.
- Supports structured model output containing SQL, explanations, and answerability status.
- Uses database schema information to minimize incorrect table and column references.

### 2. LangGraph-Based Query Pipeline
Implements a stateful workflow using LangGraph with five nodes:

- **Retrieve:** Fetches relevant business definitions and SQL examples.
- **Generate:** Generates SQL using the LLM.
- **Validate:** Checks SQL against security constraints.
- **Execute:** Runs validated queries against the database.
- **Repair:** Uses database errors to request corrected SQL.

The workflow supports conditional routing, retry limits, and execution tracing.

### 3. Retrieval-Augmented Generation (RAG)
Improves SQL generation by retrieving relevant context before querying the LLM.

Two knowledge sources are used:

- **Business Glossary:** Contains business-specific definitions and metric rules.
- **SQL Examples:** Contains similar natural-language questions and their corresponding SQL queries.

Supported embedding approaches:

| Backend | Description |
|---|---|
| Local TF-IDF | Lightweight retrieval using NumPy; no API key required |
| Google Gemini | Dense embeddings through LangChain |
| OpenAI | Dense embeddings through LangChain |

The system also supports:
- Cosine similarity-based retrieval.
- Embedding caching.
- Automatic fallback to local TF-IDF.
- User-approved example storage and re-indexing.

### 4. SQL Security and Guardrails

LLM-generated SQL is treated as untrusted input.

The project implements three independent safety layers:

| Layer | Implementation |
|---|---|
| SQL Validation | SQLGlot AST parsing, SELECT-only enforcement, statement validation, table allowlisting, and row limits |
| Read-Only Execution | Read-only transactions, query timeouts, and result row limits |
| Database Permissions | Dedicated read-only PostgreSQL database role |

Additional protections include:
- Blocking INSERT, UPDATE, DELETE, DROP, and other destructive operations.
- Rejecting multiple SQL statements.
- Blocking dangerous database functions.
- Restricting access to introspected database tables.
- Preventing retries of SQL queries rejected by the safety guard.

### 5. Automatic Query Repair
When a generated query fails during database execution, the system:

1. Captures the database error.
2. Sends the error back to the LLM.
3. Requests a corrected SQL query.
4. Validates the corrected query again.
5. Executes it if it passes validation.

Retries are configurable through environment variables.

### 6. Interactive Data Analysis
The Streamlit interface provides:

- Conversational database querying.
- Generated SQL inspection.
- Interactive result tables.
- Automatic bar and line chart suggestions.
- CSV result downloads.
- Natural-language summaries.
- Database schema inspection.
- Query execution traces.
- Retrieved RAG context inspection.
- Saving successful SQL examples for future retrieval.

### 7. Evaluation and Testing
Includes a benchmark containing 30 questions across five categories:

| Category | Questions |
|---|---:|
| Easy | 8 |
| Medium | 10 |
| Hard | 6 |
| Unanswerable | 3 |
| Adversarial | 3 |
| **Total** | **30** |

The evaluation framework supports:
- Execution accuracy.
- First-try accuracy.
- Valid SQL rate.
- Safety and refusal behaviour.
- Average attempts.
- Query latency.
- Model and pipeline comparisons.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| LLM Integration | LangChain |
| AI Workflow Orchestration | LangGraph |
| Retrieval-Augmented Generation | RAG, TF-IDF, NumPy |
| SQL Parsing and Validation | SQLGlot |
| Database Connectivity | SQLAlchemy |
| Databases | SQLite, PostgreSQL |
| Data Processing | Pandas, NumPy |
| Frontend | Streamlit |
| Data Visualization | Streamlit Charts |
| Configuration | Python Dotenv |
| Testing | Pytest |
| Containerization | Docker, Docker Compose |
| Structured Output | Pydantic |

---

## System Architecture

```mermaid
flowchart TD
    A["User asks a question"] --> B["Streamlit Interface"]
    B --> C["LangGraph Workflow"]

    C --> D["RAG Retrieval"]
    D --> E["Business Glossary"]
    D --> F["Similar SQL Examples"]

    E --> G["Schema-Aware Prompt"]
    F --> G

    G --> H["LLM SQL Generation"]
    H --> I["SQLGlot Validation"]

    I -->|Blocked| J["Reject Query"]
    I -->|Validated| K["Read-Only Execution"]

    K -->|Database Error| L["Repair using LLM"]
    L --> H

    K -->|Success| M["Pandas DataFrame"]
    M --> N["Tables and Charts"]
    M --> O["Natural Language Summary"]

    N --> P["Results in Streamlit"]
    O --> P
```

## LangGraph Workflow

The core query-processing workflow is implemented as a LangGraph state machine.

```mermaid
flowchart TD
    A([START]) --> B[Retrieve Context]
    B --> C[Generate SQL]

    C -->|Cannot Answer| Z([END])
    C -->|Generated| D[Validate SQL]

    D -->|Unsafe Query| Z
    D -->|Valid Query| E[Execute SQL]

    E -->|Success| Z
    E -->|Database Error| F[Repair Query]

    F -->|Retry Available| C
    F -->|Retry Limit Reached| Z
```

The workflow maintains state containing the user question, conversation history, retrieved context, generated SQL, execution status, errors, and execution trace.

A plain-Python implementation of the same pipeline is also available for comparison through `PIPELINE_MODE=loop`.

---

## Getting Started

### Prerequisites

Make sure you have:

- Python 3.10 or later.
- pip.
- An API key for a supported LLM provider.
- Git.

Docker is optional and required only for the PostgreSQL setup.

### 1. Clone the Repository

```bash
git clone https://github.com/palak0991/textToSQL.git

cd textToSQL
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv

.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file using the provided example:

```bash
copy .env.example .env
```

On Linux/macOS:

```bash
cp .env.example .env
```

Configure your preferred LLM provider.

**Anthropic:**

```env
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-5-5
ANTHROPIC_API_KEY=your_api_key
```

**OpenAI:**

```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o
OPENAI_API_KEY=your_api_key
```

**Google Gemini:**

```env
LLM_PROVIDER=google_genai
LLM_MODEL=gemini-3.8-flash
GOOGLE_API_KEY=your_api_key
```

Install the corresponding provider integration package if it is not already installed. For Gemini, install `langchain-google-genai` separately.

Never commit your `.env` file or API keys.

---

## Running the Application

### Option 1: SQLite (Quick Start)

SQLite is the simplest way to run the project locally.

**Step 1: Configure the database**

In `.env`:

```env
DATABASE_URL=sqlite:///shop.db
```

**Step 2: Generate demo data**

```bash
python seed.py
```

This creates a sample e-commerce database containing:

- Customers
- Products
- Orders
- Order Items

The seed script generates deterministic sample data using a fixed random seed.

**Step 3: Launch the application**

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

### Option 2: PostgreSQL with Docker

The project also supports PostgreSQL with a dedicated read-only database role.

**Step 1: Start PostgreSQL**

```bash
docker compose up -d
```

**Step 2: Configure database connections**

In `.env`:

```env
DATABASE_URL=postgresql+psycopg2://readonly:readonly@localhost:5432/shop

SEED_DATABASE_URL=postgresql+psycopg2://app:app@localhost:5432/shop
```

**Step 3: Seed the database**

```bash
python seed.py
```

**Step 4: Launch the application**

```bash
streamlit run app.py
```

Note: The Docker configuration creates the read-only role when the PostgreSQL data volume is initialized for the first time. These credentials are for local demonstration only, not production deployment.

---

## Configuration Reference

The application can be configured through environment variables.

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | LLM provider | `anthropic` |
| `LLM_MODEL` | Model name | `claude-sonnet-5-5` |
| `DATABASE_URL` | Application database URL | `sqlite:///shop.db` |
| `SEED_DATABASE_URL` | Database URL used for seeding | Same as database URL |
| `MAX_ROWS` | Maximum query result rows | `500` |
| `STATEMENT_TIMEOUT_MS` | Query timeout | `10000` |
| `MAX_RETRIES` | Maximum repair retries | `2` |
| `PIPELINE_MODE` | Workflow implementation | `graph` |
| `RAG_ENABLED` | Enable RAG | `true` |
| `EMBEDDING_PROVIDER` | Embedding backend | `local` |
| `EMBEDDING_MODEL` | Optional embedding model | Provider default |
| `RAG_K_EXAMPLES` | Number of retrieved examples | `3` |
| `RAG_K_GLOSSARY` | Number of retrieved definitions | `2` |

---

## Example Usage

Once the application is running, try asking:

**Customer Analysis**
```text
Who are the top 5 customers by total spending?
```

**Revenue Analysis**
```text
Show monthly revenue for the last 6 months.
```

**Product Analysis**
```text
Which product category has the highest cancellation rate?
```

**Geographical Analysis**
```text
How many customers signed up from each country?
```

The application generates SQL, validates it, executes the query, and displays the results.

---

## Evaluation

The project includes a reproducible evaluation framework under the `evals/` directory.

### Run an Evaluation

```bash
python -m evals.run_eval --models anthropic:claude-sonnet-5-5
```

### Compare Different Models

```bash
python -m evals.run_eval --models anthropic:claude-sonnet-5-5,openai:gpt-4o
```

### Compare RAG On and Off

```bash
python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --rag off

python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --rag on
```

### Compare Pipeline Implementations

```bash
python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --pipeline loop
```

### Run a Subset of Questions

```bash
python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --ids e01,m02,h03
```

Evaluation reports are generated under:

```text
evals/results/
```

They include summary metrics, per-question results, and failure analysis.

---

## Running Tests

Run the automated test suite:

```bash
pytest
```

The tests cover:

- SQL security validation.
- RAG retrieval and fallback behaviour.
- Embedding caching.
- User-approved example storage.
- Query generation and repair.
- LangGraph workflow execution.
- Evaluation scoring.
- Streamlit UI behaviour.

The tests use a fake LLM where appropriate, allowing many tests to run without API credentials.

---

## Project Structure

```text
textToSQL/
│
├── app.py
├── seed.py
├── requirements.txt
├── .env.example
├── .gitignore
├── docker-compose.yml
├── pytest.ini
├── README.md
│
├── core/
│   ├── chain.py
│   ├── config.py
│   ├── db.py
│   ├── graph.py
│   ├── guard.py
│   ├── rag.py
│   └── viz.py
│
├── db/
│   └── init_readonly.sql
│
├── knowledge/
│   ├── examples.json
│   └── glossary.json
│
├── evals/
│   ├── dataset.py
│   ├── questions.json
│   ├── run_eval.py
│   └── scoring.py
│
└── tests/
    ├── test_app_ui.py
    ├── test_evals.py
    ├── test_guard.py
    ├── test_pipeline.py
    └── test_rag.py
```

---

## Future Improvements

Potential enhancements for future versions:

- Implement a semantic layer for richer business and column-level descriptions.
- Introduce schema-aware retrieval for larger databases.
- Add hybrid retrieval and reranking.
- Implement clarification workflows for ambiguous questions.
- Introduce human approval before query execution.
- Add user authentication and role-based table permissions.
- Implement query logging and monitoring.
- Expand the evaluation benchmark using real-world database questions.

---

## Author

**Palak Kulshreshtha**

B.Tech Computer Science | VIT Bhopal University

- GitHub: https://github.com/palak0991

---

*Built to explore the intersection of Generative AI, database systems, retrieval-augmented generation, and secure automated data analysis.*
