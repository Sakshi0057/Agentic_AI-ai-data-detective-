# AI Data Detective — Step-by-Step Build & Workflow Guide

This guide explains **every layer** of the project in the exact order it was built, so you can understand both the architecture and how each file works during an investigation (and explain it clearly in interviews or project reviews).

---

## Step 1: Project Setup, Dependencies & LLM Factory (`config/llm.py`)

**What we built:**
- `requirements.txt` — pins `streamlit`, `langgraph`, `langchain`, `langchain-google-genai`, `langchain-groq`, `pandas`, `plotly`, `scikit-learn`, `pypdf`, `pytest`.
- `.streamlit/config.toml` — configures dark theme and Streamlit server settings.
- `.env.example` & `.gitignore` — ensures API keys (`.env`, `secrets.toml`) are never committed to GitHub.
- `config/llm.py` — resolves your chosen reasoning provider (`gemini`, `groq`, or `demo`) from function arguments, environment variables (`.env`), or Streamlit Cloud Secrets (`st.secrets`).

**Why it matters:**
Keeping LLM initialization in one factory lets every agent seamlessly work with **Google Gemini**, **Groq**, or **Demo Mode** (no API key required) without changing any agent code.

---

## Step 2: Synthetic Planted-Cause Data & Company Docs (`data/`, `documents/`)

**What we built:**
- `data/generate_sample_data.py` generates:
  1. **Primary Scenario (`business_sales.csv`, `customers.csv`, `marketing_campaigns.csv`, `business_data.db`)**:
     - Six months of data (`2026-01` to `2026-06`).
     - In **June 2026**, total revenue drops **~25%**.
     - **Planted Root Cause:** `Category A` in the `Online` channel drops ~50% after a pricing & shipping promo change.
     - **Planted Distractors (Weak Hypotheses):** `West` region only dips slightly, customer churn moves negligibly (`~3.0% → ~3.2%`), and ad spend/traffic stay flat.
  2. **Secondary Scenario (`scenario_east_churn.csv`)**:
     - In **August 2026**, revenue drops sharply due to an **East region** billing outage and churn spike.
- `documents/` contains Markdown company reports (`june_business_report.md`, `marketing_q2_notes.md`, `pricing_and_incident_policy.md`) explaining *why* those drops happened (pricing hikes, promo removal, checkout abandonment, billing outage).

**Why it matters:**
Using datasets with **known planted causes** lets us objectively verify whether our agents find the real cause and reject distractors instead of guessing.

---

## Step 3: Analytical, SQL, File & Chart Tools (`tools/`)

**What we built:**
1. **`tools/file_tool.py`**: Reads CSV, Excel, JSON, TXT, Markdown, and PDF files (both from disk and Streamlit uploads).
2. **`tools/data_analysis.py`**:
   - `detect_columns()`: Infers the time column (`month`), target KPI (`revenue`, `churn_rate_pct`, etc.), and categorical breakdown dimensions.
   - `profile_dataframe()`: Checks row counts, data types, missing values, duplicates, and value ranges.
   - `resolve_target_and_baseline_periods()`: Maps natural language like *"June"* to `2026-06` and pairs it with baseline `2026-05`.
   - `compute_kpi_change()`: Computes delta, `% change`, prior mean, and `z-score`.
   - `breakdown_by_dimension()` & `breakdown_two_dimensions()`: Computes each segment's **contribution to total delta (%)** so agents don't confuse a small 7% regional dip with the 50% Category A Online crash.
3. **`tools/sql_tool.py`**:
   - Executes SQL against SQLite or uploaded DataFrames.
   - **Security Guardrail:** `validate_readonly_sql()` blocks `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `PRAGMA`, and multi-statement `;` injections—only single `SELECT` / `WITH` queries run.
4. **`tools/chart_tool.py`**:
   - Generates interactive Plotly figures: KPI monthly trend, segment comparison bars, `Category × Channel` impact deltas, marketing conversion lines, and customer churn lines.

---

## Step 4: RAG Knowledge Layer (`rag/`)

**What we built:**
1. **`rag/ingest.py`**: Splits `.md`, `.txt`, and `.pdf` documents along section/paragraph boundaries into overlapping `Document` chunks with `source` and `chunk_id` metadata.
2. **`rag/vector_store.py`**: `LocalVectorStore` builds a TF-IDF vector index using `scikit-learn` and ranks chunks via cosine similarity. *(Chosen intentionally so there are zero C++ build failures on Python 3.14 or Streamlit Community Cloud.)*
3. **`rag/retriever.py`**: Queries the vector store using the user question + top quantitative anomalies, deduplicates results, and returns cited excerpts.

**Design Principle:**
RAG explains *business context* (e.g., *"June 1 price increase + free shipping removed"*), while **never overriding** numerical facts computed from Pandas/SQL.

---

## Step 5: LangGraph State & Multi-Agent Pipeline (`graph/`, `agents/`)

```text
START ─► supervisor_plan ─┬─► sales_agent ─────┐
                          ├─► customer_agent ──┼─► supervisor_router ─► root_cause_agent ─► report_agent ─► END
                          └─► marketing_agent ─┘
```

1. **`graph/state.py`**: Defines `InvestigationState` (a JSON-serializable `TypedDict` holding question, periods, `kpi_summary`, `hypotheses`, `evidence`, `contradicting_evidence`, `rag_context`, `confidence_scores`, `final_report`, and `trace_log`) plus `RUNTIME_REGISTRY` for DataFrames and LLMs.
2. **`agents/supervisor_agent.py`**:
   - `supervisor_plan_node`: Profiles datasets, quantifies the overall KPI shift, generates 3–4 testable hypotheses (`H1..H4`), and builds the task queue.
   - `supervisor_router_node`: Iteratively routes remaining tasks to specialist agents and hands off to `root_cause_agent` once collected.
3. **`agents/sales_agent.py`**: Runs dimensional & cross-dimensional Pandas breakdowns plus a parameterized read-only SQL verification query. Separates high-impact drivers (`evidence`) from weak explanations (`contradicting_evidence`).
4. **`agents/customer_agent.py`**: Evaluates active customer count and churn rate deltas across regions/segments.
5. **`agents/marketing_agent.py`**: Checks ad spend, website traffic, and category/channel conversion rates.
6. **`agents/root_cause_agent.py`**:
   - Retrieves RAG documents matching the top quantitative anomalies.
   - Scores every hypothesis (`0.0` to `1.0`) and labels overall confidence (`High` / `Medium` / `Low`).
   - **Hallucination Guardrail:** If KPI movement is negligible (`< 2%`) or time/segment data is missing, sets `insufficient_evidence = True` and refuses to invent a cause.
7. **`agents/report_agent.py`**: Compiles the structured Markdown report (Finding, Supporting Evidence, Ruled-Out Evidence, RAG Citations, Confidence, Caveats, Recommendations).
8. **`graph/workflow.py`**: Compiles the `StateGraph` with LangGraph's `MemorySaver` checkpointer and provides `run_investigation()` and stateful `answer_followup()`.

---

## Step 6: Streamlit UI (`app.py`) & Evaluation (`tests/`, `evals/`)

- **`app.py`**: Interactive dashboard with LLM provider selector, built-in demo scenarios, custom CSV/Excel/PDF uploads, read-only SQL previewer, 5 result tabs (Report, Visual Evidence, Hypotheses & RAG, Agent Trace & Profile, Follow-Up Q&A), and Markdown download.
- **`tests/test_pipeline.py` & `evals/evaluate.py`**: Automated `pytest` and evaluation harness verifying SQL safety, RAG citations, both planted root causes, follow-up Q&A, and the insufficient-evidence guardrail.

---

## Step 7: Deploying to Streamlit Community Cloud

1. Create a free GitHub repository and push this folder (`git init`, `git add .`, `git commit`, `git push`).
2. Visit [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick your repo & branch, and set Main file path to `app.py`.
3. Under **Advanced settings → Secrets**, optionally paste:
   ```toml
   LLM_PROVIDER = "gemini"
   GOOGLE_API_KEY = "your-gemini-api-key"
   ```
   *(If you leave Secrets empty, the deployed app still works immediately in Demo Mode!)*
4. Click **Deploy**!

