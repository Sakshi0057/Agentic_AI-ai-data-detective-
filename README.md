# AI Data Detective — Autonomous Business Root-Cause Analysis Agent

An Agentic AI system built with **LangGraph**, **LangChain**, **Pandas**, **Read-Only SQLite**, **RAG**, **Plotly**, and **Streamlit** that autonomously investigates business KPI changes (e.g. *"Why did our sales decrease by 25% in June?"*), tests competing hypotheses with data tools, rules out weak explanations, retrieves contextual company documents, and produces an evidence-based root-cause report.

---

## Architecture & Workflow

```text
User Question + Data (CSV/Excel/JSON/SQLite) + Company Docs (MD/TXT/PDF)
   │
   ▼
[Supervisor Plan] ──► Profiles data, detects KPI & periods, generates hypotheses
   │
   ▼
[Specialist Agents]
   ├── Sales / Data Agent ──► Dimensional + cross-segment Pandas & SQL checks
   ├── Customer Agent     ──► Active customers, churn rate, repeat purchase
   └── Marketing Agent    ──► Ad spend, traffic, leads & checkout conversion
   │
   ▼
[Root Cause Agent] ──► Retrieves RAG docs, scores hypotheses, rejects weak ones
   │
   ▼
[Report Agent] ──► Executive Markdown report, citations, confidence & caveats
```

---

## Quick Start (Local)

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic planted-cause datasets & SQLite DB
python data/generate_sample_data.py

# 4. (Optional) Configure API keys in .env
copy .env.example .env

# 5. Run automated tests
pytest -v

# 6. Launch Streamlit app
streamlit run app.py
```

> **No API Key? No Problem!** The app includes a built-in **Demo Mode** that runs the full LangGraph pipeline, Pandas/SQL evidence calculations, RAG retrieval, hypothesis scoring, and interactive Plotly charts without any external API key. Add a `GOOGLE_API_KEY` (Gemini) or `GROQ_API_KEY` (Groq) to enable LLM-powered hypothesis generation and narrative synthesis.

---

## Deploy on Streamlit Community Cloud

1. Push this repository to **GitHub** (ensure `.env` is ignored via `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path: `app.py`.
4. (Optional) Under **Advanced settings → Secrets**, add your API keys:
   ```toml
   LLM_PROVIDER = "gemini"
   GOOGLE_API_KEY = "your-key-here"
   ```
5. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and host your live dashboard.

