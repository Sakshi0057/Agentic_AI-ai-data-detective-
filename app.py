"""AI Data Detective — Interactive & Explainable Streamlit Dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from data.generate_sample_data import (
    generate_churn_scenario_dataset,
    generate_primary_dataset,
    save_all,
)
from graph.workflow import answer_followup, stream_investigation
from rag.retriever import build_knowledge_base
from tools.chart_tool import (
    build_cross_impact_chart,
    build_customer_churn_chart,
    build_dimension_delta_chart,
    build_kpi_trend_chart,
    build_marketing_conversion_chart,
)
from tools.data_analysis import detect_columns
from tools.file_tool import load_tabular_bytes
from tools.sql_tool import execute_sql_on_dataframes

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DOCS_DIR = ROOT_DIR / "documents"

st.set_page_config(
    page_title="AI Data Detective — Autonomous Root-Cause Agent",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NODE_GUIDE: dict[str, dict[str, str]] = {
    "1. Supervisor (Plan)": {
        "role": "Understands your question, profiles the data, measures the exact KPI change, and writes candidate hypotheses.",
        "tools": "Pandas Data Profiler, Period Detector, KPI Delta Calculator",
        "output": "Creates the shared investigation plan + queues specialist agents.",
    },
    "2. Sales / Data Agent": {
        "role": "Slices the primary KPI across Product Category, Region, Channel, and Category × Channel combinations.",
        "tools": "Pandas Segment Breakdown, Cross-Dimension Matrix, Read-Only SQL Verification",
        "output": "Separates major drivers (Supporting Evidence) from minor dips (Ruled Out).",
    },
    "3. Customer Agent": {
        "role": "Tests whether active customer losses or rising churn explain the KPI change.",
        "tools": "Customer Retention & Regional Churn Analyzer",
        "output": "Confirms churn spikes (e.g., East outage) or rules out churn when flat.",
    },
    "4. Marketing Agent": {
        "role": "Separates top-of-funnel volume (ad spend & traffic) from bottom-of-funnel checkout conversion.",
        "tools": "Marketing Funnel & Conversion Rate Analyzer",
        "output": "Detects whether demand dried up or checkout conversion collapsed.",
    },
    "5. Root Cause Agent (+ RAG)": {
        "role": "Retrieves matching company documents via RAG, scores every hypothesis, and rejects weak claims.",
        "tools": "TF-IDF Vector Store Retriever, Hypothesis Scorer, Anti-Hallucination Guardrail",
        "output": "Selects the best-supported root cause with confidence score (or flags Insufficient Evidence).",
    },
    "6. Report Agent": {
        "role": "Assembles a transparent executive report linking every claim to numbers and document citations.",
        "tools": "Structured Markdown Report Builder",
        "output": "Produces the downloadable executive report, caveats, and recommended actions.",
    },
}

NODE_DISPLAY_LABELS = {
    "supervisor_plan": "🧭 Supervisor (Plan & Profile)",
    "sales_agent": "📊 Sales / Data Agent",
    "supervisor_router": "🔀 Supervisor Router",
    "customer_agent": "👥 Customer Agent",
    "marketing_agent": "📣 Marketing Agent",
    "root_cause_agent": "🧠 Root Cause Agent (+ RAG)",
    "report_agent": "📄 Report Agent",
}


def _ensure_sample_data() -> None:
    if not (DATA_DIR / "business_sales.csv").exists():
        save_all()


@st.cache_resource(show_spinner=False)
def _load_default_rag():
    return build_knowledge_base(docs_dir=DOCS_DIR)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .step-pill {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            background: rgba(59, 130, 246, 0.14);
            border: 1px solid rgba(59, 130, 246, 0.4);
            font-size: 0.85rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
        .hyp-card {
            padding: 0.9rem 1rem;
            border-radius: 0.75rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(30, 41, 59, 0.55);
            margin-bottom: 0.75rem;
        }
        .takeaway-box {
            padding: 0.75rem 1rem;
            border-left: 4px solid #38BDF8;
            background: rgba(56, 189, 248, 0.08);
            border-radius: 0 0.5rem 0.5rem 0;
            margin: 0.5rem 0 1rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> dict[str, Any]:
    st.sidebar.title("🕵️ AI Data Detective")
    st.sidebar.caption("Autonomous Multi-Agent Root-Cause Investigation")

    st.sidebar.subheader("1. Choose Brain / LLM Mode")
    provider_label = st.sidebar.selectbox(
        "Reasoning Mode",
        options=[
            "Demo Mode (No API Key Required)",
            "Google Gemini",
            "Groq",
        ],
        index=0,
        help="Demo Mode runs real Pandas, SQL, RAG, and statistical scoring locally with zero cost. Pick Gemini or Groq to add LLM reasoning.",
    )

    provider = "demo"
    api_key = ""
    model_name = ""
    if provider_label == "Google Gemini":
        provider = "gemini"
        model_name = st.sidebar.text_input("Gemini Model", value="gemini-2.5-flash")
        api_key = st.sidebar.text_input("Google API Key", type="password", placeholder="AIza... (or set in .env)")
    elif provider_label == "Groq":
        provider = "groq"
        model_name = st.sidebar.text_input("Groq Model", value="llama-3.3-70b-versatile")
        api_key = st.sidebar.text_input("Groq API Key", type="password", placeholder="gsk_... (or set in .env)")

    st.sidebar.divider()
    st.sidebar.subheader("2. Pick Data & Docs")
    scenario = st.sidebar.radio(
        "Dataset Scenario",
        options=[
            "Demo 1: June Sales Drop (-25%)",
            "Demo 2: August East Churn Spike",
            "Upload Custom Files",
        ],
        help="Try the built-in scenarios with planted root causes, or upload your own CSV/Excel/PDF files.",
    )

    uploaded_tables: dict[str, pd.DataFrame] = {}
    uploaded_docs: list[tuple[str, bytes]] = []
    primary_table = "sales"

    if scenario == "Demo 1: June Sales Drop (-25%)":
        tables = generate_primary_dataset(seed=42)
        preset_questions = [
            "Why did our sales decrease by 25% in June?",
            "Which product category and channel caused the June revenue drop?",
            "Did customer churn or marketing traffic cause the June drop?",
        ]
    elif scenario == "Demo 2: August East Churn Spike":
        tables = {"sales": generate_churn_scenario_dataset(seed=99)}
        preset_questions = [
            "Why did revenue drop in August?",
            "Which region caused the August revenue decline?",
        ]
    else:
        tab_files = st.sidebar.file_uploader(
            "Upload Tabular Data (CSV / Excel / JSON)",
            type=["csv", "xlsx", "xls", "json"],
            accept_multiple_files=True,
        )
        doc_files = st.sidebar.file_uploader(
            "Upload Company Docs for RAG (MD / TXT / PDF)",
            type=["md", "txt", "pdf"],
            accept_multiple_files=True,
        )
        for uf in tab_files or []:
            stem = Path(uf.name).stem.lower().replace(" ", "_")
            uploaded_tables[stem] = load_tabular_bytes(uf.name, uf.getvalue())
        for df_doc in doc_files or []:
            uploaded_docs.append((df_doc.name, df_doc.getvalue()))

        tables = uploaded_tables
        if tables:
            primary_table = st.sidebar.selectbox("Primary KPI Table", options=list(tables.keys()))
        preset_questions = ["Why did our primary KPI change in the latest period?"]

    st.sidebar.divider()
    with st.sidebar.expander("ℹ️ Quick Glossary", expanded=False):
        st.markdown(
            "- **LangGraph**: Controls agent order, shared state, and routing.\n"
            "- **RAG**: Searches your business docs (`.md`/`.pdf`) for context like pricing changes.\n"
            "- **Contribution %**: How much of the total drop a segment caused.\n"
            "- **Ruled Out**: Hypotheses tested and shown *not* to explain the drop."
        )

    return {
        "provider": provider,
        "api_key": api_key,
        "model_name": model_name,
        "scenario": scenario,
        "tables": tables,
        "primary_table": primary_table,
        "uploaded_docs": uploaded_docs,
        "preset_questions": preset_questions,
    }


def _render_how_it_works() -> None:
    with st.expander("🧭 How the Multi-Agent Workflow Works (Click any step to inspect)", expanded=False):
        st.markdown(
            "".join(f'<span class="step-pill">{step}</span>' for step in NODE_GUIDE.keys()),
            unsafe_allow_html=True,
        )
        selected_step = st.radio(
            "Inspect an agent step:",
            options=list(NODE_GUIDE.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )
        info = NODE_GUIDE[selected_step]
        c1, c2, c3 = st.columns(3)
        c1.info(f"**What it does**\n\n{info['role']}")
        c2.success(f"**Tools used**\n\n{info['tools']}")
        c3.warning(f"**Output written to state**\n\n{info['output']}")


def _describe_live_node(node_name: str, update: dict[str, Any]) -> str:
    if node_name == "supervisor_plan":
        kpi = update.get("kpi_summary", {})
        hyps = update.get("hypotheses", [])
        if kpi:
            return (
                f"Detected `{kpi.get('kpi')}` change of **{kpi.get('pct_change', 0):+.2f}%** "
                f"(`{update.get('baseline_period')}` → `{update.get('target_period')}`). "
                f"Generated **{len(hyps)} hypotheses** and queued specialist agents."
            )
        return "Profiled dataset schema and checked time periods."
    if node_name == "sales_agent":
        ev_n = len(update.get("evidence", []))
        con_n = len(update.get("contradicting_evidence", []))
        return f"Completed dimensional & cross-segment Pandas + SQL checks ({ev_n} supporting / {con_n} ruled-out signals so far)."
    if node_name == "customer_agent":
        cust = update.get("agent_results", {}).get("customer_agent", {})
        churn_info = cust.get("churn_rate_pct", {})
        if churn_info:
            return f"Checked customer retention: churn moved `{churn_info.get('delta_pp', 0):+.2f} pp`."
        return "Checked customer retention metrics."
    if node_name == "marketing_agent":
        mkt = update.get("agent_results", {}).get("marketing_agent", {})
        tf = mkt.get("traffic", {})
        return f"Checked marketing funnel: traffic moved `{tf.get('pct_change', 0):+.1f}%` and evaluated checkout conversion rates."
    if node_name == "supervisor_router":
        return f"Routing next to `{update.get('next_agent')}`."
    if node_name == "root_cause_agent":
        rag_n = len(update.get("rag_context", []))
        return f"Retrieved **{rag_n}** company document chunks via RAG, scored hypotheses, and selected root cause (Confidence: **{update.get('confidence_label', 'Low')}**)."
    if node_name == "report_agent":
        return "Compiled final executive report with evidence table, citations, caveats, and next actions."
    return "Step completed."


def _run_with_live_stream(question: str, cfg: dict[str, Any]) -> None:
    if cfg["uploaded_docs"]:
        vector_store = build_knowledge_base(docs_dir=None, uploaded_docs=cfg["uploaded_docs"])
    elif cfg["scenario"] != "Upload Custom Files":
        vector_store = _load_default_rag()
    else:
        vector_store = None

    final_state: dict[str, Any] = {}
    with st.status("🕵️ Agents are investigating step by step...", expanded=True) as status_box:
        for node_name, update, snapshot in stream_investigation(
            question=question.strip(),
            datasets=cfg["tables"],
            primary_table=cfg["primary_table"],
            vector_store=vector_store,
            provider=cfg["provider"],
            api_key=cfg["api_key"],
            model_name=cfg["model_name"],
        ):
            label = NODE_DISPLAY_LABELS.get(node_name, node_name)
            st.markdown(f"**{label}** — {_describe_live_node(node_name, update)}")
            final_state = snapshot
        status_box.update(label="✅ Investigation complete!", state="complete", expanded=False)

    st.session_state["last_result"] = final_state
    st.session_state["last_tables"] = cfg["tables"]
    st.session_state["last_primary"] = cfg["primary_table"]
    st.session_state["followup_history"] = []


def main() -> None:
    _ensure_sample_data()
    _inject_styles()
    cfg = _render_sidebar()

    st.title("🕵️ AI Data Detective")
    st.caption("Ask *why* a business metric changed — multi-agent LangGraph investigation backed by Pandas, Read-Only SQL, and RAG.")

    _render_how_it_works()

    if not cfg["tables"]:
        st.info("Upload at least one CSV, Excel, or JSON file in the sidebar, or choose a built-in Demo scenario.")
        return

    with st.expander("📂 Inspect Loaded Data & Test Read-Only SQL", expanded=False):
        table_tabs = st.tabs([f"{name} ({len(df)} rows)" for name, df in cfg["tables"].items()])
        for tab, (name, df) in zip(table_tabs, cfg["tables"].items()):
            with tab:
                st.dataframe(df.head(12), width="stretch")

        st.markdown("**Try a Safe Read-Only SQL Query** *(only `SELECT` / `WITH` queries allowed)*")
        sql_presets = {
            "Preview Primary Table": f"SELECT * FROM {cfg['primary_table']} LIMIT 8",
            "Monthly Totals": (
                f"SELECT month, ROUND(SUM(revenue), 2) AS total_revenue "
                f"FROM {cfg['primary_table']} GROUP BY month ORDER BY month"
                if {"month", "revenue"}.issubset(cfg["tables"][cfg["primary_table"]].columns)
                else f"SELECT * FROM {cfg['primary_table']} LIMIT 8"
            ),
            "Category × Channel (Latest vs Prior)": (
                f"SELECT product_category, channel, month, ROUND(SUM(revenue), 2) AS rev "
                f"FROM {cfg['primary_table']} WHERE month IN ('2026-05', '2026-06') "
                f"GROUP BY product_category, channel, month ORDER BY product_category, channel, month"
                if {"product_category", "channel", "month", "revenue"}.issubset(cfg["tables"][cfg["primary_table"]].columns)
                else f"SELECT * FROM {cfg['primary_table']} LIMIT 8"
            ),
        }
        chosen_sql_preset = st.selectbox("SQL Template", options=list(sql_presets.keys()))
        sql_input = st.text_input("SQL Query", value=sql_presets[chosen_sql_preset])
        if st.button("▶ Run SQL Query"):
            try:
                res_df = execute_sql_on_dataframes(cfg["tables"], sql_input)
                st.dataframe(res_df, width="stretch")
            except Exception as exc:
                st.error(f"SQL blocked or failed: {exc}")

    # Quick-pick sample question buttons
    if "question_input" not in st.session_state or st.session_state.get("last_scenario") != cfg["scenario"]:
        st.session_state["question_input"] = cfg["preset_questions"][0]
        st.session_state["last_scenario"] = cfg["scenario"]

    st.markdown("**1-Click Sample Questions:**")
    q_cols = st.columns(len(cfg["preset_questions"]))
    for idx, pq in enumerate(cfg["preset_questions"]):
        if q_cols[idx].button(f"💡 {pq}", key=f"preset_q_{idx}", width="stretch"):
            st.session_state["question_input"] = pq

    question = st.text_input(
        "Your Business Investigation Question:",
        key="question_input",
    )

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        run_clicked = st.button("🔍 Run Investigation", type="primary", width="stretch")
    with col_info:
        st.caption(
            f"Primary table: `{cfg['primary_table']}` | Tables loaded: `{', '.join(cfg['tables'].keys())}` | "
            f"Mode: `{cfg['provider']}`"
        )

    if run_clicked and question.strip():
        _run_with_live_stream(question, cfg)

    result = st.session_state.get("last_result")
    if not result:
        st.info("Pick a sample question above (or type your own) and click **🔍 Run Investigation** to watch the agents investigate live.")
        return

    tables_used = st.session_state.get("last_tables", cfg["tables"])
    primary_used = st.session_state.get("last_primary", cfg["primary_table"])
    primary_df = tables_used[primary_used]

    # Top KPI summary strip
    kpi = result.get("kpi_summary", {})
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Baseline ({result.get('baseline_period', '-')})",
        f"{kpi.get('baseline_value', 0):,.2f}" if kpi else "N/A",
        help="KPI value in the comparison baseline period.",
    )
    m2.metric(
        f"Target ({result.get('target_period', '-')})",
        f"{kpi.get('target_value', 0):,.2f}" if kpi else "N/A",
        delta=f"{kpi.get('pct_change', 0):+.2f}%" if kpi else None,
        help="KPI value in the investigated period and % change vs baseline.",
    )
    m3.metric("Confidence", result.get("confidence_label", "Low"), help="Confidence based on segment contribution + RAG alignment.")
    m4.metric("Engine Mode", result.get("llm_mode", "demo"))

    tab_report, tab_charts, tab_evidence, tab_trace, tab_chat = st.tabs(
        [
            "📄 Executive Answer",
            "📊 Interactive Charts & Explorer",
            "🧪 Hypothesis Scorecards & RAG",
            "🧭 Step-by-Step Trace",
            "💬 Follow-Up Q&A",
        ]
    )

    with tab_report:
        if result.get("insufficient_evidence"):
            st.warning("**Insufficient Evidence Guardrail:** The system refused to invent an unsupported root cause.")
        else:
            st.success(f"**Likely Root Cause:** {result.get('final_root_cause')}")

        st.markdown(result.get("final_report", ""))
        st.download_button(
            label="⬇ Download Full Report (Markdown)",
            data=result.get("final_report", ""),
            file_name="root_cause_report.md",
            mime="text/markdown",
        )

    with tab_charts:
        time_col = result.get("time_col")
        kpi_col = result.get("kpi_name")
        if time_col in primary_df.columns and kpi_col in primary_df.columns:
            st.plotly_chart(
                build_kpi_trend_chart(primary_df, time_col, kpi_col, target_period=result.get("target_period")),
                width="stretch",
            )
            st.markdown(
                f'<div class="takeaway-box"><b>Plain Takeaway:</b> The red marker highlights <code>{result.get("target_period")}</code>, '
                f'where <code>{kpi_col}</code> shifted <b>{kpi.get("pct_change", 0):+.2f}%</b> compared to <code>{result.get("baseline_period")}</code> '
                f'(z-score: <code>{kpi.get("z_score", 0):+.2f}</code>).</div>',
                unsafe_allow_html=True,
            )

        sales_res = result.get("agent_results", {}).get("sales_agent", {})
        cross_rows = sales_res.get("cross_breakdown", [])
        cross_dims = sales_res.get("cross_dims", [])
        if cross_rows and len(cross_dims) == 2:
            st.plotly_chart(
                build_cross_impact_chart(cross_rows, cross_dims[0], cross_dims[1], result.get("target_period", "")),
                width="stretch",
            )
            top_c = cross_rows[0]
            st.markdown(
                f'<div class="takeaway-box"><b>Biggest Hotspot:</b> <code>{top_c[cross_dims[0]]} × {top_c[cross_dims[1]]}</code> '
                f'changed by <b>{top_c["pct_change"]:+.1f}%</b> and alone explains '
                f'<b>{top_c["contribution_to_delta_pct"]:.1f}%</b> of the total movement.</div>',
                unsafe_allow_html=True,
            )

        # Interactive Self-Service Slice Explorer
        st.subheader("🎛️ Interactive Data Slice Explorer")
        st.caption("Pick any metric, dimension, and segments to explore the raw numbers yourself.")
        col_info = detect_columns(primary_df, question=result.get("user_question", ""))
        num_opts = col_info["numeric_cols"]
        dim_opts = col_info["dimension_cols"]
        if time_col in primary_df.columns and num_opts and dim_opts:
            c_m, c_d, c_f = st.columns([1, 1, 2])
            chosen_metric = c_m.selectbox("Metric", options=num_opts, index=num_opts.index(kpi_col) if kpi_col in num_opts else 0)
            chosen_dim = c_d.selectbox("Group By Dimension", options=dim_opts, index=0)
            seg_values = sorted(str(v) for v in primary_df[chosen_dim].dropna().unique())
            selected_segs = c_f.multiselect(f"Filter {chosen_dim}", options=seg_values, default=seg_values)

            filtered_df = primary_df[primary_df[chosen_dim].astype(str).isin(selected_segs)] if selected_segs else primary_df
            grouped_exp = filtered_df.groupby([time_col, chosen_dim], as_index=False)[chosen_metric].sum()
            fig_exp = px.line(
                grouped_exp,
                x=time_col,
                y=chosen_metric,
                color=chosen_dim,
                markers=True,
                title=f"Interactive Trend: {chosen_metric} by {chosen_dim}",
            )
            fig_exp.update_layout(template="plotly_dark", height=360)
            st.plotly_chart(fig_exp, width="stretch")

        breakdowns = sales_res.get("breakdowns", {})
        if breakdowns:
            cols = st.columns(min(2, len(breakdowns)))
            for idx, (dim_name, rows) in enumerate(breakdowns.items()):
                with cols[idx % len(cols)]:
                    st.plotly_chart(
                        build_dimension_delta_chart(
                            rows,
                            dim_name,
                            result.get("baseline_period", ""),
                            result.get("target_period", ""),
                        ),
                        width="stretch",
                    )

        extra_c1, extra_c2 = st.columns(2)
        if "marketing" in tables_used:
            with extra_c1:
                st.plotly_chart(build_marketing_conversion_chart(tables_used["marketing"]), width="stretch")
        if "customers" in tables_used:
            with extra_c2:
                st.plotly_chart(build_customer_churn_chart(tables_used["customers"]), width="stretch")

    with tab_evidence:
        st.subheader("🧪 Hypotheses Tested (Supported vs Ruled Out)")
        hyps = result.get("hypotheses", [])
        if hyps:
            h_cols = st.columns(2)
            for idx, h in enumerate(hyps):
                status = h.get("status", "pending")
                badge = "✅ SUPPORTED" if status == "supported" else ("❌ RULED OUT" if status == "rejected" else "⚠️ WEAK")
                conf = float(h.get("confidence", 0.0))
                with h_cols[idx % 2]:
                    st.markdown(
                        f'<div class="hyp-card">'
                        f'<b>{h.get("id")}: {h.get("title")}</b><br>'
                        f'<small>Agent: <code>{h.get("target_agent")}</code> • Status: <b>{badge}</b> • Confidence: <b>{int(conf * 100)}%</b></small><br>'
                        f'<small>{h.get("rationale", "")}</small>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.progress(min(max(conf, 0.0), 1.0))

        c_sup, c_con = st.columns(2)
        with c_sup:
            st.subheader("✅ Supporting Evidence")
            for ev in result.get("evidence", []):
                st.info(f"**{ev.get('agent')}** (`{ev.get('tool')}`)\n\n{ev.get('finding')}")
            if not result.get("evidence"):
                st.write("No strong supporting evidence found.")

        with c_con:
            st.subheader("❌ Ruled Out / Weak Explanations")
            for ce in result.get("contradicting_evidence", []):
                st.warning(f"**{ce.get('agent')}**\n\n{ce.get('finding')}")
            if not result.get("contradicting_evidence"):
                st.write("No contradicting evidence recorded.")

        st.subheader("📄 Retrieved Company Context (RAG Citations)")
        rag_hits = result.get("rag_context", [])
        if rag_hits:
            for hit in rag_hits:
                with st.expander(f"📄 {hit['source']} (chunk #{hit['chunk_id']}, similarity {hit['score']:.3f})"):
                    st.write(hit["content"])
        else:
            st.caption("No RAG documents matched or none loaded.")

        if result.get("sql_queries_run"):
            st.subheader("🛡️ Read-Only SQL Verification Executed")
            st.json(result["sql_queries_run"])

    with tab_trace:
        st.subheader("🧭 Agent Execution Timeline")
        st.caption("Every step executed by LangGraph in exact chronological order.")
        for i, item in enumerate(result.get("trace_log", []), start=1):
            st.markdown(f"**Step {i} — {item.get('step')}:** {item.get('action')}")
            if item.get("detail"):
                st.caption(f"↳ {item.get('detail')}")

        with st.expander("📋 Full Data Quality & Schema Profile", expanded=False):
            st.json(result.get("data_profile", {}))

    with tab_chat:
        st.subheader("💬 Ask Follow-Up Questions (Stateful Continuation)")
        st.caption("Click a suggested follow-up or ask your own — answers stay grounded in the verified evidence above.")

        suggested_followups = [
            "What should we investigate next?",
            "Why was customer churn ruled out?",
            "Summarize the root cause and next actions for leadership.",
        ]
        f_cols = st.columns(len(suggested_followups))
        chosen_followup = None
        for idx, sf in enumerate(suggested_followups):
            if f_cols[idx].button(sf, key=f"sugg_fu_{idx}", width="stretch"):
                chosen_followup = sf

        for msg in st.session_state.get("followup_history", []):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        typed_followup = st.chat_input("Ask a follow-up question about this investigation...")
        followup_q = chosen_followup or typed_followup
        if followup_q:
            st.session_state["followup_history"].append({"role": "user", "content": followup_q})
            reply = answer_followup(
                followup_q,
                result,
                provider=cfg["provider"],
                api_key=cfg["api_key"],
                model_name=cfg["model_name"],
            )
            st.session_state["followup_history"].append({"role": "assistant", "content": reply})
            st.rerun()


if __name__ == "__main__":
    main()
