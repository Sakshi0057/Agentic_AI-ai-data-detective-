"""Report Agent: formats the final evidence-based executive investigation report."""

from __future__ import annotations

from typing import Any

from graph.state import InvestigationState


def report_agent_node(state: InvestigationState) -> dict[str, Any]:
    """Assemble the structured business root-cause report with citations and caveats."""
    kpi = state.get("kpi_summary", {})
    question = state["user_question"]
    evidence = state.get("evidence", [])
    contradicting = state.get("contradicting_evidence", [])
    rag_hits = state.get("rag_context", [])
    recs = state.get("recommendations", [])
    conf_label = state.get("confidence_label", "Low")
    root_cause = state.get("final_root_cause", "No root cause determined.")
    insufficient = state.get("insufficient_evidence", False)

    lines: list[str] = [
        "# AI Data Detective — Investigation Report",
        "",
        f"**Business Question:** {question}",
    ]

    if kpi:
        lines.append(
            f"**KPI Movement:** `{kpi.get('kpi')}` changed **{kpi.get('pct_change', 0):+.2f}%** "
            f"({kpi.get('baseline_value', 0):,.2f} in `{state.get('baseline_period')}` → "
            f"{kpi.get('target_value', 0):,.2f} in `{state.get('target_period')}`, "
            f"z-score `{kpi.get('z_score', 0):+.2f}`)."
        )

    lines.extend(["", "## Finding", "", root_cause, ""])

    if evidence:
        lines.extend(["## Supporting Evidence", ""])
        for ev in evidence:
            lines.append(
                f"- **[{ev.get('agent', 'agent')}]** {ev.get('finding')} *(Source: `{ev.get('citation', 'data')}`)*"
            )
        lines.append("")

    if contradicting:
        lines.extend(["## Contradicting / Weak Explanations (Ruled Out)", ""])
        for ce in contradicting:
            lines.append(
                f"- **[{ce.get('agent', 'agent')}]** {ce.get('finding')} *(Source: `{ce.get('citation', 'data')}`)*"
            )
        lines.append("")

    if rag_hits:
        lines.extend(["## Retrieved Business Context (RAG Citations)", ""])
        for hit in rag_hits[:4]:
            excerpt = hit["content"].replace("\n", " ").strip()[:240]
            lines.append(
                f"- **`{hit['source']}`** (chunk #{hit['chunk_id']}, similarity `{hit['score']:.2f}`): {excerpt}..."
            )
        lines.append("")

    lines.extend(
        [
            f"## Confidence: **{conf_label}**",
            "",
            "## Caveats & Methodological Notes",
            "- Numerical metrics were computed directly via Pandas/SQL tools and kept separate from narrative synthesis.",
            "- Correlation and segment contribution indicate strongest drivers, not standalone proof of causation.",
            "- Company documents provide operational context and never override observed transaction data.",
        ]
    )
    if insufficient:
        lines.append("- **Insufficient Evidence Guardrail Triggered:** No speculative root cause was invented.")

    if recs:
        lines.extend(["", "## Recommended Next Actions", ""])
        for i, rec in enumerate(recs, start=1):
            lines.append(f"{i}. {rec}")

    report_md = "\n".join(lines)
    trace = list(state.get("trace_log", []))
    trace.append(
        {
            "step": "Report Agent",
            "action": "Generated final evidence-based Markdown report",
            "detail": f"Evidence items: {len(evidence)} supporting, {len(contradicting)} ruled out, {len(rag_hits)} RAG docs",
        }
    )

    return {"final_report": report_md, "trace_log": trace}

