"""Root Cause Agent: merges quantitative evidence, retrieves RAG context,
scores hypotheses, rejects weak explanations, and guards against hallucination.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import InvestigationState, RUNTIME_REGISTRY
from rag.retriever import retrieve_business_context


def root_cause_agent_node(state: InvestigationState) -> dict[str, Any]:
    """Compare supporting/contradicting evidence + RAG docs to pick the best-supported root cause."""
    runtime = RUNTIME_REGISTRY[state["run_id"]]
    trace = list(state.get("trace_log", []))
    evidence = list(state.get("evidence", []))
    contradicting = list(state.get("contradicting_evidence", []))
    kpi_summary = state.get("kpi_summary", {})
    hypotheses = list(state.get("hypotheses", []))

    # Safety check: if insufficient data or negligible KPI change, refuse to invent a cause.
    if state.get("insufficient_evidence") or not kpi_summary:
        msg = (
            "Insufficient numerical evidence: the dataset lacks required time-series periods "
            "or comparable KPI columns to isolate a reliable root cause."
        )
        trace.append({"step": "Root Cause Agent", "action": "Flagged insufficient evidence", "detail": msg})
        return {
            "insufficient_evidence": True,
            "final_root_cause": msg,
            "confidence_label": "Low",
            "confidence_scores": {},
            "recommendations": [
                "Upload a dataset with at least 2 time periods and clear segment columns (category, region, channel)."
            ],
            "trace_log": trace,
        }

    overall_pct = float(kpi_summary.get("pct_change", 0.0))
    if abs(overall_pct) < 2.0 and not evidence:
        msg = (
            f"Insufficient evidence of an anomaly: {state['kpi_name']} changed only {overall_pct:+.2f}% "
            f"from {state['baseline_period']} to {state['target_period']}, within normal noise."
        )
        trace.append({"step": "Root Cause Agent", "action": "No material KPI shift detected", "detail": msg})
        return {
            "insufficient_evidence": True,
            "final_root_cause": msg,
            "confidence_label": "Low",
            "confidence_scores": {},
            "recommendations": [
                "Verify whether you meant a different KPI or time period.",
                "Upload more granular transaction data if investigating a micro-segment.",
            ],
            "trace_log": trace,
        }

    # Build targeted RAG queries from top quantitative findings + user question
    rag_queries = [state["user_question"]]
    for ev in evidence[:3]:
        rag_queries.append(f"{ev.get('metric_name', '')} {ev.get('finding', '')}")

    rag_hits = retrieve_business_context(runtime.vector_store, rag_queries, k_per_query=3)

    # Score each hypothesis quantitatively (0..1)
    confidence_scores: dict[str, float] = {}
    for hyp in hypotheses:
        hid = hyp["id"]
        sup = [e for e in evidence if e.get("hypothesis_id") == hid]
        con = [c for c in contradicting if c.get("hypothesis_id") == hid]

        score = 0.15
        if sup:
            max_contrib = max(float(e.get("contribution_to_delta_pct", 0.0)) for e in sup)
            score = min(0.95, 0.40 + (max_contrib / 100.0) * 0.55)
            hyp["status"] = "supported"
        elif con:
            score = 0.18
            hyp["status"] = "rejected"
        else:
            hyp["status"] = "weak"

        # Boost slightly if RAG documents corroborate keywords from the finding
        if sup and rag_hits:
            combined_rag = " ".join(h["content"].lower() for h in rag_hits)
            metric_tokens = [tok.lower() for tok in sup[0].get("metric_name", "").replace(":", " ").split() if len(tok) > 2]
            if any(tok in combined_rag for tok in metric_tokens):
                score = min(0.97, score + 0.08)

        hyp["confidence"] = round(score, 2)
        confidence_scores[hid] = round(score, 2)

    # Sort supporting evidence by contribution
    ranked_evidence = sorted(
        evidence,
        key=lambda e: abs(float(e.get("contribution_to_delta_pct", 0.0))),
        reverse=True,
    )

    if not ranked_evidence:
        msg = (
            f"{state['kpi_name']} shifted {overall_pct:+.2f}% ({state['baseline_period']} -> {state['target_period']}), "
            "but no single dimension or segment explained a significant share of the movement. Evidence is insufficient."
        )
        trace.append({"step": "Root Cause Agent", "action": "Insufficient segment evidence", "detail": msg})
        return {
            "hypotheses": hypotheses,
            "rag_context": rag_hits,
            "confidence_scores": confidence_scores,
            "insufficient_evidence": True,
            "final_root_cause": msg,
            "confidence_label": "Low",
            "recommendations": ["Collect finer-grained product, pricing, or customer-level logs before acting."],
            "trace_log": trace,
        }

    # Build deterministic synthesis grounded in exact numbers + RAG context
    top_ev = ranked_evidence[0]
    top_score = max(confidence_scores.values(), default=0.75)
    if top_score >= 0.78 and len(ranked_evidence) >= 2:
        conf_label = "High"
    elif top_score >= 0.55:
        conf_label = "Medium"
    else:
        conf_label = "Low"

    rag_note = ""
    if rag_hits:
        top_doc = rag_hits[0]
        snippet = top_doc["content"].replace("\n", " ")[:220].strip()
        rag_note = f" Company document context ({top_doc['source']}) reports: \"{snippet}...\""

    # Include cross-segment or conversion corroboration if present
    extra_drivers = [e["finding"] for e in ranked_evidence[1:3]]
    default_root_cause = (
        f"Primary driver of the {overall_pct:+.2f}% {state['kpi_name']} change in {state['target_period']} "
        f"(vs {state['baseline_period']}): {top_ev['finding']}"
    )
    if extra_drivers:
        default_root_cause += " Corroborating evidence: " + " ".join(extra_drivers)
    if rag_note:
        default_root_cause += rag_note

    default_recs = [
        f"Audit pricing, promotions, or operational changes affecting {top_ev.get('metric_name', 'the primary driver')}.",
        "Run an A/B or before-vs-after conversion check on the impacted segment before broad rollbacks.",
        "Validate findings with product, regional, and marketing owners.",
    ]

    final_root_cause = default_root_cause
    recommendations = default_recs

    # Optional LLM refinement strictly grounded in computed evidence
    if runtime.llm is not None:
        try:
            prompt = f"""Synthesize a crisp, factual root-cause conclusion from ONLY the verified evidence below.
Do NOT invent numbers or causes outside the evidence.
Question: {state['user_question']}
KPI Summary: {kpi_summary['kpi']} changed {overall_pct:+.2f}% from {state['baseline_period']} to {state['target_period']}.
Supporting Evidence: {json.dumps(ranked_evidence[:5])}
Contradicting / Ruled Out Evidence: {json.dumps(contradicting[:4])}
RAG Context: {json.dumps([{'source': r['source'], 'excerpt': r['content'][:300]} for r in rag_hits[:3]])}

Return valid JSON with keys:
- "root_cause": 2-3 sentence factual explanation citing exact numbers and RAG source names if used.
- "recommendations": list of 3 concise actionable next steps.
"""
            resp = runtime.llm.invoke(
                [
                    SystemMessage(content="Output valid JSON only. Never invent numbers not in the input."),
                    HumanMessage(content=prompt),
                ]
            )
            raw = str(resp.content).strip().strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("root_cause"):
                final_root_cause = str(parsed["root_cause"])
            if isinstance(parsed.get("recommendations"), list) and parsed["recommendations"]:
                recommendations = [str(r) for r in parsed["recommendations"][:4]]
        except Exception:
            pass

    trace.append(
        {
            "step": "Root Cause Agent",
            "action": f"Selected root cause (Confidence: {conf_label})",
            "detail": final_root_cause[:200],
        }
    )

    return {
        "hypotheses": hypotheses,
        "rag_context": rag_hits,
        "confidence_scores": confidence_scores,
        "insufficient_evidence": False,
        "final_root_cause": final_root_cause,
        "confidence_label": conf_label,
        "recommendations": recommendations,
        "trace_log": trace,
    }

