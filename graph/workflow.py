"""LangGraph workflow orchestration for AI Data Detective."""

from __future__ import annotations

import uuid
from typing import Any, Optional

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.customer_agent import customer_agent_node
from agents.marketing_agent import marketing_agent_node
from agents.report_agent import report_agent_node
from agents.root_cause_agent import root_cause_agent_node
from agents.sales_agent import sales_agent_node
from agents.supervisor_agent import supervisor_plan_node, supervisor_router_node
from config.llm import get_llm
from graph.state import InvestigationRuntime, InvestigationState, RUNTIME_REGISTRY
from rag.vector_store import LocalVectorStore


def _route_after_plan(state: InvestigationState) -> str:
    if state.get("insufficient_evidence"):
        return "root_cause_agent"
    return state.get("next_agent", "sales_agent")


def _route_from_supervisor(state: InvestigationState) -> str:
    nxt = state.get("next_agent", "root_cause_agent")
    if nxt in {"sales_agent", "customer_agent", "marketing_agent", "root_cause_agent"}:
        return nxt
    return "root_cause_agent"


def build_investigation_graph(checkpointer: Optional[MemorySaver] = None):
    """Compile the multi-agent LangGraph StateGraph."""
    builder = StateGraph(InvestigationState)

    builder.add_node("supervisor_plan", supervisor_plan_node)
    builder.add_node("supervisor_router", supervisor_router_node)
    builder.add_node("sales_agent", sales_agent_node)
    builder.add_node("customer_agent", customer_agent_node)
    builder.add_node("marketing_agent", marketing_agent_node)
    builder.add_node("root_cause_agent", root_cause_agent_node)
    builder.add_node("report_agent", report_agent_node)

    builder.add_edge(START, "supervisor_plan")
    builder.add_conditional_edges(
        "supervisor_plan",
        _route_after_plan,
        {
            "sales_agent": "sales_agent",
            "customer_agent": "customer_agent",
            "marketing_agent": "marketing_agent",
            "root_cause_agent": "root_cause_agent",
        },
    )

    builder.add_edge("sales_agent", "supervisor_router")
    builder.add_edge("customer_agent", "supervisor_router")
    builder.add_edge("marketing_agent", "supervisor_router")

    builder.add_conditional_edges(
        "supervisor_router",
        _route_from_supervisor,
        {
            "sales_agent": "sales_agent",
            "customer_agent": "customer_agent",
            "marketing_agent": "marketing_agent",
            "root_cause_agent": "root_cause_agent",
        },
    )

    builder.add_edge("root_cause_agent", "report_agent")
    builder.add_edge("report_agent", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


GRAPH_APP = build_investigation_graph()


def _prepare_run(
    question: str,
    datasets: dict[str, pd.DataFrame],
    primary_table: str = "sales",
    vector_store: Optional[LocalVectorStore] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> tuple[InvestigationState, dict[str, Any], str]:
    """Initialize runtime registry, LangGraph state, and config for a run."""
    run_id = thread_id or str(uuid.uuid4())
    llm, llm_cfg = get_llm(provider=provider, api_key=api_key, model_name=model_name)

    RUNTIME_REGISTRY[run_id] = InvestigationRuntime(
        datasets=datasets,
        primary_table=primary_table,
        vector_store=vector_store,
        llm=llm,
        llm_config=llm_cfg,
    )

    initial_state: InvestigationState = {
        "run_id": run_id,
        "user_question": question,
        "followup_context": "",
        "max_iterations": 6,
        "trace_log": [],
    }
    config = {"configurable": {"thread_id": run_id}}
    llm_mode = f"{llm_cfg.provider} ({llm_cfg.model_name})"
    return initial_state, config, llm_mode


def run_investigation(
    question: str,
    datasets: dict[str, pd.DataFrame],
    primary_table: str = "sales",
    vector_store: Optional[LocalVectorStore] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> dict[str, Any]:
    """Execute a full end-to-end LangGraph investigation and return the final state."""
    initial_state, config, llm_mode = _prepare_run(
        question=question,
        datasets=datasets,
        primary_table=primary_table,
        vector_store=vector_store,
        provider=provider,
        api_key=api_key,
        model_name=model_name,
        thread_id=thread_id,
    )
    final_state = GRAPH_APP.invoke(initial_state, config=config)
    final_state["llm_mode"] = llm_mode
    return final_state


def stream_investigation(
    question: str,
    datasets: dict[str, pd.DataFrame],
    primary_table: str = "sales",
    vector_store: Optional[LocalVectorStore] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    thread_id: Optional[str] = None,
):
    """Yield `(node_name, node_update, snapshot_state)` live as each LangGraph node finishes."""
    initial_state, config, llm_mode = _prepare_run(
        question=question,
        datasets=datasets,
        primary_table=primary_table,
        vector_store=vector_store,
        provider=provider,
        api_key=api_key,
        model_name=model_name,
        thread_id=thread_id,
    )
    accumulated: dict[str, Any] = dict(initial_state)
    for event in GRAPH_APP.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, update in event.items():
            if isinstance(update, dict):
                accumulated.update(update)
            accumulated["llm_mode"] = llm_mode
            yield node_name, update or {}, dict(accumulated)


def answer_followup(
    followup_question: str,
    previous_state: dict[str, Any],
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """Answer a stateful follow-up question grounded in the completed investigation state."""
    llm, _ = get_llm(provider=provider, api_key=api_key, model_name=model_name)
    evidence_text = "\n".join(f"- {e.get('finding')}" for e in previous_state.get("evidence", []))
    contra_text = "\n".join(f"- {c.get('finding')}" for c in previous_state.get("contradicting_evidence", []))
    recs_text = "\n".join(f"- {r}" for r in previous_state.get("recommendations", []))
    rag_text = "\n".join(
        f"- [{r.get('source')}] {r.get('content', '')[:200]}"
        for r in previous_state.get("rag_context", [])[:3]
    )

    if llm is not None:
        try:
            prompt = f"""You are continuing an active AI Data Detective investigation.
Original Question: {previous_state.get('user_question')}
Root Cause Finding: {previous_state.get('final_root_cause')}
Confidence: {previous_state.get('confidence_label')}
Supporting Evidence:
{evidence_text}
Ruled Out Evidence:
{contra_text}
Company Context (RAG):
{rag_text}
Current Recommendations:
{recs_text}

Follow-up Question: {followup_question}
Provide a clear, evidence-grounded answer without inventing any new numbers."""
            resp = llm.invoke(
                [
                    SystemMessage(content="Answer concisely using only verified investigation state."),
                    HumanMessage(content=prompt),
                ]
            )
            return str(resp.content)
        except Exception:
            pass

    # Deterministic stateful fallback
    q_low = followup_question.lower()
    if "next" in q_low or "action" in q_low or "do" in q_low or "recommend" in q_low:
        return (
            f"Based on the completed investigation (Confidence: **{previous_state.get('confidence_label')}**):\n\n"
            f"**Recommended Next Steps:**\n{recs_text}\n\n"
            f"**Key Drivers Already Confirmed:**\n{evidence_text}"
        )
    if "rule" in q_low or "reject" in q_low or "why not" in q_low or "churn" in q_low or "west" in q_low:
        return (
            f"**Ruled-Out / Weak Hypotheses:**\n{contra_text or '- No weak hypotheses recorded.'}\n\n"
            f"**Strongest Supported Cause:**\n{previous_state.get('final_root_cause')}"
        )
    return (
        f"**Summary from Active Investigation (`{previous_state.get('target_period')}` vs "
        f"`{previous_state.get('baseline_period')}`):**\n\n"
        f"{previous_state.get('final_root_cause')}\n\n"
        f"**Next Actions:**\n{recs_text}"
    )

