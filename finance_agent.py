"""FinServe AI — LangGraph Financial Services Concierge & Underwriting Engine.

Demonstrates every core LangGraph capability in a Service / Finance domain:
1. Nodes & Edges: modular workflow steps with clean state transitions
2. State & Reducers: add_messages for multi-turn chat + resettable parallel reducers
3. AI Routing: structured LLM triage classifying Financial Service intents
4. Parallel Fan-Out / Fan-In: 3 concurrent analysts (Compliance/KYC, Credit/Liquidity, Fraud)
5. Cycles & Quality Loop: Compliance & Quality Critic reviews drafts and loops back up to MAX_REWRITES
6. Durable Checkpointing: SqliteSaver preserving multi-turn conversations and paused approvals
7. Human-in-the-Loop: interrupt() + Command(resume=...) for high-value or high-risk approvals
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import time
from typing import Annotated, Any, Literal, Type, TypeVar

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from models import get_model, which_provider

DEFAULT_AUTO_LIMIT = 5000.0
DEFAULT_PASS_MARK = 8
DEFAULT_MAX_REWRITES = 2


# ---------------------------------------------------------------------------
# Reducers (safe for parallel nodes AND clean per-turn reset in multi-turn chat)
# ---------------------------------------------------------------------------

def add_or_reset(current: list | None, update: Any) -> list:
    """Append items from parallel nodes, or reset when given a reset sentinel."""
    if isinstance(update, dict) and update.get("__reset__"):
        return list(update.get("items", []))
    if not update:
        return list(current or [])
    return list(current or []) + list(update)


def count_or_reset(current: int | None, update: int) -> int:
    """Increment rewrite counter, or reset to 0 when update == -1."""
    if update == -1:
        return 0
    return (current or 0) + update


# ---------------------------------------------------------------------------
# Structured Output Schemas
# ---------------------------------------------------------------------------

class TriageResult(BaseModel):
    intent: Literal["general_inquiry", "loan_credit", "dispute_chargeback", "wealth_transfer"] = Field(
        description=(
            "Classify the request: "
            "'general_inquiry' for questions, policy lookups, fee explanations, or financial education; "
            "'loan_credit' for loan applications, credit limit increases, or EMI restructuring; "
            "'dispute_chargeback' for duplicate charges, billing errors, unauthorized transactions, or refund claims; "
            "'wealth_transfer' for wire transfers, treasury payouts, large withdrawals, or portfolio rebalancing."
        )
    )
    amount: float = Field(
        default=0.0,
        description="Monetary amount involved as a plain number (0 if no transaction or amount is mentioned).",
    )
    currency: str = Field(
        default="USD",
        description="3-letter currency code such as USD, INR, EUR, or GBP (default USD if unspecified).",
    )
    urgency: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        description="HIGH if unauthorized access, fraud, or urgent deadline; MEDIUM for active transactions; LOW for general queries."
    )
    case_summary: str = Field(
        description="One concise sentence summarizing what the client is asking for."
    )


class CheckFinding(BaseModel):
    status: Literal["PASS", "WARN", "FAIL"] = Field(
        description="PASS if clear, WARN if minor caution or threshold note, FAIL if severe policy/fraud breach."
    )
    score: int = Field(description="Confidence/health score from 0 to 100.")
    summary: str = Field(description="Concise 1-2 sentence assessment grounded in the request.")
    risk_flag: str = Field(
        default="",
        description="Short risk flag label if status is WARN or FAIL, otherwise empty string.",
    )


class AuditResult(BaseModel):
    score: int = Field(description="Quality & compliance score from 1 to 10.")
    compliant: bool = Field(
        description="True if accurate, transparent, polite, and avoids unauthorized guarantees."
    )
    feedback: str = Field(
        description="One concise sentence explaining what to strengthen, or 'Approved as drafted.' if strong."
    )


# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------

class FinServeState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_request: str
    intent: str
    amount: float
    currency: str
    urgency: str
    case_summary: str
    auto_limit: float
    pass_mark: int
    max_rewrites: int
    checks: Annotated[list[dict], add_or_reset]
    risk_flags: Annotated[list[str], add_or_reset]
    overall_risk: str
    draft: str
    audit_score: int
    audit_feedback: str
    rewrites: Annotated[int, count_or_reset]
    human_decision: str
    reviewer_note: str
    outcome: str
    pause_reason: str
    trace: Annotated[list[str], add_or_reset]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _llm(temperature: float = 0.0, max_tokens: int = 800):
    return get_model(temperature=temperature, max_tokens=max_tokens)


T = TypeVar("T", bound=BaseModel)


def _invoke_structured(
    schema_cls: Type[T],
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 500,
) -> T:
    """Call structured output with resilient JSON fallback for models where tool_choice occasionally fails."""
    model = _llm(temperature=temperature, max_tokens=max_tokens)
    try:
        return model.with_structured_output(schema_cls).invoke(prompt)
    except Exception:
        schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
        fallback_prompt = (
            f"{prompt}\n\n"
            "Respond ONLY with a valid JSON object matching this schema (no markdown, no extra text):\n"
            f"{schema_json}"
        )
        raw = model.invoke(fallback_prompt).content.strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse JSON for {schema_cls.__name__}: {raw[:300]}")
        return schema_cls.model_validate_json(match.group(0))


def _format_money(amount: float, currency: str) -> str:
    symbols = {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£"}
    sym = symbols.get(currency.upper(), f"{currency.upper()} ")
    if amount == int(amount):
        return f"{sym}{int(amount):,}"
    return f"{sym}{amount:,.2f}"


def _recent_history_text(messages: list[AnyMessage], limit: int = 6) -> str:
    recent = messages[-limit:] if messages else []
    lines = []
    for msg in recent:
        role = "Client" if isinstance(msg, HumanMessage) else "FinServe AI"
        content = str(msg.content).strip()
        if content:
            lines.append(f"{role}: {content[:500]}")
    return "\n".join(lines) if lines else "(New conversation)"


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------

def intake_triage(state: FinServeState) -> dict:
    """Classify the financial service request and reset per-turn workflow trackers."""
    t0 = time.perf_counter()
    history_text = _recent_history_text(state.get("messages", []))

    prompt = (
        "You are the Intake Triage router for FinServe AI, a Financial Services Operations & Advisory desk.\n"
        "Review the recent conversation and the latest client message.\n"
        "Classify the intent, extract any monetary amount and currency, assess urgency, and summarize the case.\n\n"
        f"Recent conversation:\n{history_text}\n\n"
        f"Latest client message:\n{state['user_request']}"
    )
    result = _invoke_structured(TriageResult, prompt, temperature=0.0, max_tokens=450)
    elapsed = round(time.perf_counter() - t0, 2)
    money_str = _format_money(result.amount, result.currency) if result.amount > 0 else "N/A"

    return {
        "intent": result.intent,
        "amount": float(result.amount),
        "currency": result.currency.upper(),
        "urgency": result.urgency,
        "case_summary": result.case_summary,
        "checks": {"__reset__": True, "items": []},
        "risk_flags": {"__reset__": True, "items": []},
        "overall_risk": "LOW",
        "draft": "",
        "audit_score": 0,
        "audit_feedback": "",
        "rewrites": -1,
        "human_decision": "",
        "reviewer_note": "",
        "outcome": "",
        "pause_reason": "",
        "trace": {
            "__reset__": True,
            "items": [
                f"🧭 **Intake Triage** ({elapsed}s): intent=`{result.intent}`, "
                f"amount=`{money_str}`, urgency=`{result.urgency}`"
            ],
        },
    }


def route_after_triage(state: FinServeState) -> str:
    if state["intent"] == "general_inquiry":
        return "fast_advisory_reply"
    return "dispatch_checks"


def fast_advisory_reply(state: FinServeState) -> dict:
    """Fast-path conversational financial advisor for general Q&A and follow-up analysis."""
    t0 = time.perf_counter()
    history_text = _recent_history_text(state.get("messages", []), limit=8)
    prompt = (
        "You are FinServe AI, a knowledgeable, compliant Financial Services Concierge.\n"
        "Answer the client's question clearly, concisely, and helpfully using conversation context.\n"
        "If calculations are involved, show the numbers clearly. Include a brief standard note that "
        "indicative figures are subject to final account verification.\n\n"
        f"Conversation so far:\n{history_text}\n\n"
        f"Latest message:\n{state['user_request']}"
    )
    reply = _llm(temperature=0.2, max_tokens=600).invoke(prompt)
    answer = reply.content.strip()
    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "draft": answer,
        "outcome": "Answered directly via Advisory Fast-Path (no underwriting required).",
        "messages": [AIMessage(content=answer)],
        "trace": [f"💬 **Fast Advisory Reply** ({elapsed}s): completed without heavy underwriting"],
    }


def dispatch_checks(state: FinServeState) -> dict:
    """Fan-out hub node so the graph topology clearly branches into 3 parallel checks."""
    return {
        "trace": [
            f"⚡ **Parallel Dispatch**: fanning out `{state['intent']}` to Compliance, Credit/Liquidity, and Fraud analysts"
        ]
    }


def _run_specialist_check(
    state: FinServeState,
    agent_label: str,
    lens_instruction: str,
) -> dict:
    t0 = time.perf_counter()
    money_str = _format_money(state["amount"], state["currency"]) if state["amount"] > 0 else "None"

    prompt = (
        f"You are the {agent_label} on a Financial Services operations team.\n"
        f"{lens_instruction}\n"
        "Note: Amounts above the auto-approval limit simply go to human supervisor sign-off; "
        "only mark FAIL for active fraud, unauthorized access, or clear regulatory violation.\n\n"
        f"Intent: {state['intent']}\n"
        f"Amount: {money_str}\n"
        f"Urgency: {state['urgency']}\n"
        f"Auto-Approval Policy Limit: {_format_money(state['auto_limit'], state['currency'])}\n"
        f"Client Request: {state['user_request']}"
    )
    finding = _invoke_structured(CheckFinding, prompt, temperature=0.0, max_tokens=450)
    elapsed = round(time.perf_counter() - t0, 2)

    check_record = {
        "agent": agent_label,
        "status": finding.status,
        "score": finding.score,
        "summary": finding.summary,
        "duration_s": elapsed,
    }
    flags = [f"{agent_label}: {finding.risk_flag}"] if finding.risk_flag.strip() else []
    trace_entry = (
        f"🔍 **{agent_label}** ({elapsed}s): `{finding.status}` (score {finding.score}/100) — {finding.summary}"
    )
    return {
        "checks": [check_record],
        "risk_flags": flags,
        "trace": [trace_entry],
    }


def compliance_check(state: FinServeState) -> dict:
    """Parallel Node 1: KYC, AML, regulatory bounds, and policy eligibility check."""
    return _run_specialist_check(
        state,
        agent_label="Compliance & KYC Auditor",
        lens_instruction=(
            "Assess regulatory compliance, KYC/AML exposure, policy eligibility, and whether mandatory "
            "supervisor sign-off is advised based on transaction type and value."
        ),
    )


def credit_liquidity_check(state: FinServeState) -> dict:
    """Parallel Node 2: Creditworthiness, debt-to-income, ledger balance, and fee impact."""
    return _run_specialist_check(
        state,
        agent_label="Credit & Liquidity Analyst",
        lens_instruction=(
            "Evaluate financial viability: cashflow/DTI ratios if credit-related, ledger/refund impact if "
            "a dispute, or liquidity coverage and fee structure if a wealth/treasury transfer."
        ),
    )


def fraud_risk_check(state: FinServeState) -> dict:
    """Parallel Node 3: Fraud indicators, anomaly patterns, and urgency risk scoring."""
    return _run_specialist_check(
        state,
        agent_label="Fraud & Anomaly Sentinel",
        lens_instruction=(
            "Evaluate fraud signals, unauthorized-access indicators, social-engineering risk, or duplicate "
            "billing patterns. Flag HIGH/WARN if unauthorized card/wire activity is described."
        ),
    )


def draft_response(state: FinServeState) -> dict:
    """Fan-in synthesis node: drafts a structured Financial Services client response."""
    t0 = time.perf_counter()
    attempt_num = (state.get("rewrites") or 0) + 1
    money_str = _format_money(state["amount"], state["currency"]) if state["amount"] > 0 else "N/A"
    checks_block = "\n".join(
        f"- {c['agent']} [{c['status']} | {c['score']}/100]: {c['summary']}"
        for c in state.get("checks", [])
    )

    feedback_section = ""
    if state.get("audit_feedback"):
        feedback_section = (
            f"\n\nIMPORTANT — Previous draft scored {state.get('audit_score', 0)}/10 and was sent back.\n"
            f"Compliance Critic feedback to fix: {state['audit_feedback']}"
        )

    prompt = (
        "You are a Senior Financial Services Case Officer writing a response to the client.\n"
        "Synthesize the parallel team findings into a crisp, empathetic, structured reply (3–5 sentences).\n"
        "Rules:\n"
        "1. Reference the exact amount and currency if applicable.\n"
        "2. Summarize key insights from the Compliance, Credit/Liquidity, and Fraud checks.\n"
        "3. State the clear next step (e.g., automatic processing vs. supervisor compliance sign-off).\n"
        "4. Maintain regulatory tone: never make unconditional legal guarantees.\n\n"
        f"Intent: {state['intent']} | Amount: {money_str} | Urgency: {state['urgency']}\n"
        f"Client Request: {state['user_request']}\n\n"
        f"Parallel Team Findings:\n{checks_block}"
        f"{feedback_section}"
    )

    reply = _llm(temperature=0.2, max_tokens=550).invoke(prompt)
    draft_text = reply.content.strip()
    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "draft": draft_text,
        "rewrites": 1,
        "trace": [
            f"✍️ **Draft Response** (attempt #{attempt_num}, {elapsed}s): "
            f"synthesized from {len(state.get('checks', []))} parallel checks"
        ],
    }


def audit_response(state: FinServeState) -> dict:
    """Quality & Compliance Critic node: scores the draft and triggers rewrite loop if needed."""
    t0 = time.perf_counter()
    money_str = _format_money(state["amount"], state["currency"]) if state["amount"] > 0 else "N/A"

    prompt = (
        "You are the Financial Compliance & QA Critic. Score this client draft from 1 to 10.\n"
        "Check: (a) accurate amount/currency, (b) reflects check findings accurately, "
        "(c) professional compliant tone without reckless promises, (d) clear next steps.\n\n"
        f"Expected Amount: {money_str}\n"
        f"Intent: {state['intent']}\n"
        f"Draft:\n{state['draft']}"
    )
    audit = _invoke_structured(AuditResult, prompt, temperature=0.0, max_tokens=400)
    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "audit_score": audit.score,
        "audit_feedback": audit.feedback,
        "trace": [
            f"🛡️ **Compliance QA Audit** ({elapsed}s): score `{audit.score}/10` — {audit.feedback}"
        ],
    }


def route_after_audit(state: FinServeState) -> str:
    if state["audit_score"] >= state["pass_mark"]:
        return "proceed"
    if state["rewrites"] >= state["max_rewrites"]:
        return "proceed"
    return "rewrite"


def policy_gate(state: FinServeState) -> dict:
    """Deterministic Python business rules compute overall risk and decide if human approval is mandatory."""
    checks = state.get("checks", [])
    statuses = [c["status"] for c in checks]

    if "FAIL" in statuses or statuses.count("WARN") >= 2 or state["urgency"] == "HIGH":
        overall_risk = "HIGH"
    elif "WARN" in statuses:
        overall_risk = "MEDIUM"
    else:
        overall_risk = "LOW"

    reasons = []
    if state["amount"] > state["auto_limit"]:
        reasons.append(
            f"Amount {_format_money(state['amount'], state['currency'])} exceeds auto-approval limit "
            f"({_format_money(state['auto_limit'], state['currency'])})"
        )
    if overall_risk == "HIGH":
        reasons.append("Elevated risk/compliance rating (HIGH)")
    if state["urgency"] == "HIGH" and "Elevated risk/compliance rating (HIGH)" not in reasons:
        reasons.append("High-urgency escalation flag")

    pause_reason = "; ".join(reasons)
    return {
        "overall_risk": overall_risk,
        "pause_reason": pause_reason,
        "trace": [
            f"⚖️ **Policy Gate**: overall_risk=`{overall_risk}` — "
            + (f"Escalating to Human Officer ({pause_reason})" if pause_reason else "Eligible for Auto-Execution")
        ],
    }


def route_policy_gate(state: FinServeState) -> str:
    if state.get("pause_reason"):
        return "ask_human"
    return "auto_execute"


def human_approval(state: FinServeState) -> dict:
    """Pause execution via LangGraph interrupt() until a human officer approves or rejects."""
    resume_payload = interrupt(
        {
            "intent": state["intent"],
            "amount": state["amount"],
            "currency": state["currency"],
            "overall_risk": state["overall_risk"],
            "pause_reason": state["pause_reason"],
            "checks": state["checks"],
            "risk_flags": state["risk_flags"],
            "draft": state["draft"],
            "audit_score": state["audit_score"],
            "rewrites": state["rewrites"],
        }
    )

    if isinstance(resume_payload, dict):
        action = str(resume_payload.get("action", "reject")).lower()
        note = str(resume_payload.get("note", "")).strip()
    else:
        action = str(resume_payload).lower()
        note = ""

    return {
        "human_decision": action,
        "reviewer_note": note,
        "trace": [
            f"👤 **Human Officer Decision**: `{action.upper()}`"
            + (f" (Note: {note})" if note else "")
        ],
    }


def route_after_human(state: FinServeState) -> str:
    if state.get("human_decision") == "approve":
        return "execute_action"
    return "reject_action"


def execute_action(state: FinServeState) -> dict:
    """Finalize and record the approved financial service action."""
    money_str = _format_money(state["amount"], state["currency"]) if state["amount"] > 0 else "request"
    action_labels = {
        "loan_credit": f"Credit/Loan facility for {money_str} approved & queued for disbursement",
        "dispute_chargeback": f"Dispute settlement / provisional credit of {money_str} executed",
        "wealth_transfer": f"Treasury / wealth instruction for {money_str} authorized & released",
    }
    outcome = action_labels.get(state["intent"], f"Financial service action for {money_str} executed.")
    if state.get("human_decision") == "approve":
        outcome = f"✅ Supervisor Approved — {outcome}."
    else:
        outcome = f"⚡ Auto-Executed (within policy) — {outcome}."

    note_block = f"\n\n**Officer Note:** {state['reviewer_note']}" if state.get("reviewer_note") else ""
    final_msg = f"{state['draft']}\n\n---\n**Status:** {outcome}{note_block}"

    return {
        "outcome": outcome,
        "messages": [AIMessage(content=final_msg)],
        "trace": [f"✅ **Executed**: {outcome}"],
    }


def reject_action(state: FinServeState) -> dict:
    """Handle human rejection / escalation hold cleanly."""
    money_str = _format_money(state["amount"], state["currency"]) if state["amount"] > 0 else "request"
    outcome = f"🛑 Declined / Placed on Compliance Hold for {money_str} after officer review."
    note_block = f"\n\n**Officer Note:** {state['reviewer_note']}" if state.get("reviewer_note") else ""
    final_msg = (
        f"Thank you for your patience. Following a supervisory compliance review of your "
        f"{state['intent'].replace('_', ' ')} request ({money_str}), this transaction could not be "
        f"approved automatically at this time.{note_block}\n\n"
        f"---\n**Status:** {outcome}"
    )

    return {
        "outcome": outcome,
        "messages": [AIMessage(content=final_msg)],
        "trace": [f"🛑 **Rejected**: {outcome}"],
    }


# ---------------------------------------------------------------------------
# Graph Builder & Checkpointer
# ---------------------------------------------------------------------------

def get_db_path() -> str:
    """Use a writable temp path so SqliteSaver works cleanly both locally and on Streamlit Cloud."""
    return os.path.join(tempfile.gettempdir(), "finserve_langgraph_state.sqlite")


def build_graph(checkpointer=None):
    """Build and compile the FinServe AI LangGraph state machine."""
    builder = StateGraph(FinServeState)

    builder.add_node("intake_triage", intake_triage)
    builder.add_node("fast_advisory_reply", fast_advisory_reply)
    builder.add_node("dispatch_checks", dispatch_checks)
    builder.add_node("compliance_check", compliance_check)
    builder.add_node("credit_liquidity_check", credit_liquidity_check)
    builder.add_node("fraud_risk_check", fraud_risk_check)
    builder.add_node("draft_response", draft_response)
    builder.add_node("audit_response", audit_response)
    builder.add_node("policy_gate", policy_gate)
    builder.add_node("human_approval", human_approval)
    builder.add_node("execute_action", execute_action)
    builder.add_node("reject_action", reject_action)

    builder.add_edge(START, "intake_triage")
    builder.add_conditional_edges(
        "intake_triage",
        route_after_triage,
        {
            "fast_advisory_reply": "fast_advisory_reply",
            "dispatch_checks": "dispatch_checks",
        },
    )
    builder.add_edge("fast_advisory_reply", END)

    # Parallel fan-out
    builder.add_edge("dispatch_checks", "compliance_check")
    builder.add_edge("dispatch_checks", "credit_liquidity_check")
    builder.add_edge("dispatch_checks", "fraud_risk_check")

    # Parallel fan-in
    builder.add_edge("compliance_check", "draft_response")
    builder.add_edge("credit_liquidity_check", "draft_response")
    builder.add_edge("fraud_risk_check", "draft_response")

    # Quality & Compliance rewrite cycle
    builder.add_edge("draft_response", "audit_response")
    builder.add_conditional_edges(
        "audit_response",
        route_after_audit,
        {
            "rewrite": "draft_response",
            "proceed": "policy_gate",
        },
    )

    # Deterministic policy gate & human-in-the-loop
    builder.add_conditional_edges(
        "policy_gate",
        route_policy_gate,
        {
            "ask_human": "human_approval",
            "auto_execute": "execute_action",
        },
    )
    builder.add_conditional_edges(
        "human_approval",
        route_after_human,
        {
            "execute_action": "execute_action",
            "reject_action": "reject_action",
        },
    )
    builder.add_edge("execute_action", END)
    builder.add_edge("reject_action", END)

    if checkpointer is None:
        conn = sqlite3.connect(get_db_path(), check_same_thread=False)
        checkpointer = SqliteSaver(conn)

    return builder.compile(checkpointer=checkpointer)


def run_turn(
    graph,
    thread_id: str,
    user_message: str,
    auto_limit: float = DEFAULT_AUTO_LIMIT,
    pass_mark: int = DEFAULT_PASS_MARK,
    max_rewrites: int = DEFAULT_MAX_REWRITES,
) -> dict:
    """Invoke the graph for a new user chat message in the given thread."""
    config = {"configurable": {"thread_id": thread_id}}
    payload = {
        "messages": [HumanMessage(content=user_message)],
        "user_request": user_message,
        "auto_limit": float(auto_limit),
        "pass_mark": int(pass_mark),
        "max_rewrites": int(max_rewrites),
    }
    return graph.invoke(payload, config)


def resume_turn(graph, thread_id: str, action: str, note: str = "") -> dict:
    """Resume a paused graph from its SqliteSaver checkpoint after human decision."""
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume={"action": action, "note": note}), config)


def get_thread_snapshot(graph, thread_id: str) -> dict:
    """Read current persisted state and pending interrupts for a thread_id."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    values = snapshot.values or {}
    pending_interrupt = None
    if snapshot.tasks:
        for task in snapshot.tasks:
            if getattr(task, "interrupts", None):
                pending_interrupt = task.interrupts[0].value
                break
    return {
        "values": values,
        "next": list(snapshot.next or ()),
        "interrupt": pending_interrupt,
    }


def get_mermaid_syntax(graph) -> str:
    """Return clean Mermaid diagram syntax for rendering in Streamlit."""
    return graph.get_graph().draw_mermaid()


def active_provider() -> str:
    return which_provider()
