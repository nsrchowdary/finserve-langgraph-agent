"""FinServe AI — Streamlit Chatbot & Underwriting Workbench.

Run locally:
    uv run streamlit run streamlit_app.py

Deploy on Streamlit Community Cloud:
    Main file path: streamlit_app.py
    Add GROQ_API_KEY (or DEEPSEEK_API_KEY) in Streamlit Cloud App Settings -> Secrets.
"""

from __future__ import annotations

import os
import html
import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import HumanMessage

from finance_agent import (
    DEFAULT_AUTO_LIMIT,
    DEFAULT_MAX_REWRITES,
    DEFAULT_PASS_MARK,
    active_provider,
    build_graph,
    get_mermaid_syntax,
    get_thread_snapshot,
    resume_turn,
    run_turn,
)


st.set_page_config(
    page_title="FinServe AI | Financial Services Agent",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Secrets & Graph Initialization
# ---------------------------------------------------------------------------

def sync_secrets_to_env() -> None:
    """Propagate Streamlit secrets.toml values into environment variables if not already set."""
    for key in ("GROQ_API_KEY", "DEEPSEEK_API_KEY"):
        if not os.getenv(key, "").strip():
            try:
                if key in st.secrets and str(st.secrets[key]).strip():
                    os.environ[key] = str(st.secrets[key]).strip()
            except Exception:
                pass


@st.cache_resource
def get_agent_graph():
    """Compile the LangGraph workflow once per server process with SqliteSaver."""
    return build_graph()


def render_mermaid(mermaid_code: str, height: int = 560) -> None:
    """Render LangGraph Mermaid topology natively inside Streamlit."""
    escaped = html.escape(mermaid_code)
    html_doc = f"""
    <html>
      <head>
        <style>
          body {{
            margin: 0;
            padding: 12px;
            background: #ffffff;
            display: flex;
            justify-content: center;
            font-family: system-ui, -apple-system, sans-serif;
          }}
          .mermaid svg {{
            max-width: 100%;
            height: auto;
          }}
        </style>
      </head>
      <body>
        <pre class="mermaid">{escaped}</pre>
        <script type="module">
          import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
          mermaid.initialize({{ startOnLoad: true, theme: 'default' }});
        </script>
      </body>
    </html>
    """
    components.html(html_doc, height=height, scrolling=True)


def render_parallel_checks(checks: list[dict]) -> None:
    """Display the 3 parallel analyst outputs side by side."""
    if not checks:
        return
    cols = st.columns(len(checks))
    badge_map = {"PASS": "🟢 PASS", "WARN": "🟡 WARN", "FAIL": "🔴 FAIL"}
    for col, chk in zip(cols, checks):
        with col:
            badge = badge_map.get(chk.get("status", "PASS"), chk.get("status", ""))
            with st.container(border=True):
                st.markdown(f"**{chk.get('agent', 'Analyst')}**")
                st.caption(f"{badge} · Score: **{chk.get('score', 0)}/100** · {chk.get('duration_s', 0)}s")
                st.write(chk.get("summary", ""))


def init_session_state() -> None:
    if "threads" not in st.session_state:
        st.session_state.threads = ["case-1"]
    if "active_thread" not in st.session_state:
        st.session_state.active_thread = "case-1"
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = None


sync_secrets_to_env()
init_session_state()
graph = get_agent_graph()


# ---------------------------------------------------------------------------
# Sidebar: Configuration, Sessions & Quick Scenarios
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🏦 FinServe AI")
    st.caption("Service Domain · Finance Sub-Domain")

    provider = active_provider()
    if provider != "none":
        st.success(f"LLM Ready: **{provider}**")
    else:
        st.error("No LLM API key detected.")
        with st.expander("Add temporary session key", expanded=True):
            groq_in = st.text_input("GROQ_API_KEY", type="password", placeholder="gsk_...")
            ds_in = st.text_input("DEEPSEEK_API_KEY (optional)", type="password", placeholder="sk-...")
            if st.button("Apply Key", use_container_width=True):
                if groq_in.strip():
                    os.environ["GROQ_API_KEY"] = groq_in.strip()
                if ds_in.strip():
                    os.environ["DEEPSEEK_API_KEY"] = ds_in.strip()
                st.rerun()

    st.divider()
    st.subheader("⚖️ Policy & Quality Guardrails")
    auto_limit = st.number_input(
        "Auto-Approval Limit ($ / ₹)",
        min_value=100,
        max_value=500000,
        value=int(DEFAULT_AUTO_LIMIT),
        step=500,
        help="Transactions above this amount pause for mandatory Human Officer approval.",
    )
    pass_mark = st.slider(
        "Compliance QA Pass Mark",
        min_value=5,
        max_value=10,
        value=DEFAULT_PASS_MARK,
        help="Drafts scoring below this loop back for automated rewriting.",
    )
    max_rewrites = st.slider(
        "Max Rewrite Attempts",
        min_value=1,
        max_value=4,
        value=DEFAULT_MAX_REWRITES,
    )

    st.divider()
    st.subheader("🗂️ Client Case Threads")
    if st.button("➕ New Case Thread", use_container_width=True):
        next_idx = len(st.session_state.threads) + 1
        new_id = f"case-{next_idx}"
        while new_id in st.session_state.threads:
            next_idx += 1
            new_id = f"case-{next_idx}"
        st.session_state.threads.append(new_id)
        st.session_state.active_thread = new_id
        st.rerun()

    thread_labels = {}
    for tid in st.session_state.threads:
        snap = get_thread_snapshot(graph, tid)
        if snap["interrupt"] is not None:
            thread_labels[tid] = f"⏸️ {tid} (Awaiting Approval)"
        elif snap["values"].get("messages"):
            thread_labels[tid] = f"💬 {tid}"
        else:
            thread_labels[tid] = f"🆕 {tid}"

    selected_thread = st.radio(
        "Switch active session",
        options=st.session_state.threads,
        index=st.session_state.threads.index(st.session_state.active_thread),
        format_func=lambda t: thread_labels.get(t, t),
    )
    if selected_thread != st.session_state.active_thread:
        st.session_state.active_thread = selected_thread
        st.rerun()

    st.divider()
    st.subheader("⚡ Quick Finance Scenarios")
    demo_prompts = {
        "💬 General Advisory (Fast-Path)": (
            "How do international wire fees and debt-to-income ratio affect a business credit line?"
        ),
        "💳 Small Dispute (Auto-Settle)": (
            "I was double-charged $1,250 for CloudHost invoice #8841 on my corporate card yesterday."
        ),
        "🏛️ Large Loan (Human Approval)": (
            "I earn $9,500/month with $1,400 existing monthly debt and want a $32,000 business expansion loan."
        ),
        "🚨 Unauthorized Wire (High Risk)": (
            "Someone initiated an unauthorized $45,000 wire transfer from my treasury account 10 minutes ago!"
        ),
    }
    for label, prompt_text in demo_prompts.items():
        if st.button(label, use_container_width=True):
            st.session_state.queued_prompt = prompt_text
            st.rerun()


# ---------------------------------------------------------------------------
# Main Workspace Header & Tabs
# ---------------------------------------------------------------------------

current_thread = st.session_state.active_thread
snapshot = get_thread_snapshot(graph, current_thread)
state_values = snapshot["values"]
pending_interrupt = snapshot["interrupt"]

st.markdown(
    f"### 🏦 FinServe AI — Autonomous Financial Services Desk &nbsp; "
    f"<span style='font-size:0.8em;color:#666;'>Thread: <code>{current_thread}</code></span>",
    unsafe_allow_html=True,
)
st.caption(
    "LangGraph Multi-Agent Workflow: AI Intent Routing · 3-Way Parallel Underwriting · "
    "Self-Correcting Compliance QA Loop · SqliteSaver Memory · Human-in-the-Loop Gate"
)

tab_chat, tab_graph = st.tabs(["💬 Financial Concierge Chat", "🗺️ Live Workflow Graph & State"])


# ---------------------------------------------------------------------------
# Tab 1: Chatbot & Human-in-the-Loop Approval
# ---------------------------------------------------------------------------

with tab_chat:
    messages = state_values.get("messages", [])
    if not messages and pending_interrupt is None:
        st.info(
            "👋 Welcome to **FinServe AI**. Ask a financial services question, file a billing dispute, "
            "request a credit facility, or trigger a treasury transfer — or pick a scenario from the sidebar."
        )

    for msg in messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        avatar = "🧑" if role == "user" else "🏦"
        with st.chat_message(role, avatar=avatar):
            st.markdown(str(msg.content))

    # Handle Human-in-the-Loop Interrupt Card
    if pending_interrupt is not None:
        with st.container(border=True):
            st.warning("⏸️ **Supervisor / Compliance Officer Approval Required**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Intent", str(pending_interrupt.get("intent", "")).replace("_", " ").title())
            c2.metric(
                "Amount",
                f"{pending_interrupt.get('currency', 'USD')} {pending_interrupt.get('amount', 0):,.0f}",
            )
            c3.metric("Overall Risk", str(pending_interrupt.get("overall_risk", "MEDIUM")))
            c4.metric(
                "QA Audit Score",
                f"{pending_interrupt.get('audit_score', 0)}/10",
                delta=f"{pending_interrupt.get('rewrites', 1)} draft(s)",
            )

            st.markdown(f"**Escalation Trigger:** {pending_interrupt.get('pause_reason', '')}")
            if pending_interrupt.get("risk_flags"):
                st.markdown("**Risk Flags:** " + " | ".join(pending_interrupt["risk_flags"]))

            st.markdown("##### Parallel Analyst Checks")
            render_parallel_checks(pending_interrupt.get("checks", []))

            st.markdown("##### Proposed Client Response (QA Audited)")
            st.info(pending_interrupt.get("draft", ""))

            officer_note = st.text_input(
                "Officer Review Note (optional)",
                placeholder="e.g., Approved with standard KYC verification / Hold pending callback",
                key=f"note_{current_thread}",
            )
            b_col1, b_col2, _ = st.columns([1, 1, 2])
            if b_col1.button("✅ Approve & Execute", type="primary", use_container_width=True):
                with st.spinner("Resuming LangGraph checkpoint from human approval..."):
                    resume_turn(graph, current_thread, action="approve", note=officer_note)
                st.rerun()
            if b_col2.button("🛑 Reject / Place Hold", use_container_width=True):
                with st.spinner("Resuming LangGraph checkpoint with rejection..."):
                    resume_turn(graph, current_thread, action="reject", note=officer_note)
                st.rerun()

    # Show execution telemetry for the latest turn
    trace_steps = state_values.get("trace", [])
    latest_checks = state_values.get("checks", [])
    if trace_steps:
        with st.expander("🔎 Latest Turn Execution Trace & Parallel Findings", expanded=(pending_interrupt is None)):
            if state_values.get("intent"):
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Routed Intent", state_values.get("intent", "").replace("_", " ").title())
                m2.metric("Risk Rating", state_values.get("overall_risk", "LOW"))
                m3.metric("QA Score", f"{state_values.get('audit_score', '-')}/10" if state_values.get("audit_score") else "Fast-Path")
                m4.metric("Draft Iterations", str(state_values.get("rewrites", 0)))
            if latest_checks:
                render_parallel_checks(latest_checks)
                st.divider()
            for step in trace_steps:
                st.markdown(f"- {step}")

    # Chat Input (process queued demo prompt OR user chat input)
    prompt_to_run = st.session_state.queued_prompt
    if prompt_to_run:
        st.session_state.queued_prompt = None

    user_input = st.chat_input(
        "Resolve the pending approval above before sending a new message..."
        if pending_interrupt is not None
        else "Ask a finance question, request a loan, dispute a charge, or send a wire...",
        disabled=(pending_interrupt is not None),
    )

    final_prompt = prompt_to_run or user_input
    if final_prompt:
        if active_provider() == "none":
            st.error("Please configure GROQ_API_KEY or DEEPSEEK_API_KEY in secrets or the sidebar first.")
        elif pending_interrupt is not None:
            st.warning("This thread is paused awaiting human approval. Please Approve or Reject above first.")
        else:
            with st.chat_message("user", avatar="🧑"):
                st.markdown(final_prompt)
            with st.spinner("Running LangGraph Financial Services workflow..."):
                run_turn(
                    graph,
                    thread_id=current_thread,
                    user_message=final_prompt,
                    auto_limit=auto_limit,
                    pass_mark=pass_mark,
                    max_rewrites=max_rewrites,
                )
            st.rerun()


# ---------------------------------------------------------------------------
# Tab 2: Live Workflow Graph & State Inspector
# ---------------------------------------------------------------------------

with tab_graph:
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("LangGraph Topology")
        mermaid_src = get_mermaid_syntax(graph)
        render_mermaid(mermaid_src, height=580)
        with st.expander("View Mermaid Source"):
            st.code(mermaid_src, language="mermaid")

    with col_right:
        st.subheader("Persisted Checkpoint State")
        st.caption(f"Backed by `SqliteSaver` (`thread_id='{current_thread}'`)")
        inspect_payload = {
            "next_nodes": snapshot["next"],
            "intent": state_values.get("intent"),
            "amount": state_values.get("amount"),
            "currency": state_values.get("currency"),
            "urgency": state_values.get("urgency"),
            "overall_risk": state_values.get("overall_risk"),
            "audit_score": state_values.get("audit_score"),
            "rewrites": state_values.get("rewrites"),
            "human_decision": state_values.get("human_decision"),
            "outcome": state_values.get("outcome"),
            "checks": state_values.get("checks"),
            "risk_flags": state_values.get("risk_flags"),
        }
        st.json(inspect_payload)
