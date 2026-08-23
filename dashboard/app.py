"""
Streamlit frontend for the support ticket triage API.

Two views, picked via tabs:
  - Chat: type a ticket like a message, get a conversational response back
  - Dashboard: paste a ticket, see the full structured breakdown
    (category, urgency, priority score, recommended action, required skills,
    matched agent) all at once — better for demoing the full decision pipeline.

Run locally (API must already be running separately):
    streamlit run dashboard/app.py

In Docker, API_URL is set via environment variable to reach the api service
by its container name instead of localhost.
"""

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Ticket Triage", page_icon="🎫", layout="wide")

# ---------- Design system ----------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&display=swap');

:root {
    --bg: #F7F8FA;
    --surface: #FFFFFF;
    --border: #E4E7EC;
    --ink: #111827;
    --ink-muted: #6B7280;
    --accent: #0F766E;
    --accent-soft: #ECFDF5;
    --priority-high: #DC2626;
    --priority-high-bg: #FEF2F2;
    --priority-medium: #D97706;
    --priority-medium-bg: #FFFBEB;
    --priority-low: #059669;
    --priority-low-bg: #ECFDF5;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: var(--bg); }

/* Header */
.triage-header h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 2.1rem;
    color: var(--ink);
    margin-bottom: 0.15rem;
    letter-spacing: -0.02em;
}
.triage-header p {
    color: var(--ink-muted);
    font-size: 0.95rem;
    margin-top: 0;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] {
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    color: var(--ink-muted);
    padding: 10px 4px;
}
.stTabs [aria-selected="true"] { color: var(--accent) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent) !important; }

/* Buttons */
.stButton>button {
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.55rem 1.4rem;
    transition: opacity 0.15s ease;
}
.stButton>button:hover { opacity: 0.88; background: var(--accent); color: white; }

/* Text area */
.stTextArea textarea {
    border-radius: 10px;
    border: 1px solid var(--border);
    font-size: 0.95rem;
}

/* ---- Custom ticket card ---- */
.ticket-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 5px solid var(--card-accent, var(--accent));
    border-radius: 12px;
    padding: 24px 28px;
    margin-top: 1.2rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

.priority-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 4px 12px;
    border-radius: 100px;
    background: var(--badge-bg, var(--accent-soft));
    color: var(--badge-color, var(--accent));
}

.tag-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }
.tag-pill {
    font-size: 0.82rem;
    font-weight: 500;
    padding: 5px 12px;
    border-radius: 100px;
    background: #F3F4F6;
    color: var(--ink);
    border: 1px solid var(--border);
}

.field-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 6px;
    margin-top: 18px;
}

.result-headline {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 1.4rem;
    color: var(--ink);
    margin: 2px 0 2px 0;
}
.result-sub { color: var(--ink-muted); font-size: 0.88rem; }

.action-box {
    background: #F9FAFB;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    font-weight: 600;
    color: var(--ink);
    margin-top: 4px;
}

.agent-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    margin-top: 4px;
}
.agent-name { font-weight: 700; color: var(--ink); font-family: 'Space Grotesk', sans-serif; }
.agent-meta { color: var(--ink-muted); font-size: 0.85rem; margin-top: 2px; }
.load-bar-bg { background: #F3F4F6; border-radius: 100px; height: 6px; margin-top: 8px; overflow: hidden; }
.load-bar-fill { background: var(--accent); height: 100%; border-radius: 100px; }
</style>
""", unsafe_allow_html=True)


def priority_visuals(score: int) -> dict:
    if score >= 75:
        return {"label": "HIGH", "css": "--card-accent:var(--priority-high); --badge-bg:var(--priority-high-bg); --badge-color:var(--priority-high);", "dot": "●"}
    if score >= 45:
        return {"label": "MEDIUM", "css": "--card-accent:var(--priority-medium); --badge-bg:var(--priority-medium-bg); --badge-color:var(--priority-medium);", "dot": "●"}
    return {"label": "LOW", "css": "--card-accent:var(--priority-low); --badge-bg:var(--priority-low-bg); --badge-color:var(--priority-low);", "dot": "●"}


def call_predict(text: str) -> dict | None:
    try:
        response = requests.post(f"{API_URL}/predict", json={"text": text}, timeout=15)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Couldn't reach the triage API: {e}")
        return None


# ---------- Layout ----------

st.markdown("""
<div class="triage-header">
<h1>🎫 Ticket Triage</h1>
<p>Fine-tuned DistilBERT classifier + rule-based routing · served via FastAPI/ONNX</p>
</div>
""", unsafe_allow_html=True)

tab_chat, tab_dashboard = st.tabs(["💬 Chat", "📊 Dashboard"])


# ---------- Chat tab ----------

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Describe your issue, like you're submitting a ticket...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Classifying..."):
                result = call_predict(user_input)

            if result:
                pv = priority_visuals(result["priority_score"])
                agent_line = ""
                if result["matched_agent"]:
                    agent_line = f"\n\n👤 Best-matched agent: **{result['matched_agent']['agent_name']}** ({result['matched_agent']['team']})"

                reply = (
                    f"Classified as **{result['category']}** "
                    f"({result['category_confidence']*100:.0f}% confidence), "
                    f"urgency **{result['urgency']}** ({result['urgency_confidence']*100:.0f}% confidence).\n\n"
                    f"**{pv['dot']} Priority: {pv['label']} ({result['priority_score']}/100)**\n\n"
                    f"➡️ {result['recommended_action']}"
                    f"{agent_line}"
                )
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "Sorry, I couldn't reach the triage service just now.",
                })

    if st.session_state.messages:
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()


# ---------- Dashboard tab ----------

with tab_dashboard:
    st.subheader("Analyze a ticket")

    ticket_text = st.text_area(
        "Ticket text",
        placeholder="e.g. Users report recurring system performance issues during peak hours...",
        height=120,
    )

    if st.button("Analyze ticket", type="primary"):
        if not ticket_text.strip():
            st.warning("Enter some ticket text first.")
        else:
            with st.spinner("Running classification + routing..."):
                result = call_predict(ticket_text)

            if result:
                pv = priority_visuals(result["priority_score"])
                agent = result["matched_agent"]

                skills_html = "".join(
                    f'<span class="tag-pill">{s}</span>' for s in result["required_skills"]
                )

                if agent:
                    load_pct = min(100, agent["current_load"] * 10)
                    matched_html = "".join(
                        f'<span class="tag-pill">{s}</span>' for s in agent["matched_skills"]
                    )
                    agent_html = (
                        '<div class="field-label">Matched agent</div>'
                        '<div class="agent-card">'
                        f'<div class="agent-name">{agent["agent_name"]}</div>'
                        f'<div class="agent-meta">{agent["team"]} · {agent["current_load"]} open tickets</div>'
                        f'<div class="load-bar-bg"><div class="load-bar-fill" style="width:{load_pct}%"></div></div>'
                        f'<div class="tag-row" style="margin-top:10px;">{matched_html}</div>'
                        '</div>'
                    )
                else:
                    agent_html = (
                        '<div class="field-label">Matched agent</div>'
                        '<div class="result-sub">No agent found for this category.</div>'
                    )

                # IMPORTANT: no leading whitespace on any line here — Streamlit's
                # markdown parser treats indented lines as a code block and will
                # print the raw HTML as text instead of rendering it.
                card_html = (
                    f'<div class="ticket-card" style="{pv["css"]}">'
                    '<div style="display:flex; justify-content:space-between; align-items:flex-start;">'
                    '<div>'
                    f'<div class="result-headline">{result["category"]}</div>'
                    f'<div class="result-sub">{result["category_confidence"]*100:.0f}% confidence &nbsp;·&nbsp; '
                    f'urgency: {result["urgency"]} ({result["urgency_confidence"]*100:.0f}%)</div>'
                    '</div>'
                    f'<span class="priority-badge">{pv["dot"]} {pv["label"]} · {result["priority_score"]}/100</span>'
                    '</div>'
                    '<div class="field-label">Recommended action</div>'
                    f'<div class="action-box">{result["recommended_action"]}</div>'
                    '<div class="field-label">Required skills</div>'
                    f'<div class="tag-row">{skills_html}</div>'
                    f'{agent_html}'
                    '</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

                with st.expander("Raw API response"):
                    st.json(result)

    st.markdown("---")
    st.caption(
        "Priority score and recommended action are produced by a transparent, "
        "rule-based decision layer on top of the model's predictions — not a "
        "learned model. See project README for details."
    )