"""
Post-prediction decision layer: recommended action, priority score, and
skill-based agent routing.

This is intentionally NOT a model — it's a transparent, rule-based layer on
top of the classifier's output. Keeping it separate from inference.py matters:
the classifier's job is "what is this ticket," this module's job is "what do
we do about it." Business rules like escalation thresholds change far more
often than a trained model should, so they're kept easy to read and edit here.

v2 idea: replace the hand-tuned thresholds below with values learned from
historical ticket resolution/SLA data once that's available.
"""

from dataclasses import dataclass


# ---------- Category -> required skills ----------

CATEGORY_SKILLS: dict[str, list[str]] = {
    "Technical Support": ["Debugging", "API integration", "Software troubleshooting"],
    "IT Support": ["VPN", "Active Directory", "Network troubleshooting"],
    "Product Support": ["Product knowledge", "Feature configuration", "Onboarding"],
    "Billing and Payments": ["Billing systems", "Payment gateways", "Invoicing"],
    "Customer Service": ["Communication", "Conflict resolution", "CRM tools"],
    "Returns and Exchanges": ["Order management", "Refund processing", "Inventory systems"],
    "Sales and Pre-Sales": ["Product demos", "Pricing", "CRM tools"],
    "Service Outages and Maintenance": ["Incident management", "Infrastructure", "Monitoring tools"],
    "Other/General": ["General support", "Triage"],
}


# ---------- Mock agent roster ----------
# In a real system this would come from a database / HR system. Hardcoded
# here since agent management is out of scope for this project — the point
# is to demonstrate the matching logic, not build a full roster admin tool.

@dataclass
class Agent:
    name: str
    team: str
    skills: list[str]
    current_load: int  # number of open tickets currently assigned


AGENTS: list[Agent] = [
    Agent("Priya N.", "IT Support", ["VPN", "Active Directory", "Network troubleshooting"], current_load=3),
    Agent("Sam O.", "IT Support", ["VPN", "Network troubleshooting", "Monitoring tools"], current_load=7),
    Agent("Alex R.", "Technical Support", ["Debugging", "API integration", "Software troubleshooting"], current_load=5),
    Agent("Jordan K.", "Technical Support", ["Debugging", "Software troubleshooting"], current_load=2),
    Agent("Morgan T.", "Product Support", ["Product knowledge", "Onboarding", "Feature configuration"], current_load=4),
    Agent("Casey L.", "Billing and Payments", ["Billing systems", "Invoicing", "Payment gateways"], current_load=6),
    Agent("Riley P.", "Customer Service", ["Communication", "Conflict resolution", "CRM tools"], current_load=3),
    Agent("Devon W.", "Returns and Exchanges", ["Order management", "Refund processing"], current_load=1),
    Agent("Taylor S.", "Sales and Pre-Sales", ["Product demos", "Pricing", "CRM tools"], current_load=2),
    Agent("Jamie B.", "Service Outages and Maintenance", ["Incident management", "Infrastructure", "Monitoring tools"], current_load=4),
]


# ---------- Priority scoring ----------

_URGENCY_BASE_SCORE = {"low": 20, "medium": 55, "high": 85}

# Below this category confidence, the model itself is unsure — treat that
# uncertainty as a signal worth a human's attention regardless of urgency.
LOW_CONFIDENCE_THRESHOLD = 0.50
HIGH_CONFIDENCE_THRESHOLD = 0.75


def compute_priority_score(urgency: str, urgency_confidence: float) -> int:
    """0-100 score combining predicted urgency and the model's confidence in it.
    Higher urgency + higher confidence -> higher score."""
    base = _URGENCY_BASE_SCORE.get(urgency, 50)
    # Confidence above/below 0.5 nudges the score up/down by up to 15 points
    confidence_adjustment = (urgency_confidence - 0.5) * 30
    score = base + confidence_adjustment
    return int(round(max(0, min(100, score))))


def recommend_action(category: str, category_confidence: float, urgency: str) -> str:
    """Decide whether a ticket should be auto-routed, escalated, or sent for
    human review, based on model confidence and predicted urgency.

    Rules (in priority order):
      1. Low category confidence -> Human review. If the model itself is
         unsure which team should own this, don't auto-route it — this
         directly addresses the Technical/IT/Product ambiguity found in EDA.
      2. High urgency (and confident prediction) -> Escalate to the predicted team.
      3. Otherwise -> Auto-route to the predicted team.
    """
    if category_confidence < LOW_CONFIDENCE_THRESHOLD:
        return "Human review (low model confidence)"

    if urgency == "high":
        return f"Escalate to {category}"

    return f"Auto-route to {category}"


# ---------- Agent matching ----------

def match_agent(category: str) -> dict | None:
    """Find the best available agent for a category: highest skill overlap
    with the category's required skills, tie-broken by lowest current load
    (simple load balancing)."""
    required_skills = CATEGORY_SKILLS.get(category, [])
    if not required_skills:
        return None

    candidates = [a for a in AGENTS if a.team == category]
    if not candidates:
        return None

    def overlap_score(agent: Agent) -> int:
        return len(set(agent.skills) & set(required_skills))

    best = sorted(candidates, key=lambda a: (-overlap_score(a), a.current_load))[0]

    return {
        "agent_name": best.name,
        "team": best.team,
        "matched_skills": sorted(set(best.skills) & set(required_skills)),
        "current_load": best.current_load,
    }


def get_ticket_routing(category: str, category_confidence: float,
                        urgency: str, urgency_confidence: float) -> dict:
    """Single entry point combining all three pieces: priority score,
    recommended action, required skills, and best-matched agent."""
    priority_score = compute_priority_score(urgency, urgency_confidence)
    action = recommend_action(category, category_confidence, urgency)
    required_skills = CATEGORY_SKILLS.get(category, [])
    agent = match_agent(category)

    return {
        "priority_score": priority_score,
        "recommended_action": action,
        "required_skills": required_skills,
        "matched_agent": agent,
    }