"""
Unit tests for app/routing.py — pure business logic, no model or API involved.

Run:
    pytest tests/test_routing.py -v
"""

from app.routing import (
    compute_priority_score,
    recommend_action,
    match_agent,
    get_ticket_routing,
    LOW_CONFIDENCE_THRESHOLD,
)


def test_priority_score_high_urgency_high_confidence():
    score = compute_priority_score("high", urgency_confidence=0.95)
    assert score > 85  # base 85 + positive confidence adjustment


def test_priority_score_low_urgency_low_confidence():
    score = compute_priority_score("low", urgency_confidence=0.55)
    assert score < 30


def test_priority_score_bounded_0_to_100():
    for urgency in ["low", "medium", "high"]:
        for conf in [0.0, 0.5, 1.0]:
            score = compute_priority_score(urgency, conf)
            assert 0 <= score <= 100


def test_recommend_action_low_confidence_forces_human_review():
    action = recommend_action(
        category="Technical Support",
        category_confidence=LOW_CONFIDENCE_THRESHOLD - 0.01,
        urgency="low",
    )
    assert "Human review" in action


def test_recommend_action_high_urgency_confident_escalates():
    action = recommend_action(
        category="IT Support", category_confidence=0.9, urgency="high"
    )
    assert action == "Escalate to IT Support"


def test_recommend_action_medium_urgency_confident_auto_routes():
    action = recommend_action(
        category="Billing and Payments", category_confidence=0.9, urgency="medium"
    )
    assert action == "Auto-route to Billing and Payments"


def test_match_agent_returns_agent_in_correct_team():
    agent = match_agent("IT Support")
    assert agent is not None
    assert agent["team"] == "IT Support"
    assert len(agent["matched_skills"]) > 0


def test_match_agent_unknown_category_returns_none():
    agent = match_agent("Nonexistent Category")
    assert agent is None


def test_get_ticket_routing_returns_all_fields():
    result = get_ticket_routing(
        category="Technical Support",
        category_confidence=0.8,
        urgency="high",
        urgency_confidence=0.85,
    )
    assert set(result.keys()) == {
        "priority_score", "recommended_action", "required_skills", "matched_agent"
    }
    assert result["recommended_action"] == "Escalate to Technical Support"