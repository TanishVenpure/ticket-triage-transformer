"""
Tests for the ticket triage API. Uses FastAPI's TestClient, which loads the
real ONNX model (no mocking) — so these also serve as an integration check
that the model files are present and loadable.

Run:
    pytest tests/test_api.py -v
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_valid_input():
    response = client.post("/predict", json={
        "text": "My invoice shows an incorrect charge and I need this refunded immediately."
    })
    assert response.status_code == 200
    data = response.json()
    assert "category" in data
    assert "urgency" in data
    assert 0.0 <= data["category_confidence"] <= 1.0
    assert 0.0 <= data["urgency_confidence"] <= 1.0
    # routing fields
    assert 0 <= data["priority_score"] <= 100
    assert isinstance(data["recommended_action"], str)
    assert isinstance(data["required_skills"], list)
    # matched_agent may be None only if the predicted category has no roster entry
    if data["matched_agent"] is not None:
        assert "agent_name" in data["matched_agent"]
        assert "matched_skills" in data["matched_agent"]


def test_predict_empty_string():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422  # pydantic validation error


def test_predict_whitespace_only():
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422


def test_predict_missing_field():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_very_long_text():
    long_text = "This is a ticket. " * 2000  # well over MAX_TEXT_LENGTH
    response = client.post("/predict", json={"text": long_text})
    assert response.status_code == 422


def test_predict_malformed_json():
    response = client.post(
        "/predict",
        data="not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_predict_batch_valid():
    response = client.post("/predict_batch", json={
        "texts": [
            "The app crashes every time I try to export a PDF report.",
            "I would like to cancel my subscription and get a refund.",
            "Can you tell me more about your enterprise pricing plans?",
        ]
    })
    assert response.status_code == 200
    data = response.json()
    assert len(data["predictions"]) == 3
    for pred in data["predictions"]:
        assert "category" in pred
        assert "urgency" in pred


def test_predict_batch_empty_list():
    response = client.post("/predict_batch", json={"texts": []})
    assert response.status_code == 422


def test_predict_batch_exceeds_max_size():
    texts = ["Sample ticket text."] * 100  # over MAX_BATCH_SIZE (64)
    response = client.post("/predict_batch", json={"texts": texts})
    assert response.status_code == 422


def test_predict_batch_contains_blank():
    response = client.post("/predict_batch", json={
        "texts": ["A valid ticket description.", "   "]
    })
    assert response.status_code == 422