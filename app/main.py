"""
FastAPI service for the support ticket triage model.

Endpoints:
    POST /predict        - classify a single ticket
    POST /predict_batch   - classify a list of tickets
    GET  /health          - liveness check

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000

Docs (Swagger UI) once running:
    http://localhost:8000/docs
"""

import logging
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.inference import classifier_service
from app.routing import get_ticket_routing

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ticket-triage")

app = FastAPI(
    title="Support Ticket Triage API",
    description="Classifies support tickets by category and urgency using a fine-tuned DistilBERT model.",
    version="1.0.0",
)

MAX_TEXT_LENGTH = 5000       # reject absurdly long input before it hits the model
MAX_BATCH_SIZE = 64          # cap batch size to keep latency/memory predictable


# ---------- Request / response schemas ----------

class TicketRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, description="Ticket subject + body text")

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank or whitespace-only")
        return v


class TicketBatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)

    @field_validator("texts")
    @classmethod
    def texts_not_blank(cls, v: list[str]) -> list[str]:
        for t in v:
            if not t.strip():
                raise ValueError("all texts must be non-blank")
            if len(t) > MAX_TEXT_LENGTH:
                raise ValueError(f"each text must be <= {MAX_TEXT_LENGTH} characters")
        return v


class MatchedAgent(BaseModel):
    agent_name: str
    team: str
    matched_skills: list[str]
    current_load: int


class PredictionResponse(BaseModel):
    category: str
    category_confidence: float
    urgency: str
    urgency_confidence: float
    priority_score: int
    recommended_action: str
    required_skills: list[str]
    matched_agent: MatchedAgent | None


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


# ---------- Endpoints ----------

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=classifier_service is not None)


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TicketRequest):
    start = time.perf_counter()
    try:
        result = classifier_service.predict([request.text])[0]
        routing = get_ticket_routing(
            category=result["category"],
            category_confidence=result["category_confidence"],
            urgency=result["urgency"],
            urgency_confidence=result["urgency_confidence"],
        )
        result.update(routing)
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from e

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        f"POST /predict | {elapsed_ms:.1f}ms | category={result['category']} "
        f"urgency={result['urgency']} action={result['recommended_action']}"
    )
    return PredictionResponse(**result)


@app.post("/predict_batch", response_model=BatchPredictionResponse)
def predict_batch(request: TicketBatchRequest):
    start = time.perf_counter()
    try:
        results = classifier_service.predict(request.texts)
        for result in results:
            routing = get_ticket_routing(
                category=result["category"],
                category_confidence=result["category_confidence"],
                urgency=result["urgency"],
                urgency_confidence=result["urgency_confidence"],
            )
            result.update(routing)
    except Exception as e:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Batch prediction failed") from e

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(f"POST /predict_batch | n={len(request.texts)} | {elapsed_ms:.1f}ms | {elapsed_ms/len(request.texts):.1f}ms/item")
    return BatchPredictionResponse(predictions=[PredictionResponse(**r) for r in results])