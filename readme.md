# 🎫 Support Ticket Triage & Routing System

A fine-tuned transformer that classifies incoming support tickets by **category** and **urgency**, then routes them via a transparent rule-based decision layer — recommending auto-route / escalate / human-review actions, computing a priority score, and matching tickets to the best-skilled available agent. Served via FastAPI + ONNX Runtime, with a Streamlit chat/dashboard frontend, fully containerized with Docker.

**Live pieces:** REST API (`/predict`, `/predict_batch`) · Streamlit chat + dashboard UI · Docker images published to Docker Hub

---

## Why this exists

Manually triaging support tickets — figuring out which team owns an issue and how urgently it needs attention — doesn't scale. This project automates that first-pass decision: a ticket comes in as raw text, and the system outputs a team assignment, urgency level, priority score, and a specific recommended action, without a human reading it first.

## Results at a glance

| Model | Category macro-F1 | Urgency macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.508 | 0.586 |
| Fine-tuned DistilBERT (final, deployed) | **0.665** | **0.725** |
| RoBERTa-base (comparison run) | 0.669 | 0.714 |

- **+15.7 / +13.9 points** over the baseline from fine-tuning
- RoBERTa (2x the parameters) performed **within noise** of DistilBERT — evidence the bottleneck is label ambiguity in the data, not model capacity (see [Findings](#key-findings--decisions)) — so the smaller, faster model was kept for deployment
- Confidence scores are **temperature-calibrated**: Expected Calibration Error reduced by **92%** (category) and **91%** (urgency) — see [Calibration](#5-confidence-calibration)
- Served as ONNX (no PyTorch in the runtime image), verified via a clean `docker pull` + run with zero access to source code

---

## Table of contents
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Key findings & decisions](#key-findings--decisions)
- [API](#api)
- [Decision layer (routing)](#decision-layer-routing)
- [Frontend](#frontend)
- [Running it](#running-it)
- [Project structure](#project-structure)
- [Limitations & v2 roadmap](#limitations--v2-roadmap)

---

## Dataset

[Multilingual Customer Support Tickets](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets) (Kaggle) — real support ticket subject/body text with queue (category) and priority (urgency) labels.

- 28,587 raw rows → **16,338** after filtering to English and cleaning (deduplication, length-outlier removal)
- **Categories (9 → 8 after merge):** Technical Support (4,697), Product Support (3,041), Customer Service (2,382), IT Support (1,919), Billing and Payments (1,581), Returns and Exchanges (812), Service Outages and Maintenance (659), Sales and Pre-Sales (506), *Other/General (578, merged from Human Resources + General Inquiry — both too small individually for a stable test-set F1 estimate)*
- **Urgency:** medium (6,548), high (6,287), low (3,340)

## Pipeline

```
Raw CSV → clean/filter/merge → baseline (TF-IDF+LogReg) → fine-tune DistilBERT
   → quantization (tested, rejected) → calibration → FastAPI + ONNX → Docker
```

1. **Cleaning** (`src/load_and_clean.py`) — language filtering, HTML/URL stripping, dedup, small-class merging
2. **Baseline** (`src/baseline.py`) — TF-IDF + Logistic Regression with class weighting, stratified 70/15/15 split
3. **Fine-tuning** (`src/train.py`, `src/model.py`) — multi-task DistilBERT (shared encoder, two classification heads), custom PyTorch training loop, per-task class-weighted loss, early stopping
4. **Serving prep** (`src/quantize_and_benchmark.py`, `src/calibrate.py`) — ONNX export, quantization benchmarking, temperature scaling
5. **API + decision layer** (`app/`) — FastAPI service, rule-based routing/agent-matching
6. **Frontend** (`dashboard/app.py`) — Streamlit chat + dashboard
7. **Deployment** — Docker, docker-compose, pushed to Docker Hub

---

## Key findings & decisions

Documented here because *why* a decision was made matters as much as the decision itself.

### 1. Label ambiguity between Technical/IT/Product Support (found via EDA, confirmed twice)
Manual inspection of raw ticket text showed near-identical content (e.g. the same "hospital data breach" or "digital campaign failure" scenarios) labeled under different queues. This was confirmed quantitatively:
- **Baseline model:** 26–30% of Technical/IT/Product Support errors were confusions *between these three classes specifically*
- **Fine-tuned DistilBERT:** despite a 13-point overall F1 gain, cross-confusion between these three **barely moved** (24–27%)

**Decision: did not merge these classes.** A much stronger model still couldn't separate them — strong evidence this is a genuine data/labeling limitation, not something more training would fix. Documented rather than hidden, and factored into the routing layer (see below).

### 2. Learning rate tuning (systematic, not guesswork)
| LR | Category F1 | Urgency F1 |
|---|---|---|
| 2e-5 | 0.642 | 0.690 |
| **3e-5** | **0.665** | **0.725** |
| 5e-5 | 0.682 | 0.707 |

3e-5 was chosen over 5e-5 despite 5e-5's slightly higher category score, because 3e-5 showed a smoother, monotonic validation curve with no epoch-to-epoch regressions — a more defensible, stable choice than optimizing for one metric in isolation.

### 3. Architecture comparison: DistilBERT vs RoBERTa
RoBERTa-base (125M params, ~2x DistilBERT) was trained under identical conditions and came out **statistically tied** with DistilBERT (0.669 vs 0.665 category, 0.714 vs 0.725 urgency). Doubling model capacity bought nothing — confirming finding #1 is a real data ceiling. **DistilBERT was kept for deployment**, since it's ~2x faster at equivalent accuracy.

### 4. Quantization: tested, measured, rejected
INT8 dynamic quantization was benchmarked as a serving optimization:

| Metric | FP32 | INT8 |
|---|---|---|
| Model size | 253.3 MB | 63.7 MB (−75%) |
| Mean latency (CPU) | 73.5 ms | 37.3 ms (~2x faster) |
| Category macro-F1 (held-out test) | 0.665 | 0.571 (**−9.4 points**) |

The speed/size gains were real, but INT8 caused an unacceptable accuracy drop — even after applying the standard fixes (`reduce_range`, `per_channel`) for the most common cause (int8 overflow on non-VNNI CPUs). The most likely explanation: the classification heads are small (768×9 and 768×3), and quantization noise is proportionally more damaging to small output layers than to the large encoder matrices it usually targets.

**Decision: shipped FP32 ONNX instead.** Verified mathematically identical to the original PyTorch model (macro-F1 matched exactly, 0.665/0.725) — so no accuracy is lost by serving via ONNX, and 73ms latency is well within budget for an async ticket-triage workload.

### 5. Confidence calibration
Raw softmax confidence is known to be overconfident. Fit via temperature scaling on the held-out validation set (never test — that would leak):

| Task | ECE before (T=1) | ECE after | Temperature |
|---|---|---|---|
| Category | 0.208 | 0.017 | 2.186 |
| Urgency | 0.179 | 0.016 | 3.214 |

Both temperatures > 1 confirm the model was overconfident (the well-documented default behavior of modern neural nets). This directly improves the reliability of the routing layer's confidence-based decisions (below).

---

## API

FastAPI service, served via ONNX Runtime (no PyTorch in the runtime image).

| Endpoint | Description |
|---|---|
| `POST /predict` | Classify a single ticket |
| `POST /predict_batch` | Classify up to 64 tickets in one call |
| `GET /health` | Liveness check |

**Example response:**
```json
{
  "category": "IT Support",
  "category_confidence": 0.87,
  "urgency": "high",
  "urgency_confidence": 0.91,
  "priority_score": 97,
  "recommended_action": "Escalate to IT Support",
  "required_skills": ["VPN", "Active Directory", "Network troubleshooting"],
  "matched_agent": {
    "agent_name": "Priya N.",
    "team": "IT Support",
    "matched_skills": ["VPN", "Active Directory", "Network troubleshooting"],
    "current_load": 3
  }
}
```

Includes input validation (length limits, blank-text rejection, batch-size caps), structured logging (latency + prediction per request), and 20 passing tests (`tests/test_api.py`, `tests/test_routing.py`) covering valid/invalid input, edge cases, and the routing logic in isolation.

## Decision layer (routing)

`app/routing.py` — a **transparent, rule-based** layer on top of the model's predictions. Deliberately *not* a learned model: there's no historical ground truth (real agent decisions/outcomes) in this dataset to train one on, and training a model to imitate hand-written rules would just be an opaque way of re-implementing them. Kept separate from the ML inference code since business rules like escalation thresholds change far more often than a trained model should.

- **Priority score (0–100):** combines predicted urgency + the model's (calibrated) confidence in it
- **Recommended action:** `Human review` if category confidence < 0.50 (directly leverages finding #1 — if the model itself is unsure which team owns the ticket, don't auto-route it), `Escalate` if urgency is high, otherwise `Auto-route`
- **Skill matching:** maps each category to required skills, matches against a mock agent roster by skill overlap + current workload

## Frontend

Streamlit app (`dashboard/app.py`), two views:
- **Chat** — type a ticket like a message, get a conversational classification reply
- **Dashboard** — paste a ticket, see the full structured breakdown (category, urgency, priority, recommended action, required skills, matched agent) as a styled card

---

## Running it

### Option A — Docker (recommended, no local Python setup needed)
```bash
docker-compose up --build
```
- API: `http://localhost:8000/docs`
- Dashboard: `http://localhost:8501`

Or pull the published images directly:
```bash
docker run -p 8000:8000 tanishvenpure/ticket-triage-api:latest
docker run -p 8501:8501 -e API_URL=http://host.docker.internal:8000 tanishvenpure/ticket-triage-dashboard:latest
```

### Option B — Local dev
```bash
pip install -r app/requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000     # terminal 1
streamlit run dashboard/app.py                        # terminal 2
```

### Running tests
```bash
pytest tests/ -v
```

### Reproducing the training pipeline
```bash
python src/load_and_clean.py
python src/baseline.py
python src/train.py                    # fine-tune DistilBERT
python src/quantize_and_benchmark.py   # ONNX export + quantization benchmark
python src/calibrate.py                # temperature scaling
python src/check_quantized_accuracy.py # accuracy comparison, FP32 vs INT8
```

---

## Project structure

```
ticket-triage/
├── app/                    # FastAPI service
│   ├── main.py             #   endpoints, validation, logging
│   ├── inference.py        #   ONNX model wrapper, calibrated confidence
│   └── routing.py          #   priority scoring, action recs, agent matching
├── dashboard/
│   └── app.py               # Streamlit chat + dashboard UI
├── src/                    # training & data pipeline (not shipped in Docker image)
│   ├── load_and_clean.py
│   ├── baseline.py
│   ├── model.py / dataset.py / train.py
│   ├── quantize_and_benchmark.py
│   ├── check_quantized_accuracy.py
│   └── calibrate.py
├── tests/
│   ├── test_api.py
│   └── test_routing.py
├── models/                  # ONNX model + label encoders (gitignored — large files)
├── results/                 # metrics, confusion matrices, calibration.json
├── Dockerfile               # API image (multi-stage, no PyTorch)
├── Dockerfile.dashboard     # Streamlit image
└── docker-compose.yml
```

---

## Limitations & v2 roadmap

- **`recommended_action` is rule-based, not learned** — this dataset has no historical outcome data (did a human actually escalate this ticket?) to train on. A v2 would learn these thresholds from real agent decisions/SLA data once available.
- **Technical/IT/Product Support ambiguity is a data limitation**, not a modeling one (see Finding #1) — a v2 might restructure the label space (e.g., hierarchical classification: coarse team first, then sub-team) or revisit the source labeling.
- **Agent roster is mocked** — a real deployment would pull live agent availability/skills from an HR or workforce-management system.
- **Single train/val/test split** — a v2 would use k-fold cross-validation for tighter confidence intervals on the reported metrics.