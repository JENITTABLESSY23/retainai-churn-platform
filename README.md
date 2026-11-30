# RetainAI — End-to-End AI Customer Churn Prediction Platform

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Pytest-74%20Passed-brightgreen.svg)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **RetainAI** is a production-ready, containerized Customer Churn Prediction & Retention Analytics platform designed to bridge machine learning model experimentation and production MLOps engineering. It couples an educational logistic regression inference core with a strictly validated FastAPI REST backend, a responsive Streamlit SaaS dashboard, SQLite prediction persistence, lightweight request observability telemetry, and multi-container Docker orchestration.

---

## 🌟 Live Demo

> **Capstone Evaluation Links:** Explore the live deployed cloud platform or review the video demonstration showcasing real-time single customer churn prediction, batch CSV cohort inference, persistent SQLite prediction history, and live API observability monitoring:
>
> - **🚀 Launch Live Application:** [https://retainai-frontend-ja3t.onrender.com](https://retainai-frontend-ja3t.onrender.com)
> - **🎥 Watch Live Demo Video:** [https://drive.google.com/file/d/1lotl3g98JmoX3aL1y2kBBrzy9Bm75EAQ/view?usp=sharing](https://drive.google.com/file/d/1lotl3g98JmoX3aL1y2kBBrzy9Bm75EAQ/view?usp=sharing)

| Resource | Endpoint / Link | Status |
| :--- | :--- | :---: |
| **🚀 Launch Live Application** | [**https://retainai-frontend-ja3t.onrender.com**](https://retainai-frontend-ja3t.onrender.com) | **Active / Online** |
| **🎥 Watch Live Demo Video** | [**Google Drive Video Walkthrough**](https://drive.google.com/file/d/1lotl3g98JmoX3aL1y2kBBrzy9Bm75EAQ/view?usp=sharing) | **HD Video Available** |
| **FastAPI Backend Health Probe** | [`https://retainai-backend-ug3l.onrender.com/health`](https://retainai-backend-ug3l.onrender.com/health) | **200 OK** |
| **FastAPI Interactive Docs (Swagger)** | [`https://retainai-backend-ug3l.onrender.com/docs`](https://retainai-backend-ug3l.onrender.com/docs) | **OpenAPI 3.1** |
| **Source Code Repository** | [`https://github.com/JENITTABLESSY23/retainai-churn-platform`](https://github.com/JENITTABLESSY23/retainai-churn-platform) | **Main Branch** |

---

## Table of Contents
- [🌟 Live Demo](#-live-demo)
- [1. Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
- [2. Key Features](#2-key-features)
- [3. System Architecture](#3-system-architecture)
- [4. Technology Stack](#4-technology-stack)
- [5. Repository Structure](#5-repository-structure)
- [6. Installation & Local Setup](#6-installation--local-setup)
- [7. Running the Application](#7-running-the-application)
- [8. API Reference & Specifications](#8-api-reference--specifications)
- [9. Testing & Quality Assurance](#9-testing--quality-assurance)
- [10. Docker Containerization](#10-docker-containerization)
- [11. Cloud Deployment (Render Blueprint)](#11-cloud-deployment-render-blueprint)
- [12. Storage Persistence & Cloud Architecture](#12-storage-persistence--cloud-architecture)
- [13. Model Provenance & Educational Disclaimer](#13-model-provenance--educational-disclaimer)
- [14. Demonstration & Evaluation Checklists](#14-demonstration--evaluation-checklists)

---

## 1. Executive Summary & Problem Statement

Customer churn is one of the most critical metrics for subscription and SaaS businesses. A machine learning model left isolated in a Jupyter notebook provides zero operational business value. To deliver impact, models must be:
- **Exposed via Secure RESTful APIs**: Ensuring low-latency (<50ms) inference and integration with downstream business workflows.
- **Strictly Validated**: Shielding against unexpected inputs, malformed types, negative numbers, NaNs, and infinite floats.
- **Auditable & Observable**: Capturing request latency, HTTP status distributions, error logs, and persistent prediction history.
- **Containerized & Deployable**: Packaging code, runtime, and model parameters into deterministic Docker containers ready for any cloud provider.

RetainAI delivers this end-to-end MLOps lifecycle in a clean, reproducible, and verifiable architecture.

---

## 2. Key Features

### 👤 1. Real-Time Single Customer Prediction
- Real-time churn probability evaluation based on customer **Tenure (Months)** and **Monthly Charges ($ USD)**.
- Optional customer identifier (`customer_id`) tagging for customer account tracking.
- Interactive presets (**⚡ New User** vs **🛡️ Loyal User**) for immediate testing.
- Visual risk tier badging (**High Risk / Likely to Churn** vs **Low Risk / Unlikely to Churn**).
- Context-aware automated retention recommendations tailored to predicted risk tiers.

### 📁 2. Batch Customer Churn Prediction
- CSV upload supporting multi-customer cohort analysis.
- Client-side validation enforcing required columns (`tenure_months`, `monthly_charges_usd`), schema bounds, non-null values, and rejection of booleans/NaNs.
- High-throughput bulk inference via dedicated `POST /predict/batch` endpoint.
- Interactive progress feedback, cohort risk distribution cards, and full tabular prediction results.
- One-click CSV export of enriched predictions with risk tiers, probabilities, and model versions.

### 📜 3. Persistent SQLite Prediction History
- Embedded relational persistence via SQLite (`data/history.db`).
- Comprehensive schema indexing on `customer_id` and `timestamp_utc` for sub-millisecond retrieval.
- Multi-field filtering: instant customer ID text search and prediction type / risk level filters.
- Direct CSV export of historical audit logs for business intelligence and compliance.
- Safe table reset guarded by a UI confirmation popover to prevent accidental data deletion.

### 📊 4. API Monitoring & Observability Dashboard
- Lightweight ASGI telemetry middleware tracking live HTTP traffic without external monitoring agents.
- Real-time KPIs: Uptime, Total Requests, Prediction Volume, Success Rate, Average Latency, and p95 Latency.
- HTTP status code breakdown (2xx, 4xx, 5xx) and endpoint traffic distribution.
- Bounded ring buffers storing recent request events and recent error summaries without leaking sensitive customer inputs.
- Clean isolation: health checks and monitoring polling are excluded from prediction traffic volume metrics.

---

## 3. System Architecture

```mermaid
flowchart TB
    subgraph Clients ["Client Layer"]
        Browser["Streamlit SaaS Web App (:8501)"]
        CurlClient["cURL / Postman / Automated Clients"]
    end

    subgraph FrontendApp ["Streamlit Frontend Service"]
        TabSingle["👤 Single Prediction Form"]
        TabBatch["📁 Batch CSV Upload & Validator"]
        TabHistory["📜 History Explorer & Filter"]
        TabMetrics["📊 Telemetry Dashboard"]
    end

    subgraph BackendAPI ["FastAPI REST Service (:8000)"]
        Middleware["Telemetry Middleware (monitoring.py)"]
        PydanticVal["Pydantic v2 Strict Validators"]
        Routes["API Endpoints (/predict, /predict/batch, /history, /metrics/*)"]
        Engine["Inference Engine (engine.py)"]
        ModelArtifact[("model.json (Weights & Scaling)")]
        SQLiteDB[("SQLite Database (data/history.db)")]
        MetricBuffers[("In-Memory Telemetry Ring Buffers")]
    end

    Browser --> TabSingle & TabBatch & TabHistory & TabMetrics
    TabSingle -->|"POST /predict"| Middleware
    TabBatch -->|"POST /predict/batch"| Middleware
    TabHistory -->|"GET/DELETE /history"| Middleware
    TabMetrics -->|"GET /metrics/summary & recent"| Middleware
    CurlClient -->|"HTTP Requests"| Middleware

    Middleware --> Routes
    Routes --> PydanticVal
    PydanticVal --> Engine
    Engine --> ModelArtifact
    Routes -->|"Audit Log"| SQLiteDB
    Middleware -->|"Latency & Codes"| MetricBuffers
    Routes -->|"JSON Response"| FrontendApp
```

---

## 4. Technology Stack

| Layer | Component | Technologies |
| :--- | :--- | :--- |
| **Language** | Core Runtime | Python 3.11+ |
| **Backend API** | REST Framework | FastAPI 0.115+, Starlette, Uvicorn |
| **Validation** | Data Integrity | Pydantic v2 (Strict typing, extra-fields forbidden) |
| **Frontend UI** | Web Dashboard | Streamlit 1.40+, Pandas |
| **Persistence** | Relational DB | SQLite 3 (WAL-compatible, parameterized queries) |
| **Observability** | Telemetry | In-memory sliding deques, monotonic performance counters |
| **Containerization**| Infrastructure | Docker (multi-stage, non-root user), Docker Compose |
| **Quality** | Testing Suite | Pytest 8+, FastAPI TestClient, HTTPX |
| **Cloud Hosting** | Deployment | Render Blueprint (`render.yaml`), Railway, Cloud Run |

---

## 5. Repository Structure

```text
retainai-churn-platform/
├── .dockerignore                 # Excludes local caches, venvs, and temp files from Docker
├── .env.example                  # Environment variable template
├── .gitignore                    # Git exclusions
├── api.py                        # FastAPI application, routes, middleware, and exception handlers
├── baseline.py                   # Standalone offline mathematical verification script
├── database.py                   # SQLite persistence layer with transactions and indexed queries
├── DATA_DICTIONARY.md            # Feature descriptions, acceptable bounds, and schemas
├── docker-compose.yml            # Multi-service local container orchestration
├── Dockerfile                    # Production backend container (FastAPI + non-root user)
├── Dockerfile.frontend           # Production frontend container (Streamlit)
├── engine.py                     # Deterministic inference engine, z-score scaler, sigmoid core
├── model.json                    # Serialized model parameters, coefficients, and scaling stats
├── monitoring.py                 # Telemetry collector, request counters, p95 latency tracker
├── pytest.ini                    # Pytest configuration and discovery rules
├── README.md                     # Project documentation, guides, and specifications
├── render.yaml                   # Infrastructure-as-Code blueprint for Render cloud deployment
├── requirements.txt              # Unified dependencies for local execution and frontend
├── requirements-api.txt          # Minimal dependency manifest for lightweight API image
├── ui.py                         # Streamlit 4-tab modern SaaS analytics dashboard
├── data/
│   ├── example_requests.csv      # Sample request pairs for batch prediction testing
│   ├── customer_churn_sample.csv # 500-sample benchmark dataset
│   └── history.db                # Auto-initialized SQLite database (persistent audit trail)
├── scripts/
│   ├── train_baseline.py         # Reproducible MLOps training & evaluation pipeline
│   ├── trained_model.json        # Output artifact from reproducible training pipeline
│   └── write_readme.py           # Documentation helper
└── tests/
    ├── conftest.py               # Test configuration and pythonpath fixture setup
    ├── test_api.py               # 21 FastAPI integration, schema, and error handling tests
    ├── test_batch.py             # 14 Batch prediction, CSV validator, and consistency tests
    ├── test_engine.py            # 8 Unit tests for inference math and type boundaries
    ├── test_history.py           # 8 SQLite database integration and query filter tests
    ├── test_monitoring.py        # 7 Telemetry middleware, latency, and isolation tests
    └── test_ui_config.py         # 16 Frontend URL normalization, slug expansion, and fallback tests
```

---

## 6. Installation & Local Setup

### Prerequisites
- Python 3.10+ (Python 3.11 recommended)
- Git
- Docker & Docker Compose (optional for containerized execution)

### 1. Clone Repository
```bash
git clone https://github.com/JENITTABLESSY23/retainai-churn-platform.git
cd retainai-churn-platform
```

### 2. Configure Virtual Environment
```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 7. Running the Application

RetainAI consists of two decoupled services that communicate over HTTP REST:

### Terminal 1: Start FastAPI Backend
```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
- API Base: `http://localhost:8000`
- Interactive Swagger UI: `http://localhost:8000/docs`
- Service Health Probe: `http://localhost:8000/health`
- ReDoc Documentation: `http://localhost:8000/redoc`

### Terminal 2: Start Streamlit Dashboard
```bash
python -m streamlit run ui.py --server.port 8501
```
- Web Application: `http://localhost:8501`

---

## 8. API Reference & Specifications

### 1. Health Probe
- **Method & Route**: `GET /health`
- **Description**: Returns operational readiness, loaded model version, and educational notice flag. Returns HTTP 503 if the model artifact failed to load.
- **Response (HTTP 200)**:
```json
{
  "status": "ok",
  "model_ready": true,
  "model_version": "toy-churn-1",
  "is_baseline_educational": true
}
```

### 2. Single Customer Prediction
- **Method & Route**: `POST /predict`
- **Description**: Ingests customer tenure and monthly charges, standardizes features, evaluates logistic regression probability, persists record to SQLite history, and returns risk assessment.
- **Request Body**:
```json
{
  "customer_id": "CUST-1042",
  "tenure_months": 3,
  "monthly_charges_usd": 120.0
}
```
- **Response (HTTP 200)**:
```json
{
  "customer_id": "CUST-1042",
  "churn_probability": 0.5186,
  "prediction": 1,
  "predicted_class": "Likely to Churn",
  "risk_level": "High Risk",
  "model_version": "toy-churn-1"
}
```

### 3. Batch Customer Prediction
- **Method & Route**: `POST /predict/batch`
- **Description**: Accepts an array of 1 to 500 customer records for bulk inference. Persists all valid predictions to history within a single transaction.
- **Request Body**:
```json
[
  {"customer_id": "CUST-001", "tenure_months": 3, "monthly_charges_usd": 120.0},
  {"customer_id": "CUST-002", "tenure_months": 48, "monthly_charges_usd": 45.0}
]
```
- **Response (HTTP 200)**:
```json
{
  "total_records": 2,
  "predictions": [
    {
      "customer_id": "CUST-001",
      "tenure_months": 3,
      "monthly_charges_usd": 120.0,
      "churn_probability": 0.5186,
      "prediction": 1,
      "predicted_class": "Likely to Churn",
      "risk_level": "High Risk",
      "model_version": "toy-churn-1"
    },
    {
      "customer_id": "CUST-002",
      "tenure_months": 48,
      "monthly_charges_usd": 45.0,
      "churn_probability": 0.1703,
      "prediction": 0,
      "predicted_class": "Unlikely to Churn",
      "risk_level": "Low Risk",
      "model_version": "toy-churn-1"
    }
  ],
  "model_version": "toy-churn-1"
}
```

### 4. Prediction History
- **Method & Route**: `GET /history`
- **Query Parameters**:
  - `limit` (int, default: 50, max: 500)
  - `customer_id` (string, optional filter)
  - `prediction_type` (string: `single` | `batch`, optional)
  - `risk_level` (string: `High Risk` | `Low Risk`, optional)
- **Response (HTTP 200)**: Array of historical prediction objects ordered newest first.

- **Method & Route**: `DELETE /history`
- **Query Parameter**: `confirm=true` (guarded against accidental deletion).
- **Response (HTTP 200)**: `{"status": "cleared", "deleted_count": 42}`

### 5. Telemetry & Metrics
- **Method & Route**: `GET /metrics/summary`
- **Response (HTTP 200)**:
```json
{
  "service": "retainai-api",
  "uptime_seconds": 1245.8,
  "model_ready": true,
  "model_version": "toy-churn-1",
  "total_requests": 158,
  "prediction_requests": 142,
  "successful_requests": 154,
  "failed_requests": 4,
  "success_rate_percent": 97.47,
  "avg_latency_ms": 14.2,
  "p95_latency_ms": 38.6,
  "status_codes": {"200": 154, "422": 4},
  "endpoints": {"/predict": 110, "/predict/batch": 32, "/history": 12}
}
```

- **Method & Route**: `GET /metrics/recent`
- **Response (HTTP 200)**: Recent 20 HTTP request events and recent error logs.

---

## 9. Testing & Quality Assurance

The codebase includes **74 comprehensive automated tests** across 6 test suites covering input schemas, boundaries, mathematical logic, persistence, telemetry, and frontend configuration.

### Run Test Suite
```bash
python -m pytest -v
```

### Test Coverage Breakdown
| Test Suite | Path | Count | Validated Scenarios |
| :--- | :--- | :---: | :--- |
| **API Endpoints** | `tests/test_api.py` | 21 | Health probes, schema limits, booleans, strings, NaNs, Inf, extra fields |
| **Batch Prediction** | `tests/test_batch.py` | 14 | Bulk payload parsing, consistency with single route, CSV validator errors |
| **Inference Engine** | `tests/test_engine.py` | 8 | Mathematical z-score calculation, sigmoid evaluation, type assertions |
| **SQLite History** | `tests/test_history.py` | 8 | Transaction safety, indexing, search filters, deletion safeguards |
| **Telemetry** | `tests/test_monitoring.py` | 7 | Latency calculations, p95 buffer, prediction traffic isolation |
| **Frontend Config** | `tests/test_ui_config.py` | 16 | URL normalization, Render slug expansion, fallback resolution, localhost |
| **Total** | | **74** | **All 74 Passed** |

### Run Standalone Baseline Check
```bash
python baseline.py
```
*Output: `Offline inference and invalid-input checks passed; no server started`*

---

## 10. Docker Containerization

Both services are fully containerized for reproducible execution across platforms.

### 1. Multi-Container Execution (Docker Compose)
To launch both services simultaneously with isolated internal container networking and a persistent SQLite volume:
```bash
docker compose up --build
```
- FastAPI API: `http://localhost:8000`
- Streamlit UI: `http://localhost:8501`

To stop services:
```bash
docker compose down
```

### 2. Standalone Backend Container
```bash
docker build -t retainai-backend -f Dockerfile .
docker run --rm -p 8000:8000 -e PORT=8000 retainai-backend
```

### 3. Standalone Frontend Container
```bash
docker build -t retainai-frontend -f Dockerfile.frontend .
docker run --rm -p 8501:8501 -e API_URL="http://host.docker.internal:8000" retainai-frontend
```

---

## 11. Cloud Deployment (Render Blueprint)

The repository provides an Infrastructure-as-Code blueprint in [`render.yaml`](render.yaml) for automated one-click deployment on [Render](https://render.com).

### Live Deployed Services & Walkthrough
- **Frontend Dashboard**: [https://retainai-frontend-ja3t.onrender.com](https://retainai-frontend-ja3t.onrender.com)
- **Live Demo Video**: [Google Drive Video Walkthrough](https://drive.google.com/file/d/1lotl3g98JmoX3aL1y2kBBrzy9Bm75EAQ/view?usp=sharing)
- **Backend API**: [https://retainai-backend-ug3l.onrender.com](https://retainai-backend-ug3l.onrender.com)
- **Health Check**: [https://retainai-backend-ug3l.onrender.com/health](https://retainai-backend-ug3l.onrender.com/health)
- **OpenAPI Documentation**: [https://retainai-backend-ug3l.onrender.com/docs](https://retainai-backend-ug3l.onrender.com/docs)

### Blueprint Deployment Workflow:
1. Connect your GitHub repository to [Render Dashboard](https://dashboard.render.com) via **New +** → **Blueprint**.
2. Render reads [`render.yaml`](render.yaml) and automatically provisions both services:
   - **`retainai-backend`**: FastAPI web service running on Python (`requirements-api.txt`).
   - **`retainai-frontend`**: Streamlit dashboard service (`requirements.txt`).
3. **Automated Inter-Service Binding**:
   - `render.yaml` uses `fromService` with `property: host` to automatically link `retainai-frontend` to `retainai-backend`.
   - `ui.py` normalizes host strings to valid HTTPS endpoints dynamically, requiring zero manual configuration during deployment.

---

## 12. Storage Persistence & Cloud Architecture

- **Local & Docker Execution**: History persists in SQLite at `data/history.db`. In Docker Compose, the database is mounted to a named Docker volume (`sqlite_data`), preserving records across container restarts.
- **Cloud Containers (Render / Railway Free Tiers)**: Default container disks are **ephemeral** and reset on sleep or redeployment.
- **Production Architecture**: For production deployments requiring durable multi-instance history, attach a Render Persistent Disk at `/app/data` or configure an external PostgreSQL database.

---

## 13. Model Provenance & Educational Disclaimer

> [!WARNING]
> **Educational Baseline Notice**:
> The model artifact (`model.json`, version `toy-churn-1`) uses standardized linear coefficients for demonstration, MLOps teaching, and software delivery verification. It has **not** been validated against real customer financial cohorts and must **not** be used for commercial credit, cancellation, or pricing decisions.
>
> A reproducible scikit-learn training script demonstrating 80/20 train/test splitting, leakage-free variance scaling, and evaluation metrics is provided in `scripts/train_baseline.py`.

---

## 14. Demonstration & Evaluation Checklists

### Postman / cURL Verification
- [ ] `GET http://localhost:8000/health` → Verify HTTP 200 and `"model_ready": true`.
- [ ] `POST http://localhost:8000/predict` with `{"tenure_months": 3, "monthly_charges_usd": 120.0}` → Verify `"risk_level": "High Risk"`.
- [ ] `POST http://localhost:8000/predict` with `{"tenure_months": 48, "monthly_charges_usd": 45.0}` → Verify `"risk_level": "Low Risk"`.
- [ ] `POST http://localhost:8000/predict` with `{"tenure_months": true}` → Verify HTTP 422 boolean rejection.
- [ ] `GET http://localhost:8000/metrics/summary` → Verify real-time metrics telemetry.

### Streamlit Browser Demonstration (`http://localhost:8501`)
- [ ] Verify `● Backend Online` badge in sidebar.
- [ ] Test **👤 Single Customer Prediction** with presets and inspect risk card.
- [ ] Test **📁 Batch Churn Prediction** by uploading `data/example_requests.csv` and downloading results.
- [ ] Test **📜 Prediction History** to search, filter by risk tier, and view saved records.
- [ ] Test **📊 API Monitoring** to observe live latency gauges and HTTP status codes.

---

## License
Distributed under the MIT License. See `LICENSE` for more information.
