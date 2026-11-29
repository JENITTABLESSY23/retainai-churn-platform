# RetainAI: End-to-End AI Project Deployment (Capstone)

A production-grade, containerized Machine Learning prediction platform bridging data science and MLOps engineering. RetainAI packages a customer churn prediction model into a high-performance RESTful API using FastAPI and exposes it through a modern SaaS analytics dashboard built with Streamlit, orchestrated with Docker and configured for cloud deployment.

---

## 1. Problem Statement & Case Study
A machine learning model sitting in an experimental Jupyter Notebook provides zero business value to the real world. To drive measurable retention and customer lifetime value, models must be reliably deployed into production: accessible via secure RESTful APIs, validated against unexpected inputs, capable of sub-100ms inference, and hosted on resilient cloud infrastructure.

This project implements the complete MLOps lifecycle:
1. **Model Serialization and Packaging**: Standardized parameter storage and feature scaling without target leakage.
2. **Backend API Engineering**: FastAPI with Pydantic v2 strict type validation, structured logging, and health readiness probing.
3. **Frontend Analytics SaaS**: Polished Streamlit user interface featuring SaaS design principles, real-time backend connectivity checks, and actionable retention strategies.
4. **Containerization and Cloud Deployment**: Multi-stage Docker configuration supporting dynamic port bindings, health checks, and Render blueprint infrastructure.

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph Client ["Client Layer"]
        User["End User / Browser"]
        Postman["API Tester / Postman"]
    end

    subgraph Frontend ["Frontend Service (Port 8501)"]
        UI["Streamlit SaaS Dashboard (ui.py)"]
        UI_Health["Health Prober"]
    end

    subgraph Backend ["Backend API Service (Port 8000)"]
        FastAPI["FastAPI Application (api.py)"]
        Pydantic["Pydantic v2 Validator"]
        Engine["Inference Engine (engine.py)"]
        Artifacts[("Model Artifacts (model.json)")]
    end

    User -->|"Interacts with UI"| UI
    UI -->|"HTTP POST /predict"| FastAPI
    UI_Health -.->|"HTTP GET /health"| FastAPI
    Postman -->|"HTTP Requests"| FastAPI
    FastAPI -->|"Schema Check"| Pydantic
    Pydantic -->|"Validated Features"| Engine
    Engine -->|"Inference and Scaling"| Artifacts
    Engine -->|"Structured JSON"| FastAPI
    FastAPI -->|"Prediction Response"| UI
```

---

## 3. Technology Stack

- **Core Language**: Python 3.11+
- **RESTful API**: FastAPI 0.115+, Starlette
- **Data Validation and Schemas**: Pydantic v2 (strict validation, forbidden extra attributes)
- **ASGI Server**: Uvicorn
- **Frontend Dashboard**: Streamlit 1.40+
- **Automated Testing**: Pytest 8+, FastAPI TestClient, HTTPX
- **Containerization**: Docker, Docker Compose
- **Cloud Hosting Platform**: Render / Railway / Google Cloud Run / AWS EC2

---

## 4. Project Directory Structure

```text
end-to-end-ai-project-deployment-student/
├── .dockerignore                 # Excludes caches, venvs, and local files from Docker builds
├── .env.example                  # Environment variable reference template
├── .gitignore                    # Git exclusions
├── api.py                        # FastAPI application with routes, validation, and error handlers
├── baseline.py                   # Offline verification script for inference and boundaries
├── DATA_DICTIONARY.md            # Feature and dataset documentation
├── Dockerfile                    # Production Docker container for FastAPI backend
├── Dockerfile.frontend           # Container for Streamlit frontend dashboard
├── docker-compose.yml            # Multi-service local deployment orchestration
├── engine.py                     # ML inference engine and artifact loader
├── model.json                    # Serialized model parameters and scaling statistics
├── pytest.ini                    # Pytest configuration and discovery paths
├── README.md                     # Comprehensive technical documentation
├── render.yaml                   # Infrastructure-as-Code blueprint for Render deployment
├── requirements.txt              # Complete dependency manifest
├── requirements-api.txt          # Lean dependencies for API container
├── ui.py                         # Modern SaaS Streamlit analytics dashboard
├── data/
│   ├── example_requests.csv      # Sample request pairs for quick verification
│   └── customer_churn_sample.csv # 500-sample benchmark dataset for pipeline validation
├── scripts/
│   ├── train_baseline.py         # Reproducible MLOps training & evaluation pipeline
│   ├── trained_model.json        # Output artifact from reproducible training pipeline
│   └── write_readme.py           # Documentation generator
└── tests/
    ├── conftest.py               # Test configuration and pythonpath setup
    ├── test_api.py               # 21 FastAPI integration, schema, and error handling tests
    └── test_engine.py            # 8 Unit tests for mathematical inference and type safety
```

---

## 5. Prerequisites & Local Environment Setup

### Prerequisites
- Python 3.10 or higher (Python 3.11 recommended)
- Git
- Docker and Docker Compose (optional for containerized execution)

### 1. Open Workspace
```bash
cd c:\Users\Dell\Desktop\end-to-end-ai-project-deployment-student
```

### 2. Create and Activate Virtual Environment
```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 6. How to Run the Application Locally

The application runs as two decoupled services: the FastAPI backend on port `8000` and the Streamlit frontend on port `8501`.

### Step 1: Start the FastAPI Backend
In your first terminal:
```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
- Interactive Swagger UI: `http://localhost:8000/docs`
- Service Health Probe: `http://localhost:8000/health`
- Alternative Documentation: `http://localhost:8000/redoc`

### Step 2: Start the Streamlit Frontend
In a second terminal:
```bash
python -m streamlit run ui.py --server.port 8501
```
The browser will automatically open `http://localhost:8501`.

---

## 7. Environment Variables

| Variable | Scope | Default Value | Description |
| :--- | :--- | :--- | :--- |
| `PORT` | Backend / Docker | `8000` | Port for Uvicorn ASGI server to bind to |
| `API_URL` | Frontend | `http://localhost:8000` | Full base URL of the FastAPI backend service |

To set custom environment variables locally, copy `.env.example` to `.env` or pass them via shell:
```bash
# Example PowerShell
$env:API_URL="http://127.0.0.1:8000"; python -m streamlit run ui.py
```

---

## 8. API Specification & Endpoints

### 1. Health Probe
- **Endpoint**: `GET /health`
- **Description**: Verifies service liveness and confirms model artifacts are loaded in memory. Returns HTTP 503 if model is uninitialized.
- **Response (HTTP 200)**:
```json
{
  "status": "ok",
  "model_ready": true,
  "model_version": "toy-churn-1",
  "is_baseline_educational": true
}
```

### 2. Prediction Endpoint
- **Endpoint**: `POST /predict`
- **Description**: Validates customer features, computes standardized z-score, evaluates logistic sigmoid function, and returns churn risk classification.
- **Request Body**:
```json
{
  "tenure_months": 12,
  "monthly_charges_usd": 70.0
}
```
- **Response (HTTP 200)**:
```json
{
  "churn_probability": 0.2641,
  "prediction": 0,
  "predicted_class": "Unlikely to Churn",
  "model_version": "toy-churn-1"
}
```

### 3. Interactive Documentation
- **Endpoint**: `GET /docs`
- Built-in Swagger OpenAPI testing interface.

---

## 9. cURL Verification Examples

### Valid Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"tenure_months\": 12, \"monthly_charges_usd\": 70.0}"
```

### Invalid Request: Out-of-Range Tenure (HTTP 422)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"tenure_months\": 200, \"monthly_charges_usd\": 70.0}"
```

### Invalid Request: Boolean Type Coercion Blocked (HTTP 422)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"tenure_months\": true, \"monthly_charges_usd\": 70.0}"
```

### Invalid Request: Extra Forbidden Field (HTTP 422)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"tenure_months\": 12, \"monthly_charges_usd\": 70.0, \"discount\": 10}"
```

---

## 10. Automated Testing & Verification

The test suite covers unit math checks, boundary scenarios, strict type rejections, schema violations, and service degradation.

### Run All Pytest Tests
```bash
python -m pytest -v
```
**Results Summary**: `29 passed in 0.75s`
- `tests/test_api.py`: 21 tests covering all REST routes, schemas, and error codes.
- `tests/test_engine.py`: 8 unit tests covering inference, non-finite values, and boundary enforcement.

### Run Offline Baseline Check
```bash
python baseline.py
```
**Output**: `Offline inference and invalid-input checks passed; no server started`

### Run Reproducible Training Pipeline
```bash
python scripts/train_baseline.py
```
**Output**: Trains model on 500 samples, performs 80/20 train/test split, standardizes without leakage, and outputs accuracy/precision/recall/F1 metrics to `scripts/trained_model.json`.

---

## 11. Docker Containerization

### 1. Build and Run Backend Standalone Image
```bash
# Build backend image
docker build -t retainai-api .

# Run backend container
docker run --rm -p 8000:8000 -e PORT=8000 retainai-api
```
Test health check:
```bash
curl http://localhost:8000/health
```

### 2. Multi-Container Orchestration (Docker Compose)
To start both the FastAPI backend and Streamlit frontend simultaneously with internal container networking:
```bash
docker compose up --build
```
- Access API at `http://localhost:8000`
- Access Frontend at `http://localhost:8501`

To stop containers:
```bash
docker compose down
```

---

## 12. Cloud Deployment Guide (Render)

This repository includes a ready-to-use `render.yaml` blueprint for one-click deployment on Render.

### Method A: Automated Deployment via render.yaml (Recommended)
1. Push this repository to your GitHub account (see Section 13).
2. Log into Render Dashboard (https://dashboard.render.com).
3. Click **New +** -> **Blueprint**.
4. Select your connected GitHub repository.
5. Render reads `render.yaml` and provisions two services:
   - `retainai-backend`: Web service running FastAPI on Python.
   - `retainai-frontend`: Web service running Streamlit.
6. Once the backend deploys, copy its public URL (e.g., `https://retainai-backend.onrender.com`).
7. In the `retainai-frontend` service settings under **Environment**, set `API_URL` to your backend URL:
   ```text
   API_URL = https://retainai-backend.onrender.com
   ```
8. Save changes to trigger frontend rebuild. Your public app is live!

### Method B: Manual Web Service Setup on Render
#### Backend Service
- **Name**: `retainai-backend`
- **Environment**: Python
- **Build Command**: `pip install -r requirements-api.txt`
- **Start Command**: `uvicorn api:app --host 0.0.0.0 --port $PORT`
- **Health Check Path**: `/health`

#### Frontend Service
- **Name**: `retainai-frontend`
- **Environment**: Python
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `streamlit run ui.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
- **Environment Variables**:
  - `API_URL`: `https://<YOUR_BACKEND_NAME>.onrender.com`

---

## 13. GitHub Publication Instructions

```bash
# 1. Initialize git (if not already done)
git init

# 2. Stage all project files
git add .

# 3. Commit changes
git commit -m "Complete End-to-End AI Project Deployment Capstone"

# 4. Set main branch
git branch -M main

# 5. Link to your GitHub repository
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/end-to-end-ai-project-deployment.git

# 6. Push code to GitHub
git push -u origin main
```

---

## 14. Model Provenance & Educational Baseline Notice

- **Starter Model (`model.json`)**: Contains explicitly hand-authored logistic regression coefficients with preset standardization means (`[24, 60]`) and scales (`[24, 40]`). This model is an educational demonstration baseline designed to showcase end-to-end MLOps architectural patterns without requiring gigabytes of proprietary training data.
- **Reproducible Pipeline (`scripts/train_baseline.py`)**: Demonstrates proper scikit-learn/MLOps principles including independent train/test splitting (80/20), variance-based standardizer fitting solely on training partitions to prevent data leakage, and held-out test evaluation.
- **Accuracy Disclaimer**: Neither probability outputs nor classifications from the starter baseline should be used for real-world commercial retention or credit decisions.

---

## 15. Troubleshooting & FAQ

- **Error: `Connection Refused` on Frontend**:
  - Ensure the backend is running (`python -m uvicorn api:app --port 8000`).
  - Verify that `API_URL` points to `http://localhost:8000` or the active backend host.
- **Error: `HTTP 422 Unprocessable Content`**:
  - Check request payload for invalid types, booleans, missing fields, or out-of-range numbers (tenure: 0-120, charges: 0-500).
- **Docker Desktop Not Starting**:
  - Ensure virtualization (VT-x / AMD-V) is enabled in BIOS and WSL2 is updated (`wsl --update`).
- **Render Port Binding Issue**:
  - Render dynamically assigns `$PORT`. The Dockerfile and startup scripts use `uvicorn --port ${PORT:-8000}` to ensure automatic compatibility.

---

## 16. Demonstration Checklists

### Postman Demonstration Checklist (for Demo Video)
- [ ] Send `GET http://localhost:8000/health` -> verify HTTP 200 and status `ok`.
- [ ] Send `POST http://localhost:8000/predict` with valid payload (`tenure_months: 12`, `monthly_charges_usd: 70.0`) -> verify HTTP 200, probability, and prediction class.
- [ ] Send `POST http://localhost:8000/predict` with extra field -> verify HTTP 422 validation rejection.
- [ ] Send `POST http://localhost:8000/predict` with boolean value -> verify HTTP 422 rejection.
- [ ] Open `http://localhost:8000/docs` in browser -> execute test request via Swagger UI.

### Streamlit Browser Demonstration Checklist
- [ ] Open `http://localhost:8501`.
- [ ] Confirm `● Backend Online` badge in sidebar.
- [ ] Click **New Customer** preset (tenure: 2, charges: $110.00).
- [ ] Click **Predict Churn Risk** -> observe loading spinner, High Risk alert banner, probability percentage (e.g. 74.8%), and retention recommendations.
- [ ] Click **Loyal Customer** preset (tenure: 48, charges: $45.00).
- [ ] Click **Predict Churn Risk** -> observe Low Risk alert banner and cross-sell loyalty recommendation.
- [ ] Stop backend server -> click Predict -> observe friendly connection error alert (no Python stack trace).

---

## 17. Capstone Submission Checklist (Deadline: December 1, 2026)

- [x] Phase 1: Model packaging, inference engine, and offline validation.
- [x] Phase 2: FastAPI REST API with strict validation, `/health`, `/predict`, `/docs`.
- [x] Phase 3: SaaS Streamlit frontend calling backend via HTTP.
- [x] Phase 4: Production Dockerfile and docker-compose orchestration.
- [x] Phase 5: Automated test suite (29 tests passing via pytest).
- [x] Phase 6: Reproducible MLOps training pipeline (`scripts/train_baseline.py`).
- [x] Phase 7: GitHub-ready repository with `.gitignore`, `.dockerignore`, and clean code.
- [x] Phase 8: Comprehensive documentation and cloud deployment configuration.


---

## 18. API Monitoring & Observability Architecture

The platform features an integrated, lightweight in-memory request observability system designed for production telemetry without external agents:

### Monitoring Endpoints
- GET /metrics/summary: Returns JSON containing uptime, total requests, prediction requests, success/failure counts, success rate, average latency (ms), p95 latency (ms), status code breakdown, and endpoint volume counts.
- GET /metrics/recent: Returns bounded queues (newest first) of recent request events and error events.

### Metric Definitions
- **Total Monitored Requests**: All incoming HTTP traffic excluding documentation and monitoring endpoints.
- **Prediction Traffic**: Requests specifically routed to inference endpoints (POST /predict and POST /predict/batch). Monitoring requests (/health, /metrics/*) are segregated and do not count toward prediction volume.
- **Latency Tracking**: Measured using high-resolution monotonic clocks (	ime.perf_counter()), calculating running averages and 95th percentile response times.
- **Status Code Frequencies**: Categorized across 2xx, 3xx, 4xx, and 5xx responses.

### Reset Behavior & Privacy
- **In-Memory Lifespan**: Metrics and latency observations live in bounded in-memory deques (deque(maxlen=200) for latencies and maxlen=20 for errors) within the active Uvicorn process. They reset upon server restart.
- **Persistence Distinction**: Long-term inference audits and prediction inputs/outputs persist permanently in SQLite (data/history.db), independent of in-memory telemetry.
- **Privacy Assurance**: Telemetry logs only HTTP metadata (timestamp, method, path, status, duration). Customer identifiers, billing numbers, and uploaded files are never logged into monitoring buffers.
