<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:161b22,100:21262d&height=260&section=header&text=MLOps-Iris-API&fontSize=62&animation=fadeIn&fontColor=58a6ff&fontAlignY=38&desc=End-to-End%20ML%20Training%2C%20Quality%20Gating%20and%20Dockerized%20FastAPI%20Inference&descAlignY=56&descAlign=50&descColor=8b949e" width="100%" />

[![MLOps Train, Validate & Containerize](https://github.com/SubashSK777/MLOps-Iris-API/actions/workflows/ml_ci.yml/badge.svg)](https://github.com/SubashSK777/MLOps-Iris-API/actions/workflows/ml_ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12--slim-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Pytest](https://img.shields.io/badge/Pytest-Quality%20Gate-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://docs.pytest.org)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)

<br/>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1000&color=58A6FF&center=true&vCenter=true&width=740&lines=Automated+Train+%E2%86%92+Validate+%E2%86%92+Containerize+MLOps+CI+Pipeline;Pytest+accuracy+quality+gate+blocks+bad+models+(%E2%89%A5+85%25);Strict+Pydantic+v2+input+validation+for+real-time+inference;Decoupled+training+artifacts+from+lean+runtime+Docker+image;Built+with+GitHub+Actions%2C+FastAPI%2C+scikit-learn+%26+Docker" alt="Typing SVG" />
</p>

</div>

---

## <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Smilies/Star-Struck.png" alt="Star-Struck" width="28" height="28" /> Why MLOps-Iris-API?

Training a model in a notebook is only 10% of production ML. Shipping unvalidated models, committing heavy binary artifacts to Git, or bundling training scripts into production containers leads to **broken inference APIs, bloated images, and silent accuracy regressions**.

Traditional ad-hoc ML deployments break down because:
- ❌ **No Automated Quality Gate** — Model regressions slip into production with zero accuracy or output-shape checks.
- ❌ **Training & Serving Coupling** — Production containers carry raw datasets, test splits, and training code they never use at runtime.
- ❌ **Unvalidated Payloads** — Inference endpoints crash on malformed feature arrays instead of failing cleanly at the schema layer.

**MLOps-Iris-API** implements a clean, automated **CT/CI/CD MLOps workflow**: every push or pull request trains the Random Forest model, enforces a **Pytest accuracy gate (`>= 85%`)**, and packages only the inference service and serialized `model.joblib` into a lean `python:3.12-slim` Docker image.

<br/>

## <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Travel%20and%20places/High%20Voltage.png" width="28"/> Core MLOps Features

- <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Gear.png" width="20"/> **Reproducible Model Training (`train.py`)** — Trains a deterministic `RandomForestClassifier` (`n_estimators=50`, `random_state=42`) on an 80/20 Iris split and exports `model.joblib` + `test_data.joblib`.
- <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Shield.png" width="20"/> **Automated Pytest Quality Gate (`test_model.py`)** — Verifies both model performance (`accuracy >= 0.85`) and prediction contract (`len == 1`, class ID in `{0, 1, 2}`) before any container is built.
- <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Travel%20and%20places/Rocket.png" width="20"/> **6-Stage GitHub Actions CI Pipeline** — Runs checkout, Python 3.12 setup, dependency install, model training, Pytest gating, and Docker image build on every push or PR to `main`.
- <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Magnifying%20Glass%20Tilted%20Right.png" width="20"/> **Schema-Validated FastAPI Inference (`app.py`)** — Enforces exact 4-feature float vectors via Pydantic v2 (`min_length=4, max_length=4`) and returns species label + prediction confidence.
- <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Package.png" width="20"/> **Lean Runtime Container (`Dockerfile`)** — Keeps `model.joblib` artifacts out of Git (`*.joblib` in `.gitignore`) and copies only `app.py` and `model.joblib` into the `python:3.12-slim` runtime image.
- <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Stethoscope.png" width="20"/> **Model-Aware Health Probe (`GET /health`)** — Confirms both API responsiveness and successful `model.joblib` deserialization (`"model_loaded": true`).

<br/>

## <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Gear.png" width="28"/> End-to-End MLOps Pipeline Architecture

```
Push / Pull Request to `main`
              │
              ▼
┌─────────────────────────────────────────────────────────────┐
│  GitHub Actions CI (.github/workflows/ml_ci.yml)            │
│  1. Checkout Code & Set Up Python 3.12                      │
│  2. Install Dependencies (requirements.txt)                 │
│  3. Train Model (python train.py)                           │
│     ──► Generates `model.joblib` & `test_data.joblib`       │
│  4. Quality Gate (pytest -v test_model.py)                  │
│     • Asserts test accuracy >= 0.85                         │
│     • Validates prediction output shape & class range       │
│  5. Build Production Image (docker build)                   │
│     ──► Packages ONLY `app.py` + `model.joblib`             │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  Runtime Container (python:3.12-slim · Port 8000)           │
│  • Uvicorn ASGI Server (0.0.0.0:8000)                       │
│  • GET  /health   ──► {"status":"healthy","model_loaded":true}
│  • POST /predict  ──► Species class ID, name & confidence   │
│  • GET  /docs     ──► Interactive OpenAPI / Swagger UI      │
└─────────────────────────────────────────────────────────────┘
```

<br/>

## <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Bar%20Chart.png" width="28"/> Ad-Hoc ML vs. MLOps-Iris-API

<table width="100%">
<tr>
<th width="50%" align="center">❌ Ad-Hoc Model Serving</th>
<th width="50%" align="center">✅ MLOps-Iris-API Pipeline</th>
</tr>
<tr>
<td>

- Binary `.joblib` / `.pkl` files committed directly into Git
- Manual training with no automated accuracy checks
- Training scripts and test data bundled into production containers
- Unvalidated request inputs causing 500 runtime errors

</td>
<td>

- Binary artifacts excluded from Git (`*.joblib`) & built fresh in CI
- Automated Pytest quality gate (`acc >= 0.85`) before containerization
- Minimal `python:3.12-slim` image with only `app.py` & `model.joblib`
- Pydantic v2 `Field(min_length=4, max_length=4)` input guardrails

</td>
</tr>
</table>

<br/>

## <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/File%20Folder.png" width="28"/> Project Structure

```
MLOps-Iris-API/
│
├── .github/
│   └── workflows/
│       └── ml_ci.yml      # ⚙️  GitHub Actions: Train → Pytest Gate → Docker Build
│
├── app.py                 # 🚀 FastAPI inference service (/health & /predict)
├── train.py               # 🧠 RandomForest training script (exports model.joblib)
├── test_model.py          # 🧪 Automated Pytest quality gate (accuracy & schema)
├── Dockerfile             # 🐳 Lean python:3.12-slim inference container
├── .dockerignore          # 🧹 Excludes .git, .github, venv, and caches
├── .gitignore             # 🙈 Keeps *.joblib model artifacts out of Git history
├── requirements.txt       # 📌 scikit-learn, joblib, fastapi, uvicorn, pydantic, pytest
└── README.md
```

<br/>

## <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Travel%20and%20places/Rocket.png" width="28"/> Quickstart & Installation

### <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Clipboard.png" width="22"/> Prerequisites
- **Python 3.12+** and **Docker** (optional for containerized run)

---

### Option 1: Train, Validate & Run with Docker

> **Note:** Because `*.joblib` files are excluded from Git, run `train.py` (and optionally `pytest`) first to generate `model.joblib` before building the Docker image.

```bash
# 1. Clone the repository
git clone https://github.com/SubashSK777/MLOps-Iris-API.git
cd MLOps-Iris-API

# 2. Install dependencies, train model & run quality gate
pip install -r requirements.txt
python train.py
pytest -v test_model.py

# 3. Build and run the production Docker container
docker build -t mlops-iris-api:latest .
docker run -d -p 8000:8000 --name iris-api mlops-iris-api:latest
```
The inference API is now live at `http://localhost:8000` with interactive Swagger documentation at `http://localhost:8000/docs`.

---

### Option 2: Local Python Setup

```bash
# 1. Clone and enter directory
git clone https://github.com/SubashSK777/MLOps-Iris-API.git
cd MLOps-Iris-API

# 2. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .\.venv\Scripts\activate     # Windows PowerShell

# 3. Install dependencies, train & validate
pip install -r requirements.txt
python train.py
pytest -v test_model.py

# 4. Start the FastAPI inference server
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

<br/>

## <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Laptop.png" width="28"/> API Endpoints & Usage

### 1. Health & Model Readiness (`GET /health`)

```bash
curl -s http://localhost:8000/health
```

**Response (`200 OK`):**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

<br/>

### 2. Real-Time Iris Species Prediction (`POST /predict`)

Expects a 4-element feature vector: `[sepal_length, sepal_width, petal_length, petal_width]`.

#### **cURL**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

#### **Python**
```python
import urllib.request
import json

req = urllib.request.Request(
    "http://localhost:8000/predict",
    data=json.dumps({"features": [5.1, 3.5, 1.4, 0.2]}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    print(json.loads(resp.read().decode()))
```

**Response (`200 OK`):**
```json
{
  "predicted_class_id": 0,
  "predicted_species": "setosa",
  "confidence": 1.0
}
```

<br/>

## <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Memo.png" width="28"/> DevOps & MLOps Interview Talking Points

- **Why keep `model.joblib` out of Git?** Model weights are build artifacts, not source code. Generating `model.joblib` during CI keeps repository history lightweight and ties every container image to reproducible training code.
- **Why run `pytest` as a quality gate before `docker build`?** Failing fast when `accuracy < 0.85` or output shape mismatches prevents defective models from ever being packaged into a deployable Docker image.
- **Why does `Dockerfile` only copy `app.py` and `model.joblib`?** Excluding `train.py` and `test_data.joblib` enforces separation of concerns between training and inference, shrinking the runtime image.
- **Why verify `model_loaded` inside `/health`?** In ML services, an HTTP server can be up while model loading failed; checking `model is not None` gives load balancers and Kubernetes probes an accurate readiness signal.

<br/>

## <img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Hand%20gestures/Handshake.png" width="28"/> Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

<br/>

<div align="center">

<img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Shield.png" width="50" alt="Shield"/>

### Built for Automated Model Validation, Reproducible Training & Containerized ML Inference

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:161b22,100:21262d&height=100&section=footer" width="100%"/>

</div>
