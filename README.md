# MP095 --- College Canteen Lunch Rush (Bhopal)

**Group ID**: G258  
**Problem ID**: MP095  
**Course**: SCSE3040 MLOps Mini Project  
**Client**: Bhopal Institute Canteen Committee  
**Target**: `plates_sold` (Regression, Metric: MAE)

## Team Members

| Enrolment No. | Student Name | Role |
|---------------|--------------|------|
| **S24CSEU0386** | SAHAJ KHANNA | Data Lead (DVC, 7 checks, cleaning, findings data) |
| **S24CSEU0390** | SAMRIDHI AGRAWAL | Model Lead (training, MLflow tracking & registry, holdout prediction) |
| **S24CSEU0411** | SHESHANK SWAMY | Service Lead (FastAPI app, pydantic rules, tests, Dockerfile) |
| **S24CSEU0191** | AASHNA DAS | Ops Lead (GitHub Actions CI, Kubernetes manifests, drift & retraining) |

---

## The Seven Data Problems & Detection Methodology

All diagnostics were executed via reproducible automated scripts located in `src/canteen/data_checks.py`.

1. **Leaking Column** (`present: false`):
   - *Detection*: Compared columns between `train.csv` and `holdout_features.csv`. All non-target columns in `train.csv` are present in `holdout_features.csv`. Correlation analysis between every numeric feature and `plates_sold` revealed no column with correlation $\ge 0.98$ (maximum correlation was 0.167 with `students_on_campus`).
2. **Unit Mixup** (`present: true`, column: `queue_minutes_yesterday`, group: `Hostel`, factor: `60`):
   - *Detection*: Compared min, median, mean, and max for each numeric feature grouped by `block`. For `A-Block` and `B-Block`, median `queue_minutes_yesterday` was ~21.1 and ~22.2 minutes (max ~40). For `Hostel`, median was 1338.0 and min 126.0, which is exactly $60\times$ larger (recorded in seconds rather than minutes).
3. **Sentinel Value** (`present: false`):
   - *Detection*: Evaluated value counts for standard sentinel indicators (`-999`, `-99`, `-1`, `999`, `9999`). None appeared in any numeric feature column.
4. **Duplicate Rows** (`present: true`, count: `28`):
   - *Detection*: Computed `df.duplicated().sum()`, which identified exactly 28 exact duplicate records in `train.csv`.
5. **Stuck Sensor** (`present: true`, column: `exam_days_left`, start_date: `2026-04-19`, end_date: `2026-05-09`):
   - *Detection*: Sorted `train.csv` chronologically by `date` and checked for consecutive identical readings spanning multiple days. `exam_days_left` remained frozen at `51` across all records for 21 consecutive days from 2026-04-19 through 2026-05-09.
6. **Target Typos** (`present: true`, count: `13`):
   - *Detection*: Sorted `plates_sold` and inspected distributions. Normal values span 167 to 564 plates. Exactly 13 records had values ranging between 2350 and 5030 (values with an extra zero appended, 10x too large).
7. **Spelling Variants** (`present: false`):
   - *Detection*: Examined categorical features `day_type` and `block` for whitespace issues, capitalization discrepancies, or abbreviations. `day_type` contains exactly 3 clean categories (`weekday`, `saturday`, `holiday`) and `block` contains 3 clean categories (`Hostel`, `B-Block`, `A-Block`).

---

## Repository Layout

```
├── .dvc/                             # DVC metadata and configuration
├── .github/workflows/ci.yml          # GitHub Actions workflow running pytest
├── app/
│   └── main.py                       # FastAPI serving POST /predict & GET /health
├── data/
│   └── raw/
│       ├── train.csv.dvc             # DVC pointer for train.csv
│       ├── later.csv.dvc             # DVC pointer for later.csv
│       └── holdout_features.csv      # Unlabeled holdout features
├── k8s/
│   ├── deployment.yaml               # Kubernetes deployment (3 replicas, probes)
│   └── service.yaml                  # Kubernetes ClusterIP/LoadBalancer service
├── models/
│   └── model.joblib                  # Champion model pipeline
├── predictions/
│   └── holdout_predictions.csv       # Predictions on holdout_features.csv
├── reports/
│   └── findings.yaml                 # Form filled with all experimental findings
├── src/canteen/
│   ├── __init__.py
│   ├── data_checks.py                # Detection logic for the 7 data issues
│   ├── clean.py                      # Data cleaning pipeline
│   ├── train.py                      # MLflow training & experiment tracking
│   ├── monitor.py                    # PSI drift, group MAE, retrain & promotion
│   └── predict_holdout.py            # Batch prediction generation for holdout
├── tests/
│   └── test_api_and_pipeline.py      # Unit & integration tests (FastAPI TestClient)
├── Dockerfile                        # Container specification (python:3.12-slim)
├── .dockerignore
├── .gitignore
├── mlflow.db                         # SQLite tracking database
├── params.yaml                       # Global parameters (read with yaml.safe_load)
├── requirements.txt                  # Pinned dependencies
└── README.md                         # Documentation
```

---

## How to Run

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Or on Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Data Checks
```bash
python src/canteen/data_checks.py
```

### 3. Model Training & MLflow Tracking
```bash
python src/canteen/train.py
```

### 4. Drift Monitoring & Retraining (v1 vs v2)
```bash
python src/canteen/monitor.py
```

### 5. Holdout Prediction
```bash
python src/canteen/predict_holdout.py
```

### 6. Run API Locally
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- Health Check: `GET http://localhost:8000/health`
- Predict: `POST http://localhost:8000/predict`

### 7. Run Pytest Suite
```bash
pytest -v
```

### 8. Docker Build & Run
```bash
docker build -t mp095-api:1.0 .
docker run -p 8000:8000 mp095-api:1.0
```

### 9. Kubernetes Deployment
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```
