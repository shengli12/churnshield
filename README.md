# ChurnShield

**End-to-end ML pipeline for customer churn prediction — from raw data to a live REST API.**

![CI](https://github.com/shengli12/churnshield/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Architecture

```
┌─────────────┐    ┌──────────────────┐    ┌───────────────────┐
│  data_gen   │───▶│  features.py     │───▶│    train.py       │
│  synthetic  │    │  engineering +   │    │  3 models trained │
│  dataset    │    │  sklearn pipeline│    │  best saved .pkl  │
└─────────────┘    └──────────────────┘    └────────┬──────────┘
                                                    │
                                           ┌────────▼──────────┐
                                           │    api.py         │
                                           │  FastAPI /predict │
                                           │  single + batch   │
                                           └───────────────────┘
```

---

## Quickstart

```bash
git clone https://github.com/shengli12/churnshield
cd churnshield
pip install -e ".[dev]"

# 1. Generate dataset
mkdir -p data models
python src/data_gen.py

# 2. Train all models, compare, save best
python src/train.py

# 3. Start prediction API
uvicorn src.api:app --reload

# 4. Try it
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"senior_citizen": 0, "partner": "Yes", "tenure_months": 6,
       "monthly_charges": 89.5, "total_charges": null,
       "num_support_calls": 4, "contract": "Month-to-month",
       "payment_method": "Electronic check",
       "internet_service": "Fiber optic",
       "tech_support": "No", "streaming_tv": "Yes"}'
```

**Example response:**
```json
{
  "churn_probability": 0.7823,
  "churn_prediction": true,
  "risk_level": "High"
}
```

---

## Models trained

| Model | CV AUC | Notes |
|---|---|---|
| Logistic Regression | ~0.79 | Fast baseline, interpretable |
| Random Forest | ~0.84 | Handles non-linearity well |
| Gradient Boosting | ~0.86 | Usually best; used in production |

All models use a full `sklearn` Pipeline so preprocessing is bundled — no leakage, no missing-step bugs.

---

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/predict` | Single customer prediction |
| `POST` | `/predict/batch` | Up to 1000 customers at once |
| `GET` | `/docs` | Auto-generated Swagger UI |

---

## Feature engineering

Raw features:

| Feature | Type |
|---|---|
| `tenure_months` | int |
| `monthly_charges` | float |
| `total_charges` | float (nullable) |
| `num_support_calls` | int |
| `contract` | categorical |
| `internet_service` | categorical |
| `payment_method` | categorical |
| `tech_support` | categorical |
| `streaming_tv` | categorical |

Derived features (added in `add_derived_features`):

| Feature | Formula |
|---|---|
| `charge_per_month` | `total_charges / tenure` |
| `support_intensity` | `support_calls / tenure` |

---

## Run with Docker

```bash
# After training (models/ directory must exist)
docker build -t churnshield .
docker run -p 8000:8000 churnshield

# Or with docker compose
docker compose up
```

---

## Development

```bash
pip install -e ".[dev]"
pytest --cov=src
```

---

## Project structure

```
churnshield/
├── src/
│   ├── data_gen.py     # Synthetic churn dataset generator
│   ├── features.py     # Feature engineering + sklearn Pipeline
│   ├── train.py        # Train 3 models, compare, save best
│   └── api.py          # FastAPI prediction service
├── tests/
│   └── test_features.py
├── models/             # Saved .pkl files (git-ignored)
├── data/               # Raw CSV (git-ignored)
├── Dockerfile
├── .github/workflows/ci.yml
└── pyproject.toml
```

---

## License

MIT
