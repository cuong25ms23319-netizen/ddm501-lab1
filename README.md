# Movie Rating Prediction API

DDM501 - Lab 1: First ML Product

**Team members**

| Name | Student ID |
|---|---|
| Lê Lâm Vĩnh | 25MS23328 |
| Nguyễn Huy Cường | 25MS23319 |
| Nguyễn Đức Minh Khoa | 25MS23333 |

A REST API that predicts the rating (1 to 5) a user would give to a movie. The
model is a matrix factorization (SVD) trained on MovieLens 100K: 100,000 ratings
from 943 users on 1,682 movies.

## Features

- Single and batch predictions, with validated input
- Health check that reports whether the model is loaded
- Model information: version, cross-validation metrics, training parameters
- Docker image with a health check, running as a non-root user
- Reproducible training (fixed seed), with the trained model included

| Model | CV RMSE (5 folds) | CV MAE |
|---|---|---|
| SVD, 100 factors, 20 epochs | 0.935 | 0.737 |

## Prerequisites

- Docker with Docker Compose, **or**
- Python 3.11. The pinned pandas and numpy have no packages for Python 3.13 and later.

## Get the code

```bash
git clone https://github.com/cuong25ms23319-netizen/ddm501-lab1.git
cd ddm501-lab1
```

## Run with Docker

```bash
docker compose up -d --build
```

```bash
docker compose ps
```

The status becomes `healthy` after about 30 seconds. Open the Swagger UI at
<http://localhost:8000/docs>. If port 8000 is in use, choose another one:

```bash
API_PORT=8010 docker compose up -d
```

Stop with `docker compose down`.

## Run locally

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The trained model is in `models/svd_model.pkl`. To train it again (this downloads
the dataset, about 5 MB, on first use):

```bash
python scripts/train_model.py
```

## API usage

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health status, and whether the model is loaded |
| POST | `/predict` | Rating for one user and movie |
| POST | `/predict/batch` | Ratings for up to 1,000 pairs |
| GET | `/model/info` | Model version, metrics and training details |
| GET | `/docs` | Swagger documentation |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id": "196", "movie_id": "242"}'
```

```json
{"user_id": "196", "movie_id": "242", "predicted_rating": 3.58, "model_version": "1.0.0"}
```

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"predictions": [{"user_id": "196", "movie_id": "242"}, {"user_id": "22", "movie_id": "50"}]}'
```

![Swagger UI](docs/images/swagger.png)

### Errors

| Status | When |
|---|---|
| 422 | A field is missing, blank, longer than 64 characters, or not a string (send `"196"`, not `196`) |
| 500 | The model failed; details are in the server log only |
| 503 | No model is loaded |

Unknown user or movie IDs are not an error. The model falls back to the averages it
learned, and to the global mean (3.53) when both are unknown.

`/health` always answers 200, so monitoring must read `model_loaded` in the body, as
the Docker health check does.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `models/svd_model.pkl` | Model file |
| `MODEL_VERSION` | `1.0.0` | Version returned in responses |
| `MAX_BATCH_SIZE` | `1000` | Largest accepted batch |
| `API_PORT` | `8000` | Host port (Docker Compose only) |

## Tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=app --cov-report=html
```

They cover valid predictions, invalid input, unknown IDs, special characters, a
missing or corrupt model file, and 500 and 503 responses.

## Project structure

```
├── app/
│   ├── main.py            # FastAPI application and endpoints
│   ├── model.py           # Model loading and prediction
│   ├── schemas.py         # Request and response models
│   └── config.py          # Settings from environment variables
├── models/
│   ├── svd_model.pkl      # Trained model
│   └── svd_model.json     # Its metrics and training details
├── scripts/train_model.py # Training script
├── tests/test_api.py
├── docs/images/           # Swagger screenshot
├── Dockerfile
└── docker-compose.yml
```

## Where to find each requirement

| Requirement | Where |
|---|---|
| Trained model and loading code | `models/svd_model.pkl`, `app/model.py` |
| Ratings between 1 and 5 | `MovieRatingModel.predict()`, `TestPredictEndpoint` |
| Error handling | `app/model.py`, `require_model()` in `app/main.py`, `TestErrorHandling` |
| `/health` and `/predict` | `app/main.py` |
| Input validation | `app/schemas.py`, `test_predict_invalid_input_returns_422` |
| Docker and health check | `Dockerfile`, `docker-compose.yml` |
| Happy path and edge case tests | `tests/test_api.py` |
| API documentation | `/docs`, with examples from `app/schemas.py` |

## Notes

- The model file is a Python pickle. Load only files you trust, and train with the
  versions in `requirements.txt`.
- The MovieLens licence does not allow redistributing the data, so the training script
  removes the individual ratings from the saved model. Predictions are unchanged.
- Dataset: F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and
  Context*, ACM TiiS 5(4), 2015. <https://grouplens.org/datasets/movielens/100k/>
