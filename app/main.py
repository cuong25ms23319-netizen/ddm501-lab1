"""
FastAPI application for Movie Rating Prediction.
"""

import logging
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import API_TITLE, API_DESCRIPTION, API_VERSION, MODEL_VERSION
from app.model import MovieRatingModel
from app.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    ModelInfoResponse,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Initialize FastAPI app
# =============================================================================
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
)

# Any origin may call the API, so cookies and credentials are not accepted.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# Load model at startup
# =============================================================================
model: Optional[MovieRatingModel] = None


@app.on_event("startup")
async def startup_event():
    """Load model when application starts."""
    global model
    try:
        model = MovieRatingModel()
        logger.info("Model loaded successfully at startup")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        # Model will be None, health check will report unhealthy


# =============================================================================
# Health Check Endpoint (PROVIDED - DO NOT MODIFY)
# =============================================================================
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Returns the health status of the API and whether the model is loaded.
    """
    return HealthResponse(
        status="healthy" if model and model.is_loaded() else "unhealthy",
        model_loaded=model is not None and model.is_loaded()
    )


# =============================================================================
# Prediction Endpoints
# =============================================================================
PREDICTION_ERRORS = {
    500: {"model": ErrorResponse, "description": "Prediction failed"},
    503: {"model": ErrorResponse, "description": "Model not loaded"},
}


def require_model() -> MovieRatingModel:
    """Return the loaded model, or answer 503 if there is none."""
    if model is None or not model.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    return model


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses=PREDICTION_ERRORS,
    tags=["Prediction"],
)
async def predict(request: PredictionRequest):
    """
    Predict the rating a user would give to a movie.

    - **user_id**: MovieLens user ID, for example "196"
    - **movie_id**: MovieLens movie ID, for example "242"

    Unknown IDs still return 200: the model falls back to the average
    behaviour it learned, so treat those ratings as a default.
    """
    current_model = require_model()
    try:
        rating = current_model.predict(request.user_id, request.movie_id)
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")

    return PredictionResponse(
        user_id=request.user_id,
        movie_id=request.movie_id,
        predicted_rating=rating,
        model_version=MODEL_VERSION,
    )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    responses=PREDICTION_ERRORS,
    tags=["Prediction"],
)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict ratings for several user-movie pairs in one request.

    Results keep the order of the request. An empty list returns an empty
    result; a list above the size limit (1000 by default) returns 422.
    """
    current_model = require_model()
    pairs = [(item.user_id, item.movie_id) for item in request.predictions]
    try:
        ratings = current_model.predict_batch(pairs)
    except Exception:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")

    results = [
        PredictionResponse(
            user_id=user_id,
            movie_id=movie_id,
            predicted_rating=rating,
            model_version=MODEL_VERSION,
        )
        for (user_id, movie_id), rating in zip(pairs, ratings)
    ]
    return BatchPredictionResponse(predictions=results, total_count=len(results))


# =============================================================================
# Root endpoint
# =============================================================================
@app.get("/", tags=["Info"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "description": API_DESCRIPTION,
        "docs": "/docs",
        "health": "/health",
    }


# =============================================================================
# Model info endpoint
# =============================================================================
@app.get("/model/info", response_model=ModelInfoResponse, tags=["Info"])
async def model_info():
    """Get version, training details and metrics of the loaded model."""
    metadata = model.metadata if model is not None else {}
    return ModelInfoResponse(
        model_version=MODEL_VERSION,
        model_type="SVD (Collaborative Filtering)",
        is_loaded=model is not None and model.is_loaded(),
        metrics=metadata.get("metrics"),
        training=metadata.get("training"),
    )


# =============================================================================
# Run with uvicorn (for development)
# =============================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
