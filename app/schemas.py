"""
Pydantic schemas for request/response validation.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated

from app.config import MAX_BATCH_SIZE

# MovieLens IDs are strings. Surrounding spaces are removed; blank is rejected.
Identifier = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
]


class PredictionRequest(BaseModel):
    """Request schema for prediction endpoint."""

    user_id: Identifier = Field(..., description="MovieLens user ID", examples=["196"])
    movie_id: Identifier = Field(..., description="MovieLens movie ID", examples=["242"])


class PredictionResponse(BaseModel):
    """Response schema for prediction endpoint."""

    # Field names start with "model_", a prefix Pydantic reserves by default.
    model_config = ConfigDict(protected_namespaces=())

    user_id: str = Field(..., examples=["196"])
    movie_id: str = Field(..., examples=["242"])
    predicted_rating: float = Field(
        ..., ge=1.0, le=5.0, description="Predicted rating, 1.0 to 5.0", examples=[3.85]
    )
    model_version: str = Field(..., examples=["1.0.0"])


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""

    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(..., description="healthy or unhealthy", examples=["healthy"])
    model_loaded: bool = Field(..., examples=[True])


class ModelInfoResponse(BaseModel):
    """Response schema for model info endpoint."""

    model_config = ConfigDict(protected_namespaces=())

    model_version: str = Field(..., examples=["1.0.0"])
    model_type: str = Field(..., examples=["SVD (Collaborative Filtering)"])
    is_loaded: bool = Field(..., examples=[True])
    metrics: Optional[Dict[str, float]] = Field(
        None, description="Cross-validation metrics recorded at training time"
    )
    training: Optional[Dict[str, Any]] = Field(
        None, description="Dataset, hyperparameters and library versions"
    )


class ErrorResponse(BaseModel):
    """Body of 500 and 503 errors."""

    detail: str = Field(..., examples=["Model not loaded"])


class PredictionItem(PredictionRequest):
    """Single prediction item for batch requests."""


class BatchPredictionRequest(BaseModel):
    """Request schema for batch prediction endpoint."""

    predictions: List[PredictionItem] = Field(..., max_length=MAX_BATCH_SIZE)


class BatchPredictionResponse(BaseModel):
    """Response schema for batch prediction endpoint."""

    predictions: List[PredictionResponse]
    total_count: int = Field(..., examples=[1])
