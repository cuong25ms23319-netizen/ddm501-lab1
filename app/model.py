"""
ML Model wrapper for movie rating prediction.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import MODEL_PATH

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MIN_RATING = 1.0
MAX_RATING = 5.0


class MovieRatingModel:
    """
    Wrapper class for the movie rating prediction model.

    This class handles:
    - Loading the trained model from disk
    - Making single predictions
    - Making batch predictions
    """

    def __init__(self, model_path: str = MODEL_PATH):
        """
        Initialize the model wrapper.

        Args:
            model_path: Path to the saved model file (.pkl)

        Raises:
            FileNotFoundError: If the model file does not exist
            ValueError: If the file is not a usable model
        """
        self.model_path = model_path
        self.model = None
        self.metadata: Dict[str, Any] = {}
        self._load_model()

    def _load_model(self) -> None:
        """Load the trained model, and its training metadata if present."""
        try:
            # Unpickling runs code from the file: only load models we trained.
            with open(self.model_path, "rb") as f:
                loaded = pickle.load(f)
        except FileNotFoundError:
            logger.error("Model file not found: %s", self.model_path)
            raise
        except Exception as e:
            logger.error("Model file cannot be read: %s (%s)", self.model_path, e)
            raise ValueError(f"Invalid model file: {self.model_path}") from e

        if not callable(getattr(loaded, "predict", None)):
            raise ValueError(f"Object in {self.model_path} has no predict() method")

        self.model = loaded
        self.metadata = self._load_metadata()
        logger.info("Model loaded successfully from %s", self.model_path)

    def _load_metadata(self) -> Dict[str, Any]:
        """Read the JSON file written next to the model by train_model.py."""
        metadata_path = Path(self.model_path).with_suffix(".json")
        try:
            return json.loads(metadata_path.read_text())
        except (OSError, ValueError) as e:
            # Metadata is informative only, so the API can serve without it.
            logger.warning("No usable model metadata at %s: %s", metadata_path, e)
            return {}

    def predict(self, user_id: str, movie_id: str) -> float:
        """
        Predict rating for a single user-movie pair.

        Unknown users or movies do not fail: SVD falls back to the biases it
        knows, and to the global mean rating when both are unknown.

        Args:
            user_id: User ID (string)
            movie_id: Movie ID (string)

        Returns:
            Predicted rating (float between 1.0 and 5.0)

        Raises:
            RuntimeError: If no model is loaded
        """
        if not self.is_loaded():
            raise RuntimeError("Model is not loaded")

        estimate = self.model.predict(user_id, movie_id).est
        return round(float(min(MAX_RATING, max(MIN_RATING, estimate))), 2)

    def predict_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """
        Predict ratings for multiple user-movie pairs.

        Args:
            pairs: List of (user_id, movie_id) tuples

        Returns:
            List of predicted ratings, in the same order as pairs
        """
        return [self.predict(user_id, movie_id) for user_id, movie_id in pairs]

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None


# =============================================================================
# Singleton instance (optional pattern)
# =============================================================================
_model_instance: Optional[MovieRatingModel] = None


def get_model() -> MovieRatingModel:
    """Get or create the model singleton instance."""
    global _model_instance
    if _model_instance is None:
        _model_instance = MovieRatingModel()
    return _model_instance
