"""
Unit tests for Movie Rating Prediction API.

The tests use the real trained model, so models/svd_model.pkl must exist.

Run tests with:
    pytest tests/ -v
    pytest tests/ -v --cov=app --cov-report=html
"""

import pickle

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import MAX_BATCH_SIZE, MODEL_VERSION
from app.model import MovieRatingModel

VALID = {"user_id": "196", "movie_id": "242"}


@pytest.fixture(scope="module")
def client():
    """Client with the model loaded. 'with' is what runs the startup event."""
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def no_model(client, monkeypatch):
    """Client for an API whose model failed to load."""
    monkeypatch.setattr(main, "model", None)
    return client


# =============================================================================
# Health Check Tests
# =============================================================================
class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_check_returns_200(self, client):
        """Test that health endpoint returns 200 status code."""
        assert client.get("/health").status_code == 200

    def test_health_check_response_format(self, client):
        """Test that health response has correct format."""
        data = client.get("/health").json()
        assert isinstance(data["status"], str)
        assert isinstance(data["model_loaded"], bool)

    def test_health_reports_loaded_model(self, client):
        """Test that the trained model was loaded at startup."""
        assert client.get("/health").json() == {
            "status": "healthy",
            "model_loaded": True,
        }

    def test_health_reports_missing_model(self, no_model):
        """Test that a missing model is reported as unhealthy."""
        assert no_model.get("/health").json() == {
            "status": "unhealthy",
            "model_loaded": False,
        }


# =============================================================================
# Root Endpoint Tests
# =============================================================================
class TestRootEndpoint:
    """Tests for the / endpoint."""

    def test_root_returns_200(self, client):
        """Test that root endpoint returns 200 status code."""
        assert client.get("/").status_code == 200

    def test_root_contains_api_info(self, client):
        """Test that root response contains API information."""
        data = client.get("/").json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data


# =============================================================================
# Prediction Endpoint Tests
# =============================================================================
class TestPredictEndpoint:
    """Tests for the /predict endpoint."""

    def test_predict_valid_input(self, client):
        """Test prediction with valid input."""
        response = client.post("/predict", json=VALID)
        assert response.status_code == 200
        assert 1.0 <= response.json()["predicted_rating"] <= 5.0

    def test_predict_response_format(self, client):
        """Test that prediction response has correct format."""
        data = client.post("/predict", json=VALID).json()
        assert set(data) == {"user_id", "movie_id", "predicted_rating", "model_version"}
        assert data["user_id"] == "196"
        assert data["movie_id"] == "242"
        assert data["model_version"] == MODEL_VERSION

    def test_predict_depends_on_input(self, client):
        """Test that ratings are personal, not one constant value."""
        ratings = {
            client.post("/predict", json={"user_id": u, "movie_id": m}).json()[
                "predicted_rating"
            ]
            for u in ("196", "22", "50")
            for m in ("242", "50", "1")
        }
        assert len(ratings) > 3

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param({"movie_id": "242"}, id="missing_user_id"),
            pytest.param({"user_id": "196"}, id="missing_movie_id"),
            pytest.param({}, id="empty_body"),
            pytest.param({"user_id": "", "movie_id": "242"}, id="empty_user_id"),
            pytest.param({"user_id": "196", "movie_id": "   "}, id="blank_movie_id"),
            pytest.param({"user_id": None, "movie_id": "242"}, id="null_user_id"),
            pytest.param({"user_id": 196, "movie_id": 242}, id="integer_ids"),
            pytest.param({"user_id": "1" * 65, "movie_id": "242"}, id="too_long"),
        ],
    )
    def test_predict_invalid_input_returns_422(self, client, body):
        """Test that invalid bodies are rejected before reaching the model."""
        assert client.post("/predict", json=body).status_code == 422

    def test_predict_malformed_json_returns_422(self, client):
        """Test that a body that is not JSON is rejected."""
        response = client.post(
            "/predict", content="{oops", headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422

    def test_predict_wrong_method_returns_405(self, client):
        """Test that GET is not allowed."""
        assert client.get("/predict").status_code == 405


# =============================================================================
# Edge Case Tests
# =============================================================================
class TestEdgeCases:
    """Edge case tests."""

    @pytest.mark.parametrize(
        "user_id, movie_id",
        [
            pytest.param("999999", "242", id="unknown_user"),
            pytest.param("196", "999999", id="unknown_movie"),
            pytest.param("999999", "999999", id="both_unknown"),
            pytest.param("user@#$%", "phim-tiếng-việt", id="special_characters"),
            pytest.param("'; DROP TABLE users;--", "<script>", id="injection_text"),
        ],
    )
    def test_unknown_ids_get_default_rating(self, client, user_id, movie_id):
        """Test that IDs absent from training still get a valid rating."""
        response = client.post(
            "/predict", json={"user_id": user_id, "movie_id": movie_id}
        )
        assert response.status_code == 200
        assert response.json()["user_id"] == user_id
        assert 1.0 <= response.json()["predicted_rating"] <= 5.0

    def test_both_unknown_returns_global_mean(self, client):
        """Test the documented fallback for a completely unknown pair."""
        rating = client.post(
            "/predict", json={"user_id": "nobody", "movie_id": "nothing"}
        ).json()["predicted_rating"]
        assert rating == pytest.approx(main.model.model.trainset.global_mean, abs=0.01)

    def test_spaces_around_ids_are_ignored(self, client):
        """Test that ' 196 ' is the same user as '196'."""
        padded = client.post("/predict", json={"user_id": " 196 ", "movie_id": "242 "})
        assert padded.json() == client.post("/predict", json=VALID).json()


# =============================================================================
# Error Handling Tests
# =============================================================================
class TestErrorHandling:
    """Tests for 503 and 500 responses."""

    @pytest.mark.parametrize(
        "path, body", [("/predict", VALID), ("/predict/batch", {"predictions": [VALID]})]
    )
    def test_no_model_returns_503(self, no_model, path, body):
        """Test that predictions are refused while no model is loaded."""
        response = no_model.post(path, json=body)
        assert response.status_code == 503
        assert response.json() == {"detail": "Model not loaded"}

    @pytest.mark.parametrize(
        "path, body", [("/predict", VALID), ("/predict/batch", {"predictions": [VALID]})]
    )
    def test_model_failure_returns_500(self, client, monkeypatch, path, body):
        """Test that a model error gives 500 without leaking its message."""

        def fail(*args):
            raise RuntimeError("secret internal detail")

        monkeypatch.setattr(main.model, "predict", fail)
        response = client.post(path, json=body)
        assert response.status_code == 500
        assert "secret" not in response.text

    def test_api_starts_without_model_file(self, client, monkeypatch, tmp_path):
        """Test that the API starts, but unhealthy, when the file is missing."""
        monkeypatch.setattr(main, "model", None)
        monkeypatch.setattr(
            main, "MovieRatingModel", lambda: MovieRatingModel(tmp_path / "none.pkl")
        )
        with TestClient(main.app) as broken_client:
            assert broken_client.get("/health").json()["model_loaded"] is False


# =============================================================================
# Model Wrapper Tests
# =============================================================================
class TestModelWrapper:
    """Tests for MovieRatingModel itself."""

    def test_missing_file(self, tmp_path):
        """Test that a missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            MovieRatingModel(tmp_path / "none.pkl")

    def test_corrupt_file(self, tmp_path):
        """Test that a file that is not a pickle raises ValueError."""
        path = tmp_path / "bad.pkl"
        path.write_bytes(b"not a pickle")
        with pytest.raises(ValueError, match="Invalid model file"):
            MovieRatingModel(path)

    def test_pickle_that_is_not_a_model(self, tmp_path):
        """Test that a pickle of something else raises ValueError."""
        path = tmp_path / "dict.pkl"
        path.write_bytes(pickle.dumps({"a": 1}))
        with pytest.raises(ValueError, match="no predict"):
            MovieRatingModel(path)

    def test_model_file_contains_no_ratings(self):
        """Test that the committed model does not redistribute MovieLens data."""
        trainset = MovieRatingModel().model.trainset
        assert trainset.n_users == 943
        assert not any(trainset.ur.values())
        assert not any(trainset.ir.values())

    def test_predict_batch_matches_single(self):
        """Test that batch results equal single results, in order."""
        model = MovieRatingModel()
        pairs = [("196", "242"), ("22", "50"), ("999999", "1")]
        assert model.predict_batch(pairs) == [model.predict(u, m) for u, m in pairs]


# =============================================================================
# Model Info Endpoint Tests
# =============================================================================
class TestModelInfoEndpoint:
    """Tests for the /model/info endpoint."""

    def test_model_info_returns_200(self, client):
        """Test that model info endpoint returns 200."""
        assert client.get("/model/info").status_code == 200

    def test_model_info_contains_version(self, client):
        """Test that model info contains version and training metrics."""
        data = client.get("/model/info").json()
        assert data["model_version"] == MODEL_VERSION
        assert data["is_loaded"] is True
        assert 0 < data["metrics"]["cv_rmse"] < 1.0

    def test_model_info_without_model(self, no_model):
        """Test that model info still answers when no model is loaded."""
        response = no_model.get("/model/info")
        assert response.status_code == 200
        assert response.json()["is_loaded"] is False


# =============================================================================
# Batch Prediction Tests
# =============================================================================
class TestBatchPredictEndpoint:
    """Tests for the /predict/batch endpoint."""

    def test_batch_predict_multiple_items(self, client):
        """Test batch prediction with multiple items, keeping their order."""
        items = [VALID, {"user_id": "22", "movie_id": "50"}]
        response = client.post("/predict/batch", json={"predictions": items})
        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] == 2
        assert data["predictions"] == [
            client.post("/predict", json=item).json() for item in items
        ]

    def test_batch_predict_empty_list(self, client):
        """Test batch prediction with empty list."""
        response = client.post("/predict/batch", json={"predictions": []})
        assert response.status_code == 200
        assert response.json() == {"predictions": [], "total_count": 0}

    def test_batch_predict_invalid_item(self, client):
        """Test that one invalid item rejects the whole batch."""
        body = {"predictions": [VALID, {"user_id": "22"}]}
        assert client.post("/predict/batch", json=body).status_code == 422

    def test_batch_predict_too_large(self, client):
        """Test that a batch above the limit is rejected."""
        body = {"predictions": [VALID] * (MAX_BATCH_SIZE + 1)}
        assert client.post("/predict/batch", json=body).status_code == 422


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
