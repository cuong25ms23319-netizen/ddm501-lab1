"""
Script to train and save the movie rating prediction model.

This script:
1. Downloads the MovieLens 100K dataset
2. Trains an SVD model using collaborative filtering
3. Evaluates the model with cross-validation
4. Saves the trained model, and a JSON file with its metrics, to disk

Usage:
    python scripts/train_model.py
"""

import json
import pickle
import platform
from pathlib import Path

import numpy
import surprise
from surprise import SVD, Dataset
from surprise.model_selection import KFold, cross_validate

SEED = 42
PARAMS = {
    "n_factors": 100,  # Number of latent factors
    "n_epochs": 20,    # Number of training epochs
    "lr_all": 0.005,   # Learning rate
    "reg_all": 0.02,   # Regularization term
}


def strip_ratings(model):
    """
    Remove the individual ratings that Surprise keeps inside a fitted model.

    The MovieLens licence does not allow redistributing the data, and the model
    file is committed to Git. SVD only needs to know which users and movies it
    has seen, so the IDs are kept and predictions do not change.
    """
    trainset = model.trainset
    _ = trainset.global_mean  # Computed on first access, so read it before removal
    trainset.ur = dict.fromkeys(trainset.ur, ())
    trainset.ir = dict.fromkeys(trainset.ir, ())


def main():
    """Main function to train and save the model."""
    
    print("=" * 60)
    print("Movie Rating Prediction Model Training")
    print("=" * 60)
    
    # Create models directory if it doesn't exist
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "svd_model.pkl"
    
    # ==========================================================================
    # Step 1: Load data
    # ==========================================================================
    print("\n[1/4] Loading MovieLens 100K dataset...")
    data = Dataset.load_builtin('ml-100k', prompt=False)
    print("      Dataset loaded successfully!")
    print("      - This dataset contains 100,000 ratings")
    print("      - From 943 users on 1,682 movies")
    
    # ==========================================================================
    # Step 2: Cross-validation
    # ==========================================================================
    print("\n[2/4] Performing cross-validation...")
    
    # Define the SVD model
    model = SVD(random_state=SEED, **PARAMS)
    
    # Run 5-fold cross-validation
    cv_results = cross_validate(
        model, 
        data, 
        measures=['RMSE', 'MAE'], 
        cv=KFold(n_splits=5, random_state=SEED),
        verbose=True
    )
    
    print("\n      Cross-validation results:")
    print(f"      - Mean RMSE: {cv_results['test_rmse'].mean():.4f}")
    print(f"      - Mean MAE:  {cv_results['test_mae'].mean():.4f}")
    
    # ==========================================================================
    # Step 3: Train on full dataset
    # ==========================================================================
    print("\n[3/4] Training on full dataset...")
    
    trainset = data.build_full_trainset()
    model.fit(trainset)
    
    pairs = [("196", "242"), ("22", "50"), ("196", "none"), ("none", "none")]
    before = [model.predict(user, movie).est for user, movie in pairs]
    strip_ratings(model)
    assert before == [model.predict(user, movie).est for user, movie in pairs]

    print("      Training completed!")
    
    # ==========================================================================
    # Step 4: Save model
    # ==========================================================================
    print(f"\n[4/4] Saving model to {model_path}...")
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    metadata = {
        "metrics": {
            "cv_rmse": round(float(cv_results["test_rmse"].mean()), 4),
            "cv_mae": round(float(cv_results["test_mae"].mean()), 4),
        },
        "training": {
            "dataset": "ml-100k",
            "n_ratings": trainset.n_ratings,
            "seed": SEED,
            "params": PARAMS,
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "scikit_surprise": surprise.__version__,
        },
    }
    model_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")

    print("      Model saved successfully!")
    
    # ==========================================================================
    # Test prediction
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Testing the model...")
    print("=" * 60)
    
    # Test prediction for user 196 and movie 242
    test_user = "196"
    test_movie = "242"
    prediction = model.predict(test_user, test_movie)
    
    print("\nSample prediction:")
    print(f"  User ID:           {test_user}")
    print(f"  Movie ID:          {test_movie}")
    print(f"  Predicted Rating:  {prediction.est:.2f}")
    
    print("\n" + "=" * 60)
    print("Training complete! You can now run the API.")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Start the API: uvicorn app.main:app --reload")
    print("  2. Open docs:     http://localhost:8000/docs")
    print("  3. Test predict:  POST /predict with user_id and movie_id")


if __name__ == "__main__":
    main()
