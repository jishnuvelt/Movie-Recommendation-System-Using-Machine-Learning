from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .recommender import MovieRecommender


def leave_one_out_split(
    ratings: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    test_indices: list[int] = []

    for _, group in ratings.groupby("user_id"):
        if len(group) >= 2:
            test_indices.append(int(rng.choice(group.index.to_numpy())))

    test = ratings.loc[test_indices].copy()
    train = ratings.drop(index=test_indices).copy()
    return train, test


def evaluate_model(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    top_k: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    train, test = leave_one_out_split(ratings, random_state=random_state)
    model = MovieRecommender().fit(train, movies)

    predictions = [
        model.predict_rating(int(row.user_id), int(row.movie_id))
        for row in test.itertuples(index=False)
    ]

    actual = test["rating"].to_numpy()
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mae = mean_absolute_error(actual, predictions)

    hits = 0
    for row in test.itertuples(index=False):
        recs = model.recommend_for_user(int(row.user_id), top_n=top_k)
        if int(row.movie_id) in set(recs["movie_id"]):
            hits += 1

    return {
        "rmse": float(rmse),
        "mae": float(mae),
        f"hit_rate_at_{top_k}": hits / len(test) if len(test) else 0.0,
        "train_ratings": float(len(train)),
        "test_ratings": float(len(test)),
    }
