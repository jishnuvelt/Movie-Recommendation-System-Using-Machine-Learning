from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:
    """Item-based collaborative filtering recommender."""

    def __init__(self, min_rating: float = 0.5) -> None:
        self.min_rating = min_rating
        self.movies: pd.DataFrame | None = None
        self.ratings: pd.DataFrame | None = None
        self.user_movie_matrix: pd.DataFrame | None = None
        self.item_similarity: pd.DataFrame | None = None
        self.movie_stats: pd.DataFrame | None = None

    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame) -> "MovieRecommender":
        self.ratings = ratings.copy()
        self.movies = movies.copy()

        self.user_movie_matrix = self.ratings.pivot_table(
            index="user_id",
            columns="movie_id",
            values="rating",
            aggfunc="mean",
        )

        filled_matrix = self.user_movie_matrix.fillna(0)
        similarity = cosine_similarity(filled_matrix.T)
        self.item_similarity = pd.DataFrame(
            similarity,
            index=filled_matrix.columns,
            columns=filled_matrix.columns,
        )

        self.movie_stats = (
            self.ratings.groupby("movie_id")["rating"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_rating", "count": "rating_count"})
        )
        return self

    def recommend_for_user(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        self._require_fit()
        assert self.user_movie_matrix is not None

        if user_id not in self.user_movie_matrix.index:
            return self.popular_movies(top_n)

        user_ratings = self.user_movie_matrix.loc[user_id].dropna()
        scores = self._score_unseen_movies(user_ratings)
        return self._format_recommendations(scores, top_n)

    def recommend_from_liked_movies(
        self, liked_movie_ids: list[int], top_n: int = 5
    ) -> pd.DataFrame:
        self._require_fit()
        if not liked_movie_ids:
            return self.popular_movies(top_n)

        assert self.item_similarity is not None
        known_movie_ids = [
            movie_id for movie_id in liked_movie_ids if movie_id in self.item_similarity.index
        ]
        if not known_movie_ids:
            return self.popular_movies(top_n)

        pseudo_ratings = pd.Series(
            data=np.full(len(known_movie_ids), 5.0),
            index=pd.Index(known_movie_ids, name="movie_id"),
        )
        scores = self._score_unseen_movies(pseudo_ratings, exclude=set(known_movie_ids))
        return self._format_recommendations(scores, top_n)

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        self._require_fit()
        assert self.user_movie_matrix is not None

        if user_id not in self.user_movie_matrix.index:
            return float(self._movie_average(movie_id))

        user_ratings = self.user_movie_matrix.loc[user_id].dropna()
        if movie_id not in self.item_similarity.index or user_ratings.empty:
            return float(self._movie_average(movie_id))

        similarities = self.item_similarity.loc[movie_id, user_ratings.index]
        positive = similarities > 0
        if not positive.any():
            return float(self._movie_average(movie_id))

        weighted_sum = np.dot(similarities[positive], user_ratings[positive])
        similarity_sum = similarities[positive].sum()
        return float(np.clip(weighted_sum / similarity_sum, self.min_rating, 5.0))

    def popular_movies(self, top_n: int = 5) -> pd.DataFrame:
        self._require_fit()
        assert self.movie_stats is not None

        scores = self.movie_stats.assign(
            score=lambda frame: frame["avg_rating"] * np.log1p(frame["rating_count"])
        )["score"]
        return self._format_recommendations(scores, top_n)

    def _score_unseen_movies(
        self, user_ratings: pd.Series, exclude: set[int] | None = None
    ) -> pd.Series:
        assert self.item_similarity is not None

        exclude = exclude or set(user_ratings.index)
        candidate_ids = self.item_similarity.index.difference(list(exclude))
        scores: dict[int, float] = {}

        for movie_id in candidate_ids:
            similarities = self.item_similarity.loc[movie_id, user_ratings.index]
            positive = similarities > 0
            if positive.any():
                scores[int(movie_id)] = float(
                    np.dot(similarities[positive], user_ratings[positive])
                    / similarities[positive].sum()
                )

        return pd.Series(scores, name="score").sort_values(ascending=False)

    def _format_recommendations(self, scores: pd.Series, top_n: int) -> pd.DataFrame:
        assert self.movies is not None
        assert self.movie_stats is not None

        if scores.empty:
            scores = self.movie_stats["avg_rating"].rename("score")

        result = (
            scores.head(top_n)
            .rename("score")
            .reset_index()
            .rename(columns={"index": "movie_id"})
            .merge(self.movies, on="movie_id", how="left")
            .merge(self.movie_stats.reset_index(), on="movie_id", how="left")
        )
        return result[["movie_id", "title", "genres", "score", "avg_rating", "rating_count"]]

    def _movie_average(self, movie_id: int) -> float:
        assert self.movie_stats is not None
        if movie_id in self.movie_stats.index:
            return float(self.movie_stats.loc[movie_id, "avg_rating"])
        return float(self.movie_stats["avg_rating"].mean())

    def _require_fit(self) -> None:
        if self.item_similarity is None:
            raise RuntimeError("Call fit(ratings, movies) before requesting recommendations.")
