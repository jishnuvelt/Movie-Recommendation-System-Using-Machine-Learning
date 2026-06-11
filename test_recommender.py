from src.data_loader import load_movies, load_ratings
from src.evaluate import evaluate_model
from src.recommender import MovieRecommender


def test_recommend_for_existing_user_returns_unseen_movies():
    movies = load_movies()
    ratings = load_ratings()
    model = MovieRecommender().fit(ratings, movies)

    recommendations = model.recommend_for_user(1, top_n=3)
    seen = set(ratings.loc[ratings["user_id"] == 1, "movie_id"])

    assert len(recommendations) == 3
    assert not seen.intersection(set(recommendations["movie_id"]))


def test_cold_start_user_gets_popular_movies():
    movies = load_movies()
    ratings = load_ratings()
    model = MovieRecommender().fit(ratings, movies)

    recommendations = model.recommend_for_user(999, top_n=4)

    assert len(recommendations) == 4
    assert recommendations["score"].is_monotonic_decreasing


def test_evaluation_returns_metrics():
    metrics = evaluate_model(load_ratings(), load_movies(), top_k=5)

    assert metrics["rmse"] >= 0
    assert metrics["mae"] >= 0
    assert 0 <= metrics["hit_rate_at_5"] <= 1
