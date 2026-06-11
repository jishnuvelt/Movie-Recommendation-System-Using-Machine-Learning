import argparse

from src.data_loader import load_movies, load_ratings
from src.evaluate import evaluate_model
from src.recommender import MovieRecommender


def main() -> None:
    parser = argparse.ArgumentParser(description="Movie recommendation system")
    parser.add_argument("--user-id", type=int, default=1, help="Existing user id")
    parser.add_argument("--top-n", type=int, default=5, help="Number of recommendations")
    parser.add_argument(
        "--liked",
        type=int,
        nargs="*",
        default=None,
        help="Movie ids liked by a new user, for example: --liked 1 2 3",
    )
    parser.add_argument("--evaluate", action="store_true", help="Show evaluation metrics")
    args = parser.parse_args()

    movies = load_movies()
    ratings = load_ratings()
    model = MovieRecommender().fit(ratings, movies)

    if args.evaluate:
        metrics = evaluate_model(ratings, movies, top_k=args.top_n)
        print("Evaluation")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")
        print()

    if args.liked is not None:
        recommendations = model.recommend_from_liked_movies(args.liked, top_n=args.top_n)
        print(f"Recommendations based on liked movies: {args.liked}")
    else:
        recommendations = model.recommend_for_user(args.user_id, top_n=args.top_n)
        print(f"Recommendations for user {args.user_id}")

    for row in recommendations.itertuples(index=False):
        print(
            f"{row.title} | {row.genres} | score={row.score:.2f} "
            f"| avg={row.avg_rating:.2f} | ratings={int(row.rating_count)}"
        )


if __name__ == "__main__":
    main()
