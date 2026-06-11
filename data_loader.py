from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_movies(path: str | Path = DATA_DIR / "movies.csv") -> pd.DataFrame:
    movies = pd.read_csv(path)
    required = {"movie_id", "title", "genres"}
    missing = required.difference(movies.columns)
    if missing:
        raise ValueError(f"Movies file is missing columns: {sorted(missing)}")
    return movies


def load_ratings(path: str | Path = DATA_DIR / "ratings.csv") -> pd.DataFrame:
    ratings = pd.read_csv(path)
    required = {"user_id", "movie_id", "rating"}
    missing = required.difference(ratings.columns)
    if missing:
        raise ValueError(f"Ratings file is missing columns: {sorted(missing)}")
    return ratings
