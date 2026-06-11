# Movie Recommendation System

A Python machine learning project that recommends movies from user-rating data using item-based collaborative filtering.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn

## Features

- Loads movie and user-rating datasets from CSV files.
- Builds a user-movie ratings matrix.
- Computes movie-to-movie similarity with cosine similarity.
- Recommends unseen movies for existing users.
- Supports cold-start recommendations from liked movie IDs.
- Evaluates recommendation quality with RMSE, MAE, and Hit Rate@K.

## Project Structure

```text
.
+-- app.py
+-- data/
|   +-- movies.csv
|   +-- ratings.csv
+-- src/
|   +-- data_loader.py
|   +-- evaluate.py
|   +-- recommender.py
+-- tests/
|   +-- test_recommender.py
+-- requirements.txt
```

## Setup

Install Python 3.10 or newer, then run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If `python` opens the Microsoft Store on Windows, install Python from https://www.python.org/downloads/ and enable "Add Python to PATH" during installation.

## Usage

Recommend movies for an existing user:

```bash
python app.py --user-id 1 --top-n 5
```

Recommend movies for a new user based on liked movies:

```bash
python app.py --liked 1 2 3 --top-n 5
```

Run evaluation:

```bash
python app.py --evaluate --top-n 5
```

Run tests:

```bash
pytest
```

## How It Works

The system creates a user-movie matrix where rows are users and columns are movies. Missing ratings are filled with zero only for similarity calculation. Scikit-learn computes cosine similarity between movie vectors. For each user, the model scores unseen movies using a weighted average of the user's previous ratings and the similarity of each candidate movie to those rated movies.

For users who are not in the ratings dataset, the system falls back to popular movies using average rating and rating count.
