"""Loading and preparing the MovieLens Parquet files.

Pure pandas, so the API can use it without importing TensorFlow-heavy code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from movierec.features import (
    MOVIE_FEATURES,
    RATING_LABEL,
    USER_FEATURES,
    normalize_genres,
    normalize_release_year,
)

# "custom" is for your own data, prepared with scripts/prepare_data.py.
DATASETS = ("100k", "1m", "custom")


@dataclass(frozen=True)
class MovieLens:
    users: pd.DataFrame
    movies: pd.DataFrame
    ratings: pd.DataFrame

    def training_frame(self) -> pd.DataFrame:
        """Ratings joined with user and movie features (one row per rating), plus timestamp."""
        frame = self.ratings.merge(self.users, on="user_id", validate="many_to_one")
        frame = frame.merge(self.movies, on="movie_id", validate="many_to_one")
        return frame[[*USER_FEATURES, *MOVIE_FEATURES, RATING_LABEL, "timestamp"]]


def load_movielens(data_dir: str | Path, dataset: str = "100k") -> MovieLens:
    """Load and clean the users, movies and ratings files of one dataset."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    data_dir = Path(data_dir)

    def read(kind: str) -> pd.DataFrame:
        path = data_dir / f"{dataset}-{kind}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing data file: {path}")
        return pd.read_parquet(path)

    users = read("users")
    movies = read("movies")
    ratings = read("ratings")

    users = users[list(USER_FEATURES)].copy()
    users["user_id"] = users["user_id"].astype(str)
    users["user_zip_code"] = users["user_zip_code"].astype(str)
    users["user_gender"] = users["user_gender"].astype(np.int32)
    users["user_bucketized_age"] = users["user_bucketized_age"].astype(np.float32)
    users["user_occupation_label"] = users["user_occupation_label"].astype(np.int32)

    if "movie_genres" not in movies.columns:  # optional: older or custom files
        movies = movies.assign(movie_genres=None)
    movies = movies[list(MOVIE_FEATURES)].copy()
    movies["movie_id"] = movies["movie_id"].astype(str)
    movies["movie_title"] = movies["movie_title"].astype(str)
    movies["movie_release_year"] = movies["movie_release_year"].map(normalize_release_year)
    movies["movie_genres"] = movies["movie_genres"].map(normalize_genres)

    if "timestamp" not in ratings.columns:
        ratings = ratings.assign(timestamp=0)
    ratings = ratings[["user_id", "movie_id", RATING_LABEL, "timestamp"]].copy()
    ratings["timestamp"] = ratings["timestamp"].fillna(0).astype(np.int64)
    ratings["user_id"] = ratings["user_id"].astype(str)
    ratings["movie_id"] = ratings["movie_id"].astype(str)
    ratings[RATING_LABEL] = ratings[RATING_LABEL].astype(np.float32)

    return MovieLens(users=users, movies=movies, ratings=ratings)


SPLITS = ("time", "random")


def split_frame(
    frame: pd.DataFrame, train_fraction: float, seed: int, by: str = "random"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings into train / validation.

    ``by="time"``: the oldest ``train_fraction`` of the ratings train and the newest
    validate, which is how the model is used on live data (predict what comes next).
    Falls back to a random split when the ratings have no timestamps.
    ``by="random"``: a deterministic shuffle.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")
    if by not in SPLITS:
        raise ValueError(f"by must be one of {SPLITS}, got {by!r}")
    if by == "time" and has_timestamps(frame):
        ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    else:
        ordered = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_train = int(len(ordered) * train_fraction)
    return ordered.iloc[:n_train], ordered.iloc[n_train:]


def has_timestamps(frame: pd.DataFrame) -> bool:
    return "timestamp" in frame.columns and frame["timestamp"].nunique() > 1
