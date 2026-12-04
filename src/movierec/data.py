"""Loading and preparing the MovieLens Parquet files.

Pure pandas, so the API can use it without importing TensorFlow-heavy code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from movierec.features import MOVIE_FEATURES, RATING_LABEL, USER_FEATURES, normalize_release_year

DATASETS = ("100k", "1m")


@dataclass(frozen=True)
class MovieLens:
    users: pd.DataFrame
    movies: pd.DataFrame
    ratings: pd.DataFrame

    def training_frame(self) -> pd.DataFrame:
        """Ratings joined with user and movie features (one row per rating)."""
        frame = self.ratings.merge(self.users, on="user_id", validate="many_to_one")
        frame = frame.merge(self.movies, on="movie_id", validate="many_to_one")
        return frame[[*USER_FEATURES, *MOVIE_FEATURES, RATING_LABEL]]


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

    movies = movies[list(MOVIE_FEATURES)].copy()
    movies["movie_id"] = movies["movie_id"].astype(str)
    movies["movie_title"] = movies["movie_title"].astype(str)
    movies["movie_release_year"] = movies["movie_release_year"].map(normalize_release_year)

    ratings = ratings[["user_id", "movie_id", RATING_LABEL]].copy()
    ratings["user_id"] = ratings["user_id"].astype(str)
    ratings["movie_id"] = ratings["movie_id"].astype(str)
    ratings[RATING_LABEL] = ratings[RATING_LABEL].astype(np.float32)

    return MovieLens(users=users, movies=movies, ratings=ratings)


def split_frame(
    frame: pd.DataFrame, train_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shuffle the whole frame deterministically and split it into train / validation."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")
    shuffled = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_train = int(len(shuffled) * train_fraction)
    return shuffled.iloc[:n_train], shuffled.iloc[n_train:]
