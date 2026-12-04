"""Rebuild the data/*.parquet files from MovieLens (via TensorFlow Datasets).

    pip install tensorflow-datasets
    python scripts/dataset.py --size 100k

The ratings file of TFDS repeats every user and movie feature on every row;
this splits it into de-duplicated users, movies and ratings tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build(size: str, out_dir: Path) -> None:
    try:
        import tensorflow_datasets as tfds
    except ImportError:
        sys.exit("tensorflow-datasets is required: pip install tensorflow-datasets")

    # MovieLens has no train/test split; TFDS puts everything in "train".
    ratings, info = tfds.load(name=f"movielens/{size}-ratings", split="train", with_info=True)
    df = tfds.as_dataframe(ratings, info)
    df = df.map(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ratings
    ratings_df = df[["user_id", "movie_id", "timestamp", "user_rating"]].drop_duplicates()
    ratings_df.to_parquet(out_dir / f"{size}-ratings.parquet", compression="brotli")

    # Movies: the release year is moved out of the title into its own column
    # (missing years stay NaN; the training code maps them to a placeholder).
    movies_df = df[["movie_id", "movie_title", "movie_genres"]].copy()
    movies_df["movie_release_year"] = movies_df["movie_title"].str.extract(r"\((\d{4})\)")[0]
    movies_df["movie_title"] = movies_df["movie_title"].str.replace(
        r"\s*\(\d{4}\)\s*", "", regex=True
    )
    movies_df["movie_genres"] = movies_df["movie_genres"].apply(tuple)
    movies_df = movies_df.drop_duplicates()
    movies_df.to_parquet(out_dir / f"{size}-movies.parquet", compression="brotli")

    # Users: raw_user_age (100k only) and user_occupation_text (duplicate of
    # the label) are dropped; gender is stored as an integer.
    users_df = df[
        ["user_id", "user_gender", "user_zip_code", "bucketized_user_age", "user_occupation_label"]
    ].rename(columns={"bucketized_user_age": "user_bucketized_age"})
    users_df = users_df.assign(user_gender=users_df["user_gender"].astype(int)).drop_duplicates()
    users_df.to_parquet(out_dir / f"{size}-users.parquet", compression="brotli")

    print(f"Wrote {len(ratings_df)} ratings, {len(movies_df)} movies, {len(users_df)} users")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--size", choices=["100k", "1m", "10m", "20m", "25m"], default="100k")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    build(args.size, args.out_dir)


if __name__ == "__main__":
    main()
