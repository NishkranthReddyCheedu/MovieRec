"""Turn your own CSV files into the Parquet files MovieRec trains on.

    python scripts/prepare_data.py --ratings ratings.csv --movies movies.csv \
        [--users users.csv] [--out-dir data-custom]

Writes custom-ratings.parquet, custom-movies.parquet and custom-users.parquet
into --out-dir; train on them with
`python -m movierec.train --dataset custom --data-dir data-custom`.

Accepted columns (MovieLens CSV names such as userId / movieId / rating / title
work as they are):

  ratings.csv  user_id, movie_id, rating            required
               timestamp (Unix seconds or a date)   optional, needed for evaluate.py
  movies.csv   movie_id, title                      required
               release_year                         optional (else read from "Title (1995)")
               genres  ("Comedy|Drama")             optional, recommended
  users.csv    user_id                              optional file; every column but
               gender (0/1 or F/M), age, occupation, zip_code   user_id is optional

Users who are missing from users.csv, or every user if there is no users.csv,
get the defaults below. Send the same values to the API for them.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

DEFAULT_USER = {
    "user_gender": 0,
    "user_zip_code": "unknown",
    "user_bucketized_age": 0.0,
    "user_occupation_label": 0,
}

# Accepted column names (lower-cased, without "_" and " ") -> MovieRec name.
ALIASES = {
    "userid": "user_id",
    "user": "user_id",
    "movieid": "movie_id",
    "itemid": "movie_id",
    "movie": "movie_id",
    "rating": "user_rating",
    "userrating": "user_rating",
    "timestamp": "timestamp",
    "time": "timestamp",
    "date": "timestamp",
    "title": "movie_title",
    "movietitle": "movie_title",
    "genres": "movie_genres",
    "genre": "movie_genres",
    "moviegenres": "movie_genres",
    "year": "movie_release_year",
    "releaseyear": "movie_release_year",
    "movieyear": "movie_release_year",
    "moviereleaseyear": "movie_release_year",
    "gender": "user_gender",
    "sex": "user_gender",
    "usergender": "user_gender",
    "age": "user_bucketized_age",
    "userage": "user_bucketized_age",
    "userbucketizedage": "user_bucketized_age",
    "occupation": "user_occupation_label",
    "useroccupation": "user_occupation_label",
    "useroccupationlabel": "user_occupation_label",
    "zip": "user_zip_code",
    "zipcode": "user_zip_code",
    "userzipcode": "user_zip_code",
}

# The API only accepts ids made of these characters (see movierec/api/schemas.py).
ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")


class DataError(ValueError):
    """The input files cannot be used; the message says how to fix them."""


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise DataError(f"File not found: {path}")
    # sep=None sniffs commas, semicolons or tabs.
    frame = pd.read_csv(path, sep=None, engine="python", dtype=str, keep_default_na=False)
    renamed = {}
    for column in frame.columns:
        key = column.strip().lower().replace("_", "").replace(" ", "")
        renamed[column] = ALIASES.get(key, column.strip().lower())
    return frame.rename(columns=renamed)


def _require(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise DataError(
            f"{name} is missing column(s) {missing}. Columns found: {list(frame.columns)}"
        )


def _check_ids(values: pd.Series, what: str) -> None:
    bad = values[~values.str.match(ID_PATTERN)]
    if len(bad):
        raise DataError(
            f"{len(bad)} {what} value(s) are empty, longer than 32 characters or contain "
            f"characters other than letters, digits, '_', '.', '-'. Examples: "
            f"{bad.unique()[:5].tolist()}"
        )


def _gender(value: str) -> int:
    text = str(value).strip().lower()
    if text in {"", "nan"}:
        return DEFAULT_USER["user_gender"]
    if text in {"0", "f", "female", "w", "woman"}:
        return 0
    if text in {"1", "m", "male", "man"}:
        return 1
    raise DataError(f"Unknown gender {value!r}: use 0/1 or F/M (the model has two values)")


def _timestamps(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        return numeric.astype("int64")
    dates = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    if dates.isna().any():
        raise DataError(
            f"timestamp must be Unix seconds or a date; cannot read "
            f"{values[dates.isna()].unique()[:5].tolist()}"
        )
    # Unix seconds, whatever resolution pandas stores the dates in.
    return ((dates - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")


def prepare_ratings(raw: pd.DataFrame) -> pd.DataFrame:
    _require(raw, ["user_id", "movie_id", "user_rating"], "ratings file")
    ratings = raw[["user_id", "movie_id", "user_rating"]].copy()
    ratings["user_id"] = ratings["user_id"].str.strip()
    ratings["movie_id"] = ratings["movie_id"].str.strip()
    _check_ids(ratings["user_id"], "user_id")
    _check_ids(ratings["movie_id"], "movie_id")

    ratings["user_rating"] = pd.to_numeric(ratings["user_rating"], errors="coerce")
    if ratings["user_rating"].isna().any():
        bad = raw.loc[ratings["user_rating"].isna(), "user_rating"].unique()[:5].tolist()
        raise DataError(f"rating must be a number; cannot read {bad}")

    if "timestamp" in raw.columns:
        ratings["timestamp"] = _timestamps(raw["timestamp"].str.strip())
        # A user who rated the same movie twice: keep the latest rating.
        ratings = ratings.sort_values("timestamp")
    else:
        print(
            "note: no timestamp column; evaluate.py will use a random split instead of a time split"
        )
        ratings["timestamp"] = 0
    before = len(ratings)
    ratings = ratings.drop_duplicates(["user_id", "movie_id"], keep="last")
    if len(ratings) < before:
        print(
            f"note: dropped {before - len(ratings)} repeated (user, movie) ratings, kept the latest"
        )
    return ratings.reset_index(drop=True)


def prepare_movies(raw: pd.DataFrame) -> pd.DataFrame:
    _require(raw, ["movie_id", "movie_title"], "movies file")
    movies = pd.DataFrame(
        {"movie_id": raw["movie_id"].str.strip(), "movie_title": raw["movie_title"].str.strip()}
    )
    _check_ids(movies["movie_id"], "movie_id")
    if "movie_release_year" in raw.columns:
        years = raw["movie_release_year"].str.strip().str.extract(r"(\d{4})")[0]
    else:
        # MovieLens style: "Toy Story (1995)" -> title "Toy Story", year "1995".
        years = movies["movie_title"].str.extract(r"\((\d{4})\)\s*$")[0]
        movies["movie_title"] = movies["movie_title"].str.replace(
            r"\s*\(\d{4}\)\s*$", "", regex=True
        )
    movies["movie_release_year"] = years  # NaN when unknown; training uses a placeholder
    if "movie_genres" in raw.columns:  # kept as text; the loader normalizes it
        movies["movie_genres"] = raw["movie_genres"].str.strip()
    movies.loc[movies["movie_title"] == "", "movie_title"] = "unknown"
    if movies["movie_id"].duplicated().any():
        dupes = movies.loc[movies["movie_id"].duplicated(), "movie_id"].unique()[:5].tolist()
        raise DataError(f"movie_id must be unique in the movies file; repeated: {dupes}")
    return movies


def prepare_users(raw: pd.DataFrame | None, user_ids: pd.Series) -> pd.DataFrame:
    users = pd.DataFrame({"user_id": sorted(user_ids.unique())})
    if raw is not None:
        _require(raw, ["user_id"], "users file")
        given = raw.drop_duplicates("user_id").copy()
        given["user_id"] = given["user_id"].str.strip()
        users = users.merge(given, on="user_id", how="left")
    for column, default in DEFAULT_USER.items():
        if column not in users.columns:
            users[column] = default
        users[column] = users[column].astype(object).replace("", None).fillna(default)

    users["user_gender"] = users["user_gender"].map(_gender).astype("int64")
    users["user_zip_code"] = users["user_zip_code"].astype(str).str.strip()
    _check_ids(users["user_zip_code"], "zip_code")
    for column, low, high in [("user_bucketized_age", 0, 120), ("user_occupation_label", 0, 100)]:
        values = pd.to_numeric(users[column], errors="coerce")
        if values.isna().any() or not values.between(low, high).all():
            raise DataError(f"{column} must be a number between {low} and {high}")
        users[column] = values
    users["user_bucketized_age"] = users["user_bucketized_age"].astype("float64")
    users["user_occupation_label"] = users["user_occupation_label"].astype("int64")
    return users[["user_id", *DEFAULT_USER]]


def prepare(
    ratings_csv: Path, movies_csv: Path, users_csv: Path | None, out_dir: Path
) -> dict[str, pd.DataFrame]:
    ratings = prepare_ratings(_read_csv(ratings_csv))
    movies = prepare_movies(_read_csv(movies_csv))

    unknown = ~ratings["movie_id"].isin(movies["movie_id"])
    if unknown.any():
        print(f"warning: dropped {unknown.sum()} ratings of movies missing from the movies file")
        ratings = ratings[~unknown]
    if ratings.empty:
        raise DataError("No ratings left: do the movie ids in both files match?")

    users = prepare_users(_read_csv(users_csv) if users_csv else None, ratings["user_id"])

    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"ratings": ratings, "movies": movies, "users": users}
    for kind, frame in tables.items():
        frame.to_parquet(out_dir / f"custom-{kind}.parquet", index=False)
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--ratings", type=Path, required=True, help="CSV of ratings")
    parser.add_argument("--movies", type=Path, required=True, help="CSV of movies")
    parser.add_argument("--users", type=Path, default=None, help="CSV of users (optional)")
    parser.add_argument("--out-dir", type=Path, default=Path("data-custom"))
    args = parser.parse_args(argv)
    try:
        tables = prepare(args.ratings, args.movies, args.users, args.out_dir)
    except DataError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    ratings, movies, users = tables["ratings"], tables["movies"], tables["users"]
    print(
        f"Wrote {len(ratings)} ratings, {len(movies)} movies, {len(users)} users to {args.out_dir}/"
    )
    per_user = ratings.groupby("user_id").size()
    print(
        f"Ratings per user: min {per_user.min()}, median {per_user.median():.0f}; "
        f"rating values: {sorted(ratings['user_rating'].unique().tolist())[:10]}"
    )
    if len(ratings) < 10_000:
        print("note: under 10,000 ratings; results will be noisy")
    print(f"\nNext: python scripts/evaluate.py --dataset custom --data-dir {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
