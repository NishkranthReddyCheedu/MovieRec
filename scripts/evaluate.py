"""Check how well MovieRec predicts the future, with one command.

    python scripts/evaluate.py                                    # our MovieLens 100k
    python scripts/evaluate.py --dataset custom --data-dir data-custom   # your data

1. Splits the ratings by time: the oldest 80% are the "past", the rest the "future"
   (a random 80/20 split if the ratings have no timestamps).
2. Trains a fresh model on the past only (models/ is not touched).
3. Recommends 10 movies to every user who rated something in the future and
   counts how many of those movies the user really rated later, next to a simple
   "most popular movies" baseline.
4. Prints the scores and one user's history, recommendations and actual future.

Everything is written to --work-dir (default runs/evaluation).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's info logs

import movierec  # noqa: F401  (selects Keras 2 before TensorFlow is imported)
from movierec.data import DATASETS, load_movielens
from movierec.inference import Recommender
from movierec.train import EARLY_STOPPING_METRICS, TrainConfig, train


def split_by_time(
    ratings: pd.DataFrame, past_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if ratings["timestamp"].nunique() > 1:
        cutoff = ratings["timestamp"].quantile(past_fraction)
        past = ratings[ratings["timestamp"] < cutoff]
        when = pd.to_datetime(cutoff, unit="s").strftime("%Y-%m-%d %H:%M")
        return past, ratings[ratings["timestamp"] >= cutoff], f"by time (cutoff {when})"
    shuffled = ratings.sample(frac=1.0, random_state=seed)
    n_past = int(len(shuffled) * past_fraction)
    return shuffled.iloc[:n_past], shuffled.iloc[n_past:], "randomly (no timestamps)"


def user_features(users: pd.DataFrame, user_id: str) -> dict:
    features = users.loc[user_id].to_dict()
    features["user_id"] = user_id
    return features


def evaluate(rec: Recommender, past, future: pd.DataFrame, k: int) -> pd.DataFrame:
    """One row per future user with hit / precision for the model and the baseline."""
    users = past.users.set_index("user_id")
    seen = past.ratings.groupby("user_id")["movie_id"].apply(set)
    popular = past.ratings["movie_id"].value_counts().index.tolist()

    rows = []
    for user_id, group in future.groupby("user_id"):
        user = user_features(users, user_id)
        already = seen.get(user_id, set())
        actual = set(group["movie_id"])
        liked = set(
            group.loc[group["user_rating"] >= group["user_rating"].quantile(0.5), "movie_id"]
        )

        lists = {
            "model, retrieval only": rec.retrieve(user, k),
            "model (as served)": [r.movie.movie_id for r in rec.recommend(user, k)],
            "most popular baseline": [m for m in popular if m not in already][:k],
        }
        row = {"user_id": user_id, "has_past": user_id in seen.index}
        for name, recs in lists.items():
            hits = set(recs) & actual
            row[(name, "hit")] = bool(hits)
            row[(name, "precision")] = len(hits) / k
            row[(name, "liked_hit")] = bool(set(recs) & liked)
        rows.append(row)
    return pd.DataFrame(rows)


def print_scores(results: pd.DataFrame, k: int) -> dict:
    names = list(dict.fromkeys(c[0] for c in results.columns if isinstance(c, tuple)))
    summary = {}
    groups = [
        ("All future users", results),
        ("Users with past ratings", results[results["has_past"]]),
        ("New users (no past ratings)", results[~results["has_past"]]),
    ]
    for title, group in groups:
        if group.empty:
            continue
        print(f"\n{title} ({len(group)})")
        print(f"  {'':28s}{'hit rate':>10s}{'precision':>11s}{'liked hit':>11s}")
        for name in names:
            hit = group[(name, "hit")].mean()
            precision = group[(name, "precision")].mean()
            liked = group[(name, "liked_hit")].mean()
            print(f"  {name:28s}{hit:>10.1%}{precision:>11.3f}{liked:>11.1%}")
            summary.setdefault(title, {})[name] = {
                "hit_rate": hit,
                "precision": precision,
                "liked_hit_rate": liked,
            }
    print(
        f"\n  hit rate  = share of users for whom at least 1 of the {k} movies was rated later\n"
        f"  precision = share of the {k} movies that were rated later\n"
        "  liked hit = like hit rate, counting only movies rated at or above the user's median"
    )
    return summary


def rating_error(rec: Recommender, past, future: pd.DataFrame) -> dict:
    users = past.users.set_index("user_id")
    frame = future.merge(past.movies, on="movie_id")
    actual, predicted = [], []
    for user_id, group in frame.groupby("user_id"):
        movies = group[["movie_id", "movie_title", "movie_release_year"]].to_dict("records")
        predicted += rec.rank(user_features(users, user_id), movies)
        actual += group["user_rating"].tolist()
    actual, predicted = np.array(actual), np.array(predicted)
    mean = past.ratings["user_rating"].mean()
    result = {
        "model_rmse": float(np.sqrt(np.mean((actual - predicted) ** 2))),
        "always_average_rmse": float(np.sqrt(np.mean((actual - mean) ** 2))),
        "correlation": float(np.corrcoef(actual, predicted)[0, 1]),
    }
    print("\nPredicted ratings vs the real future ratings (lower RMSE is better)")
    print(f"  model RMSE                    {result['model_rmse']:.3f}")
    print(f"  always predict the average    {result['always_average_rmse']:.3f}")
    print(f"  correlation with real ratings {result['correlation']:.3f}  (1 = perfect, 0 = none)")
    return result


def show_one_user(rec: Recommender, past, future: pd.DataFrame, user_id: str, k: int) -> None:
    users = past.users.set_index("user_id")
    titles = past.movies.set_index("movie_id")["movie_title"]
    history = past.ratings[past.ratings["user_id"] == user_id]
    upcoming = future[future["user_id"] == user_id]
    actual = set(upcoming["movie_id"])

    print(f"\nExample: user {user_id} ({len(history)} past ratings, {len(upcoming)} future)")
    best = history.sort_values("user_rating", ascending=False).head(5)
    print("  Rated highest in the past:")
    for row in best.itertuples():
        print(f"    {row.user_rating:g}  {titles.get(row.movie_id, row.movie_id)}")
    print("  Recommended (* = the user really rated it later):")
    for item in rec.recommend(user_features(users, user_id), k):
        mark = "*" if item.movie.movie_id in actual else " "
        print(f"   {mark} {item.score:.2f}  {item.movie.title} ({item.movie.release_year})")
    print("  What they actually rated in the future (first 5):")
    for row in upcoming.head(5).itertuples():
        print(f"    {row.user_rating:g}  {titles.get(row.movie_id, row.movie_id)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--dataset", choices=DATASETS, default="100k")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--work-dir", type=Path, default=Path("runs/evaluation"))
    parser.add_argument("--past-fraction", type=float, default=0.8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--pool", type=int, default=100, help="candidates the API orders")
    parser.add_argument(
        "--rating-weight", type=float, default=0.5, help="as RATING_WEIGHT for the API"
    )
    parser.add_argument(
        "--early-stopping-metric", choices=list(EARLY_STOPPING_METRICS), default=None
    )
    parser.add_argument("--no-refit", dest="refit_on_all", action="store_false")
    parser.add_argument(
        "--no-popularity-correction", dest="popularity_correction", action="store_false"
    )
    parser.add_argument("--user", default=None, help="user id for the example")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("tensorflow").setLevel(logging.ERROR)  # hide harmless save warnings

    # 1. Split
    raw = pd.read_parquet(args.data_dir / f"{args.dataset}-ratings.parquet")
    raw = raw.astype({"user_id": str, "movie_id": str})
    past_raw, future, how = split_by_time(raw, args.past_fraction, args.seed)
    past_dir = args.work_dir / "past-data"
    if past_dir.exists():
        shutil.rmtree(past_dir)
    past_dir.mkdir(parents=True)
    for kind in ("users", "movies"):
        shutil.copy(args.data_dir / f"{args.dataset}-{kind}.parquet", past_dir)
    past_raw.to_parquet(past_dir / f"{args.dataset}-ratings.parquet", index=False)
    print(f"Step 1: split {len(raw)} ratings {how}: {len(past_raw)} past / {len(future)} future")

    # 2. Train on the past
    print(f"Step 2: training on the past ({args.epochs} epochs, this takes a few minutes)...")
    model_dir = args.work_dir / "model"
    options = (
        {"early_stopping_metric": args.early_stopping_metric} if args.early_stopping_metric else {}
    )
    train(
        TrainConfig(
            dataset=args.dataset,
            data_dir=past_dir,
            output_dir=model_dir,
            epochs=args.epochs,
            seed=args.seed,
            refit_on_all=args.refit_on_all,
            popularity_correction=args.popularity_correction,
            **options,
        )
    )

    # 3. Evaluate on the future
    print("Step 3: comparing recommendations with what users really did next")
    rec = Recommender(
        model_dir, past_dir, candidate_pool=args.pool, rating_weight=args.rating_weight
    )
    past = load_movielens(past_dir, args.dataset)
    future = future[future["movie_id"].isin(past.movies["movie_id"])]
    results = evaluate(rec, past, future, args.top_k)
    summary = print_scores(results, args.top_k)
    summary["rating_prediction"] = rating_error(rec, past, future)

    # 4. One user, in full
    user_id = args.user
    if user_id is None:
        with_past = results.loc[results["has_past"], "user_id"]
        user_id = with_past.iloc[0] if len(with_past) else results["user_id"].iloc[0]
    show_one_user(rec, past, future, str(user_id), args.top_k)

    (args.work_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {args.work_dir / 'summary.json'} and the model in {model_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
