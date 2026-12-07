"""Train the two-tower recommender and export it for serving.

python -m movierec.train --dataset 100k --epochs 10 --output models
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_recommenders as tfrs

import movierec
from movierec.data import DATASETS, SPLITS, MovieLens, has_timestamps, load_movielens, split_frame
from movierec.export import export_models
from movierec.features import (
    MOVIE_EMBEDDING_FEATURES,
    MOVIE_FEATURES,
    RATING_LABEL,
    USER_EMBEDDING_FEATURES,
    USER_FEATURES,
)
from movierec.model.embedding import Embedding
from movierec.model.ranking import PointwiseRanking
from movierec.model.recommender import RecommenderModel
from movierec.model.retrieval import SAMPLING_PROBABILITY, Retrieval
from movierec.model.tower import Tower

log = logging.getLogger("movierec.train")

# Metrics early stopping can watch: name -> (Keras log key, mode).
EARLY_STOPPING_METRICS = {
    "total_loss": ("val_total_loss", "min"),
    "rmse": ("val_root_mean_squared_error", "min"),
    "top_100": ("val_factorized_top_k/top_100_categorical_accuracy", "max"),
}


@dataclass(frozen=True)
class TrainConfig:
    dataset: str = "100k"
    data_dir: Path = Path("data")
    output_dir: Path = Path("models")
    epochs: int = 10
    batch_size: int = 1024
    learning_rate: float = 0.1
    embedding_dim: int = 32
    tower_output_dim: int = 32
    ranking_weight: float = 0.8
    retrieval_weight: float = 0.2
    train_fraction: float = 0.8
    early_stopping_patience: int = 3
    # top_100 tracks retrieval quality directly; the total loss (dominated by the
    # retrieval loss) can bottom out at epoch 1 while accuracy and RMSE still improve.
    early_stopping_metric: str = "top_100"
    # "time": validate on the newest ratings (like live use); "random": a shuffle.
    validation_split: str = "time"
    # After validation picked the number of epochs, train again on every rating,
    # so the newest ratings (and movies) are not left out of the served model.
    refit_on_all: bool = True
    # Correct the retrieval loss for how often each movie is rated (logQ correction),
    # so popular movies are not pushed down just for appearing in many batches.
    popularity_correction: bool = True
    seed: int = 42
    # Only for quick experiments / tests: use the first N shuffled ratings.
    max_ratings: int | None = None


def frame_to_dataset(frame: pd.DataFrame, features: dict[str, str]) -> tf.data.Dataset:
    """Build a dataset of feature dicts with the dtypes declared in `movierec.features`."""
    return tf.data.Dataset.from_tensor_slices(
        {
            name: tf.constant(
                frame[name].to_numpy(dtype=object if dtype == "string" else dtype),
                dtype=tf.dtypes.as_dtype(dtype),
            )
            for name, dtype in features.items()
        }
    )


def build_model(
    data: MovieLens, cfg: TrainConfig
) -> tuple[RecommenderModel, PointwiseRanking, tf.data.Dataset]:
    """Create the towers, the ranking and retrieval models, and the joint model."""
    users = frame_to_dataset(data.users, USER_FEATURES).batch(1_000)
    movies = frame_to_dataset(data.movies, MOVIE_FEATURES)

    user_embedding = Embedding(users, cfg.embedding_dim, **USER_EMBEDDING_FEATURES)
    movie_embedding = Embedding(movies.batch(1_000), cfg.embedding_dim, **MOVIE_EMBEDDING_FEATURES)

    query_tower = Tower(
        user_embedding,
        cross_layer_projection_dim=user_embedding.embeddings_output_dim // 2,
        dense_layers=[cfg.tower_output_dim],
    )
    candidate_tower = Tower(
        movie_embedding,
        cross_layer_projection_dim=movie_embedding.embeddings_output_dim // 2,
        dense_layers=[cfg.tower_output_dim],
    )

    ranking_model = PointwiseRanking(
        query_tower,
        candidate_tower,
        task=tfrs.tasks.Ranking(
            loss=tf.keras.losses.MeanSquaredError(),
            metrics=[tf.keras.metrics.RootMeanSquaredError()],
        ),
    )
    retrieval_model = Retrieval(
        query_tower,
        candidate_tower,
        task=tfrs.tasks.Retrieval(
            metrics=tfrs.metrics.FactorizedTopK(candidates=movies.batch(128).map(candidate_tower)),
        ),
    )
    model = RecommenderModel(
        ranking_model=ranking_model,
        retrieval_model=retrieval_model,
        ranking_weight=cfg.ranking_weight,
        retrieval_weight=cfg.retrieval_weight,
    )
    model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=cfg.learning_rate))
    return model, ranking_model, movies


def build_indexes(
    model: RecommenderModel, movies: tf.data.Dataset
) -> tuple[tfrs.layers.factorized_top_k.ScaNN, tfrs.layers.factorized_top_k.BruteForce]:
    """Index every movie embedding for approximate (ScaNN) and exact search."""
    candidates = tf.data.Dataset.zip(
        (
            movies.map(lambda m: m["movie_id"]).batch(100),
            movies.batch(100).map(model.candidate_tower),
        )
    )
    scann = tfrs.layers.factorized_top_k.ScaNN(model.query_tower, k=10)
    scann.index_from_dataset(candidates)
    brute = tfrs.layers.factorized_top_k.BruteForce(model.query_tower, k=10)
    brute.index_from_dataset(candidates)
    return scann, brute


def _ratings_dataset(
    frame: pd.DataFrame, cfg: TrainConfig, shuffle: bool, fit_frame: pd.DataFrame | None = None
) -> tf.data.Dataset:
    """Batched ratings. ``fit_frame``: the ratings trained on, for movie frequencies."""
    rating_features = {**USER_FEATURES, **MOVIE_FEATURES, RATING_LABEL: "float32"}
    if cfg.popularity_correction:
        fit_frame = frame if fit_frame is None else fit_frame
        frequency = fit_frame["movie_id"].value_counts(normalize=True)
        smallest = 1.0 / len(fit_frame)  # movies not in fit_frame: as if rated once
        probability = frame["movie_id"].map(frequency).fillna(smallest).astype("float32")
        frame = frame.assign(**{SAMPLING_PROBABILITY: probability})
        rating_features[SAMPLING_PROBABILITY] = "float32"
    dataset = frame_to_dataset(frame, rating_features)
    if shuffle:
        dataset = dataset.shuffle(len(frame), seed=cfg.seed, reshuffle_each_iteration=True)
    return dataset.batch(cfg.batch_size)


def popularity_baseline(
    train_frame: pd.DataFrame, valid_frame: pd.DataFrame, ks: tuple[int, ...] = (10, 50, 100)
) -> dict[str, float]:
    """Top-k accuracy of "recommend the k most-rated movies", comparable to the
    retrieval model's factorized_top_k metrics on the same validation ratings."""
    ranking = train_frame["movie_id"].value_counts().index
    return {
        f"popularity_baseline/top_{k}_categorical_accuracy": float(
            valid_frame["movie_id"].isin(ranking[:k]).mean()
        )
        for k in ks
    }


def train(cfg: TrainConfig) -> dict[str, float]:
    """Train, evaluate and export. Returns the validation metrics."""
    if cfg.early_stopping_metric not in EARLY_STOPPING_METRICS:
        raise ValueError(f"early_stopping_metric must be one of {list(EARLY_STOPPING_METRICS)}")
    started = time.monotonic()
    tf.keras.utils.set_random_seed(cfg.seed)

    data = load_movielens(cfg.data_dir, cfg.dataset)
    frame = data.training_frame()
    if cfg.max_ratings is not None:
        frame = frame.sample(n=min(cfg.max_ratings, len(frame)), random_state=cfg.seed)
    split = cfg.validation_split if has_timestamps(frame) else "random"
    if split != cfg.validation_split:
        log.warning("The ratings have no timestamps: validating on a random split instead")
    train_frame, valid_frame = split_frame(frame, cfg.train_fraction, cfg.seed, by=split)
    log.info(
        "Ratings: %d train / %d validation (%s split)", len(train_frame), len(valid_frame), split
    )

    # 1. Train with validation, to find the best number of epochs and to measure quality.
    valid_ds = _ratings_dataset(valid_frame, cfg, shuffle=False, fit_frame=train_frame).cache()
    monitor, mode = EARLY_STOPPING_METRICS[cfg.early_stopping_metric]
    model, ranking_model, movies = build_model(data, cfg)
    history = model.fit(
        _ratings_dataset(train_frame, cfg, shuffle=True),
        validation_data=valid_ds,
        epochs=cfg.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor,
                mode=mode,
                patience=cfg.early_stopping_patience,
                restore_best_weights=True,
            )
        ],
        verbose=2,
    )
    watched = history.history[monitor]
    best_epoch = int((np.argmin(watched) if mode == "min" else np.argmax(watched)) + 1)
    metrics = {
        name: float(value)
        for name, value in model.evaluate(valid_ds, return_dict=True, verbose=0).items()
    }
    metrics.update(popularity_baseline(train_frame, valid_frame))
    log.info("Validation metrics (best epoch %d): %s", best_epoch, metrics)

    # 2. Train again on every rating for the same number of epochs.
    if cfg.refit_on_all:
        log.info("Retraining on all %d ratings for %d epoch(s)", len(frame), best_epoch)
        tf.keras.utils.set_random_seed(cfg.seed)
        model, ranking_model, movies = build_model(data, cfg)
        model.fit(_ratings_dataset(frame, cfg, shuffle=True), epochs=best_epoch, verbose=2)

    scann, brute = build_indexes(model, movies)
    metadata = {
        "dataset": cfg.dataset,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "movierec_version": movierec.__version__,
        "tensorflow_version": tf.__version__,
        "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "validation_split": split,
        "best_epoch": best_epoch,
        "trained_on_all_ratings": cfg.refit_on_all,
        "validation_metrics": metrics,
        "num_movies": len(data.movies),
    }
    path = export_models(cfg.output_dir, scann, brute, ranking_model, metadata)
    log.info("Exported models to %s in %.0fs", path, time.monotonic() - started)
    return metrics


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--dataset", choices=DATASETS, default=defaults.dataset)
    parser.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    parser.add_argument("--output", dest="output_dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--embedding-dim", type=int, default=defaults.embedding_dim)
    parser.add_argument("--ranking-weight", type=float, default=defaults.ranking_weight)
    parser.add_argument("--retrieval-weight", type=float, default=defaults.retrieval_weight)
    parser.add_argument(
        "--early-stopping-metric",
        choices=list(EARLY_STOPPING_METRICS),
        default=defaults.early_stopping_metric,
    )
    parser.add_argument("--validation-split", choices=SPLITS, default=defaults.validation_split)
    parser.add_argument(
        "--no-refit",
        dest="refit_on_all",
        action="store_false",
        help="serve the model trained without the validation ratings (faster)",
    )
    parser.add_argument(
        "--no-popularity-correction",
        dest="popularity_correction",
        action="store_false",
        help="train retrieval without the logQ correction",
    )
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--max-ratings", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    return TrainConfig(**vars(args))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    train(parse_args(argv))


if __name__ == "__main__":
    main()
