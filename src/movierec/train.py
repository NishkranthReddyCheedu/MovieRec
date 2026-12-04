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

import pandas as pd
import tensorflow as tf
import tensorflow_recommenders as tfrs

import movierec
from movierec.data import DATASETS, MovieLens, load_movielens, split_frame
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
from movierec.model.retrieval import Retrieval
from movierec.model.tower import Tower

log = logging.getLogger("movierec.train")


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
            metrics=tfrs.metrics.FactorizedTopK(candidates=movies.batch(128).map(candidate_tower))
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


def train(cfg: TrainConfig) -> dict[str, float]:
    """Train, evaluate and export. Returns the validation metrics."""
    started = time.monotonic()
    tf.keras.utils.set_random_seed(cfg.seed)

    data = load_movielens(cfg.data_dir, cfg.dataset)
    frame = data.training_frame()
    if cfg.max_ratings is not None:
        frame = frame.sample(n=min(cfg.max_ratings, len(frame)), random_state=cfg.seed)
    train_frame, valid_frame = split_frame(frame, cfg.train_fraction, cfg.seed)
    log.info("Ratings: %d train / %d validation", len(train_frame), len(valid_frame))

    rating_features = {**USER_FEATURES, **MOVIE_FEATURES, RATING_LABEL: "float32"}
    train_ds = (
        frame_to_dataset(train_frame, rating_features)
        .shuffle(len(train_frame), seed=cfg.seed, reshuffle_each_iteration=True)
        .batch(cfg.batch_size)
    )
    valid_ds = frame_to_dataset(valid_frame, rating_features).batch(cfg.batch_size).cache()

    model, ranking_model, movies = build_model(data, cfg)
    model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=cfg.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_total_loss",
                patience=cfg.early_stopping_patience,
                restore_best_weights=True,
            )
        ],
        verbose=2,
    )
    metrics = {
        name: float(value)
        for name, value in model.evaluate(valid_ds, return_dict=True, verbose=0).items()
    }
    log.info("Validation metrics: %s", metrics)

    scann, brute = build_indexes(model, movies)
    metadata = {
        "dataset": cfg.dataset,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "movierec_version": movierec.__version__,
        "tensorflow_version": tf.__version__,
        "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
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
