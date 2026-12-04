"""Export trained models as TensorFlow SavedModels for serving."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import tensorflow as tf
import tensorflow_recommenders as tfrs

from movierec.artifacts import BRUTE_DIR, METADATA_FILE, RANKING_DIR, SCANN_DIR, SIGNATURE
from movierec.features import MOVIE_FEATURES, USER_FEATURES
from movierec.model.ranking.base import BaseRanking


def _specs(features: dict[str, str], batch: int | None) -> dict[str, tf.TensorSpec]:
    return {
        name: tf.TensorSpec(shape=(batch,), dtype=tf.dtypes.as_dtype(dtype), name=name)
        for name, dtype in features.items()
    }


class RetrievalModule(tf.Module):
    """Serving wrapper: one user in, the top-k movie ids and their scores out."""

    def __init__(self, index: tfrs.layers.factorized_top_k.TopK) -> None:
        super().__init__()
        self.index = index

    @tf.function(input_signature=[_specs(USER_FEATURES, 1), tf.TensorSpec([], tf.int32, name="k")])
    def __call__(self, user: dict[str, tf.Tensor], k: tf.Tensor) -> dict[str, tf.Tensor]:
        scores, movie_ids = self.index(user, k=k)
        return {"movie_ids": movie_ids[0], "scores": scores[0]}


class RankingModule(tf.Module):
    """Serving wrapper: N (user, movie) pairs in, N predicted ratings out."""

    def __init__(self, model: BaseRanking) -> None:
        super().__init__()
        self.model = model

    @tf.function(input_signature=[_specs(USER_FEATURES, None), _specs(MOVIE_FEATURES, None)])
    def __call__(
        self, user: dict[str, tf.Tensor], movie: dict[str, tf.Tensor]
    ) -> dict[str, tf.Tensor]:
        return {"scores": tf.squeeze(self.model({**user, **movie}), axis=-1)}


def export_models(
    output_dir: str | Path,
    scann_index: tfrs.layers.factorized_top_k.ScaNN,
    brute_index: tfrs.layers.factorized_top_k.BruteForce,
    ranking_model: BaseRanking,
    metadata: dict[str, Any],
) -> Path:
    """Write all serving models and a metadata file to ``output_dir``.

    Everything is written to a temporary sibling directory first and only
    swapped in when complete, so a failed export never leaves a half-written
    model directory behind for the API to load.
    """
    output_dir = Path(output_dir).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent))
    try:
        scann = RetrievalModule(scann_index)
        tf.saved_model.save(
            scann,
            str(staging / SCANN_DIR),
            signatures={SIGNATURE: scann.__call__},
            options=tf.saved_model.SaveOptions(namespace_whitelist=["Scann"]),
        )
        brute = RetrievalModule(brute_index)
        tf.saved_model.save(brute, str(staging / BRUTE_DIR), signatures={SIGNATURE: brute.__call__})
        ranking = RankingModule(ranking_model)
        tf.saved_model.save(
            ranking, str(staging / RANKING_DIR), signatures={SIGNATURE: ranking.__call__}
        )
        (staging / METADATA_FILE).write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

        if output_dir.exists():
            shutil.rmtree(output_dir)
        staging.rename(output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return output_dir
