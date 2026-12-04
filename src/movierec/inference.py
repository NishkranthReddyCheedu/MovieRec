"""Serving-side recommender: loads the exported models once and answers requests."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorflow as tf

from movierec.artifacts import BRUTE_DIR, METADATA_FILE, RANKING_DIR, SCANN_DIR, SIGNATURE
from movierec.data import load_movielens
from movierec.features import MOVIE_FEATURES, USER_FEATURES, normalize_release_year

log = logging.getLogger("movierec.inference")


class ModelNotFoundError(FileNotFoundError):
    """The model directory is missing or incomplete (run `make train` first)."""


@dataclass(frozen=True)
class Movie:
    movie_id: str
    title: str
    release_year: str  # UNKNOWN_RELEASE_YEAR when unknown

    def features(self) -> dict[str, str]:
        return {
            "movie_id": self.movie_id,
            "movie_title": self.title,
            "movie_release_year": self.release_year,
        }


@dataclass(frozen=True)
class Recommendation:
    movie: Movie
    score: float


def _load_signature(path: Path) -> Any:
    if not (path / "saved_model.pb").is_file():
        raise ModelNotFoundError(
            f"No SavedModel at {path}. Train and export the models with `make train`."
        )
    return tf.saved_model.load(str(path)).signatures[SIGNATURE]


class Recommender:
    """Retrieval (ScaNN or brute force) followed by ranking, over one MovieLens dataset."""

    def __init__(self, model_dir: str | Path, data_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        metadata_path = model_dir / METADATA_FILE
        if not metadata_path.is_file():
            raise ModelNotFoundError(
                f"{metadata_path} not found. Train and export the models with `make train`."
            )
        self.metadata: dict[str, Any] = json.loads(metadata_path.read_text())

        import scann  # noqa: F401  (registers the ScaNN custom ops needed to load the index)

        self._scann = _load_signature(model_dir / SCANN_DIR)
        self._brute = _load_signature(model_dir / BRUTE_DIR)
        self._ranking = _load_signature(model_dir / RANKING_DIR)

        # Use the same dataset the models were trained on.
        data = load_movielens(data_dir, self.metadata["dataset"])
        self._movies: dict[str, Movie] = {
            row.movie_id: Movie(row.movie_id, row.movie_title, row.movie_release_year)
            for row in data.movies.itertuples(index=False)
        }
        self._seen: dict[str, frozenset[str]] = {
            user_id: frozenset(group)
            for user_id, group in data.ratings.groupby("user_id")["movie_id"]
        }
        log.info(
            "Loaded models from %s (dataset %s, %d movies, %d users)",
            model_dir,
            self.metadata["dataset"],
            len(self._movies),
            len(self._seen),
        )

    @property
    def num_movies(self) -> int:
        return len(self._movies)

    def get_movie(self, movie_id: str) -> Movie | None:
        return self._movies.get(movie_id)

    # --- retrieval -----------------------------------------------------------------

    @staticmethod
    def _user_tensors(user: Mapping[str, Any], batch: int = 1) -> dict[str, tf.Tensor]:
        return {
            name: tf.constant([user[name]] * batch, dtype=tf.dtypes.as_dtype(dtype))
            for name, dtype in USER_FEATURES.items()
        }

    def _search(self, user: Mapping[str, Any], k: int, approximate: bool) -> list[str]:
        signature = self._scann if approximate else self._brute
        output = signature(**self._user_tensors(user), k=tf.constant(k, tf.int32))
        return [movie_id.decode("utf-8") for movie_id in output["movie_ids"].numpy()]

    def retrieve(
        self,
        user: Mapping[str, Any],
        k: int,
        approximate: bool = True,
        exclude_seen: bool = True,
    ) -> list[str]:
        """Return up to ``k`` movie ids for ``user``, best first."""
        if k < 1:
            raise ValueError("k must be at least 1")
        seen = self._seen.get(str(user["user_id"]), frozenset()) if exclude_seen else frozenset()
        available = self.num_movies - len(seen)
        wanted = min(k, available)
        if wanted <= 0:
            return []
        search_k = min(k + len(seen), self.num_movies)

        result = [m for m in self._search(user, search_k, approximate) if m not in seen][:k]
        if approximate and len(result) < wanted:
            # ScaNN only searches part of the index, so it can return fewer
            # candidates than requested; fall back to the exact search.
            log.debug("ScaNN returned %d/%d candidates; using brute force", len(result), wanted)
            result = [m for m in self._search(user, search_k, False) if m not in seen][:k]
        return result

    # --- ranking -------------------------------------------------------------------

    def rank(self, user: Mapping[str, Any], movies: Sequence[Mapping[str, Any]]) -> list[float]:
        """Predict a rating for every movie, in one batched model call."""
        if not movies:
            return []
        movie_tensors = {
            name: tf.constant(
                [
                    normalize_release_year(m.get(name))
                    if name == "movie_release_year"
                    else str(m[name])
                    for m in movies
                ],
                dtype=tf.dtypes.as_dtype(dtype),
            )
            for name, dtype in MOVIE_FEATURES.items()
        }
        output = self._ranking(**self._user_tensors(user, len(movies)), **movie_tensors)
        return [float(score) for score in output["scores"].numpy()]

    # --- both stages ---------------------------------------------------------------

    def recommend(
        self,
        user: Mapping[str, Any],
        k: int,
        approximate: bool = True,
        exclude_seen: bool = True,
    ) -> list[Recommendation]:
        """Retrieve candidates, rank them and return them sorted by predicted rating."""
        movie_ids = self.retrieve(user, k, approximate=approximate, exclude_seen=exclude_seen)
        movies = [self._movies[m] for m in movie_ids if m in self._movies]
        scores = self.rank(user, [m.features() for m in movies])
        ranked = sorted(zip(movies, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [Recommendation(movie, score) for movie, score in ranked]
