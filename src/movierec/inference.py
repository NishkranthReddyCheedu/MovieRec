"""Serving-side recommender: loads the exported models once and answers requests."""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorflow as tf

from movierec.artifacts import BRUTE_DIR, METADATA_FILE, RANKING_DIR, SCANN_DIR, SIGNATURE
from movierec.data import load_movielens
from movierec.features import (
    MOVIE_FEATURES,
    USER_FEATURES,
    normalize_genres,
    normalize_release_year,
)

log = logging.getLogger("movierec.inference")


class ModelNotFoundError(FileNotFoundError):
    """The model directory is missing or incomplete (run `make train` first)."""


@dataclass(frozen=True)
class Movie:
    movie_id: str
    title: str
    release_year: str  # UNKNOWN_RELEASE_YEAR when unknown
    genres: str  # space-separated tokens, UNKNOWN_GENRES when unknown

    def features(self) -> dict[str, str]:
        return {
            "movie_id": self.movie_id,
            "movie_title": self.title,
            "movie_release_year": self.release_year,
            "movie_genres": self.genres,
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

    def __init__(
        self,
        model_dir: str | Path,
        data_dir: str | Path,
        candidate_pool: int = 100,
        rating_weight: float = 0.5,
    ) -> None:
        """
        ``candidate_pool``: how many movies `recommend` retrieves before ordering them.
        ``rating_weight``: how much the predicted rating moves a movie away from its
        retrieval position; see `recommend`.
        """
        if candidate_pool < 1:
            raise ValueError("candidate_pool must be at least 1")
        if rating_weight < 0:
            raise ValueError("rating_weight must not be negative")
        self.candidate_pool = candidate_pool
        self.rating_weight = rating_weight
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
            row.movie_id: Movie(
                row.movie_id, row.movie_title, row.movie_release_year, row.movie_genres
            )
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
        exclude: Collection[str] = (),
    ) -> list[str]:
        """Return up to ``k`` movie ids for ``user``, best first.

        ``exclude_seen`` skips the movies the user rated in the training data;
        ``exclude`` skips any other ids, e.g. what the user watched since then.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        seen = self._seen.get(str(user["user_id"]), frozenset()) if exclude_seen else frozenset()
        seen = seen | {str(m) for m in exclude if str(m) in self._movies}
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

    def _movie_feature(self, movie: Mapping[str, Any], name: str) -> str:
        if name == "movie_release_year":
            return normalize_release_year(movie.get(name))
        if name == "movie_genres":
            genres = movie.get(name)
            if genres is None:  # not sent: use the catalogue's genres when the id is known
                known = self._movies.get(str(movie["movie_id"]))
                return known.genres if known else normalize_genres(None)
            return normalize_genres(genres)
        return str(movie[name])

    def rank(self, user: Mapping[str, Any], movies: Sequence[Mapping[str, Any]]) -> list[float]:
        """Predict a rating for every movie, in one batched model call.

        ``movie_genres`` is optional: it is looked up by ``movie_id`` when missing.
        """
        if not movies:
            return []
        movie_tensors = {
            name: tf.constant(
                [self._movie_feature(m, name) for m in movies],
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
        exclude: Collection[str] = (),
    ) -> list[Recommendation]:
        """The best ``k`` movies for ``user``, best first, with their predicted ratings.

        Retrieves ``max(k, candidate_pool)`` candidates, predicts a rating for each
        and orders them by ``-position / 10 + rating_weight * z``, where ``position``
        is the retrieval position (0 = most likely to be watched) and ``z`` the
        predicted rating standardized over the candidates (so any rating scale works).

        - ``rating_weight = 0``: retrieval order, i.e. what the user is most likely to watch.
        - large ``rating_weight``: highest predicted rating first. Measured on future
          MovieLens ratings, this favours niche films that users rarely watch: the
          hit rate fell from 78% (retrieval order) to 48% with 100 candidates.
        - the default 0.5 keeps nearly all of the hit rate (78%) and prefers films
          with a higher predicted rating.
        """
        movie_ids = self.retrieve(
            user,
            max(k, self.candidate_pool),
            approximate=approximate,
            exclude_seen=exclude_seen,
            exclude=exclude,
        )
        movies = [self._movies[m] for m in movie_ids if m in self._movies]
        scores = self.rank(user, [m.features() for m in movies])
        order = blended_order(scores, self.rating_weight)
        return [Recommendation(movies[i], scores[i]) for i in order[:k]]


def blended_order(scores: Sequence[float], rating_weight: float) -> list[int]:
    """Indices of ``scores`` (in retrieval order) by retrieval position and rating."""
    if not scores:
        return []
    mean = sum(scores) / len(scores)
    spread = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5 or 1.0
    value = [-i / 10 + rating_weight * (s - mean) / spread for i, s in enumerate(scores)]
    return sorted(range(len(scores)), key=lambda i: value[i], reverse=True)
