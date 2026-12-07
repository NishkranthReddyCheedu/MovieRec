"""FastAPI application.

Handlers are plain (sync) functions on purpose: model calls are CPU-bound and
blocking, so FastAPI runs them in its thread pool instead of on the event loop.
"""

import logging
import secrets
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Annotated, Any, Protocol

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader
from prometheus_fastapi_instrumentator import Instrumentator

import movierec
from movierec.api.schemas import (
    Health,
    MovieScore,
    RankingRequest,
    RankingResponse,
    RecommendationRequest,
    RecommendationResponse,
    RecommendedMovie,
    RetrievalRequest,
    RetrievalResponse,
)
from movierec.config import Settings
from movierec.features import display_year

log = logging.getLogger("movierec.api")


class RecommenderService(Protocol):
    """What the API needs from a recommender (see `movierec.inference.Recommender`)."""

    metadata: dict[str, Any]

    @property
    def num_movies(self) -> int: ...

    def retrieve(
        self,
        user: Mapping[str, Any],
        k: int,
        approximate: bool,
        exclude_seen: bool,
        exclude: Sequence[str] = (),
    ) -> list[str]: ...

    def rank(self, user: Mapping[str, Any], movies: Sequence[Mapping[str, Any]]) -> list[float]: ...

    def recommend(
        self,
        user: Mapping[str, Any],
        k: int,
        approximate: bool,
        exclude_seen: bool,
        exclude: Sequence[str] = (),
    ) -> list[Any]: ...


def get_recommender(request: Request) -> RecommenderService:
    return request.app.state.recommender


Service = Annotated[RecommenderService, Depends(get_recommender)]


def create_app(
    settings: Settings | None = None, recommender: RecommenderService | None = None
) -> FastAPI:
    """Build the app. Pass ``recommender`` to skip loading models (used by tests)."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if recommender is None:
            # Imported lazily: it pulls in TensorFlow.
            from movierec.inference import Recommender

            app.state.recommender = Recommender(
                settings.model_dir,
                settings.data_dir,
                candidate_pool=settings.candidate_pool,
                rating_weight=settings.rating_weight,
            )
        else:
            app.state.recommender = recommender
        if settings.api_key is None:
            log.warning("API_KEY is not set: the /api/v1 endpoints are open to anyone.")
        yield

    app = FastAPI(
        title="MovieRec API",
        version=movierec.__version__,
        description="Two-tower movie recommendations: retrieval (ScaNN / exact) + ranking.",
        lifespan=lifespan,
    )
    Instrumentator().instrument(app).expose(app, include_in_schema=False)

    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_api_key(provided: Annotated[str | None, Security(api_key_header)]) -> None:
        if settings.api_key is None:
            return
        if provided is None or not secrets.compare_digest(provided, settings.api_key):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")

    protected = [Depends(require_api_key)]

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/api/healthcheck", tags=["health"])
    def healthcheck(service: Service) -> Health:
        return Health(
            status="ok", dataset=str(service.metadata["dataset"]), num_movies=service.num_movies
        )

    @app.post("/api/v1/retrieval", tags=["v1"], dependencies=protected)
    def retrieval(body: RetrievalRequest, service: Service) -> RetrievalResponse:
        """Candidate generation: the top-k movie ids for a user."""
        movie_ids = service.retrieve(
            body.user.model_dump(),
            body.top_k,
            body.approximate,
            body.exclude_seen,
            body.exclude_movie_ids,
        )
        return RetrievalResponse(movie_ids=movie_ids)

    @app.post("/api/v1/ranking", tags=["v1"], dependencies=protected)
    def ranking(body: RankingRequest, service: Service) -> RankingResponse:
        """Predicted rating of each given movie for the user."""
        movies = [movie.model_dump() for movie in body.movies]
        scores = service.rank(body.user.model_dump(), movies)
        return RankingResponse(
            scores=[
                MovieScore(movie_id=m["movie_id"], score=s)
                for m, s in zip(movies, scores, strict=True)
            ]
        )

    @app.post("/api/v1/recommendations", tags=["v1"], dependencies=protected)
    def recommendations(body: RecommendationRequest, service: Service) -> RecommendationResponse:
        """Retrieval + ranking in one call: the best movies for a user, with titles."""
        results = service.recommend(
            body.user.model_dump(),
            body.top_k,
            body.approximate,
            body.exclude_seen,
            body.exclude_movie_ids,
        )
        return RecommendationResponse(
            recommendations=[
                RecommendedMovie(
                    movie_id=r.movie.movie_id,
                    title=r.movie.title,
                    release_year=display_year(r.movie.release_year),
                    score=r.score,
                )
                for r in results
            ]
        )

    return app
