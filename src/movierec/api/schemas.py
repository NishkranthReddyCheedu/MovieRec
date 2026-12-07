"""Request / response models. Every field is bounded to reject malformed or abusive input."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

MAX_TOP_K = 100
MAX_MOVIES_TO_RANK = 100
MAX_EXCLUDED = 1000
MAX_GENRES = 20

_ID = r"^[A-Za-z0-9_.-]+$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class User(_Strict):
    user_id: str = Field(min_length=1, max_length=32, pattern=_ID, examples=["138"])
    user_gender: int = Field(ge=0, le=1, description="0 = female, 1 = male (MovieLens)")
    user_zip_code: str = Field(min_length=1, max_length=10, pattern=_ID, examples=["53211"])
    user_bucketized_age: float = Field(ge=0, le=120, examples=[45.0])
    user_occupation_label: int = Field(ge=0, le=100, examples=[4])


class MovieIn(_Strict):
    movie_id: str = Field(min_length=1, max_length=32, pattern=_ID, examples=["5"])
    movie_title: str = Field(min_length=1, max_length=300, examples=["Copycat"])
    movie_release_year: str | None = Field(
        default=None, max_length=8, examples=["1995"], description="Null if unknown"
    )
    movie_genres: list[Annotated[str, Field(min_length=1, max_length=40)]] | None = Field(
        default=None,
        max_length=MAX_GENRES,
        examples=[["Comedy", "Drama"]],
        description="Optional; looked up by movie_id when omitted",
    )


class RetrievalRequest(_Strict):
    user: User
    top_k: int = Field(default=10, ge=1, le=MAX_TOP_K)
    approximate: bool = Field(default=True, description="ScaNN (true) or exact search (false)")
    exclude_seen: bool = Field(
        default=True, description="Skip movies the user rated in the training data"
    )
    exclude_movie_ids: list[Annotated[str, Field(min_length=1, max_length=32, pattern=_ID)]] = (
        Field(
            default_factory=list,
            max_length=MAX_EXCLUDED,
            description="Also skip these movies, e.g. ones the user watched since training",
        )
    )


class RetrievalResponse(BaseModel):
    movie_ids: list[str]


class RankingRequest(_Strict):
    user: User
    movies: list[MovieIn] = Field(min_length=1, max_length=MAX_MOVIES_TO_RANK)


class MovieScore(BaseModel):
    movie_id: str
    score: float


class RankingResponse(BaseModel):
    scores: list[MovieScore] = Field(description="Same order as the request")


class RecommendationRequest(RetrievalRequest):
    pass


class RecommendedMovie(BaseModel):
    movie_id: str
    title: str
    release_year: str | None
    score: float = Field(description="Predicted rating")


class RecommendationResponse(BaseModel):
    recommendations: list[RecommendedMovie] = Field(description="Best first")


class Health(BaseModel):
    status: str
    dataset: str
    num_movies: int
