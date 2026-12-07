"""End to end: train a tiny model, export it, load it the way the API does and serve it.

This is the test that catches training/serving mismatches (dtypes, feature
names, missing values), so it runs the real TensorFlow code.
"""

import json

import pytest
from fastapi.testclient import TestClient

from movierec.api.app import create_app
from movierec.config import Settings
from movierec.data import load_movielens
from movierec.inference import ModelNotFoundError, Recommender, blended_order
from movierec.train import TrainConfig, train

USER_138 = {
    "user_id": "138",
    "user_gender": 1,
    "user_zip_code": "53211",
    "user_bucketized_age": 45.0,
    "user_occupation_label": 4,
}


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("models") / "models"
    train(TrainConfig(output_dir=out, epochs=1, max_ratings=5_000, batch_size=512))
    return out


@pytest.fixture(scope="module")
def recommender(model_dir):
    return Recommender(model_dir, "data")


@pytest.fixture(scope="module")
def seen_by_138():
    ratings = load_movielens("data", "100k").ratings
    return set(ratings.loc[ratings.user_id == "138", "movie_id"])


def test_export_is_complete_and_atomic(model_dir):
    metadata = json.loads((model_dir / "metadata.json").read_text())
    assert metadata["dataset"] == "100k"
    assert "root_mean_squared_error" in metadata["validation_metrics"]
    assert not [p for p in model_dir.parent.iterdir() if p.name.startswith(".")]


@pytest.mark.parametrize("approximate", [True, False])
def test_retrieval_excludes_movies_the_user_rated(recommender, seen_by_138, approximate):
    ids = recommender.retrieve(USER_138, 100, approximate=approximate, exclude_seen=True)
    assert len(ids) == 100  # ScaNN shortfalls fall back to exact search
    assert len(set(ids)) == 100
    assert not set(ids) & seen_by_138


def test_retrieval_can_include_seen_movies(recommender):
    assert len(recommender.retrieve(USER_138, 20, exclude_seen=False)) == 20


def test_unknown_user_still_gets_recommendations(recommender):
    stranger = {**USER_138, "user_id": "does-not-exist", "user_zip_code": "00000"}
    assert len(recommender.retrieve(stranger, 5)) == 5


def test_batched_ranking_matches_one_by_one(recommender):
    movies = [recommender.get_movie(m).features() for m in ("1", "5", "267")]
    batched = recommender.rank(USER_138, movies)
    single = [recommender.rank(USER_138, [m])[0] for m in movies]
    assert batched == pytest.approx(single, rel=1e-5)


def test_integer_age_is_accepted(recommender):
    # JSON clients often send 45 instead of 45.0; dtypes must be coerced.
    assert len(recommender.retrieve({**USER_138, "user_bucketized_age": 45}, 3)) == 3


def test_recommend_is_valid_and_follows_the_blend(recommender, seen_by_138):
    results = recommender.recommend(USER_138, 10)
    assert len(results) == 10
    assert len({r.movie.movie_id for r in results}) == 10
    assert not {r.movie.movie_id for r in results} & seen_by_138

    candidates = recommender.retrieve(USER_138, recommender.candidate_pool)
    scores = recommender.rank(USER_138, [recommender.get_movie(m).features() for m in candidates])
    order = blended_order(scores, recommender.rating_weight)
    assert [r.movie.movie_id for r in results] == [candidates[i] for i in order[:10]]


def test_recommend_excludes_extra_movies(recommender):
    first = [r.movie.movie_id for r in recommender.recommend(USER_138, 5)]
    again = [r.movie.movie_id for r in recommender.recommend(USER_138, 5, exclude=first[:2])]
    assert not set(first[:2]) & set(again)


def test_ranking_looks_up_missing_genres(recommender):
    known = recommender.get_movie("1").features()
    without = {k: v for k, v in known.items() if k != "movie_genres"}
    assert recommender.rank(USER_138, [without]) == pytest.approx(
        recommender.rank(USER_138, [known])
    )


def test_full_api_with_real_models(model_dir):
    settings = Settings(model_dir=model_dir)
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/v1/recommendations", json={"user": USER_138, "top_k": 5})
        assert response.status_code == 200
        assert len(response.json()["recommendations"]) == 5
        ranking = client.post(
            "/api/v1/ranking",
            json={
                "user": USER_138,
                "movies": [
                    {"movie_id": "267", "movie_title": "unknown", "movie_release_year": None}
                ],
            },
        )
        assert ranking.status_code == 200


def test_missing_models_fail_fast_with_a_hint(tmp_path):
    with pytest.raises(ModelNotFoundError, match="make train"):
        Recommender(tmp_path, "data")
