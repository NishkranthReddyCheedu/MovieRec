"""API behaviour with a fake recommender (no TensorFlow needed)."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from movierec.api.app import create_app
from movierec.config import Settings

USER = {
    "user_id": "138",
    "user_gender": 1,
    "user_zip_code": "53211",
    "user_bucketized_age": 45.0,
    "user_occupation_label": 4,
}


class FakeRecommender:
    num_movies = 3

    def __init__(self):
        self.metadata = {"dataset": "100k"}
        self.calls = []

    def retrieve(self, user, k, approximate, exclude_seen, exclude=()):
        self.calls.append(("retrieve", user, k, approximate, exclude_seen, list(exclude)))
        return ["1", "2", "3"][:k]

    def rank(self, user, movies):
        self.calls.append(("rank", user, movies))
        return [float(i) for i in range(len(movies))]

    def recommend(self, user, k, approximate, exclude_seen, exclude=()):
        self.calls.append(("recommend", user, k, approximate, exclude_seen, list(exclude)))
        movie = SimpleNamespace(movie_id="267", title="unknown", release_year="-1")
        return [SimpleNamespace(movie=movie, score=3.5)]


@pytest.fixture
def fake():
    return FakeRecommender()


@pytest.fixture
def client(fake):
    with TestClient(create_app(Settings(), recommender=fake)) as c:
        yield c


def test_healthcheck(client):
    assert client.get("/api/healthcheck").json() == {
        "status": "ok",
        "dataset": "100k",
        "num_movies": 3,
    }


def test_retrieval_passes_options_through(client, fake):
    response = client.post(
        "/api/v1/retrieval",
        json={"user": USER, "top_k": 2, "approximate": False, "exclude_seen": False},
    )
    assert response.status_code == 200
    assert response.json() == {"movie_ids": ["1", "2"]}
    assert fake.calls[-1] == ("retrieve", USER, 2, False, False, [])


def test_retrieval_defaults(client, fake):
    client.post("/api/v1/retrieval", json={"user": USER})
    assert fake.calls[-1][2:] == (10, True, True, [])


def test_extra_movies_can_be_excluded(client, fake):
    body = {"user": USER, "top_k": 3, "exclude_movie_ids": ["50", "181"]}
    assert client.post("/api/v1/recommendations", json=body).status_code == 200
    assert fake.calls[-1][-1] == ["50", "181"]
    assert client.post("/api/v1/retrieval", json=body).status_code == 200
    assert fake.calls[-1][-1] == ["50", "181"]


@pytest.mark.parametrize("ids", [["bad id"], [""], ["1"] * 1001])
def test_excluded_ids_are_validated(client, ids):
    body = {"user": USER, "exclude_movie_ids": ids}
    assert client.post("/api/v1/recommendations", json=body).status_code == 422


def test_ranking_accepts_optional_genres(client, fake):
    movies = [
        {"movie_id": "1", "movie_title": "Toy Story", "movie_genres": ["Animation", "Comedy"]},
        {"movie_id": "2", "movie_title": "GoldenEye"},
    ]
    response = client.post("/api/v1/ranking", json={"user": USER, "movies": movies})
    assert response.status_code == 200
    sent = fake.calls[-1][2]
    assert sent[0]["movie_genres"] == ["Animation", "Comedy"]
    assert sent[1]["movie_genres"] is None


@pytest.mark.parametrize("top_k", [0, -1, 101, 1_000_000])
def test_top_k_is_bounded(client, top_k):
    response = client.post("/api/v1/retrieval", json={"user": USER, "top_k": top_k})
    assert response.status_code == 422


@pytest.mark.parametrize(
    "change",
    [
        {"user_gender": 7},
        {"user_bucketized_age": 999},
        {"user_occupation_label": -5},
        {"user_id": ""},
        {"user_id": "x" * 33},
        {"user_zip_code": "<script>"},
        {"unexpected": "field"},
    ],
)
def test_invalid_users_are_rejected(client, change):
    response = client.post("/api/v1/retrieval", json={"user": {**USER, **change}})
    assert response.status_code == 422


def test_get_is_not_allowed(client):
    assert client.get("/api/v1/retrieval").status_code == 405


def test_ranking_accepts_unknown_release_year_and_keeps_order(client, fake):
    movies = [
        {"movie_id": "267", "movie_title": "unknown", "movie_release_year": None},
        {"movie_id": "5", "movie_title": "Copycat", "movie_release_year": "1995"},
        {"movie_id": "9", "movie_title": "No year field"},
    ]
    response = client.post("/api/v1/ranking", json={"user": USER, "movies": movies})
    assert response.status_code == 200
    assert response.json()["scores"] == [
        {"movie_id": "267", "score": 0.0},
        {"movie_id": "5", "score": 1.0},
        {"movie_id": "9", "score": 2.0},
    ]


def test_ranking_limits_list_size(client):
    movie = {"movie_id": "1", "movie_title": "Toy Story", "movie_release_year": "1995"}
    assert client.post("/api/v1/ranking", json={"user": USER, "movies": []}).status_code == 422
    too_many = {"user": USER, "movies": [movie] * 101}
    assert client.post("/api/v1/ranking", json=too_many).status_code == 422


def test_recommendations_hide_the_unknown_year_placeholder(client):
    response = client.post("/api/v1/recommendations", json={"user": USER, "top_k": 1})
    assert response.status_code == 200
    assert response.json() == {
        "recommendations": [
            {"movie_id": "267", "title": "unknown", "release_year": None, "score": 3.5}
        ]
    }


def test_api_key_is_enforced_when_configured(fake):
    app = create_app(Settings(api_key="s3cret"), recommender=fake)
    with TestClient(app) as client:
        body = {"user": USER}
        assert client.post("/api/v1/retrieval", json=body).status_code == 401
        wrong = client.post("/api/v1/retrieval", json=body, headers={"X-API-Key": "nope"})
        assert wrong.status_code == 401
        ok = client.post("/api/v1/retrieval", json=body, headers={"X-API-Key": "s3cret"})
        assert ok.status_code == 200
        # Health and metrics stay public for platform probes.
        assert client.get("/api/healthcheck").status_code == 200
        assert client.get("/metrics").status_code == 200


def test_root_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"
