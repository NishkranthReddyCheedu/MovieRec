import pytest

from movierec.data import load_movielens, split_frame
from movierec.features import (
    MOVIE_FEATURES,
    UNKNOWN_GENRES,
    UNKNOWN_RELEASE_YEAR,
    USER_FEATURES,
    display_year,
    normalize_genres,
    normalize_release_year,
)


@pytest.fixture(scope="module")
def ml100k():
    return load_movielens("data", "100k")


@pytest.mark.parametrize("value", [None, float("nan"), "", " ", "nan", "None"])
def test_missing_release_years_use_the_training_placeholder(value):
    assert normalize_release_year(value) == UNKNOWN_RELEASE_YEAR


def test_release_year_round_trip():
    assert normalize_release_year(1995) == "1995"
    assert display_year("1995") == "1995"
    assert display_year(UNKNOWN_RELEASE_YEAR) is None


def test_load_100k(ml100k):
    assert len(ml100k.users) == 943
    assert len(ml100k.movies) == 1682
    assert len(ml100k.ratings) == 100_000
    assert ml100k.movies["movie_id"].is_unique
    assert ml100k.users["user_id"].is_unique
    # Movie 267 has no release year in MovieLens; it must not be null.
    assert ml100k.movies["movie_release_year"].notna().all()
    year = ml100k.movies.set_index("movie_id").loc["267", "movie_release_year"]
    assert year == UNKNOWN_RELEASE_YEAR


def test_training_frame_has_every_feature(ml100k):
    frame = ml100k.training_frame()
    assert len(frame) == 100_000
    assert set(USER_FEATURES) | set(MOVIE_FEATURES) <= set(frame.columns)
    assert frame.notna().all().all()


def test_split_is_deterministic_and_complete(ml100k):
    frame = ml100k.ratings
    train_a, valid_a = split_frame(frame, 0.8, seed=1)
    train_b, _ = split_frame(frame, 0.8, seed=1)
    assert (len(train_a), len(valid_a)) == (80_000, 20_000)
    assert train_a.equals(train_b)


@pytest.mark.parametrize("fraction", [0.0, 1.0, 1.5])
def test_split_rejects_bad_fraction(ml100k, fraction):
    with pytest.raises(ValueError):
        split_frame(ml100k.ratings, fraction, seed=1)


def test_unknown_dataset_and_missing_files(tmp_path):
    with pytest.raises(ValueError):
        load_movielens("data", "25m")
    with pytest.raises(FileNotFoundError):
        load_movielens(tmp_path, "100k")


def test_genres_are_loaded_as_tokens(ml100k):
    genres = ml100k.movies.set_index("movie_id")["movie_genres"]
    assert genres.loc["1"] == "2 3 4"  # Toy Story: Animation, Children's, Comedy
    assert (genres != "").all()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, UNKNOWN_GENRES),
        (float("nan"), UNKNOWN_GENRES),
        ([], UNKNOWN_GENRES),
        ("(no genres listed)", UNKNOWN_GENRES),
        ([2, 3], "2 3"),
        ("Comedy|Film Noir", "Comedy Film-Noir"),
        ("Comedy Film-Noir", "Comedy Film-Noir"),  # already normalized: unchanged
        (["Sci-Fi"], "Sci-Fi"),
    ],
)
def test_normalize_genres(value, expected):
    assert normalize_genres(value) == expected


def test_time_split_validates_on_the_newest_ratings(ml100k):
    train, valid = split_frame(ml100k.ratings, 0.8, seed=1, by="time")
    assert (len(train), len(valid)) == (80_000, 20_000)
    assert train["timestamp"].max() <= valid["timestamp"].min()


def test_time_split_without_timestamps_falls_back_to_random(ml100k):
    frame = ml100k.ratings.assign(timestamp=0)
    by_time, _ = split_frame(frame, 0.8, seed=1, by="time")
    at_random, _ = split_frame(frame, 0.8, seed=1, by="random")
    assert by_time.equals(at_random)
