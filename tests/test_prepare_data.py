"""scripts/prepare_data.py: CSV files in, loadable Parquet files out."""

import importlib.util
from pathlib import Path

import pytest

from movierec.data import load_movielens

_SPEC = importlib.util.spec_from_file_location(
    "prepare_data", Path(__file__).parents[1] / "scripts" / "prepare_data.py"
)
prepare_data = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prepare_data)


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


@pytest.fixture
def movielens_style_csvs(tmp_path):
    ratings = write(
        tmp_path / "ratings.csv",
        "userId,movieId,rating,timestamp\n"
        "1,10,4.5,964982703\n1,11,3,964982800\n2,10,5,964983000\n"
        "2,10,2,964984000\n"  # repeated rating: the later one wins
        "2,99,4,964985000\n",  # movie 99 is not in movies.csv
    )
    movies = write(
        tmp_path / "movies.csv",
        'movieId,title,genres\n10,"American President, The (1995)",Comedy\n11,Heat,Action\n',
    )
    return ratings, movies


def test_movielens_csvs_become_loadable_parquet(tmp_path, movielens_style_csvs):
    ratings, movies = movielens_style_csvs
    out = tmp_path / "out"
    assert (
        prepare_data.main(
            ["--ratings", str(ratings), "--movies", str(movies), "--out-dir", str(out)]
        )
        == 0
    )

    data = load_movielens(out, "custom")
    titles = dict(zip(data.movies.movie_id, data.movies.movie_title, strict=True))
    years = dict(zip(data.movies.movie_id, data.movies.movie_release_year, strict=True))
    assert titles == {"10": "American President, The", "11": "Heat"}
    assert years == {"10": "1995", "11": "-1"}  # no year -> the training placeholder

    pairs = {(r.user_id, r.movie_id): r.user_rating for r in data.ratings.itertuples()}
    assert pairs == {("1", "10"): 4.5, ("1", "11"): 3.0, ("2", "10"): 2.0}

    # No users.csv: every user gets the documented defaults.
    assert set(data.users.user_id) == {"1", "2"}
    assert (data.users.user_zip_code == "unknown").all()
    assert (data.users.user_gender == 0).all()


def test_users_file_fills_known_users_and_maps_gender(tmp_path, movielens_style_csvs):
    ratings, movies = movielens_style_csvs
    users = write(
        tmp_path / "users.csv", "user_id;gender;age;occupation;zip_code\n1;M;25;4;53211\n"
    )
    tables = prepare_data.prepare(ratings, movies, users, tmp_path / "out")
    by_id = tables["users"].set_index("user_id")
    assert by_id.loc["1"].tolist() == [1, "53211", 25.0, 4]
    assert by_id.loc["2"].tolist() == [0, "unknown", 0.0, 0]  # not in users.csv


def test_dates_become_unix_seconds(tmp_path, movielens_style_csvs):
    _, movies = movielens_style_csvs
    ratings = write(
        tmp_path / "dated.csv",
        "user_id,movie_id,rating,timestamp\nu1,10,5,2024-01-03\nu1,11,3,2024-01-03 00:00:01\n",
    )
    tables = prepare_data.prepare(ratings, movies, None, tmp_path / "out")
    assert tables["ratings"]["timestamp"].tolist() == [1704240000, 1704240001]


@pytest.mark.parametrize(
    ("ratings_csv", "message"),
    [
        ("userId,movieId\n1,10\n", "missing column"),
        ("userId,movieId,rating\n1,10,good\n", "rating must be a number"),
        ("userId,movieId,rating\nuser 1,10,4\n", "user_id"),
        ("userId,movieId,rating,timestamp\n1,10,4,yesterday-ish\n", "timestamp"),
        ("userId,movieId,rating\n1,999,4\n", "No ratings left"),
    ],
)
def test_bad_files_fail_with_a_clear_message(tmp_path, movielens_style_csvs, ratings_csv, message):
    _, movies = movielens_style_csvs
    ratings = write(tmp_path / "bad.csv", ratings_csv)
    with pytest.raises(prepare_data.DataError, match=message):
        prepare_data.prepare(ratings, movies, None, tmp_path / "out")
