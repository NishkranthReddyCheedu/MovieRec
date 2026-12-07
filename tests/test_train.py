"""Training helpers: popularity baseline, logQ sampling probabilities, CLI options."""

import pandas as pd
import pytest

from movierec.model.retrieval import SAMPLING_PROBABILITY
from movierec.train import TrainConfig, _ratings_dataset, parse_args, popularity_baseline


def test_popularity_baseline_counts_validation_hits():
    train = pd.DataFrame({"movie_id": ["a", "a", "a", "b", "b", "c"]})
    valid = pd.DataFrame({"movie_id": ["a", "b", "c", "d"]})
    metrics = popularity_baseline(train, valid, ks=(1, 2))
    assert metrics == {
        "popularity_baseline/top_1_categorical_accuracy": 0.25,  # only "a"
        "popularity_baseline/top_2_categorical_accuracy": 0.5,  # "a" and "b"
    }


def _frame(movie_ids):
    from movierec.data import load_movielens

    row = load_movielens("data", "100k").training_frame().iloc[0]
    return pd.DataFrame([row] * len(movie_ids)).assign(movie_id=movie_ids)


def test_sampling_probability_uses_the_fitted_ratings():
    fit = _frame(["1", "1", "1", "2"])
    valid = _frame(["1", "2", "3"])  # "3" was never trained on
    batch = next(iter(_ratings_dataset(valid, TrainConfig(), shuffle=False, fit_frame=fit)))
    assert batch[SAMPLING_PROBABILITY].numpy().tolist() == pytest.approx([0.75, 0.25, 0.25])


def test_sampling_probability_can_be_turned_off():
    cfg = TrainConfig(popularity_correction=False)
    batch = next(iter(_ratings_dataset(_frame(["1"]), cfg, shuffle=False)))
    assert SAMPLING_PROBABILITY not in batch


def test_cli_options():
    cfg = parse_args(
        [
            "--early-stopping-metric",
            "rmse",
            "--no-refit",
            "--validation-split",
            "random",
            "--no-popularity-correction",
        ]
    )
    assert cfg.early_stopping_metric == "rmse"
    assert cfg.validation_split == "random"
    assert not cfg.refit_on_all
    assert not cfg.popularity_correction
    with pytest.raises(SystemExit):
        parse_args(["--early-stopping-metric", "accuracy"])


def test_blended_order():
    from movierec.inference import blended_order

    scores = [3.0, 4.0, 5.0]  # in retrieval order
    assert blended_order(scores, 0.0) == [0, 1, 2]  # retrieval order
    assert blended_order(scores, 100.0) == [2, 1, 0]  # predicted rating decides
    assert blended_order([4.0, 4.0], 1.0) == [0, 1]  # equal ratings: no division by zero
    assert blended_order([], 1.0) == []
