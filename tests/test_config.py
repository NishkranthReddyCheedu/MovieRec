from pathlib import Path

import pytest

from movierec.config import ConfigError, Settings


def test_defaults_without_any_environment():
    s = Settings.from_env({})
    assert (s.host, s.port, s.reload, s.workers, s.log_level) == ("0.0.0.0", 8000, False, 1, "info")
    assert s.model_dir == Path("models")
    assert s.api_key is None


def test_platform_port_wins_over_api_port():
    assert Settings.from_env({"PORT": "7860", "API_PORT": "9000"}).port == 7860
    assert Settings.from_env({"API_PORT": "9000"}).port == 9000


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"API_PORT": "abc"}, "API_PORT must be an integer"),
        ({"PORT": "70000"}, "PORT must be between"),
        ({"API_RELOAD": "maybe"}, "API_RELOAD must be true or false"),
        ({"API_LOG_LEVEL": "loud"}, "API_LOG_LEVEL"),
        ({"CANDIDATE_POOL": "0"}, "CANDIDATE_POOL must be between"),
        ({"RATING_WEIGHT": "high"}, "RATING_WEIGHT must be a number"),
        ({"RATING_WEIGHT": "-1"}, "RATING_WEIGHT must be between"),
    ],
)
def test_invalid_values_fail_with_clear_message(env, message):
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)


def test_blank_api_key_means_disabled():
    assert Settings.from_env({"API_KEY": "  "}).api_key is None
    assert Settings.from_env({"API_KEY": "s3cret"}).api_key == "s3cret"


def test_recommendation_settings():
    s = Settings.from_env({})
    assert (s.candidate_pool, s.rating_weight) == (100, 0.5)
    s = Settings.from_env({"CANDIDATE_POOL": "50", "RATING_WEIGHT": "2"})
    assert (s.candidate_pool, s.rating_weight) == (50, 2.0)
