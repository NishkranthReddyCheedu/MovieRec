"""Application settings, read from environment variables (and an optional .env file).

Every setting has a safe default, so the API starts without any configuration
when the exported models live in ``models/`` and the data in ``data/``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_TRUE = {"1", "true", "t", "yes", "y", "on"}
_FALSE = {"0", "false", "f", "no", "n", "off"}


class ConfigError(ValueError):
    """Raised when an environment variable holds an invalid value."""


def _get_int(env: dict[str, str], name: str, default: int, minimum: int, maximum: int) -> int:
    raw = env.get(name, "").strip()
    if raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from None
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


def _get_float(
    env: dict[str, str], name: str, default: float, minimum: float, maximum: float
) -> float:
    raw = env.get(name, "").strip()
    if raw == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


def _get_bool(env: dict[str, str], name: str, default: bool) -> bool:
    raw = env.get(name, "").strip().lower()
    if raw == "":
        return default
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ConfigError(f"{name} must be true or false, got {raw!r}")


def _get_str(env: dict[str, str], name: str, default: str) -> str:
    raw = env.get(name, "").strip()
    return raw or default


@dataclass(frozen=True)
class Settings:
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    workers: int = 1
    log_level: str = "info"

    model_dir: Path = Path("models")
    data_dir: Path = Path("data")

    # Optional shared secret. When set, every /api/v1/* request must send it
    # in the X-API-Key header.
    api_key: str | None = None

    # /api/v1/recommendations: how many candidates are retrieved and ordered, and how
    # much the predicted rating counts against the retrieval order (see Recommender).
    candidate_pool: int = 100
    rating_weight: float = 0.5

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None, *, dotenv: bool = True) -> Settings:
        """Build settings from ``env`` (defaults to ``os.environ``).

        ``PORT`` (set by most hosting platforms) takes precedence over ``API_PORT``.
        """
        if env is None:
            if dotenv:
                load_dotenv()
            env = dict(os.environ)

        log_level = _get_str(env, "API_LOG_LEVEL", "info").lower()
        if log_level not in {"critical", "error", "warning", "info", "debug", "trace"}:
            raise ConfigError(f"API_LOG_LEVEL is not a valid log level: {log_level!r}")

        port_var = "PORT" if env.get("PORT", "").strip() else "API_PORT"
        return cls(
            host=_get_str(env, "API_HOST", "0.0.0.0"),
            port=_get_int(env, port_var, 8000, 1, 65535),
            reload=_get_bool(env, "API_RELOAD", False),
            workers=_get_int(env, "API_WORKERS", 1, 1, 64),
            log_level=log_level,
            model_dir=Path(_get_str(env, "MODEL_DIR", "models")),
            data_dir=Path(_get_str(env, "DATA_DIR", "data")),
            api_key=env.get("API_KEY", "").strip() or None,
            candidate_pool=_get_int(env, "CANDIDATE_POOL", 100, 1, 1000),
            rating_weight=_get_float(env, "RATING_WEIGHT", 0.5, 0.0, 100.0),
        )
