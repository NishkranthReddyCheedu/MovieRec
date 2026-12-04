"""Run the API server: ``python -m movierec.api``."""

import uvicorn

from movierec.config import Settings


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run(
        "movierec.api.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        workers=settings.workers,
        log_level=settings.log_level,
    )


if __name__ == "__main__":
    main()
