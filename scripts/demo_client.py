"""Example client: ask a running MovieRec API for recommendations.

    python scripts/demo_client.py                      # http://localhost:8000
    python scripts/demo_client.py --url https://... --api-key ...

Uses only the standard library, so it runs without installing anything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

SAMPLE_USER = {
    "user_id": "138",
    "user_gender": 1,
    "user_zip_code": "53211",
    "user_bucketized_age": 45.0,
    "user_occupation_label": 4,
}


def post(base_url: str, path: str, body: dict[str, Any], api_key: str | None) -> Any:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = urllib.request.Request(  # noqa: S310  (URL is supplied by the user running this)
        base_url.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("MOVIEREC_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.environ.get("API_KEY") or None)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    try:
        # 1. Both stages in one call.
        result = post(
            args.url,
            "/api/v1/recommendations",
            {"user": SAMPLE_USER, "top_k": args.top_k},
            args.api_key,
        )
        print(f"Top {args.top_k} for user {SAMPLE_USER['user_id']}:")
        for i, movie in enumerate(result["recommendations"], 1):
            year = movie["release_year"] or "????"
            print(f"{i:>3}. {movie['title']} ({year})  predicted rating {movie['score']:.2f}")

        # 2. The two stages separately.
        retrieved = post(
            args.url, "/api/v1/retrieval", {"user": SAMPLE_USER, "top_k": 3}, args.api_key
        )
        print("\nRetrieval only:", retrieved["movie_ids"])
        ranked = post(
            args.url,
            "/api/v1/ranking",
            {
                "user": SAMPLE_USER,
                "movies": [
                    {"movie_id": "1", "movie_title": "Toy Story", "movie_release_year": "1995"},
                    {"movie_id": "267", "movie_title": "unknown", "movie_release_year": None},
                ],
            },
            args.api_key,
        )
        print("Ranking only:  ", ranked["scores"])
    except urllib.error.HTTPError as error:
        print(f"API error {error.code}: {error.read().decode()}", file=sys.stderr)
        return 1
    except urllib.error.URLError as error:
        print(f"Cannot reach {args.url}: {error.reason}. Is the API running?", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
