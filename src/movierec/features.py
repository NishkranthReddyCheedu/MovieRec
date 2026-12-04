"""Feature schema shared by training, model export and serving.

Keeping names and dtypes in one place guarantees that the tensors the API
builds at serving time match what the models saw during training.
This module deliberately does not import TensorFlow.
"""

# Feature name -> dtype name (valid for both NumPy and TensorFlow).
USER_FEATURES: dict[str, str] = {
    "user_id": "string",
    "user_gender": "int32",
    "user_zip_code": "string",
    "user_bucketized_age": "float32",
    "user_occupation_label": "int32",
}

MOVIE_FEATURES: dict[str, str] = {
    "movie_id": "string",
    "movie_title": "string",
    "movie_release_year": "string",
}

RATING_LABEL = "user_rating"

# Features each tower embeds, grouped by how they are embedded.
USER_EMBEDDING_FEATURES = {
    "str_features": ["user_id", "user_zip_code"],
    "int_features": ["user_gender", "user_bucketized_age", "user_occupation_label"],
}
MOVIE_EMBEDDING_FEATURES = {
    "str_features": ["movie_release_year"],
    "text_features": ["movie_title"],
}

# Value used for a movie without a known release year. Training and serving
# must use the same placeholder, otherwise the year embedding diverges.
UNKNOWN_RELEASE_YEAR = "-1"


def normalize_release_year(year: object) -> str:
    """Return the release year as the string form the models were trained on."""
    if year is None:
        return UNKNOWN_RELEASE_YEAR
    text = str(year).strip()
    if text == "" or text.lower() in {"nan", "none", "<na>"}:
        return UNKNOWN_RELEASE_YEAR
    return text


def display_year(year: str) -> str | None:
    """Release year for API responses: `None` instead of the training placeholder."""
    return None if year == UNKNOWN_RELEASE_YEAR else year
