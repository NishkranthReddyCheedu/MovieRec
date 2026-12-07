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
    "movie_genres": "string",  # space-separated genre tokens, see normalize_genres
}

RATING_LABEL = "user_rating"

# Features each tower embeds, grouped by how they are embedded.
USER_EMBEDDING_FEATURES = {
    "str_features": ["user_id", "user_zip_code"],
    "int_features": ["user_gender", "user_bucketized_age", "user_occupation_label"],
}
MOVIE_EMBEDDING_FEATURES = {
    # movie_id gives every movie its own learned vector; title words, genres and
    # year let movies with few ratings borrow from similar ones.
    "str_features": ["movie_id", "movie_release_year"],
    "text_features": ["movie_title", "movie_genres"],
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


# Genre text for a movie without genres. Never empty: an empty text feature
# would average zero token embeddings and produce NaN.
UNKNOWN_GENRES = "nogenre"


def normalize_genres(genres: object) -> str:
    """Genres as the space-separated tokens the models are trained on.

    Accepts a list / tuple / array of genre ids or names (MovieLens Parquet files),
    a "Comedy|Drama" string (MovieLens CSV files) or nothing.
    """
    if genres is None:
        return UNKNOWN_GENRES
    if isinstance(genres, str):
        if genres.strip().lower() == "(no genres listed)":  # MovieLens' own placeholder
            return UNKNOWN_GENRES
        # "Comedy|Drama" (MovieLens CSV) or "Comedy, Drama"; a string without
        # separators is taken as already-normalized space-separated tokens.
        separators = "|" if "|" in genres else "," if "," in genres else None
        tokens = genres.split(separators) if separators else genres.split()
    else:
        try:
            tokens = [str(g).strip() for g in genres]
        except TypeError:  # a scalar such as NaN or a single genre id
            text = str(genres).strip()
            tokens = [] if text.lower() in {"nan", "none", "<na>"} else [text]
    # Multi-word genres stay one token: "Film Noir" -> "Film-Noir".
    tokens = ["-".join(t.split()) for t in tokens if t and t.lower() not in {"nan", "none"}]
    if not tokens:
        return UNKNOWN_GENRES
    return " ".join(tokens)


def display_year(year: str) -> str | None:
    """Release year for API responses: `None` instead of the training placeholder."""
    return None if year == UNKNOWN_RELEASE_YEAR else year
