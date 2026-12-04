"""Training / notebook helpers."""

from __future__ import annotations

import collections
import math

import numpy as np
import tensorflow as tf

from movierec.features import RATING_LABEL


def plot_history(
    history: tf.keras.callbacks.History,
    figsize: tuple[int, int] = (20, 7),
    plot_training: bool = True,
) -> None:
    """Plot every training metric (and its validation counterpart) of a Keras History."""
    import matplotlib.pyplot as plt  # optional dependency, only needed in notebooks

    names = [key for key in history.history if not key.startswith("val_")]
    cols = max(1, math.ceil(len(names) / 3))
    _, axes = plt.subplots(3, cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    for ax, name in zip(axes, names, strict=False):  # spare axes stay empty
        if plot_training:
            ax.plot(history.history[name], label="Training")
        if f"val_{name}" in history.history:
            ax.plot(history.history[f"val_{name}"], label="Validation")
        ax.set_title(name)
        ax.legend()

    plt.tight_layout()
    plt.show()


def sample_listwise(
    rating_dataset: tf.data.Dataset,
    num_list_per_user: int = 10,
    num_examples_per_list: int = 10,
    seed: int | None = None,
) -> tf.data.Dataset:
    """Turn a dataset of single ratings into lists of ratings per user.

    For every user with at least ``num_examples_per_list`` ratings, draw
    ``num_list_per_user`` lists of ``num_examples_per_list`` distinct ratings.
    Every feature in the result has shape ``[num_examples_per_list]``.
    Adapted from the TensorFlow Recommenders listwise ranking tutorial.
    """
    random_state = np.random.RandomState(seed)

    features = list(rating_dataset.element_spec.keys())
    by_user: dict = collections.defaultdict(lambda: {key: [] for key in features})
    for example in rating_dataset.as_numpy_iterator():
        user_lists = by_user[example["user_id"]]
        for key, value in example.items():
            user_lists[key].append(value)

    tensor_slices: dict[str, list] = {key: [] for key in features}
    for feature_lists in by_user.values():
        n_ratings = len(feature_lists[RATING_LABEL])
        if n_ratings < num_examples_per_list:
            continue  # not enough ratings to build a list
        for _ in range(num_list_per_user):
            indices = random_state.choice(n_ratings, size=num_examples_per_list, replace=False)
            for key, values in feature_lists.items():
                tensor_slices[key].append(np.stack([values[i] for i in indices]))

    return tf.data.Dataset.from_tensor_slices(
        {key: np.stack(values) for key, values in tensor_slices.items()}
    )
