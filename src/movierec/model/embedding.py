from collections.abc import Sequence

import numpy as np
import tensorflow as tf


class Embedding(tf.keras.Model):
    """Embeds a dict of raw features and concatenates the per-feature embeddings."""

    def __init__(
        self,
        dataset: tf.data.Dataset,
        embedding_dim: int,
        str_features: Sequence[str] = (),
        int_features: Sequence[str] = (),
        text_features: Sequence[str] = (),
    ) -> None:
        """
        Parameters:
            - dataset (tf.data.Dataset): Batched dataset of feature dicts, used to
                build each feature's vocabulary.
            - embedding_dim (int): Dimensionality of every feature embedding.
            - str_features: Categorical string features (StringLookup + Embedding).
            - int_features: Categorical numeric features (IntegerLookup + Embedding).
            - text_features: Free-text features (TextVectorization + Embedding +
                average pooling).
        """
        super().__init__()

        if not (str_features or int_features or text_features):
            raise ValueError("Embedding needs at least one feature")

        self._embedding_dim = embedding_dim
        self.embeddings: dict[str, tf.keras.Sequential] = {}

        for feature in str_features:
            self.embeddings[feature] = self._lookup_embedding(
                tf.keras.layers.StringLookup, dataset.map(lambda x, f=feature: x[f])
            )
        for feature in int_features:
            self.embeddings[feature] = self._lookup_embedding(
                tf.keras.layers.IntegerLookup, dataset.map(lambda x, f=feature: x[f])
            )
        for feature in text_features:
            self.embeddings[feature] = self._text_embedding(dataset.map(lambda x, f=feature: x[f]))

    def _lookup_embedding(self, lookup_cls: type, values: tf.data.Dataset) -> tf.keras.Sequential:
        """Vocabulary lookup followed by an embedding (index 0 is reserved for OOV)."""
        vocabulary = np.unique(np.concatenate(list(values.as_numpy_iterator())))
        return tf.keras.Sequential(
            [
                lookup_cls(mask_token=None, vocabulary=vocabulary),
                tf.keras.layers.Embedding(len(vocabulary) + 1, self._embedding_dim),
            ]
        )

    def _text_embedding(self, values: tf.data.Dataset) -> tf.keras.Sequential:
        """Tokenize text, embed every token and average the token embeddings."""
        vectorizer = tf.keras.layers.TextVectorization()
        vectorizer.adapt(values)
        return tf.keras.Sequential(
            [
                vectorizer,
                tf.keras.layers.Embedding(
                    vectorizer.vocabulary_size(), self._embedding_dim, mask_zero=True
                ),
                tf.keras.layers.GlobalAveragePooling1D(),
            ]
        )

    def call(self, inputs: dict[str, tf.Tensor]) -> tf.Tensor:
        """Return the concatenated embeddings of all configured features."""
        return tf.concat(
            [layer(inputs[feature]) for feature, layer in self.embeddings.items()], axis=-1
        )

    @property
    def embeddings_output_dim(self) -> int:
        """Size of the concatenated embedding vector."""
        return len(self.embeddings) * self._embedding_dim
