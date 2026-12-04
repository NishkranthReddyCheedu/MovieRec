from collections.abc import Sequence

import tensorflow as tf
import tensorflow_recommenders as tfrs

from movierec.model.embedding import Embedding


class Tower(tf.keras.Model):
    """Query or candidate tower: embeddings -> optional DCN cross layer -> dense layers."""

    def __init__(
        self,
        embedding_model: Embedding,
        cross_layer_projection_dim: int | None = None,
        dense_layers: Sequence[int] = (),
    ) -> None:
        """
        Parameters:
            - embedding_model (Embedding): Turns raw input features into one vector.
            - cross_layer_projection_dim (int | None): Projection size of a low-rank
                Deep & Cross Network layer; `None` disables the cross layer.
                More: https://www.tensorflow.org/recommenders/examples/dcn
            - dense_layers (Sequence[int]): Sizes of the dense layers. All but the
                last use ReLU. At least one is recommended so that both towers emit
                vectors of the same size.
        """
        super().__init__()

        self._embedding_model = embedding_model
        self._cross_layer = (
            tfrs.layers.dcn.Cross(
                projection_dim=int(cross_layer_projection_dim),
                kernel_initializer="glorot_uniform",
            )
            if cross_layer_projection_dim
            else None
        )

        sizes = list(dense_layers)
        self._dense_layers = (
            tf.keras.Sequential(
                [tf.keras.layers.Dense(size, activation="relu") for size in sizes[:-1]]
                + [tf.keras.layers.Dense(sizes[-1])]
            )
            if sizes
            else None
        )

    def call(self, inputs: dict[str, tf.Tensor]) -> tf.Tensor:
        x = self._embedding_model(inputs)
        if self._cross_layer is not None:
            x = self._cross_layer(x)
        if self._dense_layers is not None:
            x = self._dense_layers(x)
        return x
