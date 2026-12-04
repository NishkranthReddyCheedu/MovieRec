import tensorflow as tf
import tensorflow_recommenders as tfrs

from movierec.features import RATING_LABEL


class BaseRanking(tfrs.models.Model):
    """Scores (user, movie) pairs with an MLP over the concatenated tower outputs.

    Subclasses decide how the loss is computed (pointwise or listwise).
    """

    def __init__(
        self,
        query_tower: tf.keras.Model,
        candidate_tower: tf.keras.Model,
        task: tfrs.tasks.Ranking,
    ) -> None:
        super().__init__()
        self.query_tower = query_tower
        self.candidate_tower = candidate_tower
        self.task = task
        self.rating_model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(256, activation="relu"),
                tf.keras.layers.Dense(64, activation="relu"),
                tf.keras.layers.Dense(1),
            ]
        )

    def call(self, inputs: dict[str, tf.Tensor]) -> tf.Tensor:
        """Predicted rating, shape ``[..., 1]``."""
        query_embeddings = self.query_tower(inputs)
        candidate_embeddings = self.candidate_tower(inputs)
        return self.rating_model(tf.concat([query_embeddings, candidate_embeddings], axis=-1))

    def _labels(self, inputs: dict[str, tf.Tensor]) -> tf.Tensor:
        return inputs[RATING_LABEL]

    def compute_loss(self, inputs: dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        raise NotImplementedError
