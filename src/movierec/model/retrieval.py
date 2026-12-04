import tensorflow as tf
import tensorflow_recommenders as tfrs


class Retrieval(tfrs.models.Model):
    """Two-tower retrieval model trained with a (sampled) softmax retrieval task."""

    def __init__(
        self,
        query_tower: tf.keras.Model,
        candidate_tower: tf.keras.Model,
        task: tfrs.tasks.Retrieval,
    ) -> None:
        super().__init__()
        self.query_tower = query_tower
        self.candidate_tower = candidate_tower
        self.task = task

    def compute_loss(self, inputs: dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        return self.task(
            query_embeddings=self.query_tower(inputs),
            candidate_embeddings=self.candidate_tower(inputs),
            compute_metrics=not training,
        )
