import tensorflow as tf
import tensorflow_recommenders as tfrs

# Optional training input: how often each rating's movie appears in the training data.
SAMPLING_PROBABILITY = "candidate_sampling_probability"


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
        # In-batch softmax uses the other movies of the batch as negatives, so
        # popular movies are over-penalized. When the inputs carry each movie's
        # sampling probability, the task applies the logQ correction for it.
        return self.task(
            query_embeddings=self.query_tower(inputs),
            candidate_embeddings=self.candidate_tower(inputs),
            candidate_sampling_probability=inputs.get(SAMPLING_PROBABILITY),
            compute_metrics=not training,
        )
