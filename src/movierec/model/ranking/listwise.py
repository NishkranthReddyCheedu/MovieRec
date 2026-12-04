import tensorflow as tf

from movierec.model.ranking.base import BaseRanking


class ListwiseRanking(BaseRanking):
    """Scores a whole list of movies per user (inputs shaped ``[batch, list_size]``)."""

    def compute_loss(self, inputs: dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        return self.task(
            predictions=tf.squeeze(self(inputs), axis=-1),
            labels=self._labels(inputs),
            compute_metrics=not training,
        )
