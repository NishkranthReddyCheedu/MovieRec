import tensorflow as tf

from movierec.model.ranking.base import BaseRanking


class PointwiseRanking(BaseRanking):
    """Regresses each rating independently (e.g. with MSE)."""

    def compute_loss(self, inputs: dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        return self.task(
            predictions=self(inputs),
            labels=self._labels(inputs),
            compute_metrics=not training,
        )
