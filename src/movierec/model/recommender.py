import tensorflow as tf
import tensorflow_recommenders as tfrs

from movierec.model.ranking.base import BaseRanking
from movierec.model.retrieval import Retrieval


class RecommenderModel(tfrs.models.Model):
    """Jointly trains a retrieval and a ranking model that share the same towers.

    The total loss is ``ranking_weight * ranking_loss + retrieval_weight * retrieval_loss``.
    """

    def __init__(
        self,
        ranking_model: BaseRanking,
        retrieval_model: Retrieval,
        ranking_weight: float = 1.0,
        retrieval_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.ranking_model = ranking_model
        self.retrieval_model = retrieval_model
        self.ranking_weight = ranking_weight
        self.retrieval_weight = retrieval_weight

    @property
    def query_tower(self) -> tf.keras.Model:
        return self.retrieval_model.query_tower

    @property
    def candidate_tower(self) -> tf.keras.Model:
        return self.retrieval_model.candidate_tower

    def call(self, inputs: dict[str, tf.Tensor]) -> tf.Tensor:
        """Predicted ratings from the ranking model."""
        return self.ranking_model(inputs)

    def compute_loss(self, inputs: dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        ranking_loss = self.ranking_model.compute_loss(inputs, training)
        retrieval_loss = self.retrieval_model.compute_loss(inputs, training)
        return self.ranking_weight * ranking_loss + self.retrieval_weight * retrieval_loss
