"""MovieRec: a multi-stage (retrieval + ranking) two-tower movie recommender."""

import os

# TensorFlow Recommenders is built on Keras 2. From TF 2.16 on, `tf.keras` is
# Keras 3 unless this flag is set *before* TensorFlow is first imported, so it
# lives here, in the package root, which is imported before any submodule.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

__version__ = "0.2.0"
