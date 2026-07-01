from abc import ABC, abstractmethod


class ClassifierClient(ABC):
    """Provider-agnostic interface for batch text classifiers.

    Concrete implementations (e.g. DistilBertClassifier) live in
    infrastructure/. Application code depends only on this port.
    """

    @abstractmethod
    def predict_probability(self, texts: list[str]) -> list[float]:
        """Return the positive-class probability for each input text.

        Args:
            texts: Batch of input strings to classify.

        Returns:
            Positive-class probability in [0.0, 1.0] for each text,
            in the same order as the input.

        Raises:
            ClassifierInferenceError: When inference fails for the batch.
        """
