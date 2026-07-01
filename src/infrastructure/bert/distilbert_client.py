import logging

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config.bert import DistilBertConfig
from src.domain.error import ClassifierInferenceError
from src.domain.ports.classifier_client import ClassifierClient

logger = logging.getLogger(__name__)


class DistilBertClassifier(ClassifierClient):
    """Batched DistilBERT inference with CUDA AMP support.

    The model and tokenizer are loaded once at construction and reused across
    all calls. This is the only file in the codebase that imports torch or
    transformers, keeping the heavy ML dependency isolated from application logic.
    """

    def __init__(self, config: DistilBertConfig):
        self.config = config
        self._device = config.device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        logger.info(
            "Loading DistilBERT on device=%s from %s",
            self._device,
            config.model_path,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            config.model_path, use_fast=True
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            config.model_path
        )
        self._model.to(self._device)
        self._model.eval()

    def predict_probability(self, texts: list[str]) -> list[float]:
        """Return positive-class probability for each text, in mini-batches."""
        results: list[float] = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start : start + self.config.batch_size]
            results.extend(self._infer_batch(batch))
        return results

    def _infer_batch(self, texts: list[str]) -> list[float]:
        try:
            texts = [t if isinstance(t, str) else "" for t in texts]
            enc = self._tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(self._device)
            mask = enc["attention_mask"].to(self._device)

            with torch.no_grad():
                if self._device == "cuda":
                    with torch.amp.autocast("cuda"):
                        logits = self._model(
                            input_ids=ids, attention_mask=mask
                        ).logits
                else:
                    logits = self._model(
                        input_ids=ids, attention_mask=mask
                    ).logits

            # Positive-class probability is at column index 1.
            return F.softmax(logits, dim=1)[:, 1].cpu().tolist()

        except Exception as e:
            logger.exception("DistilBERT batch inference failed")
            raise ClassifierInferenceError(
                f"Batch inference failed: {type(e).__name__}"
            ) from e
