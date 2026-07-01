import logging
import os
from pathlib import Path

import pandas as pd

from src.config.bert import PrefilterConfig
from src.domain.error import ClassifierError
from src.domain.ports.classifier_client import ClassifierClient

logger = logging.getLogger(__name__)


class BertPrefilter:
    """Stage 1 — DistilBERT binary pre-filter.

    Scores every row in the input parquet, thresholds the probability into
    positive / negative, and writes two output parquets. Processing is chunked
    and resumable: each chunk is written atomically to a checkpoint file, and
    a re-run skips rows that are already checkpointed.

    Failed chunks (e.g. GPU OOM or tokenizer error) are skipped with a warning
    and retried on the next run, so the step is safe to restart after any crash.
    """

    def __init__(self, classifier: ClassifierClient, config: PrefilterConfig):
        self.classifier = classifier
        self.config = config

    def run(self) -> None:
        df = pd.read_parquet(self.config.input_path).set_index(
            self.config.id_column
        )
        checkpoint_dir = Path(self.config.checkpoint_path)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        processed = self._load_checkpoints(checkpoint_dir)
        pending = df[~df.index.isin(processed.index)]

        logger.info(
            "%s | total=%s done=%s pending=%s",
            self.config.process_name,
            len(df),
            len(processed),
            len(pending),
        )

        next_batch = (
            len(sorted(checkpoint_dir.glob(self.config.batch_file_pattern))) + 1
        )
        self._process_chunks(pending, checkpoint_dir, next_batch, total=len(df))
        self._write_outputs(self._load_checkpoints(checkpoint_dir))

    # ------------------------------------------------------------------
    # Chunk processing
    # ------------------------------------------------------------------

    def _process_chunks(
        self,
        pending: pd.DataFrame,
        checkpoint_dir: Path,
        next_batch: int,
        total: int,
    ) -> None:
        for start in range(0, len(pending), self.config.chunk_size):
            chunk = pending.iloc[start : start + self.config.chunk_size].copy()
            texts = chunk[self.config.input_column].fillna("").tolist()

            try:
                probs = self.classifier.predict_probability(texts)
            except ClassifierError:
                logger.exception(
                    "Inference failed for chunk at offset %s — skipping", start
                )
                continue

            chunk[self.config.probability_column] = probs
            chunk[self.config.prediction_column] = [
                p >= self.config.threshold for p in probs
            ]

            self._write_checkpoint(chunk, checkpoint_dir, next_batch, total)
            next_batch += 1

            logger.info(
                "%s | processed %s/%s pending",
                self.config.process_name,
                min(start + self.config.chunk_size, len(pending)),
                len(pending),
            )

    # ------------------------------------------------------------------
    # Checkpoint read / write
    # ------------------------------------------------------------------

    def _load_checkpoints(self, checkpoint_dir: Path) -> pd.DataFrame:
        files = sorted(checkpoint_dir.glob(self.config.batch_file_pattern))
        if not files:
            return pd.DataFrame()
        combined = pd.concat([pd.read_parquet(f) for f in files])
        return combined[~combined.index.duplicated(keep="last")]

    def _write_checkpoint(
        self,
        batch: pd.DataFrame,
        checkpoint_dir: Path,
        batch_num: int,
        total: int,
    ) -> None:
        final = checkpoint_dir / f"batch_{batch_num:04d}_n{total}.parquet"
        tmp = final.with_name(f"{final.name}.tmp.{os.getpid()}")
        try:
            batch.to_parquet(tmp)
            os.replace(tmp, final)
        finally:
            if tmp.exists():
                tmp.unlink()

    # ------------------------------------------------------------------
    # Output writing
    # ------------------------------------------------------------------

    def _write_outputs(self, results: pd.DataFrame) -> None:
        if self.config.prediction_column in results.columns:
            mask = results[self.config.prediction_column].astype(bool)
            positives = results[mask]
            negatives = results[~mask]
        else:
            positives = negatives = results

        for path in (
            self.config.positive_output_path,
            self.config.negative_output_path,
        ):
            Path(path).parent.mkdir(parents=True, exist_ok=True)

        positives.to_parquet(self.config.positive_output_path)
        negatives.to_parquet(self.config.negative_output_path)

        logger.info(
            "%s complete | positive=%s negative=%s",
            self.config.process_name,
            len(positives),
            len(negatives),
        )
