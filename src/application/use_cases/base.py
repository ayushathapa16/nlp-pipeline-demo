import asyncio
import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.llm import LLMStageConfig
from src.domain.enums.status import Status
from src.domain.ports.llm_client import LLMClient

logger = logging.getLogger(__name__)


class LLMPipelineStep(ABC):
    """Base class for async LLM batch-processing pipeline steps.

    Subclasses implement _process_row to handle a single input row. This base
    manages all surrounding machinery: loading input, resuming from checkpoints,
    scheduling rows concurrently with asyncio.as_completed, checkpointing
    completed rows in batches, logging progress, and writing the final output.

    Checkpoint files use an atomic tmp-then-rename write so a crash mid-write
    never leaves a corrupt file on disk.
    """

    def __init__(self, llm_client: LLMClient, config: LLMStageConfig):
        self.llm_client = llm_client
        self.config = config
        self._last_logged = time.monotonic()

    @abstractmethod
    async def _process_row(self, index: Any, text: str) -> dict[str, Any]:
        """Process one row and return a result dict.

        The dict must contain: "index", the status column, the failure-reason
        column, and all output columns declared in config.output_columns.
        """

    @property
    def _system_prompt(self) -> str:
        """The system prompt for this pipeline step.

        Load from an environment variable or a file — never hard-code in source.
        """
        raise NotImplementedError

    async def run(self) -> None:
        """Run the pipeline step end to end, resuming from any prior checkpoint."""
        df = pd.read_parquet(self.config.input_path).set_index("index")
        df = self._init_columns(df)

        checkpoint_dir = Path(self.config.checkpoint_path)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        df, next_batch = self._load_checkpoints(df, checkpoint_dir)
        pending = df[df[self.config.status_column] == Status.PENDING.value]

        self._log_start(df, pending)
        df = await self._process_pending(df, pending, checkpoint_dir, next_batch)
        self._log_end(df)

        Path(self.config.output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self.config.output_path)

    # ------------------------------------------------------------------
    # Concurrent processing
    # ------------------------------------------------------------------

    async def _process_pending(
        self,
        df: pd.DataFrame,
        pending: pd.DataFrame,
        checkpoint_dir: Path,
        next_batch: int,
    ) -> pd.DataFrame:
        tasks = [
            self._process_row(index=idx, text=row[self.config.input_column])
            for idx, row in pending.iterrows()
        ]
        buffer: list[Any] = []

        for coro in asyncio.as_completed(tasks):
            result = await coro
            self._apply_result(df, result)
            buffer.append(result["index"])

            if len(buffer) >= self.config.batch_size:
                self._write_checkpoint(
                    df.loc[buffer], checkpoint_dir, next_batch, len(df)
                )
                next_batch += 1
                buffer.clear()

            self._log_progress(df)

        if buffer:
            self._write_checkpoint(
                df.loc[buffer], checkpoint_dir, next_batch, len(df)
            )

        return df

    # ------------------------------------------------------------------
    # Checkpoint read / write
    # ------------------------------------------------------------------

    def _load_checkpoints(
        self, df: pd.DataFrame, checkpoint_dir: Path
    ) -> tuple[pd.DataFrame, int]:
        files = sorted(checkpoint_dir.glob(self.config.batch_file_pattern))
        for f in files:
            batch = pd.read_parquet(f).reindex(
                columns=df.columns, fill_value=None
            )
            batch = batch[~batch.index.duplicated(keep="last")]
            df.update(batch)
        return df, len(files) + 1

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
    # DataFrame helpers
    # ------------------------------------------------------------------

    def _init_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.config.status_column not in df.columns:
            df[self.config.status_column] = Status.PENDING.value
        if self.config.failure_reason_column not in df.columns:
            df[self.config.failure_reason_column] = pd.Series(
                None, index=df.index, dtype=object
            )
        elif df[self.config.failure_reason_column].dtype != object:
            df[self.config.failure_reason_column] = df[
                self.config.failure_reason_column
            ].astype(object)
        for col in self.config.output_columns:
            if col not in df.columns:
                df[col] = None
        return df

    def _apply_result(self, df: pd.DataFrame, result: dict[str, Any]) -> None:
        idx = result["index"]
        for col in self.config.output_columns:
            df.at[idx, col] = result.get(col)
        df.at[idx, self.config.status_column] = result[self.config.status_column]
        df.at[idx, self.config.failure_reason_column] = result.get(
            self.config.failure_reason_column
        )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_start(self, df: pd.DataFrame, pending: pd.DataFrame) -> None:
        total, done = len(df), len(df) - len(pending)
        verb = "Resuming" if done > 0 else "Starting"
        logger.info(
            "%s %s | total=%s completed=%s pending=%s batch_size=%s",
            verb,
            self.config.process_name,
            total,
            done,
            len(pending),
            self.config.batch_size,
        )

    def _log_progress(self, df: pd.DataFrame) -> None:
        now = time.monotonic()
        if now - self._last_logged < self.config.logging_interval_seconds:
            return
        self._last_logged = now
        pending = (df[self.config.status_column] == Status.PENDING.value).sum()
        total = len(df)
        pct = 100 * (total - pending) / total if total else 0.0
        logger.info(
            "%s progress: %.1f%% (%s/%s done)",
            self.config.process_name,
            pct,
            total - pending,
            total,
        )

    def _log_end(self, df: pd.DataFrame) -> None:
        failed = (df[self.config.status_column] == Status.FAILURE.value).sum()
        logger.info(
            "%s complete | success=%s failure=%s total=%s",
            self.config.process_name,
            len(df) - failed,
            failed,
            len(df),
        )
