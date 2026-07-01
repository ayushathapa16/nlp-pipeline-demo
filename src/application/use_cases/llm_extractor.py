import json
import logging
import os
from typing import Any

import numpy as np
import pandas as pd

from src.application.use_cases.base import LLMPipelineStep
from src.domain.enums.status import Status
from src.domain.error import (
    LLMBadRequestError,
    LLMContentFilterError,
    LLMServerTimeoutError,
    LLMTokenLimitError,
    LLMUnavailableError,
    LLMUnexpectedError,
)

logger = logging.getLogger(__name__)

_VALID_LABELS = frozenset({"positive", "negative", "mixed"})


class LLMExtractor(LLMPipelineStep):
    """Stage 2 — LLM structured extraction.

    Calls the LLM for each document that passed the pre-filter and extracts a
    structured JSON payload. Invalid responses and transient errors are handled
    per-row without failing the whole batch.

    The system prompt is loaded from the SYSTEM_PROMPT env var at call time,
    keeping prompt content out of version control.
    """

    @property
    def _system_prompt(self) -> str:
        prompt = os.environ.get("SYSTEM_PROMPT", "")
        if not prompt:
            raise RuntimeError(
                "SYSTEM_PROMPT environment variable is not set. "
                "Set it to your task-specific system prompt before running."
            )
        return prompt

    async def _process_row(self, index: Any, text: str) -> dict[str, Any]:
        label_col, details_col, summary_col = self.config.output_columns
        status_col = self.config.status_column
        reason_col = self.config.failure_reason_column

        def _fail(reason: str) -> dict[str, Any]:
            return {
                "index": index,
                label_col: np.nan,
                details_col: np.nan,
                summary_col: np.nan,
                status_col: Status.FAILURE.value,
                reason_col: reason,
            }

        def _pending() -> dict[str, Any]:
            return {
                "index": index,
                label_col: None,
                details_col: None,
                summary_col: None,
                status_col: Status.PENDING.value,
                reason_col: None,
            }

        if pd.isna(text) or not str(text).strip():
            logger.warning("Empty row %s — skipping", index)
            return _fail("empty_input")

        try:
            response = await self.llm_client.make_api_call(
                model=self.config.model_name,
                system_prompt=self._system_prompt,
                user_prompt=str(text),
                max_tokens=self.config.max_tokens,
            )
            result = json.loads(response)

            label = result.get("label")
            if label not in _VALID_LABELS:
                logger.warning(
                    "Invalid label %r for row %s — marking failure", label, index
                )
                return _fail("invalid_label")

            return {
                "index": index,
                label_col: label,
                details_col: json.dumps(result.get("details", [])),
                summary_col: result.get("summary"),
                status_col: Status.SUCCESS.value,
                reason_col: None,
            }

        except LLMTokenLimitError:
            return _fail("token_limit")
        except LLMContentFilterError:
            return _fail("content_filter")
        except LLMBadRequestError:
            return _fail("bad_request")
        except LLMUnavailableError:
            return _fail("provider_unavailable")
        except LLMServerTimeoutError:
            # Transient — leave PENDING so the next run retries this row.
            return _pending()
        except LLMUnexpectedError:
            return _fail("unexpected_error")
        except json.JSONDecodeError:
            logger.warning("Invalid JSON for row %s", index)
            return _fail("invalid_json")
        except Exception:
            logger.exception("Unexpected error for row %s", index)
            return _fail("unexpected_error")
