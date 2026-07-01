import asyncio
import json

import pytest

from src.application.use_cases.llm_extractor import LLMExtractor
from src.config.llm import LLMStageConfig
from src.domain.enums.status import Status
from src.domain.error import (
    LLMBadRequestError,
    LLMContentFilterError,
    LLMServerTimeoutError,
    LLMUnavailableError,
)
from tests.fakes import ScriptedLLMClient

_VALID_RESPONSE = json.dumps({
    "label": "positive",
    "details": ["quality", "price"],
    "summary": "Customer was satisfied with the product.",
})


def _config() -> LLMStageConfig:
    return LLMStageConfig(
        process_name="test extraction",
        model_name="gpt-4o-mini",
        input_path="unused",
        output_path="unused",
        checkpoint_path="unused",
        input_column="text",
        output_columns=("label", "details", "summary"),
        status_column="extraction_status",
        failure_reason_column="extraction_failure_reason",
        batch_size=10,
        max_tokens=256,
        batch_file_pattern="batch_*_n*.parquet",
        logging_interval_seconds=30,
    )


def _run(client, text: str) -> dict:
    step = LLMExtractor(llm_client=client, config=_config())
    return asyncio.run(step._process_row(index=1, text=text))


def test_valid_response_returns_success():
    result = _run(ScriptedLLMClient([_VALID_RESPONSE]), "great product")
    assert result["extraction_status"] == Status.SUCCESS.value
    assert result["label"] == "positive"
    assert result["summary"] == "Customer was satisfied with the product."


def test_invalid_label_returns_failure():
    bad = json.dumps({"label": "unknown", "details": [], "summary": "x"})
    result = _run(ScriptedLLMClient([bad]), "text")
    assert result["extraction_status"] == Status.FAILURE.value
    assert result["extraction_failure_reason"] == "invalid_label"


def test_empty_input_returns_failure():
    result = _run(ScriptedLLMClient([]), "")
    assert result["extraction_status"] == Status.FAILURE.value
    assert result["extraction_failure_reason"] == "empty_input"


def test_invalid_json_returns_failure():
    result = _run(ScriptedLLMClient(["not json"]), "text")
    assert result["extraction_status"] == Status.FAILURE.value
    assert result["extraction_failure_reason"] == "invalid_json"


def test_bad_request_returns_failure():
    result = _run(ScriptedLLMClient([LLMBadRequestError()]), "text")
    assert result["extraction_status"] == Status.FAILURE.value
    assert result["extraction_failure_reason"] == "bad_request"


def test_content_filter_returns_failure():
    result = _run(ScriptedLLMClient([LLMContentFilterError()]), "text")
    assert result["extraction_status"] == Status.FAILURE.value
    assert result["extraction_failure_reason"] == "content_filter"


def test_provider_unavailable_returns_failure():
    result = _run(ScriptedLLMClient([LLMUnavailableError()]), "text")
    assert result["extraction_status"] == Status.FAILURE.value
    assert result["extraction_failure_reason"] == "provider_unavailable"


def test_server_timeout_leaves_row_pending():
    # Transient infrastructure error — row should be left PENDING for next run.
    result = _run(ScriptedLLMClient([LLMServerTimeoutError()]), "text")
    assert result["extraction_status"] == Status.PENDING.value
