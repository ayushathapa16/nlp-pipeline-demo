from dataclasses import dataclass


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str
    base_url: str
    max_concurrency: int
    max_requests: int
    rate_limit_period: int
    max_retries: int


@dataclass(frozen=True)
class LLMStageConfig:
    process_name: str
    model_name: str
    input_path: str
    output_path: str
    checkpoint_path: str
    input_column: str
    output_columns: tuple[str, ...]
    status_column: str
    failure_reason_column: str
    batch_size: int
    max_tokens: int
    batch_file_pattern: str
    logging_interval_seconds: int
