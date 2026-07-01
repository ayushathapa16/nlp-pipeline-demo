from dataclasses import dataclass


@dataclass(frozen=True)
class DistilBertConfig:
    """Settings for loading and running the DistilBERT classifier."""

    model_path: str
    max_length: int
    batch_size: int
    device: str | None = None


@dataclass(frozen=True)
class PrefilterConfig:
    """Settings for the DistilBERT pre-filter pipeline step."""

    process_name: str
    input_path: str
    positive_output_path: str
    negative_output_path: str
    checkpoint_path: str
    id_column: str
    input_column: str
    probability_column: str
    prediction_column: str
    threshold: float
    chunk_size: int
    batch_file_pattern: str
    logging_interval_seconds: int
