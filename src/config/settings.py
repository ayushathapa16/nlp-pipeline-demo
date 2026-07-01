import os
from pathlib import Path

from dotenv import load_dotenv

from src.config.bert import DistilBertConfig, PrefilterConfig
from src.config.llm import LLMStageConfig, OpenAIConfig

load_dotenv()

_OUTPUT_DIR = Path("data/processed")
_CHECKPOINTS_DIR = Path("data/checkpoints")
_MODEL_DIR = os.getenv("DISTILBERT_MODEL_PATH", "model")


class Settings:
    OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "10"))
    MAX_REQUESTS = int(os.getenv("MAX_REQUESTS", "500"))
    RATE_LIMIT_PERIOD = int(os.getenv("RATE_LIMIT_PERIOD", "60"))
    MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))

    @classmethod
    def get_openai_config(cls) -> OpenAIConfig:
        return OpenAIConfig(
            api_key=cls.OPENAI_API_KEY,
            base_url=cls.OPENAI_BASE_URL,
            max_concurrency=cls.MAX_CONCURRENCY,
            max_requests=cls.MAX_REQUESTS,
            rate_limit_period=cls.RATE_LIMIT_PERIOD,
            max_retries=cls.MAX_RETRIES,
        )

    @classmethod
    def get_distilbert_config(cls) -> DistilBertConfig:
        return DistilBertConfig(
            model_path=_MODEL_DIR,
            max_length=128,
            batch_size=32,
        )

    @classmethod
    def get_prefilter_config(cls) -> PrefilterConfig:
        return PrefilterConfig(
            process_name="DistilBERT Pre-filter",
            input_path=str(_OUTPUT_DIR / "01_input.parquet"),
            positive_output_path=str(_OUTPUT_DIR / "02_positive.parquet"),
            negative_output_path=str(_OUTPUT_DIR / "02_negative.parquet"),
            checkpoint_path=str(_CHECKPOINTS_DIR / "02_prefilter"),
            id_column="index",
            input_column="text",
            probability_column="probability",
            prediction_column="is_positive",
            threshold=0.5,
            chunk_size=256,
            batch_file_pattern="batch_*_n*.parquet",
            logging_interval_seconds=30,
        )

    @classmethod
    def get_extraction_config(cls) -> LLMStageConfig:
        return LLMStageConfig(
            process_name="LLM Extraction",
            model_name=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            input_path=str(_OUTPUT_DIR / "02_positive.parquet"),
            output_path=str(_OUTPUT_DIR / "03_extracted.parquet"),
            checkpoint_path=str(_CHECKPOINTS_DIR / "03_extraction"),
            input_column="text",
            output_columns=("label", "details", "summary"),
            status_column="extraction_status",
            failure_reason_column="extraction_failure_reason",
            batch_size=50,
            max_tokens=int(os.getenv("MAX_TOKENS", "256")),
            batch_file_pattern="batch_*_n*.parquet",
            logging_interval_seconds=30,
        )
