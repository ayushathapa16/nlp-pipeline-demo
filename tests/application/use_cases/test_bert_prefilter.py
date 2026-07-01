import pandas as pd
import pytest

from src.application.use_cases.bert_prefilter import BertPrefilter
from src.config.bert import PrefilterConfig
from tests.fakes import ExplodingClassifier, KeywordClassifier


def _config(tmp_path, chunk_size: int = 10) -> PrefilterConfig:
    return PrefilterConfig(
        process_name="test prefilter",
        input_path=str(tmp_path / "input.parquet"),
        positive_output_path=str(tmp_path / "positives.parquet"),
        negative_output_path=str(tmp_path / "negatives.parquet"),
        checkpoint_path=str(tmp_path / "checkpoints"),
        id_column="index",
        input_column="text",
        probability_column="probability",
        prediction_column="is_positive",
        threshold=0.5,
        chunk_size=chunk_size,
        batch_file_pattern="batch_*_n*.parquet",
        logging_interval_seconds=30,
    )


def _write_input(tmp_path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet", index=False)


def test_splits_rows_by_threshold(tmp_path):
    _write_input(tmp_path, [
        {"index": 1, "text": "positive review here"},
        {"index": 2, "text": "negative experience"},
        {"index": 3, "text": "positive outcome"},
    ])
    BertPrefilter(KeywordClassifier("positive"), _config(tmp_path)).run()

    positives = pd.read_parquet(_config(tmp_path).positive_output_path)
    negatives = pd.read_parquet(_config(tmp_path).negative_output_path)

    assert set(positives.index) == {1, 3}
    assert set(negatives.index) == {2}


def test_output_contains_probability_and_prediction_columns(tmp_path):
    _write_input(tmp_path, [{"index": 1, "text": "positive review"}])
    config = _config(tmp_path)
    BertPrefilter(KeywordClassifier("positive"), config).run()

    positives = pd.read_parquet(config.positive_output_path)
    assert config.probability_column in positives.columns
    assert config.prediction_column in positives.columns
    assert bool(positives.loc[1, config.prediction_column]) is True


def test_chunking_calls_classifier_per_chunk(tmp_path):
    _write_input(tmp_path, [{"index": i, "text": f"text {i}"} for i in range(5)])
    classifier = KeywordClassifier("positive")
    BertPrefilter(classifier, _config(tmp_path, chunk_size=2)).run()

    # 5 rows at chunk_size=2 → batches of [2, 2, 1]
    assert [len(c) for c in classifier.calls] == [2, 2, 1]


def test_resume_skips_already_checkpointed_rows(tmp_path):
    _write_input(tmp_path, [
        {"index": 1, "text": "positive review"},
        {"index": 2, "text": "neutral text"},
    ])
    config = _config(tmp_path)
    BertPrefilter(KeywordClassifier("positive"), config).run()

    second = KeywordClassifier("positive")
    BertPrefilter(second, config).run()

    assert second.calls == [], "second run should hit no classifier calls"
    assert len(pd.read_parquet(config.positive_output_path)) == 1
    assert len(pd.read_parquet(config.negative_output_path)) == 1


def test_failed_chunk_is_retried_on_next_run(tmp_path):
    _write_input(tmp_path, [{"index": 1, "text": "positive review"}])
    config = _config(tmp_path)

    BertPrefilter(ExplodingClassifier(), config).run()
    assert len(pd.read_parquet(config.positive_output_path)) == 0

    BertPrefilter(KeywordClassifier("positive"), config).run()
    assert set(pd.read_parquet(config.positive_output_path).index) == {1}
