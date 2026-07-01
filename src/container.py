from src.application.use_cases.llm_extractor import LLMExtractor
from src.config.settings import Settings
from src.infrastructure.llm.openai_client import OpenAIClient

llm = OpenAIClient(config=Settings.get_openai_config())

extraction_pipeline = LLMExtractor(
    llm_client=llm,
    config=Settings.get_extraction_config(),
)


def build_prefilter_pipeline():
    """Build the DistilBERT pre-filter pipeline.

    Constructed lazily because DistilBertClassifier imports torch/transformers
    (the bert dependency group), which LLM-only stages don't require.
    """
    from src.application.use_cases.bert_prefilter import BertPrefilter
    from src.infrastructure.bert.distilbert_client import DistilBertClassifier

    classifier = DistilBertClassifier(config=Settings.get_distilbert_config())
    return BertPrefilter(classifier=classifier, config=Settings.get_prefilter_config())
