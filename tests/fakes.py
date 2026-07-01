from src.domain.error import ClassifierInferenceError
from src.domain.ports.classifier_client import ClassifierClient
from src.domain.ports.llm_client import LLMClient


class ScriptedLLMClient(LLMClient):
    """Fake LLMClient that replays a scripted sequence of responses.

    Each item in ``script`` is either a string (returned from make_api_call)
    or an Exception instance (raised). Items are consumed in order, one per
    call, so tests can model exact retry and error-path scenarios.
    """

    def __init__(self, script: list):
        self.script = list(script)
        self.calls: list[str] = []

    async def make_api_call(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
    ) -> str:
        self.calls.append(user_prompt)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class KeywordClassifier(ClassifierClient):
    """Scores 0.9 for texts containing a keyword, else 0.1.

    Useful for writing deterministic pre-filter tests without a real model.
    """

    def __init__(self, keyword: str = "positive"):
        self.keyword = keyword
        self.calls: list[list[str]] = []

    def predict_probability(self, texts: list[str]) -> list[float]:
        self.calls.append(list(texts))
        return [0.9 if self.keyword in t.lower() else 0.1 for t in texts]


class ExplodingClassifier(ClassifierClient):
    """Always raises ClassifierInferenceError — for testing failure handling."""

    def predict_probability(self, texts: list[str]) -> list[float]:
        raise ClassifierInferenceError("inference failed")
