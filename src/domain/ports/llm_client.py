from abc import ABC, abstractmethod


class LLMClient(ABC):
    """Provider-agnostic interface for chat-completion LLMs.

    Concrete implementations (e.g. OpenAIClient) live in infrastructure/.
    Application code depends only on this port, never on a concrete provider.
    """

    @abstractmethod
    async def make_api_call(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
    ) -> str:
        """Prompt a model and return the response text as a string.

        Raises:
            LLMRateLimitError: Rate limit exceeded after max retries.
            LLMContentFilterError: Input or output hit a content filter.
            LLMBadRequestError: Request was rejected by the provider.
            LLMUnavailableError: Provider unreachable or connection failed.
            LLMServerTimeoutError: Gateway/server error after max retries.
            LLMTokenLimitError: Output truncated at max_tokens.
            LLMUnexpectedError: Unmapped provider error.
        """
