class LLMError(Exception):
    """Base class for all LLM provider errors."""


class LLMRateLimitError(LLMError):
    """Rate limit exceeded after all retries."""


class LLMBadRequestError(LLMError):
    """Request rejected by the provider (malformed or invalid)."""


class LLMContentFilterError(LLMError):
    """Input or output triggered a content filter."""


class LLMUnavailableError(LLMError):
    """Provider unreachable or connection failed."""


class LLMServerTimeoutError(LLMError):
    """Gateway/5xx error that survived all retries.

    Rows that hit this error are left PENDING so the next run retries them,
    rather than being marked as terminal failures.
    """


class LLMTokenLimitError(LLMError):
    """Response was truncated at the max_tokens limit."""


class LLMUnexpectedError(LLMError):
    """Unmapped provider error."""


class ClassifierError(Exception):
    """Base class for all classifier errors."""


class ClassifierInferenceError(ClassifierError):
    """Inference failed (tokenization, forward pass, etc.)."""
