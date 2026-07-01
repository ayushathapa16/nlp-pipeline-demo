import asyncio
import logging
import random

from aiolimiter import AsyncLimiter
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    OpenAIError,
    RateLimitError,
)

from src.config.llm import OpenAIConfig
from src.domain.error import (
    LLMBadRequestError,
    LLMContentFilterError,
    LLMRateLimitError,
    LLMServerTimeoutError,
    LLMTokenLimitError,
    LLMUnavailableError,
    LLMUnexpectedError,
)
from src.domain.ports.llm_client import LLMClient

logger = logging.getLogger(__name__)


class OpenAIClient(LLMClient):
    """Async OpenAI chat-completion client with rate limiting and retry logic.

    Uses an asyncio Semaphore to cap concurrent in-flight requests and an
    AsyncLimiter (token bucket) to respect API rate limits. Transient errors
    (rate limit, timeout, server error) are retried with exponential backoff
    and per-attempt jitter to spread retries across concurrent callers.
    """

    def __init__(self, config: OpenAIConfig):
        self.config = config
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            max_retries=0,
        )
        self._semaphore = asyncio.Semaphore(config.max_concurrency)
        self._rate_limiter = AsyncLimiter(
            max_rate=config.max_requests,
            time_period=config.rate_limit_period,
        )

    def _fmt_error(self, e: Exception, model: str, attempt: int) -> str:
        return (
            f"type={type(e).__name__} "
            f"status={getattr(e, 'status_code', None)} "
            f"code={getattr(e, 'code', None)} "
            f"model={model} attempt={attempt} msg={e}"
        )

    async def make_api_call(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
    ) -> str:
        async with self._rate_limiter:
            for attempt in range(self.config.max_retries):
                try:
                    async with self._semaphore:
                        response = await self._client.chat.completions.create(
                            model=model,
                            temperature=0,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            response_format={"type": "json_object"},
                            max_tokens=max_tokens,
                        )

                    finish_reason = response.choices[0].finish_reason
                    if finish_reason == "length":
                        raise LLMTokenLimitError(
                            f"finish_reason=length model={model}"
                        )
                    if finish_reason == "content_filter":
                        raise LLMContentFilterError(
                            f"finish_reason=content_filter model={model}"
                        )

                    content = response.choices[0].message.content
                    if content is None:
                        raise LLMUnexpectedError(f"null content model={model}")
                    return content

                except RateLimitError as e:
                    if attempt < self.config.max_retries - 1:
                        # Exponential backoff capped at 30s + per-attempt jitter
                        # so concurrent callers don't all retry at the same time.
                        wait = min(2**attempt, 30) + random.uniform(0, 1)
                        logger.warning(
                            "429 rate-limit (attempt %s/%s) — retrying in %.1fs | %s",
                            attempt + 1,
                            self.config.max_retries,
                            wait,
                            self._fmt_error(e, model, attempt),
                        )
                        await asyncio.sleep(wait)
                    else:
                        raise LLMRateLimitError(
                            "Rate limit exceeded after max retries"
                        ) from e

                except BadRequestError as e:
                    body = str(getattr(e, "body", "") or "")
                    is_content_filter = (
                        e.code == "content_filter"
                        or "ResponsibleAIPolicyViolation" in body
                    )
                    if is_content_filter:
                        raise LLMContentFilterError(
                            "Content filter triggered"
                        ) from e
                    raise LLMBadRequestError("Bad request") from e

                except APITimeoutError as e:
                    # Subclass of APIConnectionError — must be caught first.
                    if attempt < self.config.max_retries - 1:
                        wait = min(2**attempt, 30) + random.uniform(0, 1)
                        logger.warning(
                            "Timeout (attempt %s/%s) — retrying in %.1fs | %s",
                            attempt + 1,
                            self.config.max_retries,
                            wait,
                            self._fmt_error(e, model, attempt),
                        )
                        await asyncio.sleep(wait)
                    else:
                        raise LLMUnavailableError(
                            "Request timed out after max retries"
                        ) from e

                except APIConnectionError as e:
                    raise LLMUnavailableError("Provider unreachable") from e

                except InternalServerError as e:
                    if attempt < self.config.max_retries - 1:
                        wait = min(2**attempt, 30) + random.uniform(0, 1)
                        logger.warning(
                            "5xx error (attempt %s/%s) — retrying in %.1fs | %s",
                            attempt + 1,
                            self.config.max_retries,
                            wait,
                            self._fmt_error(e, model, attempt),
                        )
                        await asyncio.sleep(wait)
                    else:
                        raise LLMServerTimeoutError(
                            f"Server error after {self.config.max_retries} attempts"
                        ) from e

                except OpenAIError as e:
                    raise LLMUnexpectedError(
                        f"Unmapped error: {type(e).__name__}"
                    ) from e
