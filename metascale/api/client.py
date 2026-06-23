"""Unified async API client for NVIDIA NIM, DeepSeek, and Google AI Studio.

Uses the OpenAI SDK (AsyncOpenAI) pointed at provider-specific base URLs,
matching the proven approach from the mirror project.
"""

import asyncio
import hashlib
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog
from openai import AsyncOpenAI

logger = structlog.get_logger()


@dataclass
class APIConfig:
    """Configuration for a model API endpoint."""
    model: str
    base_url: str
    api_key: str
    max_tokens: int = 1024
    temperature: float = 0.0
    concurrency: int = 32
    rpm_limit: int = 40
    timeout: int = 120
    max_retries: int = 3


@dataclass
class APIResponse:
    """Structured response from an API call."""
    model: str
    prompt: str
    response_text: str
    latency_ms: float
    timestamp: str
    metadata: dict = field(default_factory=dict)
    success: bool = True
    error: str | None = None


class RateLimiter:
    """Token bucket rate limiter."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self.interval = 60.0 / rpm
        self._last_call = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            wait = self._last_call + self.interval - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()


class MetascaleClient:
    """Unified async client for LLM evaluation using the OpenAI SDK."""

    def __init__(self, config: APIConfig):
        self.config = config
        self.limiter = RateLimiter(config.rpm_limit)
        self._client: AsyncOpenAI | None = None
        self._semaphore = asyncio.Semaphore(config.concurrency)

    async def __aenter__(self):
        self._client = AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout,
        )
        return self

    async def __aexit__(self, *args):
        if self._client:
            await self._client.close()

    async def call(self, prompt: str, system: str | None = None) -> APIResponse:
        """Make a single API call with rate limiting and retries."""
        assert self._client is not None, "Use async context manager"

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        await self.limiter.acquire()  # rate-limit new requests only; retries use backoff
        for attempt in range(self.config.max_retries + 1):
            async with self._semaphore:
                t0 = time.monotonic()
                try:
                    response = await self._client.chat.completions.create(
                        model=self.config.model,
                        messages=messages,
                        max_tokens=self.config.max_tokens,
                        temperature=self.config.temperature,
                    )
                    latency_ms = (time.monotonic() - t0) * 1000
                    text = response.choices[0].message.content or ""
                    return APIResponse(
                        model=self.config.model,
                        prompt=prompt,
                        response_text=text,
                        latency_ms=latency_ms,
                        timestamp=time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        ),
                        metadata={
                            "usage": {
                                "prompt_tokens": response.usage.prompt_tokens,
                                "completion_tokens": response.usage.completion_tokens,
                                "total_tokens": response.usage.total_tokens,
                            } if response.usage else {},
                            "model_returned": response.model or "",
                        },
                    )

                except Exception as e:
                    latency_ms = (time.monotonic() - t0) * 1000
                    error_str = str(e)

                    # Retryable errors
                    retryable = any(k in error_str for k in
                                    ["429", "500", "502", "503",
                                     "timeout", "Timeout", "timed out",
                                     "Connection", "connection"])
                    if retryable and attempt < self.config.max_retries:
                        backoff = (2 ** attempt) + random.uniform(0, 1)
                        logger.warning(
                            "retryable_error",
                            error=error_str[:200],
                            attempt=attempt,
                            backoff=round(backoff, 1),
                            model=self.config.model,
                        )
                        await asyncio.sleep(backoff)
                        continue

                    return APIResponse(
                        model=self.config.model,
                        prompt=prompt,
                        response_text="",
                        latency_ms=latency_ms,
                        timestamp=time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        ),
                        success=False,
                        error=error_str[:500],
                    )

        return APIResponse(
            model=self.config.model,
            prompt=prompt,
            response_text="",
            latency_ms=0,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            success=False,
            error="max retries exhausted",
        )

    async def fingerprint(self, questions: list[str]) -> str:
        """Compute SHA-256 fingerprint from responses to a fixed question set."""
        responses = []
        for q in questions:
            resp = await self.call(q)
            responses.append(resp.response_text)
        combined = "\n".join(responses)
        return hashlib.sha256(combined.encode()).hexdigest()
