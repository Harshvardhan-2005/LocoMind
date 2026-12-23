"""LLM client factories and automatic local-to-Gemini fallback wrapper."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import ollama
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from pydantic import SecretStr

from locomind.config import Settings

logger = logging.getLogger(__name__)


class ChatModelLike(Protocol):
    """Minimal synchronous chat model interface."""

    def invoke(self, input: list[BaseMessage], **kwargs: Any) -> AIMessage: ...


@dataclass(frozen=True)
class LLMCallResult:
    """Result of a FallbackLLM call including which backend answered."""

    message: AIMessage
    backend: str
    fallback_reason: str | None = None
    elapsed_seconds: float = 0.0


def create_local_llm(settings: Settings) -> ChatOllama:
    """Build the local ChatOllama client."""
    return ChatOllama(
        model=settings.local_model,
        base_url=settings.ollama_base_url,
        sync_client_kwargs={"timeout": settings.llm_timeout_seconds},
    )


def create_cloud_llm(settings: Settings) -> ChatGoogleGenerativeAI | None:
    """Build the Gemini fallback client when GOOGLE_API_KEY is configured."""
    if not settings.google_api_key:
        return None
    return ChatGoogleGenerativeAI(
        model=settings.cloud_model,
        api_key=SecretStr(settings.google_api_key),
        request_timeout=settings.llm_timeout_seconds,
    )


def _invoke_with_timeout(
    model: ChatModelLike,
    messages: list[BaseMessage],
    timeout_seconds: float,
) -> AIMessage:
    """Invoke a chat model with a strict wall-clock timeout."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(model.invoke, messages)
        try:
            reply = future.result(timeout=timeout_seconds)
        except FuturesTimeoutError as exc:
            raise TimeoutError(
                f"Local LLM timed out after {timeout_seconds:.1f}s"
            ) from exc

    if not isinstance(reply, AIMessage):
        raise TypeError(f"Expected AIMessage, got {type(reply).__name__}")
    return reply


class FallbackLLM:
    """Try the local model first; fall back to Gemini on error, timeout, or bad tool calls."""

    def __init__(
        self,
        *,
        local_llm: ChatModelLike,
        cloud_llm: ChatModelLike | None = None,
        local_name: str = "local",
        cloud_name: str = "cloud",
        timeout_seconds: float = 60.0,
        local_max_retries: int = 2,
    ) -> None:
        self._local = local_llm
        self._cloud = cloud_llm
        self.local_name = local_name
        self.cloud_name = cloud_name
        self.timeout_seconds = timeout_seconds
        self.local_max_retries = local_max_retries
        self.last_result: LLMCallResult | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        tools: Sequence[BaseTool] | None = None,
    ) -> FallbackLLM:
        """Build a FallbackLLM from Settings, optionally binding tools to both clients."""
        local_base = create_local_llm(settings)
        cloud_base = create_cloud_llm(settings)

        local_model: ChatModelLike = (
            local_base.bind_tools(list(tools)) if tools else local_base
        )
        cloud_model: ChatModelLike | None = None
        if cloud_base is not None:
            cloud_model = cloud_base.bind_tools(list(tools)) if tools else cloud_base

        return cls(
            local_llm=local_model,
            cloud_llm=cloud_model,
            local_name=f"local:{settings.local_model}",
            cloud_name=f"cloud:{settings.cloud_model}",
            timeout_seconds=settings.llm_timeout_seconds,
            local_max_retries=settings.local_max_retries,
        )

    def invoke_with_meta(self, messages: list[BaseMessage]) -> LLMCallResult:
        """Run local model with retries, falling back to Gemini if needed."""
        start = time.perf_counter()
        reason: str | None = None

        for attempt in range(self.local_max_retries + 1):
            try:
                reply = _invoke_with_timeout(
                    self._local,
                    messages,
                    self.timeout_seconds,
                )
            except (
                httpx.HTTPError,
                ollama.RequestError,
                ollama.ResponseError,
                OSError,
                TimeoutError,
                TypeError,
                ValueError,
                RuntimeError,
            ) as exc:
                reason = f"{type(exc).__name__}: {exc}"
                logger.warning("Local LLM failed on attempt %d (%s)", attempt + 1, reason)
                break

            if reply.invalid_tool_calls and not reply.tool_calls:
                reason = f"invalid_tool_calls after {attempt + 1} attempt(s)"
                logger.warning("Local LLM emitted invalid_tool_calls (attempt %d)", attempt + 1)
                continue

            elapsed = time.perf_counter() - start
            result = LLMCallResult(
                message=reply,
                backend=self.local_name,
                elapsed_seconds=elapsed,
            )
            self.last_result = result
            logger.info("Answered by %s in %.2fs", self.local_name, elapsed)
            return result

        if self._cloud is None:
            raise RuntimeError(
                f"Local LLM failed ({reason}) and no cloud fallback (GOOGLE_API_KEY) is configured."
            )

        logger.warning("Falling back to %s (reason: %s)", self.cloud_name, reason)
        cloud_reply = self._cloud.invoke(messages)
        if not isinstance(cloud_reply, AIMessage):
            raise TypeError(f"Expected AIMessage from cloud, got {type(cloud_reply).__name__}")

        elapsed = time.perf_counter() - start
        result = LLMCallResult(
            message=cloud_reply,
            backend=self.cloud_name,
            fallback_reason=reason,
            elapsed_seconds=elapsed,
        )
        self.last_result = result
        logger.info("Answered by %s in %.2fs", self.cloud_name, elapsed)
        return result

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        """LangChain-compatible invoke() returning only the AIMessage."""
        return self.invoke_with_meta(messages).message


def extract_text(content: str | list[Any] | None) -> str:
    """Normalize string or multimodal content-block lists into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(p for p in parts if p).strip()
