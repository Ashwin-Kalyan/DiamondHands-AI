"""
DiamondHands AI - Core financial advisor agent.
Uses Google Gemini (free tier) with automatic function calling.
Falls back through model tiers if a quota is exhausted.
"""

import time
import re
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from google import genai
from google.genai import types
from google.api_core.exceptions import ResourceExhausted, GoogleAPIError

from tools import TOOL_FUNCTIONS


# ─────────────────────────────────────────────────────────────────────────────
# System Prompt  (loaded from system_prompt.txt)
# ─────────────────────────────────────────────────────────────────────────────

_PROMPT_FILE = Path(__file__).parent / "system_prompt.txt"
SYSTEM_PROMPT = _PROMPT_FILE.read_text(encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Model fallback chain  (free-tier, best → lightest)
# ─────────────────────────────────────────────────────────────────────────────

MODEL_CHAIN = [
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash-8b",
]


def _parse_retry_delay(error_str: str) -> int:
    """Extract retryDelay seconds from a 429 error message, default 60."""
    match = re.search(r"retryDelay.*?(\d+)s", error_str)
    return int(match.group(1)) if match else 60


def _is_quota_exhausted(err: Exception) -> bool:
    """True if the error is a per-day / hard quota limit (not just per-minute)."""
    msg = str(err)
    return "PerDay" in msg or 'limit": 0' in msg or '"limit": 0' in msg


# ─────────────────────────────────────────────────────────────────────────────
# Instrumented Tool Wrappers
# ─────────────────────────────────────────────────────────────────────────────

def _make_instrumented_tools(
    on_tool_call: Optional[Callable] = None,
) -> list:
    """
    Wrap each tool so it fires on_tool_call(event, name, data) before/after.
    Returns a list of callables for Gemini's automatic function calling.
    """
    wrapped = []

    for name, func in TOOL_FUNCTIONS.items():
        def _wrap(f, n):
            def instrumented(**kwargs):
                if on_tool_call:
                    on_tool_call("start", n, kwargs)
                result = f(**kwargs)
                if on_tool_call:
                    on_tool_call("end", n, result)
                return result

            instrumented.__name__ = f.__name__
            instrumented.__doc__ = f.__doc__
            instrumented.__annotations__ = f.__annotations__
            return instrumented

        wrapped.append(_wrap(func, name))

    return wrapped


# ─────────────────────────────────────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────────────────────────────────────

class RateLimitError(Exception):
    """Raised when all models are quota-exhausted."""
    def __init__(self, message: str, retry_after: int = 0):
        super().__init__(message)
        self.retry_after = retry_after


class FinancialAdvisor:
    def __init__(self, api_key: str, model: Optional[str] = None):
        self.client = genai.Client(api_key=api_key)
        self._history: List[types.Content] = []
        self._tool_events: List[tuple] = []
        # Active model — start at the top of the chain or user-specified
        self.active_model: str = model or MODEL_CHAIN[0]
        self._exhausted_models: List[str] = []

    @property
    def model_display(self) -> str:
        return self.active_model

    def _on_tool_event(self, event: str, name: str, data) -> None:
        self._tool_events.append((event, name, data))

    def _get_config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=_make_instrumented_tools(on_tool_call=self._on_tool_event),
            temperature=0.7,
            top_p=0.95,
            max_output_tokens=8192,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=False,
                maximum_remote_calls=10,
            ),
        )

    def _next_model(self) -> Optional[str]:
        """Return the next un-exhausted model in the chain, or None."""
        for m in MODEL_CHAIN:
            if m not in self._exhausted_models:
                return m
        return None

    def chat(self, user_message: str) -> Tuple[str, list]:
        """
        Send a message; returns (response_text, tool_events).

        Handles 429s with two strategies:
        - Per-minute rate limit: waits the suggested delay and retries same model.
        - Daily/hard quota exhausted: marks model as exhausted and tries next
          in MODEL_CHAIN.
        Raises RateLimitError only when every model is exhausted.
        """
        self._tool_events = []

        self._history.append(
            types.Content(
                role="user",
                parts=[types.Part(text=user_message)],
            )
        )

        response_text = self._call_with_fallback()

        self._history.append(
            types.Content(
                role="model",
                parts=[types.Part(text=response_text)],
            )
        )

        return response_text, list(self._tool_events)

    def _call_with_fallback(self) -> str:
        """
        Try self.active_model first. On 429:
        - If it's a per-minute limit, wait and retry (up to 2 times).
        - If it's a daily limit, mark model as exhausted and try next.
        """
        models_to_try = [self.active_model] + [
            m for m in MODEL_CHAIN
            if m != self.active_model and m not in self._exhausted_models
        ]

        for model in models_to_try:
            result = self._call_model_with_retry(model)
            if result is not None:
                self.active_model = model
                return result
            # Model is daily-exhausted; mark it and continue
            if model not in self._exhausted_models:
                self._exhausted_models.append(model)

        raise RateLimitError(
            "All Gemini free-tier models are quota-exhausted for today. "
            "Try again tomorrow or add billing to your Google AI project.",
            retry_after=0,
        )

    def _call_model_with_retry(self, model: str) -> Optional[str]:
        """
        Call a specific model. Returns response text on success.
        Returns None if the daily quota is exhausted (caller should skip model).
        Retries up to 2× on per-minute rate limits.
        Raises other API errors directly.
        """
        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=self._history,
                    config=self._get_config(),
                )
                return response.text or ""

            except (ResourceExhausted, GoogleAPIError) as err:
                err_str = str(err)
                if "429" not in err_str and not isinstance(err, ResourceExhausted):
                    raise

                if _is_quota_exhausted(err):
                    # Hard daily limit — caller should try next model
                    return None

                # Per-minute rate limit — wait and retry
                delay = _parse_retry_delay(err_str)
                if attempt < max_retries:
                    # Signal that we're waiting (the caller's UI will see this)
                    self._tool_events.append(
                        ("rate_limit_wait", model, delay)
                    )
                    time.sleep(delay + 2)
                else:
                    # Retries exhausted — treat as daily-exhausted for this session
                    return None

            except Exception:
                raise

        return None

    def reset_conversation(self) -> None:
        """Clear all conversation history."""
        self._history = []
        self._tool_events = []

    def get_history_length(self) -> int:
        """Number of messages in conversation history."""
        return len(self._history)
