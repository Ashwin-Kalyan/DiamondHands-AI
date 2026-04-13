"""
DiamondHands AI — Groq-powered financial advisor.

Uses Llama 3.3 70B (and fallbacks) via Groq's free API.
Handles tool calling manually with a standard agentic loop.
Falls back through the model chain on per-minute rate limits;
raises RateLimitError only when daily quota is fully exhausted.
"""

import json
import time
import re
from pathlib import Path
from typing import List, Optional, Tuple

import groq
from groq import Groq

from tools import TOOL_FUNCTIONS, TOOL_DECLARATIONS


# ─────────────────────────────────────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────────────────────────────────────

_PROMPT_FILE = Path(__file__).parent / "system_prompt.txt"
SYSTEM_PROMPT = _PROMPT_FILE.read_text(encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Model chain  (free tier, best → lightest)
# ─────────────────────────────────────────────────────────────────────────────

MODEL_CHAIN = [
    "llama-3.3-70b-versatile",   # best reasoning, 128k ctx, tool support
    "llama-3.1-70b-versatile",   # solid fallback, 128k ctx
    "mixtral-8x7b-32768",        # fast, 32k ctx, good tool support
    "llama-3.1-8b-instant",      # lightweight last resort, 128k ctx
]


# ─────────────────────────────────────────────────────────────────────────────
# Error helpers
# ─────────────────────────────────────────────────────────────────────────────

class RateLimitError(Exception):
    """All models in the chain are daily-quota exhausted."""


def _parse_retry_after(err: groq.RateLimitError) -> int:
    """Extract retry-after seconds from the error (header or message body)."""
    # Try the response header first
    try:
        header = err.response.headers.get("retry-after")
        if header:
            return int(float(header))
    except Exception:
        pass
    # Fall back to parsing the error message string
    match = re.search(r"(?:retry[_ ]after|Please retry in)\D*(\d+)", str(err))
    if match:
        return int(match.group(1))
    return 60  # safe default


def _is_daily_exhausted(err: groq.RateLimitError) -> bool:
    """
    True if this is a hard daily quota limit rather than a per-minute spike.
    Groq's daily-limit messages contain 'per day' or 'day' quota language.
    """
    msg = str(err).lower()
    return "per day" in msg or "daily" in msg or "tokens per day" in msg


# ─────────────────────────────────────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────────────────────────────────────

class FinancialAdvisor:
    def __init__(self, api_key: str, model: Optional[str] = None):
        self.client = Groq(api_key=api_key)
        self.active_model: str = model or MODEL_CHAIN[0]
        self._exhausted: List[str] = []
        # Conversation history (user / assistant / tool messages only).
        # System message is always prepended separately.
        self._history: List[dict] = []

    @property
    def model_display(self) -> str:
        return self.active_model

    def chat(self, user_message: str) -> Tuple[str, list]:
        """
        Send a message and return (response_text, tool_events).
        tool_events: list of ("start"|"end"|"rate_limit_wait", name, data) tuples.
        Raises RateLimitError if all models are daily-exhausted.
        """
        self._history.append({"role": "user", "content": user_message})

        tool_events: List[tuple] = []
        response_text = self._call_with_fallback(tool_events)

        self._history.append(
            {"role": "assistant", "content": response_text}
        )
        return response_text, tool_events

    # ── internal ─────────────────────────────────────────────────────────────

    def _messages(self) -> List[dict]:
        """Build the full message list: system + conversation history."""
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self._history,
        ]

    def _call_with_fallback(self, tool_events: list) -> str:
        """
        Try self.active_model first, then work down MODEL_CHAIN.
        Returns final response text.
        """
        models_to_try = [self.active_model] + [
            m for m in MODEL_CHAIN
            if m != self.active_model and m not in self._exhausted
        ]

        for model in models_to_try:
            result = self._run_agentic_loop(model, tool_events)
            if result is not None:
                self.active_model = model
                return result
            # Daily limit hit — mark and try next
            if model not in self._exhausted:
                self._exhausted.append(model)

        raise RateLimitError(
            "All Groq free-tier models are daily-quota exhausted. "
            "Try again tomorrow, or create a new Groq project at "
            "https://console.groq.com/keys"
        )

    def _run_agentic_loop(
        self,
        model: str,
        tool_events: list,
    ) -> Optional[str]:
        """
        Run the full tool-call loop for one model.
        Returns response text on success, None if daily quota is exhausted.
        Retries on per-minute rate limits (up to 2 times).
        """
        # Work on a local copy of history so partial tool-call turns
        # don't corrupt self._history if we need to fall back to a
        # different model mid-conversation.
        local_history = list(self._history)
        max_tool_rounds = 8

        for _round in range(max_tool_rounds):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *local_history,
            ]

            response = self._api_call_with_retry(
                model, messages, tool_events
            )
            if response is None:
                return None  # daily exhausted

            choice = response.choices[0]
            msg = choice.message

            # ── no tool calls → final answer ──────────────────────────────
            if not msg.tool_calls:
                return msg.content or ""

            # ── execute all tool calls (may be parallel) ──────────────────
            assistant_entry = {
                "role": "assistant",
                "content": msg.content,  # may be None
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
            local_history.append(assistant_entry)

            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}

                tool_events.append(("start", name, args))

                func = TOOL_FUNCTIONS.get(name)
                if func:
                    try:
                        result = func(**args)
                    except Exception as e:
                        result = {"error": str(e)}
                else:
                    result = {"error": f"Unknown tool: {name}"}

                tool_events.append(("end", name, result))

                local_history.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, default=str),
                })

        # Exceeded max tool rounds — ask for a plain-text answer
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *local_history,
            {
                "role": "user",
                "content": (
                    "Please summarise your findings in plain text now, "
                    "without calling any more tools."
                ),
            },
        ]
        response = self._api_call_with_retry(model, messages, tool_events)
        if response is None:
            return None
        return response.choices[0].message.content or ""

    def _api_call_with_retry(
        self,
        model: str,
        messages: List[dict],
        tool_events: list,
        max_retries: int = 2,
    ):
        """
        Wrap a single Groq API call with per-minute-rate-limit retry.
        Returns the response object, or None if daily quota is exhausted.
        Raises other errors directly.
        """
        for attempt in range(max_retries + 1):
            try:
                return self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=TOOL_DECLARATIONS,
                    tool_choice="auto",
                    temperature=0.7,
                    max_tokens=8192,
                )

            except groq.RateLimitError as err:
                if _is_daily_exhausted(err):
                    return None  # caller should try next model

                # Per-minute limit — wait and retry
                delay = _parse_retry_after(err)
                if attempt < max_retries:
                    tool_events.append(("rate_limit_wait", model, delay))
                    time.sleep(delay + 2)
                else:
                    # Retries exhausted; treat as daily for this session
                    return None

            except groq.APIError as err:
                # Bubble up auth errors, server errors, etc.
                raise

        return None

    def reset_conversation(self) -> None:
        """Clear conversation history."""
        self._history = []

    def get_history_length(self) -> int:
        return len(self._history)
