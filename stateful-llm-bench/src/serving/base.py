"""Backend interface so the harness does not depend on the serving implementation.

QwenBackend talks to a local llama.cpp server; MockBackend is a test double.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol

MODES = ("stateless", "stateful")


@dataclass
class TurnResult:
    response_text: str        # what the model actually generated (NOT fed back into history)
    latency_ms: float         # wall clock, request sent -> response fully received
    prompt_ms: float          # server-reported prompt-processing (prefill) time
    gen_ms: float             # server-reported generation time
    prefill_tokens: int       # tokens that had to be freshly processed this turn (timings.prompt_n)
    cached_tokens: int        # prompt tokens reused from KV-cache (timings.cache_n); MUST be 0 when stateless
    context_tokens: int       # total tokens in the prompt this turn
    tokens_generated: int
    peak_memory_mb: float     # peak RSS of the server process during the request
    mode: str
    backend: str
    gpu_memory_mb: float = 0.0   # peak VRAM during the request (0 if no NVIDIA GPU / NVML)


class Backend(Protocol):
    name: str

    def start_session(self, session_id: str, mode: str) -> None: ...

    def send_turn(self, session_id: str, user_text: str, scripted_reply: str) -> TurnResult:
        """Send one user turn. `scripted_reply` is the assistant text appended to history
        afterwards, so stateless and stateful runs see byte-identical prompts."""
        ...

    def close_session(self, session_id: str) -> None: ...
