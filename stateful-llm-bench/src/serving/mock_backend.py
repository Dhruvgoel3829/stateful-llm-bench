"""SIMULATED backend. Exists ONLY to test the harness/plots without a model.
Numbers it produces are made up from a simple cost model and must never be reported
as results. Every row it emits carries backend='mock' and plots are watermarked."""
from __future__ import annotations
import random

from .base import MODES, TurnResult


class MockBackend:
    name = "mock"
    PREFILL_TOK_PER_S = 1800.0
    GEN_TOK_PER_S = 35.0

    def __init__(self, n_predict: int = 32, seed: int = 0):
        self.n_predict = n_predict
        self.rng = random.Random(seed)
        self.sessions: dict[str, dict] = {}

    def start_session(self, session_id: str, mode: str) -> None:
        assert mode in MODES
        self.sessions[session_id] = {"mode": mode, "cached": 0, "ctx": 20, "history_tok": 20}

    def send_turn(self, session_id: str, user_text: str, scripted_reply: str) -> TurnResult:
        s = self.sessions[session_id]
        new_tok = int((len(user_text.split()) + len(scripted_reply.split())) / 0.75)
        user_tok = int(len(user_text.split()) / 0.75)
        context = s["history_tok"] + user_tok
        prefill = context - s["cached"] if s["mode"] == "stateful" else context
        noise = lambda: self.rng.uniform(0.93, 1.07)
        prompt_ms = prefill / self.PREFILL_TOK_PER_S * 1000 * noise()
        gen_ms = self.n_predict / self.GEN_TOK_PER_S * 1000 * noise()
        mem = 1500 + 0.11 * context * noise()
        s["history_tok"] += new_tok
        if s["mode"] == "stateful":
            s["cached"] = context
        return TurnResult("", prompt_ms + gen_ms + 2.0, prompt_ms, gen_ms, prefill, context - prefill, context,
                          self.n_predict, mem, s["mode"], self.name)

    def close_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
