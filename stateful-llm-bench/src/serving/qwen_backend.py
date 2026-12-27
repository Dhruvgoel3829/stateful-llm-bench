"""Qwen via a local llama.cpp `llama-server`.

What differs between the two modes (and ONLY this):
  stateless : cache_prompt=false -> server throws away KV state, re-prefills the whole prompt
  stateful  : cache_prompt=true, pinned slot -> server keeps the KV-cache and only prefills
              the tokens after the longest common prefix with the previous request

In both modes the client sends the full ChatML-formatted history text; llama.cpp's cache
works by prefix-matching on the server side. The 'state' lives in the server's KV-cache.
"""
from __future__ import annotations
import time

import requests

from .base import MODES, TurnResult
from ..harness.metrics import PeakGPU, PeakRSS, find_server_pid

SYSTEM = "You are a concise assistant embedded in a robot. Answer briefly."


def chatml(history: list[tuple[str, str]], next_user: str) -> str:
    """Qwen uses ChatML. Prompt ends with the open assistant tag so the model generates."""
    parts = [f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"]
    for role, text in history:
        parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{next_user}<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


class QwenBackend:
    name = "qwen-llamacpp"

    def __init__(self, base_url: str = "http://127.0.0.1:8080", n_predict: int = 32,
                 server_pid: int | None = None, slot: int = 0, timeout: float = 600,
                 stateless_slot: int = -1):
        self.url = base_url.rstrip("/")
        self.n_predict = n_predict
        self.slot = slot
        self.stateless_slot = stateless_slot
        self.timeout = timeout
        self.pid = server_pid or find_server_pid("llama-server")
        self.sessions: dict[str, dict] = {}

    # -- helpers ---------------------------------------------------------------------
    def _post(self, path: str, payload: dict) -> dict:
        r = requests.post(f"{self.url}{path}", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def _count_tokens(self, text: str) -> int:
        # /tokenize is outside the timed region; used so context size doesn't depend on
        # llama-server version-specific response fields.
        return len(self._post("/tokenize", {"content": text})["tokens"])

    def _erase_slot(self, slot: int | None = None) -> None:
        try:  # best effort: give every stateful session a cold cache on turn 1
            requests.post(f"{self.url}/slots/{self.slot if slot is None else slot}?action=erase", timeout=30)
        except requests.RequestException:
            pass

    def _slot_action(self, action: str, slot: int | None, filename: str | None = None,
                     timeout: float = 120) -> dict:
        payload = {"filename": filename} if filename is not None else {}
        r = requests.post(
            f"{self.url}/slots/{self.slot if slot is None else slot}?action={action}",
            json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def save_slot(self, slot: int | None = None, filename: str = "slot.bin") -> dict:
        """Persist a slot's prompt/KV state under --slot-save-path for branching."""
        return self._slot_action("save", slot, filename)

    def restore_slot(self, slot: int | None = None, filename: str = "slot.bin") -> dict:
        """Restore a saved prompt/KV state into a slot (warm-start without re-prefill)."""
        return self._slot_action("restore", slot, filename)

    def health(self) -> bool:
        try:
            return requests.get(f"{self.url}/health", timeout=5).ok
        except requests.RequestException:
            return False

    # -- Backend interface -----------------------------------------------------------
    def start_session(self, session_id: str, mode: str) -> None:
        assert mode in MODES, mode
        self.sessions[session_id] = {"mode": mode, "history": []}
        self._erase_slot()

    def complete_prompt(self, prompt: str, stateful: bool, n_predict: int | None = None,
                        slot: int | None = None) -> TurnResult:
        """Run one explicit ChatML prompt on the stateless or stateful slot.

        Does not read or mutate any session history (used for live custom prompts/tests).
        ``slot`` overrides the default stateful/stateless slot pinning (e.g. custom chat slot 2).
        """
        if slot is not None:
            id_slot = slot
        else:
            id_slot = self.slot if stateful else self.stateless_slot
        payload = {
            "prompt": prompt, "n_predict": self.n_predict if n_predict is None else int(n_predict),
            "temperature": 0.0, "cache_prompt": stateful, "stream": False,
            "id_slot": id_slot,
        }
        with PeakRSS(self.pid) as mem, PeakGPU(self.pid) as gmem:
            t0 = time.perf_counter()
            data = self._post("/completion", payload)
            latency_ms = (time.perf_counter() - t0) * 1000
        tm = data.get("timings", {})
        if "prompt_n" in tm:                       # llama.cpp >= mid-2025 reports both fields
            prefill, cached = int(tm["prompt_n"]), int(tm.get("cache_n", 0))
            context_tokens = prefill + cached
        else:                                      # older builds: fall back to /tokenize
            context_tokens = self._count_tokens(prompt)
            evaluated = data.get("tokens_evaluated", context_tokens)
            cached = int(data.get("tokens_cached", 0)) if stateful else 0
            prefill = max(0, evaluated - cached) if stateful else evaluated
        return TurnResult(
            response_text=data.get("content", ""), latency_ms=latency_ms,
            prompt_ms=float(tm.get("prompt_ms", 0.0)), gen_ms=float(tm.get("predicted_ms", 0.0)),
            prefill_tokens=int(prefill), cached_tokens=int(cached), context_tokens=context_tokens,
            tokens_generated=int(tm.get("predicted_n", data.get("tokens_predicted", 0))),
            peak_memory_mb=mem.peak_mb, mode="stateful" if stateful else "stateless",
            backend=self.name, gpu_memory_mb=gmem.peak_mb,
        )

    def send_turn(self, session_id: str, user_text: str, scripted_reply: str) -> TurnResult:
        s = self.sessions[session_id]
        result = self.complete_prompt(chatml(s["history"], user_text), s["mode"] == "stateful")
        s["history"] += [("user", user_text), ("assistant", scripted_reply)]
        return result

    def close_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
