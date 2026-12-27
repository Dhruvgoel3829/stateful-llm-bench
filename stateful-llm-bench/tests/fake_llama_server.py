"""Minimal fake of llama-server's documented API, for testing QwenBackend's HTTP/parsing logic.
Implements prefix-matching KV reuse per slot (cache_prompt) -- NOT a model."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

TOK = re.compile(r"<\|[^|]+\|>|\w+|[^\w\s]")


class State:
    slots: dict[int, list[str]] = {}
    saved: dict[str, list[str]] = {}


def tokenize(text):
    return TOK.findall(text)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self._send({"status": "ok"}) if self.path == "/health" else self._send({}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/tokenize":
            return self._send({"tokens": list(range(len(tokenize(body["content"]))))})
        if self.path.startswith("/slots/") and "action=erase" in self.path:
            sid = int(self.path.split("/")[2].split("?")[0])
            return self._send({"id_slot": sid, "n_erased": len(State.slots.pop(sid, []))})
        if self.path.startswith("/slots/") and "action=save" in self.path:
            sid = int(self.path.split("/")[2].split("?")[0])
            filename = body["filename"]
            toks = list(State.slots.get(sid, []))
            State.saved[filename] = toks
            return self._send({"id_slot": sid, "filename": filename, "n_saved": len(toks),
                               "n_written": len(toks) * 8, "timings": {"save_ms": 1.0}})
        if self.path.startswith("/slots/") and "action=restore" in self.path:
            sid = int(self.path.split("/")[2].split("?")[0])
            filename = body["filename"]
            if filename not in State.saved:
                return self._send({"error": "not found"}, 404)
            toks = list(State.saved[filename])
            State.slots[sid] = toks
            return self._send({"id_slot": sid, "filename": filename, "n_restored": len(toks),
                               "n_read": len(toks) * 8, "timings": {"restore_ms": 1.0}})
        if self.path == "/completion":
            toks = tokenize(body["prompt"])
            slot = body.get("id_slot", -1)
            cached = 0
            if body.get("cache_prompt", True) and slot >= 0:
                prev = State.slots.get(slot, [])
                while cached < min(len(prev), len(toks)) and prev[cached] == toks[cached]:
                    cached += 1
                cached = min(cached, len(toks) - 1)
            if slot >= 0:
                State.slots[slot] = toks
            pn = len(toks) - cached
            return self._send({"content": "ok", "timings": {
                "cache_n": cached, "prompt_n": pn, "prompt_ms": pn * 0.4,
                "predicted_n": body["n_predict"], "predicted_ms": body["n_predict"] * 5.0}})
        self._send({}, 404)


def start(port=18080):
    srv = HTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
