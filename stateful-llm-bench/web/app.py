"""Demo server for stateful-llm-bench.

Serves a self-contained dashboard at http://127.0.0.1:8000 using the recorded benchmark
data in results/ and the coherent conversation dataset in data/conversations/.

The dashboard also has a Live GPU mode: on first use it starts llama-server (Vulkan,
three slots, full GPU offload) on the laptop GPU and runs actual Qwen2.5-1.5B inference
for stateless, dataset-stateful, and custom-chat stateful slots, returning real timings
and generated text.
"""
from __future__ import annotations
import argparse
import atexit
import csv
import difflib
import json
import mimetypes
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATIC = Path(__file__).resolve().parent / "static"
DATA = ROOT / "data" / "conversations" / "conversations.jsonl"
RUNS = ROOT / "results" / "runs"
SUMMARY = ROOT / "results" / "summary_paired.csv"
FIGURES = ROOT / "results" / "figures"
MODEL_FILE = ROOT / "models" / "qwen" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
LIVE_PORT = 8081
LIVE_URL = f"http://127.0.0.1:{LIVE_PORT}"
LIVE_LOG = Path("/tmp/stateful-llm-bench-live-llama.log")
SLOT_SAVE_DIR = Path(tempfile.gettempdir()) / "stateful-llm-bench-slots"


def compare_answers(a: str, b: str) -> dict:
    """Compare two generated answers: similarity scores plus a word-level diff."""
    a, b = a or "", b or ""
    words_a = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", a.lower())
    words_b = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", b.lower())
    word_sim = difflib.SequenceMatcher(None, words_a, words_b).ratio() if (words_a or words_b) else 1.0
    char_sim = difflib.SequenceMatcher(None, a, b).ratio() if (a or b) else 1.0
    set_a, set_b = set(words_a), set(words_b)
    union = set_a | set_b
    jaccard = (len(set_a & set_b) / len(union)) if union else 1.0

    # Diff on whitespace-preserving word chunks so the UI can highlight changed words.
    wa = re.findall(r"\S+\s*", a)
    wb = re.findall(r"\S+\s*", b)
    diff = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wa, wb).get_opcodes():
        if tag == "equal":
            diff.append({"type": "equal", "text": "".join(wa[i1:i2])})
        elif tag == "replace":
            diff.append({"type": "replace", "stateless": "".join(wa[i1:i2]),
                         "stateful": "".join(wb[j1:j2])})
        elif tag == "delete":
            diff.append({"type": "delete", "stateless": "".join(wa[i1:i2])})
        elif tag == "insert":
            diff.append({"type": "insert", "stateful": "".join(wb[j1:j2])})

    return {
        "identical": a == b,
        "same_ignoring_case_whitespace": " ".join(a.lower().split()) == " ".join(b.lower().split()),
        "similarity_pct": round(word_sim * 100, 1),
        "char_similarity_pct": round(char_sim * 100, 1),
        "token_jaccard_pct": round(jaccard * 100, 1),
        "stateless_tokens": len(words_a),
        "stateful_tokens": len(words_b),
        "common_tokens": len(set_a & set_b),
        "diff": diff,
    }


def _read_dataset() -> list[dict]:
    if not DATA.exists():
        return []
    with DATA.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_run() -> list[dict]:
    files = sorted(RUNS.glob("qwen-llamacpp_*.csv")) or sorted(RUNS.glob("*.csv"))
    if not files:
        return []
    with files[-1].open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("rep", "seq", "conversation_id", "target_length", "turn_number",
                  "context_tokens", "prefill_tokens", "cached_tokens", "tokens_generated"):
            r[k] = int(float(r[k]))
        for k in ("latency_ms", "prompt_ms", "gen_ms", "peak_memory_mb", "gpu_memory_mb"):
            r[k] = float(r[k])
    return rows


def _read_summary() -> list[dict]:
    if not SUMMARY.exists():
        return []
    with SUMMARY.open(newline="") as f:
        rows = []
        for r in csv.DictReader(f):
            for k, v in list(r.items()):
                if k in ("hw",):
                    continue
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
            rows.append(r)
    return rows


DATASET = _read_dataset()
RUN = _read_run()
SUMMARY_ROWS = _read_summary()
BY_ID = {c["conversation_id"]: c for c in DATASET}
RECORDED_IDS = {r["conversation_id"] for r in RUN}
RECORDED_DATASET = [c for c in DATASET if c["conversation_id"] in RECORDED_IDS]


def _paired_summary() -> dict:
    if not RUN:
        return {}
    groups: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in RUN:
        key = (r["rep"], r["conversation_id"], r["turn_number"])
        groups[key][r["mode"]] = r
    paired = [v for v in groups.values() if "stateless" in v and "stateful" in v]
    sl = [p["stateless"] for p in paired]
    sf = [p["stateful"] for p in paired]

    def mean(rows, col):
        return statistics.fmean(r[col] for r in rows)

    by_len: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    sessions: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    sess_meta: dict[tuple, int] = {}
    for p in paired:
        for mode in ("stateless", "stateful"):
            r = p[mode]
            k = (r["rep"], r["conversation_id"])
            sessions[k][mode].append(r["latency_ms"])
            sess_meta[k] = r["target_length"]
    for (rep, cid), modes in sessions.items():
        if "stateless" in modes and "stateful" in modes and sess_meta[(rep, cid)]:
            L = sess_meta[(rep, cid)]
            for mode in ("stateless", "stateful"):
                by_len[L][mode].append(sum(modes[mode]) / 1000.0)

    length_stats = []
    for L in sorted(by_len):
        s = by_len[L]["stateless"]
        t = by_len[L]["stateful"]
        m_s, m_t = statistics.fmean(s), statistics.fmean(t)
        length_stats.append({"length": L, "n": len(s), "stateless_s": round(m_s, 3),
                             "stateful_s": round(m_t, 3), "speedup": round(m_s / m_t, 2) if m_t else None,
                             "saved_s": round(m_s - m_t, 3)})

    top = SUMMARY_ROWS[-1] if SUMMARY_ROWS else {}
    run_ids = {r["run_id"] for r in RUN}
    hw = Counter(r.get("hw", "unspecified") for r in RUN).most_common(1)[0][0]
    return {
        "paired_turns": len(paired),
        "raw_rows": len(RUN),
        "run_id": sorted(run_ids)[-1],
        "backend": "qwen-llamacpp",
        "hw": hw,
        "mean_latency_stateless_ms": round(mean(sl, "latency_ms"), 1),
        "mean_latency_stateful_ms": round(mean(sf, "latency_ms"), 1),
        "mean_prefill_stateless": round(mean(sl, "prefill_tokens"), 1),
        "mean_prefill_stateful": round(mean(sf, "prefill_tokens"), 1),
        "prefill_reduction_pct": round(100 * (1 - mean(sf, "prefill_tokens") / mean(sl, "prefill_tokens")), 1),
        "mean_context_tokens": round(mean(sl, "context_tokens"), 1),
        "stateless_cached_tokens": int(sum(r["cached_tokens"] for r in sl)),
        "top_bin": {
            "context_tokens": top.get("ctx_bin"),
            "ratio": top.get("ratio"),
            "ratio_lo": top.get("ratio_lo"),
            "ratio_hi": top.get("ratio_hi"),
            "latency_stateless_ms": top.get("lat_stateless"),
            "latency_stateful_ms": top.get("lat_stateful"),
            "prefill_stateless": top.get("prefill_stateless"),
            "prefill_stateful": top.get("prefill_stateful"),
            "n_conversations": top.get("n_conv"),
        },
        "by_length": length_stats,
        "summary_bins": SUMMARY_ROWS,
        "dataset": {
            "conversations": len(DATASET),
            "turns": sum(len(c["turns"]) for c in DATASET),
            "lengths": dict(sorted(Counter(c["target_length"] for c in DATASET).items())),
            "topics": dict(Counter(c["topic"] for c in DATASET).most_common()),
            "recorded_conversations": len(RECORDED_DATASET),
            "recorded_turns": sum(len(c["turns"]) for c in RECORDED_DATASET),
        },
    }


OVERVIEW = _paired_summary()


def _conversation_payload(cid: int) -> dict | None:
    convo = BY_ID.get(cid)
    if not convo:
        return None
    rows = [r for r in RUN if r["conversation_id"] == cid and r["rep"] == 1]
    by_turn: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_turn[r["turn_number"]][r["mode"]] = r
    cum = {"stateless": 0.0, "stateful": 0.0}
    turns = []
    for idx, turn in enumerate(convo["turns"], start=1):
        measured = by_turn.get(idx, {})
        entry = {"turn_number": idx, "user": turn["user"], "assistant": turn["assistant"],
                 "user_tokens_target": turn.get("user_tokens_target"),
                 "assistant_tokens_target": turn.get("assistant_tokens_target")}
        for mode in ("stateless", "stateful"):
            r = measured.get(mode)
            if r:
                cum[mode] += r["latency_ms"]
                entry[mode] = {
                    "context_tokens": r["context_tokens"],
                    "prefill_tokens": r["prefill_tokens"],
                    "cached_tokens": r["cached_tokens"],
                    "latency_ms": round(r["latency_ms"], 1),
                    "prompt_ms": round(r["prompt_ms"], 1),
                    "gen_ms": round(r["gen_ms"], 1),
                    "gpu_memory_mb": round(r["gpu_memory_mb"], 1),
                    "cumulative_s": round(cum[mode] / 1000.0, 3),
                }
        turns.append(entry)
    return {
        "conversation_id": cid,
        "topic": convo["topic"],
        "target_length": convo["target_length"],
        "recorded": cid in RECORDED_IDS,
        "session": "repeat 1",
        "turns": turns,
        "summary": {
            "stateless_total_s": round(cum["stateless"] / 1000.0, 2),
            "stateful_total_s": round(cum["stateful"] / 1000.0, 2),
            "speedup": round(cum["stateless"] / cum["stateful"], 2) if cum["stateful"] else None,
        },
    }


def _conversations_list() -> list[dict]:
    out = []
    for c in DATASET:
        out.append({
            "conversation_id": c["conversation_id"],
            "topic": c["topic"],
            "target_length": c["target_length"],
            "recorded": c["conversation_id"] in RECORDED_IDS,
            "first_user": c["turns"][0]["user"] if c.get("turns") else "",
        })
    return out


# ---------------------------------------------------------------- live GPU inference
class LiveManager:
    """Auto-starts a dedicated 3-slot Vulkan llama-server and runs real GPU inference."""

    def __init__(self):
        self.url = LIVE_URL
        self.proc: subprocess.Popen | None = None
        self.log_fh = None
        self.backend = None
        self.server_pid: int | None = None
        self.sessions: dict[str, dict] = {}
        self.custom_sessions: dict[str, dict] = {}
        self.lock = threading.RLock()
        self.infer_lock = threading.Lock()
        atexit.register(self.stop)

    def _health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=1.5) as r:
                return 200 <= getattr(r, "status", 200) < 300
        except Exception:
            return False

    def gpu_info(self) -> dict | None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"], text=True, timeout=3)
            parts = out.strip().splitlines()[0].split(",")
            return {"name": parts[0].strip(),
                    "memory_total_mb": round(float(parts[1]), 1),
                    "memory_used_mb": round(float(parts[2]), 1),
                    "utilization_pct": round(float(parts[3]), 1)}
        except Exception:
            return None

    def _find_binary(self) -> Path | None:
        builds = []
        bf = ROOT / "third_party" / ".build_dir"
        if bf.exists():
            p = Path(bf.read_text().strip())
            builds.append(p if p.is_absolute() else ROOT / p)
        builds += [ROOT / "third_party" / "llama.cpp" / "build-vulkan",
                   ROOT / "third_party" / "llama.cpp" / "build"]
        for b in builds:
            cand = b / "bin" / "llama-server"
            if cand.exists():
                return cand
        return None

    def _tail_log(self, lines: int = 10) -> str:
        try:
            txt = LIVE_LOG.read_text(errors="replace").splitlines()
            return "\n".join(txt[-lines:])
        except OSError:
            return ""

    def _init_backend(self, pid: int | None):
        from src.serving.qwen_backend import QwenBackend
        if pid is None:
            from src.harness.metrics import find_server_pid
            pid = find_server_pid("llama-server")
        self.server_pid = pid
        # Three slots: 0 stateless (cache off), 1 dataset stateful, 2 custom-chat stateful.
        self.backend = QwenBackend(self.url, n_predict=32, server_pid=pid, slot=1, stateless_slot=0)

    def ensure_started(self) -> None:
        with self.lock:
            if self._health():
                if self.backend is None:
                    self._init_backend(self.proc.pid if self.proc and self.proc.poll() is None else None)
                return
            binary = self._find_binary()
            if not binary:
                raise RuntimeError("llama-server binary not found. Run scripts/setup_llamacpp_fedora.sh first.")
            if not MODEL_FILE.exists():
                raise RuntimeError("Qwen GGUF model not found. Run scripts/setup_llamacpp_fedora.sh first.")
            LIVE_LOG.parent.mkdir(parents=True, exist_ok=True)
            SLOT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
            self.log_fh = LIVE_LOG.open("a")
            # --slot-save-path is required for llama-server's /slots/<id>?action=erase;
            # without it, new sessions can silently reuse a previous session's KV-cache.
            cmd = [str(binary), "-m", str(MODEL_FILE), "-c", "24576", "-np", "3",
                   "--port", str(LIVE_PORT), "--no-webui", "-ngl", "99",
                   "--slot-save-path", str(SLOT_SAVE_DIR)]
            self.proc = subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                         stdout=self.log_fh, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            deadline = time.time() + 90
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early.\n{self._tail_log()}")
                if self._health():
                    break
                time.sleep(0.35)
            else:
                raise RuntimeError(f"llama-server did not become healthy in 90 s.\n{self._tail_log()}")
            self._init_backend(self.proc.pid)

    def stop(self):
        with getattr(self, "lock", threading.RLock()):
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            if getattr(self, "log_fh", None):
                try:
                    self.log_fh.close()
                except Exception:
                    pass
                self.log_fh = None
            self.backend = None
            self.sessions.clear()
            self.custom_sessions.clear()

    def status(self) -> dict:
        running = self._health()
        pid = None
        if running:
            pid = self.proc.pid if self.proc and self.proc.poll() is None else self.server_pid
        return {
            "running": running,
            "url": self.url,
            "model": "Qwen2.5-1.5B-Instruct Q4_K_M",
            "backend": "llama.cpp Vulkan",
            "gpu": self.gpu_info(),
            "server_pid": pid,
            "slots": 3,
            "n_predict": 32,
            "log": str(LIVE_LOG),
        }

    def create_session(self, cid: int) -> dict:
        convo = BY_ID.get(cid)
        if not convo:
            raise KeyError("conversation not found")
        with self.infer_lock:
            self.ensure_started()
            for old in list(self.sessions):
                self._close_unlocked(old)
            sid = uuid.uuid4().hex[:12]
            sl_sid, sf_sid = f"{sid}-sl", f"{sid}-sf"
            self.backend.start_session(sl_sid, "stateless")
            self.backend.start_session(sf_sid, "stateful")
            self.sessions[sid] = {
                "id": sid, "conversation_id": cid, "topic": convo["topic"],
                "target_length": convo["target_length"], "turns": convo["turns"],
                "sl_sid": sl_sid, "sf_sid": sf_sid, "index": 0, "results": [],
                "cum": {"stateless": 0.0, "stateful": 0.0},
            }
        return {"session_id": sid, "conversation_id": cid, "topic": convo["topic"],
                "total_turns": convo["target_length"], "server": self.status()}

    def _close_unlocked(self, sid: str):
        s = self.sessions.pop(sid, None)
        if s and self.backend:
            for k in ("sl_sid", "sf_sid"):
                try:
                    self.backend.close_session(s[k])
                except Exception:
                    pass
        return s

    def _close_custom_unlocked(self, sid: str):
        cs = self.custom_sessions.pop(sid, None)
        if cs and self.backend:
            try:
                self.backend._erase_slot(2)
            except Exception:
                pass
        return cs

    def close_session(self, sid: str):
        with self.infer_lock:
            if sid in self.sessions:
                self._close_unlocked(sid)
            else:
                self._close_custom_unlocked(sid)

    @staticmethod
    def _pack(r) -> dict:
        return {
            "response_text": r.response_text,
            "context_tokens": int(r.context_tokens),
            "prefill_tokens": int(r.prefill_tokens),
            "cached_tokens": int(r.cached_tokens),
            "latency_ms": round(r.latency_ms, 1),
            "prompt_ms": round(r.prompt_ms, 1),
            "gen_ms": round(r.gen_ms, 1),
            "tokens_generated": int(r.tokens_generated),
            "peak_memory_mb": round(r.peak_memory_mb, 1),
            "gpu_memory_mb": round(r.gpu_memory_mb, 1),
        }

    def run_turn(self, sid: str) -> dict:
        with self.infer_lock:
            s = self.sessions.get(sid)
            if not s:
                raise KeyError("live session not found")
            idx = s["index"]
            if idx >= len(s["turns"]):
                return {"done": True, "turn_number": len(s["turns"])}
            turn = s["turns"][idx]
            r_sl = self.backend.send_turn(s["sl_sid"], turn["user"], turn["assistant"])
            r_sf = self.backend.send_turn(s["sf_sid"], turn["user"], turn["assistant"])
            s["cum"]["stateless"] += r_sl.latency_ms
            s["cum"]["stateful"] += r_sf.latency_ms
            result = {
                "index": idx, "turn_number": idx + 1, "user": turn["user"],
                "scripted_reply": turn["assistant"],
                "stateless": self._pack(r_sl), "stateful": self._pack(r_sf),
                "cumulative_s": {
                    "stateless": round(s["cum"]["stateless"] / 1000.0, 3),
                    "stateful": round(s["cum"]["stateful"] / 1000.0, 3),
                },
                "done": idx + 1 >= len(s["turns"]),
                "server": self.status(),
            }
            s["results"].append(result)
            s["index"] = idx + 1
            return result

    def _branch_dataset_cache(self) -> dict | None:
        """Warm custom-chat slot 2 from dataset slot 1's KV snapshot without touching slot 1."""
        filename = "custom-chat-branch.bin"
        try:
            saved = self.backend.save_slot(1, filename)
            restored = self.backend.restore_slot(2, filename)
            return {
                "filename": filename,
                "tokens_saved": int(saved.get("n_saved", 0)),
                "tokens_restored": int(restored.get("n_restored", 0)),
                "save_ms": round(float((saved.get("timings") or {}).get("save_ms", 0.0)), 2),
                "restore_ms": round(float((restored.get("timings") or {}).get("restore_ms", 0.0)), 2),
            }
        except Exception:
            self.backend._erase_slot(2)
            return None

    def custom_prompt(self, sid: str | None, prompt: str, max_tokens: int = 128,
                      custom_session_id: str | None = None) -> dict:
        """Run a free-form prompt on both slots within a persistent custom chat session.

        The first round can inherit history from the active dataset live session; later rounds
        keep their own history. Both modes receive the identical ChatML transcript. If answers
        differ, the stateful answer is appended as the shared assistant turn for the next round.
        Custom requests use stateless slot 0 and stateful slot 2 so they never clobber the
        dataset live session's stateful slot 1 cache.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt is required")
        prompt = prompt.strip()
        if len(prompt) > 4000:
            raise ValueError("prompt is too long (max 4000 characters)")
        try:
            max_tokens = int(max_tokens)
        except (TypeError, ValueError):
            raise ValueError("max_tokens must be an integer")
        if not 8 <= max_tokens <= 512:
            raise ValueError("max_tokens must be between 8 and 512")

        with self.infer_lock:
            self.ensure_started()
            existing = self.custom_sessions.get(custom_session_id) if custom_session_id else None
            created_new = existing is None
            if existing:
                custom = existing
                csid = custom_session_id
                history = [tuple(x) for x in custom["history"]]
                history_source = "custom"
            else:
                csid = uuid.uuid4().hex[:12]
                history = []
                history_source = "empty"
                branch_cache = None
                if sid and sid in self.sessions:
                    session = self.sessions[sid]
                    bsession = self.backend.sessions.get(session["sl_sid"])
                    if bsession and bsession["history"]:
                        history = [tuple(x) for x in bsession["history"]]
                        history_source = "dataset"
                self.backend._erase_slot(2)
                if history_source == "dataset" and history:
                    branch_cache = self._branch_dataset_cache()
                custom = {"id": csid, "history": history, "rounds": 0}
                self.custom_sessions[csid] = custom
            context_turns = len(history) // 2

            try:
                from src.serving.qwen_backend import chatml
                full_prompt = chatml(history, prompt)
                r_sl = self.backend.complete_prompt(
                    full_prompt, stateful=False, n_predict=max_tokens, slot=0)
                r_sf = self.backend.complete_prompt(
                    full_prompt, stateful=True, n_predict=max_tokens, slot=2)

                sl, sf = self._pack(r_sl), self._pack(r_sf)
                comparison = compare_answers(r_sl.response_text, r_sf.response_text)
                server = self.status()
                gpu = server.get("gpu") or {}
                speedup = (sl["latency_ms"] / sf["latency_ms"]) if sf["latency_ms"] else None
                prefill_reduction = (
                    100.0 * (1.0 - sf["prefill_tokens"] / sl["prefill_tokens"])
                    if sl["prefill_tokens"] else 0.0
                )
                cached_pct = (
                    100.0 * sf["cached_tokens"] / sf["context_tokens"]
                    if sf["context_tokens"] else 0.0
                )
                hardware = {
                    "gpu": server.get("gpu"),
                    "backend": server.get("backend"),
                    "model": server.get("model"),
                    "slots": server.get("slots"),
                    "latency_speedup": round(speedup, 2) if speedup is not None else None,
                    "prefill_reduction_pct": round(prefill_reduction, 1),
                    "cached_pct_stateful": round(cached_pct, 1),
                    "vram_used_mb": gpu.get("memory_used_mb"),
                    "vram_total_mb": gpu.get("memory_total_mb"),
                    "utilization_pct": gpu.get("utilization_pct"),
                }
                # Shared canonical assistant reply keeps next round's prompts identical.
                custom["history"] += [("user", prompt), ("assistant", r_sf.response_text)]
                custom["rounds"] += 1
                return {
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "custom_session_id": csid,
                    "round": custom["rounds"],
                    "context_turns": context_turns,
                    "history_source": history_source,
                    "cache_branch": branch_cache,
                    "history_turns_after": len(custom["history"]) // 2,
                    "canonical_reply": "stateful",
                    "stateless": sl,
                    "stateful": sf,
                    "comparison": comparison,
                    "hardware": hardware,
                    "server": server,
                }
            except Exception:
                if created_new:
                    self.custom_sessions.pop(csid, None)
                raise

LIVE = LiveManager()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if "/api/" in self.path or self.path == "/":
            super().log_message(fmt, *args)

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return {}

    def _file(self, path: Path, cache=True):
        if not path.is_file():
            self._json({"error": "not found"}, 404)
            return
        body = path.read_bytes()
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=300" if cache else "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self._file(STATIC / "index.html", cache=False)
        if path == "/api/overview":
            return self._json(OVERVIEW)
        if path == "/api/conversations":
            return self._json(_conversations_list())
        if path == "/api/conversation/" and False:
            pass
        if path.startswith("/api/conversation/"):
            try:
                cid = int(path.rsplit("/", 1)[-1])
            except ValueError:
                return self._json({"error": "bad conversation id"}, 400)
            payload = _conversation_payload(cid)
            return self._json(payload) if payload else self._json({"error": "not found"}, 404)
        if path == "/api/live/status":
            return self._json(LIVE.status())
        if path.startswith("/figures/"):
            return self._file(FIGURES / path.removeprefix("/figures/"))
        if path.startswith("/results/"):
            return self._file(ROOT / "results" / path.removeprefix("/results/"))
        if path.startswith("/static/"):
            return self._file(STATIC / path.removeprefix("/static/"))
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        payload = self._read_json()
        try:
            if path == "/api/live/start":
                LIVE.ensure_started()
                return self._json(LIVE.status())
            if path == "/api/live/session":
                try:
                    cid = int(payload.get("conversation_id"))
                except (TypeError, ValueError):
                    return self._json({"error": "conversation_id is required"}, 400)
                return self._json(LIVE.create_session(cid))
            if path == "/api/live/turn":
                sid = payload.get("session_id")
                if not sid:
                    return self._json({"error": "session_id is required"}, 400)
                return self._json(LIVE.run_turn(sid))
            if path == "/api/live/prompt":
                prompt = payload.get("prompt", "")
                if not isinstance(prompt, str) or not prompt.strip():
                    return self._json({"error": "prompt is required"}, 400)
                return self._json(LIVE.custom_prompt(
                    payload.get("session_id"), prompt, payload.get("max_tokens", 128),
                    payload.get("custom_session_id")))
            if path == "/api/live/close":
                LIVE.close_session(payload.get("session_id", ""))
                return self._json({"ok": True})
            if path == "/api/live/stop":
                LIVE.stop()
                return self._json({"ok": True})
        except KeyError as exc:
            return self._json({"error": str(exc)}, 404)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)
        except Exception as exc:  # surface the real startup/inference error to the UI
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
        return self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser(description="stateful-llm-bench demo dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)

    def _shutdown(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"stateful-llm-bench demo -> http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    finally:
        print("stopping demo")
        srv.server_close()
        LIVE.stop()


if __name__ == "__main__":
    main()
