"""Zero-dependency demo server for stateful-llm-bench.

Serves a self-contained dashboard at http://127.0.0.1:8000 using the recorded benchmark
data in results/ and the coherent conversation dataset in data/conversations/. It does not
need a GPU or a running llama-server; the live replay uses measured per-turn rows.
"""
from __future__ import annotations
import argparse
import csv
import json
import mimetypes
import statistics
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
DATA = ROOT / "data" / "conversations" / "conversations.jsonl"
RUNS = ROOT / "results" / "runs"
SUMMARY = ROOT / "results" / "summary_paired.csv"
FIGURES = ROOT / "results" / "figures"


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


def _paired_summary() -> dict:
    if not RUN:
        return {}
    # Keep only complete paired turns (both modes for the same session/turn).
    groups: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in RUN:
        key = (r["rep"], r["conversation_id"], r["turn_number"])
        groups[key][r["mode"]] = r
    paired = [v for v in groups.values() if "stateless" in v and "stateful" in v]
    sl = [p["stateless"] for p in paired]
    sf = [p["stateful"] for p in paired]

    def mean(rows, col):
        return statistics.fmean(r[col] for r in rows)

    # mean conversation total time by target length, per repetition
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

    # headline bin from summary_paired (stability + exact CI)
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
        },
    }


OVERVIEW = _paired_summary()


def _conversation_payload(cid: int) -> dict | None:
    convo = BY_ID.get(cid)
    if not convo:
        return None
    # Use repetition 1, which contains all 150 conversations on both modes.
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
            "first_user": c["turns"][0]["user"] if c.get("turns") else "",
        })
    return out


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
        if path.startswith("/api/conversation/"):
            try:
                cid = int(path.rsplit("/", 1)[-1])
            except ValueError:
                return self._json({"error": "bad conversation id"}, 400)
            payload = _conversation_payload(cid)
            return self._json(payload) if payload else self._json({"error": "not found"}, 404)
        if path.startswith("/figures/"):
            return self._file(FIGURES / path.removeprefix("/figures/"))
        if path.startswith("/results/"):
            return self._file(ROOT / "results" / path.removeprefix("/results/"))
        if path.startswith("/static/"):
            return self._file(STATIC / path.removeprefix("/static/"))
        return self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser(description="stateful-llm-bench demo dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"stateful-llm-bench demo -> http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
