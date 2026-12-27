"""Runs every conversation through every (mode, repetition) and logs one CSV row per turn.
Rows are flushed immediately so a crash mid-run never loses completed data."""
from __future__ import annotations
import csv
import random
import time
from datetime import datetime
from pathlib import Path

COLUMNS = ["run_id", "backend", "mode", "rep", "seq", "conversation_id", "target_length",
           "turn_number", "context_tokens", "prefill_tokens", "cached_tokens", "latency_ms", "prompt_ms",
           "gen_ms", "tokens_generated", "peak_memory_mb", "gpu_memory_mb", "hw", "timestamp"]


def run(backend, conversations: list[dict], modes=("stateless", "stateful"), reps: int = 5,
        out_dir: str | Path = "results/runs", warmup: bool = True, hw: str = "unspecified", seed: int = 0,
        progress=print) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"{backend.name}_{hw}_{run_id}.csv"

    if warmup:  # first request pays model/page-in cost; keep it out of the data
        backend.start_session("warmup", "stateless")
        backend.send_turn("warmup", "warm up request", "ok")
        backend.close_session("warmup")

    total = len(conversations) * len(modes) * reps
    done = 0
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        rng = random.Random(seed)
        seq = 0
        for rep in range(1, reps + 1):
            # Shuffle conversations so length is NOT confounded with wall-clock time (thermal/clock drift),
            # and run both modes back-to-back on the SAME conversation, alternating which goes first,
            # so mode is not confounded with time either. `seq` lets you check for drift afterwards.
            order = list(conversations)
            rng.shuffle(order)
            for c in order:
                mode_order = list(modes)
                if (c["conversation_id"] + rep) % 2:
                    mode_order.reverse()
                for mode in mode_order:
                    seq += 1
                    sid = f"{c['conversation_id']}-{mode}-{rep}"
                    backend.start_session(sid, mode)
                    for t, turn in enumerate(c["turns"], start=1):
                        r = backend.send_turn(sid, turn["user"], turn["assistant"])
                        w.writerow({
                            "run_id": run_id, "backend": r.backend, "mode": r.mode,
                            "rep": rep, "seq": seq, "conversation_id": c["conversation_id"],
                            "target_length": c["target_length"], "turn_number": t,
                            "context_tokens": r.context_tokens, "prefill_tokens": r.prefill_tokens, "cached_tokens": r.cached_tokens,
                            "latency_ms": round(r.latency_ms, 3), "prompt_ms": round(r.prompt_ms, 3),
                            "gen_ms": round(r.gen_ms, 3), "tokens_generated": r.tokens_generated,
                            "peak_memory_mb": round(r.peak_memory_mb, 2),
                            "gpu_memory_mb": round(r.gpu_memory_mb, 2), "hw": hw,
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                        })
                    f.flush()
                    backend.close_session(sid)
                    done += 1
                    progress(f"[{done}/{total}] rep {rep} {mode:9s} convo {c['conversation_id']} "
                             f"({c['target_length']} turns)")
    return out
