"""python -m src.cli {gen-data,verify,run,plot}"""
from __future__ import annotations
import argparse
import statistics
from pathlib import Path

from .harness import conversation_gen as cg
from .harness import runner
from .analysis import plots

DATA = Path("data/conversations/conversations.jsonl")


def make_backend(args):
    if args.backend == "mock":
        from .serving.mock_backend import MockBackend
        return MockBackend(n_predict=args.n_predict)
    from .serving.qwen_backend import QwenBackend
    b = QwenBackend(args.url, n_predict=args.n_predict, server_pid=args.pid)
    if not b.health():
        raise SystemExit(f"llama-server not reachable at {args.url}. Start it first "
                         f"(see README / scripts/setup_llamacpp_fedora.sh).")
    return b


def cmd_gen(args):
    convos = cg.generate(per_length=args.per_length, seed=args.seed)
    cg.save(convos, DATA)
    print(f"wrote {len(convos)} conversations -> {DATA}")


def cmd_verify(args):
    """Correctness gate: stateful prefill must stay ~flat while stateless grows with context."""
    backend = make_backend(args)
    convo = next(c for c in cg.generate(lengths=[20], per_length=1) if True)
    med, all_rows = {}, {}
    for mode in ("stateless", "stateful"):
        backend.start_session("verify", mode)
        rows = [backend.send_turn("verify", t["user"], t["assistant"]) for t in convo["turns"]]
        backend.close_session("verify")
        all_rows[mode] = rows
        late = rows[10:]
        if mode == "stateless" and any(r.cached_tokens for r in rows):
            raise SystemExit("FAIL: stateless baseline reused cache (cached_tokens>0) - baseline is contaminated.")
        med[mode] = (statistics.median(r.prefill_tokens for r in late),
                     statistics.median(r.context_tokens for r in late))
        print(f"{mode:9s} turns 11-20: median prefill={med[mode][0]:.0f} tok, "
              f"median context={med[mode][1]:.0f} tok")
    if backend.name != "mock":
        # Throughput from STATELESS late turns: that's where prefill is large enough to be meaningful.
        big = [r for r in all_rows["stateless"][10:] if r.prompt_ms > 0 and r.prefill_tokens > 100]
        if big:
            tps = statistics.median(r.prefill_tokens / (r.prompt_ms / 1000) for r in big)
            print(f"(info) prefill throughput ~{tps:.0f} tok/s. If that is only a few hundred tok/s the model is "
                  f"probably running on CPU - run scripts/check_gpu.sh.")
    ratio = med["stateful"][0] / max(1, med["stateless"][0])
    ok = ratio < 0.5
    print(f"stateful/stateless prefill ratio = {ratio:.2f}  ->  {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("Cache isn't being reused. Check: server started with -np 1, -c large enough, "
              "same slot, and that cache_prompt is honored by your llama.cpp build.")
    raise SystemExit(0 if ok else 1)


def cmd_run(args):
    backend = make_backend(args)
    if not DATA.exists():
        cmd_gen(argparse.Namespace(per_length=cg.DEFAULT_PER_LENGTH, seed=42))
    convos = [c for c in cg.load(DATA) if c["target_length"] in args.lengths]
    per = {}
    for c in convos:
        per.setdefault(c["target_length"], []).append(c)
    convos = [c for L in sorted(per) for c in per[L][: args.per_length]]
    out = runner.run(backend, convos, reps=args.reps, out_dir="results/runs", hw=args.hw)
    from .harness.metrics import PeakGPU
    print(f"results -> {out}")
    print(f"gpu_memory_mb scope: {PeakGPU.last_scope}  (process = this server only; device = whole GPU incl. desktop; none = not measured)")
    print(plots.summary([out]).to_string())


def cmd_plot(args):
    paths = args.csv or sorted(Path("results/runs").glob("*.csv"))[-1:]
    for p in plots.make_all(paths):
        print("wrote", p)
    print(plots.summary(paths).to_string())


def main():
    ap = argparse.ArgumentParser(prog="stateful-llm-bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--backend", choices=["qwen", "mock"], default="qwen")
        p.add_argument("--url", default="http://127.0.0.1:8080")
        p.add_argument("--pid", type=int, default=None, help="llama-server PID for RSS (auto-detected)")
        p.add_argument("--n-predict", type=int, default=32)

    g = sub.add_parser("gen-data"); g.add_argument("--per-length", type=int, default=cg.DEFAULT_PER_LENGTH)
    g.add_argument("--seed", type=int, default=42); g.set_defaults(fn=cmd_gen)
    v = sub.add_parser("verify"); common(v); v.set_defaults(fn=cmd_verify)
    r = sub.add_parser("run"); common(r)
    r.add_argument("--lengths", type=int, nargs="+", default=cg.LENGTHS)
    r.add_argument("--per-length", type=int, default=30)
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--hw", default="unspecified", help="label for this hardware config, e.g. cpu / gpu-vulkan; one figure set per label")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("plot"); p.add_argument("--csv", nargs="*"); p.set_defaults(fn=cmd_plot)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
