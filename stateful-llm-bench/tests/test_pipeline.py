import statistics
from src.harness import conversation_gen as cg, runner
from src.serving.mock_backend import MockBackend
from src.serving.qwen_backend import QwenBackend, chatml
from tests.fake_llama_server import start, State

CONVO = cg.generate(lengths=[20], per_length=1)[0]


def _prefills(backend, mode):
    backend.start_session("t", mode)
    rows = [backend.send_turn("t", t["user"], t["assistant"]) for t in CONVO["turns"]]
    backend.close_session("t")
    return rows


def test_conversation_gen_is_deterministic():
    assert cg.generate(lengths=[5], per_length=2) == cg.generate(lengths=[5], per_length=2)


def test_chatml_prefix_is_stable():
    """Stateful cache reuse relies on turn N's prompt being a prefix of turn N+1's."""
    h = [("user", "a b"), ("assistant", "c d")]
    assert chatml(h + [("user", "e"), ("assistant", "f")], "g").startswith(chatml(h, "e").rsplit("<|im_start|>assistant\n", 1)[0])


def test_qwen_backend_stateless_vs_stateful_against_fake_server():
    srv = start(18080)
    try:
        b = QwenBackend("http://127.0.0.1:8080".replace("8080", "18080"), n_predict=8, server_pid=None)
        assert b.health()
        sl, sf = _prefills(b, "stateless"), _prefills(b, "stateful")
        assert all(r.cached_tokens == 0 for r in sl), "stateless baseline must never hit the cache"
        late = lambda rows: statistics.median(r.prefill_tokens for r in rows[10:])
        assert late(sf) < 0.25 * late(sl)
        assert sl[-1].prefill_tokens == sl[-1].context_tokens          # full re-prefill
        assert sf[-1].prefill_tokens + sf[-1].cached_tokens == sf[-1].context_tokens
        assert sl[-1].prefill_tokens > sl[0].prefill_tokens * 5         # stateless cost grows
    finally:
        srv.shutdown(); State.slots.clear()


def test_runner_writes_expected_rows(tmp_path):
    convos = cg.generate(lengths=[5], per_length=2)
    out = runner.run(MockBackend(), convos, reps=2, out_dir=tmp_path, progress=lambda *_: None)
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 1 + 2 * 2 * 2 * 5   # header + convos*modes*reps*turns


def test_peakgpu_degrades_gracefully_without_nvml():
    from src.harness.metrics import PeakGPU
    with PeakGPU(pid=1) as g:
        pass
    assert g.peak_mb >= 0.0          # 0.0 here (no NVIDIA GPU in CI); must never raise


def test_plots_split_by_hw_label(tmp_path):
    from src.analysis import plots
    convos = cg.generate(lengths=[10], per_length=6)
    a = runner.run(MockBackend(), convos, reps=1, out_dir=tmp_path, hw="cpu", progress=lambda *_: None)
    b = runner.run(MockBackend(seed=1), convos, reps=1, out_dir=tmp_path, hw="gpu", progress=lambda *_: None)
    figs = plots.make_all([a, b], out_dir=tmp_path / "figs")
    names = {f.name for f in figs}
    assert "fig_latency_cpu.png" in names and "fig_latency_gpu.png" in names


def test_runner_interleaves_modes_and_shuffles_lengths(tmp_path):
    import pandas as pd
    convos = cg.generate(lengths=[5, 10, 20], per_length=4)
    out = runner.run(MockBackend(), convos, reps=1, out_dir=tmp_path, progress=lambda *_: None)
    df = pd.read_csv(out)
    sess = df.groupby("seq").agg(c=("conversation_id", "first"), mode=("mode", "first"), L=("target_length", "first"))
    # both modes of a conversation are adjacent in time
    for _, g in sess.groupby("c"):
        assert g.index.max() - g.index.min() == 1 and set(g["mode"]) == {"stateless", "stateful"}
    # length is not confounded with time: session order is not sorted by length
    assert list(sess["L"]) != sorted(sess["L"])
    # first mode alternates across conversations
    assert sess.groupby("c")["mode"].first().nunique() == 2


def test_dataset_is_coherent_robot_dialogues():
    convos = cg.load("data/conversations/conversations.jsonl")
    assert len(convos) == 150
    assert sum(len(c["turns"]) for c in convos) == 4650
    assert sorted({c["target_length"] for c in convos}) == [5, 10, 20, 40, 80]
    assert len({c["topic"] for c in convos}) == 10
    for c in convos:
        for t in c["turns"]:
            assert t["user"].strip() and t["assistant"].strip()
            assert "{" not in t["user"] and "}" not in t["user"]
            assert "{" not in t["assistant"] and "}" not in t["assistant"]


def test_demo_overview_and_conversation_payload():
    from web import app as demo
    o = demo.OVERVIEW
    assert o["paired_turns"] == 11645
    assert o["stateless_cached_tokens"] == 0
    assert o["prefill_reduction_pct"] > 90
    assert any(x["length"] == 80 and x["speedup"] > 2 for x in o["by_length"])
    payload = demo._conversation_payload(121)
    assert payload["target_length"] == 80
    assert len(payload["turns"]) == 80
    assert all("stateless" in t and "stateful" in t for t in payload["turns"])
