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


def test_live_slot_pinning_keeps_stateless_and_stateful_caches_separate():
    srv = start(18081)
    try:
        b = QwenBackend("http://127.0.0.1:18081", n_predict=8, server_pid=None,
                        slot=1, stateless_slot=0)
        b.start_session("sl", "stateless")
        b.start_session("sf", "stateful")
        sl, sf = [], []
        for t in CONVO["turns"][:5]:
            sl.append(b.send_turn("sl", t["user"], t["assistant"]))
            sf.append(b.send_turn("sf", t["user"], t["assistant"]))
        assert all(r.cached_tokens == 0 for r in sl)
        assert sl[-1].prefill_tokens == sl[-1].context_tokens
        assert sf[-1].cached_tokens > 0
        assert sf[-1].prefill_tokens < 0.25 * sl[-1].prefill_tokens
        assert 0 in State.slots and 1 in State.slots   # stateless pinned to slot 0, stateful slot 1
        b.close_session("sl")
        b.close_session("sf")
    finally:
        srv.shutdown(); State.slots.clear()


def test_slot_cache_snapshot_branches_into_new_slot():
    srv = start(18083)
    try:
        State.saved.clear()
        b = QwenBackend("http://127.0.0.1:18083", n_predict=8, server_pid=None,
                        slot=1, stateless_slot=0)
        b.start_session("s", "stateful")
        for t in CONVO["turns"][:6]:
            b.send_turn("s", t["user"], t["assistant"])
        history = list(b.sessions["s"]["history"])
        prompt = chatml(history, "What should happen next?")
        saved = b.save_slot(1, "branch.bin")
        assert saved["n_saved"] > 0
        b._erase_slot(2)
        cold = b.complete_prompt(prompt, stateful=True, n_predict=8, slot=2)
        assert cold.cached_tokens == 0
        restored = b.restore_slot(2, "branch.bin")
        assert restored["n_restored"] == saved["n_saved"]
        warm = b.complete_prompt(prompt, stateful=True, n_predict=8, slot=2)
        assert warm.cached_tokens > 0
        assert warm.prefill_tokens < cold.prefill_tokens
        assert 1 in State.slots  # source slot cache is preserved
    finally:
        srv.shutdown(); State.slots.clear(); State.saved.clear()


def test_complete_prompt_does_not_mutate_session_history():
    srv = start(18082)
    try:
        b = QwenBackend("http://127.0.0.1:18082", n_predict=8, server_pid=None,
                        slot=1, stateless_slot=0)
        b.start_session("s", "stateful")
        b.send_turn("s", CONVO["turns"][0]["user"], CONVO["turns"][0]["assistant"])
        before = list(b.sessions["s"]["history"])
        prompt = chatml(before, "custom question")
        r_sl = b.complete_prompt(prompt, stateful=False, n_predict=12)
        r_sf = b.complete_prompt(prompt, stateful=True, n_predict=12)
        assert b.sessions["s"]["history"] == before
        assert r_sl.mode == "stateless" and r_sf.mode == "stateful"
        assert r_sl.tokens_generated == 12 and r_sf.tokens_generated == 12
        assert r_sl.cached_tokens == 0
        assert r_sf.cached_tokens > 0
        # Custom chat uses dedicated stateful slot 2; stateless uses slot 0.
        r_custom = b.complete_prompt(prompt, stateful=True, n_predict=8, slot=2)
        assert r_custom.cached_tokens == 0       # slot 2 starts cold
        assert 2 in State.slots
        r_custom2 = b.complete_prompt(prompt + " follow up", stateful=True, n_predict=8, slot=2)
        assert r_custom2.cached_tokens > 0       # slot 2 keeps its own custom cache
        assert 1 in State.slots                  # dataset stateful slot not touched by custom slot
    finally:
        srv.shutdown(); State.slots.clear()


def test_answer_comparison_metrics_and_diff():
    from web.app import compare_answers
    same = compare_answers("The route is clear.", "The route is clear.")
    assert same["identical"] is True
    assert same["similarity_pct"] == 100.0
    assert same["token_jaccard_pct"] == 100.0
    assert all(seg["type"] == "equal" for seg in same["diff"])

    diff = compare_answers("The route is clear.", "The charging dock is busy.")
    assert diff["identical"] is False
    assert diff["same_ignoring_case_whitespace"] is False
    assert 0.0 <= diff["similarity_pct"] < 100.0
    assert any(seg["type"] != "equal" for seg in diff["diff"])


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
    from collections import Counter
    convos = cg.load("data/conversations/conversations.jsonl")
    assert len(convos) == 600
    assert [c["conversation_id"] for c in convos] == list(range(1, 601))
    assert sum(len(c["turns"]) for c in convos) == 18600
    assert dict(sorted(Counter(c["target_length"] for c in convos).items())) == {5: 120, 10: 120, 20: 120, 40: 120, 80: 120}
    assert len({c["topic"] for c in convos}) == 20
    assert set(Counter(c["topic"] for c in convos).values()) == {30}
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
    assert o["dataset"]["conversations"] == 600
    assert o["dataset"]["turns"] == 18600
    assert o["dataset"]["recorded_conversations"] == 150
    assert o["dataset"]["recorded_turns"] == 4650
    payload = demo._conversation_payload(121)
    assert payload["recorded"] is True
    assert payload["target_length"] == 80
    assert len(payload["turns"]) == 80
    assert all("stateless" in t and "stateful" in t for t in payload["turns"])
    live_only = demo._conversation_payload(151)
    assert live_only["recorded"] is False
    assert len(live_only["turns"]) == 5
    assert all("stateless" not in t and "stateful" not in t for t in live_only["turns"])
    listed = demo._conversations_list()
    assert len(listed) == 600
    assert sum(c["recorded"] for c in listed) == 150
