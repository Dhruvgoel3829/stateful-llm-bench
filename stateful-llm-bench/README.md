# stateful-llm-bench

Measures how **stateless re-prompting** vs **persistent KV-cache reuse** scale with
conversation length on a local Qwen model served by llama.cpp.

## What exactly is being compared
| mode | llama-server request | server behaviour |
|---|---|---|
| `stateless` | `cache_prompt=false` | KV state discarded; whole prompt re-prefilled every turn |
| `stateful`  | `cache_prompt=true`, pinned `id_slot` | KV-cache kept; only tokens after the common prefix are prefilled |

In **both** modes the client sends the full ChatML history text. In llama.cpp the "state" is the
server-side KV-cache matched by prefix; the model, quantization, prompt bytes and hardware are identical.
(`cache_prompt` defaults to *true* upstream, so the stateless baseline must disable it explicitly - it does.)

**Teacher-forced history:** assistant turns come from the dataset, not from the model. The model still
generates `--n-predict` tokens each turn (timed), but its output is discarded. This guarantees both modes
see byte-identical prompts, so only the caching strategy differs.

## GPU (dGPU) offload - read this first
The first version of the setup built llama.cpp **CPU-only**; a CPU build ignores `-ngl`. To use the dGPU:
1. `scripts/check_gpu.sh` - shows whether the NVIDIA driver loads, which Vulkan/CUDA devices exist and what `llama-server` can see.
2. `GPU=vulkan scripts/setup_llamacpp_fedora.sh` (host-friendly; `GPU=cuda` is faster but upstream recommends a toolbox container for Fedora, see `third_party/llama.cpp/docs/backend/CUDA-FEDORA.md`).
3. `scripts/serve.sh`  (offloads all layers; `NGL=0` for a CPU reference run). Confirm the log shows a GPU device and "offloaded N/N layers to GPU".
4. Hybrid laptops (iGPU + dGPU): the iGPU may be device 0. Run `llama-server --list-devices`, then `DEVICE=<name> scripts/serve.sh`.
5. Label each hardware config when running so results stay separate: `python -m src.cli run --hw gpu-vulkan` / `--hw cpu`.
   Plots are produced per label. Memory is then **VRAM** (`gpu_memory_mb`, via NVML) as well as host RSS - with offload, weights and KV-cache live in VRAM.
   VRAM is per-process when the driver reports it, otherwise whole-device (includes the desktop); say which in the paper.
   Note: on a fast GPU, prefill is cheap in absolute terms, so the stateless-vs-stateful *gap* shrinks in ms but the growth trend should still show - CPU-vs-GPU is itself a useful axis for the edge-deployment argument.

## Run order (Fedora)
```bash
GPU=vulkan scripts/setup_llamacpp_fedora.sh   # once (see GPU section)
scripts/serve.sh                        # terminal 1 - leave running
source .venv/bin/activate               # terminal 2
python -m src.cli gen-data              # 600 conversations, 20 domains, 5/10/20/40/80 turns
python -m src.cli verify                # CORRECTNESS GATE - must print PASS before trusting anything
python -m src.cli run --lengths 5 10 20 --per-length 5 --reps 1   # quick sanity run
      # recorded core run: 150 convos x 2 modes x 5 reps (default picks IDs 1-150)
      # extended corpus run: add --per-length 120 for all 600 convos
python -m src.cli plot                  # figures -> results/, summary table to stdout
```
`verify` checks that (a) stateful prefill stays far below stateless prefill and (b) the stateless
baseline never reports cached tokens (otherwise the baseline is contaminated).

## Output
`results/runs/<backend>_<timestamp>.csv`, one row per turn:
`run_id, backend, mode, rep, seq, conversation_id, target_length, turn_number, context_tokens,
prefill_tokens, cached_tokens, latency_ms, prompt_ms, gen_ms, tokens_generated, peak_memory_mb, gpu_memory_mb, hw, timestamp`
Figures: `fig_latency.png`, `fig_prefill.png`, `fig_memory.png` (median + IQR across turns).

## For trustworthy numbers
- Close other apps; fix CPU governor/threads; same server flags for every run. The runner shuffles conversation order and runs BOTH modes back-to-back on each conversation (first mode alternates), so neither length nor mode is confounded with wall-clock drift/thermal throttling. `seq` in the CSV is the session order - plot metric vs `seq` to check for drift. (An earlier version ran all stateless first, sorted by length; discard data from it.)
- `peak_memory_mb` is process RSS of llama-server (host RAM); `gpu_memory_mb` is VRAM. Pass `--pid` if auto-detection finds the wrong process.
  The KV-cache is allocated at server start for the full `-c`, so RSS may look flat for *both* modes -
  `prefill_tokens` / `prompt_ms` are the primary evidence; treat RSS as secondary and say so in the paper.
- Never mix `mock` rows into results. The mock backend is a simulated cost model for testing only; its plots are watermarked.

## Dataset
`data/conversations/conversations.jsonl` is generated deterministically (seed 42) by
`src/harness/conversation_gen.py`. It contains 600 coherent robot-assistant conversations
(18,600 turns) across 20 embodied-AI domains, balanced at 120 conversations per turn length
(5, 10, 20, 40, 80 turns) and 30 conversations per topic. Conversation IDs 1-150 are
byte-identical to the original 150-conversation core (4,650 turns) used by the recorded GPU
run, so recorded replay and live replay align for those IDs; IDs 151-600 are available in
Live GPU mode and labelled live-only in the dashboard. Turn lengths follow the original gamma
distribution (user ~17.6 target tokens, assistant ~47.6 target tokens), so the workload stays
comparable while the dialogue itself is natural, topic-specific robot interaction rather than
repeated filler.

Regenerate it with:
```bash
python -m src.cli gen-data --per-length 120 --seed 42
```

## Demo webpage
`web/` contains a dashboard that reads the recorded run and the dataset; recorded replay
needs no GPU, model weights or network access:
```bash
scripts/demo.sh
# -> http://127.0.0.1:8000
```
The demo includes:
- headline measurements from the 150-conversation recorded core (4.22× latency ratio at
  ~5.25k context, 96.6% prefill reduction, 80-turn session 44.6 s vs 16.5 s, zero cached
  tokens in the stateless baseline);
- an interactive turn-by-turn replay of any dataset conversation using the measured rows;
- interactive latency / prefill / conversation-time charts plus the publication figures;
- a searchable conversation browser for all 600 conversations (live-only sessions labelled) and the dataset's topic/length distribution;
- a **Live GPU inference** mode that runs the real Qwen2.5-1.5B model on the local NVIDIA
  GPU through llama.cpp (Vulkan), showing actual per-turn timings, VRAM and generated text;
- a ChatGPT-style **Live GPU chat** with persistent history and side-by-side stateless /
  stateful answers, compact per-answer cache/latency stats, and collapsible hardware details.

### Live GPU mode
The demo server automatically starts a dedicated llama-server on
`http://127.0.0.1:8081` on the first live turn, using the local GGUF model and Vulkan GPU:
`-c 24576 -np 3 --no-webui -ngl 99 --slot-save-path /tmp/stateful-llm-bench-slots` (8192 context per slot; the slot save path enables explicit `/slots/<id>?action=erase` cache clearing between sessions). Three slots are kept separate
so workloads cannot clobber each other: stateless requests are pinned to slot 0 with
`cache_prompt=false`, dataset live replay stateful requests to slot 1 with `cache_prompt=true`,
and custom-chat stateful requests to slot 2 with `cache_prompt=true`. When the first custom
prompt inherits history from the active dataset live session, the server saves slot 1's KV
snapshot and restores it into slot 2 (`/slots/1?action=save` → `/slots/2?action=restore`),
warm-starting the branch without re-prefilling the inherited history or disturbing slot 1.

API endpoints used by the dashboard:
- `GET /api/live/status` — server state, GPU name/VRAM, slot config;
- `GET /api/conversations` — all dataset conversations with a `recorded` flag for the 150-conversation recorded core;
- `POST /api/live/start` — start the GPU server if needed;
- `POST /api/live/session` `{"conversation_id": 121}` — start a fresh stateful/stateless pair;
- `POST /api/live/turn` `{"session_id": "..."}` — run the next turn on both slots;
- `POST /api/live/prompt` `{"prompt": "...", "max_tokens": 128, "session_id": null, "custom_session_id": null}` —
  run a free-form prompt on both slots, return both answers, comparison metrics
  (word-sequence, character, token-Jaccard similarity plus word diff) and hardware analysis
  (latency split, prefill/cached tokens, tok/s, GPU VRAM/utilization). Consecutive prompts keep
  the custom chat session (pass the returned `custom_session_id`); the first prompt can inherit
  the active dataset live session history, and subsequent prompts append to the custom chat.
  If the two answers differ, the stateful answer is stored as the shared assistant turn so both
  modes keep receiving an identical prompt on the next round;
- `POST /api/live/close` `{"session_id": "..."}` — close a live session;
- `POST /api/live/stop` — stop the llama-server process.

The server is stopped when the demo server exits. The recorded run remains the default view
and is never modified by live inference.

## Tests
`python -m pytest tests -q` - includes a fake llama-server implementing the documented API, so the HTTP/parsing code is tested without a model, plus checks for the dataset and demo API.
