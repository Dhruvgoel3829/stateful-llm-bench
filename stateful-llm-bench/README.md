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
python -m src.cli gen-data              # 150 conversations, 5/10/20/40/80 turns
python -m src.cli verify                # CORRECTNESS GATE - must print PASS before trusting anything
python -m src.cli run --lengths 5 10 20 --per-length 5 --reps 1   # quick sanity run
      # full run: 150 convos x 2 modes x 5 reps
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
`src/harness/conversation_gen.py`. It contains 150 coherent robot-assistant conversations
(4,650 turns) across 10 embodied-AI domains, with 30 conversations each at 5, 10, 20, 40
and 80 turns. Turn lengths follow the original gamma distribution (user ~17.6 target
tokens, assistant ~47.6 target tokens), so the benchmark workload stays comparable while
the dialogue itself is natural, topic-specific robot interaction rather than repeated filler.

Regenerate it with:
```bash
python -m src.cli gen-data --per-length 30 --seed 42
```

## Demo webpage
`web/` contains an offline dashboard that reads the recorded run and the dataset; it needs
no GPU, model weights or network access:
```bash
scripts/demo.sh
# -> http://127.0.0.1:8000
```
The demo includes:
- headline measurements (4.22× latency ratio at ~5.25k context, 96.6% prefill reduction,
  80-turn session 44.6 s vs 16.5 s, zero cached tokens in the stateless baseline);
- an interactive turn-by-turn replay of any dataset conversation using the measured rows;
- interactive latency / prefill / conversation-time charts plus the publication figures;
- a searchable conversation browser and the dataset's topic/length distribution.

## Tests
`python -m pytest tests -q` - includes a fake llama-server implementing the documented API, so the HTTP/parsing code is tested without a model, plus checks for the dataset and demo API.
