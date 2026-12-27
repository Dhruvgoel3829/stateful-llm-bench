"""Core figures from the per-turn CSVs: latency, prefill tokens, memory
vs. context length, one line per mode (median + IQR band)."""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"stateless": "#C0392B", "stateful": "#1F6F8B"}
BIN = 250  # context-token bin width


def load(paths: list[str | Path]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def _curve(df: pd.DataFrame, col: str) -> dict[str, pd.DataFrame]:
    df = df.assign(ctx_bin=(df["context_tokens"] // BIN) * BIN + BIN // 2)
    out = {}
    for mode, g in df.groupby("mode"):
        agg = g.groupby("ctx_bin")[col].agg(med="median", q1=lambda s: s.quantile(.25),
                                            q3=lambda s: s.quantile(.75), n="count")
        out[mode] = agg[agg["n"] >= 5]
    return out


def _fig(df, col, ylabel, title, path, mock: bool):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for mode, c in _curve(df, col).items():
        ax.plot(c.index, c["med"], color=COLORS.get(mode), label=mode, lw=2)
        ax.fill_between(c.index, c["q1"], c["q3"], color=COLORS.get(mode), alpha=.18)
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=.3)
    ax.legend()
    if mock:
        ax.text(.5, .5, "MOCK DATA - NOT A RESULT", transform=ax.transAxes, ha="center",
                va="center", fontsize=22, color="gray", alpha=.35, rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def make_all(paths: list[str | Path], out_dir: str | Path = "results") -> list[Path]:
    df = load(paths)
    if "hw" not in df:
        df["hw"] = "unspecified"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("latency_ms", "Per-turn latency (ms)", "Latency vs. context length", "fig_latency"),
        ("prefill_tokens", "Tokens freshly prefilled", "Prefill work vs. context length", "fig_prefill"),
        ("peak_memory_mb", "Peak server RSS (MB)", "Host memory (RSS) vs. context length", "fig_memory"),
        ("gpu_memory_mb", "Peak VRAM (MB)", "GPU memory vs. context length", "fig_gpu_memory"),
    ]
    written = []
    hws = sorted(df["hw"].astype(str).unique())
    for hw in hws:                      # one figure set per hardware config (e.g. cpu vs gpu)
        d = df[df["hw"].astype(str) == hw]
        mock = d["backend"].astype(str).str.startswith("mock").any()
        for col, yl, title, name in specs:
            if col == "gpu_memory_mb" and not (d.get(col, 0) > 0).any():
                continue                # nothing to plot on CPU-only runs
            suffix = f"_{hw}" if len(hws) > 1 else ""
            p = out_dir / f"{name}{suffix}.png"
            _fig(d, col, yl, f"{title} [{hw}]" if len(hws) > 1 else title, p, mock)
            written.append(p)
    return written


def summary(paths: list[str | Path]) -> pd.DataFrame:
    """Median per-turn metrics by mode and conversation-length bucket (for the paper's table)."""
    df = load(paths)
    cols = [c for c in ["latency_ms", "prefill_tokens", "peak_memory_mb", "gpu_memory_mb"] if c in df]
    keys = ["hw", "mode", "target_length"] if "hw" in df else ["mode", "target_length"]
    return df.groupby(keys)[cols].median().round(1).unstack("mode")
