"""Paper-grade figures for the stateless-vs-stateful benchmark.

Statistics design (why these plots are more trustworthy than naive per-turn medians):
  * PAIRED: the runner executes BOTH modes on the same conversation, so stateless vs stateful is compared
    turn-for-turn on identical prompts (same hw, rep, conversation, turn).
  * CLUSTERED: turns inside one conversation are not independent, so the unit of replication is the
    CONVERSATION. Per-conversation means are bootstrapped (95% CI), not individual turns.
  * Sparse bins (< MIN_CLUSTERS conversations) are dropped rather than plotted with fake precision.

Outputs (results/):
  fig_latency_ci.png      per-turn latency vs context, both modes, 95% CI
  fig_speedup.png         (a) latency ratio stateless/stateful  (b) prefill tokens vs full re-prefill line
  fig_cumulative.png      (a) cumulative time through one long conversation  (b) total time vs conversation length
  fig_decomposition.png   where the latency goes: prefill vs generation vs overhead
  fig_penalty.png         cost of statelessness in ms/turn, one line per hardware label (CPU vs GPU)
  fig_drift.png           DIAGNOSTIC: early-turn latency vs run order (thermal / clock drift check)
  summary_paired.csv      the numbers behind the figures, ready for a results table
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {"stateless": "#C0392B", "stateful": "#1F6F8B"}
HWCOL = ["#1F6F8B", "#D98E04", "#6A4C93", "#2E8B57"]
MIN_CLUSTERS = 3
NBOOT = 1000
VALS = ["latency_ms", "prompt_ms", "gen_ms", "prefill_tokens", "context_tokens"]


# ---------------------------------------------------------------- data prep / stats helpers
def _load(paths) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "hw" not in df:
        df["hw"] = "unspecified"
    df["hw"] = df["hw"].astype(str)
    return df


def _paired(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["hw", "run_id", "rep", "conversation_id", "turn_number"]
    w = df.pivot_table(index=keys, columns="mode", values=VALS, aggfunc="mean")
    w.columns = [f"{v}__{m}" for v, m in w.columns]
    w = w.dropna().reset_index()
    w["ctx"] = w["context_tokens__stateless"]
    return w


def _bw(ctx_max: float) -> int:
    return 500 if ctx_max > 3000 else 250


def _boot(arrs, fn, n=NBOOT, seed=0):
    """Cluster bootstrap: arrs are aligned per-conversation arrays. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    k = len(arrs[0])
    idx = rng.integers(0, k, size=(n, k))
    vals = np.array([fn(*[a[i] for a in arrs]) for i in idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return fn(*arrs), lo, hi


def bin_stats(w: pd.DataFrame) -> pd.DataFrame:
    bw = _bw(w["ctx"].max())
    w = w.assign(ctx_bin=(w["ctx"] // bw) * bw + bw // 2)
    cols = [f"{v}__{m}" for v in ("latency_ms", "prompt_ms", "gen_ms", "prefill_tokens")
            for m in ("stateless", "stateful")]
    rows = []
    for (hw, b), g in w.groupby(["hw", "ctx_bin"]):
        c = g.groupby("conversation_id")[cols].mean()          # cluster = conversation
        if len(c) < MIN_CLUSTERS:
            continue
        sl, sf = c["latency_ms__stateless"].to_numpy(), c["latency_ms__stateful"].to_numpy()
        m_sl, l_sl, h_sl = _boot([sl], lambda a: a.mean())
        m_sf, l_sf, h_sf = _boot([sf], lambda a: a.mean())
        ratio, r_lo, r_hi = _boot([sl, sf], lambda a, b_: a.mean() / b_.mean())
        diff, d_lo, d_hi = _boot([sl, sf], lambda a, b_: a.mean() - b_.mean())
        r = dict(hw=hw, ctx_bin=b, n_conv=len(c),
                 lat_stateless=m_sl, lat_stateless_lo=l_sl, lat_stateless_hi=h_sl,
                 lat_stateful=m_sf, lat_stateful_lo=l_sf, lat_stateful_hi=h_sf,
                 ratio=ratio, ratio_lo=r_lo, ratio_hi=r_hi,
                 diff_ms=diff, diff_lo=d_lo, diff_hi=d_hi)
        for m in ("stateless", "stateful"):
            r[f"prefill_{m}"] = c[f"prefill_tokens__{m}"].mean()
            r[f"prompt_ms_{m}"] = c[f"prompt_ms__{m}"].mean()
            r[f"gen_ms_{m}"] = c[f"gen_ms__{m}"].mean()
            r[f"other_ms_{m}"] = max(0.0, c[f"latency_ms__{m}"].mean() - r[f"prompt_ms_{m}"] - r[f"gen_ms_{m}"])
        rows.append(r)
    return pd.DataFrame(rows)


def _mark(ax, mock: bool):
    if mock:
        ax.text(.5, .5, "MOCK DATA - NOT A RESULT", transform=ax.transAxes, ha="center", va="center",
                fontsize=20, color="gray", alpha=.3, rotation=20)


def _suffix(hws, hw):
    return f"_{hw}" if len(hws) > 1 else ""


def _band(ax, x, m, lo, hi, color, label, **kw):
    ax.plot(x, m, color=color, lw=2, label=label, marker="o", ms=3, **kw)
    ax.fill_between(x, lo, hi, color=color, alpha=.2)


# ---------------------------------------------------------------- figures
def fig_latency_ci(bs, out, mock):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in ("stateless", "stateful"):
        _band(ax, bs.ctx_bin, bs[f"lat_{m}"], bs[f"lat_{m}_lo"], bs[f"lat_{m}_hi"], COL[m], m)
    ax.set(xlabel="Context length (tokens)", ylabel="Per-turn latency (ms)",
           title="Per-turn latency vs. context (mean, 95% CI over conversations)")
    ax.grid(alpha=.3); ax.legend(); _mark(ax, mock)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)


def fig_speedup(bs, out, mock):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    a.axhline(1, color="gray", ls="--", lw=1)
    _band(a, bs.ctx_bin, bs.ratio, bs.ratio_lo, bs.ratio_hi, "#2E8B57", "stateless / stateful")
    a.set(xlabel="Context length (tokens)", ylabel="Latency ratio (x)",
          title="(a) Speedup from keeping state  (>1 = stateful faster)")
    a.grid(alpha=.3); a.legend(); _mark(a, mock)
    b.plot(bs.ctx_bin, bs.ctx_bin, color="gray", ls=":", lw=1, label="full re-prefill (y = x)")
    for m in ("stateless", "stateful"):
        b.plot(bs.ctx_bin, bs[f"prefill_{m}"], color=COL[m], lw=2, marker="o", ms=3, label=m)
    b.set(xlabel="Context length (tokens)", ylabel="Tokens freshly prefilled per turn",
          title="(b) Prefill work per turn")
    b.grid(alpha=.3); b.legend(); _mark(b, mock)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)


def fig_decomposition(bs, out, mock):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    width = (bs.ctx_bin.diff().median() if len(bs) > 1 else 200) * 0.8
    for ax, m in zip(axes, ("stateless", "stateful")):
        bottom = np.zeros(len(bs))
        for key, lab, c in (("prompt_ms", "prefill (prompt processing)", "#C0392B"),
                            ("gen_ms", "generation", "#7F8C8D"),
                            ("other_ms", "overhead (HTTP/scheduling)", "#BDC3C7")):
            v = bs[f"{key}_{m}"].to_numpy()
            ax.bar(bs.ctx_bin, v, width=width, bottom=bottom, label=lab, color=c)
            bottom += v
        ax.set(xlabel="Context length (tokens)", title=m)
        ax.grid(alpha=.3, axis="y"); _mark(ax, mock)
    axes[0].set_ylabel("Mean time per turn (ms)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Where the latency goes: only prefill differs between modes", y=1.0)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)


def fig_penalty(bs_all, out, mock):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhline(0, color="gray", lw=1)
    for i, (hw, g) in enumerate(bs_all.groupby("hw")):
        _band(ax, g.ctx_bin, g.diff_ms, g.diff_lo, g.diff_hi, HWCOL[i % len(HWCOL)], hw)
    ax.set(xlabel="Context length (tokens)", ylabel="Extra latency of stateless (ms / turn)",
           title="Cost of statelessness (paired difference, 95% CI)")
    ax.grid(alpha=.3); ax.legend(); _mark(ax, mock)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)


def fig_cumulative(df, hw, out, mock):
    d = df[df.hw == hw]
    L = int(d.target_length.max())
    long_ = d[d.target_length == L].sort_values(["mode", "run_id", "rep", "conversation_id", "turn_number"]).copy()
    long_["cum_s"] = long_.groupby(["mode", "run_id", "rep", "conversation_id"])["latency_ms"].cumsum() / 1000
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    rng = np.random.default_rng(0)
    for m in ("stateless", "stateful"):
        piv = (long_[long_["mode"] == m].groupby(["conversation_id", "turn_number"])["cum_s"].mean()
               .unstack().dropna())
        if len(piv) < MIN_CLUSTERS:
            continue
        arr = piv.to_numpy()
        idx = rng.integers(0, len(arr), size=(NBOOT, len(arr)))
        means = arr[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
        _band(a, piv.columns, arr.mean(axis=0), lo, hi, COL[m], m)
    a.set(xlabel="Turn number", ylabel="Cumulative time (s)",
          title=f"(a) Cumulative time through a {L}-turn conversation")
    a.grid(alpha=.3); a.legend(); _mark(a, mock)

    sess = (d.groupby(["mode", "run_id", "rep", "conversation_id", "target_length"])["latency_ms"].sum() / 1000).reset_index()
    for m in ("stateless", "stateful"):
        xs, ms_, los, his = [], [], [], []
        for tl, g in sess[sess["mode"] == m].groupby("target_length"):
            per_conv = g.groupby("conversation_id")["latency_ms"].mean().to_numpy()
            if len(per_conv) < MIN_CLUSTERS:
                continue
            p, lo, hi = _boot([per_conv], lambda x: x.mean())
            xs.append(tl); ms_.append(p); los.append(lo); his.append(hi)
        if xs:
            _band(b, xs, ms_, los, his, COL[m], m)
    b.set(xlabel="Conversation length (turns)", ylabel="Total conversation time (s)",
          title="(b) Total time to complete a conversation")
    b.grid(alpha=.3); b.legend(); _mark(b, mock)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)


def fig_drift(df, hw, out, mock):
    """Diagnostic: early turns (small, similar context) vs session order. A trend = thermal/clock drift."""
    d = df[(df.hw == hw) & (df.turn_number <= 5)]
    s = d.groupby(["mode", "seq"])["latency_ms"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    notes = []
    for m in ("stateless", "stateful"):
        g = s[s["mode"] == m].sort_values("seq")
        if len(g) < 6:
            continue
        ax.scatter(g.seq, g.latency_ms, s=8, color=COL[m], alpha=.35)
        ax.plot(g.seq, g.latency_ms.rolling(max(5, len(g) // 10), center=True, min_periods=3).median(),
                color=COL[m], lw=2, label=m)
        slope = np.polyfit(g.seq, g.latency_ms, 1)[0]
        pct = slope * (g.seq.max() - g.seq.min()) / g.latency_ms.mean() * 100
        notes.append((m, pct))
    ax.set(xlabel="Session order in run (seq)", ylabel="Mean latency of turns 1-5 (ms)",
           title="Drift check: should be flat")
    ax.grid(alpha=.3); ax.legend(); _mark(ax, mock)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)
    return notes


# ---------------------------------------------------------------- entry point
def make_paper(paths, out_dir="results"):
    """Returns (list_of_figure_paths, summary_dataframe, drift_notes, headline_lines)."""
    df = _load(paths)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    w = _paired(df)
    if w.empty:
        raise SystemExit("No paired turns found: run BOTH modes on the same conversations (the default).")
    bs = bin_stats(w)
    if bs.empty:
        raise SystemExit(f"No context bin has >= {MIN_CLUSTERS} conversations. Run more conversations per length.")
    bs.round(3).to_csv(out_dir / "summary_paired.csv", index=False)

    figs, drift, head = [], [], []
    hws = sorted(bs.hw.unique())
    for hw in hws:
        g = bs[bs.hw == hw]
        mock = df[df.hw == hw]["backend"].astype(str).str.startswith("mock").any()
        sfx = _suffix(hws, hw)
        for name, fn in (("fig_latency_ci", fig_latency_ci), ("fig_speedup", fig_speedup),
                         ("fig_decomposition", fig_decomposition)):
            p = out_dir / f"{name}{sfx}.png"; fn(g, p, mock); figs.append(p)
        p = out_dir / f"fig_cumulative{sfx}.png"; fig_cumulative(df, hw, p, mock); figs.append(p)
        if "seq" in df:
            p = out_dir / f"fig_drift{sfx}.png"
            drift += [(hw, m, pct) for m, pct in fig_drift(df, hw, p, mock)]; figs.append(p)
        top = g.iloc[-1]
        head.append(f"[{hw}] at ~{top.ctx_bin:.0f} tokens context (n={int(top.n_conv)} conversations): "
                    f"stateless {top.lat_stateless:.0f} ms vs stateful {top.lat_stateful:.0f} ms "
                    f"-> {top.ratio:.2f}x (95% CI {top.ratio_lo:.2f}-{top.ratio_hi:.2f}); "
                    f"prefill {top.prefill_stateless:.0f} vs {top.prefill_stateful:.0f} tokens.")
    mock_any = df["backend"].astype(str).str.startswith("mock").any()
    p = out_dir / "fig_penalty.png"; fig_penalty(bs, p, mock_any); figs.append(p)
    return figs, bs, drift, head
