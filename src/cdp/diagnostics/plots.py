"""Matplotlib diagnostics. Import the rendering backend only when requested."""

import numpy as np


def plot_diagnostics(result):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    samples = result.samples
    traces = result.traces
    cfg = result.config
    metrics = {**samples, **traces}
    palette = ("#006B75", "#DA612C", "#53439A", "#B23762", "#6A7B17", "#3377AE")
    n = len(metrics)
    fig, axes = plt.subplots(
        n,
        2,
        figsize=(11, 1.77 * n + 1.2),
        gridspec_kw={"width_ratios": (2.5, 1)},
        layout="constrained",
    )
    fig.suptitle(
        f"CDP  ·  {cfg.outcome_type.title()} outcome  ·  {cfg.n_chains} chain(s)  ·  {cfg.policy}",
        fontsize=15,
        fontweight="bold",
        color="#123340",
    )
    labels = {
        "ate": "Risk difference" if cfg.binary else "ATE",
        "control": "E[Y⁰]",
        "treated": "E[Y¹]",
        "log_likelihood": "Joint log likelihood",
        "relative_risk": "Risk ratio",
    }
    for i, (name, values) in enumerate(metrics.items()):
        trace, hist = axes[i]
        it = (
            np.asarray(list(cfg.effect_iterations))
            if name in samples
            else np.arange(1, cfg.n_iterations + 1)
        )
        kept = values if name in samples else values[:, cfg.burn_in :]
        counts = name.startswith("n_")
        if counts and np.ptp(kept) < 60:
            bins = np.arange(kept.min() - 0.5, kept.max() + 1.5)
        else:
            bins = np.histogram_bin_edges(
                kept.ravel(), bins=min(35, max(5, int(np.sqrt(kept.size))))
            )
        for chain, series in enumerate(values):
            color = palette[chain % len(palette)]
            trace.plot(
                it,
                series,
                color=color,
                lw=0.85,
                alpha=0.85,
                label=f"Chain {chain + 1}",
                marker="." if len(it) < 5 else None,
            )
            hist.hist(kept[chain], bins=bins, density=True, color=color, alpha=0.3)
            hist.axvline(np.median(kept[chain]), color=color, lw=1.4)
        if name in traces and cfg.burn_in:
            trace.axvspan(0.5, cfg.burn_in + 0.5, color="#8795a5", alpha=0.2)
        if name in ("ate", "relative_risk"):
            trace.axhline(float(name == "relative_risk"), ls="--", color="#51616C", lw=0.9)
        if i == 0:
            trace.legend(ncols=min(4, cfg.n_chains), loc="upper right", fontsize=8)
            hist.set_title("Retained draws and medians", fontsize=10, loc="left")
        trace.set_title(
            labels.get(name, name.replace("_", " ").capitalize()), loc="left", fontsize=10
        )
        if counts:
            if np.ptp(values) == 0:
                trace.set_ylim(values.min() - 0.5, values.max() + 0.5)
            trace.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
            hist.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=1))
        for ax in (trace, hist):
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", color="#DAE4EA", lw=0.5)
            ax.tick_params(labelsize=8)
        hist.set_yticks([])
    axes[-1, 0].set_xlabel("Gibbs iteration   ·   grey region shows burn-in")
    axes[-1, 1].set_xlabel("Posterior value")
    return fig
