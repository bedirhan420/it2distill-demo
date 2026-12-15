"""Figure generation (matplotlib only; one function per figure; headless-safe)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_membership_functions(model, names, path: Path, x_range=(-3.0, 3.0), n_grid: int = 200) -> None:
    """One panel per input: every rule's membership function in RAW units (IT2: lower/upper + FOU band)."""
    import torch
    plt = _plt()
    d = len(names.features)
    grid = torch.linspace(x_range[0], x_range[1], n_grid).unsqueeze(1).repeat(1, d)    # standardised units
    with torch.no_grad():
        out = model.fuzzify(grid)
    lo, up = out.lower.numpy(), out.upper.numpy()                                       # (G, R, D)
    raw = (grid * model.x_std + model.x_mean).numpy()
    fig, axes = plt.subplots(1, d, figsize=(3.2 * d, 2.8), squeeze=False)
    for j, ax in enumerate(axes[0]):
        for r in range(lo.shape[1]):
            line, = ax.plot(raw[:, j], up[:, r, j], lw=1.2)
            if model.fuzzify.mf.is_interval:
                ax.fill_between(raw[:, j], lo[:, r, j], up[:, r, j], alpha=0.15, color=line.get_color())
        ax.set_title(names.features[j], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("value")
    axes[0][0].set_ylabel("membership")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pareto(df, path: Path) -> None:
    """df columns: method, n_rules, fidelity, ret, total_conditions (already averaged over seeds)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for method, g in df.groupby("method"):
        g = g.sort_values("n_rules")
        axes[0].plot(g.n_rules, g.fidelity, marker="o", label=method)
        axes[1].plot(g.n_rules, g.ret, marker="o", label=method)
        axes[2].plot(g["total_terms"] if "total_terms" in g else g.total_conditions, g.fidelity, marker="o", label=method)
    axes[0].set(xlabel="# rules (tree: # leaves)", ylabel="fidelity (clean, test)", xscale="log", title="Fidelity vs size")
    axes[1].set(xlabel="# rules (tree: # leaves)", ylabel="return (clean, on-policy)", xscale="log", title="Return vs size")
    axes[2].set(xlabel="total terms (conditions + linear coefficients)", ylabel="fidelity (clean, test)", xscale="log", title="Fidelity vs readability cost")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_noise_curves(summary, path: Path, ylabel: str = "normalised return") -> None:
    """summary columns: group, sigma, mean, std."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for group, g in summary.groupby("group"):
        g = g.sort_values("sigma")
        ax.plot(g.sigma, g["mean"], marker="o", label=group)
        ax.fill_between(g.sigma, g["mean"] - g["std"].fillna(0), g["mean"] + g["std"].fillna(0), alpha=0.15)
    ax.set(xlabel="observation noise (sigma, relative to state std)", ylabel=ylabel,
           title="Return under observation noise")
    ax.axhline(1.0, color="grey", lw=0.6, ls="--")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
