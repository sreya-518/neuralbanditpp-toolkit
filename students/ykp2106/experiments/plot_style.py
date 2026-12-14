"""Shared figure style: one entity -> one color across Figures 1-4, line style / marker as a second channel.

Colors are categorical slots validated on a light surface; single-LLM references and the mix line share one
neutral dark gray (they are marked by marker shape and direct labels), Oracle is ink.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID, AXIS = "#0b0b0b", "#6b6a64", "#e1e0d9", "#c3c2b7"
BLUE, PINK, AQUA, YELLOW, ORANGE, GRAY, DARK = "#2a78d6", "#e87ba4", "#1baf7a", "#eda100", "#eb6834", "#8a8984", "#4a4945"

_DASH, _DOTS, _DASHDOT, _SPARSE, _LONG = "-", (0, (1, 2)), (0, (8, 2, 2, 2)), (0, (3, 2, 1, 2)), (0, (6, 3))

METHOD_STYLE: dict[str, dict] = {
    # Figure 1 (Covertype) algorithms
    "random": dict(color=GRAY, ls=_DOTS, marker="x", label="Random"),
    "banditron": dict(color=ORANGE, ls=_LONG, marker="v", label="Banditron"),
    "linucb": dict(color=AQUA, ls=_SPARSE, marker="^", label="LinUCB"),
    "cts": dict(color=YELLOW, ls=(0, (1, 1.5)), marker="D", label="CTS"),
    "nb2": dict(color=BLUE, ls=_DASH, marker="s", label="NB2"),
    "nb3": dict(color=PINK, ls=_DASHDOT, marker="s", label="NB3"),
    # routing: single-LLM references, mix line, Oracle
    "always_cheap": dict(color=DARK, ls=_DASH, marker="v", label="Always Mistral-7B"),
    "always_mid": dict(color=DARK, ls=_DASH, marker="D", label="Always GPT-3.5"),
    "always_exp": dict(color=DARK, ls=_DASH, marker="^", label="Always GPT-4"),
    "mix": dict(color=DARK, ls=(0, (4, 3)), marker="", label="Mix of GPT-3.5 / GPT-4"),
    "oracle": dict(color=INK, ls=_DASH, marker="*", label="Oracle"),
    # routing: fixed-lambda context-aware NB2 (no budget controller), hollow markers
    "ca_nb2_fixed_0.25": dict(color=BLUE, ls=_DASH, marker="o", label="fixed λ=0.25"),
    "ca_nb2_fixed_0.5": dict(color=BLUE, ls=_DASH, marker="o", label="fixed λ=0.5"),
    "ca_nb2_fixed_1.0": dict(color=BLUE, ls=_DASH, marker="o", label="fixed λ=1"),
    # routing: the four budget routers
    "ca_nb2": dict(color=BLUE, ls=_DASH, marker="o", label="CA-NB2"),
    "ca_nb3": dict(color=PINK, ls=_DASHDOT, marker="o", label="CA-NB3"),
    "ca_linucb": dict(color=AQUA, ls=_SPARSE, marker="o", label="CA-LinUCB"),
    "ca_lints": dict(color=YELLOW, ls=(0, (1, 1.5)), marker="o", label="CA-LinTS"),
}


def apply_rc(font_size: float = 8.0) -> None:
    plt.rcParams.update({"font.size": font_size, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans",
                         "axes.titlesize": font_size, "xtick.labelsize": font_size - 0.5,
                         "ytick.labelsize": font_size - 0.5, "pdf.fonttype": 42})


def style_axes(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, out_base: Path) -> list[Path]:
    """Write out_base.png (dpi 200) and out_base.pdf on a white background; returns [png, pdf]."""
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    paths = [out_base.with_suffix(".png"), out_base.with_suffix(".pdf")]
    fig.savefig(paths[0], dpi=200, facecolor="white")
    fig.savefig(paths[1], facecolor="white", metadata={"CreationDate": None})  # no timestamp: reruns are byte-identical
    plt.close(fig)
    return paths
