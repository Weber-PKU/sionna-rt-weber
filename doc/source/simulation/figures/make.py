"""Draw the figures of this manual.

    python make.py <run folder of the tutorial "A moving scene">
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "src"))
BLUE, ORANGE, AQUA, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "text.color": INK,
                     "axes.axisbelow": True, "lines.solid_capstyle": "round"})


def walk(folder):
    """Path gain and the channel of one antenna, for the walking and the cycling user."""
    from sionna.rt.sim.data import Run
    run = Run.open(folder)
    t, curves = run.times_ms, run.curves()
    fig, (top, low) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, height_ratios=(1, 1.3), constrained_layout=True)
    for k, (colour, who) in enumerate(((BLUE, "user 0, walking, in the shadow"), (ORANGE, "user 1, cycling, line of sight"))):
        top.plot(t, 10 * np.log10(curves["power_v"][k]), color=colour, lw=2, label=who)
        low.plot(t, 20 * np.log10(np.abs(run.channel(k, t.tolist())[:, 0, 0, 0])), color=colour, lw=2)
    top.set_ylabel("path gain (dB)")
    top.set_ylim(-95, -70)
    top.legend(frameon=False, loc="upper right", ncols=2, bbox_to_anchor=(1, 1.22), labelcolor=INK)
    low.set_ylabel("one antenna, one frequency (dB)")
    low.set_xlabel("time (ms)")
    low.set_xlim(t[0], t[-1])
    fig.savefig(HERE / "walk.png", dpi=150)


def launch_and_solve():
    """Rays find what a path is, now and then; where it runs is computed at every step."""
    fig, (place, time) = plt.subplots(1, 2, figsize=(9.6, 3.7), width_ratios=(1, 1.45), constrained_layout=True)
    _place(place)
    _time(time)
    fig.savefig(HERE / "launch_and_solve.png", dpi=150)


def _place(ax):
    """One chain at three moments: the reflection point slides along the wall as the user walks."""
    station, wall = np.array([0.0, 2.2]), 4.0
    ax.fill_between([0.3, 9.7], wall, wall + 0.35, color=GRID, lw=0)
    ax.text(5, wall + 0.55, "wall", ha="center", va="bottom", color=SOFT)
    for x, strength in ((5.2, 0.35), (6.8, 0.6), (8.4, 1.0)):
        user = np.array([x, 0.3])
        at = station + (user - station) * np.array([1, 0]) * (wall - station[1]) / (2 * wall - station[1] - user[1])
        ax.plot([station[0], at[0], user[0]], [station[1], wall, user[1]], color=BLUE, lw=2, alpha=strength)
        ax.plot(*user, "o", ms=9, color=INK, alpha=strength)
    ax.plot(*station, "s", ms=10, color=INK)
    ax.text(0, 1.6, "station", ha="center", va="top")
    ax.annotate("", (9.5, -0.35), (4.6, -0.35), arrowprops={"arrowstyle": "->", "color": SOFT})
    ax.text(7.05, -0.55, "user walks", ha="center", va="top", color=SOFT)
    ax.set_title("One chain: station, wall, user", fontsize=10.5, loc="left")
    ax.set(xlim=(-1.2, 10), ylim=(-1.3, 5.2))
    ax.axis("off")


def _time(ax):
    """Launches every 10 ms, solutions every 1 ms, and paths that come and go in between."""
    rays, steps = np.arange(0, 41, 10), np.arange(0, 41)
    ax.vlines(rays, 3.72, 4.28, color=ORANGE, lw=2.5)
    ax.plot(steps, np.full(41, 3.0), "|", ms=9, mew=1.6, color=BLUE)
    for y, name, spans in ((2.0, "line of sight", ((0, 22), (31, 40))), (1.35, "off the wall", ((0, 40),)), (0.7, "around the corner", ((14, 40),))):
        for a, b in spans:
            ax.plot([a, b], [y, y], color=BLUE, lw=6, solid_capstyle="butt")
        ax.text(-1.2, y, name, ha="right", va="center", color=SOFT)
    ax.text(26.5, 2.28, "a car passes", ha="center", va="bottom", fontsize=9, color=SOFT)
    ax.text(13.6, 0.36, "appears at 14 ms", ha="left", va="top", fontsize=9, color=SOFT)
    ax.text(-1.2, 4.0, "launch rays:\nwhich chains exist?", ha="right", va="center")
    ax.text(-1.2, 3.0, "solve every chain:\nwhere, how strong?", ha="right", va="center")
    ax.set_title("Launches find chains, solutions follow them", fontsize=10.5, loc="left")
    ax.set(xlim=(-1, 41), ylim=(-0.1, 4.6), yticks=[], xticks=rays, xlabel="time (ms)")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)


if __name__ == "__main__":
    launch_and_solve()
    walk(sys.argv[1])
