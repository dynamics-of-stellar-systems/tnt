"""Rebuild the orbit-library figure with uv run python docs/plot_dithering.py."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from tnt.orbit_library.dithering import support_points

OUTPUT = Path(__file__).parent / "source" / "figures" / "orbit_dithering.svg"


def plot():
    """Project the same six-dimensional directions into both subspaces."""
    fig = Figure(figsize=(11, 7.8))
    ink = "#192e40"
    phi, theta = np.mgrid[0 : 2 * np.pi : 81j, 0 : np.pi : 61j]
    sphere = (np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), np.cos(theta))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "offset", ["#41418f", "#008b99", "#f09b31"]
    )
    for col, k in enumerate((12, 36, 72)):
        points = np.asarray(support_points(k))
        fraction = np.linalg.norm(points[:, :3], axis=1) ** 2
        left = 0.08 + col * 0.305
        fig.text(left + 0.15, 0.955, f"$K = {k}$", ha="center", color=ink, fontsize=18)
        for row, cloud in enumerate((points[:, :3], points[:, 3:])):
            bottom = 0.5 - row * 0.425
            ax = fig.add_axes(
                [left, bottom, 0.30, 0.43],
                projection="3d",
                proj_type="ortho",
                computed_zorder=False,
            )
            ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
            ax.set_box_aspect((1, 1, 1), zoom=1.37)
            ax.view_init(elev=21, azim=-53)
            ax.set_axis_off()
            ax.plot_wireframe(
                *sphere, rstride=5, cstride=5, color="#dbe4eb", linewidth=0.55
            )
            for i, axis in enumerate(np.eye(3)):
                ax.plot(
                    *np.outer([-1, (1.29, 1.55, 1.05)[i]], axis).T,
                    lw=0.85,
                    color="#91a5b4",
                )
                label = "xyz"[i]
                if row:
                    label = "v_" + label
                ax.text(
                    *(axis * (1.42, 1.73, 1.17)[i]),
                    r"$\Delta " + label + "$",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=ink,
                )
            ax.scatter(
                *cloud.T,
                c=fraction,
                cmap=cmap,
                vmin=0,
                vmax=1,
                s=54,
                edgecolor="white",
                linewidth=0.7,
                depthshade=False,
                zorder=3,
            )
            ax.scatter(
                0,
                0,
                0,
                marker="*",
                color="black",
                s=180,
                edgecolor="white",
                linewidth=0.8,
                zorder=4,
            )
    for y, title, scale in [(0.715, "Position", "r"), (0.29, "Velocity", "v")]:
        fig.text(
            0.059,
            y,
            title,
            ha="center",
            va="center",
            fontsize=15,
            color=ink,
            rotation=90,
            weight="bold",
        )
        fig.text(
            0.083,
            y,
            rf"in units of $\epsilon {scale}_c(E)$",
            ha="center",
            va="center",
            rotation=90,
            fontsize=11,
            color=ink,
        )
    fig.text(0.14, 0.035, "★  Original IC", va="center", fontsize=12)
    bar = fig.add_axes([0.49, 0.026, 0.22, 0.018])
    bar.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cmap)
    bar.set_axis_off()
    fig.text(
        0.48, 0.035, "Mostly velocity", ha="right", va="center", color=ink, fontsize=11
    )
    fig.text(0.72, 0.035, "Mostly position", va="center", color=ink, fontsize=11)
    return fig


if __name__ == "__main__":
    with mpl.rc_context({"svg.hashsalt": "tnt-dithering"}):
        plot().savefig(OUTPUT, metadata={"Date": None})
