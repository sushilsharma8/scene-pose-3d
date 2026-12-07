"""Plot an estimated trajectory against ground truth after alignment."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_trajectory_plot(
    path: Path,
    ground_truth: np.ndarray,
    series: dict[str, np.ndarray],
    title: str,
    note: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4))
    planes = ((0, 1, "x (m)", "y (m)", "top view"), (0, 2, "x (m)", "z (m)", "side view"))
    colors = ("#0077b6", "#fb8500", "#6a4c93")
    for ax, (a, b, xlabel, ylabel, plane_title) in zip(axes, planes):
        ax.plot(
            ground_truth[:, a],
            ground_truth[:, b],
            color="#222222",
            linestyle="--",
            linewidth=1.4,
            label="ground truth",
        )
        for (name, points), color in zip(series.items(), colors):
            ax.plot(points[:, a], points[:, b], color=color, linewidth=1.5, label=name)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(plane_title)
        ax.grid(True, color="#dddddd", linewidth=0.6)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.94))
    fig.text(0.5, 0.015, note, ha="center", fontsize=8, color="#444444")
    fig.savefig(path, dpi=140)
    plt.close(fig)
