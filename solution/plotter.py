"""Optional: timeline plot saved to outputs/timeline.png."""

from pathlib import Path
from typing import List, Dict

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

STATE_COLORS = {
    "IDLE": "#b0bec5",
    "EXCAVATING": "#ef5350",
    "SWINGING": "#42a5f5",
    "DUMPING": "#66bb6a",
    "FACE_CHANGE": "#ffa726",
}


def save_timeline(df: pd.DataFrame, segments: List[Dict], output_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    t = df["time_s"]

    axes[0].plot(t, df["acc_net_smooth"], lw=0.8, color="#e53935")
    axes[0].set_ylabel("Acc neta (m/s²)")
    axes[0].set_title("Análisis IMU – Pala Hitachi EX-5600")

    axes[1].plot(t, df["gyro_mag_smooth"], lw=0.8, color="#1e88e5")
    axes[1].set_ylabel("Vel. angular (deg/s)")

    # State timeline
    for seg in segments:
        axes[2].barh(
            0,
            seg["duration_s"],
            left=seg["start_s"],
            height=0.6,
            color=STATE_COLORS.get(seg["state"], "#ccc"),
            edgecolor="none",
        )
    axes[2].set_yticks([])
    axes[2].set_ylabel("Estado")
    axes[2].set_xlabel("Tiempo (s)")

    legend = [mpatches.Patch(color=c, label=s) for s, c in STATE_COLORS.items()]
    axes[2].legend(handles=legend, loc="upper right", fontsize=7, ncol=5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  → {output_path}")
