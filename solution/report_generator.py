"""Build and persist the productivity report."""

import json
from pathlib import Path
from typing import Dict, List


_USEFUL_STATES = {"EXCAVATING", "SWINGING", "DUMPING"}


def compute_metrics(segments: List[Dict], total_duration_s: float, num_cycles: int) -> dict:
    idle_s = sum(s["duration_s"] for s in segments if s["state"] == "IDLE")
    face_change_s = sum(s["duration_s"] for s in segments if s["state"] == "FACE_CHANGE")
    useful_s = sum(s["duration_s"] for s in segments if s["state"] in _USEFUL_STATES)

    # Operational Fluidity Index: ratio of useful work to total session time
    ofi = useful_s / total_duration_s if total_duration_s > 0 else 0.0

    state_breakdown: Dict[str, float] = {}
    for state in ("IDLE", "EXCAVATING", "SWINGING", "DUMPING", "FACE_CHANGE"):
        state_breakdown[state] = round(
            sum(s["duration_s"] for s in segments if s["state"] == state), 2
        )

    return {
        "total_duration_s": round(total_duration_s, 2),
        "idle_time_s": round(idle_s, 2),
        "idle_time_pct": round(100.0 * idle_s / total_duration_s, 2) if total_duration_s else 0.0,
        "face_change_time_s": round(face_change_s, 2),
        "useful_work_time_s": round(useful_s, 2),
        "num_cycles": num_cycles,
        "operational_fluidity_index": round(ofi, 4),
        "state_breakdown_s": state_breakdown,
    }


def save_report(metrics: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"  → {output_path}")
