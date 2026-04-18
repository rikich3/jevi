"""State-machine classifier and cycle counter for EX-5600 shovel operations."""

from typing import Dict, List

import pandas as pd


# Ordered so the pattern EXCAVATING → SWINGING → DUMPING can be scanned
STATES = ("IDLE", "EXCAVATING", "SWINGING", "DUMPING", "FACE_CHANGE")
FULL_CYCLE = ["EXCAVATING", "SWINGING", "DUMPING"]


def _classify(acc: float, gyro: float, thresholds: dict, prev: str) -> str:
    high_gyro = gyro > thresholds["gyro_active"]
    high_acc = acc > thresholds["acc_active"]
    low_gyro = gyro < thresholds["gyro_idle"]
    low_acc = acc < thresholds["acc_idle"]

    if low_acc and low_gyro:
        return "IDLE"
    if high_gyro:
        return "SWINGING"
    if high_acc and low_gyro:
        # Distinguish dump (deceleration after swing) from dig
        return "DUMPING" if prev == "SWINGING" else "EXCAVATING"
    # Moderate activity: repositioning / face change
    return "FACE_CHANGE"


def assign_states(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    states: List[str] = []
    prev = "IDLE"
    for _, row in df[["acc_net_smooth", "gyro_mag_smooth"]].iterrows():
        s = _classify(row["acc_net_smooth"], row["gyro_mag_smooth"], thresholds, prev)
        states.append(s)
        prev = s
    df = df.copy()
    df["state"] = states
    return df


def build_segments(df: pd.DataFrame) -> List[Dict]:
    """Group consecutive identical states into time-stamped segments."""
    states = df["state"].tolist()
    times = df["time_s"].tolist()

    segments: List[Dict] = []
    i = 0
    while i < len(states):
        j = i + 1
        while j < len(states) and states[j] == states[i]:
            j += 1
        segments.append(
            {
                "state": states[i],
                "start_s": times[i],
                "end_s": times[j - 1],
                "duration_s": times[j - 1] - times[i],
            }
        )
        i = j
    return segments


def merge_short_segments(segments: List[Dict], min_duration: float = 2.0) -> List[Dict]:
    """Absorb segments shorter than min_duration into their predecessor."""
    changed = True
    while changed:
        changed = False
        result: List[Dict] = []
        for seg in segments:
            if seg["duration_s"] < min_duration and result:
                prev = result[-1]
                prev["end_s"] = seg["end_s"]
                prev["duration_s"] = prev["end_s"] - prev["start_s"]
                changed = True
            else:
                result.append(dict(seg))
        segments = result
    return segments


def count_cycles(segments: List[Dict]) -> int:
    """Count complete EX-5600 work cycles: EXCAVATING → SWINGING → DUMPING."""
    seq = [s["state"] for s in segments]
    return sum(
        1
        for i in range(len(seq) - len(FULL_CYCLE) + 1)
        if seq[i : i + len(FULL_CYCLE)] == FULL_CYCLE
    )
