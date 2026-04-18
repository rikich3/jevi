"""
Work-cycle confidence scoring for idle segments.

High score (→1): operator is performing regular dig-swing-dump cycles around
                 this idle period → short, structured pause.
Low score (→0):  no regular pattern detected → suspicious idle time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _periodicity(gyro: np.ndarray, sr: float) -> float:
    """Normalised autocorrelation peak in the 5-45 s cycle-time window → [0, 1]."""
    n = len(gyro)
    if n < 30:
        return 0.0
    s = gyro - gyro.mean()
    std = s.std()
    if std < 1e-8:
        return 0.0
    s /= std
    ac = np.correlate(s, s, mode="full")[n - 1:]
    ac = ac / ac[0]
    lo, hi = int(5 * sr), min(int(45 * sr), n // 2)
    return float(np.clip(ac[lo:hi].max(), 0.0, 1.0)) if lo < hi else 0.0


def _activity_fraction(ctx: pd.DataFrame, acc_thr: float, gyro_thr: float) -> float:
    """Fraction of samples in context window that are clearly active."""
    active = (ctx["acc_net"] > acc_thr) | (ctx["gyro_mag"] > gyro_thr)
    return float(active.mean())


def score_segments(
    segments: list[dict],
    imu: pd.DataFrame,
    window_s: float = 90.0,
) -> list[float]:
    """Return one confidence score per idle segment (0 = not working, 1 = working)."""
    t_max = float(imu["time_s"].iloc[-1])
    acc_thr = float(imu["acc_net"].quantile(0.55))
    gyro_thr = float(imu["gyro_mag"].quantile(0.55))
    scores: list[float] = []

    for seg in segments:
        t0, t1 = seg["tiempo_inicio_s"], seg["tiempo_fin_s"]
        ctx = imu[
            (imu["time_s"] >= max(0.0, t0 - window_s / 2))
            & (imu["time_s"] <= min(t_max, t1 + window_s / 2))
        ]
        if len(ctx) < 20:
            scores.append(0.5)
            continue

        dur = float(ctx["time_s"].iloc[-1] - ctx["time_s"].iloc[0]) + 1e-8
        sr = len(ctx) / dur

        period   = _periodicity(ctx["gyro_mag"].values, sr)
        activity = _activity_fraction(ctx, acc_thr, gyro_thr)
        # Short idles near productive work get a bonus; very long idles are penalised
        idle_dur = t1 - t0
        brevity  = float(np.clip(1.0 - idle_dur / 120.0, 0.0, 1.0))

        conf = 0.45 * period + 0.35 * activity + 0.20 * brevity
        scores.append(float(np.clip(conf, 0.0, 1.0)))

    return scores
