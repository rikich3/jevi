"""
Clasificador de 3 estados para eventos detectados en el ciclo de trabajo EX-5600.

INACTIVIDAD_JUSTIFICADA  : pala detenida por causa externa (camión no listo, etc.)
INACTIVIDAD_INJUSTIFICADA: pala detenida sin razón aparente
ACTIVIDAD_CONTRAPRODUCENTE: pala en movimiento pero fuera del ciclo productivo
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Definición de estados ──────────────────────────────────────────────────────
STATES: dict[str, dict] = {
    "INACTIVIDAD_JUSTIFICADA":   {"color": "#d29922", "icon": "⏸", "label": "Inactividad Justificada"},
    "INACTIVIDAD_INJUSTIFICADA": {"color": "#f85149", "icon": "⚠",  "label": "Inactividad Injustificada"},
    "ACTIVIDAD_CONTRAPRODUCENTE":{"color": "#bc8cff", "icon": "↯",  "label": "Actividad Contraproducente"},
}

# Umbral de calibración: midpoint entre pre-gyro_mean de idle justificada (9.4)
# e injustificada (12.0) calibrado con los ground-truth del video.
_GYRO_PRE_THR = 10.5


def classify_idle(seg: dict, imu: pd.DataFrame) -> str:
    """
    INJUSTIFICADA si la pala venía girando activamente justo antes de detenerse
    (típicamente esperando al camión minero que no estaba en posición).
    JUSTIFICADA si el movimiento previo era moderado (pausa natural o externa).

    Calibrado contra:
      · 2:40-2:46  → INJUSTIFICADA  (pre-gyro_mean ≈ 12.0 deg/s)
      · 4:53-5:10  → JUSTIFICADA    (pre-gyro_mean ≈  9.4 deg/s)
    """
    t0 = seg["tiempo_inicio_s"]
    pre = imu[(imu["time_s"] >= t0 - 15) & (imu["time_s"] < t0)]
    if len(pre) < 5:
        return "INACTIVIDAD_INJUSTIFICADA"
    return (
        "INACTIVIDAD_INJUSTIFICADA"
        if pre["gyro_mag"].mean() > _GYRO_PRE_THR
        else "INACTIVIDAD_JUSTIFICADA"
    )


def _periodicity(gyro: np.ndarray, sr: float, min_lag=10.0, max_lag=40.0) -> float:
    """Pico de autocorrelación en el rango de duración de ciclo esperado → [0, 1]."""
    n = len(gyro)
    if n < 30:
        return 0.0
    s = gyro - gyro.mean()
    if s.std() < 1e-8:
        return 0.0
    s /= s.std()
    ac = np.correlate(s, s, mode="full")[n - 1:]
    ac /= ac[0]
    lo, hi = int(min_lag * sr), min(int(max_lag * sr), n // 2)
    return float(np.clip(ac[lo:hi].max(), 0.0, 1.0)) if lo < hi else 0.0


def detect_contraproductive(
    imu: pd.DataFrame,
    idle_segs: list[dict],
    min_duration_s: float = 180.0,
    periodicity_thr: float = 0.15,
    active_gyro_thr: float = 10.0,
) -> list[dict]:
    """
    Detecta períodos activos donde la máquina se mueve pero no sigue el ciclo
    productivo (excavación → giro → descarga).

    Criterio: segmento activo ≥ min_duration_s donde la autocorrelación del
    gyro_mag no muestra ningún patrón periódico (pala moviéndose sin ciclo).
    """
    t_max = float(imu["time_s"].iloc[-1])

    # Construir intervalos "no-idle"
    idle_ranges = sorted((s["tiempo_inicio_s"], s["tiempo_fin_s"]) for s in idle_segs)
    boundaries = [0.0] + [t for pair in idle_ranges for t in pair] + [t_max]
    active_intervals: list[tuple[float, float]] = [
        (boundaries[i], boundaries[i + 1])
        for i in range(0, len(boundaries) - 1, 2)
        if boundaries[i + 1] - boundaries[i] >= min_duration_s
    ]

    events: list[dict] = []
    for t0, t1 in active_intervals:
        ctx = imu[(imu["time_s"] >= t0) & (imu["time_s"] <= t1)]
        if len(ctx) < 30:
            continue
        dur = float(ctx["time_s"].iloc[-1] - ctx["time_s"].iloc[0]) + 1e-8
        sr  = len(ctx) / dur

        # Sólo marcar si la máquina efectivamente se mueve (no es otra parada)
        if ctx["gyro_mag"].mean() < active_gyro_thr:
            continue

        p = _periodicity(ctx["gyro_mag"].values, sr)
        if p < periodicity_thr:
            events.append({
                "estado": "ACTIVIDAD_CONTRAPRODUCENTE",
                "tiempo_inicio_s": round(t0, 3),
                "tiempo_fin_s":    round(t1, 3),
                "duracion_s":      round(t1 - t0, 3),
                # Incluir timestamp_s aproximado para compatibilidad
                "timestamp_inicio": float(imu.loc[imu["time_s"] >= t0, "timestamp_s"].iloc[0]),
                "timestamp_fin":    float(imu.loc[imu["time_s"] <= t1, "timestamp_s"].iloc[-1]),
                "periodicity":     round(p, 3),
            })
    return events
