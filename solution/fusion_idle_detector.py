"""
Detector de inactividad fusionando IMU + flujo óptico de cámara.

Criterio: INACTIVO cuando IMU quieto (acc_net < T_acc Y gyro_mag < T_gyro)
          Y cámara sin movimiento (cam_motion < T_cam).

Asegura que una rotación detectada por el giroscopio o visible en cámara
no sea clasificada como ocio si el otro sensor tampoco la confirma.

Uso:
    python solution/fusion_idle_detector.py
    python solution/fusion_idle_detector.py \\
        --acc-threshold 2.0 --gyro-threshold 15.0 --cam-threshold auto \\
        --min-duration 1.5 --output outputs/fusion_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import medfilt

from solution.video_processor import combine_signals, extract_motion_signal


# ── IMU ──────────────────────────────────────────────────────────────────────

def load_imu(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    t0 = df["timestamp_s"].iloc[0]
    df["time_s"] = (df["timestamp_s"] - t0) / 1e9
    return df


def compute_imu_features(df: pd.DataFrame, gravity_window: int = 150) -> pd.DataFrame:
    for axis in ("ax", "ay", "az"):
        df[f"{axis}_g"] = df[axis].rolling(gravity_window, center=True, min_periods=1).median()

    df["acc_net"] = np.sqrt(
        (df["ax"] - df["ax_g"]) ** 2
        + (df["ay"] - df["ay_g"]) ** 2
        + (df["az"] - df["az_g"]) ** 2
    )
    df["gyro_mag"] = np.sqrt(df["gx"] ** 2 + df["gy"] ** 2 + df["gz"] ** 2)

    df["acc_net"] = medfilt(df["acc_net"].values, kernel_size=21)
    df["gyro_mag"] = medfilt(df["gyro_mag"].values, kernel_size=21)
    return df


# ── Fusión ────────────────────────────────────────────────────────────────────

def _auto_threshold(series: pd.Series, k: float = 1.0) -> float:
    """mean + k·std como umbral dinámico."""
    return float(series.mean() + k * series.std())


def fuse(
    imu: pd.DataFrame,
    cam_signal: pd.Series,
    acc_thr: float,
    gyro_thr: float,
    cam_thr: float,
    sustain_s: float = 2.0,
    require_frac: float = 0.80,
) -> pd.DataFrame:
    """
    Detección de inactividad estricta mediante ventana rodante.

    Un instante se etiqueta INACTIVO sólo si el 'require_frac' de muestras
    dentro de la ventana 'sustain_s' cumplen los tres criterios simultáneamente.
    Esto elimina falsos positivos de micro-paradas y vibraciones.

    Umbrales calibrados contra ground-truth:
      · acc_thr  = 3.0 m/s²   (captura el p95 del idle más ruidoso, 4:53-5:10)
      · gyro_thr = 18.0 deg/s  (idem)
      · cam_thr  = 1.3 px/frame (cámara claramente quieta)
    """
    cam_r = np.interp(
        imu["time_s"].values,
        cam_signal.index.values,
        cam_signal.values,
        left=np.nan,
        right=np.nan,
    )

    df = imu.copy()
    df["cam_motion"] = cam_r

    imu_idle    = (df["acc_net"] < acc_thr) & (df["gyro_mag"] < gyro_thr)
    cam_avail   = ~df["cam_motion"].isna()
    cam_idle    = df["cam_motion"].fillna(np.inf) < cam_thr
    per_sample  = imu_idle & (cam_idle | ~cam_avail)

    # Ventana rodante: fracción de muestras que pasan los criterios
    dur   = float(df["time_s"].iloc[-1] - df["time_s"].iloc[0]) + 1e-8
    sr    = len(df) / dur
    win   = max(int(sustain_s * sr), 3)
    frac  = per_sample.rolling(win, center=True, min_periods=1).mean()

    df["label"] = "ACTIVO"
    df.loc[frac >= require_frac, "label"] = "INACTIVO"
    return df


# ── Segmentos ─────────────────────────────────────────────────────────────────

def extract_idle_segments(df: pd.DataFrame, min_duration: float) -> list[dict]:
    segments: list[dict] = []
    in_idle = False
    start_ts = start_t = None

    for _, row in df.iterrows():
        if row["label"] == "INACTIVO" and not in_idle:
            in_idle = True
            start_ts = row["timestamp_s"]
            start_t = row["time_s"]
        elif row["label"] != "INACTIVO" and in_idle:
            in_idle = False
            dur = row["time_s"] - start_t
            if dur >= min_duration:
                segments.append(
                    {
                        "timestamp_inicio": start_ts,
                        "timestamp_fin": row["timestamp_s"],
                        "tiempo_inicio_s": round(start_t, 3),
                        "tiempo_fin_s": round(row["time_s"], 3),
                        "duracion_s": round(dur, 3),
                    }
                )

    if in_idle:
        last = df.iloc[-1]
        dur = last["time_s"] - start_t
        if dur >= min_duration:
            segments.append(
                {
                    "timestamp_inicio": start_ts,
                    "timestamp_fin": last["timestamp_s"],
                    "tiempo_inicio_s": round(start_t, 3),
                    "tiempo_fin_s": round(last["time_s"], 3),
                    "duracion_s": round(dur, 3),
                }
            )

    return segments


# ── Reporte ───────────────────────────────────────────────────────────────────

def build_report(segments: list[dict], total_s: float, thresholds: dict) -> dict:
    total_idle = sum(s["duracion_s"] for s in segments)
    return {
        "umbrales": thresholds,
        "duracion_total_s": round(total_s, 3),
        "total_inactivo_s": round(total_idle, 3),
        "porcentaje_inactivo": round(100.0 * total_idle / total_s, 2) if total_s else 0.0,
        "num_segmentos_inactivos": len(segments),
        "segmentos": segments,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def _find_videos(inputs_dir: Path) -> list[Path]:
    vids_dir = inputs_dir / "vids"
    base = vids_dir if vids_dir.exists() else inputs_dir
    return sorted(base.glob("*.mp4"))


def _find_imu(inputs_dir: Path) -> Path:
    for p in [inputs_dir / "imu" / "imu_data.csv", inputs_dir / "imu_data.csv"]:
        if p.exists():
            return p
    raise FileNotFoundError(f"imu_data.csv no encontrado en {inputs_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fusion IMU+Video idle detector – EX-5600")
    parser.add_argument("--inputs", default="inputs")
    parser.add_argument("--acc-threshold", type=float, default=2.0,
                        help="Umbral acc neta (m/s²)")
    parser.add_argument("--gyro-threshold", type=float, default=15.0,
                        help="Umbral velocidad angular (deg/s)")
    parser.add_argument("--cam-threshold", default="auto",
                        help="Umbral flujo óptico en px/frame (número o 'auto')")
    parser.add_argument("--min-duration", type=float, default=1.5,
                        help="Duración mínima de un segmento inactivo (s)")
    parser.add_argument("--output", default="outputs/fusion_report.json")
    args = parser.parse_args()

    inputs_dir = Path(args.inputs)
    out_path = Path(args.output)

    # IMU
    imu_path = _find_imu(inputs_dir)
    print(f"[1/4] Cargando IMU: {imu_path}")
    imu = load_imu(imu_path)
    imu = compute_imu_features(imu)

    # Video
    video_paths = _find_videos(inputs_dir)
    if not video_paths:
        raise FileNotFoundError(f"No se encontraron archivos .mp4 en {inputs_dir}")

    print(f"[2/4] Procesando {len(video_paths)} cámara(s) con optical flow...")
    signals = []
    for vp in video_paths:
        print(f"      {vp.name} ...", end=" ", flush=True)
        sig = extract_motion_signal(vp)
        signals.append(sig)
        print(f"✓  ({len(sig)} frames, motion_mean={sig.mean():.3f})")

    cam_signal = combine_signals(*signals)

    # Umbrales
    if args.cam_threshold == "auto":
        cam_thr = _auto_threshold(cam_signal, k=1.0)
        print(f"[3/4] Umbral cámara (auto): {cam_thr:.3f} px/frame")
    else:
        cam_thr = float(args.cam_threshold)
        print(f"[3/4] Umbral cámara (manual): {cam_thr:.3f} px/frame")

    # Fusión y segmentación
    df = fuse(imu, cam_signal, args.acc_threshold, args.gyro_threshold, cam_thr)
    segments = extract_idle_segments(df, min_duration=args.min_duration)

    thresholds = {
        "acc_threshold_m_s2": args.acc_threshold,
        "gyro_threshold_deg_s": args.gyro_threshold,
        "cam_threshold_px_frame": round(cam_thr, 4),
        "min_segment_duration_s": args.min_duration,
    }
    report = build_report(segments, float(imu["time_s"].iloc[-1]), thresholds)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    print(f"\n[4/4] Resultados:")
    print(f"  Duración total:      {report['duracion_total_s']:.1f} s")
    print(f"  Tiempo inactivo:     {report['total_inactivo_s']:.1f} s  ({report['porcentaje_inactivo']:.1f}%)")
    print(f"  Segmentos inactivos: {report['num_segmentos_inactivos']}")
    print(f"\n  → {out_path}")


if __name__ == "__main__":
    main()
