"""
Detecta segmentos INACTIVOS en datos IMU de la pala Hitachi EX-5600.

Uso:
    python solution/idle_detector.py
    python solution/idle_detector.py --csv inputs/imu/imu_data.csv --acc-threshold 2.0 --gyro-threshold 15.0
    python solution/idle_detector.py --output outputs/idle_report.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    t0 = df["timestamp_s"].iloc[0]
    df["time_s"] = (df["timestamp_s"] - t0) / 1e9
    return df


def compute_magnitudes(df: pd.DataFrame) -> pd.DataFrame:
    """
    acc_net: magnitud de la aceleración dinámica (gravity removida via mediana móvil).
    gyro_mag: magnitud de la velocidad angular.
    """
    window = 150  # ~15 s a ≈10 Hz — captura la componente estática (gravedad)
    for axis in ("ax", "ay", "az"):
        df[f"{axis}_g"] = df[axis].rolling(window, center=True, min_periods=1).median()

    df["acc_net"] = np.sqrt(
        (df["ax"] - df["ax_g"]) ** 2
        + (df["ay"] - df["ay_g"]) ** 2
        + (df["az"] - df["az_g"]) ** 2
    )
    df["gyro_mag"] = np.sqrt(df["gx"] ** 2 + df["gy"] ** 2 + df["gz"] ** 2)
    return df


def label_idle(df: pd.DataFrame, acc_threshold: float, gyro_threshold: float) -> pd.DataFrame:
    """Marca INACTIVO cuando acc_net < acc_threshold Y gyro_mag < gyro_threshold."""
    df["label"] = "ACTIVO"
    mask = (df["acc_net"] < acc_threshold) & (df["gyro_mag"] < gyro_threshold)
    df.loc[mask, "label"] = "INACTIVO"
    return df


def extract_idle_segments(df: pd.DataFrame, min_duration: float = 1.5) -> list[dict]:
    """Agrupa filas INACTIVO contiguas; descarta segmentos más cortos que min_duration."""
    segments = []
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

    if in_idle:  # segmento hasta el final del archivo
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


def build_report(segments: list[dict], total_duration_s: float, thresholds: dict) -> dict:
    total_idle_s = sum(s["duracion_s"] for s in segments)
    return {
        "umbrales": thresholds,
        "duracion_total_s": round(total_duration_s, 3),
        "total_inactivo_s": round(total_idle_s, 3),
        "porcentaje_inactivo": round(100.0 * total_idle_s / total_duration_s, 2)
        if total_duration_s
        else 0.0,
        "num_segmentos_inactivos": len(segments),
        "segmentos": segments,
    }


def main():
    parser = argparse.ArgumentParser(description="Detector de inactividad IMU – EX-5600")
    parser.add_argument(
        "--csv",
        default="inputs/imu/imu_data.csv",
        help="Ruta al archivo CSV de IMU",
    )
    parser.add_argument(
        "--acc-threshold",
        type=float,
        default=2.0,
        help="Umbral de aceleración neta (m/s²) bajo el cual se considera inactivo",
    )
    parser.add_argument(
        "--gyro-threshold",
        type=float,
        default=15.0,
        help="Umbral de velocidad angular (deg/s) bajo el cual se considera inactivo",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=1.5,
        help="Duración mínima (s) para considerar un segmento como inactividad real",
    )
    parser.add_argument(
        "--output",
        default="outputs/idle_report.json",
        help="Ruta del archivo JSON de salida",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_path = Path(args.output)

    print(f"Cargando {csv_path}...")
    df = load_csv(csv_path)

    print("Calculando magnitudes...")
    df = compute_magnitudes(df)

    print(
        f"Etiquetando segmentos inactivos "
        f"(acc_net < {args.acc_threshold} m/s²  &  gyro_mag < {args.gyro_threshold} deg/s)..."
    )
    df = label_idle(df, args.acc_threshold, args.gyro_threshold)

    segments = extract_idle_segments(df, min_duration=args.min_duration)
    total_s = df["time_s"].iloc[-1]

    report = build_report(
        segments,
        total_s,
        thresholds={
            "acc_threshold_m_s2": args.acc_threshold,
            "gyro_threshold_deg_s": args.gyro_threshold,
            "min_segment_duration_s": args.min_duration,
        },
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    print(f"\nResultados:")
    print(f"  Duración total:      {report['duracion_total_s']:.1f} s")
    print(f"  Tiempo inactivo:     {report['total_inactivo_s']:.1f} s  ({report['porcentaje_inactivo']:.1f}%)")
    print(f"  Segmentos inactivos: {report['num_segmentos_inactivos']}")
    print(f"\nReporte guardado en: {out_path}")


if __name__ == "__main__":
    main()
