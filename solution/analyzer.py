"""Main orchestrator for EX-5600 productivity analysis."""

from pathlib import Path

from solution.cycle_detector import assign_states, build_segments, count_cycles, merge_short_segments
from solution.imu_processor import compute_features, compute_thresholds, load_imu
from solution.plotter import save_timeline
from solution.report_generator import compute_metrics, save_report


def _find_imu(inputs_dir: Path) -> Path:
    candidates = [
        inputs_dir / "imu" / "imu_data.csv",
        inputs_dir / "imu_data.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"imu_data.csv not found under {inputs_dir}")


def run(inputs_dir: Path, outputs_dir: Path) -> dict:
    imu_path = _find_imu(inputs_dir)
    print(f"[1/5] Loading IMU data: {imu_path}")
    df = load_imu(imu_path)

    print("[2/5] Extracting features (gravity removal + smoothing)...")
    df = compute_features(df)

    thresholds = compute_thresholds(df)
    print(
        f"      acc_idle={thresholds['acc_idle']:.3f}  acc_active={thresholds['acc_active']:.3f}  "
        f"gyro_idle={thresholds['gyro_idle']:.3f}  gyro_active={thresholds['gyro_active']:.3f}"
    )

    print("[3/5] Classifying states...")
    df = assign_states(df, thresholds)
    segments = build_segments(df)
    segments = merge_short_segments(segments, min_duration=2.0)

    num_cycles = count_cycles(segments)
    total_s = df["time_s"].iloc[-1]

    print("[4/5] Computing metrics...")
    metrics = compute_metrics(segments, total_s, num_cycles)
    _print_summary(metrics)

    print("[5/5] Writing outputs...")
    save_report(metrics, outputs_dir / "report.json")
    save_timeline(df, segments, outputs_dir / "timeline.png")

    return metrics


def _print_summary(m: dict) -> None:
    print(f"\n  Duración total:          {m['total_duration_s']:.1f} s")
    print(f"  Inactividad:             {m['idle_time_s']:.1f} s  ({m['idle_time_pct']:.1f} %)")
    print(f"  Cambios de frente:       {m['face_change_time_s']:.1f} s")
    print(f"  Trabajo útil:            {m['useful_work_time_s']:.1f} s")
    print(f"  Ciclos detectados:       {m['num_cycles']}")
    print(f"  Índice Fluidez Operativa:{m['operational_fluidity_index']:.4f}\n")
