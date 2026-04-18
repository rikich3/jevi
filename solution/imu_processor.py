"""IMU data loading, gravity removal, feature extraction, and dynamic thresholds."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import medfilt


def load_imu(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    t0 = df["timestamp_s"].iloc[0]
    df["time_s"] = (df["timestamp_s"] - t0) / 1e9
    return df


def compute_features(df: pd.DataFrame, gravity_window: int = 150) -> pd.DataFrame:
    """Add acc_net_smooth and gyro_mag_smooth columns.

    gravity_window: rolling-median samples used to estimate the static
    gravity component (≈15 s at ~10 Hz).
    """
    roll = lambda col: df[col].rolling(gravity_window, center=True, min_periods=1).median()
    df["acc_net_x"] = df["ax"] - roll("ax")
    df["acc_net_y"] = df["ay"] - roll("ay")
    df["acc_net_z"] = df["az"] - roll("az")

    df["acc_net"] = np.sqrt(df["acc_net_x"] ** 2 + df["acc_net_y"] ** 2 + df["acc_net_z"] ** 2)
    df["gyro_mag"] = np.sqrt(df["gx"] ** 2 + df["gy"] ** 2 + df["gz"] ** 2)

    # Odd kernel size required by medfilt
    df["acc_net_smooth"] = medfilt(df["acc_net"].values, kernel_size=21)
    df["gyro_mag_smooth"] = medfilt(df["gyro_mag"].values, kernel_size=21)
    return df


def compute_thresholds(df: pd.DataFrame) -> dict:
    """Dynamic thresholds using mean ± k·std of smoothed signals."""
    a_mu, a_sigma = df["acc_net_smooth"].mean(), df["acc_net_smooth"].std()
    g_mu, g_sigma = df["gyro_mag_smooth"].mean(), df["gyro_mag_smooth"].std()

    return {
        # Below these → idle candidate
        "acc_idle": a_mu + 0.5 * a_sigma,
        "gyro_idle": g_mu + 0.5 * g_sigma,
        # Above these → clearly active
        "acc_active": a_mu + 2.0 * a_sigma,
        "gyro_active": g_mu + 2.0 * g_sigma,
    }
