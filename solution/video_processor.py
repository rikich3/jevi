"""
Extrae un signal de movimiento por frame usando dense optical flow (Farneback).
Retorna una pd.Series indexada por tiempo relativo en segundos.

El resultado se cachea en cache/<stem>_flow.npz para evitar recomputo.
El cache se invalida automáticamente si el video cambia (mtime o tamaño).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_CACHE_DIR = Path("cache")


def _cache_path(video_path: Path) -> Path:
    return _CACHE_DIR / f"{video_path.stem}_flow.npz"


def _meta_matches(video_path: Path, cache_file: Path, resize_factor: float) -> bool:
    """Devuelve True si el cache es válido para el video actual."""
    meta_file = cache_file.with_suffix(".json")
    if not cache_file.exists() or not meta_file.exists():
        return False
    try:
        meta = json.loads(meta_file.read_text())
        stat = video_path.stat()
        return (
            meta.get("mtime")  == stat.st_mtime
            and meta.get("size")   == stat.st_size
            and meta.get("resize") == resize_factor
        )
    except Exception:
        return False


def _save_cache(video_path: Path, cache_file: Path,
                times: list[float], scores: list[float], resize_factor: float) -> None:
    _CACHE_DIR.mkdir(exist_ok=True)
    np.savez_compressed(cache_file, times=times, scores=scores)
    stat = video_path.stat()
    meta_file = cache_file.with_suffix(".json")
    meta_file.write_text(json.dumps({
        "mtime":  stat.st_mtime,
        "size":   stat.st_size,
        "resize": resize_factor,
    }))


def _load_cache(cache_file: Path) -> pd.Series:
    data = np.load(cache_file)
    return pd.Series(data["scores"], index=data["times"])


def extract_motion_signal(
    video_path: Path,
    resize_factor: float = 0.25,
) -> pd.Series:
    """
    Motion score por frame = media de magnitud del flujo óptico entre frames
    consecutivos. Usa cache en disco si el video no cambió.
    """
    video_path = Path(video_path)
    cache_file = _cache_path(video_path)

    if _meta_matches(video_path, cache_file, resize_factor):
        print("(cache)", end=" ", flush=True)
        return _load_cache(cache_file).rename(video_path.stem)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, frame = cap.read()
    if not ret:
        cap.release()
        return pd.Series(dtype=float, name=video_path.stem)

    frame     = cv2.resize(frame, None, fx=resize_factor, fy=resize_factor)
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    times:  list[float] = []
    scores: list[float] = []
    frame_idx = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, None, fx=resize_factor, fy=resize_factor)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray,
            flow=None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        scores.append(float(mag.mean()))
        times.append(frame_idx / fps)
        prev_gray  = gray
        frame_idx += 1

        if frame_idx % 500 == 0:
            pct = frame_idx / max(n_total, 1) * 100
            print(f"{pct:.0f}%...", end=" ", flush=True)

    cap.release()
    _save_cache(video_path, cache_file, times, scores, resize_factor)
    return pd.Series(scores, index=times, name=video_path.stem)


def combine_signals(*signals: pd.Series) -> pd.Series:
    """Max entre cámaras en cada instante: si cualquiera detecta movimiento, cuenta."""
    df = pd.concat(signals, axis=1).sort_index()
    df = df.interpolate(method="index").ffill().bfill()
    return df.max(axis=1).rename("cam_motion")
