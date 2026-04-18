"""
EX-5600 Productivity Dashboard – PyQt6 interactive panel.

Usage:
    python -m solution.dashboard
    python -m solution.dashboard --inputs inputs --min-duration 9.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from PyQt6.QtCore import Qt, QTimer, QRect, QPoint, pyqtSignal
from PyQt6.QtGui import (
    QColor, QFont, QImage, QPainter, QPen, QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFrame, QHBoxLayout,
    QInputDialog, QLabel, QMainWindow, QPushButton, QScrollArea,
    QSizePolicy, QTextEdit, QVBoxLayout, QWidget,
)

from solution.state_classifier import STATES, classify_idle, detect_contraproductive
from solution.fusion_idle_detector import (
    _auto_threshold, _find_imu, _find_videos,
    compute_imu_features, extract_idle_segments, fuse, load_imu,
)
from solution.video_processor import combine_signals, extract_motion_signal

# ── Palette ───────────────────────────────────────────────────────────────────
BG       = "#0d1117"
SURFACE  = "#161b22"
SURFACE2 = "#21262d"
BORDER   = "#30363d"
RED      = "#f85149"
GREEN    = "#3fb950"
YELLOW   = "#d29922"
BLUE     = "#58a6ff"
PURPLE   = "#bc8cff"
TEXT     = "#e6edf3"
MUTED    = "#7d8590"

STATE_COLORS = {
    "INACTIVIDAD_JUSTIFICADA":    YELLOW,
    "INACTIVIDAD_INJUSTIFICADA":  RED,
    "ACTIVIDAD_CONTRAPRODUCENTE": PURPLE,
}


def _fmt(s: float) -> str:
    m = int(s) // 60
    return f"{m:02d}:{s - m * 60:06.3f}"


# ── State tag widget ──────────────────────────────────────────────────────────
class StateTag(QWidget):
    def __init__(self, state_key: str, parent=None):
        super().__init__(parent)
        self.state_key = state_key
        cfg = STATES[state_key]
        self._color = QColor(cfg["color"])
        self._text  = f"{cfg['icon']}  {cfg['label']}"
        self.setFixedHeight(22)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        r = h // 2
        p.setPen(Qt.PenStyle.NoPen)
        # Filled pill
        bg = QColor(self._color)
        bg.setAlpha(38)
        p.setBrush(bg)
        p.drawRoundedRect(0, 0, w, h, r, r)
        # Border
        p.setPen(QPen(self._color, 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(0, 0, w, h, r, r)
        # Text
        p.setPen(self._color)
        f = QFont(); f.setPointSize(9); f.setBold(True)
        p.setFont(f)
        p.drawText(QRect(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, self._text)


# ── Event card (idle + contraproducente) ─────────────────────────────────────
class EventCard(QFrame):
    clicked          = pyqtSignal(float)
    comment_requested = pyqtSignal(int)   # emits card index

    def __init__(self, event: dict, idx: int, parent=None):
        super().__init__(parent)
        self.t_start   = event["tiempo_inicio_s"]
        self.state_key = event["estado"]
        self._idx      = idx
        self.setObjectName("EventCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.set_active(False)

        lay = QVBoxLayout(self)
        lay.setSpacing(6)
        lay.setContentsMargins(12, 9, 12, 9)

        # Row 1: index + duration + comment button
        r1 = QHBoxLayout()
        num = QLabel(f"#{idx + 1}")
        num.setStyleSheet(f"color:{MUTED}; font-size:10px;")
        dur = QLabel(f"⏱ {event['duracion_s']:.1f} s")
        dur.setStyleSheet(f"color:{STATE_COLORS[self.state_key]}; font-size:10px; font-weight:bold;")
        self._btn_comment = QPushButton("✎")
        self._btn_comment.setObjectName("CommentBtn")
        self._btn_comment.setFixedSize(22, 22)
        self._btn_comment.setToolTip("Añadir comentario")
        self._btn_comment.clicked.connect(lambda: self.comment_requested.emit(self._idx))
        r1.addWidget(num); r1.addStretch(); r1.addWidget(dur); r1.addWidget(self._btn_comment)
        lay.addLayout(r1)

        # Row 2: timestamps
        ts = QLabel(f"{_fmt(event['tiempo_inicio_s'])}  →  {_fmt(event['tiempo_fin_s'])}")
        ts.setStyleSheet(
            f"color:{TEXT}; font-size:12px; font-weight:bold;"
            f"font-family:'Courier New',monospace;"
        )
        lay.addWidget(ts)

        # Row 3: state tag
        lay.addWidget(StateTag(self.state_key))

        # Row 4: comment (hidden until set)
        self._comment_lbl = QLabel()
        self._comment_lbl.setStyleSheet(
            f"color:{MUTED}; font-size:10px; font-style:italic;"
        )
        self._comment_lbl.setWordWrap(True)
        self._comment_lbl.hide()
        lay.addWidget(self._comment_lbl)

    def set_comment(self, text: str) -> None:
        if text.strip():
            self._comment_lbl.setText(f"💬  {text.strip()}")
            self._comment_lbl.show()
        else:
            self._comment_lbl.hide()

    def set_active(self, active: bool) -> None:
        color  = STATE_COLORS[self.state_key]
        border = color if active else BORDER
        bg     = "#1c2128" if active else SURFACE
        self.setStyleSheet(f"""
            #EventCard {{
                background: {bg};
                border: 1.5px solid {border};
                border-radius: 8px;
            }}
        """)

    def mousePressEvent(self, event):
        self.clicked.emit(self.t_start)


# ── Timeline ──────────────────────────────────────────────────────────────────
class TimelineWidget(QWidget):
    seeked = pyqtSignal(float)

    _M = 10; _TH = 6; _TR = 8

    def __init__(self, events: list[dict], total_s: float, vid_dur: float, parent=None):
        super().__init__(parent)
        self.events  = events
        self.total_s = total_s
        self.vid_dur = vid_dur
        self.pos     = 0.0
        self.setFixedHeight(44)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_position(self, frac: float) -> None:
        self.pos = max(0.0, min(1.0, frac)); self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        m, bw, cy = self._M, self.width() - 2 * self._M, h // 2

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(BORDER))
        p.drawRoundedRect(m, cy - self._TH // 2, bw, self._TH, 3, 3)

        vid_w = int(bw * min(self.vid_dur / self.total_s, 1.0)) if self.total_s else bw
        p.setBrush(QColor(SURFACE2))
        p.drawRoundedRect(m, cy - self._TH // 2, vid_w, self._TH, 3, 3)

        prog = int(bw * self.pos)
        if prog:
            p.setBrush(QColor(BLUE))
            p.drawRoundedRect(m, cy - self._TH // 2, prog, self._TH, 3, 3)

        if self.total_s > 0:
            for ev in self.events:
                x0 = m + int(bw * ev["tiempo_inicio_s"] / self.total_s)
                x1 = m + int(bw * ev["tiempo_fin_s"]    / self.total_s)
                p.setBrush(QColor(STATE_COLORS[ev["estado"]]))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRect(x0, cy - self._TH // 2, max(x1 - x0, 3), self._TH)

        tx = m + int(bw * self.pos)
        p.setBrush(QColor(TEXT))
        p.setPen(QPen(QColor(BG), 2))
        p.drawEllipse(QPoint(tx, cy), self._TR, self._TR)

        p.setPen(QColor(MUTED))
        f = QFont(); f.setPointSize(8); p.setFont(f)
        cur_lbl = _fmt(self.pos * self.total_s)
        tot_lbl = _fmt(self.total_s)
        p.drawText(m, cy + self._TH // 2 + 14, cur_lbl)
        p.drawText(w - m - p.fontMetrics().horizontalAdvance(tot_lbl),
                   cy + self._TH // 2 + 14, tot_lbl)

    def _frac(self, x): return max(0.0, min(1.0, (x - self._M) / max(1, self.width() - 2 * self._M)))
    def mousePressEvent(self, e):
        self.pos = self._frac(e.pos().x()); self.update(); self.seeked.emit(self.pos)
    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton: self.mousePressEvent(e)


# ── Video display ─────────────────────────────────────────────────────────────
class VideoWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pix:   QPixmap | None = None
        self._state: str | None     = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(480, 270)

    def set_frame(self, bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        self._pix = QPixmap.fromImage(
            QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888).copy()
        )
        self.update()

    def set_event_state(self, state_key: str | None, dur_s: float = 0.0) -> None:
        self._state   = state_key
        self._dur_s   = dur_s
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#000"))

        if self._pix:
            scaled = self._pix.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap((w - scaled.width()) // 2, (h - scaled.height()) // 2, scaled)

        if self._state:
            cfg   = STATES[self._state]
            color = QColor(cfg["color"])
            banner = QRect(0, 0, w, 52)
            bg = QColor(color); bg.setAlpha(210)
            p.fillRect(banner, bg)
            p.setPen(QColor("white"))
            f = QFont(); f.setPointSize(14); f.setBold(True); p.setFont(f)
            lbl = f"{cfg['icon']}  {cfg['label']}   {self._dur_s:.1f} s"
            p.drawText(banner, Qt.AlignmentFlag.AlignCenter, lbl)


# ── Main dashboard ────────────────────────────────────────────────────────────
class Dashboard(QMainWindow):
    def __init__(self, data: dict):
        super().__init__()
        # events = idle + contraproducente merged & sorted by time
        self.events:    list[dict]       = data["events"]
        self.total_s:   float            = data["total_s"]
        self.metrics:   dict             = data["metrics"]
        self.vid_paths: dict[str, Path]  = data["video_paths"]

        self.cam    = next(iter(self.vid_paths))
        self.caps   = {k: cv2.VideoCapture(str(v)) for k, v in self.vid_paths.items()}
        cap         = self.caps[self.cam]
        self.fps    = cap.get(cv2.CAP_PROP_FPS)
        self.nfr    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.vdur   = self.nfr / self.fps
        self.fidx   = 0
        self.playing = False
        self._active_card: int | None = None
        self.cards:    list[EventCard] = []
        self.comments: dict[int, str]  = {}   # card_idx → comment text

        self._setup_ui()
        self._apply_style()
        self.timer = QTimer(); self.timer.timeout.connect(self._advance)
        self._show_frame(0)

    # ── Build UI ──────────────────────────────────────────────────────────────
    def _setup_ui(self):
        self.setWindowTitle("EX-5600  ·  Productivity Dashboard")
        self.setMinimumSize(1280, 760)
        cw  = QWidget(); self.setCentralWidget(cw)
        root = QVBoxLayout(cw); root.setSpacing(0); root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self._topbar())
        body = QWidget(); bl = QHBoxLayout(body)
        bl.setContentsMargins(14, 12, 14, 12); bl.setSpacing(12)
        bl.addWidget(self._left_panel(),  stretch=65)
        bl.addWidget(self._right_panel(), stretch=35)
        root.addWidget(body, stretch=1)

    def _topbar(self) -> QWidget:
        bar = QWidget(); bar.setObjectName("TopBar"); bar.setFixedHeight(56)
        lay = QHBoxLayout(bar); lay.setContentsMargins(20, 0, 20, 0); lay.setSpacing(10)
        ico = QLabel("⚙"); ico.setStyleSheet(f"color:{BLUE}; font-size:22px;")
        ttl = QLabel("EX-5600  ·  Productivity Dashboard")
        ttl.setStyleSheet(f"color:{TEXT}; font-size:15px; font-weight:bold; letter-spacing:0.5px;")
        lay.addWidget(ico); lay.addWidget(ttl); lay.addStretch()
        if len(self.vid_paths) > 1:
            sep = QLabel("Cámara:"); sep.setStyleSheet(f"color:{MUTED}; font-size:12px;")
            lay.addWidget(sep)
            self.cam_btns: dict[str, QPushButton] = {}
            labels = {"left": "◀  Izquierda", "right": "Derecha  ▶"}
            for k in self.vid_paths:
                btn = QPushButton(labels.get(k, k.capitalize()))
                btn.setCheckable(True); btn.setObjectName("CamBtn")
                btn.setChecked(k == self.cam)
                btn.clicked.connect(lambda _, c=k: self._switch_cam(c))
                lay.addWidget(btn); self.cam_btns[k] = btn
        return bar

    def _left_panel(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setSpacing(8); lay.setContentsMargins(0, 0, 0, 0)
        self.vid_w = VideoWidget(); lay.addWidget(self.vid_w, stretch=1)
        self.timeline = TimelineWidget(self.events, self.total_s, self.vdur)
        self.timeline.seeked.connect(self._on_seek); lay.addWidget(self.timeline)
        lay.addWidget(self._controls()); return w

    def _controls(self) -> QWidget:
        w = QWidget(); w.setObjectName("Controls"); w.setFixedHeight(52)
        lay = QHBoxLayout(w); lay.setContentsMargins(0, 4, 0, 0); lay.setSpacing(14)
        self.btn_play = QPushButton("▶  Reproducir"); self.btn_play.setObjectName("PlayBtn")
        self.btn_play.setFixedWidth(148); self.btn_play.clicked.connect(self._toggle_play)
        lay.addWidget(self.btn_play)
        self.time_lbl = QLabel(f"00:00.000 / {_fmt(self.vdur)}")
        self.time_lbl.setStyleSheet(f"color:{MUTED}; font-family:'Courier New',monospace; font-size:12px;")
        lay.addWidget(self.time_lbl); lay.addStretch()
        self.status_lbl = QLabel("● ACTIVO")
        self.status_lbl.setStyleSheet(f"color:{GREEN}; font-weight:bold; font-size:13px;")
        lay.addWidget(self.status_lbl); return w

    def _right_panel(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setSpacing(10); lay.setContentsMargins(0, 0, 0, 0)

        # Count per state
        counts = {k: sum(1 for e in self.events if e["estado"] == k) for k in STATES}
        hdr = QLabel(
            f"EVENTOS DETECTADOS  ·  "
            f"<span style='color:{RED}'>⚠ {counts['INACTIVIDAD_INJUSTIFICADA']} Injust.</span>  "
            f"<span style='color:{YELLOW}'>⏸ {counts['INACTIVIDAD_JUSTIFICADA']} Just.</span>  "
            f"<span style='color:{PURPLE}'>↯ {counts['ACTIVIDAD_CONTRAPRODUCENTE']} Contrap.</span>"
        )
        hdr.setTextFormat(Qt.TextFormat.RichText)
        hdr.setStyleSheet(f"color:{MUTED}; font-size:10px; font-weight:bold; letter-spacing:0.8px;")
        lay.addWidget(hdr)

        scroll = QScrollArea(); scroll.setObjectName("CardScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        container = QWidget(); clay = QVBoxLayout(container)
        clay.setSpacing(6); clay.setContentsMargins(0, 0, 6, 0)
        for i, ev in enumerate(self.events):
            card = EventCard(ev, i)
            card.clicked.connect(self._seek_to_time)
            card.comment_requested.connect(self._on_comment)
            clay.addWidget(card); self.cards.append(card)
        clay.addStretch(); scroll.setWidget(container)
        self._card_scroll = scroll; lay.addWidget(scroll, stretch=1)
        lay.addWidget(self._stats_panel()); return w

    def _stats_panel(self) -> QFrame:
        panel = QFrame(); panel.setObjectName("StatsPanel")
        lay = QVBoxLayout(panel); lay.setSpacing(7); lay.setContentsMargins(14, 12, 14, 12)
        hdr = QLabel("ESTADÍSTICAS GLOBALES")
        hdr.setStyleSheet(f"color:{MUTED}; font-size:10px; font-weight:bold; letter-spacing:1.2px;")
        lay.addWidget(hdr)
        m = self.metrics
        for label, value in [
            ("Duración total",    f"{m['duracion_total_s']:.1f} s"),
            ("Tiempo inactivo",   f"{m['total_inactivo_s']:.1f} s  ({m['pct_inactivo']:.1f}%)"),
            ("Ciclos detectados", str(m["num_ciclos"])),
            ("Índice de fluidez", f"{m['fluidity_index']:.3f}"),
        ]:
            row = QHBoxLayout()
            k = QLabel(label); k.setStyleSheet(f"color:{MUTED}; font-size:11px;")
            v = QLabel(value); v.setStyleSheet(f"color:{TEXT}; font-size:11px; font-weight:bold;")
            row.addWidget(k); row.addStretch(); row.addWidget(v); lay.addLayout(row)

        btn_further = QPushButton("⚡  Generar Furthering Prompt")
        btn_further.setObjectName("FurtheringBtn")
        btn_further.clicked.connect(self._on_furthering)
        lay.addWidget(btn_further)
        return panel

    # ── Comments ──────────────────────────────────────────────────────────────
    def _on_comment(self, idx: int) -> None:
        current = self.comments.get(idx, "")
        text, ok = QInputDialog.getText(
            self, "Comentario", f"Comentario para evento #{idx + 1}:",
            text=current,
        )
        if ok:
            self.comments[idx] = text
            self.cards[idx].set_comment(text)

    # ── Furthering ────────────────────────────────────────────────────────────
    def _on_furthering(self) -> None:
        prompt = self._build_furthering_prompt()
        dlg = QDialog(self)
        dlg.setWindowTitle("Furthering Prompt")
        dlg.setMinimumSize(720, 520)
        dlg_lay = QVBoxLayout(dlg)

        lbl = QLabel("Prompt generado en base a los eventos y comentarios del analista:")
        lbl.setStyleSheet(f"color:{MUTED}; font-size:11px;")
        dlg_lay.addWidget(lbl)

        txt = QTextEdit()
        txt.setReadOnly(True)
        txt.setPlainText(prompt)
        txt.setStyleSheet(
            f"background:{SURFACE2}; color:{TEXT}; border:1px solid {BORDER};"
            f"border-radius:6px; font-family:'Courier New',monospace; font-size:11px;"
        )
        dlg_lay.addWidget(txt, stretch=1)

        btn_row = QHBoxLayout()
        btn_copy = QPushButton("📋  Copiar al portapapeles")
        btn_copy.setObjectName("PlayBtn")
        btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText(prompt)  # type: ignore[union-attr]
        )
        btn_close = QPushButton("Cerrar")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_copy); btn_row.addStretch(); btn_row.addWidget(btn_close)
        dlg_lay.addLayout(btn_row)
        dlg.exec()

    def _build_furthering_prompt(self) -> str:
        events_desc = []
        for i, ev in enumerate(self.events):
            cfg     = STATES[ev["estado"]]
            comment = self.comments.get(i, "")
            c_line  = f"\n   Comentario del analista: \"{comment}\"" if comment else ""
            events_desc.append(
                f"{i + 1}. [{_fmt(ev['tiempo_inicio_s'])} → {_fmt(ev['tiempo_fin_s'])}] "
                f"{cfg['label']} ({ev['duracion_s']:.0f} s){c_line}"
            )

        m = self.metrics
        return f"""=== EX-5600 Productivity Analysis — Furthering Prompt ===

CONTEXTO DEL SISTEMA:
Analiza datos IMU (acelerómetro + giroscopio + cuaterniones) combinados con
flujo óptico denso (Farneback) de dos cámaras montadas en una pala Hitachi EX-5600.
El objetivo es detectar inactividad y clasificar eventos en 3 estados.

EVENTOS DETECTADOS EN ESTE ANÁLISIS:
{chr(10).join(events_desc) if events_desc else "(ninguno en el segmento de video analizado)"}

PARÁMETROS ACTUALES DEL MODELO:
  - acc_threshold     : 3.0 m/s²       (aceleración neta sin gravedad)
  - gyro_threshold    : 18.0 deg/s     (velocidad angular)
  - cam_threshold     : 1.3 px/frame   (flujo óptico medio)
  - sustain_window    : 2.0 s          (ventana rodante de confirmación)
  - require_fraction  : 0.80           (fracción mínima de muestras idle)
  - min_duration      : 9.0 s          (duración mínima del segmento)
  - Regla clasificación: pre-idle gyro_mean > 10.5 deg/s → Injustificada
  - Contraproducente  : segmento activo > 180 s con periodicidad gyro < 0.15

MÉTRICAS DE LA SESIÓN:
  - Duración total    : {m['duracion_total_s']:.1f} s
  - Tiempo inactivo   : {m['total_inactivo_s']:.1f} s ({m['pct_inactivo']:.1f}%)
  - Ciclos estimados  : {m['num_ciclos']}
  - Índice de fluidez : {m['fluidity_index']:.3f}

SEÑALES DISPONIBLES (no todas en uso):
  IMU: timestamp_s, ax, ay, az, gx, gy, gz, qw, qx, qy, qz
  Video: flujo óptico Farneback a 0.25x resolución, 2 cámaras (izq/der)

SOLICITUD DE MEJORA:
Basándote en los eventos detectados y los comentarios del analista de campo,
sugiere mejoras específicas y accionables para:

1. DETECCIÓN: ¿Cómo refinar umbrales o la lógica de ventana rodante para
   reducir falsos positivos y capturar mejor los eventos reales?

2. CLASIFICACIÓN JUSTIFICADA vs INJUSTIFICADA: ¿Hay señales adicionales
   (cuaterniones, dirección del giro, patrón de aceleración) que permitan
   distinguirlas más robustamente que el pre-idle gyro_mean?

3. ACTIVIDAD CONTRAPRODUCENTE: ¿Cómo detectar movimientos fuera del ciclo
   productivo (excavar → girar → descargar) de forma más precisa y sin
   falsos positivos?

4. NUEVAS MÉTRICAS: ¿Qué KPIs adicionales serían útiles para un supervisor
   de flota o un analista de productividad en minería?

5. USO DE CUATERNIONES: Los datos incluyen orientación completa (qw,qx,qy,qz).
   ¿Cómo aprovecharlos para mejorar la detección o clasificación?

Proporciona sugerencias concretas con código Python o pseudocódigo.
"""

    # ── Playback ──────────────────────────────────────────────────────────────
    def _toggle_play(self):
        self.playing = not self.playing
        self.btn_play.setText("⏸  Pausar" if self.playing else "▶  Reproducir")
        if self.playing: self.timer.start(max(1, int(1000 / self.fps)))
        else:            self.timer.stop()

    def _advance(self):
        if self.fidx >= self.nfr - 1: self._toggle_play(); return
        self.fidx += 1; self._show_frame(self.fidx)

    def _show_frame(self, idx: int):
        cap = self.caps[self.cam]
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: return
        self.vid_w.set_frame(frame)

        t = idx / self.fps
        self.time_lbl.setText(f"{_fmt(t)} / {_fmt(self.vdur)}")
        self.timeline.set_position(t / self.total_s if self.total_s else 0.0)

        ev, ev_idx = self._event_at(t)
        if ev:
            self.vid_w.set_event_state(ev["estado"], ev["duracion_s"])
            cfg = STATES[ev["estado"]]
            self.status_lbl.setText(f"{cfg['icon']} {cfg['label']}")
            self.status_lbl.setStyleSheet(
                f"color:{STATE_COLORS[ev['estado']]}; font-weight:bold; font-size:12px;"
            )
        else:
            self.vid_w.set_event_state(None)
            self.status_lbl.setText("● ACTIVO")
            self.status_lbl.setStyleSheet(f"color:{GREEN}; font-weight:bold; font-size:13px;")

        if ev_idx != self._active_card:
            if self._active_card is not None: self.cards[self._active_card].set_active(False)
            if ev_idx is not None:
                self.cards[ev_idx].set_active(True)
                self._card_scroll.ensureWidgetVisible(self.cards[ev_idx])
            self._active_card = ev_idx

    def _event_at(self, t: float) -> tuple[dict | None, int | None]:
        for i, ev in enumerate(self.events):
            if ev["tiempo_inicio_s"] <= t <= ev["tiempo_fin_s"]:
                return ev, i
        return None, None

    def _on_seek(self, frac: float):
        t = frac * self.total_s
        self.fidx = max(0, min(int(t * self.fps), self.nfr - 1))
        self._show_frame(self.fidx)

    def _seek_to_time(self, t: float):
        self.fidx = max(0, min(int(t * self.fps), self.nfr - 1))
        self._show_frame(self.fidx)

    def _switch_cam(self, cam: str):
        self.cam = cam
        for k, btn in self.cam_btns.items(): btn.setChecked(k == cam)
        self._show_frame(self.fidx)

    # ── Style ─────────────────────────────────────────────────────────────────
    def _apply_style(self):
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background:{BG}; color:{TEXT};
                font-family:'Segoe UI','Helvetica Neue',Arial,sans-serif;
            }}
            #TopBar    {{ background:{SURFACE}; border-bottom:1px solid {BORDER}; }}
            #CardScroll {{ background:transparent; border:none; }}
            QScrollBar:vertical {{ background:{SURFACE2}; width:6px; border-radius:3px; margin:0; }}
            QScrollBar::handle:vertical {{ background:{BORDER}; border-radius:3px; min-height:24px; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
            #EventCard  {{ border-radius:8px; }}
            #StatsPanel {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px; }}
            #PlayBtn {{ background:{BLUE}; color:{BG}; border:none; border-radius:7px;
                        font-weight:bold; font-size:13px; padding:8px 18px; }}
            #PlayBtn:hover   {{ background:#79c0ff; }}
            #PlayBtn:pressed {{ background:#388bfd; }}
            #CamBtn {{ background:{SURFACE2}; color:{MUTED}; border:1px solid {BORDER};
                       border-radius:5px; padding:5px 14px; font-size:12px; }}
            #CamBtn:checked {{ background:{BLUE}; color:{BG}; border-color:{BLUE}; font-weight:bold; }}
            #CamBtn:hover   {{ border-color:{BLUE}; }}
            #CommentBtn {{
                background:{SURFACE2}; color:{MUTED}; border:1px solid {BORDER};
                border-radius:4px; font-size:11px; padding:0;
            }}
            #CommentBtn:hover {{ background:{BORDER}; color:{TEXT}; }}
            #FurtheringBtn {{
                background:qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #3a1f6e, stop:1 #1f3a6e);
                color:{TEXT}; border:1px solid {PURPLE}; border-radius:7px;
                font-weight:bold; font-size:12px; padding:8px 12px; margin-top:6px;
            }}
            #FurtheringBtn:hover {{ border-color:#d2a0ff; color:white; }}
            QDialog {{ background:{BG}; }}
        """)

    def closeEvent(self, ev):
        for cap in self.caps.values(): cap.release()
        super().closeEvent(ev)


# ── Data processing ───────────────────────────────────────────────────────────
def _process(args) -> dict:
    inputs_dir = Path(args.inputs)

    print("[1/5] Cargando IMU...")
    imu = load_imu(_find_imu(inputs_dir))
    imu = compute_imu_features(imu)

    print("[2/5] Procesando cámaras...")
    vids = _find_videos(inputs_dir)
    if not vids: raise FileNotFoundError("No hay .mp4 en inputs/")
    sigs = []
    for vp in vids:
        print(f"      {vp.name} ...", end=" ", flush=True)
        sigs.append(extract_motion_signal(vp)); print("✓")
    cam_sig = combine_signals(*sigs)

    print("[3/5] Detectando inactividad (umbrales calibrados)...")
    df = fuse(imu, cam_sig,
              acc_thr=3.0, gyro_thr=18.0, cam_thr=1.3,
              sustain_s=2.0, require_frac=0.80)
    idle_segs = extract_idle_segments(df, min_duration=args.min_duration)

    print("[4/5] Clasificando estados y detectando actividad contraproducente...")
    idle_events = [
        {**s, "estado": classify_idle(s, df)}
        for s in idle_segs
    ]
    cp_events = detect_contraproductive(df, idle_segs)

    # Merge and sort; filter to video duration for display
    cap_tmp = cv2.VideoCapture(str(vids[0]))
    vid_dur = cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT) / cap_tmp.get(cv2.CAP_PROP_FPS)
    cap_tmp.release()

    all_events = sorted(
        [e for e in idle_events + cp_events if e["tiempo_inicio_s"] < vid_dur],
        key=lambda e: e["tiempo_inicio_s"],
    )

    total_s    = float(df["time_s"].iloc[-1])
    total_idle = sum(e["duracion_s"] for e in idle_events)
    peaks, _   = find_peaks(df["gyro_mag"].values, height=13.0, distance=50)
    num_cycles = max(0, len(peaks) // 2)

    vid_map: dict[str, Path] = {}
    for vp in vids:
        key = "left" if "left" in vp.stem.lower() else ("right" if "right" in vp.stem.lower() else vp.stem)
        vid_map[key] = vp
    if not vid_map: vid_map = {vp.stem: vp for vp in vids}

    print(f"[5/5] Listo — {len(idle_events)} idles, {len(cp_events)} contraproducentes\n")
    return {
        "events":      all_events,
        "total_s":     total_s,
        "video_paths": vid_map,
        "metrics": {
            "duracion_total_s": round(total_s, 2),
            "total_inactivo_s": round(total_idle, 2),
            "pct_inactivo":     round(100.0 * total_idle / total_s, 2),
            "num_ciclos":       num_cycles,
            "fluidity_index":   round(1.0 - total_idle / total_s, 4),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="EX-5600 Productivity Dashboard")
    parser.add_argument("--inputs",       default="inputs")
    parser.add_argument("--min-duration", type=float, default=9.0,
                        help="Duración mínima de segmento idle en segundos (default: 9.0)")
    args = parser.parse_args()

    data = _process(args)
    app  = QApplication(sys.argv)
    app.setApplicationName("EX-5600 Dashboard")
    win  = Dashboard(data)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
