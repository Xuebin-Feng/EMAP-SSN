# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Embedded Live Layout Generation Runner & Log widget for Desktop and VR Config.

Replaces the external layout-generator terminal window with an inline Studio-themed
live log panel housed inside the bottom Tip Panel slot (via ``BottomInfoStack``).
A ``LayoutRunController`` spawns ``src/Layout_Cache_Generator.py`` through a hidden-
console ``QProcess`` (``CREATE_NO_WINDOW`` on Windows, ``PYTHONUNBUFFERED=1``),
streams merged stdout/stderr through ``Console_Capture.Splitter``,
``Terminal_Colors.strip_ansi``, and ``Line_Kinds.Classifier``, parses live stage /
step / RMSD summaries for the compact header bar, and reports completion so the host
Config window can refresh its cache cards and hand off directly to its Viewer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping

from PySide6.QtCore import (
    QEvent,
    QObject,
    QProcess,
    QProcessEnvironment,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QTextBlockUserData,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyleOptionButton,
    QVBoxLayout,
    QWidget,
)

from desktop import Desktop_Launcher_Monitor
from desktop.Desktop_App import qt_monospace_font, translate
from desktop.Studio_Theme import (
    TOKENS,
    is_dark,
    scroll_bar_rules,
    studio_icon,
)
from utilities.Console_Capture import Splitter
from utilities.Line_Kinds import Classifier, ERROR, INFO, WARNING
from utilities.Terminal_Colors import strip_ansi


CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
MAX_LOG_LINES = 5000
# Shared top-row geometry between LayoutRunPanel's header bar and ViewLogPill on tip_panel.
# Inside LayoutRunPanel's 1px outer border and header_frame's 1px bottom border, the 40px
# interior vertically centers 28px controls at y=7..35 (center_y=21.0), matching the Tips
# card's top title row and clearing line 2 cleanly while keeping toggle clicks in place.
HEADER_HEIGHT = 41
HEADER_BUTTON_HEIGHT = 28
HEADER_ICON_BUTTON_SIZE = 28
HEADER_ICON_SIZE = 16
HEADER_STOP_ICON_SIZE = 14
HEADER_STATUS_ICON_SIZE = 18  # 1px inner pad -> 16px glyph matching Studio HINT_ICON_SIZE
HEADER_FONT_SIZE = 13
HEADER_LEFT_MARGIN = 13       # 1px panel border + 13px + 1px icon pad = x=15 (matches tip icon)
HEADER_RIGHT_GAP = 8          # Distance from card right outer edge to Return / ViewLogPill
HEADER_RIGHT_MARGIN = HEADER_RIGHT_GAP - 1  # Subtract 1px panel border
HEADER_BUTTON_TOP = 1 + (HEADER_HEIGHT - 1 - HEADER_BUTTON_HEIGHT) // 2
HEADER_CONTROL_RADIUS = 7
PILL_ICON_TEXT_GAP = 7
PILL_PAD_X = 8
PILL_SCROLLBAR_RIGHT_GAP = 18
COPY_FEEDBACK_MS = 1500
NOTICE_DURATION_MS = 5000

SUCCESS = "success"


def _no_window(arguments) -> None:
    """QProcess Windows CreateProcess modifier that prevents spawning a console window."""
    arguments.flags |= CREATE_NO_WINDOW


def _rgba(hex_color: str, alpha: float) -> str:
    color = QColor(hex_color)
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {alpha:.3f})"


# =====================================================================
# Live Output & Status Parsers
# =====================================================================

_SAVED_TO_RE = re.compile(r"^\s*Layout saved to:\s*(.+?)\s*$")
_STEP_RMSD_RE = re.compile(
    r"Step\s+0*(\d+)\s*/\s*(\d+)\s*:\s*RMSD\s*=\s*([0-9.eE+-]+)",
    re.IGNORECASE,
)
_CONVERGED_RE = re.compile(
    r"Converged at Step\s+0*(\d+)(?:\s*\(RMSD:\s*([0-9.eE+-]+)\))?",
    re.IGNORECASE,
)
_PLATEAU_RE = re.compile(r"Plateau Reached at Step\s+0*(\d+)", re.IGNORECASE)
_STEP_LIMIT_RE = re.compile(r"Step limit reached after\s+(\d+)\s+steps", re.IGNORECASE)
_NOT_SETTLING_RE = re.compile(r"Not settling at Step\s+0*(\d+)", re.IGNORECASE)
_STAGE_RE = re.compile(
    r"Stage\s+(\d+)\s*/\s*(\d+)\s*:\s*Cutoff\s*=\s*([0-9.eE+-]+)\s*\|\s*Active Edges:\s*(\d+)",
    re.IGNORECASE,
)
_LARGE_COMP_RE = re.compile(
    r"Simulating Large Component\s+(\d+)\s*/\s*(\d+)\s*\((\d+)\s+nodes\)",
    re.IGNORECASE,
)
_BATCH_RE = re.compile(
    r"Simulating Batch\s+(\d+)\s*/\s*(\d+)\s*\((\d+)\s+components,\s*(\d+)\s+nodes\)",
    re.IGNORECASE,
)
_ACTIVE_COMPS_RE = re.compile(r"Found\s+(\d+)\s+active components", re.IGNORECASE)
_UMAP_RUN_RE = re.compile(r"Running UMAP global layout on\s+(\d+)\s+nodes", re.IGNORECASE)
_UMAP_INIT_RE = re.compile(r"Initializing UMAP\s*\(K=(\d+)", re.IGNORECASE)
_PACMAP_RUN_RE = re.compile(r"Running PaCMAP global layout on\s+(\d+)\s+nodes", re.IGNORECASE)
_PACMAP_INIT_RE = re.compile(r"Initializing PaCMAP\s*\(K=(\d+)", re.IGNORECASE)
_GPU_PHYSICS_RE = re.compile(r"GPU layout physics on\s+([^:]+):", re.IGNORECASE)
_CPU_PHYSICS_RE = re.compile(r"CPU layout physics:\s*(\d+)\s+threads", re.IGNORECASE)
_ERROR_LINE_RE = re.compile(r"^\s*Error:\s*(.+?)\s*$")


def parse_saved_cache_path(text: str) -> str | None:
    """Extract the published layout cache path from ``Layout saved to: <path>``."""
    cleaned = strip_ansi(str(text or "")).strip()
    match = _SAVED_TO_RE.match(cleaned)
    if match:
        path = match.group(1).strip()
        return path or None
    return None


def parse_layout_status_line(text: str) -> str | None:
    """Return a crisp 1-line status summary for recognized generator output, or None."""
    cleaned = strip_ansi(str(text or "")).strip()
    if not cleaned:
        return None

    if _SAVED_TO_RE.match(cleaned):
        return translate("Config", "Layout saved")

    match = _STEP_RMSD_RE.search(cleaned)
    if match:
        return translate("Config", "Step {step}/{total} · RMSD {rmsd}").format(
            step=int(match.group(1)),
            total=int(match.group(2)),
            rmsd=match.group(3),
        )

    match = _CONVERGED_RE.search(cleaned)
    if match:
        if match.group(2):
            return translate("Config", "Converged · Step {step} (RMSD {rmsd})").format(
                step=int(match.group(1)),
                rmsd=match.group(2),
            )
        return translate("Config", "Converged · Step {step}").format(step=int(match.group(1)))

    match = _PLATEAU_RE.search(cleaned)
    if match:
        return translate("Config", "Plateau reached · Step {step}").format(step=int(match.group(1)))

    match = _STEP_LIMIT_RE.search(cleaned)
    if match:
        return translate("Config", "Step limit reached ({steps})").format(steps=int(match.group(1)))

    match = _NOT_SETTLING_RE.search(cleaned)
    if match:
        return translate("Config", "Stopped at step {step} (RMSD rising)").format(
            step=int(match.group(1))
        )

    match = _STAGE_RE.search(cleaned)
    if match:
        return translate("Config", "Stage {stage}/{total} · Active Edges: {edges}").format(
            stage=int(match.group(1)),
            total=int(match.group(2)),
            edges=f"{int(match.group(4)):,}",
        )

    match = _LARGE_COMP_RE.search(cleaned)
    if match:
        return translate("Config", "Large Component {idx}/{total} ({nodes} nodes)").format(
            idx=int(match.group(1)),
            total=int(match.group(2)),
            nodes=f"{int(match.group(3)):,}",
        )

    match = _BATCH_RE.search(cleaned)
    if match:
        return translate("Config", "Batch {idx}/{total} ({nodes} nodes)").format(
            idx=int(match.group(1)),
            total=int(match.group(2)),
            nodes=f"{int(match.group(4)):,}",
        )

    match = _ACTIVE_COMPS_RE.search(cleaned)
    if match:
        return translate("Config", "Found {count} active components").format(
            count=f"{int(match.group(1)):,}"
        )

    if "Packing independent components into the packing volume" in cleaned:
        return translate("Config", "Packing 3D components…")
    if "Packing independent components" in cleaned:
        return translate("Config", "Packing components…")
    if cleaned == "Simulation Complete.":
        return translate("Config", "Simulation complete")

    match = _UMAP_RUN_RE.search(cleaned)
    if match:
        return translate("Config", "Running UMAP layout ({nodes} nodes)…").format(
            nodes=f"{int(match.group(1)):,}"
        )
    match = _UMAP_INIT_RE.search(cleaned)
    if match:
        return translate("Config", "Initializing UMAP (K={k})…").format(k=int(match.group(1)))
    if "UMAP layout calculation complete" in cleaned:
        return translate("Config", "UMAP layout complete")

    match = _PACMAP_RUN_RE.search(cleaned)
    if match:
        return translate("Config", "Running PaCMAP layout ({nodes} nodes)…").format(
            nodes=f"{int(match.group(1)):,}"
        )
    match = _PACMAP_INIT_RE.search(cleaned)
    if match:
        return translate("Config", "Initializing PaCMAP (K={k})…").format(k=int(match.group(1)))
    if "PaCMAP: looking up the stored scores" in cleaned:
        return translate("Config", "PaCMAP: sampling mid-near pairs…")
    if "PaCMAP layout calculation complete" in cleaned:
        return translate("Config", "PaCMAP layout complete")

    match = _GPU_PHYSICS_RE.search(cleaned)
    if match:
        return translate("Config", "GPU physics · {device}").format(device=match.group(1).strip())

    match = _CPU_PHYSICS_RE.search(cleaned)
    if match:
        return translate("Config", "CPU physics · {threads} threads").format(
            threads=int(match.group(1))
        )

    match = _ERROR_LINE_RE.match(cleaned)
    if match:
        return translate("Config", "Error: {detail}").format(detail=match.group(1))

    return None


# =====================================================================
# Post-Generation Cache & Viewer Snapshot Helpers
# =====================================================================

def enrich_cache_session_config(
    cache_path: str | os.PathLike[str],
    session_extras: Mapping[str, Any] | None,
    *,
    project_root: str | os.PathLike[str],
) -> bool:
    """Merge Config's viewer-only session fields (MSA, embedding, ref) into a newly published .h5.

    When ``Layout_Cache_Generator.py`` runs without ``--launch-viewer`` so Config can
    perform its own post-generation refresh and Viewer handoff, it does not read
    ``SSN_VIEWER_SETTINGS_PATH`` for session extras. Calling this helper immediately
    after exit code 0 (before the Viewer opens the cache) preserves 100% metadata
    parity with the legacy ``--launch-viewer`` path.
    """
    if not cache_path or not isinstance(session_extras, Mapping) or not session_extras:
        return False
    path = os.fspath(cache_path)
    if not os.path.isfile(path):
        return False
    try:
        import h5py
        import Cache_Manifest as cache_manifest
        from desktop.Viewer_State import DIRECTORY_PROFILE_DEFAULTS, portable_session_path

        effective_dirs = dict(DIRECTORY_PROFILE_DEFAULTS)
        extra_dirs = session_extras.get("directories")
        if isinstance(extra_dirs, Mapping):
            effective_dirs.update(extra_dirs)

        with h5py.File(path, "r+") as hf:
            existing = cache_manifest.read_cache_session_config(hf)
            if not isinstance(existing, dict):
                return False
            updated = dict(existing)
            msa_raw = str(session_extras.get("msa_file") or "").strip()
            if msa_raw:
                updated["msa_file"] = portable_session_path(
                    msa_raw,
                    directories=effective_dirs,
                    project_root=project_root,
                    default_dir_key="MSA_DIR",
                )
            embed_raw = str(session_extras.get("embedding_file") or "").strip()
            if embed_raw:
                updated["embedding_file"] = portable_session_path(
                    embed_raw,
                    directories=effective_dirs,
                    project_root=project_root,
                    default_dir_key="EMBED_DIR",
                )
            ref_raw = str(session_extras.get("alignment_reference_id") or "").strip()
            if ref_raw:
                updated["alignment_reference_id"] = ref_raw
            if "alignment_offset" in session_extras and session_extras["alignment_offset"] is not None:
                try:
                    updated["alignment_offset"] = int(session_extras["alignment_offset"])
                except (TypeError, ValueError):
                    pass
            if "min_occupancy_percent" in session_extras and session_extras["min_occupancy_percent"] is not None:
                try:
                    updated["min_occupancy_percent"] = float(session_extras["min_occupancy_percent"])
                except (TypeError, ValueError):
                    pass
            if updated != existing:
                cache_manifest.write_cache_session_config_attrs(hf, updated)
                hf.flush()
                return True
    except Exception:
        return False
    return False


def update_viewer_snapshot_cache_path(
    snapshot_path: str | os.PathLike[str] | None,
    cache_path: str | os.PathLike[str],
    *,
    vr: bool = False,
) -> bool:
    """Update a per-launch Viewer settings snapshot with the generator's published cache path."""
    if not snapshot_path or not cache_path:
        return False
    target = Path(snapshot_path)
    if not target.is_file():
        return False
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            return False
        published = os.fspath(cache_path)
        if vr:
            document["TARGET_CACHE_PATH"] = published
            document["TARGET_CACHE_MODE"] = "existing"
        elif isinstance(document.get("inputs"), dict):
            document["inputs"]["TARGET_CACHE_PATH"] = published
        else:
            document["TARGET_CACHE_PATH"] = published
            document["TARGET_CACHE_MODE"] = "existing"
        target.write_text(json.dumps(document, indent=4) + "\n", encoding="utf-8")
        return True
    except (OSError, ValueError, TypeError):
        return False


# =====================================================================
# Studio-Themed Widgets
# =====================================================================

class _LineKindData(QTextBlockUserData):
    """Stores the classified severity kind on each log block for live theme refreshes."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind


class _StatusIndicator(QWidget):
    """Status indicator: animated spinner while running, semantic 16px Lucide icon otherwise."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._state = "idle"
        self._angle = 0
        self.setFixedSize(HEADER_STATUS_ICON_SIZE, HEADER_STATUS_ICON_SIZE)
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._tick)

    @property
    def state(self) -> str:
        return self._state

    def set_state(self, state: str) -> None:
        self._state = state
        if state == "running":
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
            self._angle = 0
        self.update()

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._angle = (self._angle + 30) % 360
        self.update()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._state == "running" and not self._timer.isActive():
            self._timer.start()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        state = self._state
        if state == "running":
            icon_name, token = "loader-circle", "accent"
        elif state == "success":
            icon_name, token = "check", "success"
        elif state in ("warning", "cancelled"):
            icon_name, token = "triangle-alert", "warning"
        elif state in ("danger", "failed", "error"):
            icon_name, token = "x", "danger"
        else:
            icon_name, token = "square-terminal", "text_subtle"

        icon = studio_icon(icon_name, color_token=token)
        rect = self.rect().adjusted(1, 1, -1, -1)
        if state == "running":
            center = QRectF(rect).center()
            painter.translate(center)
            painter.rotate(self._angle)
            painter.translate(-center)
        icon.paint(painter, rect, Qt.AlignmentFlag.AlignCenter)
        painter.end()


class _ElidedStatusLabel(QLabel):
    """Single-line status label that elides cleanly on the right without widening its parent."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self._full_text = str(text)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)

    def full_text(self) -> str:
        return self._full_text

    def setText(self, text: str) -> None:
        self._full_text = str(text)
        self._apply_elide()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_elide()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_elide()

    def _apply_elide(self) -> None:
        if not self.isVisible():
            super().setText(self._full_text)
            return
        available = self.contentsRect().width()
        if available <= 4:
            super().setText(self._full_text)
            return
        elided = self.fontMetrics().elidedText(
            self._full_text, Qt.TextElideMode.ElideRight, available
        )
        super().setText(elided)


class LayoutLogView(QPlainTextEdit):
    """Read-only monospace log viewport with Line_Kinds syntax coloring & smart auto-follow."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setMaximumBlockCount(MAX_LOG_LINES)
        self.document().setUndoRedoEnabled(False)
        self.document().setDocumentMargin(4)

        mono = qt_monospace_font(self.font())
        if mono.pointSizeF() > 0:
            mono.setPointSizeF(max(8.5, mono.pointSizeF() - 1.0))
        else:
            mono.setPixelSize(11)
        self.setFont(mono)

        self._classifier = Classifier()
        self._formats: dict[str, QTextCharFormat] = {}
        self._empty = True
        self._partial = False
        self.refresh_theme()

    def is_empty(self) -> bool:
        return self._empty

    def plain_log_text(self) -> str:
        return self.toPlainText()

    def clear_log(self) -> None:
        self.clear()
        self._classifier = Classifier()
        self._empty = True
        self._partial = False

    def kind_of(self, line_number: int) -> str | None:
        """Return the classified severity kind ('info', 'warning', 'error', 'success') of block ``line_number``."""
        block = self.document().findBlockByNumber(line_number)
        if not block.isValid():
            return None
        data = block.userData()
        if isinstance(data, _LineKindData):
            return data.kind
        colour = block.begin().fragment().charFormat().foreground().color().name()
        for kind, fmt in self._formats.items():
            if fmt.foreground().color().name() == colour:
                return kind
        return None

    def _build_formats(self) -> dict[str, QTextCharFormat]:
        mapping = {
            INFO: TOKENS["text_soft"],
            WARNING: TOKENS["warning"],
            ERROR: TOKENS["danger"],
            SUCCESS: TOKENS["success"],
        }
        formats: dict[str, QTextCharFormat] = {}
        for kind, color_hex in mapping.items():
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color_hex))
            formats[kind] = fmt
        return formats

    def refresh_theme(self) -> None:
        """Apply current Studio_Theme tokens to viewport, scrollbar, and existing log lines."""
        t = TOKENS
        self._formats = self._build_formats()
        bg = t["field"] if is_dark() else t["surface"]
        inner_r = max(0, t["radius_card"] - 1)
        self.setStyleSheet(
            f"QPlainTextEdit#layoutRunLogView {{"
            f" background: {bg}; color: {t['text_soft']};"
            f" border: none; border-bottom-left-radius: {inner_r}px;"
            f" border-bottom-right-radius: {inner_r}px;"
            f" padding: 4px 6px 4px 10px;"
            f" selection-background-color: {t['accent_soft']};"
            f" selection-color: {t['text']};"
            f"}}\n"
            + scroll_bar_rules(t["scroll"], t["scroll_hover"])
        )
        if not self._empty:
            bar = self.verticalScrollBar()
            pos = bar.value()
            cursor = QTextCursor(self.document())
            cursor.beginEditBlock()
            block = self.document().begin()
            while block.isValid():
                data = block.userData()
                kind = data.kind if isinstance(data, _LineKindData) else INFO
                fmt = self._formats.get(kind, self._formats[INFO])
                if block.length() > 1:
                    cursor.setPosition(block.position())
                    cursor.setPosition(
                        block.position() + block.length() - 1,
                        QTextCursor.MoveMode.KeepAnchor,
                    )
                    cursor.setCharFormat(fmt)
                block = block.next()
            cursor.endEditBlock()
            bar.setValue(pos)

    def append_lines(self, items, *, kind: str | None = None) -> None:
        """Append ``(text, partial)`` pairs with smart auto-follow scroll and Line_Kinds tinting."""
        items = list(items)
        if not items:
            return
        bar = self.verticalScrollBar()
        following = bar.value() >= bar.maximum() - 3
        cursor = QTextCursor(self.document())
        cursor.beginEditBlock()
        for raw_text, partial in items:
            text = strip_ansi(str(raw_text))
            cursor.movePosition(QTextCursor.MoveOperation.End)
            if self._partial:
                cursor.movePosition(
                    QTextCursor.MoveOperation.StartOfBlock,
                    QTextCursor.MoveMode.KeepAnchor,
                )
                cursor.removeSelectedText()
            elif not self._empty:
                cursor.insertBlock()
            resolved_kind = kind or self._classifier.kind(text, remember=not partial)
            if kind is None and _SAVED_TO_RE.match(text.strip()):
                resolved_kind = SUCCESS
            fmt = self._formats.get(resolved_kind, self._formats[INFO])
            cursor.insertText(text, fmt)
            cursor.block().setUserData(_LineKindData(resolved_kind))
            self._empty = False
            self._partial = bool(partial)
        cursor.endEditBlock()
        if following:
            bar.setValue(bar.maximum())


class LayoutRunPanel(QFrame):
    """Studio-themed embedded live layout-generation log card housed in the Tip Panel slot."""

    stop_requested = Signal()
    tips_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("layoutRunPanel")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._state = "idle"
        self._copied_active = False
        self._notice_kind = "warning"

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top header bar aligned with the Tips card's top row & ViewLogPill
        self.header_frame = QFrame(self)
        self.header_frame.setObjectName("layoutRunHeader")
        self.header_frame.setFixedHeight(HEADER_HEIGHT)
        header = QHBoxLayout(self.header_frame)
        header.setContentsMargins(HEADER_LEFT_MARGIN, 0, HEADER_RIGHT_MARGIN, 0)
        header.setSpacing(6)

        self.status_icon = _StatusIndicator(self.header_frame)
        self.status_label = _ElidedStatusLabel(
            translate("Config", "Layout Log"), self.header_frame
        )
        self.status_label.setObjectName("layoutRunStatusLabel")

        self.btn_stop = QPushButton(translate("Config", "Stop"), self.header_frame)
        self.btn_stop.setObjectName("layoutRunStopButton")
        self.btn_stop.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.setIconSize(QSize(HEADER_STOP_ICON_SIZE, HEADER_STOP_ICON_SIZE))
        self.btn_stop.setFixedHeight(HEADER_BUTTON_HEIGHT)
        self.btn_stop.setToolTip(translate("Config", "Stop Layout Generation"))
        self.btn_stop.setAccessibleName(translate("Config", "Stop Layout Generation"))
        self.btn_stop.clicked.connect(self.stop_requested.emit)
        self.btn_stop.setEnabled(False)
        self.btn_stop.hide()

        self.btn_copy = QPushButton(self.header_frame)
        self.btn_copy.setObjectName("layoutRunCopyButton")
        self.btn_copy.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy.setIconSize(QSize(HEADER_ICON_SIZE, HEADER_ICON_SIZE))
        self.btn_copy.setFixedSize(HEADER_ICON_BUTTON_SIZE, HEADER_BUTTON_HEIGHT)
        self.btn_copy.setToolTip(translate("Config", "Copy Log"))
        self.btn_copy.setAccessibleName(translate("Config", "Copy Log"))
        self.btn_copy.clicked.connect(self.copy_log)

        self.btn_tips = QPushButton(self.header_frame)
        self.btn_tips.setObjectName("layoutRunTipsButton")
        self.btn_tips.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_tips.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tips.setIconSize(QSize(HEADER_ICON_SIZE, HEADER_ICON_SIZE))
        self.btn_tips.setFixedSize(HEADER_ICON_BUTTON_SIZE, HEADER_BUTTON_HEIGHT)
        self.btn_tips.setToolTip(translate("Config", "Return to previous panel"))
        self.btn_tips.setAccessibleName(translate("Config", "Return to previous panel"))
        self.btn_tips.clicked.connect(self.tips_requested.emit)

        header.addWidget(self.status_icon, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addSpacing(2)
        header.addWidget(self.status_label, 1, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.btn_stop, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.btn_copy, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.btn_tips, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addWidget(self.header_frame)

        # Inline transient notice strip (e.g. duplicate-run warning)
        self.notice_bar = QFrame(self)
        self.notice_bar.setObjectName("layoutRunNoticeBar")
        notice_layout = QHBoxLayout(self.notice_bar)
        notice_layout.setContentsMargins(14, 5, 10, 5)
        notice_layout.setSpacing(6)
        self.notice_label = _ElidedStatusLabel("", self.notice_bar)
        self.notice_label.setObjectName("layoutRunNoticeLabel")
        notice_layout.addWidget(self.notice_label, 1)
        self.notice_bar.hide()
        root.addWidget(self.notice_bar)

        # Monospace scrollable log viewport
        self.log_view = LayoutLogView(self)
        self.log_view.setObjectName("layoutRunLogView")
        root.addWidget(self.log_view, 1)

        self._copy_timer = QTimer(self)
        self._copy_timer.setSingleShot(True)
        self._copy_timer.timeout.connect(self._reset_copy_feedback)

        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self.hide_notice)

        self.refresh_theme()

    @property
    def state(self) -> str:
        return self._state

    def sizeHint(self) -> QSize:
        return QSize(256, 148)

    def minimumSizeHint(self) -> QSize:
        return QSize(64, 52)

    def start_run(self, status_text: str | None = None) -> None:
        """Reset log and enter running state for a new layout generation job."""
        self.hide_notice()
        self.log_view.clear_log()
        self.set_state("running", status_text or translate("Config", "Generating Layout…"))

    def set_status_text(self, text: str) -> None:
        self.status_label.setText(str(text))

    def set_state(self, state: str, text: str | None = None) -> None:
        self._state = state
        self.status_icon.set_state(state)
        if text is not None:
            self.status_label.setText(text)
        running = state == "running"
        self.btn_stop.setEnabled(running)
        self.btn_stop.setVisible(running)
        self._apply_header_state_style()

    def append_lines(self, items, *, kind: str | None = None) -> None:
        self.log_view.append_lines(items, kind=kind)

    def append_line(self, text: str, *, kind: str | None = None, partial: bool = False) -> None:
        self.log_view.append_lines([(text, partial)], kind=kind)

    def show_notice(
        self,
        message: str,
        *,
        kind: str = "warning",
        duration_ms: int = NOTICE_DURATION_MS,
    ) -> None:
        """Display an inline notice bar inside the log panel (auto-hides if duration_ms > 0)."""
        self._notice_kind = kind
        self.notice_label.setText(str(message))
        self._apply_notice_style()
        self.notice_bar.show()
        self._notice_timer.stop()
        if duration_ms and duration_ms > 0:
            self._notice_timer.start(int(duration_ms))

    def hide_notice(self) -> None:
        self._notice_timer.stop()
        self.notice_bar.hide()

    def copy_log(self) -> str:
        """Copy plain log text to clipboard and show brief checkmark feedback."""
        text = self.log_view.plain_log_text()
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self._copied_active = True
        self.btn_copy.setIcon(studio_icon("check", color_token="success"))
        self.btn_copy.setToolTip(translate("Config", "Copied"))
        self._copy_timer.start(COPY_FEEDBACK_MS)
        return text

    def _reset_copy_feedback(self) -> None:
        self._copied_active = False
        self.btn_copy.setIcon(studio_icon("copy", color_token="text_subtle"))
        self.btn_copy.setToolTip(translate("Config", "Copy Log"))

    def _apply_header_state_style(self) -> None:
        t = TOKENS
        if self._state == "success":
            label_color = t["success"]
        elif self._state in ("warning", "cancelled"):
            label_color = t["warning"]
        elif self._state in ("danger", "failed", "error"):
            label_color = t["danger"]
        else:
            label_color = t["text"]
        self.status_label.setStyleSheet(
            f"QLabel#layoutRunStatusLabel {{"
            f" color: {label_color}; font-weight: 600; font-size: {HEADER_FONT_SIZE}px;"
            f" background: transparent;"
            f"}}"
        )
        self.status_label.ensurePolished()
        self.status_label._apply_elide()

    def _apply_notice_style(self) -> None:
        t = TOKENS
        dark = is_dark()
        if self._notice_kind == "danger":
            fg = t["danger"]
            bg = _rgba(t["danger"], 0.14 if dark else 0.09)
        elif self._notice_kind == "success":
            fg = t["success"]
            bg = _rgba(t["success"], 0.14 if dark else 0.09)
        else:
            fg = t["warning"]
            bg = _rgba(t["warning"], 0.16 if dark else 0.10)
        self.notice_bar.setStyleSheet(
            f"QFrame#layoutRunNoticeBar {{ background: {bg}; border: none; border-bottom: 1px solid {t['border']}; }}"
        )
        self.notice_label.setStyleSheet(
            f"QLabel#layoutRunNoticeLabel {{ color: {fg}; font-weight: 600; background: transparent; }}"
        )

    def refresh_theme(self) -> None:
        """Restyle card, header, buttons, notice bar, and log viewport from live Studio_Theme.TOKENS."""
        t = TOKENS
        dark = is_dark()
        radius = t["radius_card"]
        inner_r = max(0, radius - 1)
        danger_bg = _rgba(t["danger"], 0.15 if dark else 0.09)
        danger_hover = _rgba(t["danger"], 0.24 if dark else 0.16)
        danger_border = _rgba(t["danger"], 0.36 if dark else 0.28)
        bg = t["field"] if dark else t["surface"]

        icon_btn_inner_w = max(0, HEADER_ICON_BUTTON_SIZE - 2)
        btn_inner_h = max(0, HEADER_BUTTON_HEIGHT - 2)

        self.setStyleSheet(
            f"QFrame#layoutRunPanel {{"
            f" background: {bg}; border: 1px solid {t['border']}; border-radius: {radius}px;"
            f"}}\n"
            f"QFrame#layoutRunHeader {{"
            f" background: {t['tint']}; border: none; border-bottom: 1px solid {t['border']};"
            f" border-top-left-radius: {inner_r}px; border-top-right-radius: {inner_r}px;"
            f"}}\n"
            f"QPushButton#layoutRunCopyButton, QPushButton#layoutRunTipsButton {{"
            f" background: transparent; color: {t['text_muted']};"
            f" border: 1px solid transparent; border-radius: {HEADER_CONTROL_RADIUS}px;"
            f" padding: 0px; min-width: {icon_btn_inner_w}px; max-width: {icon_btn_inner_w}px;"
            f" min-height: {btn_inner_h}px; max-height: {btn_inner_h}px; font-weight: 400;"
            f"}}\n"
            f"QPushButton#layoutRunCopyButton:hover, QPushButton#layoutRunTipsButton:hover {{"
            f" background: {t['tint_hover']}; color: {t['text']}; border-color: {t['border']};"
            f"}}\n"
            f"QPushButton#layoutRunCopyButton:pressed, QPushButton#layoutRunTipsButton:pressed {{"
            f" background: {t['border']};"
            f"}}\n"
            f"QPushButton#layoutRunStopButton {{"
            f" background: {danger_bg}; color: {t['danger']};"
            f" border: 1px solid {danger_border}; border-radius: {HEADER_CONTROL_RADIUS}px;"
            f" padding: 0px 10px; min-height: {btn_inner_h}px; max-height: {btn_inner_h}px;"
            f" font-weight: 600; font-size: {HEADER_FONT_SIZE}px;"
            f"}}\n"
            f"QPushButton#layoutRunStopButton:hover {{"
            f" background: {danger_hover}; border-color: {t['danger']};"
            f"}}\n"
            f"QPushButton#layoutRunStopButton:disabled {{"
            f" background: transparent; color: {t['text_disabled']}; border-color: {t['border']};"
            f"}}"
        )
        self.btn_copy.setIcon(
            studio_icon(
                "check" if self._copied_active else "copy",
                color_token="success" if self._copied_active else "text_subtle",
            )
        )
        self.btn_stop.setIcon(studio_icon("square", color_token="danger"))
        self.btn_tips.setIcon(studio_icon("undo-2", color_token="text_subtle"))
        self._apply_header_state_style()
        self._apply_notice_style()
        self.status_icon.update()
        self.log_view.refresh_theme()


class ViewLogPill(QPushButton):
    """Borderless 1-click status trigger on ``tip_panel`` to return to the embedded Layout Log.

    Matches ``LayoutRunPanel``'s top-right Return button in height, vertical position,
    right-edge alignment, and icon size so toggling between Tips and Layout Log feels
    anchored in place, with explicit spacing between the terminal icon and status text.
    """

    def __init__(self, tip_panel: QWidget):
        super().__init__(translate("Config", "View Layout Log"), tip_panel)
        self._tip_panel = tip_panel
        self._state = "idle"
        self._icon_name = "square-terminal"
        self._icon_token = "text_subtle"
        self._fg_color = TOKENS["text_muted"]
        self.setObjectName("viewLayoutLogPill")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setIconSize(QSize(HEADER_ICON_SIZE, HEADER_ICON_SIZE))
        self.setFixedHeight(HEADER_BUTTON_HEIGHT)
        self.setToolTip(translate("Config", "Show the live layout generation log"))
        self.setAccessibleName(translate("Config", "View Layout Log"))
        self.hide()
        tip_panel.installEventFilter(self)
        vbar = tip_panel.verticalScrollBar() if hasattr(tip_panel, "verticalScrollBar") else None
        if vbar is not None:
            vbar.installEventFilter(self)
        self._vbar = vbar
        self.refresh_theme()

    @property
    def state(self) -> str:
        return self._state

    @property
    def icon_name(self) -> str:
        return self._icon_name

    @property
    def icon_token(self) -> str:
        return self._icon_token

    def icon_rect(self) -> QRect:
        """Rectangle where the terminal icon is painted, in local widget coordinates."""
        if self.icon().isNull():
            return QRect()
        icon_size = self.iconSize()
        iy = (self.height() - icon_size.height()) // 2
        return QRect(PILL_PAD_X, iy, icon_size.width(), icon_size.height())

    def text_rect(self) -> QRect:
        """Rectangle where the status text is painted, in local widget coordinates."""
        icon_w = self.iconSize().width() if not self.icon().isNull() else 0
        gap = PILL_ICON_TEXT_GAP if (icon_w and self.text()) else 0
        tx = PILL_PAD_X + icon_w + gap
        return QRect(tx, 0, max(0, self.width() - tx - PILL_PAD_X + 2), self.height())

    def sizeHint(self) -> QSize:
        self.ensurePolished()
        text = self.text()
        text_w = self.fontMetrics().horizontalAdvance(text) if text else 0
        icon_w = self.iconSize().width() if not self.icon().isNull() else 0
        gap = PILL_ICON_TEXT_GAP if (icon_w and text) else 0
        width = 2 * PILL_PAD_X + icon_w + gap + text_w
        return QSize(max(HEADER_ICON_BUTTON_SIZE, width), HEADER_BUTTON_HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""
        option.icon = QIcon()
        self.style().drawControl(
            QStyle.ControlElement.CE_PushButtonBevel, option, painter, self
        )
        icon_box = self.icon_rect()
        if not self.icon().isNull() and icon_box.isValid():
            mode = QIcon.Mode.Normal if self.isEnabled() else QIcon.Mode.Disabled
            self.icon().paint(painter, icon_box, Qt.AlignmentFlag.AlignCenter, mode)
        text = self.text()
        if text:
            painter.setFont(self.font())
            painter.setPen(QColor(self._fg_color))
            painter.drawText(
                self.text_rect(),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                text,
            )
        painter.end()

    def set_run_state(self, state: str, *, show_if_active: bool = True) -> None:
        """Update trigger appearance & short status text for ``state``; hides when state is 'idle'."""
        self._state = state
        if state == "running":
            self.setText(translate("Config", "Generating…"))
        elif state == "success":
            self.setText(translate("Config", "Layout Ready"))
        elif state in ("danger", "failed", "error"):
            self.setText(translate("Config", "Layout Failed"))
        elif state in ("warning", "cancelled"):
            self.setText(translate("Config", "Layout Stopped"))
        else:
            self.setText(translate("Config", "View Layout Log"))
            self.hide()
            return
        self.refresh_theme()
        self.reposition()
        if show_if_active:
            self.show()
            self.raise_()

    def reposition(self) -> None:
        panel = self._tip_panel
        if panel is None:
            return
        self.resize(self.sizeHint())
        vbar = self._vbar
        right_margin = (
            PILL_SCROLLBAR_RIGHT_GAP
            if (vbar is not None and vbar.isVisible())
            else HEADER_RIGHT_GAP
        )
        x = max(44, panel.width() - self.width() - right_margin)
        self.move(x, HEADER_BUTTON_TOP)
        self.raise_()

    def eventFilter(self, watched, event) -> bool:
        if watched is self._tip_panel and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.LayoutRequest,
        ):
            if self.isVisible():
                self.reposition()
        elif watched is self._vbar and event.type() in (
            QEvent.Type.Show,
            QEvent.Type.Hide,
        ):
            if self.isVisible():
                self.reposition()
        return super().eventFilter(watched, event)

    def refresh_theme(self) -> None:
        t = TOKENS
        dark = is_dark()
        state = self._state
        if state == "running":
            fg = t["accent"]
            icon_token = "accent"
        elif state == "success":
            fg = t["success"]
            icon_token = "success"
        elif state in ("danger", "failed", "error"):
            fg = t["danger"]
            icon_token = "danger"
        elif state in ("warning", "cancelled"):
            fg = t["warning"]
            icon_token = "warning"
        else:
            fg = t["text_muted"]
            icon_token = "text_subtle"

        hover_bg = _rgba(fg, 0.14 if dark else 0.09)
        pressed_bg = _rgba(fg, 0.22 if dark else 0.15)
        self._fg_color = fg
        self._icon_name = "square-terminal"
        self._icon_token = icon_token
        self.setIcon(studio_icon(self._icon_name, color_token=icon_token))
        self.setStyleSheet(
            f"QPushButton#viewLayoutLogPill {{"
            f" background: transparent; color: {fg};"
            f" border: none; border-radius: {HEADER_CONTROL_RADIUS}px;"
            f" padding: 0px {PILL_PAD_X}px; min-height: {HEADER_BUTTON_HEIGHT}px;"
            f" max-height: {HEADER_BUTTON_HEIGHT}px;"
            f" font-weight: 600; font-size: {HEADER_FONT_SIZE}px;"
            f"}}\n"
            f"QPushButton#viewLayoutLogPill:hover {{ background: {hover_bg}; }}\n"
            f"QPushButton#viewLayoutLogPill:pressed {{ background: {pressed_bg}; }}"
        )
        if self.isVisible():
            self.reposition()
        self.update()


class BottomInfoStack(QStackedWidget):
    """Wraps ``tip_panel`` and ``layout_run_panel`` while preserving ``tip_panel`` sizing exactly."""

    def __init__(
        self,
        tip_panel: QWidget,
        run_panel: LayoutRunPanel,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("bottomInfoStack")
        self._tip_panel = tip_panel
        self._run_panel = run_panel
        self.setContentsMargins(0, 0, 0, 0)
        self.addWidget(tip_panel)
        self.addWidget(run_panel)
        self.setCurrentWidget(tip_panel)

    def sizeHint(self) -> QSize:
        return self._tip_panel.sizeHint()

    def minimumSizeHint(self) -> QSize:
        return self._tip_panel.minimumSizeHint()

    def showing_log(self) -> bool:
        return self.currentWidget() is self._run_panel

    def show_tips(self) -> None:
        self.setCurrentWidget(self._tip_panel)

    def show_log(self) -> None:
        self.setCurrentWidget(self._run_panel)


# =====================================================================
# Hidden-Console Subprocess Controller
# =====================================================================

class LayoutRunController(QObject):
    """Runs ``Layout_Cache_Generator.py`` inside a hidden-console QProcess and streams to a panel."""

    started = Signal(str)
    lines_received = Signal(list)
    status_changed = Signal(str, str)
    finished = Signal(bool, int, str, object)

    def __init__(self, panel: LayoutRunPanel | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self._panel = panel
        self._process: QProcess | None = None
        self._splitter = Splitter()
        self._state = "idle"
        self._cancel_requested = False
        self._finished_emitted = False
        self._saved_cache_path = ""
        self._context: dict[str, Any] = {}
        self._layout_settings_path: str | None = None

        if panel is not None:
            panel.stop_requested.connect(self.stop)

    @property
    def state(self) -> str:
        return self._state

    @property
    def has_history(self) -> bool:
        return self._state != "idle"

    @property
    def saved_cache_path(self) -> str:
        return self._saved_cache_path

    def is_running(self) -> bool:
        return (
            self._state == "running"
            and self._process is not None
            and self._process.state() != QProcess.ProcessState.NotRunning
        )

    def _cleanup_process(self) -> None:
        process = self._process
        self._process = None
        if process is not None:
            try:
                process.readyReadStandardOutput.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                process.finished.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                process.errorOccurred.disconnect()
            except (TypeError, RuntimeError):
                pass
            process.deleteLater()

    @staticmethod
    def _unlink_quietly(path: str | os.PathLike[str] | None) -> None:
        if not path:
            return
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass

    def start(
        self,
        project_root: str | os.PathLike[str],
        layout_settings_path: str | os.PathLike[str] | None,
        env: Mapping[str, str] | None = None,
        *,
        launch_viewer: bool = True,
        expected_cache_path: str | None = None,
        viewer_snapshot: str | None = None,
        session_extras: Mapping[str, Any] | None = None,
        executable: str | None = None,
        command: list[str] | None = None,
        job_label: str | None = None,
    ) -> QProcess:
        """Start one layout generation subprocess with hidden console and merged output."""
        if self.is_running():
            raise RuntimeError(
                translate(
                    "Config",
                    "A layout generation is already running. Stop it before starting another.",
                )
            )

        root_dir = os.path.abspath(os.fspath(project_root))
        if command is not None:
            argv = [str(part) for part in command]
            if not argv:
                raise ValueError("command must not be empty")
        else:
            if not layout_settings_path:
                raise ValueError("layout_settings_path is required")
            generator_script = os.path.join(root_dir, "src", "Layout_Cache_Generator.py")
            if not os.path.isfile(generator_script):
                raise FileNotFoundError(f"Layout generator script not found: {generator_script}")
            argv = [
                executable or sys.executable,
                "-u",
                generator_script,
                os.fspath(layout_settings_path),
                "--delete-settings",
            ]

        self._cleanup_process()
        self._splitter = Splitter()
        self._cancel_requested = False
        self._finished_emitted = False
        self._saved_cache_path = ""
        self._layout_settings_path = (
            os.fspath(layout_settings_path) if layout_settings_path else None
        )

        # Keep viewer_env separate; strip SSN_VIEWER_SETTINGS_PATH from the generator child
        # so Config owns the viewer snapshot lifecycle cleanly.
        viewer_env = dict(os.environ if env is None else env)
        child_env = dict(viewer_env)
        child_env.pop("SSN_VIEWER_SETTINGS_PATH", None)

        self._context = {
            "project_root": root_dir,
            "layout_settings_path": self._layout_settings_path,
            "viewer_snapshot": viewer_snapshot or viewer_env.get("SSN_VIEWER_SETTINGS_PATH"),
            "viewer_env": viewer_env,
            "launch_viewer": bool(launch_viewer),
            "expected_cache_path": expected_cache_path or "",
            "session_extras": dict(session_extras) if isinstance(session_extras, Mapping) else None,
        }

        process = QProcess(self)
        process.setProgram(argv[0])
        process.setArguments(argv[1:])
        process.setWorkingDirectory(root_dir)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

        proc_env = QProcessEnvironment()
        for key, value in child_env.items():
            if value is not None:
                proc_env.insert(str(key), str(value))
        proc_env.insert("PYTHONUNBUFFERED", "1")
        proc_env.insert("PYTHONIOENCODING", "utf-8")
        process.setProcessEnvironment(proc_env)

        if hasattr(process, "setCreateProcessArgumentsModifier") and sys.platform == "win32":
            process.setCreateProcessArgumentsModifier(_no_window)

        process.readyReadStandardOutput.connect(self._on_ready_read)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)

        initial_status = job_label or translate("Config", "Generating Layout…")
        self._state = "running"
        self._process = process
        if self._panel is not None:
            self._panel.start_run(initial_status)
        self.started.emit(initial_status)
        self.status_changed.emit("running", initial_status)

        process.start()
        return process

    def stop(self, wait_ms: int = 1500) -> bool:
        """Stop the running layout generator subprocess and its descendants cleanly."""
        process = self._process
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            return False
        self._cancel_requested = True
        if self._panel is not None:
            self._panel.set_status_text(translate("Config", "Stopping…"))
        pid = process.processId()
        if pid:
            Desktop_Launcher_Monitor.stop_startup_children(pid)
        process.kill()
        if wait_ms > 0:
            process.waitForFinished(int(wait_ms))
        return True

    def _consume_pairs(self, pairs: list[tuple[str, bool]]) -> None:
        if not pairs:
            return
        cleaned_pairs: list[tuple[str, bool]] = []
        latest_summary: str | None = None
        for raw_text, partial in pairs:
            text = strip_ansi(raw_text)
            cleaned_pairs.append((text, partial))
            saved = parse_saved_cache_path(text)
            if saved:
                self._saved_cache_path = saved
            summary = parse_layout_status_line(text)
            if summary:
                latest_summary = summary

        if self._panel is not None:
            self._panel.append_lines(cleaned_pairs)
            if latest_summary and self._state == "running":
                self._panel.set_status_text(latest_summary)
        self.lines_received.emit(cleaned_pairs)
        if latest_summary and self._state == "running":
            self.status_changed.emit("running", latest_summary)

    def _drain_output(self, *, final: bool = False) -> None:
        if self._process is not None:
            raw = bytes(self._process.readAllStandardOutput())
            if raw:
                self._consume_pairs(self._splitter.feed(raw))
        if final:
            self._consume_pairs(self._splitter.finish())

    def _on_ready_read(self) -> None:
        self._drain_output(final=False)

    def _on_error(self, error: QProcess.ProcessError) -> None:
        if error != QProcess.ProcessError.FailedToStart or self._finished_emitted:
            return
        self._finished_emitted = True
        self._state = "failed"
        detail = self._process.errorString() if self._process is not None else str(error)
        message = translate("Config", "Failed to start layout generator: {error}").format(error=detail)
        self._unlink_quietly(self._layout_settings_path)
        self._unlink_quietly(self._context.get("viewer_snapshot"))
        failed_label = translate("Config", "Layout Failed")
        if self._panel is not None:
            self._panel.append_line(message, kind=ERROR)
            self._panel.set_state("danger", failed_label)
        self.status_changed.emit("danger", failed_label)
        ctx = dict(self._context)
        self._cleanup_process()
        self.finished.emit(False, -1, "", ctx)

    def _on_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        if self._finished_emitted:
            return
        self._finished_emitted = True
        self._drain_output(final=True)
        self._unlink_quietly(self._layout_settings_path)
        ctx = dict(self._context)
        self._cleanup_process()

        if self._cancel_requested:
            self._state = "cancelled"
            self._unlink_quietly(ctx.get("viewer_snapshot"))
            cancelled_label = translate("Config", "Layout Stopped")
            if self._panel is not None:
                self._panel.append_line(
                    translate("Config", "Layout generation stopped by user."), kind=WARNING
                )
                self._panel.set_state("warning", cancelled_label)
            self.status_changed.emit("warning", cancelled_label)
            self.finished.emit(False, int(exit_code), "", ctx)
            return

        if exit_status == QProcess.ExitStatus.NormalExit and int(exit_code) == 0:
            self._state = "success"
            published = self._saved_cache_path or str(ctx.get("expected_cache_path") or "")
            ready_label = translate("Config", "Layout Ready")
            if self._panel is not None:
                self._panel.set_state("success", ready_label)
            self.status_changed.emit("success", ready_label)
            self.finished.emit(True, 0, published, ctx)
            return

        self._state = "failed"
        self._unlink_quietly(ctx.get("viewer_snapshot"))
        failed_label = translate("Config", "Layout Failed")
        if self._panel is not None:
            self._panel.append_line(
                translate("Config", "Layout generator exited with code {code}.").format(code=int(exit_code)),
                kind=ERROR,
            )
            self._panel.set_state("danger", failed_label)
        self.status_changed.emit("danger", failed_label)
        self.finished.emit(False, int(exit_code), "", ctx)


__all__ = [
    "BottomInfoStack",
    "CREATE_NO_WINDOW",
    "HEADER_BUTTON_HEIGHT",
    "HEADER_BUTTON_TOP",
    "HEADER_CONTROL_RADIUS",
    "HEADER_FONT_SIZE",
    "HEADER_HEIGHT",
    "HEADER_ICON_BUTTON_SIZE",
    "HEADER_ICON_SIZE",
    "HEADER_LEFT_MARGIN",
    "HEADER_RIGHT_GAP",
    "HEADER_RIGHT_MARGIN",
    "HEADER_STATUS_ICON_SIZE",
    "HEADER_STOP_ICON_SIZE",
    "LayoutLogView",
    "LayoutRunController",
    "LayoutRunPanel",
    "MAX_LOG_LINES",
    "PILL_ICON_TEXT_GAP",
    "PILL_PAD_X",
    "PILL_SCROLLBAR_RIGHT_GAP",
    "SUCCESS",
    "ViewLogPill",
    "enrich_cache_session_config",
    "parse_layout_status_line",
    "parse_saved_cache_path",
    "update_viewer_snapshot_cache_path",
]
