# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Tabbed floating Session card for the EMAP-SSN Viewer.

Replaces the legacy vertically stacked ControlsCard when a Viewer session
controller is present, separating SSN (5 tabs: Session, Physics, Visual,
Jobs, Info) from UMAP / PaCMAP manifold sessions (4 tabs: Session, Visual,
Jobs, Info — no Physics tab and no Edge Opacity Auto toggle).

Design invariants:
* Studio Theme tokens (`desktop.Studio_Theme.TOKENS`) govern all fills,
  hairline borders, pill tab tracks, switches, badges, and Lucide icons in
  Light, Dark, all Theme Colors, and High Contrast modes.
* Canvas-friendly focus: non-text controls (tab pills, buttons, switches,
  sliders, read-only PathFields) keep ``NoFocus`` so ``[ENTER]`` still opens
  the Viewer command line; editable inputs (text fields, spinboxes, combo
  boxes) use ``ClickFocus``, commit on Enter / cancel on Esc, and return
  keyboard focus to the parent canvas immediately when done.
* ``PathField`` Ctrl+C / Ctrl+A copying works via an event filter on the
  parent canvas while the command line is closed and no editable input inside
  the card holds focus.
* Mouse and wheel events inside the card never leak through to the canvas.
"""

from __future__ import annotations

from copy import deepcopy
import math
import time

from PySide6 import QtCore
from PySide6.QtCore import QT_TRANSLATE_NOOP, QEvent, QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
import shiboken6

from Command_Declarations import session_file_pickers
from desktop.Desktop_App import (
    ToggleSwitch,
    add_combo_options,
    apply_color_swatch,
    combo_value,
    fit_buttons_to_text,
    installed_language,
    open_color_picker,
    select_combo_value,
    translate,
)
from desktop.Studio_Theme import (
    TOKENS,
    icon_button,
    key_cap_qss,
    set_role,
    studio_icon,
)
from desktop.Viewer_Colors import (
    AUTO_COLOR,
    FIXED_DEFAULT_NODE_BOUNDARY_COLOR,
    auto_color_pair,
    is_valid_viewer_color,
    normalize_color_setting,
    supports_auto_color,
)
from desktop.Viewer_Jobs_Card import JobsSection, section_qss
from desktop.Viewer_State import (
    DESKTOP_VISUAL_PROFILE_DEFAULTS,
    INPUT_PROFILE_DEFAULTS,
    PHYSICS_PROFILE_DEFAULTS,
    PROFILE_RANGES,
    VISUAL_PROFILE_DEFAULTS,
    alias_form,
    capture_cutoff_snapshot,
)
from desktop.Viewer_Widgets import (
    ControlsCard,
    FIXED_NOTE,
    PICK_TOOLTIPS,
    PathField,
    SESSION_FILES,
    card_close_button,
    card_qss,
    card_separator,
    controls_rows,
    display_path,
    paint_card,
    with_separators,
)
from utilities import Desktop_Open
from utilities.Help_Pages import command_list_path


# =====================================================================
# Shared Metadata & Constants
# =====================================================================

EDGE_FILTER_MODE_SCORE = "similarity_threshold"
EDGE_FILTER_MODE_TOP_PERCENT = "top_edge_percent"
TAB_JOBS = "jobs"
CACHE_LOADED_PROFILE = "(cache saved)"
# Shared top header row height across all tabs so the first solid separator
# aligns at the exact same vertical rhythm as the Saved Config combo row (28 px).
_TAB_HEADER_ROW_HEIGHT = 28
# Shared horizontal gap between the widest label column and the aligned control
# column across SessionTab, PhysicsTab, and VisualTab.
_TAB_LABEL_FIELD_GAP = 14


def _measure_label_width(label, text=None):
    """Return exact rendered pixel width required by ``label`` for ``text`` (or its current text)."""
    label.ensurePolished()
    if text is None or text == label.text():
        return max(
            label.sizeHint().width(),
            math.ceil(label.fontMetrics().horizontalAdvance(label.text())),
        )
    previous = label.text()
    label.setText(text)
    try:
        return max(
            label.sizeHint().width(),
            math.ceil(label.fontMetrics().horizontalAdvance(text)),
        )
    finally:
        label.setText(previous)

_COLOR_SPECS = (
    ("BACKGROUND_COLOR", QT_TRANSLATE_NOOP("Config", "Background Color:")),
    ("TEXT_COLOR", QT_TRANSLATE_NOOP("Config", "Text Color:")),
    ("INITIAL_NODE_COLOR", QT_TRANSLATE_NOOP("Config", "Default Node Color:")),
    ("HOVER_COLOR", QT_TRANSLATE_NOOP("Config", "Highlight Color:")),
    ("CONNECTED_NODE_COLOR", QT_TRANSLATE_NOOP("Config", "Connected Node Color:")),
    ("EDGE_COLOR", QT_TRANSLATE_NOOP("Config", "Edge Color:")),
    ("NODE_BOUNDARY_COLOR", QT_TRANSLATE_NOOP("Config", "Node Boundary Color:")),
)

_VISUAL_SWITCH_SPECS = (
    ("FEWER_EDGES_WHILE_MOVING", QT_TRANSLATE_NOOP("ViewerControls", "Fewer Edges Drawn While Moving:")),
    ("LOW_RESOURCE_ANIMATIONS", QT_TRANSLATE_NOOP("ViewerControls", "No Zoom Animation:")),
    ("LOW_RESOURCE_DRAWING", QT_TRANSLATE_NOOP("ViewerControls", "Update Colors After Mouse Release:")),
    ("LOW_RESOURCE_WEBSERVER", QT_TRANSLATE_NOOP("ViewerControls", "Update Web Pages After Mouse Release:")),
    ("SHOW_FPS", QT_TRANSLATE_NOOP("ViewerControls", "Show FPS:")),
)

_VISUAL_SLIDER_SPECS = (
    ("TEXT_SIZE", QT_TRANSLATE_NOOP("Config", "Text Size:"), "int", 1.0, 0),
    ("NODE_SIZE", QT_TRANSLATE_NOOP("Config", "Node Size:"), "int", 1.0, 0),
    ("EDGE_WIDTH", QT_TRANSLATE_NOOP("Config", "Edge Width:"), "float", 10.0, 1),
    ("NODE_BOUNDARY_WIDTH", QT_TRANSLATE_NOOP("Config", "Node Boundary Width:"), "float", 10.0, 1),
    ("EDGE_ALPHA", QT_TRANSLATE_NOOP("Config", "Edge Opacity:"), "float", 100.0, 2),
)

_PHYSICS_FORCE_SPECS = (
    ("SPRING_K", QT_TRANSLATE_NOOP("ViewerControls", "Spring K:"), 10.0, 1),
    ("COULOMB_K", QT_TRANSLATE_NOOP("ViewerControls", "Coulomb K:"), 10.0, 1),
    ("COULOMB_CUTOFF", QT_TRANSLATE_NOOP("ViewerControls", "Coulomb Cutoff:"), 10.0, 1),
    ("DAMPING", QT_TRANSLATE_NOOP("ViewerControls", "Damping:"), 100.0, 2),
)

_VISUAL_SNAPSHOT_DEFAULTS = {**VISUAL_PROFILE_DEFAULTS, **DESKTOP_VISUAL_PROFILE_DEFAULTS}


class _SettingsHistory:
    """Independent bounded undo/redo stack of immutable settings snapshots.

    Each entry records a ``(before_snapshot, after_snapshot)`` transition as
    deep-copied dicts so external mutation never corrupts history. Supports
    optional time-window coalescing for consecutive rapid edits to the same
    single control key.
    """

    DEFAULT_MAX_ENTRIES = 50
    DEFAULT_COALESCE_SECONDS = 0.4

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        *,
        coalesce_seconds: float = DEFAULT_COALESCE_SECONDS,
        clock=None,
    ):
        self._max_entries = max(1, int(max_entries))
        self._coalesce_seconds = max(0.0, float(coalesce_seconds))
        self._clock = time.monotonic if clock is None else clock
        self._undo_stack: list[tuple[dict, dict]] = []
        self._redo_stack: list[tuple[dict, dict]] = []
        self._current: dict | None = None
        self._last_coalesce_key: str | None = None
        self._last_record_time: float = 0.0

    @staticmethod
    def _copy_snapshot(snapshot: dict | None) -> dict:
        return deepcopy(dict(snapshot)) if isinstance(snapshot, dict) else {}

    @staticmethod
    def _values_equal(left, right) -> bool:
        if type(left) is bool or type(right) is bool:
            return type(left) is type(right) and left == right
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            fl, fr = float(left), float(right)
            if not (math.isfinite(fl) and math.isfinite(fr)):
                return fl == fr
            return math.isclose(fl, fr, rel_tol=1e-9, abs_tol=1e-9)
        return left == right

    @classmethod
    def snapshots_equal(cls, left: dict | None, right: dict | None) -> bool:
        """Compare two settings snapshots, ignoring transient ``_``-prefixed metadata keys."""
        if not isinstance(left, dict) or not isinstance(right, dict):
            return left == right
        left_keys = {k for k in left if not str(k).startswith("_")}
        right_keys = {k for k in right if not str(k).startswith("_")}
        if not left_keys and not right_keys:
            left_keys = set(left.keys())
            right_keys = set(right.keys())
        if left_keys != right_keys:
            return False
        return all(cls._values_equal(left[k], right[k]) for k in left_keys)

    def reset(self, initial_snapshot: dict | None = None) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._current = self._copy_snapshot(initial_snapshot) if initial_snapshot is not None else None
        self._last_coalesce_key = None
        self._last_record_time = 0.0

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def undo_count(self) -> int:
        return len(self._undo_stack)

    def redo_count(self) -> int:
        return len(self._redo_stack)

    def current(self) -> dict | None:
        return None if self._current is None else self._copy_snapshot(self._current)

    def record(
        self,
        before_snapshot: dict,
        after_snapshot: dict,
        *,
        coalesce_key: str | None = None,
        now: float | None = None,
    ) -> bool:
        before = self._copy_snapshot(before_snapshot)
        after = self._copy_snapshot(after_snapshot)
        if self.snapshots_equal(before, after):
            return False

        timestamp = float(self._clock()) if now is None else float(now)
        can_coalesce = (
            coalesce_key is not None
            and bool(self._undo_stack)
            and self._last_coalesce_key == coalesce_key
            and (timestamp - self._last_record_time) <= self._coalesce_seconds
        )
        if can_coalesce:
            orig_before, _prev_after = self._undo_stack[-1]
            if self.snapshots_equal(orig_before, after):
                self._undo_stack.pop()
                self._redo_stack.clear()
                self._current = self._copy_snapshot(orig_before)
                self._last_coalesce_key = None
                self._last_record_time = 0.0
                return False
            self._undo_stack[-1] = (orig_before, after)
            self._redo_stack.clear()
            self._current = self._copy_snapshot(after)
            self._last_record_time = timestamp
            return True

        self._undo_stack.append((before, after))
        if len(self._undo_stack) > self._max_entries:
            del self._undo_stack[:-self._max_entries]
        self._redo_stack.clear()
        self._current = self._copy_snapshot(after)
        self._last_coalesce_key = coalesce_key
        self._last_record_time = timestamp
        return True

    def undo(self) -> dict | None:
        if not self._undo_stack:
            return None
        before, after = self._undo_stack.pop()
        self._redo_stack.append((before, after))
        self._current = self._copy_snapshot(before)
        self._last_coalesce_key = None
        self._last_record_time = 0.0
        return self._copy_snapshot(before)

    def redo(self) -> dict | None:
        if not self._redo_stack:
            return None
        before, after = self._redo_stack.pop()
        self._undo_stack.append((before, after))
        self._current = self._copy_snapshot(after)
        self._last_coalesce_key = None
        self._last_record_time = 0.0
        return self._copy_snapshot(after)


def _score_mode_labels():
    return [
        ("global", translate("Config", "Global (Needleman-Wunsch)", "alignment score mode")),
        ("local", translate("Config", "Local (Smith-Waterman)", "alignment score mode")),
    ]


def _normalization_labels():
    return {
        "alignment_length": translate("Config", "Alignment Length", "normalization"),
        "shorter_sequence": translate("Config", "Shorter Sequence", "normalization"),
        "longer_sequence": translate("Config", "Longer Sequence", "normalization"),
        "average_sequence": translate("Config", "Average Sequence", "normalization"),
    }


def _safe_float(value, default):
    try:
        num = float(value)
        return num if math.isfinite(num) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _viewer_live_counts_and_cached_spec(viewer):
    """Inspect a viewer (if present) for active node count, effective edge count, and cached live device."""
    active_count = 0
    edge_count = 0
    cached_spec = None
    if viewer is None:
        return active_count, edge_count, cached_spec

    pos = getattr(viewer, "pos", None)
    if pos is not None:
        try:
            active_count = int(len(pos))
        except Exception:
            active_count = 0
    else:
        overview_fn = getattr(viewer, "_session_overview", None)
        if callable(overview_fn):
            try:
                info = overview_fn() or {}
                active_count = _safe_int(info.get("visible_node_count") or info.get("node_count"), 0)
            except Exception:
                active_count = 0

    eff_edges = getattr(viewer, "effective_edges", None)
    if eff_edges is not None:
        try:
            edge_count = int(len(eff_edges))
        except Exception:
            edge_count = 0
    elif getattr(viewer, "edges", None) is not None:
        try:
            snap = capture_cutoff_snapshot(viewer)
            edge_count = int(snap.effective_edge_count if snap.active else snap.loaded_edge_count)
        except Exception:
            try:
                edge_count = int(len(viewer.edges))
            except Exception:
                edge_count = 0
    else:
        overview_fn = getattr(viewer, "_session_overview", None)
        if callable(overview_fn):
            try:
                info = overview_fn() or {}
                edge_count = _safe_int(info.get("shown_edge_count") or info.get("edge_count"), 0)
            except Exception:
                edge_count = 0

    live_sim = getattr(viewer, "live_sim", None)
    if live_sim is not None:
        worker = getattr(live_sim, "_worker", None)
        for spec in (
            getattr(worker, "used_device_spec", None) if worker is not None else None,
            getattr(live_sim, "used_device_spec", None),
            getattr(live_sim, "_cached_device_spec", None),
        ):
            if isinstance(spec, str) and spec.strip():
                cached_spec = spec.strip()
                break
    return active_count, edge_count, cached_spec


def _resolve_auto_device_label(controller, settings=None):
    """Resolve the human-readable device name that live simulation 'auto' will select."""
    if isinstance(settings, dict):
        for key in ("resolved_auto_device", "_resolved_auto_device"):
            val = settings.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    if controller is not None:
        resolver = getattr(controller, "resolved_auto_device_label", None)
        if callable(resolver):
            try:
                val = resolver()
                if isinstance(val, str) and val.strip():
                    return val.strip()
            except Exception:
                pass

    viewer = None
    if controller is not None:
        viewer = getattr(controller, "_viewer", None)
        if viewer is None:
            viewer = getattr(controller, "viewer", None)

    active_count, edge_count, cached_spec = _viewer_live_counts_and_cached_spec(viewer)
    try:
        from desktop import Viewer_Live_Sim

        def _noop_report(*_args, **_kwargs):
            return None

        select_fn = Viewer_Live_Sim._select_live_device
        try:
            candidate = select_fn(
                "auto",
                active_count,
                edge_count,
                cached_spec=cached_spec,
                report=_noop_report,
                probe_kernels=False,
            )
        except TypeError as exc:
            if "probe_kernels" not in str(exc):
                raise
            candidate = select_fn(
                "auto",
                active_count,
                edge_count,
                cached_spec=cached_spec,
                report=_noop_report,
            )
    except Exception:
        return "CPU"

    if candidate is None or getattr(candidate, "is_cpu", False):
        return "CPU"
    name = getattr(candidate, "display_name", None) or getattr(candidate, "label", None)
    text = "" if name is None else str(name).strip()
    return text or "CPU"


def _normalize_loaded_pool(raw_pool, fallback_settings):
    """Extract normalized (alignment_score, norm_mode, top_edge_percent, similarity_threshold)."""
    source = raw_pool if isinstance(raw_pool, dict) else {}

    def pick(upper, lower, fallback_key=None):
        if upper in source:
            return source[upper]
        if lower in source:
            return source[lower]
        if fallback_key is not None and isinstance(fallback_settings, dict):
            return fallback_settings.get(fallback_key)
        return None

    align = pick("ALIGNMENT_SCORE", "alignment_score", "ALIGNMENT_SCORE")
    norm = pick("NORM_MODE", "normalization", "NORM_MODE")
    if norm is None:
        norm = pick("NORM_MODE", "norm_mode", "NORM_MODE")
    top = pick("TOP_EDGE_PERCENT", "top_edge_percent", "TOP_EDGE_PERCENT")
    thresh = pick("SIMILARITY_THRESHOLD", "similarity_threshold", "SIMILARITY_THRESHOLD")
    top_val = None if top is None else _safe_float(top, 1.0)
    thresh_val = None if thresh is None else _safe_float(thresh, 0.0)
    return {
        "alignment_score": None if align is None else str(align),
        "normalization": None if norm is None else str(norm),
        "top_edge_percent": top_val,
        "similarity_threshold": thresh_val,
    }


# =====================================================================
# Canvas-Friendly Input Controls (Focus & Wheel Isolation)
# =====================================================================

class _CanvasLineEdit(QLineEdit):
    """Editable line edit inside a canvas overlay card.

    Takes keyboard focus only when clicked (ClickFocus), commits on Enter or
    focus loss, cancels back to the last committed value on Esc, and returns
    keyboard focus to the canvas on Enter / Esc.
    """

    committed = Signal(str)
    cancelled = Signal()
    return_focus_requested = Signal()

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._committed = text
        self._reverting = False

    def set_committed_text(self, text):
        text = "" if text is None else str(text)
        self._committed = text
        blocked = self.blockSignals(True)
        try:
            self.setText(text)
        finally:
            self.blockSignals(blocked)

    def committed_text(self):
        return self._committed

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            current = self.text()
            self._committed = current
            self.committed.emit(current)
            self.clearFocus()
            self.return_focus_requested.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._reverting = True
            try:
                self.set_committed_text(self._committed)
                self.cancelled.emit()
                self.clearFocus()
                self.return_focus_requested.emit()
            finally:
                self._reverting = False
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if not self._reverting and self.text() != self._committed:
            self._committed = self.text()
            self.committed.emit(self._committed)

    def wheelEvent(self, event):
        event.ignore()


class _CanvasIntSpinBox(QSpinBox):
    """Integer spinbox inside a canvas overlay card with Enter/Esc focus handoff."""

    committed = Signal(int)
    return_focus_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setKeyboardTracking(False)
        self._committed = self.value()
        self._reverting = False
        self.valueChanged.connect(self._on_value_changed)

    def set_committed_value(self, value):
        blocked = self.blockSignals(True)
        try:
            self.setValue(int(value))
            self._committed = self.value()
            if self.lineEdit() is not None:
                self.lineEdit().setText(f"{self.prefix()}{self.textFromValue(self._committed)}{self.suffix()}")
        finally:
            self.blockSignals(blocked)

    def _on_value_changed(self, value):
        if not self._reverting:
            self._committed = int(value)
            self.committed.emit(self._committed)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            before = self._committed
            self.interpretText()
            after = self.value()
            if after == before:
                # Re-emit committed when unchanged on explicit Enter? Only if text had edits;
                # valueChanged already fired when value changed.
                pass
            self.clearFocus()
            self.return_focus_requested.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._reverting = True
            try:
                self.set_committed_value(self._committed)
                self.clearFocus()
                self.return_focus_requested.emit()
            finally:
                self._reverting = False
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _CanvasFloatSpinBox(QDoubleSpinBox):
    """Float spinbox inside a canvas overlay card with Enter/Esc focus handoff."""

    committed = Signal(float)
    return_focus_requested = Signal()

    def __init__(self, parent=None, *, trim_trailing_zeros=False):
        self._trim_trailing_zeros = bool(trim_trailing_zeros)
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setKeyboardTracking(False)
        self._committed = self.value()
        self._reverting = False
        self.valueChanged.connect(self._on_value_changed)

    def textFromValue(self, value):
        if not self._trim_trailing_zeros:
            return super().textFromValue(value)
        decimals = self.decimals()
        formatted = f"{float(value):.{decimals}f}"
        if "." in formatted:
            formatted = formatted.rstrip("0").rstrip(".")
        if formatted in ("", "-0"):
            formatted = "0"
        dec_point = self.locale().decimalPoint()
        if dec_point and dec_point != ".":
            formatted = formatted.replace(".", dec_point)
        return formatted

    def set_committed_value(self, value):
        blocked = self.blockSignals(True)
        try:
            self.setValue(float(value))
            self._committed = float(self.value())
            if self.lineEdit() is not None:
                self.lineEdit().setText(f"{self.prefix()}{self.textFromValue(self._committed)}{self.suffix()}")
        finally:
            self.blockSignals(blocked)

    def _on_value_changed(self, value):
        if not self._reverting:
            self._committed = float(value)
            self.committed.emit(self._committed)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.interpretText()
            self.clearFocus()
            self.return_focus_requested.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._reverting = True
            try:
                self.set_committed_value(self._committed)
                self.clearFocus()
                self.return_focus_requested.emit()
            finally:
                self._reverting = False
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _CanvasComboBox(QComboBox):
    """Combo box inside a canvas overlay card: ignores wheel, returns focus after popup."""

    return_focus_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(6)

    def wheelEvent(self, event):
        event.ignore()

    def hidePopup(self):
        super().hidePopup()
        self.clearFocus()
        self.return_focus_requested.emit()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clearFocus()
            self.return_focus_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class _NoScrollSlider(QSlider):
    """Horizontal slider that takes no keyboard focus and ignores mouse wheel events."""

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def wheelEvent(self, event):
        event.ignore()


class _TabScrollArea(QScrollArea):
    """Vertical scroll container for each tab pane, keeping canvas wheel isolated."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sessionTabScroll")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        for widget in (self, self.viewport(), self.verticalScrollBar(), self.horizontalScrollBar()):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def wheelEvent(self, event):
        bar = self.verticalScrollBar()
        delta_y = event.angleDelta().y() or event.pixelDelta().y()
        can_scroll = (
            bar.maximum() > 0
            and (
                (delta_y < 0 and bar.value() < bar.maximum())
                or (delta_y > 0 and bar.value() > bar.minimum())
            )
        )
        if can_scroll:
            super().wheelEvent(event)
            event.accept()
            return
        # Ignore so ViewerSessionCardBase.wheelEvent accepts and prevents canvas zoom.
        event.ignore()


# =====================================================================
# Composite Control Rows (Slider+Spinbox, Color Swatch+Hex+Picker)
# =====================================================================

class _SliderSpinRow(QWidget):
    """Synchronized horizontal slider + spinbox row (linear or logarithmic), with optional Auto switch."""

    value_changed = Signal(object)
    auto_toggled = Signal(bool)
    drag_started = Signal()
    drag_finished = Signal()
    return_focus_requested = Signal()

    def __init__(
        self,
        *,
        kind="float",
        minimum=0.0,
        maximum=1.0,
        scale=10.0,
        decimals=1,
        value=0.0,
        allow_auto=False,
        auto_checked=False,
        parent=None,
    ):
        super().__init__(parent)
        self._kind = kind
        self._min = float(minimum)
        self._max = float(maximum)
        self._scale = float(scale)
        self._decimals = int(decimals)
        self._syncing = False
        self._last_change_source = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.auto_switch = None
        if allow_auto:
            self.auto_switch = ToggleSwitch(
                translate("Config", "Auto ON"),
                translate("Config", "Auto OFF"),
                self,
            )
            self.auto_switch.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.auto_switch.setCursor(Qt.CursorShape.PointingHandCursor)
            self.auto_switch.setChecked(bool(auto_checked))
            self.auto_switch.toggled.connect(self._on_auto_toggled)
            layout.addWidget(self.auto_switch)

        self.slider = _NoScrollSlider(self)
        if kind == "int":
            self.slider.setRange(int(round(self._min)), int(round(self._max)))
            self.spinbox = _CanvasIntSpinBox(self)
            self.spinbox.setRange(int(round(self._min)), int(round(self._max)))
        elif kind == "log_int":
            self.slider.setRange(0, 100)
            self.spinbox = _CanvasIntSpinBox(self)
            self.spinbox.setRange(int(round(self._min)), int(round(self._max)))
        elif kind == "log_float":
            self.slider.setRange(0, 1000)
            self.spinbox = _CanvasFloatSpinBox(self)
            self.spinbox.setRange(self._min, self._max)
            self.spinbox.setDecimals(self._decimals)
            self.spinbox.setSingleStep(1.0)
        else:
            self.slider.setRange(int(round(self._min * self._scale)), int(round(self._max * self._scale)))
            self.spinbox = _CanvasFloatSpinBox(self)
            self.spinbox.setRange(self._min, self._max)
            self.spinbox.setDecimals(self._decimals)
            self.spinbox.setSingleStep(1.0 / self._scale)

        self.spinbox.setFixedWidth(68)
        self.spinbox.return_focus_requested.connect(self.return_focus_requested)

        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spinbox)

        self.set_value(value)
        if self.auto_switch is not None:
            self._apply_auto_enabled(self.auto_switch.isChecked())

        self.slider.sliderPressed.connect(self.drag_started)
        self.slider.sliderReleased.connect(self.drag_finished)
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.spinbox.committed.connect(self._on_spinbox_committed)

    @property
    def last_change_source(self):
        return self._last_change_source

    def _value_to_slider(self, value):
        if self._kind == "int":
            return int(round(max(self._min, min(self._max, float(value)))))
        if self._kind == "log_int":
            clamped = max(self._min, min(self._max, float(value)))
            lo_log = math.log10(max(1.0, self._min))
            hi_log = math.log10(max(self._min + 1.0, self._max))
            frac = (math.log10(clamped) - lo_log) / max(1e-9, hi_log - lo_log)
            return int(round(frac * 100.0))
        if self._kind == "log_float":
            clamped = max(self._min, min(self._max, float(value)))
            lo_log = math.log(max(1e-9, self._min))
            hi_log = math.log(max(self._min + 1e-6, self._max))
            frac = (math.log(clamped) - lo_log) / max(1e-9, hi_log - lo_log)
            return int(round(frac * 1000.0))
        return int(round(max(self._min, min(self._max, float(value))) * self._scale))

    def _slider_to_value(self, pos):
        if self._kind == "int":
            return int(pos)
        if self._kind == "log_int":
            lo_log = math.log10(max(1.0, self._min))
            hi_log = math.log10(max(self._min + 1.0, self._max))
            return int(round(10.0 ** (lo_log + (hi_log - lo_log) * (pos / 100.0))))
        if self._kind == "log_float":
            lo_log = math.log(max(1e-9, self._min))
            hi_log = math.log(max(self._min + 1e-6, self._max))
            return round(math.exp(lo_log + (hi_log - lo_log) * (pos / 1000.0)), self._decimals)
        return round(pos / self._scale, self._decimals)

    def value(self):
        return self.spinbox.value()

    def set_value(self, value):
        self._syncing = True
        try:
            if self._kind in ("int", "log_int"):
                val = _safe_int(value, int(round(self._min)))
                val = max(int(round(self._min)), min(int(round(self._max)), val))
                self.spinbox.set_committed_value(val)
            else:
                val = _safe_float(value, self._min)
                val = max(self._min, min(self._max, val))
                self.spinbox.set_committed_value(val)
            blocked = self.slider.blockSignals(True)
            try:
                self.slider.setValue(self._value_to_slider(val))
            finally:
                self.slider.blockSignals(blocked)
        finally:
            self._syncing = False

    def set_auto_checked(self, checked):
        if self.auto_switch is None:
            return
        self._syncing = True
        try:
            blocked = self.auto_switch.blockSignals(True)
            try:
                self.auto_switch.setChecked(bool(checked))
            finally:
                self.auto_switch.blockSignals(blocked)
            self._apply_auto_enabled(bool(checked))
        finally:
            self._syncing = False

    def _apply_auto_enabled(self, auto_on):
        self.slider.setEnabled(not auto_on)
        self.spinbox.setEnabled(not auto_on)

    def _on_auto_toggled(self, checked):
        self._apply_auto_enabled(bool(checked))
        if not self._syncing:
            self.auto_toggled.emit(bool(checked))

    def _on_slider_changed(self, pos):
        if self._syncing:
            return
        val = self._slider_to_value(pos)
        self._syncing = True
        try:
            self.spinbox.set_committed_value(val)
        finally:
            self._syncing = False
        self._last_change_source = "slider"
        self.value_changed.emit(val)

    def _on_spinbox_committed(self, val):
        if self._syncing:
            return
        self._syncing = True
        try:
            blocked = self.slider.blockSignals(True)
            try:
                self.slider.setValue(self._value_to_slider(val))
            finally:
                self.slider.blockSignals(blocked)
        finally:
            self._syncing = False
        self._last_change_source = "spinbox"
        self.value_changed.emit(val)


class _ColorFieldRow(QWidget):
    """Swatch + hex/auto input + Pick button row reusing Desktop_App.ColorPicker."""

    color_changed = Signal(str, str)
    picker_opened = Signal(str)
    picker_closed = Signal(str)
    return_focus_requested = Signal()

    def __init__(self, key, value, parent=None):
        super().__init__(parent)
        self.key = key
        self.allow_auto = supports_auto_color(key)
        self.auto_pair = auto_color_pair(key)
        self._syncing = False
        self._last_applied = ""
        self.picker = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.swatch = QPushButton(self)
        self.swatch.setObjectName("sessionColorSwatch")
        self.swatch.setFixedSize(20, 20)
        self.swatch.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.swatch.setCursor(Qt.CursorShape.PointingHandCursor)

        self.field = _CanvasLineEdit("", self)
        self.field.setObjectName("sessionColorField")
        self.field.return_focus_requested.connect(self.return_focus_requested)

        self.pick_button = icon_button("palette", translate("Config", "Pick color"), self)
        self.pick_button.setObjectName("colorPickButton")
        self.pick_button.setFixedWidth(ControlsCard.PICK_WIDTH)
        self.pick_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.pick_button.setCursor(Qt.CursorShape.PointingHandCursor)

        layout.addWidget(self.swatch)
        layout.addWidget(self.field, 1)
        layout.addWidget(self.pick_button)

        self.set_value(value)

        self.field.textChanged.connect(self._on_text_changed)
        self.field.committed.connect(self._on_committed)
        self.field.cancelled.connect(self._on_cancelled)
        self.swatch.clicked.connect(self.open_picker)
        self.pick_button.clicked.connect(self.open_picker)

    def _fallback_default(self):
        return AUTO_COLOR if self.allow_auto else FIXED_DEFAULT_NODE_BOUNDARY_COLOR

    def value(self):
        return self._last_applied

    def set_value(self, value):
        normalized = normalize_color_setting(value, key=self.key)
        if not is_valid_viewer_color(normalized, key=self.key):
            normalized = self._fallback_default()
        self._syncing = True
        try:
            self._last_applied = normalized
            self.field.set_committed_text(normalized)
            self.refresh_swatch()
        finally:
            self._syncing = False

    def refresh_swatch(self):
        apply_color_swatch(
            self.swatch,
            self._last_applied,
            auto_colors=self.auto_pair,
            size=20,
        )

    def refresh_theme(self):
        self.pick_button.setIcon(studio_icon("palette"))
        self.refresh_swatch()

    def _on_text_changed(self, text):
        if self._syncing:
            return
        normalized = normalize_color_setting(text, key=self.key)
        if is_valid_viewer_color(normalized, key=self.key):
            apply_color_swatch(self.swatch, normalized, auto_colors=self.auto_pair, size=20)
            if normalized != self._last_applied:
                self._last_applied = normalized
                self.field._committed = normalized
                self.color_changed.emit(self.key, normalized)

    def _on_committed(self, text):
        if self._syncing:
            return
        normalized = normalize_color_setting(text, key=self.key)
        if not is_valid_viewer_color(normalized, key=self.key):
            # Restore last valid color if user left invalid text behind.
            self.set_value(self._last_applied)
            return
        if self.field.text() != normalized:
            self.field.set_committed_text(normalized)
        apply_color_swatch(self.swatch, normalized, auto_colors=self.auto_pair, size=20)
        if normalized != self._last_applied:
            self._last_applied = normalized
            self.color_changed.emit(self.key, normalized)

    def _on_cancelled(self):
        self.refresh_swatch()

    def open_picker(self):
        self.close_picker()
        self.picker_opened.emit(self.key)
        picker = open_color_picker(
            self.pick_button,
            self.field,
            allow_auto=self.allow_auto,
            auto_colors=self.auto_pair,
        )
        self.picker = picker
        picker.installEventFilter(self)
        picker.destroyed.connect(lambda *_args, p=picker: self._finish_picker(p))
        return picker

    def _finish_picker(self, picker):
        if self.picker is not picker:
            return
        self.picker = None
        if shiboken6.isValid(picker):
            picker.removeEventFilter(self)
        self.picker_closed.emit(self.key)
        self.return_focus_requested.emit()

    def eventFilter(self, watched, event):
        if watched is self.picker and event.type() in (QEvent.Type.Close, QEvent.Type.Hide):
            self._finish_picker(watched)
        return super().eventFilter(watched, event)

    def close_picker(self):
        picker = self.picker
        if picker is not None and shiboken6.isValid(picker):
            picker.close()
        if self.picker is picker and picker is not None:
            self._finish_picker(picker)


# =====================================================================
# Tab 1: Session (SSN Variant & UMAP / PaCMAP Variant)
# =====================================================================

class SessionTab(QWidget):
    """Session overview, attachments, alignment parameters, and SSN/Manifold controls."""

    LABEL_FIELD_GAP = _TAB_LABEL_FIELD_GAP

    return_focus_requested = Signal()
    _manifold_progress_sig = Signal(object)
    _manifold_finished_sig = Signal(bool, str)

    def __init__(
        self,
        controller,
        *,
        layout_mode,
        session=None,
        pickers=None,
        on_pick_file=None,
        on_field_touched=None,
        on_field_selected=None,
        on_refresh_requested=None,
        parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("sessionTabBody")
        self.controller = controller
        self.layout_mode = layout_mode
        self.session = session
        self.pickers = dict(pickers or {})
        self._on_pick_file = on_pick_file
        self._on_field_touched = on_field_touched
        self._on_field_selected = on_field_selected
        self._on_refresh_requested = on_refresh_requested

        self._syncing = False
        self._paths = {}
        self._bases = None
        self._loaded_pool = {}
        self._edge_filter_mode = EDGE_FILTER_MODE_SCORE
        self._manifold_running = False

        self.count_labels = {}
        self.file_labels = {}
        self.path_fields = {}
        self.pick_buttons = {}

        self._manifold_progress_sig.connect(self._handle_manifold_progress)
        self._manifold_finished_sig.connect(self._handle_manifold_finished)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # 1. Counts + Method chip, solid separator, and Session Files Grid (shared columns)
        self._files_grid = self._build_overview_and_files_grid()
        root.addLayout(self._files_grid)

        # 2. Alignment Settings
        root.addWidget(card_separator())
        self._alignment_grid = self._build_alignment_section()
        root.addLayout(self._alignment_grid)

        # 3. Network Edge Pool (SSN) or Manifold Recompute (UMAP / PaCMAP)
        root.addWidget(card_separator())
        self._scoring_grid, self._action_row = self._build_scoring_and_action_section()
        root.addLayout(self._scoring_grid)
        root.addStretch(1)
        root.addLayout(self._action_row)

        self.sync_from_controller(force=True)
        self.refresh_overview()
        self._sync_label_column_width()

    def _build_overview_and_files_grid(self):
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)

        # Row 0: layout method badge flush-left in col 0 + Nodes/Edges counts aligned to col 1
        grid.setRowMinimumHeight(0, _TAB_HEADER_ROW_HEIGHT)

        method_text = {"ssn": "SSN", "umap": "UMAP", "pacmap": "PaCMAP"}.get(
            self.layout_mode, str(self.layout_mode).upper()
        )
        self.method_badge = QLabel(method_text, self)
        self.method_badge.setObjectName("sessionMethodBadge")
        grid.addWidget(self.method_badge, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        counts_holder = QWidget(self)
        counts_holder.setObjectName("sessionHeaderRow")
        counts = QHBoxLayout(counts_holder)
        counts.setContentsMargins(0, 0, 0, 0)
        counts.setSpacing(6)
        self.count_title_labels = {}
        for idx, (key, text) in enumerate((
            ("nodes", translate("ViewerControls", "Nodes:")),
            ("edges", translate("ViewerControls", "Edges:")),
        )):
            if idx:
                counts.addSpacing(12)
            label = QLabel(text, counts_holder)
            label.setObjectName("controlsLabel")
            value = QLabel("0", counts_holder)
            value.setObjectName("controlsValue")
            self.count_title_labels[key] = label
            self.count_labels[key] = value
            counts.addWidget(label, 0, Qt.AlignmentFlag.AlignVCenter)
            counts.addWidget(value, 0, Qt.AlignmentFlag.AlignVCenter)
        counts.addStretch(1)
        self.nodes_label = self.count_title_labels["nodes"]
        self.edges_label = self.count_title_labels["edges"]
        self.counts_row = counts_holder
        grid.addWidget(counts_holder, 0, 1)

        # Row 1: solid horizontal separator spanning full grid width with 10 px visual gap above/below
        sep_holder = QWidget(self)
        sep_holder.setObjectName("sessionHeaderRow")
        sep_lay = QVBoxLayout(sep_holder)
        sep_lay.setContentsMargins(0, 4, 0, 4)
        sep_lay.setSpacing(0)
        self.counts_separator = card_separator()
        sep_lay.addWidget(self.counts_separator)
        grid.addWidget(sep_holder, 1, 0, 1, 2)

        # Rows 2+: Session Files Grid (sharing column 0 and column 1 alignment)
        row = 2
        for key, label_text in SESSION_FILES:
            changeable = key in PICK_TOOLTIPS and key in self.pickers
            if changeable and not self.pick_buttons:
                grid.setRowMinimumHeight(row, 4)
                row += 1
            label = QLabel(translate("ViewerControls", label_text))
            label.setObjectName("controlsLabel")
            field = PathField(fixed=not changeable)
            field.setMinimumWidth(80)
            if self._on_field_touched is not None:
                field.pressed.connect(lambda f=field: self._on_field_touched(f))
            if self._on_field_selected is not None:
                field.selectionChanged.connect(lambda f=field: self._on_field_selected(f))
            self.file_labels[key] = label
            self.path_fields[key] = field
            self._paths[key] = None
            grid.addWidget(label, row, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            if changeable:
                button = icon_button("file-input", translate("ViewerControls", PICK_TOOLTIPS[key]))
                button.setFixedWidth(ControlsCard.PICK_WIDTH)
                button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                button.setCursor(Qt.CursorShape.PointingHandCursor)
                if self._on_pick_file is not None:
                    button.clicked.connect(lambda _checked=False, k=key: self._on_pick_file(k))
                self.pick_buttons[key] = button
                field_row = QHBoxLayout()
                field_row.setContentsMargins(0, 0, 0, 0)
                field_row.setSpacing(8)
                field_row.addWidget(field, 1)
                field_row.addWidget(button)
                grid.addLayout(field_row, row, 1)
            else:
                grid.addWidget(field, row, 1)
            row += 1
        return grid

    def _build_alignment_section(self):
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)

        self.reference_label = QLabel(translate("ViewerControls", "Alignment Ref ID:"))
        self.reference_label.setObjectName("controlsLabel")
        self.reference_edit = _CanvasLineEdit("", self)
        self.reference_edit.setObjectName("sessionReferenceEdit")
        self.reference_edit.setMinimumWidth(80)
        self.reference_edit.setPlaceholderText(translate("ViewerControls", "None"))
        self.reference_edit.textChanged.connect(self._on_reference_text_changed)
        self.reference_edit.committed.connect(self._apply_reference_and_offset)
        self.reference_edit.return_focus_requested.connect(self.return_focus_requested)

        self.offset_label = QLabel(translate("Config", "Alignment Offset:"))
        self.offset_label.setObjectName("controlsLabel")
        self.offset_spin = _CanvasIntSpinBox(self)
        self.offset_spin.setObjectName("sessionOffsetSpin")
        self.offset_spin.setRange(*PROFILE_RANGES["ALIGNMENT_OFFSET"])
        self.offset_spin.setMinimumWidth(72)
        self.offset_spin.setAccelerated(True)
        self.offset_spin.committed.connect(self._apply_reference_and_offset)
        self.offset_spin.return_focus_requested.connect(self.return_focus_requested)

        self.min_occupancy_label = QLabel(translate("Config", "Min Occupancy %:"))
        self.min_occupancy_label.setObjectName("controlsLabel")
        self.min_occupancy_spin = _CanvasFloatSpinBox(self)
        self.min_occupancy_spin.setObjectName("sessionMinOccupancySpin")
        self.min_occupancy_spin.setRange(*PROFILE_RANGES["FILTER_MIN_OCCUPANCY"])
        self.min_occupancy_spin.setMinimumWidth(78)
        self.min_occupancy_spin.setDecimals(2)
        self.min_occupancy_spin.setSingleStep(1.0)
        self.min_occupancy_spin.setSuffix("%")
        self.min_occupancy_spin.committed.connect(self._apply_min_occupancy)
        self.min_occupancy_spin.return_focus_requested.connect(self.return_focus_requested)

        num_controls = QHBoxLayout()
        num_controls.setContentsMargins(0, 0, 0, 0)
        num_controls.setSpacing(8)
        num_controls.addWidget(self.offset_spin, 1)
        num_controls.addSpacing(4)
        num_controls.addWidget(self.min_occupancy_label)
        num_controls.addWidget(self.min_occupancy_spin, 1)

        grid.addWidget(self.reference_label, 0, 0)
        grid.addWidget(self.reference_edit, 0, 1)
        grid.addWidget(self.offset_label, 1, 0)
        grid.addLayout(num_controls, 1, 1)
        return grid

    def _build_scoring_and_action_section(self):
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)

        # Alignment Score Mode + Normalization Mode (shared across SSN & Manifold; disabled for BLAST)
        self.score_mode_label = QLabel(translate("ViewerControls", "Score Mode:"))
        self.score_mode_label.setObjectName("controlsLabel")
        self.score_mode_combo = _CanvasComboBox(self)
        self.score_mode_combo.setObjectName("sessionScoreModeCombo")
        score_opts = _score_mode_labels()
        add_combo_options(
            self.score_mode_combo,
            [k for k, _lbl in score_opts],
            [lbl for _k, lbl in score_opts],
        )
        self.score_mode_combo.currentIndexChanged.connect(self._on_score_mode_changed)
        self.score_mode_combo.return_focus_requested.connect(self.return_focus_requested)

        self.norm_mode_label = QLabel(translate("ViewerControls", "Norm Mode:"))
        self.norm_mode_label.setObjectName("controlsLabel")
        self.norm_mode_combo = _CanvasComboBox(self)
        self.norm_mode_combo.setObjectName("sessionNormModeCombo")
        self.norm_mode_combo.currentIndexChanged.connect(self._on_edge_pool_input_changed)
        self.norm_mode_combo.return_focus_requested.connect(self.return_focus_requested)

        grid.addWidget(self.score_mode_label, 0, 0)
        grid.addWidget(self.score_mode_combo, 0, 1)
        grid.addWidget(self.norm_mode_label, 1, 0)
        grid.addWidget(self.norm_mode_combo, 1, 1)

        # Variant-specific controls
        self.threshold_spin = None
        self.top_percent_spin = None
        self.switch_edge_filter_button = None
        self.reload_edges_button = None
        self.edge_filter_label = None
        self._edge_spin_stack = None

        self.umap_neighbors_spin = None
        self.umap_min_dist_spin = None
        self.pacmap_neighbors_spin = None
        self.recompute_button = None
        self.progress_label = None

        if self.layout_mode == "ssn":
            self.edge_filter_label = QLabel(translate("ViewerControls", "Score Cutoff:"))
            self.edge_filter_label.setObjectName("controlsLabel")

            self.threshold_spin = _CanvasFloatSpinBox(self, trim_trailing_zeros=True)
            self.threshold_spin.setObjectName("sessionThresholdSpin")
            self.threshold_spin.setRange(-1e9, 1e9)
            self.threshold_spin.setMinimumWidth(80)
            self.threshold_spin.setDecimals(5)
            self.threshold_spin.setSingleStep(0.1)
            self.threshold_spin.valueChanged.connect(self._on_edge_pool_input_changed)
            self.threshold_spin.return_focus_requested.connect(self.return_focus_requested)

            self.top_percent_spin = _CanvasFloatSpinBox(self)
            self.top_percent_spin.setObjectName("sessionTopPercentSpin")
            self.top_percent_spin.setRange(*PROFILE_RANGES["TOP_EDGE_PERCENT"])
            self.top_percent_spin.setMinimumWidth(80)
            self.top_percent_spin.setDecimals(2)
            self.top_percent_spin.setSingleStep(0.1)
            self.top_percent_spin.setSuffix("%")
            self.top_percent_spin.valueChanged.connect(self._on_edge_pool_input_changed)
            self.top_percent_spin.return_focus_requested.connect(self.return_focus_requested)

            self._edge_spin_stack = QStackedWidget(self)
            self._edge_spin_stack.addWidget(self.threshold_spin)
            self._edge_spin_stack.addWidget(self.top_percent_spin)

            self.switch_edge_filter_button = set_role(
                QPushButton(translate("Config", "Use Top %"), self), "compact"
            )
            self.switch_edge_filter_button.setObjectName("sessionSwitchEdgeFilter")
            self.switch_edge_filter_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.switch_edge_filter_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.switch_edge_filter_button.clicked.connect(self._toggle_edge_filter_mode)
            fit_buttons_to_text(self.switch_edge_filter_button)

            cutoff_row = QHBoxLayout()
            cutoff_row.setContentsMargins(0, 0, 0, 0)
            cutoff_row.setSpacing(6)
            cutoff_row.addWidget(self._edge_spin_stack, 1)
            cutoff_row.addWidget(self.switch_edge_filter_button)

            grid.addWidget(self.edge_filter_label, 2, 0)
            grid.addLayout(cutoff_row, 2, 1)

            action_row = QHBoxLayout()
            action_row.setContentsMargins(0, 0, 0, 0)
            action_row.setSpacing(8)
            self.reload_edges_button = set_role(
                QPushButton(translate("ViewerControls", "Reload Edges"), self), "primary"
            )
            self.reload_edges_button.setObjectName("sessionReloadEdgesButton")
            self.reload_edges_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.reload_edges_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.reload_edges_button.setEnabled(False)
            self.reload_edges_button.clicked.connect(self._on_reload_edges_clicked)
            action_row.addWidget(self.reload_edges_button)

            self.status_label = QLabel("")
            self.status_label.setObjectName("sessionInlineStatus")
            self.status_label.setWordWrap(True)
            action_row.addWidget(self.status_label, 1)
        else:
            if self.layout_mode == "umap":
                self.umap_neighbors_label = QLabel(translate("ViewerControls", "Neighbors:"))
                self.umap_neighbors_label.setObjectName("controlsLabel")
                self.umap_neighbors_spin = _CanvasIntSpinBox(self)
                self.umap_neighbors_spin.setObjectName("sessionUmapNeighborsSpin")
                self.umap_neighbors_spin.setRange(*PROFILE_RANGES["UMAP_NEIGHBORS"])
                self.umap_neighbors_spin.return_focus_requested.connect(self.return_focus_requested)

                self.umap_min_dist_label = QLabel(translate("ViewerControls", "Min Dist:"))
                self.umap_min_dist_label.setObjectName("controlsLabel")
                self.umap_min_dist_spin = _CanvasFloatSpinBox(self)
                self.umap_min_dist_spin.setObjectName("sessionUmapMinDistSpin")
                self.umap_min_dist_spin.setRange(*PROFILE_RANGES["UMAP_MIN_DIST"])
                self.umap_min_dist_spin.setDecimals(2)
                self.umap_min_dist_spin.setSingleStep(0.05)
                self.umap_min_dist_spin.return_focus_requested.connect(self.return_focus_requested)

                params_row = QHBoxLayout()
                params_row.setContentsMargins(0, 0, 0, 0)
                params_row.setSpacing(8)
                params_row.addWidget(self.umap_neighbors_spin, 1)
                params_row.addWidget(self.umap_min_dist_label)
                params_row.addWidget(self.umap_min_dist_spin, 1)

                grid.addWidget(self.umap_neighbors_label, 2, 0)
                grid.addLayout(params_row, 2, 1)
            else:
                self.pacmap_neighbors_label = QLabel(translate("ViewerControls", "Neighbors:"))
                self.pacmap_neighbors_label.setObjectName("controlsLabel")
                self.pacmap_neighbors_spin = _CanvasIntSpinBox(self)
                self.pacmap_neighbors_spin.setObjectName("sessionPacmapNeighborsSpin")
                self.pacmap_neighbors_spin.setRange(*PROFILE_RANGES["PACMAP_NEIGHBORS"])
                self.pacmap_neighbors_spin.return_focus_requested.connect(self.return_focus_requested)

                grid.addWidget(self.pacmap_neighbors_label, 2, 0)
                grid.addWidget(self.pacmap_neighbors_spin, 2, 1)

            action_row = QHBoxLayout()
            action_row.setContentsMargins(0, 0, 0, 0)
            action_row.setSpacing(8)
            self.recompute_button = set_role(
                QPushButton(translate("ViewerControls", "Recompute Layout"), self), "primary"
            )
            self.recompute_button.setObjectName("sessionRecomputeButton")
            self.recompute_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.recompute_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.recompute_button.clicked.connect(self._on_recompute_clicked)
            action_row.addWidget(self.recompute_button)

            self.status_label = QLabel("")
            self.status_label.setObjectName("sessionInlineStatus")
            self.status_label.setWordWrap(True)
            self.progress_label = self.status_label
            action_row.addWidget(self.status_label, 1)

        return grid, action_row

    def _measure_label_width(self, label, text=None):
        """Return exact rendered pixel width required by ``label`` for ``text`` (or its current text)."""
        return _measure_label_width(label, text)

    def _sync_label_column_width(self):
        """Compute and apply one shared left-column width across all 3 sections and Row 0."""
        widths = []
        self.method_badge.ensurePolished()
        widths.append(self.method_badge.sizeHint().width())

        for label in self.file_labels.values():
            widths.append(self._measure_label_width(label))
        for label in (
            self.reference_label,
            self.offset_label,
            self.score_mode_label,
            self.norm_mode_label,
        ):
            widths.append(self._measure_label_width(label))

        if self.edge_filter_label is not None:
            # Measure both translated filter-mode labels so toggling Use Score / Use Top % never shifts inputs.
            widths.append(self._measure_label_width(self.edge_filter_label))
            widths.append(
                self._measure_label_width(
                    self.edge_filter_label,
                    translate("ViewerControls", "Score Cutoff:"),
                )
            )
            widths.append(
                self._measure_label_width(
                    self.edge_filter_label,
                    translate("Config", "Top Edge %:"),
                )
            )
        else:
            for attr in ("umap_neighbors_label", "pacmap_neighbors_label"):
                lbl = getattr(self, attr, None)
                if lbl is not None:
                    widths.append(self._measure_label_width(lbl))

        unified_width = max(widths) if widths else 0
        self._unified_label_width = unified_width
        for grid in (self._files_grid, self._alignment_grid, self._scoring_grid):
            grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
            grid.setColumnMinimumWidth(0, unified_width)
        return unified_width

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            if hasattr(self, "_scoring_grid"):
                self._sync_label_column_width()

    # ---- Normalization options & BLAST gating ----

    def _is_blast(self):
        if self.controller is None:
            return False
        try:
            return str(self.controller.network_type()).strip().lower() == "blast"
        except Exception:
            return False

    def _populate_norm_options(self, score_mode, preferred_norm=None):
        labels = _normalization_labels()
        current = preferred_norm if preferred_norm is not None else combo_value(self.norm_mode_combo)
        if score_mode == "local":
            modes = ["shorter_sequence", "longer_sequence", "average_sequence"]
            if current == "alignment_length":
                current = "longer_sequence"
        else:
            modes = ["alignment_length", "shorter_sequence", "longer_sequence", "average_sequence"]
        if current not in modes:
            current = modes[0]
        blocked = self.norm_mode_combo.blockSignals(True)
        try:
            self.norm_mode_combo.clear()
            add_combo_options(self.norm_mode_combo, modes, [labels[m] for m in modes])
            select_combo_value(self.norm_mode_combo, current)
        finally:
            self.norm_mode_combo.blockSignals(blocked)

    def _apply_network_type_gating(self, settings):
        blast = self._is_blast()
        if blast:
            tip = translate("ViewerControls", "Not applicable to BLAST / E-value networks.")
            for combo in (self.score_mode_combo, self.norm_mode_combo):
                blocked = combo.blockSignals(True)
                try:
                    combo.setCurrentIndex(-1)
                finally:
                    combo.blockSignals(blocked)
                combo.setEnabled(False)
                combo.setToolTip(tip)
            self.score_mode_label.setEnabled(False)
            self.norm_mode_label.setEnabled(False)
            self.score_mode_label.setToolTip(tip)
            self.norm_mode_label.setToolTip(tip)
        else:
            score_val = str(settings.get("ALIGNMENT_SCORE") or INPUT_PROFILE_DEFAULTS["ALIGNMENT_SCORE"])
            norm_val = str(settings.get("NORM_MODE") or INPUT_PROFILE_DEFAULTS["NORM_MODE"])
            blocked = self.score_mode_combo.blockSignals(True)
            try:
                select_combo_value(self.score_mode_combo, score_val)
            finally:
                self.score_mode_combo.blockSignals(blocked)
            self._populate_norm_options(score_val, preferred_norm=norm_val)
            enabled = not self._manifold_running
            for widget in (self.score_mode_combo, self.norm_mode_combo, self.score_mode_label, self.norm_mode_label):
                widget.setEnabled(enabled)
                widget.setToolTip("")

    def _on_score_mode_changed(self, _index):
        if self._syncing or self._is_blast():
            return
        mode = combo_value(self.score_mode_combo) or "global"
        self._populate_norm_options(mode)
        self._update_reload_button_state()

    # ---- Edge filter mode & Reload Edges dirty state (SSN) ----

    def edge_filter_mode(self):
        return self._edge_filter_mode

    def set_edge_filter_mode(self, mode):
        if self.layout_mode != "ssn":
            return
        self._edge_filter_mode = (
            EDGE_FILTER_MODE_TOP_PERCENT
            if mode == EDGE_FILTER_MODE_TOP_PERCENT
            else EDGE_FILTER_MODE_SCORE
        )
        is_top = self._edge_filter_mode == EDGE_FILTER_MODE_TOP_PERCENT
        self._edge_spin_stack.setCurrentIndex(1 if is_top else 0)
        self.edge_filter_label.setText(
            translate("Config", "Top Edge %:") if is_top else translate("ViewerControls", "Score Cutoff:")
        )
        self.switch_edge_filter_button.setText(
            translate("Config", "Use Score") if is_top else translate("Config", "Use Top %")
        )
        fit_buttons_to_text(self.switch_edge_filter_button)
        self._update_reload_button_state()

    def _toggle_edge_filter_mode(self):
        next_mode = (
            EDGE_FILTER_MODE_SCORE
            if self._edge_filter_mode == EDGE_FILTER_MODE_TOP_PERCENT
            else EDGE_FILTER_MODE_TOP_PERCENT
        )
        if next_mode == EDGE_FILTER_MODE_TOP_PERCENT and self.top_percent_spin.value() <= 0.0:
            self.top_percent_spin.set_committed_value(1.0)
        self.set_edge_filter_mode(next_mode)
        self.return_focus_requested.emit()

    def _on_edge_pool_input_changed(self, *_args):
        if not self._syncing:
            self._update_reload_button_state()

    def is_edge_pool_dirty(self):
        if self.layout_mode != "ssn" or not self._loaded_pool:
            return False
        blast = self._is_blast()
        if not blast:
            ui_align = combo_value(self.score_mode_combo)
            ui_norm = combo_value(self.norm_mode_combo)
            if ui_align != self._loaded_pool.get("alignment_score"):
                return True
            if ui_norm != self._loaded_pool.get("normalization"):
                return True

        loaded_top = self._loaded_pool.get("top_edge_percent")
        loaded_thresh = self._loaded_pool.get("similarity_threshold")
        loaded_is_top = loaded_top is not None
        ui_is_top = self._edge_filter_mode == EDGE_FILTER_MODE_TOP_PERCENT
        if ui_is_top != loaded_is_top:
            return True
        if ui_is_top:
            return not math.isclose(float(self.top_percent_spin.value()), float(loaded_top), rel_tol=1e-6, abs_tol=1e-6)
        if loaded_thresh is None:
            return True
        return not math.isclose(float(self.threshold_spin.value()), float(loaded_thresh), rel_tol=1e-6, abs_tol=1e-6)

    def _update_reload_button_state(self):
        if self.reload_edges_button is None:
            return
        dirty = self.is_edge_pool_dirty()
        valid = True
        if self._edge_filter_mode == EDGE_FILTER_MODE_TOP_PERCENT:
            valid = float(self.top_percent_spin.value()) > 0.0
        self.reload_edges_button.setEnabled(dirty and valid)

    def _on_reload_edges_clicked(self):
        if self.controller is None or self.layout_mode != "ssn":
            return
        blast = self._is_blast()
        align = None if blast else combo_value(self.score_mode_combo)
        norm = None if blast else combo_value(self.norm_mode_combo)
        if self._edge_filter_mode == EDGE_FILTER_MODE_TOP_PERCENT:
            top_val = float(self.top_percent_spin.value())
            thresh_val = None
        else:
            top_val = None
            thresh_val = float(self.threshold_spin.value())
        try:
            ok, msg = self.controller.reload_edges(
                alignment_score=align,
                normalization=norm,
                top_edge_percent=top_val,
                similarity_threshold=thresh_val,
            )
        except Exception as exc:
            ok, msg = False, str(exc)
        self._set_status(msg or (translate("ViewerControls", "Edges reloaded.") if ok else translate("ViewerControls", "Edge reload failed.")), ok=ok)
        if ok:
            self.sync_from_controller(force=True)
            self.refresh_overview()
            if self._on_refresh_requested is not None:
                self._on_refresh_requested()
        self.return_focus_requested.emit()

    # ---- Manifold Recompute / Cancel (UMAP / PaCMAP) ----

    def _set_manifold_running_ui(self, running, status_text=None):
        self._manifold_running = bool(running)
        if self.recompute_button is None:
            return
        if self._manifold_running:
            self.recompute_button.setText(translate("ViewerControls", "Cancel"))
            set_role(self.recompute_button, "muted")
        else:
            self.recompute_button.setText(translate("ViewerControls", "Recompute Layout"))
            set_role(self.recompute_button, "primary")
        self.recompute_button.setEnabled(True)

        enabled = not self._manifold_running
        for widget in (self.umap_neighbors_spin, self.umap_min_dist_spin, self.pacmap_neighbors_spin):
            if widget is not None:
                widget.setEnabled(enabled)
        if not self._is_blast():
            for widget in (self.score_mode_combo, self.norm_mode_combo):
                widget.setEnabled(enabled)
        if status_text is not None:
            self._set_status(status_text, ok=None)

    def _on_recompute_clicked(self):
        if self.controller is None or self.recompute_button is None:
            return
        if self._manifold_running:
            try:
                self.controller.cancel_manifold_recompute()
            except Exception as exc:
                self._set_status(str(exc), ok=False)
                return
            if not self.controller.is_manifold_running():
                self._set_manifold_running_ui(False, translate("ViewerControls", "Cancelled."))
            else:
                self._set_status(translate("ViewerControls", "Cancelling…"), ok=None)
            self.return_focus_requested.emit()
            return

        blast = self._is_blast()
        align = None if blast else combo_value(self.score_mode_combo)
        norm = None if blast else combo_value(self.norm_mode_combo)
        kwargs = {
            "alignment_score": align,
            "normalization": norm,
            "umap_neighbors": int(self.umap_neighbors_spin.value()) if self.umap_neighbors_spin is not None else None,
            "umap_min_dist": float(self.umap_min_dist_spin.value()) if self.umap_min_dist_spin is not None else None,
            "pacmap_neighbors": int(self.pacmap_neighbors_spin.value()) if self.pacmap_neighbors_spin is not None else None,
            "on_progress": self._emit_manifold_progress,
            "on_finished": self._emit_manifold_finished,
        }
        # Optimistically flip to running before callback in case controller fires synchronously.
        self._set_manifold_running_ui(True, translate("ViewerControls", "Computing layout…"))
        try:
            ok, msg = self.controller.start_manifold_recompute(**kwargs)
        except Exception as exc:
            ok, msg = False, str(exc)
        if not ok:
            self._set_manifold_running_ui(False)
            self._set_status(msg or translate("ViewerControls", "Could not start layout recomputation."), ok=False)
        else:
            if not self.controller.is_manifold_running() and not self._manifold_running:
                # Finished synchronously via on_finished.
                pass
            elif msg:
                self._set_status(msg, ok=None)
        self.return_focus_requested.emit()

    def _emit_manifold_progress(self, *args, **kwargs):
        if not shiboken6.isValid(self):
            return
        payload = (args, kwargs)
        self._manifold_progress_sig.emit(payload)

    def _emit_manifold_finished(self, ok=True, message=""):
        if not shiboken6.isValid(self):
            return
        self._manifold_finished_sig.emit(bool(ok), "" if message is None else str(message))

    def _handle_manifold_progress(self, payload):
        if not shiboken6.isValid(self):
            return
        args, kwargs = payload
        text = ""
        if len(args) == 1:
            val = args[0]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                pct = max(0, min(100, int(round(float(val) * 100.0 if float(val) <= 1.0 else float(val)))))
                text = f"{pct}%"
            else:
                text = str(val)
        elif len(args) >= 2:
            first, second = args[0], args[1]
            if isinstance(first, str):
                status = first.strip()
                if isinstance(second, (int, float)) and not isinstance(second, bool):
                    pct = max(0, min(100, int(round(float(second) * 100.0 if float(second) <= 1.0 else float(second)))))
                    text = f"{pct}% · {status}" if status else f"{pct}%"
                else:
                    text = status
            elif isinstance(first, (int, float)) and not isinstance(first, bool):
                if isinstance(second, (int, float)) and not isinstance(second, bool) and second > 0:
                    pct = max(0, min(100, int(round(100.0 * float(first) / float(second)))))
                    extra = f" · {args[2]}" if len(args) >= 3 and args[2] else ""
                    text = f"{pct}% ({int(first)}/{int(second)}){extra}"
                else:
                    pct = max(0, min(100, int(round(float(first) * 100.0 if float(first) <= 1.0 else float(first)))))
                    text = f"{pct}% · {second}" if second else f"{pct}%"
            else:
                text = " · ".join(str(part) for part in args if part)
        elif "message" in kwargs or "progress" in kwargs:
            parts = []
            if "progress" in kwargs and kwargs["progress"] is not None:
                val = float(kwargs["progress"])
                pct = max(0, min(100, int(round(val * 100.0 if val <= 1.0 else val))))
                parts.append(f"{pct}%")
            if kwargs.get("message"):
                parts.append(str(kwargs["message"]))
            text = " · ".join(parts)
        if text:
            self._set_status(text, ok=None)

    def _handle_manifold_finished(self, ok, message):
        if not shiboken6.isValid(self):
            return
        self._set_manifold_running_ui(False)
        default_msg = (
            translate("ViewerControls", "Layout updated.")
            if ok
            else translate("ViewerControls", "Layout recomputation stopped.")
        )
        self._set_status(message or default_msg, ok=ok)
        if ok:
            self.sync_from_controller(force=True)
            self.refresh_overview()

    # ---- Alignment Reference / Offset / Min Occupancy ----

    def _on_reference_text_changed(self, text):
        if self._syncing:
            return
        has_ref = bool(text.strip()) and self.reference_edit.isEnabled()
        self.offset_spin.setEnabled(has_ref)
        self.offset_label.setEnabled(has_ref)

    def _apply_reference_and_offset(self, *_args):
        if self._syncing or self.controller is None:
            return
        ref_id = self.reference_edit.text().strip()
        offset = int(self.offset_spin.value()) if ref_id else 0
        try:
            ok, msg = self.controller.apply_reference_and_offset(ref_id, offset)
        except Exception as exc:
            ok, msg = False, str(exc)
        if msg or not ok:
            self._set_status(msg or translate("ViewerControls", "Failed to apply alignment reference."), ok=ok)
        if ok:
            self.sync_from_controller(force=False)

    def _apply_min_occupancy(self, value):
        if self._syncing or self.controller is None:
            return
        try:
            ok, msg = self.controller.apply_min_occupancy(float(value))
        except Exception as exc:
            ok, msg = False, str(exc)
        if msg or not ok:
            self._set_status(msg or translate("ViewerControls", "Failed to apply minimum occupancy."), ok=ok)

    def _set_status(self, text, *, ok=None):
        self.status_label.setText(text or "")
        state = "success" if ok is True else ("danger" if ok is False else "subtle")
        self.status_label.setProperty("status", state)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    # ---- Syncing & Refresh ----

    def sync_from_controller(self, *, force=False):
        if self.controller is None:
            return
        settings = self.controller.get_session_settings() or {}
        self._syncing = True
        try:
            has_alignment = bool(settings.get("HAS_ALIGNMENT", True))
            ref_val = settings.get("ALIGNMENT_REFERENCE")
            ref_str = "" if ref_val in (None, "None") else str(ref_val)
            offset_val = _safe_int(settings.get("ALIGNMENT_OFFSET"), 0)
            min_occ_val = _safe_float(settings.get("FILTER_MIN_OCCUPANCY"), INPUT_PROFILE_DEFAULTS["FILTER_MIN_OCCUPANCY"])

            self.reference_label.setEnabled(has_alignment)
            self.reference_edit.setEnabled(has_alignment)
            self.min_occupancy_label.setEnabled(has_alignment)
            self.min_occupancy_spin.setEnabled(has_alignment)
            aln_tip = "" if has_alignment else translate("ViewerControls", "Load an alignment file first.")
            for w in (self.reference_edit, self.offset_spin, self.min_occupancy_spin):
                w.setToolTip(aln_tip)

            if force or not self.reference_edit.hasFocus():
                self.reference_edit.set_committed_text(ref_str)
            has_ref = has_alignment and bool(self.reference_edit.text().strip() or settings.get("HAS_REFERENCE", False))
            self.offset_label.setEnabled(has_ref)
            self.offset_spin.setEnabled(has_ref)
            if force or not self.offset_spin.hasFocus():
                self.offset_spin.set_committed_value(offset_val)
            if force or not self.min_occupancy_spin.hasFocus():
                self.min_occupancy_spin.set_committed_value(min_occ_val)

            if self.layout_mode == "ssn":
                self._loaded_pool = _normalize_loaded_pool(settings.get("LOADED_EDGE_POOL"), settings)
                if force:
                    self._apply_network_type_gating(settings)
                    top_val = settings.get("TOP_EDGE_PERCENT")
                    thresh_val = settings.get("SIMILARITY_THRESHOLD")
                    if top_val is not None:
                        self.top_percent_spin.set_committed_value(_safe_float(top_val, 1.0))
                        self.threshold_spin.set_committed_value(
                            _safe_float(thresh_val, 0.0) if thresh_val is not None else 0.0
                        )
                        self._edge_filter_mode = EDGE_FILTER_MODE_TOP_PERCENT
                    else:
                        self.threshold_spin.set_committed_value(
                            _safe_float(thresh_val, 0.0) if thresh_val is not None else 0.0
                        )
                        self.top_percent_spin.set_committed_value(1.0)
                        self._edge_filter_mode = EDGE_FILTER_MODE_SCORE
                    is_top = self._edge_filter_mode == EDGE_FILTER_MODE_TOP_PERCENT
                    self._edge_spin_stack.setCurrentIndex(1 if is_top else 0)
                    self.edge_filter_label.setText(
                        translate("Config", "Top Edge %:") if is_top else translate("ViewerControls", "Score Cutoff:")
                    )
                    self.switch_edge_filter_button.setText(
                        translate("Config", "Use Score") if is_top else translate("Config", "Use Top %")
                    )
                    fit_buttons_to_text(self.switch_edge_filter_button)
                self._update_reload_button_state()
            else:
                prev_running = self._manifold_running
                running = bool(self.controller.is_manifold_running())
                self._manifold_running = running
                if force:
                    self._apply_network_type_gating(settings)
                if self.umap_neighbors_spin is not None and (force or not self.umap_neighbors_spin.hasFocus()):
                    self.umap_neighbors_spin.set_committed_value(
                        _safe_int(settings.get("UMAP_NEIGHBORS"), INPUT_PROFILE_DEFAULTS["UMAP_NEIGHBORS"])
                    )
                if self.umap_min_dist_spin is not None and (force or not self.umap_min_dist_spin.hasFocus()):
                    self.umap_min_dist_spin.set_committed_value(
                        _safe_float(settings.get("UMAP_MIN_DIST"), INPUT_PROFILE_DEFAULTS["UMAP_MIN_DIST"])
                    )
                if self.pacmap_neighbors_spin is not None and (force or not self.pacmap_neighbors_spin.hasFocus()):
                    self.pacmap_neighbors_spin.set_committed_value(
                        _safe_int(settings.get("PACMAP_NEIGHBORS"), INPUT_PROFILE_DEFAULTS["PACMAP_NEIGHBORS"])
                    )
                if force or running != prev_running:
                    self._set_manifold_running_ui(running)
        finally:
            self._syncing = False

    def refresh_overview(self):
        """Update node/edge counts and file paths cheaply when changed."""
        if self.session is None:
            return
        info = self.session() or {}
        total, visible = with_separators(info.get("node_count", 0), info.get("visible_node_count"))
        nodes_text = (
            total if visible is None
            else translate("ViewerControls", "{total} ({visible} visible)").format(total=total, visible=visible)
        )
        if self.count_labels["nodes"].text() != nodes_text:
            self.count_labels["nodes"].setText(nodes_text)

        total, shown = with_separators(info.get("edge_count", 0), info.get("shown_edge_count"))
        edges_text = (
            total if shown is None
            else translate("ViewerControls", "{total} ({shown} shown)").format(total=total, shown=shown)
        )
        if self.count_labels["edges"].text() != edges_text:
            self.count_labels["edges"].setText(edges_text)

        inputs = info.get("inputs") or {}
        directories = info.get("directories") or {}
        root = info.get("project_root") or ""
        bases = (tuple(sorted((str(k), str(v)) for k, v in directories.items())), str(root))
        rewrite = bases != self._bases
        self._bases = bases
        fixed_note = translate("ViewerControls", FIXED_NOTE)
        for key, _label in SESSION_FILES:
            path = display_path(inputs.get(key))
            if path == self._paths[key] and not rewrite:
                continue
            self._paths[key] = path
            self.path_fields[key].show_path(
                path,
                alias_form(path, directories, root),
                None if key in self.pick_buttons else fixed_note,
            )

    def refresh_theme(self):
        for button in self.pick_buttons.values():
            button.setIcon(studio_icon("file-input"))
        self._sync_label_column_width()
        self.update()


# =====================================================================
# Tab 2: Physics (SSN Card ONLY)
# =====================================================================

class PhysicsTab(QWidget):
    """Live SSN physics forces, compute device gating, step size, RMSD window & packing controls."""

    LABEL_FIELD_GAP = _TAB_LABEL_FIELD_GAP

    return_focus_requested = Signal()

    DEVICE_LOCKED_TOOLTIP = QT_TRANSLATE_NOOP(
        "ViewerControls", "Stop live simulation to change compute device"
    )

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.setObjectName("physicsTabBody")
        self.controller = controller
        self._syncing = False
        self._sim_running = False
        self._saved_ok = False
        self._physics_history = _SettingsHistory()
        self._last_snapshot = {}
        self._drag_key = None
        self._drag_before_snapshot = None
        self.controls = {}
        self.force_labels = {}
        self._label_widgets = []
        self._unified_label_width = 0

        self._feedback_timer = QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.setInterval(3000)
        self._feedback_timer.timeout.connect(self._clear_save_feedback)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # 1. Profile Bar + Save icon button + inline feedback (shared col 0/1 alignment)
        prof_col = QVBoxLayout()
        prof_col.setContentsMargins(0, 0, 0, 0)
        prof_col.setSpacing(4)

        self._profile_grid = QGridLayout()
        self._profile_grid.setContentsMargins(0, 0, 0, 0)
        self._profile_grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
        self._profile_grid.setVerticalSpacing(0)
        self._profile_grid.setColumnStretch(0, 0)
        self._profile_grid.setColumnStretch(1, 1)
        self._profile_grid.setRowMinimumHeight(0, _TAB_HEADER_ROW_HEIGHT)

        self.profile_label = QLabel(translate("Config", "Saved Config:"))
        self.profile_label.setObjectName("controlsLabel")
        self.profile_combo = _CanvasComboBox(self)
        self.profile_combo.setObjectName("physicsProfileCombo")
        self.profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        self.profile_combo.return_focus_requested.connect(self.return_focus_requested)

        self.save_button = icon_button(
            "save",
            translate("ViewerControls", "Save current physics settings to the (custom) Simulation Physics profile."),
            self,
        )
        self.save_button.setObjectName("physicsSaveButton")
        self.save_button.setFixedWidth(ControlsCard.PICK_WIDTH)
        self.save_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.save_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_button.clicked.connect(self._on_save_clicked)

        self.undo_button = icon_button(
            "undo-2",
            translate("Viewer", "Undo physics change"),
            self,
        )
        self.undo_button.setObjectName("physicsUndoButton")
        self.undo_button.setFixedWidth(ControlsCard.PICK_WIDTH)
        self.undo_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.undo_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self._on_undo_clicked)

        self.redo_button = icon_button(
            "redo-2",
            translate("Viewer", "Redo physics change"),
            self,
        )
        self.redo_button.setObjectName("physicsRedoButton")
        self.redo_button.setFixedWidth(ControlsCard.PICK_WIDTH)
        self.redo_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.redo_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.redo_button.setEnabled(False)
        self.redo_button.clicked.connect(self._on_redo_clicked)

        history_row = QHBoxLayout()
        history_row.setContentsMargins(0, 0, 0, 0)
        history_row.setSpacing(4)
        history_row.addWidget(self.undo_button)
        history_row.addWidget(self.redo_button)

        prof_field_row = QHBoxLayout()
        prof_field_row.setContentsMargins(0, 0, 0, 0)
        prof_field_row.setSpacing(6)
        prof_field_row.addWidget(self.profile_combo, 1)
        prof_field_row.addWidget(self.save_button)
        prof_field_row.addLayout(history_row)

        self._profile_grid.addWidget(
            self.profile_label, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self._profile_grid.addLayout(prof_field_row, 0, 1)
        self._label_widgets.append(self.profile_label)
        prof_col.addLayout(self._profile_grid)

        self.save_feedback_label = QLabel("")
        self.save_feedback_label.setObjectName("sessionInlineStatus")
        self.save_feedback_label.setVisible(False)
        prof_col.addWidget(self.save_feedback_label)
        root.addLayout(prof_col)

        root.addWidget(card_separator())

        # 2. Compute Device + Live Forces
        force_grid = QGridLayout()
        force_grid.setContentsMargins(0, 0, 0, 0)
        force_grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
        force_grid.setVerticalSpacing(8)
        force_grid.setColumnStretch(0, 0)
        force_grid.setColumnStretch(1, 1)
        self._force_grid = force_grid

        self.device_label = QLabel(translate("ViewerControls", "Compute Device:"))
        self.device_label.setObjectName("controlsLabel")
        self.device_combo = _CanvasComboBox(self)
        self.device_combo.setObjectName("physicsDeviceCombo")
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        self.device_combo.return_focus_requested.connect(self.return_focus_requested)
        self.controls["LAYOUT_DEVICE_SELECTION"] = self.device_combo

        force_grid.addWidget(
            self.device_label, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        force_grid.addWidget(self.device_combo, 0, 1)
        self._label_widgets.append(self.device_label)

        for row_idx, (key, label_text, scale, decimals) in enumerate(_PHYSICS_FORCE_SPECS, start=1):
            lo, hi = PROFILE_RANGES[key]
            lbl = QLabel(translate("ViewerControls", label_text))
            lbl.setObjectName("controlsLabel")
            ctrl = _SliderSpinRow(
                kind="float",
                minimum=lo,
                maximum=hi,
                scale=scale,
                decimals=decimals,
                value=PHYSICS_PROFILE_DEFAULTS[key],
                parent=self,
            )
            ctrl.setObjectName(f"physics_{key}")
            ctrl.drag_started.connect(lambda k=key: self._begin_slider_drag(k))
            ctrl.drag_finished.connect(lambda k=key: self._finalize_slider_drag(k))
            ctrl.value_changed.connect(
                lambda val, k=key, c=ctrl: self._on_slider_spin_changed(k, val, c, cast=float)
            )
            ctrl.return_focus_requested.connect(self.return_focus_requested)
            self.controls[key] = ctrl
            self.force_labels[key] = lbl
            self._label_widgets.append(lbl)
            force_grid.addWidget(lbl, row_idx, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            force_grid.addWidget(ctrl, row_idx, 1)

        root.addLayout(force_grid)
        root.addWidget(card_separator())

        # 3. Step Size, RMSD Window & Packing
        integ_grid = QGridLayout()
        integ_grid.setContentsMargins(0, 0, 0, 0)
        integ_grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
        integ_grid.setVerticalSpacing(8)
        integ_grid.setColumnStretch(0, 0)
        integ_grid.setColumnStretch(1, 1)
        self._integ_grid = integ_grid

        # Step Size (DT) + Auto DT
        self.dt_label = QLabel(translate("ViewerControls", "Step Size (DT):"))
        self.dt_label.setObjectName("controlsLabel")
        dt_row = QHBoxLayout()
        dt_row.setContentsMargins(0, 0, 0, 0)
        dt_row.setSpacing(8)
        self.auto_dt_switch = ToggleSwitch(
            translate("Config", "Auto ON"),
            translate("Config", "Auto OFF"),
            self,
        )
        self.auto_dt_switch.setObjectName("physicsAutoDtSwitch")
        self.auto_dt_switch.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.auto_dt_switch.setCursor(Qt.CursorShape.PointingHandCursor)
        self.auto_dt_switch.toggled.connect(self._on_auto_dt_toggled)

        self.dt_spin = _CanvasFloatSpinBox(self, trim_trailing_zeros=True)
        self.dt_spin.setObjectName("physicsDtSpin")
        self.dt_spin.setRange(1e-6, 10.0)
        self.dt_spin.setDecimals(6)
        self.dt_spin.setSingleStep(0.001)
        self.dt_spin.committed.connect(lambda v: self._apply_update({"DT": float(v)}, coalesce_key="spin:DT"))
        self.dt_spin.return_focus_requested.connect(self.return_focus_requested)

        dt_row.addWidget(self.auto_dt_switch)
        dt_row.addWidget(self.dt_spin, 1)
        self.controls["AUTO_DT"] = self.auto_dt_switch
        self.controls["DT"] = self.dt_spin
        self._label_widgets.append(self.dt_label)
        integ_grid.addWidget(
            self.dt_label, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        integ_grid.addLayout(dt_row, 0, 1)

        # RMSD Window (log slider + spinbox)
        self.rmsd_window_label = QLabel(translate("Config", "RMSD Window:"))
        self.rmsd_window_label.setObjectName("controlsLabel")
        win_lo, win_hi = PROFILE_RANGES["RMSD_WINDOW"]
        self.rmsd_window_row = _SliderSpinRow(
            kind="log_int",
            minimum=win_lo,
            maximum=win_hi,
            value=PHYSICS_PROFILE_DEFAULTS["RMSD_WINDOW"],
            parent=self,
        )
        self.rmsd_window_row.setObjectName("physicsRmsdWindowRow")
        self.rmsd_window_row.drag_started.connect(lambda: self._begin_slider_drag("RMSD_WINDOW"))
        self.rmsd_window_row.drag_finished.connect(lambda: self._finalize_slider_drag("RMSD_WINDOW"))
        self.rmsd_window_row.value_changed.connect(
            lambda v: self._on_slider_spin_changed("RMSD_WINDOW", v, self.rmsd_window_row, cast=int)
        )
        self.rmsd_window_row.return_focus_requested.connect(self.return_focus_requested)
        self.controls["RMSD_WINDOW"] = self.rmsd_window_row
        self._label_widgets.append(self.rmsd_window_label)
        integ_grid.addWidget(
            self.rmsd_window_label, 1, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        integ_grid.addWidget(self.rmsd_window_row, 1, 1)

        # Packing Geometry
        self.packing_geometry_label = QLabel(translate("Config", "Packing Geometry:"))
        self.packing_geometry_label.setObjectName("controlsLabel")
        self.packing_geometry_combo = _CanvasComboBox(self)
        self.packing_geometry_combo.setObjectName("physicsPackingGeometryCombo")
        add_combo_options(
            self.packing_geometry_combo,
            ["Square", "Circle"],
            [
                translate("Config", "Square", "packing geometry"),
                translate("Config", "Circle", "packing geometry"),
            ],
        )
        self.packing_geometry_combo.currentIndexChanged.connect(self._on_packing_geometry_changed)
        self.packing_geometry_combo.return_focus_requested.connect(self.return_focus_requested)
        self.controls["PACKING_GEOMETRY"] = self.packing_geometry_combo
        self._label_widgets.append(self.packing_geometry_label)
        integ_grid.addWidget(
            self.packing_geometry_label, 2, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        integ_grid.addWidget(self.packing_geometry_combo, 2, 1)

        # Packing Grid Size (log slider + spinbox)
        self.packing_grid_label = QLabel(translate("Config", "Packing Grid Size:"))
        self.packing_grid_label.setObjectName("controlsLabel")
        pgs_lo, pgs_hi = PROFILE_RANGES["PACKING_GRID_SIZE"]
        self.packing_grid_row = _SliderSpinRow(
            kind="log_float",
            minimum=pgs_lo,
            maximum=pgs_hi,
            decimals=1,
            value=PHYSICS_PROFILE_DEFAULTS["PACKING_GRID_SIZE"],
            parent=self,
        )
        self.packing_grid_row.setObjectName("physicsPackingGridRow")
        self.packing_grid_row.drag_started.connect(lambda: self._begin_slider_drag("PACKING_GRID_SIZE"))
        self.packing_grid_row.drag_finished.connect(lambda: self._finalize_slider_drag("PACKING_GRID_SIZE"))
        self.packing_grid_row.value_changed.connect(
            lambda v: self._on_slider_spin_changed("PACKING_GRID_SIZE", v, self.packing_grid_row, cast=float)
        )
        self.packing_grid_row.return_focus_requested.connect(self.return_focus_requested)
        self.controls["PACKING_GRID_SIZE"] = self.packing_grid_row
        self._label_widgets.append(self.packing_grid_label)
        integ_grid.addWidget(
            self.packing_grid_label, 3, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        integ_grid.addWidget(self.packing_grid_row, 3, 1)

        root.addLayout(integ_grid)
        root.addStretch(1)

        self.sync_from_controller(force=True)
        self._physics_history.reset(self._last_snapshot)
        self._update_history_buttons()
        self._sync_label_column_width()

    def _sync_label_column_width(self):
        """Compute and apply one shared left-column width across all 3 Physics sections."""
        widths = [_measure_label_width(lbl) for lbl in self._label_widgets]
        unified_width = max(widths) if widths else 0
        self._unified_label_width = unified_width
        for grid in (self._profile_grid, self._force_grid, self._integ_grid):
            grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
            grid.setColumnMinimumWidth(0, unified_width)
        return unified_width

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            if hasattr(self, "_integ_grid"):
                self._sync_label_column_width()

    def set_sim_running(self, running, *, _refresh_device=True):
        self._sim_running = bool(running)
        enabled = not self._sim_running
        self.device_combo.setEnabled(enabled)
        self.device_label.setEnabled(enabled)
        tip = (
            translate("ViewerControls", self.DEVICE_LOCKED_TOOLTIP)
            if self._sim_running
            else translate("ViewerControls", "Compute device used for live physics simulation and repack.")
        )
        self.device_combo.setToolTip(tip)
        self.device_label.setToolTip(tip)
        if _refresh_device:
            settings = None
            if self.controller is not None:
                try:
                    settings = self.controller.get_physics_settings() or None
                except Exception:
                    settings = None
            self._refresh_auto_device_label(settings=settings)

    def _snapshot_from_dict(self, settings, *, profile=None):
        source = settings if isinstance(settings, dict) else {}
        snap = {
            key: deepcopy(source.get(key, default))
            for key, default in PHYSICS_PROFILE_DEFAULTS.items()
        }
        active = profile if profile is not None else source.get("_active_profile")
        if not active:
            active = combo_value(self.profile_combo) or self.profile_combo.currentText()
        if active:
            snap["_active_profile"] = str(active)
        return snap

    def _capture_controller_snapshot(self):
        if self.controller is None:
            return deepcopy(self._last_snapshot)
        raw = self.controller.get_physics_settings() or {}
        snap = self._snapshot_from_dict(raw)
        if (
            self._last_snapshot
            and _SettingsHistory.snapshots_equal(snap, self._last_snapshot)
            and self._last_snapshot.get("_active_profile")
        ):
            snap["_active_profile"] = self._last_snapshot["_active_profile"]
        return snap

    def _select_profile_combo_silently(self, profile_name):
        if not profile_name:
            return
        target = str(profile_name)
        if self.profile_combo.findData(target) < 0:
            if self.profile_combo.findData("(custom)") >= 0:
                target = "(custom)"
            else:
                return
        blocked = self.profile_combo.blockSignals(True)
        try:
            select_combo_value(self.profile_combo, target)
        finally:
            self.profile_combo.blockSignals(blocked)

    def _update_history_buttons(self):
        if not shiboken6.isValid(self):
            return
        if shiboken6.isValid(self.undo_button):
            self.undo_button.setEnabled(self._physics_history.can_undo())
        if shiboken6.isValid(self.redo_button):
            self.redo_button.setEnabled(self._physics_history.can_redo())

    def _begin_slider_drag(self, key):
        if self._syncing or self.controller is None:
            return
        if self._drag_key is not None and self._drag_key != key:
            self._finalize_slider_drag()
        if self._drag_key is None:
            self._drag_key = key
            self._drag_before_snapshot = self._capture_controller_snapshot()

    def _finalize_slider_drag(self, key=None):
        if self._drag_key is None:
            return
        if key is not None and key != self._drag_key:
            return
        before = self._drag_before_snapshot
        self._drag_key = None
        self._drag_before_snapshot = None
        if before is None or self.controller is None:
            return
        raw = self.controller.get_physics_settings() or {}
        after = self._snapshot_from_dict(raw, profile="(custom)")
        if self._physics_history.record(before, after):
            self._last_snapshot = deepcopy(after)
            self._select_profile_combo_silently("(custom)")
        self._update_history_buttons()

    def _on_slider_spin_changed(self, key, val, ctrl, *, cast=float):
        coalesce_key = f"spin:{key}" if ctrl.last_change_source == "spinbox" else None
        self._apply_update({key: cast(val)}, coalesce_key=coalesce_key)

    def _apply_update(self, updates, *, coalesce_key=None):
        if self._syncing or self.controller is None:
            return
        dragging_same = (
            self._drag_key is not None
            and len(updates) == 1
            and self._drag_key in updates
        )
        if self._drag_key is not None and not dragging_same:
            self._finalize_slider_drag()
        before = None if dragging_same else self._capture_controller_snapshot()
        applied = self.controller.apply_physics_settings(updates)
        if dragging_same:
            return
        after_raw = applied if isinstance(applied, dict) else (self.controller.get_physics_settings() or {})
        after = self._snapshot_from_dict(after_raw, profile="(custom)")
        recorded = self._physics_history.record(before, after, coalesce_key=coalesce_key)
        if recorded:
            self._last_snapshot = deepcopy(after)
            self._select_profile_combo_silently("(custom)")
        elif not _SettingsHistory.snapshots_equal(before, after):
            current = self._physics_history.current()
            if current is not None:
                self._last_snapshot = deepcopy(current)
                self._select_profile_combo_silently(current.get("_active_profile"))
            else:
                self._last_snapshot = deepcopy(after)
        self._update_history_buttons()

    def _restore_snapshot(self, target):
        if target is None or self.controller is None:
            return False
        target_profile = target.get("_active_profile")
        payload = {k: deepcopy(v) for k, v in target.items() if not str(k).startswith("_")}
        if self._sim_running:
            payload.pop("LAYOUT_DEVICE_SELECTION", None)
        applied = self.controller.apply_physics_settings(payload)
        display_settings = deepcopy(target)
        if isinstance(applied, dict):
            merged = dict(applied)
            merged.update(payload)
            if self._sim_running and "LAYOUT_DEVICE_SELECTION" in applied:
                merged["LAYOUT_DEVICE_SELECTION"] = applied["LAYOUT_DEVICE_SELECTION"]
            merged["_active_profile"] = target_profile or applied.get("_active_profile", "(custom)")
            display_settings = merged
        else:
            display_settings["_active_profile"] = target_profile or "(custom)"
        self._apply_settings_dict(display_settings, force=True, refresh_profiles=False)
        self._select_profile_combo_silently(display_settings.get("_active_profile"))
        self._last_snapshot = self._snapshot_from_dict(
            display_settings,
            profile=display_settings.get("_active_profile"),
        )
        self._update_history_buttons()
        return True

    def undo(self):
        if self.controller is None:
            return False
        self._finalize_slider_drag()
        target = self._physics_history.undo()
        if target is None:
            self._update_history_buttons()
            return False
        return self._restore_snapshot(target)

    def redo(self):
        if self.controller is None:
            return False
        self._finalize_slider_drag()
        target = self._physics_history.redo()
        if target is None:
            self._update_history_buttons()
            return False
        return self._restore_snapshot(target)

    def _on_undo_clicked(self):
        self.undo()
        self.return_focus_requested.emit()

    def _on_redo_clicked(self):
        self.redo()
        self.return_focus_requested.emit()

    def _on_profile_changed(self, _index):
        if self._syncing or self.controller is None:
            return
        self._finalize_slider_drag()
        name = (combo_value(self.profile_combo) or self.profile_combo.currentText()).strip()
        if not name:
            return
        before = self._capture_controller_snapshot()
        loaded = self.controller.load_profile("physics", name)
        if isinstance(loaded, dict):
            self._apply_settings_dict(loaded, force=True, refresh_profiles=False)
            after_raw = loaded
        else:
            self.sync_from_controller(force=True)
            after_raw = self.controller.get_physics_settings() or {}
        after = self._snapshot_from_dict(after_raw, profile=name)
        self._physics_history.record(before, after)
        self._last_snapshot = deepcopy(after)
        self._update_history_buttons()

    def _on_device_changed(self, _index):
        if self._syncing or self.controller is None:
            return
        spec = combo_value(self.device_combo)
        if spec:
            self._apply_update({"LAYOUT_DEVICE_SELECTION": spec})

    def _on_auto_dt_toggled(self, checked):
        self.dt_spin.setEnabled(not bool(checked))
        if not self._syncing:
            self._apply_update({"AUTO_DT": bool(checked)})

    def _on_packing_geometry_changed(self, _index):
        if self._syncing:
            return
        geom = combo_value(self.packing_geometry_combo)
        if geom in ("Square", "Circle"):
            self._apply_update({"PACKING_GEOMETRY": geom})

    def _populate_profiles(self, active_name):
        profiles = list(self.controller.list_profiles("physics") or []) if self.controller is not None else []
        if active_name and active_name not in profiles:
            if active_name == CACHE_LOADED_PROFILE:
                profiles.insert(0, active_name)
            else:
                profiles.append(active_name)
        blocked = self.profile_combo.blockSignals(True)
        try:
            self.profile_combo.clear()
            for name in profiles:
                key = str(name)
                label = (
                    translate("ViewerControls", "(cache saved)")
                    if key == CACHE_LOADED_PROFILE
                    else key
                )
                self.profile_combo.addItem(label, key)
            if active_name:
                select_combo_value(self.profile_combo, str(active_name))
        finally:
            self.profile_combo.blockSignals(blocked)

    def _auto_device_label(self, settings=None):
        resolved = _resolve_auto_device_label(self.controller, settings=settings)
        return translate("ViewerControls", "Auto ({device})").format(device=resolved)

    def _refresh_auto_device_label(self, settings=None):
        auto_idx = self.device_combo.findData("auto")
        if auto_idx < 0:
            return
        label = self._auto_device_label(settings=settings)
        if self.device_combo.itemText(auto_idx) != label:
            blocked = self.device_combo.blockSignals(True)
            try:
                self.device_combo.setItemText(auto_idx, label)
            finally:
                self.device_combo.blockSignals(blocked)

    def _populate_devices(self, devices, selected_spec, *, settings=None):
        auto_label = self._auto_device_label(settings=settings)
        raw_items = list(devices) if devices else [(auto_label, "auto")]
        items = [
            (auto_label if str(spec).strip().lower() == "auto" else str(label), str(spec))
            for label, spec in raw_items
        ]
        specs = [spec for _lbl, spec in items]
        selected = str(selected_spec or "auto")
        if selected not in specs:
            items.append((auto_label if selected.strip().lower() == "auto" else selected, selected))
        blocked = self.device_combo.blockSignals(True)
        try:
            self.device_combo.clear()
            for label, spec in items:
                self.device_combo.addItem(label, spec)
            select_combo_value(self.device_combo, selected)
        finally:
            self.device_combo.blockSignals(blocked)

    def _apply_settings_dict(self, settings, *, force=False, refresh_profiles=True):
        self._syncing = True
        try:
            if refresh_profiles:
                self._populate_profiles(settings.get("_active_profile", ""))
            elif "_active_profile" in settings and not self.profile_combo.hasFocus():
                active = str(settings.get("_active_profile") or "")
                if active and self.profile_combo.findData(active) >= 0:
                    blocked = self.profile_combo.blockSignals(True)
                    try:
                        select_combo_value(self.profile_combo, active)
                    finally:
                        self.profile_combo.blockSignals(blocked)
            if "_available_devices" in settings or self.device_combo.count() == 0:
                self._populate_devices(
                    settings.get("_available_devices"),
                    settings.get("LAYOUT_DEVICE_SELECTION", PHYSICS_PROFILE_DEFAULTS["LAYOUT_DEVICE_SELECTION"]),
                    settings=settings,
                )
            else:
                self._refresh_auto_device_label(settings=settings)
                if "LAYOUT_DEVICE_SELECTION" in settings:
                    blocked = self.device_combo.blockSignals(True)
                    try:
                        select_combo_value(self.device_combo, str(settings["LAYOUT_DEVICE_SELECTION"]))
                    finally:
                        self.device_combo.blockSignals(blocked)

            for key, _lbl, _sc, _dec in _PHYSICS_FORCE_SPECS:
                ctrl = self.controls[key]
                if force or not ctrl.spinbox.hasFocus():
                    ctrl.set_value(settings.get(key, PHYSICS_PROFILE_DEFAULTS[key]))

            auto_dt = bool(settings.get("AUTO_DT", PHYSICS_PROFILE_DEFAULTS["AUTO_DT"]))
            blocked = self.auto_dt_switch.blockSignals(True)
            try:
                self.auto_dt_switch.setChecked(auto_dt)
            finally:
                self.auto_dt_switch.blockSignals(blocked)
            self.dt_spin.setEnabled(not auto_dt)

            if force or not self.dt_spin.hasFocus():
                self.dt_spin.set_committed_value(_safe_float(settings.get("DT"), PHYSICS_PROFILE_DEFAULTS["DT"]))
            if force or not self.rmsd_window_row.spinbox.hasFocus():
                self.rmsd_window_row.set_value(
                    settings.get("RMSD_WINDOW", PHYSICS_PROFILE_DEFAULTS["RMSD_WINDOW"])
                )

            geom = str(settings.get("PACKING_GEOMETRY", PHYSICS_PROFILE_DEFAULTS["PACKING_GEOMETRY"]))
            if geom not in ("Square", "Circle"):
                geom = "Square"
            blocked = self.packing_geometry_combo.blockSignals(True)
            try:
                select_combo_value(self.packing_geometry_combo, geom)
            finally:
                self.packing_geometry_combo.blockSignals(blocked)

            if force or not self.packing_grid_row.spinbox.hasFocus():
                self.packing_grid_row.set_value(
                    settings.get("PACKING_GRID_SIZE", PHYSICS_PROFILE_DEFAULTS["PACKING_GRID_SIZE"])
                )
        finally:
            self._syncing = False

    def _on_save_clicked(self):
        if self.controller is None:
            return
        self._finalize_slider_drag()
        save_fn = getattr(self.controller, "save_physics_settings_to_config", None) or getattr(
            self.controller, "save_physics_to_custom", None
        )
        if save_fn is None:
            return
        try:
            ok, msg = save_fn()
        except Exception as exc:
            ok, msg = False, str(exc)
        self._saved_ok = bool(ok)
        text = msg or (
            translate("ViewerControls", "Saved to (custom)")
            if ok
            else translate("ViewerControls", "Failed to save physics profile.")
        )
        self.save_feedback_label.setText(text)
        self.save_feedback_label.setProperty("status", "success" if ok else "danger")
        self.save_feedback_label.style().unpolish(self.save_feedback_label)
        self.save_feedback_label.style().polish(self.save_feedback_label)
        self.save_feedback_label.setVisible(True)
        self._feedback_timer.start()
        self._refresh_save_button_icon()
        if ok:
            settings = self.controller.get_physics_settings() or {}
            active_profile = settings.get("_active_profile", "(custom)")
            self._populate_profiles(active_profile)
            self._last_snapshot = self._snapshot_from_dict(settings, profile=active_profile)
        self.return_focus_requested.emit()

    def _clear_save_feedback(self):
        self._saved_ok = False
        if shiboken6.isValid(self) and shiboken6.isValid(self.save_feedback_label):
            self.save_feedback_label.setText("")
            self.save_feedback_label.setVisible(False)
        if shiboken6.isValid(self) and shiboken6.isValid(self.save_button):
            self._refresh_save_button_icon()

    def _refresh_save_button_icon(self):
        if self._saved_ok and self._feedback_timer.isActive():
            self.save_button.setIcon(studio_icon("check", TOKENS["success"]))
        else:
            self.save_button.setIcon(studio_icon("save"))

    def _refresh_history_button_icons(self):
        self.undo_button.setIcon(studio_icon("undo-2"))
        self.redo_button.setIcon(studio_icon("redo-2"))

    def sync_from_controller(self, *, force=False):
        if self.controller is None:
            return
        settings = self.controller.get_physics_settings() or {}
        snap = self._snapshot_from_dict(settings)
        display_settings = settings
        if (
            not force
            and self._last_snapshot
            and _SettingsHistory.snapshots_equal(snap, self._last_snapshot)
            and self._last_snapshot.get("_active_profile")
        ):
            preserved = self._last_snapshot["_active_profile"]
            snap["_active_profile"] = preserved
            if settings.get("_active_profile") != preserved:
                display_settings = dict(settings)
                display_settings["_active_profile"] = preserved
        self._apply_settings_dict(display_settings, force=force, refresh_profiles=force)
        if self._drag_key is None:
            self._last_snapshot = snap
        self.set_sim_running(bool(self.controller.is_sim_running()), _refresh_device=False)

    def close_popups(self):
        self._finalize_slider_drag()
        self._feedback_timer.stop()
        self._saved_ok = False

    def refresh_theme(self):
        self._refresh_save_button_icon()
        self._refresh_history_button_icons()
        self.auto_dt_switch.update()
        self._sync_label_column_width()
        self.update()


# =====================================================================
# Tab 3: Visual (SSN & Manifold Cards)
# =====================================================================

class VisualTab(QWidget):
    """Live visual effects controls: profiles + Save, sliders, 7 colors, 5 switches."""

    LABEL_FIELD_GAP = _TAB_LABEL_FIELD_GAP

    return_focus_requested = Signal()

    def __init__(self, controller, *, allow_auto_edge_alpha=True, parent=None):
        super().__init__(parent)
        self.setObjectName("visualTabBody")
        self.controller = controller
        self.allow_auto_edge_alpha = bool(allow_auto_edge_alpha)
        self._syncing = False
        self._saved_ok = False
        self._visual_history = _SettingsHistory()
        self._last_snapshot = {}
        self._drag_key = None
        self._drag_before_snapshot = None
        self._active_color_picker_key = None
        self._picker_before_snapshot = None
        self.controls = {}
        self.color_rows = {}
        self.slider_labels = {}
        self.color_labels = {}
        self._label_widgets = []
        self._unified_label_width = 0

        self._feedback_timer = QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.setInterval(3000)
        self._feedback_timer.timeout.connect(self._clear_save_feedback)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # 1. Profile Bar + Save button + inline feedback (shared col 0/1 alignment)
        prof_col = QVBoxLayout()
        prof_col.setContentsMargins(0, 0, 0, 0)
        prof_col.setSpacing(4)

        self._profile_grid = QGridLayout()
        self._profile_grid.setContentsMargins(0, 0, 0, 0)
        self._profile_grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
        self._profile_grid.setVerticalSpacing(0)
        self._profile_grid.setColumnStretch(0, 0)
        self._profile_grid.setColumnStretch(1, 1)
        self._profile_grid.setRowMinimumHeight(0, _TAB_HEADER_ROW_HEIGHT)

        self.profile_label = QLabel(translate("Config", "Saved Config:"))
        self.profile_label.setObjectName("controlsLabel")
        self.profile_combo = _CanvasComboBox(self)
        self.profile_combo.setObjectName("visualProfileCombo")
        self.profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        self.profile_combo.return_focus_requested.connect(self.return_focus_requested)

        self.save_button = icon_button(
            "save",
            translate("ViewerControls", "Save current visual settings to the (custom) Visual Effects profile."),
            self,
        )
        self.save_button.setObjectName("visualSaveButton")
        self.save_button.setFixedWidth(ControlsCard.PICK_WIDTH)
        self.save_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.save_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_button.clicked.connect(self._on_save_clicked)

        self.undo_button = icon_button(
            "undo-2",
            translate("Viewer", "Undo visual change"),
            self,
        )
        self.undo_button.setObjectName("visualUndoButton")
        self.undo_button.setFixedWidth(ControlsCard.PICK_WIDTH)
        self.undo_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.undo_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self._on_undo_clicked)

        self.redo_button = icon_button(
            "redo-2",
            translate("Viewer", "Redo visual change"),
            self,
        )
        self.redo_button.setObjectName("visualRedoButton")
        self.redo_button.setFixedWidth(ControlsCard.PICK_WIDTH)
        self.redo_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.redo_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.redo_button.setEnabled(False)
        self.redo_button.clicked.connect(self._on_redo_clicked)

        history_row = QHBoxLayout()
        history_row.setContentsMargins(0, 0, 0, 0)
        history_row.setSpacing(4)
        history_row.addWidget(self.undo_button)
        history_row.addWidget(self.redo_button)

        prof_field_row = QHBoxLayout()
        prof_field_row.setContentsMargins(0, 0, 0, 0)
        prof_field_row.setSpacing(6)
        prof_field_row.addWidget(self.profile_combo, 1)
        prof_field_row.addWidget(self.save_button)
        prof_field_row.addLayout(history_row)

        self._profile_grid.addWidget(
            self.profile_label, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self._profile_grid.addLayout(prof_field_row, 0, 1)
        self._label_widgets.append(self.profile_label)
        prof_col.addLayout(self._profile_grid)

        self.save_feedback_label = QLabel("")
        self.save_feedback_label.setObjectName("sessionInlineStatus")
        self.save_feedback_label.setVisible(False)
        prof_col.addWidget(self.save_feedback_label)
        root.addLayout(prof_col)

        root.addWidget(card_separator())

        # 2. Geometry & Typography Sliders
        slider_grid = QGridLayout()
        slider_grid.setContentsMargins(0, 0, 0, 0)
        slider_grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
        slider_grid.setVerticalSpacing(8)
        slider_grid.setColumnStretch(0, 0)
        slider_grid.setColumnStretch(1, 1)
        self._slider_grid = slider_grid

        for row_idx, (key, label_text, kind, scale, decimals) in enumerate(_VISUAL_SLIDER_SPECS):
            lo, hi = PROFILE_RANGES[key]
            lbl = QLabel(translate("Config", label_text))
            lbl.setObjectName("controlsLabel")
            is_edge_alpha = key == "EDGE_ALPHA"
            with_auto = is_edge_alpha and self.allow_auto_edge_alpha
            ctrl = _SliderSpinRow(
                kind=kind,
                minimum=lo,
                maximum=hi,
                scale=scale,
                decimals=decimals,
                value=VISUAL_PROFILE_DEFAULTS[key],
                allow_auto=with_auto,
                auto_checked=DESKTOP_VISUAL_PROFILE_DEFAULTS["AUTO_EDGE_ALPHA"],
                parent=self,
            )
            ctrl.setObjectName(f"visual_{key}")
            ctrl.drag_started.connect(lambda k=key: self._begin_slider_drag(k))
            ctrl.drag_finished.connect(lambda k=key: self._finalize_slider_drag(k))
            ctrl.value_changed.connect(
                lambda val, k=key, is_int=(kind == "int"), c=ctrl: self._on_slider_spin_changed(
                    k, val, c, cast=int if is_int else float
                )
            )
            if with_auto:
                ctrl.auto_toggled.connect(lambda checked: self._apply_update({"AUTO_EDGE_ALPHA": bool(checked)}))
                self.controls["AUTO_EDGE_ALPHA"] = ctrl.auto_switch
            ctrl.return_focus_requested.connect(self.return_focus_requested)
            self.controls[key] = ctrl
            self.slider_labels[key] = lbl
            self._label_widgets.append(lbl)
            slider_grid.addWidget(lbl, row_idx, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            slider_grid.addWidget(ctrl, row_idx, 1)

        root.addLayout(slider_grid)
        root.addWidget(card_separator())

        # 3. All 7 Viewer Colors
        color_grid = QGridLayout()
        color_grid.setContentsMargins(0, 0, 0, 0)
        color_grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
        color_grid.setVerticalSpacing(6)
        color_grid.setColumnStretch(0, 0)
        color_grid.setColumnStretch(1, 1)
        self._color_grid = color_grid

        for row_idx, (key, label_text) in enumerate(_COLOR_SPECS):
            lbl = QLabel(translate("Config", label_text))
            lbl.setObjectName("controlsLabel")
            color_row = _ColorFieldRow(key, VISUAL_PROFILE_DEFAULTS[key], self)
            color_row.setObjectName(f"visualColor_{key}")
            color_row.picker_opened.connect(self._on_color_picker_opened)
            color_row.picker_closed.connect(self._finalize_color_picker)
            color_row.color_changed.connect(self._on_color_changed)
            color_row.return_focus_requested.connect(self.return_focus_requested)
            self.color_rows[key] = color_row
            self.controls[key] = color_row
            self.color_labels[key] = lbl
            self._label_widgets.append(lbl)
            color_grid.addWidget(lbl, row_idx, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            color_grid.addWidget(color_row, row_idx, 1)

        root.addLayout(color_grid)
        root.addWidget(card_separator())

        # 4. Performance & Diagnostics Switches
        switch_grid = QGridLayout()
        switch_grid.setContentsMargins(0, 0, 0, 0)
        switch_grid.setHorizontalSpacing(8)
        switch_grid.setVerticalSpacing(6)
        switch_grid.setColumnStretch(0, 1)

        for row_idx, (key, label_text) in enumerate(_VISUAL_SWITCH_SPECS):
            lbl = QLabel(translate("ViewerControls", label_text))
            lbl.setObjectName("controlsLabel")
            sw = ToggleSwitch(parent=self)
            sw.setObjectName(f"visualSwitch_{key}")
            sw.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            sw.setCursor(Qt.CursorShape.PointingHandCursor)
            sw.toggled.connect(lambda checked, k=key: self._apply_update({k: bool(checked)}))
            self.controls[key] = sw
            switch_grid.addWidget(lbl, row_idx, 0)
            switch_grid.addWidget(sw, row_idx, 1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        root.addLayout(switch_grid)
        root.addStretch(1)

        self.sync_from_controller(force=True)
        self._visual_history.reset(self._last_snapshot)
        self._update_history_buttons()
        self._sync_label_column_width()

    def _sync_label_column_width(self):
        """Compute and apply one shared left-column width across Saved Config, Sliders, and Colors."""
        widths = [_measure_label_width(lbl) for lbl in self._label_widgets]
        unified_width = max(widths) if widths else 0
        self._unified_label_width = unified_width
        for grid in (self._profile_grid, self._slider_grid, self._color_grid):
            grid.setHorizontalSpacing(self.LABEL_FIELD_GAP)
            grid.setColumnMinimumWidth(0, unified_width)
        return unified_width

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            if hasattr(self, "_color_grid"):
                self._sync_label_column_width()

    def _snapshot_from_dict(self, settings, *, profile=None):
        source = settings if isinstance(settings, dict) else {}
        snap = {
            key: deepcopy(source.get(key, default))
            for key, default in _VISUAL_SNAPSHOT_DEFAULTS.items()
        }
        active = profile if profile is not None else source.get("_active_profile")
        if not active:
            active = combo_value(self.profile_combo) or self.profile_combo.currentText()
        if active:
            snap["_active_profile"] = str(active)
        return snap

    def _capture_controller_snapshot(self):
        if self.controller is None:
            return deepcopy(self._last_snapshot)
        raw = self.controller.get_visual_settings() or {}
        snap = self._snapshot_from_dict(raw)
        if (
            self._last_snapshot
            and _SettingsHistory.snapshots_equal(snap, self._last_snapshot)
            and self._last_snapshot.get("_active_profile")
        ):
            snap["_active_profile"] = self._last_snapshot["_active_profile"]
        return snap

    def _select_profile_combo_silently(self, profile_name):
        if not profile_name:
            return
        target = str(profile_name)
        if self.profile_combo.findData(target) < 0:
            if self.profile_combo.findData("(custom)") >= 0:
                target = "(custom)"
            else:
                return
        blocked = self.profile_combo.blockSignals(True)
        try:
            select_combo_value(self.profile_combo, target)
        finally:
            self.profile_combo.blockSignals(blocked)

    def _update_history_buttons(self):
        if not shiboken6.isValid(self):
            return
        if shiboken6.isValid(self.undo_button):
            self.undo_button.setEnabled(self._visual_history.can_undo())
        if shiboken6.isValid(self.redo_button):
            self.redo_button.setEnabled(self._visual_history.can_redo())

    def _begin_slider_drag(self, key):
        if self._syncing or self.controller is None:
            return
        self._finalize_color_picker()
        if self._drag_key is not None and self._drag_key != key:
            self._finalize_slider_drag()
        if self._drag_key is None:
            self._drag_key = key
            self._drag_before_snapshot = self._capture_controller_snapshot()

    def _finalize_slider_drag(self, key=None):
        if self._drag_key is None:
            return
        if key is not None and key != self._drag_key:
            return
        before = self._drag_before_snapshot
        self._drag_key = None
        self._drag_before_snapshot = None
        if before is None or self.controller is None:
            return
        raw = self.controller.get_visual_settings() or {}
        after = self._snapshot_from_dict(raw, profile="(custom)")
        if self._visual_history.record(before, after):
            self._last_snapshot = deepcopy(after)
            self._select_profile_combo_silently("(custom)")
        self._update_history_buttons()

    def _on_color_picker_opened(self, key):
        if self._syncing or self.controller is None:
            return
        self._finalize_slider_drag()
        if self._active_color_picker_key is not None and self._active_color_picker_key != key:
            self._finalize_color_picker()
        if self._active_color_picker_key is None:
            self._active_color_picker_key = key
            self._picker_before_snapshot = self._capture_controller_snapshot()

    def _finalize_color_picker(self, key=None):
        if self._active_color_picker_key is None:
            return
        if key is not None and key != self._active_color_picker_key:
            return
        before = self._picker_before_snapshot
        self._active_color_picker_key = None
        self._picker_before_snapshot = None
        if before is None or self.controller is None:
            return
        raw = self.controller.get_visual_settings() or {}
        after = self._snapshot_from_dict(raw, profile="(custom)")
        if self._visual_history.record(before, after):
            self._last_snapshot = deepcopy(after)
            self._select_profile_combo_silently("(custom)")
        self._update_history_buttons()

    def _finalize_active_interaction(self):
        self._finalize_slider_drag()
        self._finalize_color_picker()

    def _on_slider_spin_changed(self, key, val, ctrl, *, cast=float):
        coalesce_key = f"spin:{key}" if ctrl.last_change_source == "spinbox" else None
        self._apply_update({key: cast(val)}, coalesce_key=coalesce_key)

    def _on_color_changed(self, key, value):
        if self._syncing or self.controller is None:
            return
        if self._active_color_picker_key == key:
            self.controller.apply_visual_settings({key: value})
            return
        self._apply_update({key: value}, coalesce_key=f"color:{key}")

    def _apply_update(self, updates, *, coalesce_key=None):
        if self._syncing or self.controller is None:
            return
        dragging_same = (
            self._drag_key is not None
            and len(updates) == 1
            and self._drag_key in updates
        )
        if not dragging_same:
            self._finalize_active_interaction()
        before = None if dragging_same else self._capture_controller_snapshot()
        applied = self.controller.apply_visual_settings(updates)
        if dragging_same:
            return
        after_raw = applied if isinstance(applied, dict) else (self.controller.get_visual_settings() or {})
        after = self._snapshot_from_dict(after_raw, profile="(custom)")
        recorded = self._visual_history.record(before, after, coalesce_key=coalesce_key)
        if recorded:
            self._last_snapshot = deepcopy(after)
            self._select_profile_combo_silently("(custom)")
        elif not _SettingsHistory.snapshots_equal(before, after):
            current = self._visual_history.current()
            if current is not None:
                self._last_snapshot = deepcopy(current)
                self._select_profile_combo_silently(current.get("_active_profile"))
            else:
                self._last_snapshot = deepcopy(after)
        self._update_history_buttons()

    def _restore_snapshot(self, target):
        if target is None or self.controller is None:
            return False
        target_profile = target.get("_active_profile")
        payload = {k: deepcopy(v) for k, v in target.items() if not str(k).startswith("_")}
        applied = self.controller.apply_visual_settings(payload)
        display_settings = deepcopy(target)
        if isinstance(applied, dict):
            merged = dict(applied)
            merged.update(payload)
            merged["_active_profile"] = target_profile or applied.get("_active_profile", "(custom)")
            display_settings = merged
        else:
            display_settings["_active_profile"] = target_profile or "(custom)"
        self._apply_settings_dict(display_settings, force=True, refresh_profiles=False)
        self._select_profile_combo_silently(display_settings.get("_active_profile"))
        self._last_snapshot = self._snapshot_from_dict(
            display_settings,
            profile=display_settings.get("_active_profile"),
        )
        self._update_history_buttons()
        return True

    def undo(self):
        if self.controller is None:
            return False
        for row in self.color_rows.values():
            row.close_picker()
        self._finalize_active_interaction()
        target = self._visual_history.undo()
        if target is None:
            self._update_history_buttons()
            return False
        return self._restore_snapshot(target)

    def redo(self):
        if self.controller is None:
            return False
        for row in self.color_rows.values():
            row.close_picker()
        self._finalize_active_interaction()
        target = self._visual_history.redo()
        if target is None:
            self._update_history_buttons()
            return False
        return self._restore_snapshot(target)

    def _on_undo_clicked(self):
        self.undo()
        self.return_focus_requested.emit()

    def _on_redo_clicked(self):
        self.redo()
        self.return_focus_requested.emit()

    def _on_profile_changed(self, _index):
        if self._syncing or self.controller is None:
            return
        self._finalize_active_interaction()
        name = (combo_value(self.profile_combo) or self.profile_combo.currentText()).strip()
        if not name:
            return
        before = self._capture_controller_snapshot()
        loaded = self.controller.load_profile("visual", name)
        if isinstance(loaded, dict):
            self._apply_settings_dict(loaded, force=True, refresh_profiles=False)
            after_raw = loaded
        else:
            self.sync_from_controller(force=True)
            after_raw = self.controller.get_visual_settings() or {}
        after = self._snapshot_from_dict(after_raw, profile=name)
        self._visual_history.record(before, after)
        self._last_snapshot = deepcopy(after)
        self._update_history_buttons()

    def _on_save_clicked(self):
        if self.controller is None:
            return
        self._finalize_active_interaction()
        try:
            ok, msg = self.controller.save_visual_to_custom()
        except Exception as exc:
            ok, msg = False, str(exc)
        self._saved_ok = bool(ok)
        text = msg or (
            translate("ViewerControls", "Saved to (custom)")
            if ok
            else translate("ViewerControls", "Failed to save visual profile.")
        )
        self.save_feedback_label.setText(text)
        self.save_feedback_label.setProperty("status", "success" if ok else "danger")
        self.save_feedback_label.style().unpolish(self.save_feedback_label)
        self.save_feedback_label.style().polish(self.save_feedback_label)
        self.save_feedback_label.setVisible(True)
        self._feedback_timer.start()
        self._refresh_save_button_icon()
        if ok:
            settings = self.controller.get_visual_settings() or {}
            active_profile = settings.get("_active_profile", "(custom)")
            self._populate_profiles(active_profile)
            self._last_snapshot = self._snapshot_from_dict(settings, profile=active_profile)
        self.return_focus_requested.emit()

    def _clear_save_feedback(self):
        self._saved_ok = False
        if shiboken6.isValid(self) and shiboken6.isValid(self.save_feedback_label):
            self.save_feedback_label.setText("")
            self.save_feedback_label.setVisible(False)
        if shiboken6.isValid(self) and shiboken6.isValid(self.save_button):
            self._refresh_save_button_icon()

    def _refresh_save_button_icon(self):
        if self._saved_ok and self._feedback_timer.isActive():
            self.save_button.setIcon(studio_icon("check", TOKENS["success"]))
        else:
            self.save_button.setIcon(studio_icon("save"))

    def _refresh_history_button_icons(self):
        self.undo_button.setIcon(studio_icon("undo-2"))
        self.redo_button.setIcon(studio_icon("redo-2"))

    def _populate_profiles(self, active_name):
        profiles = list(self.controller.list_profiles("visual") or []) if self.controller is not None else []
        if active_name and active_name not in profiles:
            profiles.append(active_name)
        blocked = self.profile_combo.blockSignals(True)
        try:
            self.profile_combo.clear()
            for name in profiles:
                self.profile_combo.addItem(str(name), str(name))
            if active_name:
                select_combo_value(self.profile_combo, str(active_name))
        finally:
            self.profile_combo.blockSignals(blocked)

    def _apply_settings_dict(self, settings, *, force=False, refresh_profiles=True):
        self._syncing = True
        try:
            if refresh_profiles:
                self._populate_profiles(settings.get("_active_profile", ""))
            elif "_active_profile" in settings and not self.profile_combo.hasFocus():
                active = str(settings.get("_active_profile") or "")
                if active and self.profile_combo.findData(active) >= 0:
                    blocked = self.profile_combo.blockSignals(True)
                    try:
                        select_combo_value(self.profile_combo, active)
                    finally:
                        self.profile_combo.blockSignals(blocked)

            for key, _lbl, _kind, _sc, _dec in _VISUAL_SLIDER_SPECS:
                ctrl = self.controls[key]
                if force or not ctrl.spinbox.hasFocus():
                    ctrl.set_value(settings.get(key, VISUAL_PROFILE_DEFAULTS[key]))

            if self.allow_auto_edge_alpha:
                edge_ctrl = self.controls["EDGE_ALPHA"]
                edge_ctrl.set_auto_checked(
                    bool(settings.get("AUTO_EDGE_ALPHA", DESKTOP_VISUAL_PROFILE_DEFAULTS["AUTO_EDGE_ALPHA"]))
                )

            for key, _lbl in _COLOR_SPECS:
                row = self.color_rows[key]
                if force or not row.field.hasFocus():
                    row.set_value(settings.get(key, VISUAL_PROFILE_DEFAULTS[key]))

            for key, _lbl in _VISUAL_SWITCH_SPECS:
                sw = self.controls[key]
                blocked = sw.blockSignals(True)
                try:
                    sw.setChecked(bool(settings.get(key, VISUAL_PROFILE_DEFAULTS[key])))
                finally:
                    sw.blockSignals(blocked)
        finally:
            self._syncing = False

    def sync_from_controller(self, *, force=False):
        if self.controller is None:
            return
        settings = self.controller.get_visual_settings() or {}
        snap = self._snapshot_from_dict(settings)
        display_settings = settings
        if (
            not force
            and self._last_snapshot
            and _SettingsHistory.snapshots_equal(snap, self._last_snapshot)
            and self._last_snapshot.get("_active_profile")
        ):
            preserved = self._last_snapshot["_active_profile"]
            snap["_active_profile"] = preserved
            if settings.get("_active_profile") != preserved:
                display_settings = dict(settings)
                display_settings["_active_profile"] = preserved
        self._apply_settings_dict(display_settings, force=force, refresh_profiles=force)
        if self._drag_key is None and self._active_color_picker_key is None:
            self._last_snapshot = snap

    def close_popups(self):
        self._feedback_timer.stop()
        self._saved_ok = False
        for row in self.color_rows.values():
            row.close_picker()
        self._finalize_active_interaction()

    def refresh_theme(self):
        self._refresh_save_button_icon()
        self._refresh_history_button_icons()
        for row in self.color_rows.values():
            row.refresh_theme()
        for key, _lbl in _VISUAL_SWITCH_SPECS:
            self.controls[key].update()
        if self.allow_auto_edge_alpha and "AUTO_EDGE_ALPHA" in self.controls:
            self.controls["AUTO_EDGE_ALPHA"].update()
        self._sync_label_column_width()
        self.update()


# =====================================================================
# Tab 4: Jobs
# =====================================================================

class JobsTab(QWidget):
    """Dedicated tab embedding Viewer_Jobs_Card.JobsSection."""

    resized = Signal()
    badge_changed = Signal()

    def __init__(self, jobs=None, *, confirm_stop=None, keyboard_back=None, parent=None):
        super().__init__(parent)
        self.setObjectName("jobsTabBody")
        self.jobs = jobs
        self.jobs_section = None
        self.empty_label = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        if jobs is not None:
            self.jobs_section = JobsSection(
                jobs,
                confirm=confirm_stop,
                parent=self,
                heading_separator=True,
                heading_height=_TAB_HEADER_ROW_HEIGHT,
                spacing=10,
            )
            self.heading = self.jobs_section.heading
            self.heading_separator = self.jobs_section.heading_separator
            if keyboard_back is not None:
                self.jobs_section.keyboard_back = keyboard_back
            self.jobs_section.resized.connect(self._on_section_changed)
            self.jobs_section.acted.connect(self.badge_changed)
            layout.addWidget(self.jobs_section)
        else:
            self.heading = QLabel(translate("ViewerControls", "Background jobs"))
            self.heading.setObjectName("controlsHeading")
            self.heading.setMinimumHeight(_TAB_HEADER_ROW_HEIGHT)
            self.heading.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(self.heading)
            self.heading_separator = card_separator()
            layout.addWidget(self.heading_separator)
            self.empty_label = QLabel(translate("ViewerControls", "No background jobs."))
            self.empty_label.setObjectName("jobEmpty")
            layout.addWidget(self.empty_label)
        layout.addStretch(1)

    def _on_section_changed(self):
        self.badge_changed.emit()
        self.resized.emit()

    def refresh_jobs(self):
        if self.jobs_section is not None:
            self.jobs_section.refresh()
        self.badge_changed.emit()

    def badge_summary(self):
        """Return (count, has_failed) across all lanes of the job source."""
        if self.jobs is None:
            return 0, False
        lanes = self.jobs.lanes() or ()
        count = 0
        has_failed = False
        for lane in lanes:
            for row in lane.rows:
                count += 1
                if getattr(row, "state", None) == "failed":
                    has_failed = True
        return count, has_failed

    def refresh_theme(self):
        if self.jobs_section is not None:
            self.jobs_section.refresh_theme()
        self.update()


# =====================================================================
# Tab 5: Info (Controls Table + List of Commands Button)
# =====================================================================

class InfoTab(QWidget):
    """Mouse and keyboard controls table + List of commands link button."""

    def __init__(self, text, *, controls_title=None, parent=None):
        super().__init__(parent)
        self.setObjectName("infoTabBody")
        self.rows = controls_rows(text)
        self.key_holders = []
        self.key_caps = []
        self.descriptions = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self.heading = QLabel(
            controls_title or translate("Viewer", "Mouse and keyboard controls")
        )
        self.heading.setObjectName("controlsHeading")
        self.heading.setMinimumHeight(_TAB_HEADER_ROW_HEIGHT)
        self.heading.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.heading)

        self.heading_separator = card_separator()
        layout.addWidget(self.heading_separator)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        self.controls_grid = grid

        for row_idx, (keys, description) in enumerate(self.rows):
            holder = self._keys_widget(keys)
            holder.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.key_holders.append(holder)
            grid.addWidget(holder, row_idx, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            desc = QLabel(description)
            desc.setObjectName("controlsDescription")
            desc.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            desc.setWordWrap(True)
            desc.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self.descriptions.append(desc)
            grid.addWidget(desc, row_idx, 1)

        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        layout.addStretch(1)

        # List of commands link anchored to the bottom-left corner of the Info tab.
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(8)
        self.commands_button = QPushButton(translate("ViewerControls", "List of commands"), self)
        self.commands_button.setObjectName("controlsLink")
        self.commands_button.setIcon(studio_icon("file-text", TOKENS["accent_text"]))
        self.commands_button.setIconSize(QSize(16, 16))
        self.commands_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.commands_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.commands_button.clicked.connect(self.open_command_list)
        self.show_command_list_availability()
        footer.addWidget(self.commands_button)
        footer.addStretch(1)
        layout.addLayout(footer)

    def _keys_widget(self, keys):
        holder = QWidget(self)
        holder.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        holder.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(ControlsCard.KEY_GAP)
        for idx, key in enumerate(keys):
            if idx:
                plus = QLabel("+", holder)
                plus.setObjectName("controlsPlus")
                row.addWidget(plus)
            cap = QLabel(key, holder)
            cap.setObjectName("controlsKey")
            cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.key_caps.append(cap)
            row.addWidget(cap)
        return holder

    def show_command_list_availability(self):
        found = command_list_path(installed_language()) is not None
        self.commands_button.setEnabled(found)
        self.commands_button.setToolTip(
            translate("ViewerControls", "Open the list of commands in your web browser")
            if found
            else translate(
                "ViewerControls",
                "The list of commands is not installed: docs/list_of_commands.html is missing.",
            )
        )

    def open_command_list(self):
        page = command_list_path(installed_language())
        if page is None:
            self.show_command_list_availability()
            return False
        Desktop_Open.open_path(page)
        return True

    def refresh_theme(self):
        self.commands_button.setIcon(studio_icon("file-text", TOKENS["accent_text"]))
        self.update()


# =====================================================================
# Shared Base Floating Card Chrome & SSN / Manifold Variants
# =====================================================================

class ViewerSessionCardBase(QWidget):
    """Shared floating Studio Theme card shell with pill tab header and scrolling panes."""

    PAD = ControlsCard.PAD
    RADIUS = ControlsCard.RADIUS
    CLOSE_SIZE = ControlsCard.CLOSE_SIZE
    ANCHOR_GAP = ControlsCard.ANCHOR_GAP
    MIN_HEIGHT = 180
    MAX_HEIGHT = 550
    CARD_WIDTH = 612
    EDGE = ControlsCard.EDGE
    SHADOW = ControlsCard.SHADOW

    TAB_ORDER: tuple[str, ...] = ()
    LAYOUT_VARIANT: str = "ssn"

    tab_changed = Signal(str)
    _measure_requested = Signal()

    def __init__(
        self,
        title,
        text,
        anchor=None,
        parent=None,
        *,
        session=None,
        controls_title=None,
        area=None,
        command=None,
        command_line_open=None,
        jobs=None,
        confirm_stop=None,
        session_controller=None,
        initial_tab=None,
    ):
        super().__init__(parent)
        self.setObjectName("viewerControlsCard")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMouseTracking(True)
        self.setAccessibleName(title)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.on_closed = None
        self.anchor = anchor
        self.session = session
        self.controls_title = controls_title
        self.area = area
        self.command = command
        self.command_line_open = command_line_open
        self.jobs = jobs
        self.confirm_stop = confirm_stop
        self.controller = session_controller
        self.pickers = session_file_pickers() if session is not None else {}

        self._current_field = None
        self._tab_buttons: dict[str, QPushButton] = {}
        self._tab_scrolls: dict[str, _TabScrollArea] = {}
        self._tab_panes: dict[str, QWidget] = {}
        self._tab_indices: dict[str, int] = {}
        self._active_tab = "session"
        self._jobs_badge_count = 0
        self._jobs_has_failed = False

        self.session_tab: SessionTab | None = None
        self.physics_tab: PhysicsTab | None = None
        self.visual_tab: VisualTab | None = None
        self.jobs_tab: JobsTab | None = None
        self.info_tab: InfoTab | None = None

        self._measure_requested.connect(self._measure_again, Qt.ConnectionType.QueuedConnection)

        margin = self.SHADOW
        top = margin - 2
        outer = QVBoxLayout(self)
        outer.setContentsMargins(
            margin + self.PAD,
            top + self.PAD - 4,
            margin + self.PAD - 2,
            2 * margin - top + self.PAD,
        )
        outer.setSpacing(10)

        # Top header: pill tab bar on the left + × close button on the right (NO List of commands here!)
        self.header_layout = QHBoxLayout()
        self.header_layout.setContentsMargins(0, 0, 0, 0)
        self.header_layout.setSpacing(8)

        self.tab_track = QFrame(self)
        self.tab_track.setObjectName("sessionTabTrack")
        track_layout = QHBoxLayout(self.tab_track)
        track_layout.setContentsMargins(3, 3, 3, 3)
        track_layout.setSpacing(2)

        for key in self.TAB_ORDER:
            btn = QPushButton(self._tab_label_text(key), self.tab_track)
            btn.setObjectName("sessionTabButton")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setProperty("tabKey", key)
            btn.clicked.connect(lambda _checked=False, k=key: self.set_active_tab(k))
            self._tab_buttons[key] = btn
            track_layout.addWidget(btn)

        self.header_layout.addWidget(self.tab_track)
        self.header_layout.addStretch(1)
        self.close_button = card_close_button(self.CLOSE_SIZE, self.close)
        self.close_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.header_layout.addWidget(self.close_button)
        outer.addLayout(self.header_layout)

        # Stacked scrolling panes
        self.stack = QStackedWidget(self)
        self.stack.setObjectName("sessionTabStack")
        self.stack.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._build_tabs(text)
        outer.addWidget(self.stack, 1)

        # Expose familiar attributes from Session/Jobs/Info panes for compatibility
        self.path_fields = self.session_tab.path_fields if self.session_tab is not None else {}
        self.pick_buttons = self.session_tab.pick_buttons if self.session_tab is not None else {}
        self.file_labels = self.session_tab.file_labels if self.session_tab is not None else {}
        self.count_labels = self.session_tab.count_labels if self.session_tab is not None else {}
        self.jobs_section = self.jobs_tab.jobs_section if self.jobs_tab is not None else None
        self.commands_button = self.info_tab.commands_button if self.info_tab is not None else None
        self.key_holders = self.info_tab.key_holders if self.info_tab is not None else []
        self.key_caps = self.info_tab.key_caps if self.info_tab is not None else []
        self.descriptions = self.info_tab.descriptions if self.info_tab is not None else []

        self._enforce_focus_policies()
        self._update_jobs_badge()
        self.refresh_theme()

        target_tab = initial_tab if initial_tab in self._tab_indices else self.TAB_ORDER[0]
        self.set_active_tab(target_tab, emit=False, reposition=False)

        self._sim_state_callback = None
        if self.controller is not None and callable(getattr(self.controller, "register_sim_state_callback", None)):
            self._sim_state_callback = self._on_controller_sim_state_changed
            try:
                self.controller.register_sim_state_callback(self._sim_state_callback)
            except Exception:
                self._sim_state_callback = None

        if parent is not None:
            parent.installEventFilter(self)

    def _on_controller_sim_state_changed(self, running):
        if shiboken6.isValid(self):
            self.set_sim_running(bool(running))

    def _tab_label_text(self, key):
        labels = {
            "session": translate("ViewerControls", "Session"),
            "physics": translate("ViewerControls", "Physics"),
            "visual": translate("ViewerControls", "Visual"),
            TAB_JOBS: translate("ViewerControls", "Jobs"),
            "info": translate("ViewerControls", "Info"),
        }
        return labels.get(key, key.title())

    def _resolved_layout_mode(self):
        if self.controller is not None:
            try:
                mode = str(self.controller.layout_mode()).strip().lower()
                if mode in ("ssn", "umap", "pacmap"):
                    return mode
            except Exception:
                pass
        return "ssn" if self.LAYOUT_VARIANT == "ssn" else "umap"

    def _build_tabs(self, controls_text):
        mode = self._resolved_layout_mode()
        for key in self.TAB_ORDER:
            if key == "session":
                pane = SessionTab(
                    self.controller,
                    layout_mode=mode,
                    session=self.session,
                    pickers=self.pickers,
                    on_pick_file=self.pick_file,
                    on_field_touched=self._field_touched,
                    on_field_selected=self._field_selected,
                    on_refresh_requested=self._on_session_reloaded,
                    parent=self,
                )
                pane.return_focus_requested.connect(self._return_focus_to_canvas)
                self.session_tab = pane
            elif key == "physics":
                pane = PhysicsTab(self.controller, parent=self)
                pane.return_focus_requested.connect(self._return_focus_to_canvas)
                self.physics_tab = pane
            elif key == "visual":
                pane = VisualTab(
                    self.controller,
                    allow_auto_edge_alpha=(self.LAYOUT_VARIANT == "ssn"),
                    parent=self,
                )
                pane.return_focus_requested.connect(self._return_focus_to_canvas)
                self.visual_tab = pane
            elif key == TAB_JOBS:
                pane = JobsTab(
                    self.jobs,
                    confirm_stop=self.confirm_stop,
                    keyboard_back=self._return_focus_to_canvas,
                    parent=self,
                )
                pane.resized.connect(self._jobs_resized)
                pane.badge_changed.connect(self._update_jobs_badge)
                self.jobs_tab = pane
            elif key == "info":
                pane = InfoTab(
                    controls_text,
                    controls_title=self.controls_title,
                    parent=self,
                )
                self.info_tab = pane
            else:
                continue

            wrapper = QWidget()
            wrapper.setObjectName("controlsBody")
            wrap_lay = QVBoxLayout(wrapper)
            wrap_lay.setContentsMargins(0, 0, 6, 0)
            wrap_lay.setSpacing(0)
            wrap_lay.addWidget(pane)

            scroll = _TabScrollArea(self.stack)
            scroll.setWidget(wrapper)
            idx = self.stack.addWidget(scroll)
            self._tab_panes[key] = pane
            self._tab_scrolls[key] = scroll
            self._tab_indices[key] = idx

    def _enforce_focus_policies(self):
        editable_types = (_CanvasLineEdit, _CanvasIntSpinBox, _CanvasFloatSpinBox, _CanvasComboBox)
        for child in self.findChildren(QWidget):
            if isinstance(child, editable_types):
                child.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
                continue
            # Keep internal QLineEdit inside spinboxes click-focusable so typing works.
            if isinstance(child.parentWidget(), (_CanvasIntSpinBox, _CanvasFloatSpinBox)):
                child.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
                continue
            if self.jobs_section is not None and self.jobs_section.isAncestorOf(child):
                if child.focusPolicy() == Qt.FocusPolicy.TabFocus:
                    continue
            child.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _return_focus_to_canvas(self):
        host = self.parentWidget()
        if host is not None and shiboken6.isValid(host):
            host.setFocus()

    def _has_editable_focus(self):
        focused = QApplication.focusWidget()
        if focused is None or not self.isAncestorOf(focused):
            return False
        return isinstance(focused, (QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox))

    def _on_session_reloaded(self):
        if self.physics_tab is not None:
            self.physics_tab.sync_from_controller(force=False)

    # ---- Tab selection & Jobs badge ----

    def tab_keys(self):
        return tuple(self.TAB_ORDER)

    def active_tab(self):
        return self._active_tab

    def tab_button(self, key):
        return self._tab_buttons.get(key)

    def set_active_tab(self, key, *, emit=True, reposition=True):
        if key not in self._tab_indices:
            return False
        changed = key != self._active_tab
        self._active_tab = key
        self.stack.setCurrentIndex(self._tab_indices[key])
        self.scroll = self._tab_scrolls[key]
        for tab_key, button in self._tab_buttons.items():
            blocked = button.blockSignals(True)
            try:
                button.setChecked(tab_key == key)
            finally:
                button.blockSignals(blocked)
        if reposition and not self.isHidden():
            self.place()
        if emit and changed:
            self.tab_changed.emit(key)
        return True

    def jobs_badge_count(self):
        return self._jobs_badge_count

    def _update_jobs_badge(self):
        btn = self._tab_buttons.get(TAB_JOBS)
        if btn is None or self.jobs_tab is None:
            return
        count, has_failed = self.jobs_tab.badge_summary()
        self._jobs_badge_count = count
        self._jobs_has_failed = has_failed
        base = self._tab_label_text(TAB_JOBS)
        label = f"{base} ({count})" if count > 0 else base
        if btn.text() != label:
            btn.setText(label)
        btn.setProperty("hasBadge", count > 0)
        btn.setProperty("hasFailed", has_failed)
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    # ---- Public Refresh & Live State Hooks ----

    def set_sim_running(self, running):
        if self.physics_tab is not None:
            self.physics_tab.set_sim_running(running)

    def refresh(self):
        if self.session_tab is not None:
            self.session_tab.refresh_overview()
            self.session_tab.sync_from_controller(force=False)
        if self.physics_tab is not None:
            self.physics_tab.sync_from_controller(force=False)
        if self.visual_tab is not None:
            self.visual_tab.sync_from_controller(force=False)

    def refresh_jobs(self):
        if self.jobs_tab is not None:
            self.jobs_tab.refresh_jobs()
        self._update_jobs_badge()

    def refresh_theme(self):
        t = TOKENS
        self.setStyleSheet(
            f"""
            {card_qss(t, self.CLOSE_SIZE)}
            QFrame#sessionTabTrack {{
                background: {t['track']};
                border: none;
                border-radius: 10px;
            }}
            QPushButton#sessionTabButton {{
                background: transparent;
                color: {t['text_muted']};
                border: 1px solid transparent;
                border-radius: 7px;
                padding: 4px 10px;
                min-height: 20px;
                font-weight: 400;
            }}
            QPushButton#sessionTabButton:hover:!checked {{
                color: {t['text']};
            }}
            QPushButton#sessionTabButton:checked {{
                background: {t['surface']};
                color: {t['text']};
                border: 1px solid {t['border']};
                border-bottom-color: {t['field_border_hover']};
                font-weight: 600;
            }}
            QPushButton#sessionTabButton[hasBadge="true"]:!checked {{
                color: {t['accent_text']};
                font-weight: 600;
            }}
            QPushButton#sessionTabButton[hasFailed="true"]:!checked {{
                color: {t['danger']};
                font-weight: 600;
            }}
            QScrollArea#sessionTabScroll,
            QScrollArea#sessionTabScroll > QWidget#qt_scrollarea_viewport,
            QWidget#sessionTabBody,
            QWidget#sessionHeaderRow,
            QWidget#physicsTabBody,
            QWidget#visualTabBody,
            QWidget#jobsTabBody,
            QWidget#jobsSection,
            QWidget#infoTabBody,
            QStackedWidget {{
                background: transparent;
                border: none;
            }}
            QLabel#controlsHeading {{ background: transparent; color: {t['text']}; font-weight: 400; padding: 0px; }}
            QLabel#controlsLabel {{ background: transparent; color: {t['text_soft']}; }}
            QLabel#controlsValue {{ background: transparent; color: {t['text']}; }}
            QLabel#controlsDescription {{ background: transparent; color: {t['text_soft']}; }}
            QLabel#controlsPlus {{ background: transparent; color: {t['text_subtle']}; }}
            QLabel#jobLane, QLabel#jobLead, QLabel#jobState, QLabel#jobEmpty {{ background: transparent; }}
            QLabel#controlsKey {{ {key_cap_qss(t)} }}
            QLabel#sessionMethodBadge {{
                background: {t['accent_soft']};
                color: {t['accent_text']};
                border: 1px solid {t['separator']};
                border-radius: 6px;
                padding: 1px 7px;
                font-weight: 600;
            }}
            QLabel#sessionInlineStatus {{
                background: transparent;
                color: {t['text_subtle']};
            }}
            QLabel#sessionInlineStatus[status="success"] {{
                color: {t['success']};
            }}
            QLabel#sessionInlineStatus[status="danger"] {{
                color: {t['danger']};
            }}
            QLineEdit#controlsPath {{
                background: {t['field']}; color: {t['text']};
                border: 1px solid {t['field_border']}; border-radius: {t['radius']}px;
                padding: 3px 8px; min-height: 20px;
                selection-background-color: {t['accent_soft']}; selection-color: {t['text']};
            }}
            QLineEdit#controlsPath:hover {{ border-color: {t['field_border_hover']}; }}
            QLineEdit#controlsPath[fixed="true"] {{
                background: transparent; color: {t['text_soft']}; border-color: {t['separator']};
            }}
            QLineEdit#controlsPath[fixed="true"]:hover {{ border-color: {t['field_border']}; }}
            QPushButton#controlsLink {{
                background: transparent; border: none; border-radius: 6px; color: {t['accent_text']};
                font-weight: 600; text-align: left; padding: 3px 8px 3px 4px; min-height: 0px;
            }}
            QPushButton#controlsLink:hover {{ background: {t['tint_hover']}; }}
            QPushButton#controlsLink:pressed {{ background: {t['separator']}; }}
            QPushButton#controlsLink:disabled {{ color: {t['text_disabled']}; }}
            """
            + section_qss(t)
        )
        if self.close_button is not None:
            self.close_button.setIcon(studio_icon("x", t["text_muted"]))
        for pane in self._tab_panes.values():
            if hasattr(pane, "refresh_theme"):
                pane.refresh_theme()
        self.update()

    # ---- File picking & Info command list delegation ----

    def pick_file(self, key):
        picker = self.pickers.get(key) if key in PICK_TOOLTIPS else None
        if picker is None or self.command is None:
            return False
        self.command(picker)
        self._return_focus_to_canvas()
        return True

    def show_command_list_availability(self):
        if self.info_tab is not None:
            self.info_tab.show_command_list_availability()

    def open_command_list(self):
        if self.info_tab is not None:
            return self.info_tab.open_command_list()
        return False

    # ---- PathField Copy / Select All Event Filter ----

    def _field_touched(self, field):
        self._current_field = field

    def _field_selected(self, field):
        if not field.hasSelectedText():
            return
        self._current_field = field
        for other in self.path_fields.values():
            if other is not field and other.hasSelectedText():
                other.deselect()

    def selected_field(self):
        fields = (self._current_field, *self.path_fields.values())
        return next((f for f in fields if f is not None and f.hasSelectedText()), None)

    def copy_selection(self):
        field = self.selected_field()
        if field is None:
            return False
        field.copy()
        return True

    def select_all(self):
        field = self._current_field
        if field is None or not field.text():
            return False
        field.selectAll()
        return True

    def eventFilter(self, watched, event):
        if (
            event.type() == QEvent.Type.KeyPress
            and watched is self.parentWidget()
            and not self.isHidden()
            and not (self.command_line_open is not None and self.command_line_open())
            and not self._has_editable_focus()
        ):
            if event.matches(QKeySequence.StandardKey.Copy):
                return self.copy_selection()
            if event.matches(QKeySequence.StandardKey.SelectAll):
                return self.select_all()
        return False

    # ---- Geometry, Placement & Painting ----

    def _jobs_resized(self):
        self._measure_requested.emit()

    def _measure_again(self):
        if shiboken6.isValid(self) and not self.isHidden():
            self.place()

    def card_rect(self):
        margin = self.SHADOW
        return QRectF(margin, margin - 2, self.width() - 2 * margin, self.height() - 2 * margin)

    def _consistent_pane_height(self):
        """Return a single pane height shared by every tab in this card.

        Measures all static/content tabs (excluding the dynamically sized Jobs
        tab whenever other tabs exist) so switching between tabs or adding /
        removing background jobs never changes the card's height.
        """
        keys = [key for key in self.TAB_ORDER if key != TAB_JOBS]
        if not keys:
            keys = list(self.TAB_ORDER)
        pane_h = 0
        for key in keys:
            scroll = self._tab_scrolls.get(key)
            if scroll is None or scroll.widget() is None:
                continue
            pane = self._tab_panes.get(key)
            if pane is not None and pane.layout() is not None:
                pane.layout().activate()
            pane_widget = scroll.widget()
            if pane_widget.layout() is not None:
                pane_widget.layout().activate()
            pane_h = max(pane_h, pane_widget.sizeHint().height())
        return pane_h

    def natural_size(self):
        """Stable card width and consistent height across all tabs, capped at MAX_HEIGHT."""
        for widget in (self, *self.findChildren(QWidget)):
            widget.ensurePolished()
        margins = self.layout().contentsMargins()
        header_w = self.header_layout.sizeHint().width() + margins.left() + margins.right()
        width = max(self.CARD_WIDTH + 2 * self.SHADOW, header_w)

        pane_h = self._consistent_pane_height()

        header_h = max(self.header_layout.sizeHint().height(), self.tab_track.sizeHint().height(), self.CLOSE_SIZE)
        chrome_h = (
            margins.top()
            + margins.bottom()
            + header_h
            + self.layout().spacing()
        )
        height = max(self.MIN_HEIGHT + 2 * self.SHADOW, min(chrome_h + pane_h + 6, self.MAX_HEIGHT + 2 * self.SHADOW))
        return QSize(width, height)

    def fit(self, max_width, max_height):
        natural = self.natural_size()
        width = max(1, min(natural.width(), max_width))
        height = max(1, min(natural.height(), max_height))
        self.setFixedSize(width, height)

    def place(self):
        host = self.parentWidget()
        if host is None:
            return
        room = (
            self.area()
            if self.area is not None
            else host.rect().adjusted(self.EDGE, self.EDGE, -self.EDGE, -self.EDGE)
        )
        corner = self.anchor.mapTo(host, QPoint(0, 0)) if self.anchor is not None else room.bottomLeft()
        above = corner.y() - self.ANCHOR_GAP - room.top()
        self.fit(room.width() + 2 * self.SHADOW, max(above, self.MIN_HEIGHT) + 2 * self.SHADOW)
        card = self.card_rect()
        x = corner.x() - round(card.left())
        y = corner.y() - self.ANCHOR_GAP - round(card.bottom())
        right = room.left() + room.width()
        x = max(room.left() - round(card.left()), min(x, right - round(card.right())))
        y = max(y, room.top() - round(card.top()))
        self.move(x, y)

    def open(self):
        self.place()
        self.show()
        self.raise_()
        if self.jobs_section is not None:
            self._jobs_resized()
        return self

    def closeEvent(self, event):
        if (
            self._sim_state_callback is not None
            and self.controller is not None
            and callable(getattr(self.controller, "unregister_sim_state_callback", None))
        ):
            try:
                self.controller.unregister_sim_state_callback(self._sim_state_callback)
            except Exception:
                pass
            self._sim_state_callback = None
        if self.physics_tab is not None:
            self.physics_tab.close_popups()
        if self.visual_tab is not None:
            self.visual_tab.close_popups()
        super().closeEvent(event)
        if self.on_closed is not None:
            self.on_closed()

    def paintEvent(self, event):
        painter = QPainter(self)
        paint_card(painter, self.card_rect(), self.RADIUS, QColor(TOKENS["tint"]))
        painter.end()

    def _take(self, event, position):
        if self.card_rect().contains(position):
            event.accept()
        else:
            event.ignore()

    def mousePressEvent(self, event):
        self._take(event, event.position())

    def mouseReleaseEvent(self, event):
        self._take(event, event.position())

    def mouseDoubleClickEvent(self, event):
        self._take(event, event.position())

    def mouseMoveEvent(self, event):
        self._take(event, event.position())

    def wheelEvent(self, event):
        self._take(event, event.position())

    def contextMenuEvent(self, event):
        self._take(event, QPointF(event.pos()))


class SSNSessionCard(ViewerSessionCardBase):
    """Tabbed Session card for SSN (force-directed physics) sessions: 5 tabs."""

    LAYOUT_VARIANT = "ssn"
    TAB_ORDER = ("session", "physics", "visual", TAB_JOBS, "info")


class ManifoldSessionCard(ViewerSessionCardBase):
    """Tabbed Session card for UMAP / PaCMAP sessions: 4 tabs (no Physics tab)."""

    LAYOUT_VARIANT = "manifold"
    TAB_ORDER = ("session", "visual", TAB_JOBS, "info")


def create_session_card(
    title,
    text,
    anchor=None,
    parent=None,
    *,
    session=None,
    controls_title=None,
    area=None,
    command=None,
    command_line_open=None,
    jobs=None,
    confirm_stop=None,
    session_controller=None,
    initial_tab=None,
):
    """Instantiate the appropriate session card variant for ``session_controller``."""
    mode = "ssn"
    if session_controller is not None:
        try:
            mode = str(session_controller.layout_mode()).strip().lower()
        except Exception:
            mode = "ssn"
    card_cls = ManifoldSessionCard if mode in ("umap", "pacmap") else SSNSessionCard
    return card_cls(
        title,
        text,
        anchor=anchor,
        parent=parent,
        session=session,
        controls_title=controls_title,
        area=area,
        command=command,
        command_line_open=command_line_open,
        jobs=jobs,
        confirm_stop=confirm_stop,
        session_controller=session_controller,
        initial_tab=initial_tab,
    )


__all__ = [
    "CACHE_LOADED_PROFILE",
    "EDGE_FILTER_MODE_SCORE",
    "EDGE_FILTER_MODE_TOP_PERCENT",
    "InfoTab",
    "JobsTab",
    "ManifoldSessionCard",
    "PhysicsTab",
    "SSNSessionCard",
    "SessionTab",
    "TAB_JOBS",
    "ViewerSessionCardBase",
    "VisualTab",
    "create_session_card",
]
