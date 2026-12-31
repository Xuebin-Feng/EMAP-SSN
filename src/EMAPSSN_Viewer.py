# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys
import json
import math


def _configure_headless_platform(argv=None, environment=None):
    """Route VisPy to Qt's offscreen platform before Qt/OpenGL is imported."""
    argv = sys.argv if argv is None else argv
    environment = os.environ if environment is None else environment
    if "--headless" in argv or environment.get("SSN_VIEWER_HEADLESS", "").lower() in {"1", "true", "yes"}:
        environment["QT_QPA_PLATFORM"] = "offscreen"
        return True
    return False


_HEADLESS_LAUNCH = _configure_headless_platform()


def _configure_hidden_platform(environment=None, platform_name=None):
    """A hidden Viewer (SSN_VIEWER_WINDOW=hidden) keeps Qt's native platform, or falls back to offscreen.

    Before Qt/OpenGL is imported: see utilities.Viewer_Display.
    """
    from utilities.Viewer_Display import apply_hidden_environment
    return apply_hidden_environment(environment, platform_name)


_configure_hidden_platform()


def _parse_viewer_arguments(argv=None):
    """Parse command-line arguments for EMAPSSN_Viewer.py."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="EMAPSSN_Viewer.py",
        description="Interactive and headless 2D sequence similarity network viewer.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run viewer in headless mode without a visible desktop window.",
    )
    parser.add_argument(
        "--settings",
        dest="settings_file",
        help="Path to a JSON file containing viewer settings.",
    )
    parser.add_argument(
        "--settings-json",
        dest="settings_json",
        help="Direct JSON string containing viewer settings.",
    )
    parser.add_argument("--delete-settings", action="store_true", help="Consume an internally generated settings snapshot.")
    return parser.parse_args(argv)


# Resolve explicit launch settings before importing Qt or configuration consumers.
_startup_settings = None
_startup_args = None
if __name__ == "__main__":
    # macOS starts the window through a link named for it (desktop/Window_Python.py); what it starts runs the real python.
    from desktop.Window_Python import restore_real_python
    restore_real_python()
    # Before any output: an MCP client gives the Viewer a pipe (its monitor reads it) or a log file, and a
    # Config window gives it a hidden console. A headless Viewer, or --console, only gets UTF-8 streams
    # (utilities.Console_Capture); every other keeps what it prints for the Console window, and still
    # passes it on to a pipe or file that is read.
    from utilities.Console_Capture import start as start_console_capture
    start_console_capture("viewer", headless=_HEADLESS_LAUNCH)
    from utilities import Startup_Status
    Startup_Status.report(Startup_Status.CHECKING_SETTINGS, 0.1)
    from desktop.Viewer_State import read_viewer_settings, resolve_viewer_document
    _startup_args = _parse_viewer_arguments()
    print("Validating Viewer settings and inputs...", flush=True)
    _settings_path = _startup_args.settings_file or os.environ.get("SSN_VIEWER_SETTINGS_PATH")
    _document = json.loads(_startup_args.settings_json) if _startup_args.settings_json else None
    _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        _startup_settings = resolve_viewer_document(
            read_viewer_settings(settings_document=_document, settings_path=_settings_path,
                                 project_root=_project_root), _project_root
        )
    finally:
        # Consumed even when rejected, so a launch that fails here leaves no snapshot behind.
        if _startup_args.delete_settings and _settings_path:
            try:
                os.unlink(_settings_path)
            except FileNotFoundError:
                pass
    os.environ["SSN_VIEWER_EXPLICIT_SETTINGS"] = "1"
    os.environ.pop("SSN_VIEWER_SETTINGS_PATH", None)


def _configure_linux_vispy_platform(
    environment=None,
    platform_name=sys.platform,
):
    """Route VisPy through XWayland before Qt/OpenGL is imported.

    On affected Linux systems Qt's native Wayland plugin creates an OpenGL ES
    context while VisPy 0.16 compiles desktop GLSL 1.20 shaders.  XCB creates
    the compatible desktop OpenGL context.  Preserve non-window platforms
    such as ``offscreen`` for tests and headless use.
    """
    environment = os.environ if environment is None else environment
    if not str(platform_name).startswith('linux'):
        return False

    selected_platform = environment.get("QT_QPA_PLATFORM", "").lower()
    wayland_session = environment.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    native_wayland_selected = selected_platform.startswith("wayland")
    if native_wayland_selected or (wayland_session and not selected_platform):
        environment["QT_QPA_PLATFORM"] = "xcb"
        return True
    return False


# This must run before torch, VisPy, or PySide6 can initialize Qt/OpenGL.
_configure_linux_vispy_platform()

import unicodedata  # Pre-load to prevent Windows DLL search path conflicts with Qt/OpenGL
from utilities import Startup_Status
Startup_Status.report(Startup_Status.LOADING_PYTORCH, 0.25)
try:
    import torch  # Pre-load to prevent DLL initialization conflicts between PyTorch and PySide6/OpenGL
except Exception:
    pass
os.environ["QT_LOGGING_RULES"] = "qt.qpa.window=false"

# Ensure src/ (the directory containing all project modules) is on sys.path.
# This is needed when the script is launched as a subprocess (e.g. from EMAPSSN_Config.py).
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
import h5py
import numpy as np
import importlib
from collections import deque
import ctypes
import gc
import itertools
import queue
import time
from vispy import scene, app
from vispy.color import Color
from PySide6 import QtWidgets, QtCore, QtGui

import EMAPSSN_Config as cfg
if _startup_settings is not None:
    cfg.__dict__.update(_startup_settings)
import Command_Declarations
import Command_Engine
import Cache_Manifest as cache_manifest
import Metadata_Core
from Background_Job_Scheduler import BackgroundJobScheduler
from Command_Queue import CommandQueue
from utilities.Sequence_Utils import (
    load_sanitized_fasta,
)
from utilities.Localization import JoinedMessage, Message, display_text
from utilities.Platform_Keys import platform_key_text
from desktop.Desktop_App import (
    APP_USER_MODEL_IDS,
    APPLICATION_VERSION,
    CONFIG_THEME_SETTING,
    LANGUAGE_FONTS,
    UI_QSS_FONT_STACK,
    VIEWER_DESKTOP_FILE_NAME,
    VIEWER_DISPLAY_NAME,
    VISPY_FALLBACK_FACE,
    configure_linux_qt_desktop_identity,
    configure_qt_application_fonts,
    apply_saved_theme,
    apply_window_titlebar_theme,
    configured_appearance_mode,
    install_appearance_watcher,
    install_translations,
    installed_language,
    register_vispy_application_fonts,
    set_app_user_model_id,
    signal_launcher_ready,
    startup_language,
    translate,
    vispy_language_face,
    vispy_points_at_reference_dpi,
    vispy_points_for_logical_pixels,
)
from desktop.Studio_Theme import TOKENS, is_dark
from desktop.Viewer_Colors import (
    VIEWER_COLOR_SETTINGS,
    is_auto_color,
    is_valid_viewer_color,
    normalize_color_setting,
    resolve_viewer_color,
)
from desktop.Viewer_Zoom import SmoothWheelZoom
from desktop.Viewer_Widgets import (
    PERCENT_READOUT_SAMPLES,
    ConsoleButton,
    ControlsButton,
    CutoffModeButton,
    HiddenNodesOverlay,
    ThresholdDragReadout,
    ThresholdSpinBox,
    ZoomBox,
    apply_viewer_studio_theme,
    format_edge_percent,
    refresh_viewer_overlays_theme,
    score_readout_samples,
    score_scale_decimals,
)
from desktop.Viewer_State import (
    DESKTOP_VISUAL_PROFILE_DEFAULTS,
    DIRECTORY_PROFILE_DEFAULTS,
    INPUT_PROFILE_DEFAULTS,
    PHYSICS_PROFILE_DEFAULTS,
    PROFILE_ENUM_VALUES,
    PROFILE_RANGES,
    VISUAL_PROFILE_DEFAULTS,
    apply_provenance_overrides,
    build_maximum_spanning_forest,
    capture_cutoff_snapshot,
    count_scores_at_or_above,
    edge_opacity_follows_score,
    edge_settings_differ_from_session,
    extract_ssn_packing_params,
    fewer_edges_while_moving,
    filter_network_headers,
    format_cutoff_summary,
    knn_topology_layout,
    layout_method,
    low_resource_animations,
    low_resource_drawing,
    low_resource_webserver,
    migrate_low_resource_mode,
    percent_to_score_threshold,
    portable_session_path,
    prepare_network,
    read_cached_edges,
    resolve_selected_cache,
    score_threshold_to_percent,
    session_config_to_viewer_settings,
    slice_edges_at_cutoff,
    top_edge_percent,
)
from desktop.Viewer_Inspection import ViewerInspectionService
from desktop.Viewer_Threshold_Events import ThresholdAnnouncer
from desktop.Viewer_Window import HEADLESS, HIDDEN, NORMAL, ViewerWindow
from desktop.Viewer_Caret import CommandCaret
from desktop.Viewer_Edges import ViewerEdges
from desktop.Viewer_Motion import MotionDetail
from desktop.Viewer_Fps import FPS_GAP, FPS_HEIGHT, FpsOverlay
from desktop.Viewer_Dpi import canvas_dpi
from desktop.Viewer_Vsync import apply_window_swap_interval, vsync_enabled
from desktop.Viewer_History import HISTORY_BUTTON_SIZE, HistoryButtons, history_availability
from desktop.Viewer_Legend import LegendCard
from desktop.Viewer_Selection_Gesture import cancel_selection_gesture, gesture_is_open
from desktop.Viewer_Jobs import BADGE_GAP, BADGE_HEIGHT, JobsBadge, ViewerJobs, job_lines
from desktop.Viewer_Live_Sim import (
    LiveSimController,
    LiveSimOverlay,
    ManifoldRecomputeSession,
    RMSD_GAP,
    RMSD_HEIGHT,
    active_layout_mode,
    make_edge_layer_motion,
    sync_edge_layer_motion,
)
from desktop.Viewer_Repack import RepackController
from desktop.Viewer_Markers import (HoverMarkers, MarkerPicker, clamp_marker_sizes, read_point_size_limit,
                                  recolor_hovered_markers, symbol_codes_of, uniform_symbol,
                                  uniform_symbol_codes, update_marker_positions)
from web_ui.Browser_Page import open_browser_page


def _load_selected_fasta_records(fasta_path):
    """Load the same canonical FASTA records used by embedding generation."""
    headers, sequences, _ = load_sanitized_fasta(fasta_path)
    return list(zip(headers, sequences))


def _build_sequence_lookup(records):
    """Index canonical FASTA records by both full header and first token."""
    sequence_lookup = {}
    for header, sequence in records:
        sequence_lookup[header] = sequence
        header_parts = header.split()
        if header_parts:
            sequence_lookup[header_parts[0]] = sequence
    return sequence_lookup


def _wrap_console_text_for_display(text, max_width, measure_width):
    """Wrap one logical console line without removing or changing its text."""
    if not text or max_width <= 0 or measure_width(text) <= max_width:
        return text

    lines = []
    remaining = text
    while remaining:
        if measure_width(remaining) <= max_width:
            lines.append(remaining)
            break

        # Find the longest prefix that fits. Glyph advances are monotonic, so a
        # binary search avoids repeatedly measuring every possible substring.
        low, high = 1, len(remaining)
        while low < high:
            midpoint = (low + high + 1) // 2
            if measure_width(remaining[:midpoint]) <= max_width:
                low = midpoint
            else:
                high = midpoint - 1

        split_at = max(1, low)

        # Prefer a natural whitespace boundary, while retaining that whitespace
        # so removing the visual newlines reconstructs the exact logical text.
        whitespace_break = -1
        for index in range(split_at - 1, 0, -1):
            if remaining[index].isspace():
                whitespace_break = index + 1
                break
        if whitespace_break > 0:
            split_at = whitespace_break

        lines.append(remaining[:split_at])
        remaining = remaining[split_at:]

    return "\n".join(lines)


# The command line keeps at least this width beside the top-right row, in canvas px: in a window too narrow
# for that beside the frame rate's longest text, the frame rate shows the rate alone (FpsOverlay.show_rate_only).
COMMAND_LINE_MIN_WIDTH = 320
# The command line's box: a light tint of the theme colour, a touch see-through over the network.
COMMAND_BOX_OPACITY = 0.95
# VisPy draws each text from a texture of glyphs that the text keeps for itself, and builds a glyph the first
# time the text shows its character: 3-6 ms on the GUI thread each. The first command's status line and its
# result brought some fifty at once, a 0.25-0.35 s freeze before the Viewer answered. While the Viewer is idle
# after it starts, the printable ASCII glyphs of the console line and of the background-job status line are
# built a few at a time instead, each slice this long (plus the glyph under way) so that input is served
# between them.
GLYPH_WARMUP_CHARS = "".join(map(chr, range(0x20, 0x7F)))
# The glyphs a text's height is measured from (_vispy_text_glyph_height_pixels): accented capitals for the top,
# descenders for the bottom. The accented ones are not ASCII and take the longest to build, some 30 ms each, so
# they are built ahead too, in every language.
GLYPH_EXTENT_CHARS = 'ÅÉÑŐjgpqy'
GLYPH_WARMUP_DELAY_MS = 500
GLYPH_WARMUP_SLICE_S = 0.008
# Between a command being typed and what a click did, on the command line.
CLICK_STATUS_SEPARATOR = "  ·  "
# A press and its release this close together (px on the canvas) are a click: a right-click on
# empty space clears the selection, a Shift right-click on a selected node removes it, and a Shift
# left-click copies the node's header.
CLICK_DISTANCE_PIXELS = 5.0
# The turn of a wheel notch, in degrees: with the right button down on nodes, or with Ctrl held.
ROTATE_DEGREES_PER_NOTCH = 5.0
# Shift holds a Ctrl + right-drag turn to a multiple of this, in degrees.
ROTATE_SNAP_DEGREES = 15.0
# A Ctrl + right-drag turn holds still this close (px on the canvas) to the pivot, the press point.
ROTATE_DEAD_ZONE_PIXELS = 15.0
# A run of Ctrl + wheel notches is one turn, and one undo step, until this long (s) passes with no notch.
WHEEL_TURN_IDLE_SECONDS = 1.0
# Shift holds a move of nodes to the nearest multiple of this, in degrees: eight directions.
MOVE_SNAP_DEGREES = 45.0
# Between the last button of the slider row (the Console button, after the
# controls' info button) and the threshold's value, in px: wide enough that
# the button doesn't read as part of the number.
SLIDER_BUTTONS_GAP = 16
# The slider row along the canvas's bottom, in px: the info and Console
# buttons and the threshold slider from the left, the Zoom box at the right,
# level with it.
SLIDER_ROW_HEIGHT = 45
SLIDER_ROW_BOTTOM = 15
SLIDER_ROW_LEFT = 20
SLIDER_BOX_GAP = 20  # between the slider's end and the Zoom box
# The threshold slider gives up room to the buttons and the boxes, down to
# this width, in px; the window is kept wide enough that it never gets less.
SLIDER_MIN_WIDTH = 60
# The info card over the canvas stays this far (px) from its left, right and
# bottom edges, and starts this far down: clear of the command line and the
# background-job status text under it.
SESSION_CARD_MARGIN = 8
SESSION_CARD_TOP = 96
# With the legend card open too, the two cards keep this much (px) between them. The session card gives the
# legend the room at its right when it can stay at least SESSION_CARD_MIN_WIDTH wide (its two columns of
# controls and its path fields need about that to read); in a window too narrow for that the legend card
# gives up height instead and ends above the session card (_place_legend).
LEGEND_CARD_GAP = 6
SESSION_CARD_MIN_WIDTH = 480
# The window is kept at least this tall, in px: the command line and the
# background-job text take the top SESSION_CARD_TOP, the slider row and the
# Hidden Nodes line above it the bottom 85, and a strip of network is left
# between them.
WINDOW_MINIMUM_HEIGHT = 300


def _slider_row_centre(canvas_height):
    """The y, in canvas px, of the middle of the slider row."""
    return canvas_height - SLIDER_ROW_BOTTOM - SLIDER_ROW_HEIGHT / 2.0


def _vispy_text_width_pixels(text_visual, text):
    """Measure one rendered row in logical pixels using VisPy's own glyph metrics."""
    if not text or not hasattr(text_visual, '_font'):
        return 0.0

    font = text_visual._font
    n_pix = (text_visual.font_size / 72.0) * text_visual.transforms.dpi
    ratio = 1.0 / getattr(font, 'ratio', 4.0)
    width_val = 0.0
    previous = None
    for char in text:
        glyph = font[char]
        kerning = glyph['kerning'].get(previous, 0.0) * ratio
        width_val += glyph['advance'] * ratio + kerning
        previous = char
    return (width_val / 64.0) * n_pix


def _vispy_text_glyph_height_pixels(text_visual):
    """Return VisPy's glyph height in logical pixels: from the top of its tallest
    glyph to the bottom of its lowest descender, the height a text cursor spans."""
    n_pix = (text_visual.font_size / 72.0) * text_visual.transforms.dpi
    font = getattr(text_visual, '_font', None)
    if font is None:
        return n_pix

    try:
        ratio = 1.0 / font.ratio
        slop = font.slop
        ascender = 0.0
        descender = 0.0
        for char in GLYPH_EXTENT_CHARS:
            glyph = font[char]
            y0 = glyph['offset'][1] * ratio + slop
            y1 = y0 - glyph['size'][1]
            ascender = max(ascender, y0 - slop)
            descender = min(descender, y1 + slop)
        glyph_height = ascender - descender
        lowres_size = float(font._lowres_size)
        if glyph_height > 0.0 and lowres_size > 0.0:
            return (glyph_height / lowres_size) * n_pix
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
        pass

    return n_pix


def _vispy_text_line_height_pixels(text_visual):
    """Return VisPy's rendered multiline advance in logical pixels."""
    return _vispy_text_glyph_height_pixels(text_visual) * getattr(text_visual, '_line_height', 1.2)


def _vispy_text_cursor_span_pixels(text_visual):
    """Return (top, height) of a text cursor, in logical pixels from the top of a text's first line.

    The cursor is as tall as the glyphs reach (_vispy_text_glyph_height_pixels)
    and centred on the letters, from the top of a "d" to the lowest
    descender, rather than on the accent of an "Å" that sets the top of the line.
    """
    height = _vispy_text_glyph_height_pixels(text_visual)
    font = getattr(text_visual, '_font', None)
    try:
        ratio = 1.0 / font.ratio
        lowres_size = float(font._lowres_size)
        accent = max(font[char]['offset'][1] * ratio for char in GLYPH_EXTENT_CHARS)
        ascender = font['d']['offset'][1] * ratio
        n_pix = (text_visual.font_size / 72.0) * text_visual.transforms.dpi
        return max((accent - ascender) / lowres_size * n_pix, 0.0) / 2.0, height
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return 0.0, height


def _single_line(text):
    """Return text with each line break a space, as the console line is wrapped from."""
    return text.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')


def _apply_safe_rectangle_geometry(rectangle, center, width, height, radius):
    """Apply rounded-rectangle geometry without exposing invalid interim state."""
    width = max(float(width), 1.0)
    height = max(float(height), 1.0)
    radius = min(
        max(float(radius), 0.0),
        width / 2.0,
        height / 2.0,
    )

    # VisPy regenerates and validates vertices after every property assignment.
    # Resetting the radius first also repairs rectangles left in an invalid
    # partially-mutated state by an earlier failed width/height assignment.
    rectangle.radius = 0.0
    rectangle.width = width
    rectangle.height = height
    rectangle.center = (float(center[0]), float(center[1]))
    rectangle.radius = radius

    return width, height, radius


def _rotated_about(points, centre, degrees):
    """points (n x 2) turned by degrees about centre, counter-clockwise in the network's own axes."""
    angle = np.radians(degrees)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    relative = np.asarray(points, dtype=float) - centre
    return np.column_stack((relative[:, 0] * cos_a - relative[:, 1] * sin_a,
                            relative[:, 0] * sin_a + relative[:, 1] * cos_a)) + centre


def _snapped_offset(offset):
    """offset held to the nearest of the directions MOVE_SNAP_DEGREES apart, kept as far along it as it reaches.

    The part of the offset along that line, so that nodes slide on the line as the pointer goes
    along it; a pointer behind the start, which the line does not reach, gives no move.
    """
    if not offset[0] and not offset[1]:
        return np.zeros(2)
    step = np.radians(MOVE_SNAP_DEGREES)
    snapped = np.round(np.arctan2(offset[1], offset[0]) / step) * step
    direction = np.array([np.cos(snapped), np.sin(snapped)])
    return max(0.0, float(np.dot(offset, direction))) * direction


class _Turn:
    """Selected nodes being turned, by a Ctrl + right-drag or by Ctrl + wheel notches.

    The nodes turn about pivot, a place in the network (the point a drag was pressed at, or
    the cursor of a wheel turn's first notch), from `start`, their places when the turn
    began, so the turn adds up without drift and Esc has the places to put back. A drag also
    keeps the angle the pointer last had about the pivot (`last`, None until it first leaves
    the dead zone), the angle it has swept in all (`swept`, radians, over full turns too), and
    `shown`, the angle the status line gives.
    """

    __slots__ = ("indices", "start", "pivot", "degrees", "last", "swept", "shown")

    def __init__(self, indices, start, pivot):
        self.indices = indices
        self.start = start
        self.pivot = np.array(pivot, dtype=float)   # a copy: the pivot never moves with its source
        self.degrees = 0.0
        self.last = None
        self.swept = 0.0
        self.shown = None


def _build_adjacency_index(edges, node_count, edge_scores=None, edge_order=None):
    """Index an undirected edge list as a rank-sorted CSR ``(indptr, indices, ranks, sorted_scores)``.

    Neighbours of node ``i`` are ``indices[indptr[i]:indptr[i + 1]]``. When edge
    scores (or an ``EdgeOrder``) are provided, every row's entries are ordered
    by non-decreasing score rank ``ranks[indptr[i]:indptr[i + 1]]`` (descending
    edge score), so an active cutoff slices each selected node's prefix in
    O(log degree) via binary search with zero full-graph CSR rebuild.
    """
    node_count = max(int(node_count), 0)
    empty = (
        np.zeros(node_count + 1, dtype=np.int64),
        np.empty(0, dtype=np.int32),
        None,
        None,
    )
    if node_count == 0:
        return empty

    ranks_input = None
    sorted_scores = None
    if edge_order is not None and getattr(edge_order, 'scores', None) is not None:
        pairs = np.asarray(edge_order.edges, dtype=np.int64).reshape(-1, 2)
        sorted_scores = edge_order.scores
        if len(pairs) > 0:
            ranks_input = np.arange(len(pairs), dtype=np.int32)
    else:
        pairs = np.asarray(
            edges if edges is not None else (), dtype=np.int64
        ).reshape(-1, 2)
        if len(pairs) == 0:
            return empty
        if edge_scores is not None and len(edge_scores) == len(pairs):
            from desktop.Viewer_Edges import _descending_order
            order_idx, ordered_scores = _descending_order(edge_scores)
            n_valid = len(order_idx)
            if n_valid == len(pairs):
                pairs = pairs[order_idx]
                sorted_scores = ordered_scores
                ranks_input = np.arange(n_valid, dtype=np.int32)
            else:
                # Keep NaN-scored edges at rank == n_valid so display-only mode
                # still sees every loaded edge while any active threshold excludes them.
                valid_mask = np.zeros(len(pairs), dtype=bool)
                valid_mask[order_idx] = True
                invalid_idx = np.flatnonzero(~valid_mask)
                combined = np.concatenate((order_idx, invalid_idx))
                pairs = pairs[combined]
                sorted_scores = ordered_scores
                ranks_input = np.empty(len(pairs), dtype=np.int32)
                ranks_input[:n_valid] = np.arange(n_valid, dtype=np.int32)
                ranks_input[n_valid:] = n_valid

    if len(pairs) == 0:
        return empty

    in_range = (
        (pairs[:, 0] >= 0)
        & (pairs[:, 0] < node_count)
        & (pairs[:, 1] >= 0)
        & (pairs[:, 1] < node_count)
    )
    if not in_range.all():
        pairs = pairs[in_range]
        if ranks_input is not None:
            ranks_input = ranks_input[in_range]
    if len(pairs) == 0:
        return (
            np.zeros(node_count + 1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32) if ranks_input is not None else None,
            sorted_scores,
        )

    m = len(pairs)
    rows = np.empty(2 * m, dtype=np.int32)
    cols = np.empty(2 * m, dtype=np.int32)
    rows[0::2] = pairs[:, 0]
    rows[1::2] = pairs[:, 1]
    cols[0::2] = pairs[:, 1]
    cols[1::2] = pairs[:, 0]

    order = np.argsort(rows, kind='stable')
    indices = np.ascontiguousarray(cols[order], dtype=np.int32)
    if ranks_input is not None:
        half_ranks = np.empty(2 * m, dtype=np.int32)
        half_ranks[0::2] = ranks_input
        half_ranks[1::2] = ranks_input
        sorted_ranks = np.ascontiguousarray(half_ranks[order], dtype=np.int32)
    else:
        sorted_ranks = None

    indptr = np.zeros(node_count + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(rows, minlength=node_count))
    return indptr, indices, sorted_ranks, sorted_scores


class _SelectionNeighbours:
    """The nodes adjacent to a selection, kept up to date as it changes.

    Each node counts how many selected nodes it touches, so a change costs
    the summed degree of the nodes added and removed, not of the whole
    selection: a box selection growing over dense clusters pays per move
    for what that move adds. When an active edge-rank limit is supplied on a
    rank-sorted CSR, each selected node's active prefix is sliced in O(log d)
    via binary search without rebuilding the CSR. The counts are exact integers
    and never drift.
    """

    def __init__(self, indptr, indices, node_count, ranks=None):
        self.indptr = indptr
        self.indices = indices
        self.ranks = ranks
        self.degree = np.diff(indptr)
        self.selected = np.zeros(node_count, dtype=bool)
        self.touches = np.zeros(node_count, dtype=np.int64)
        self.neighbours = np.empty(0, dtype=np.int32)
        self.active_limit = None

    def _prefix_counts(self, nodes, starts):
        """Return active-neighbour slice length for each node in ``nodes``."""
        ends = self.indptr[nodes + 1]
        limit = self.active_limit
        ranks = self.ranks
        if limit is None or ranks is None:
            return ends - starts
        limit_i = int(limit)
        if limit_i <= 0:
            return np.zeros(len(nodes), dtype=np.int64)
        counts = np.empty(len(nodes), dtype=np.int64)
        for idx in range(len(nodes)):
            s = int(starts[idx])
            e = int(ends[idx])
            if s == e or ranks[s] >= limit_i:
                counts[idx] = 0
            elif ranks[e - 1] < limit_i:
                counts[idx] = e - s
            else:
                counts[idx] = int(np.searchsorted(ranks[s:e], limit_i, side='left'))
        return counts

    def _count(self, nodes, step):
        """Add ``step`` to the count of every active neighbour of ``nodes``."""
        if len(nodes) == 0:
            return
        starts = self.indptr[nodes]
        counts = self._prefix_counts(nodes, starts)
        total = int(counts.sum())
        if total == 0:
            return
        # Expand every node's CSR slice into one flat gather: entry j of
        # group g reads indices[starts[g] + (j - group_start[g])].
        group_starts = np.cumsum(counts) - counts
        gather = np.arange(total, dtype=np.int64) + np.repeat(
            starts - group_starts, counts
        )
        reached = np.bincount(self.indices[gather], minlength=len(self.touches))
        if step > 0:
            self.touches += reached
        else:
            self.touches -= reached

    def neighbours_of(self, nodes, active_edge_limit=None):
        """Return the active neighbours of ``nodes`` (unique, in range), ascending,
        leaving out ``nodes`` themselves."""
        limit = None if (active_edge_limit is None or self.ranks is None) else int(active_edge_limit)
        selected = np.zeros(len(self.selected), dtype=bool)
        selected[nodes] = True
        if limit != self.active_limit:
            self.active_limit = limit
            self.touches[:] = 0
            self._count(nodes, 1)
            self.selected = selected
            self.neighbours = np.flatnonzero(
                (self.touches > 0) & ~selected
            ).astype(np.int32, copy=False)
            return self.neighbours.copy()

        added = np.flatnonzero(selected & ~self.selected)
        removed = np.flatnonzero(self.selected & ~selected)
        if len(added) or len(removed):
            changed = int(self.degree[added].sum()) + int(self.degree[removed].sum())
            if changed >= int(self.degree[nodes].sum()):
                # A new selection: counting it afresh costs no more.
                self.touches[:] = 0
                self._count(nodes, 1)
            else:
                self._count(added, 1)
                self._count(removed, -1)
            self.selected = selected
            self.neighbours = np.flatnonzero(
                (self.touches > 0) & ~selected
            ).astype(np.int32, copy=False)
        return self.neighbours.copy()


def _web_table_cell(value):
    """One metadata value as the web table receives it."""
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return ""
    if isinstance(value, (float, np.floating)) and np.isinf(value):
        # json.dumps writes Infinity, which the browser's JSON.parse rejects;
        # a number cell takes "inf" back.
        return "inf" if value > 0 else "-inf"
    return value.item() if hasattr(value, "item") else value


def _web_table_column(values, row_count):
    """The first ``row_count`` values of a metadata column as web table cells.

    The result equals ``[_web_table_cell(values[i]) for i in
    range(row_count)]``. A numpy column is converted in one pass instead of
    one Python call per cell, which is what makes a 500,000-node table cost
    less than a second.
    """
    if (
        type(values) is np.ndarray
        and values.ndim == 1
        and len(values) >= row_count
    ):
        kind = values.dtype.kind
        column = values[:row_count]
        if kind == "O":
            # Python objects are converted one by one, as a single value is.
            return [
                value if type(value) is str else _web_table_cell(value)
                for value in column.tolist()
            ]
        # tolist() applies item() to every element, as _web_table_cell does.
        cells = column.tolist()
        if kind == "f":
            for row in np.flatnonzero(np.isnan(column)).tolist():
                cells[row] = ""
            for row in np.flatnonzero(np.isinf(column)).tolist():
                cells[row] = "inf" if column[row] > 0 else "-inf"
        return cells
    # A list, a masked array or a column too short for the nodes keeps the
    # per-cell path, and with it the error a missing cell raises.
    return [_web_table_cell(values[row]) for row in range(row_count)]


def _web_clients_connected(viewer):
    """Whether any browser page is listening for the Viewer's events."""
    server = getattr(viewer, "web_server", None)
    if not server:
        return False
    with server.queues_lock:
        return bool(server.event_queues)


# =========================================================================
# MANUAL CUSTOM ATTRIBUTES INITIALIZATION SECTION
# Users can add custom attributes to be initialized on the viewer at startup
# and registered for layout cache saving/loading.
# Format: "attribute_name": default_value (e.g. "my_scores": None)
# =========================================================================
CUSTOM_ATTRIBUTES_INIT = {
    # Add your custom attributes here:
    # The commands whose Console buttons come back when a session loads. The name is from the days
    # these were sidebar buttons: session files hold it.
    "sidebar_buttons_to_persist": [],
    # What the node colors mean (desktop/Node_Colors.py): registered here so that every undo step holds them,
    # even before a command has painted, and `save` writes them once they exist.
    "color_key_layers": None,
    "color_key_owner": None,
    "color_key_category": None,
    "color_key_rgba": None,
    "color_key_values": None,
}

# Cacheable attributes that undo and redo leave alone. The list of buttons
# to register at startup follows what the user has opened, not the
# network's history: restoring an older list would drop a button that a later
# `save` or `meta` call added. `save` still writes it into the cache.
UNDO_EXCLUDED_ATTRIBUTES = frozenset({"sidebar_buttons_to_persist"})


def _quoted_for_log(value, limit=60):
    """repr(value), cut to ``limit`` characters: a cache is a file people share, and what it holds is not trusted."""
    text = repr(value)
    return text if len(text) <= limit else text[:limit - 3] + '...'


# --- Undo history snapshots -------------------------------------------------
# A full-state history entry holds read-only copies of the viewer's arrays.
# Nothing ever changes an array held in an entry, so an entry may hold the very
# array an earlier entry holds when its contents are unchanged: a command that
# recolours nodes then costs one new colour array, not a copy of every array.

def _object_array_pointers(array):
    """The element pointers of a C-contiguous object array, as unsigned ints."""
    pointers = (ctypes.c_void_p * array.size).from_address(array.ctypes.data)
    return np.frombuffer(pointers, dtype=np.uintp)


def _holds_same_bits(array, snapshot):
    """Whether ``snapshot``, an array made by ``_history_copy``, holds exactly
    what ``array`` holds: the same type, shape, dtype and bytes.

    Bytes are compared, so a float array whose NaNs sit where the snapshot's
    do is unchanged, and 0.0 is not -0.0. An object array is unchanged when it
    points at the very objects the snapshot points at; equal but distinct
    objects count as a change. The snapshot keeps its objects alive, so an
    address it holds cannot belong to another object meanwhile.
    """
    if (
        type(snapshot) is not np.ndarray
        # A history copy is read-only and owns its memory: no other array
        # can change it.
        or snapshot.flags.writeable
        or snapshot.base is not None
        or snapshot.shape != array.shape
        or snapshot.dtype != array.dtype
        or not array.flags.c_contiguous
        or not snapshot.flags.c_contiguous
    ):
        return False
    if array.size == 0:
        return True
    if array.dtype.hasobject:
        if array.dtype != object:
            return False
        return np.array_equal(
            _object_array_pointers(array), _object_array_pointers(snapshot)
        )
    unit = np.uint64 if array.nbytes % 8 == 0 else np.uint8
    return np.array_equal(
        array.reshape(-1).view(np.uint8).view(unit),
        snapshot.reshape(-1).view(np.uint8).view(unit),
    )


def _history_copy(value, previous=None):
    """A history entry's copy of ``value``.

    A numpy array becomes a read-only copy, or ``previous`` itself when that is
    the earlier entry's copy and ``value`` has not changed since. Anything else
    is copied with its own ``copy()``, as before.
    """
    if type(value) is not np.ndarray:
        return value.copy()
    if previous is not None and _holds_same_bits(value, previous):
        return previous
    snapshot = value.copy()
    snapshot.flags.writeable = False
    return snapshot


class _GroupLabelsSnapshot:
    """The undo history's form of ``MainViewer.group_labels``, the list of one
    set of group names per node: for each distinct name, the sorted indices of
    the nodes whose set holds it.

    ``keys`` pairs each name with its type, so names that compare equal across
    types, such as 1 and 1.0, stay apart. Like the history's arrays, a
    snapshot is never changed after it is made, and later entries share it or
    its arrays while the groups are unchanged.
    """

    __slots__ = ("length", "keys", "members")

    def __init__(self, length, keys, members):
        self.length = length
        self.keys = keys
        self.members = members

    @classmethod
    def capture(cls, group_labels, previous=None):
        """Snapshot ``group_labels``; reuse ``previous`` where nothing changed.

        Only a list of plain sets is encoded. Anything else is copied as the
        history always copied it, one ``copy()`` per element.
        """
        if type(group_labels) is not list or set(map(type, group_labels)) - {set}:
            return [g.copy() for g in group_labels]
        buckets = {}
        for index in itertools.compress(range(len(group_labels)), group_labels):
            for name in group_labels[index]:
                key = (type(name), name)
                try:
                    buckets[key].append(index)
                except KeyError:
                    buckets[key] = [index]

        earlier = {}
        if isinstance(previous, cls):
            earlier = dict(zip(previous.keys, previous.members))
        index_type = np.int32 if len(group_labels) <= np.iinfo(np.int32).max else np.int64
        members = []
        for key, indices in buckets.items():
            array = np.fromiter(indices, dtype=index_type, count=len(indices))
            kept = earlier.get(key)
            if kept is not None and _holds_same_bits(array, kept):
                array = kept
            else:
                array.flags.writeable = False
            members.append(array)
        keys, members = tuple(buckets), tuple(members)

        if (
            isinstance(previous, cls)
            and previous.length == len(group_labels)
            and previous.keys == keys
            and all(a is b for a, b in zip(members, previous.members))
        ):
            return previous
        return cls(len(group_labels), keys, members)

    def to_list(self):
        """A new list of new sets equal to the captured ``group_labels``."""
        # One new set per node: on a large network the cyclic collector,
        # which these allocations keep triggering, would take most of the
        # time. Sets of names hold no cycles, so it waits until they exist.
        collecting = gc.isenabled()
        gc.disable()
        try:
            labels = [set() for _ in range(self.length)]
            for (_, name), indices in zip(self.keys, self.members):
                for index in indices.tolist():
                    labels[index].add(name)
        finally:
            if collecting:
                gc.enable()
        return labels


def _viewer_live_sim_running(viewer):
    """Whether ``viewer`` has an active real-time SSN physics simulation (safe on stand-in viewers)."""
    sim = getattr(viewer, 'live_sim', None)
    return bool(sim is not None and getattr(sim, 'running', False))


def _stop_viewer_live_sim(viewer):
    """Stop any active real-time SSN simulation on ``viewer`` (safe on stand-in viewers)."""
    sim = getattr(viewer, 'live_sim', None)
    if sim is not None and getattr(sim, 'running', False):
        sim.stop()
        return True
    return False


def _pause_viewer_live_sim(viewer):
    """Pause any active real-time SSN simulation on ``viewer`` (safe on stand-in viewers)."""
    sim = getattr(viewer, 'live_sim', None)
    if sim is not None and getattr(sim, 'running', False):
        return bool(sim.pause())
    return False


def _resume_viewer_live_sim(viewer):
    """Resume a paused real-time SSN simulation on ``viewer`` (safe on stand-in viewers)."""
    sim = getattr(viewer, 'live_sim', None)
    if sim is not None and getattr(sim, 'paused', False):
        return bool(sim.resume())
    return False


def _finalize_viewer_repack(viewer, *, snap_camera=True):
    """Cancel pending repack computation or snap an in-flight repack animation cleanly."""
    repack = getattr(viewer, 'repack_controller', None)
    if repack is not None and getattr(repack, 'busy', False):
        return bool(repack.cancel_or_finalize(snap_camera=snap_camera))
    return False


def _resolve_for_viewer(viewer, key, raw_value=None, *, dark=None):
    """Resolve Viewer color setting ``key`` for ``viewer`` (or a test stub without ``_viewer_color``)."""
    helper = getattr(viewer, "_viewer_color", None)
    if callable(helper):
        return helper(key, raw_value, dark=dark)
    return resolve_viewer_color(key, raw_value, cfg_module=cfg, dark=dark)


# Fix High-DPI scaling
class HUDDisplay:
    def __init__(self, viewer, name, pos_fn, anchor_x='right', anchor_y='bottom'):
        self.viewer = viewer
        self.name = name
        self.pos_fn = pos_fn  # lambda size: (x, y)
        self.anchor_x = anchor_x
        self.anchor_y = anchor_y
        self.text_visual = None
        self.visible = False

    def show(self, text):
        w, h = self.viewer.canvas.size
        pos = self.pos_fn((w, h))
        text_color = _resolve_for_viewer(self.viewer, "TEXT_COLOR")

        if self.text_visual is None:
            self.text_visual = scene.visuals.Text(
                text=text,
                bold=True,
                face=self.viewer.vispy_ui_face,
                font_size=self.viewer._hud_font_size_points(),
                color=text_color,
                pos=pos,
                anchor_x=self.anchor_x,
                anchor_y=self.anchor_y,
                parent=self.viewer.canvas.scene
            )
        else:
            self.text_visual.text = text
            self.text_visual.pos = pos
            self.text_visual.color = text_color
            self.text_visual.visible = True
        self.visible = True

    def hide(self):
        if self.text_visual is not None:
            self.text_visual.visible = False
            self.text_visual.text = ""
        self.visible = False

    def update_position(self):
        if self.text_visual is not None and self.visible:
            w, h = self.viewer.canvas.size
            self.text_visual.pos = self.pos_fn((w, h))

    def on_node_clicked(self, node_idx):
        """Override in subclasses to handle left-click updates."""
        pass

    def on_right_click(self):
        """Handle right-click event. Hides by default, override if custom behavior is needed."""
        self.hide()


class MainViewer:
    def __init__(self, *, headless=None, settings=None):
        if settings is not None:
            from desktop.Viewer_State import resolve_viewer_document
            cfg.__dict__.update(resolve_viewer_document(settings, cfg.PROJECT_ROOT))
        self.headless = bool(
            headless or (_startup_args and _startup_args.headless)
            or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
            or os.environ.get("SSN_VIEWER_HEADLESS", "").lower() in {"1", "true", "yes"}
        )
        # normal, hidden (native platform, window kept off screen) or headless (offscreen platform);
        # see desktop.Viewer_Window. A hidden request that found no display runs headless.
        self.requested_window_mode = HIDDEN if os.environ.get("SSN_VIEWER_WINDOW") == "hidden" else (
            HEADLESS if self.headless else NORMAL)
        self.window_mode = HEADLESS if self.headless else self.requested_window_mode
        self.window_fallback_reason = (
            os.environ.get("SSN_VIEWER_WINDOW_FALLBACK") or None) if self.window_mode != self.requested_window_mode else None

        if self.window_mode == HIDDEN:
            # Before the network is loaded: a host whose native platform has no OpenGL stops here.
            self._check_native_opengl()

        # --- 1. Viewer State ---
        self.console_mode = False
        from web_ui.Plugin_Manager import WebPluginRegistry
        self.web_plugin_registry = WebPluginRegistry(self)
        self.web_action_handlers = self.web_plugin_registry.actions
        self.vispy_ui_face = VISPY_FALLBACK_FACE
        self.vispy_monospace_face = VISPY_FALLBACK_FACE
        self._display_window_handle = None
        self._active_screen = None
        self._active_screen_signal_bindings = []
        self._display_refresh_pending = False
        self._last_display_signature = None
        
        # =========================================================================
        # HUD & CONSOLE LAYOUT CONFIGURATION SECTION
        # Users can adjust the positions, sizes, and padding of the text and 
        # background elements below. Adjust these coordinates if elements do not
        # align correctly on your screen or High-DPI display.
        # Note: All coordinates are defined in logical pixels and are automatically
        # scaled by the canvas pixel scale (DPI factor) at runtime.
        # =========================================================================
        self.hud_layout = {
            # 1. Command Line Text (" Cmd: <input> "). The mouse and keyboard
            #    controls open from the info button by the threshold slider.
            "console_text_x": 30.0,      # Horizontal coordinate from left edge
            "console_text_y": 20.0,      # Top of the text; its box's top then lines up with the top-right row
            "console_text_anchor_x": "left",
            "console_text_anchor_y": "bottom",
            "font_size_px": 16.0,        # Logical-pixel size shared by all HUD text

            # 2. Command Line Background Box
            "console_bg_height": 40.0,   # Vertical height of the background box
            "console_bg_min_width": 250.0, # Minimum width of the background box when empty/short
            "console_bg_left_offset": 20.0, # Fixed horizontal left position of the box
            "console_bg_y_offset": 20.0, # Positive values move only the box downward
            "console_bg_radius": 10.0,    # Radius for the rounded corners (0.0 for sharp corners)
            "console_bg_padding_x": 20.0, # Fixed logical padding added to the end of the command box
            # 3. Background-job status text below the command box
            "background_job_status_gap": 8.0,
            "background_job_status_right_padding": 20.0,

            # 4. Bottom-right status stack, above the Zoom box (level with
            #    the threshold slider), from bottom to top: Hidden Nodes, then
            #    the selected metadata property. The box's row and the two lines
            #    are evenly spaced, middle to middle, so each position is the
            #    middle of its line. ("center" because VisPy's "top" and
            #    "bottom" are flipped on this canvas, whose y grows downward.)
            "status_x_offset": 10.0,       # Distance from the right edge of the window, the box's too
            "status_line_spacing": 36.0,   # Middle to middle; leaves 8 px between Hidden Nodes and the Zoom box
            "status_anchor_x": "right",
            "status_anchor_y": "center"
        }
        
        self.input_buffer = ""
        self.cursor_pos = 0       # Tracks cursor position
        
        # ---> Persistent Command History (Per Layout) <---
        self.command_history = []
        try:
            cache_path = resolve_selected_cache(cfg)
            cache_dir = os.path.dirname(cache_path)
            self.history_file = os.path.join(cache_dir, "cli_history.txt")
            
            # Migration check: if old history exists in Cache_Files/History/folder_name.txt, copy to new location
            folder_name = os.path.basename(cache_dir)
            old_history_file = os.path.join("Cache_Files", "History", f"{folder_name}.txt")
            if not os.path.exists(self.history_file) and os.path.exists(old_history_file):
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    import shutil
                    shutil.copy2(old_history_file, self.history_file)
                except Exception as e:
                    print(f"Warning: Could not migrate old CLI history: {e}")
            
            if os.path.exists(self.history_file):
                with open(self.history_file, "r", encoding="utf-8") as f:
                    self.command_history = [line.strip() for line in f if line.strip()]
        except Exception as e:
            print(f"Warning: Could not bind specific history file ({e}). Defaulting format.")
            saved_layout_dir = getattr(cfg, 'SAVED_LAYOUT_DIR', os.path.join("Cache_Files", "Saved_Layouts"))
            self.history_file = os.path.join(saved_layout_dir, "cli_history.txt")

        self.history_index = len(self.command_history)
        
        self.cluster_labels = None
        # Callables with no arguments, called each time the nodes are drawn again (update_nodes): a page that
        # follows the nodes' colours or visibility adds its own.
        self.node_update_listeners = []
        self.label_visuals = []
        

        self.full_headers = [] # Original headers (for caching/integrity)

        
        self.last_cluster_params = None
        self.last_cluster_cutoff = None
        self.slider_cutoff_active = False
        self._saved_slider_state = None
        
        # Alignment Data 
        self.active_reference = cfg.ALIGNMENT_REFERENCE
        try:
            self.alignment_offset = int(getattr(cfg, 'ALIGNMENT_OFFSET', 0))
        except (TypeError, ValueError):
            self.alignment_offset = 0
        self.alignment = None
        self.col_to_label = None  
        self.label_to_col = None  
        # Embedding Data (optional): the manifest only; rows are read on demand.
        self.embedding = None
        
        # ---> NEW: Selection & Drag State <---
        self.selected_indices = []
        # Counts the selections made by hand (clicks, boxes): a command waiting
        # in the command queue uses the selection it was given, and its own
        # selection replaces only one older than it (Command_Queue.Job).
        self.selection_epoch = 0
        self.is_box_selecting = False
        self._box_selection_unsent = False
        self._last_box_selection = None
        self.is_multi_dragging = False
        self.drag_start_mouse = None
        self.drag_start_screen = None
        self.drag_start_nodes_pos = None
        # What Esc puts back for a drag in progress (_cancel_drag), and the right-button drag it
        # cancelled, whose moves and release then do nothing.
        self._node_drag_press = None
        self._box_press = None
        self._press_history = None
        self._press_unmoved = False  # the press's snapshot is no step yet: the history buttons leave it out
        self._drag_translation = np.zeros(2)
        self._drag_cancelled = False
        # A right press that is a click until the pointer leaves CLICK_DISTANCE_PIXELS (Shift on a
        # selected node, or Ctrl): the nodes stay where they are meanwhile, and the node a Shift
        # click removes from the selection, if the button is let go as a click.
        self._drag_in_click = False
        self._remove_on_click = None
        # The turn a Ctrl + right-drag makes, and the one a run of Ctrl + wheel notches makes.
        self._drag_turn = None
        self._wheel_turn = None
        # A Shift left press on a node, copied when the button is let go (_copy_on_release): its
        # header once the double-click interval has passed (_header_copy_node waits for that), or
        # its sequence when the press was the second click of a double click.
        self._pending_copy = None
        self._header_copy_node = None
        self.position_history = []  # Tracks states for Undo
        self.hud_displays = {}

        # --- 2. Data Loading & Simulation ---
        self.load_and_simulate()
        self.original_pos = self.pos.copy()  # <--- NEW: Backup original layout
        self.load_global_alignment()
        self.load_embedding()
        
        # --- 3. Setup Window & Canvas ---
        print(f"Building network display: {self.n_nodes} nodes, {len(self.edges)} edges.")
        Startup_Status.report(Startup_Status.BUILDING_NETWORK, 0.6,
                              nodes=f"{self.n_nodes:,}", edges=f"{len(self.edges):,}")
        self.canvas = scene.SceneCanvas(
            keys=None,
            show=False,
            title=f"{VIEWER_DISPLAY_NAME} (Live)",
            bgcolor=self._viewer_color("BACKGROUND_COLOR"),
            # The canvas's own format; the window's swap interval, which paces the screen, is set
            # in _build_main_window (desktop.Viewer_Vsync; SSN_VIEWER_VSYNC=0 turns it off).
            vsync=vsync_enabled(),
            # The edges' overdraw limit counts in the stencil buffer
            # (desktop.Viewer_Edges.EdgeStencilLimit, which checks what it got).
            config=dict(stencil_size=8),
            # VisPy's own screen measurement divides by the screen's size in mm and
            # fails on a display that reports none (desktop.Viewer_Dpi).
            dpi=canvas_dpi(),
        )
        # Keep the complete traceback available if a future VisPy draw
        # callback fails; the default logarithmic reminders hide the cause
        # after the first occurrence.
        self.canvas.events.draw.print_callback_errors = 'first'
        qapp = QtWidgets.QApplication.instance()
        if qapp:
            try:
                qt_font_status = configure_qt_application_fonts(qapp)
                # The canvas was made before the bundled font became the
                # application's; give it that font now, so overlays and
                # sliders built on it inherit it rather than the system font.
                self.canvas.native.setFont(qapp.font())
                vispy_font_status = register_vispy_application_fonts(
                    qt_font_status
                )
                self.vispy_ui_face = vispy_font_status.ui_face
                self.vispy_monospace_face = vispy_font_status.monospace_face
            except Exception as e:
                print(f"Warning: Could not configure bundled application fonts: {e}")
            try:
                install_translations(qapp, startup_language())
            except Exception as e:
                print(f"Warning: Could not load translations, so text stays English: {e}")
            # VisPy draws a text in one face, so a language the core faces
            # lack, such as Chinese, draws all its text in a face of its own.
            language_face = vispy_language_face(installed_language())
            if language_face is not None:
                self.vispy_ui_face = self.vispy_monospace_face = language_face
        self.canvas.events.key_press.connect(self.on_key_press)
        self.canvas.events.key_release.connect(self.on_key_release)
        # Last: VisPy runs the most recently connected callback first, and the canvas's own
        # resize handling, which sizes the view and so the camera's real rectangle, must
        # come before on_resize reads the zoom from it.
        self.canvas.events.resize.connect(self.on_resize, position='last')
        self.canvas.events.mouse_press.connect(self.on_mouse_press)
        self.canvas.events.mouse_release.connect(self.on_mouse_release)
        # Qt sends the second press of a double click as this event, in place of a press.
        self.canvas.events.mouse_double_click.connect(self.on_mouse_double_click)

        # --- NEW: Hook mouse wheel and move for dynamic tooltips and HUD ---
        self.canvas.events.mouse_wheel.connect(self.on_mouse_wheel)
        self.canvas.events.mouse_move.connect(self.on_mouse_move)
        
        self.selected_node_idx = None
        # Rename the timer so it handles all dynamic HUD elements
        self._hud_timer = app.Timer(0.001, connect=self._update_hud_elements, iterations=1)
        
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = 'panzoom' 
        self.view.camera.aspect = 1
        
        # --- Disable default Vispy Backspace reset ---
        # Save the original bound method
        self._original_camera_key_event = self.view.camera.viewbox_key_event
        
        # Create a custom wrapper that filters out Backspace
        def safe_camera_key_event(event):
            if event.key == 'Backspace':
                return  # Block the event from reaching the camera
            self._original_camera_key_event(event)
            
        # Replace the camera's handler with our custom wrapper
        self.view.camera.viewbox_key_event = safe_camera_key_event

        # The camera's own mouse handling, less the right button and with a
        # smooth wheel (_camera_mouse_event); zooms keep to the width limits.
        self._original_camera_mouse_event = self.view.camera.viewbox_mouse_event
        self.view.camera.viewbox_mouse_event = self._camera_mouse_event
        self._limit_camera_zoom()
        self._wheel_zoom = SmoothWheelZoom(self.view.camera, self.view.camera.zoom, self._after_wheel_zoom_step)

        # --- 4. Draw Initial State ---
        self.draw_network()
        self.create_hud()
        # The background jobs (files, folds) run in lanes of their own, numbered by the scheduler.
        self.background_job_scheduler = BackgroundJobScheduler(self)
        # Commands that read or change the network run here, one at a time, in the order given. They are not
        # background jobs: they have no number, and the badge and the card do not list them.
        self.command_queue = CommandQueue(self)
        # The badge and the Session card's Background jobs list follow the scheduler's lanes.
        self.background_job_scheduler.changed.connect(self._on_background_jobs_changed)
        if hasattr(self.canvas.events, "close"):
            self.canvas.events.close.connect(
                lambda _event: self.cancel_manifold_recompute()
            )
            self.canvas.events.close.connect(
                lambda _event: self.command_queue.shutdown()
            )
            self.canvas.events.close.connect(
                lambda _event: self.background_job_scheduler.shutdown()
            )
            self.canvas.events.close.connect(
                lambda _event: self.shutdown_web_server()
            )
        if qapp:
            qapp.aboutToQuit.connect(self.cancel_manifold_recompute)
            qapp.aboutToQuit.connect(self.command_queue.shutdown)
            qapp.aboutToQuit.connect(self.background_job_scheduler.shutdown)
            qapp.aboutToQuit.connect(self.shutdown_web_server)
        
        # Open on every node with a margin, so none touches the window's edge
        # (desktop.Viewer_Zoom.opening_view); the widest zoom always leaves this view.
        from desktop.Viewer_Zoom import fit_zoom
        fit_zoom(self)
        
        # --- 5. Setup Similarity / E-value Slider Bar ---
        self.is_evalue = getattr(cfg, 'INPUT_IS_EVALUE', False)
        
        min_val = getattr(cfg, 'SIMILARITY_THRESHOLD', None)
        if min_val is None or min_val == "None":
            if hasattr(self, 'edge_scores') and len(self.edge_scores) > 0:
                min_val = float(np.min(self.edge_scores))
            else:
                min_val = 0.0
        self.min_threshold = float(min_val)
        
        if hasattr(self, 'edge_scores') and len(self.edge_scores) > 0:
            self.max_threshold = float(np.max(self.edge_scores))
        else:
            self.max_threshold = self.min_threshold + 1.0
            
        if self.min_threshold >= self.max_threshold:
            self.max_threshold = self.min_threshold + 1.0

        self.current_slider_threshold = self.min_threshold
        # The initial line visual is created from the complete topology. Apply
        # the restored visibility mask and active threshold before the window
        # is shown so cached hidden nodes cannot leave stale edges on screen.
        self.update_edges()

        # The shared window theme, on the QApplication managed by Vispy, in
        # Config's theme colour and the high contrast mode as they are now; the
        # web server gives both to the Viewer's pages.
        if qapp:
            try:
                apply_saved_theme(qapp, CONFIG_THEME_SETTING)
                # The network and the HUD were drawn before the theme colour was known.
                self._color_command_box()
                self._color_selection_box()
                self._color_hidden_count()
                self._sync_viewer_theme_visuals(dark=is_dark())
            except Exception as e:
                print(f"Warning: Could not apply the window theme: {e}")
            
            # Set Application-wide Icon (covers Vispy and all spawned windows/dialogs)
            icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "logos", "viewer_logo.ico")
            if not os.path.exists(icon_path):
                icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "logos", "viewer_logo.png")
            if os.path.exists(icon_path):
                qapp.setWindowIcon(QtGui.QIcon(icon_path))

        self._build_slider_overlay()
        
        # --- 6. Set up MainWindow & WebServer ---
        self._build_main_window()
        self._build_history_buttons()
        self._build_fps_overlay()
        self._build_jobs_badge()
        self._build_live_sim()
        self._build_repack()
        self._build_legend()
        self._build_command_caret()

        # Initialize thread-safe QtCommunicator for server commands
        from web_ui import Web_Server
        self.communicator = Web_Server.QtCommunicator(self)
        self.viewer_inspection = ViewerInspectionService(self, cfg)
        
        # Discover bundled web plugins before the server begins accepting requests.
        self.web_server = None
        self.web_server_url = None
        self.web_plugin_manager = None
        try:
            from web_ui.Plugin_Manager import WebPluginManager
            self.web_plugin_manager = WebPluginManager(self)
            self.web_plugin_manager.discover_and_register()
        except Exception as error:
            print(f"Web plugin discovery failed: {error}")

        # A hidden Viewer's window is opened (off screen) before the session is published, so
        # a platform that cannot give it an OpenGL context fails before a client can connect.
        if self.window_mode == HIDDEN:
            self._open_hidden_window()

        # Initialize background WebServer
        self.start_web_server()
        
        self._register_persisted_console_buttons()
        
        if self.window_mode == NORMAL:
            Startup_Status.report(Startup_Status.OPENING_WINDOW, 0.9)
            self.window_control.open()
            apply_window_titlebar_theme(self._theme_window(), self._is_dark_theme())
            # Once it is on screen, tell the launcher that started this Viewer (it closes its splash).
            QtCore.QTimer.singleShot(150, lambda: signal_launcher_ready(self.main_window))
        if self.window_mode != HEADLESS:
            QtCore.QTimer.singleShot(0, self._initialize_display_tracking)
            QtCore.QTimer.singleShot(GLYPH_WARMUP_DELAY_MS, self._warm_text_glyphs)

        self._hud_timer.start()
        print("\n" + self._ready_line(self.window_mode))

    def _warm_text_glyphs(self):
        """Build the status line's and the Console line's glyphs while idle, a slice at a time (see GLYPH_WARMUP_CHARS).

        Also imports the two modules the first command given from the command line would load on the GUI thread.
        A language whose script has a font of its own (Chinese) gets only the glyphs its text is measured from
        (GLYPH_EXTENT_CHARS): its text is not ASCII, and the ASCII glyphs would take a third of an atlas that holds
        about three hundred.
        """
        for name in ("Viewer_Command_Portal", "Command_Declarations"):
            try:
                importlib.import_module(name)
            except Exception as error:  # Only a head start: the command loads them itself.
                print(f"Warning: {name} could not be loaded ahead ({error}).")
        chars = GLYPH_EXTENT_CHARS
        if LANGUAGE_FONTS.get(installed_language()) is None:
            chars += GLYPH_WARMUP_CHARS
        fonts = []
        for visual in (self.console_text, self.background_job_status_text):
            font = getattr(visual, '_font', None)
            if font is not None and not any(font is known for known in fonts):
                fonts.append(font)
        pending = [(font, char) for char in dict.fromkeys(chars) for font in fonts]
        timer = QtCore.QTimer(self.main_window)  # goes with the window
        timer.setSingleShot(True)

        def build_slice():
            deadline = time.perf_counter() + GLYPH_WARMUP_SLICE_S
            while pending and time.perf_counter() < deadline:
                font, char = pending.pop(0)
                try:
                    font[char]
                except Exception as error:  # A full atlas or an unreadable glyph: the text asks again when it draws.
                    print(f"Warning: the glyph of {char!r} could not be built ahead ({error}).")
                    pending.clear()
            if pending:
                timer.start(0)
            else:
                self._glyph_warmup_done = True

        timer.timeout.connect(build_slice)
        self._glyph_warmup_timer = timer
        timer.start(0)

    @staticmethod
    def _ready_line(window_mode):
        """The line a Viewer prints when it is up, for a terminal, the Console and the log.

        [ENTER] opens the command line that is drawn over the network, in the Viewer's window: no Viewer
        reads its terminal, so the key does nothing there. A Viewer with no window on screen (headless,
        or hidden until shown) has no command line to open, so it only says that it is ready.
        """
        if window_mode == NORMAL:
            return "Viewer ready. Press [ENTER] in the Viewer window to type commands."
        return "Viewer ready."

    def shows_windows(self):
        """Whether the user is at this Viewer, so dialogs, message boxes, browser pages and terminals may open.

        True for a normal Viewer, and for a hidden one while its window is on screen
        (show_session); false for a headless one and for a hidden one not shown.
        """
        if getattr(self, 'headless', False):
            return False
        control = getattr(self, 'window_control', None)
        return control.shows_windows() if control is not None else True

    @staticmethod
    def _hidden_window_unavailable(error):
        """End a hidden launch whose platform cannot give the canvas an OpenGL context.

        The MCP client launches the Viewer headless again when it sees the marker line and
        the exit code. Nothing is published or written yet, so the process just stops.
        """
        from utilities.Console_Capture import hard_exit
        from utilities.Viewer_Display import HIDDEN_UNAVAILABLE_EXIT_CODE, HIDDEN_UNAVAILABLE_MARKER
        print(f"{HIDDEN_UNAVAILABLE_MARKER}: {error}", flush=True)
        # Not os._exit: with the capture on, the marker is still in a pipe that a thread of this
        # process has to pass on, and the MCP client needs it to start the headless fallback.
        hard_exit(HIDDEN_UNAVAILABLE_EXIT_CODE)

    def _check_native_opengl(self):
        """Make an OpenGL context on the native platform, as a hidden Viewer's canvas will need."""
        try:
            # VisPy's backend sets Qt's context-sharing attribute, then makes the QApplication.
            app.use_app().native
            context = QtGui.QOpenGLContext()
            surface = QtGui.QOffscreenSurface()
            surface.create()
            if not (context.create() and surface.isValid() and context.makeCurrent(surface)):
                raise RuntimeError("the native platform cannot create an OpenGL context")
            context.doneCurrent()
        except Exception as error:
            self._hidden_window_unavailable(error)

    def _open_hidden_window(self):
        """Open the hidden-mode window off screen, and check its canvas has an OpenGL context."""
        try:
            self.window_control.open()
            if not self.canvas.native.isValid():
                raise RuntimeError("the native platform could not create an OpenGL context for the canvas")
        except Exception as error:
            self._hidden_window_unavailable(error)

    def _limit_camera_zoom(self):
        """Keep zooming by the wheel or a pinch within the zooms the zoom
        command keeps to (desktop.Viewer_Zoom.zoom_limits): it stops at the highest zoom
        (MAX_ZOOM_PERCENT) and at the zoom, rounded down to two figures, that
        shows every node, wherever they are now."""
        original_zoom = self.view.camera.zoom

        def limited_zoom(factor, center=None):
            """Zoom, cut at the limits, and return the factor applied."""
            from desktop.Viewer_Zoom import limited_zoom_factor
            limited = limited_zoom_factor(self, factor)
            original_zoom(limited, center)
            return limited

        self.view.camera.zoom = limited_zoom

    def _note_view_motion(self):
        """A pan, zoom or node-drag input: the edges draw every k-th edge until
        the view settles (desktop.Viewer_Motion). Only input handlers call this,
        so a camera moved by print, a command or a capture keeps full detail."""
        layer = getattr(self, 'edge_layer', None)
        if layer is not None:
            layer.note_motion()

    def _after_wheel_zoom_step(self):
        """Each frame of a smooth wheel zoom: the view moves, and the HUD follows."""
        self._note_view_motion()
        self._hud_timer.start()

    def _camera_mouse_event(self, event):
        """The camera's mouse handling, without the right button, which selects
        and drags nodes, and with the wheel zooming smoothly."""
        if getattr(event, 'button', None) == 2 or 2 in getattr(event, 'buttons', []):
            return
        # The camera gets the scene's own copy of a wheel event, whose `handled` is not the canvas
        # event's, so a notch that turns nodes (on_mouse_wheel) must be refused here too.
        if getattr(event, 'type', None) == 'mouse_wheel' and self._wheel_turns_nodes(event):
            event.handled = True
            return
        # A left-button drag pans, the wheel and a pinch zoom.
        event_type = getattr(event, 'type', None)
        if (event_type == 'mouse_move' and 1 in getattr(event, 'buttons', [])) \
                or event_type == 'mouse_wheel' or str(event_type).startswith('gesture'):
            self._note_view_motion()
        camera = self.view.camera
        # VisPy's zoom a notch, about the point under the cursor, played out
        # over a few frames (desktop.Viewer_Zoom) rather than in one; Low
        # Resource Mode's No Zoom Animation zooms at once, sparing the frames between.
        if (event.type == 'mouse_wheel' and not event.handled and camera.interactive
                and not low_resource_animations(cfg)):
            center = camera._scene_transform.imap(event.pos)
            self._wheel_zoom.add((1 + camera.zoom_factor) ** (-event.delta[1] * 30), center)
            event.handled = True
            return
        self._original_camera_mouse_event(event)

    def _build_slider_overlay(self):
        """Set up the slider row over the canvas's bottom: the threshold slider from
        the left, the controls' info button and the Console button at its start, and
        the Zoom box at the right."""
        # The overlay is a child of the native canvas.
        self.slider_overlay = QtWidgets.QWidget(self.canvas.native)
        self.slider_overlay.setObjectName("sliderOverlay")
        
        overlay_layout = QtWidgets.QHBoxLayout(self.slider_overlay)
        overlay_layout.setContentsMargins(5, 5, 5, 5)
        overlay_layout.setSpacing(10)

        # The card lists what the mouse does in this layout: nodes cannot be moved or turned in a
        # manifold layout (UMAP or PaCMAP), whose positions are fixed for the session.
        controls_text = platform_key_text(  # "Ctrl" reads "Cmd" on a Mac
            translate("Viewer", "[ENTER] Command | [LeftClick] Highlight | [LeftClick + Drag] Pan | [LeftClick + Shift] Copy Node Header | [LeftDoubleClick + Shift] Copy Node Sequence | [RightClick] Select/Clear | [RightClick + Shift] Add/Remove Nodes | [RightClick + Drag] GroupSelect | [Scroll] Zoom | [Esc] Cancel Drag | Nodes keep their layout positions")
            if knn_topology_layout(cfg) else
            translate("Viewer", "[ENTER] Command | [LeftClick] Highlight | [LeftClick + Drag] Pan | [LeftClick + Shift] Copy Node Header | [LeftDoubleClick + Shift] Copy Node Sequence | [RightClick] Select/Clear | [RightClick + Shift] Add/Remove Nodes | [RightClick + Drag] GroupSelect/MoveNodes | [RightClick + Drag + Shift] Move Straight (45° Steps) | [RightClick + Drag + Scroll] Rotate Around Grab Point | [RightClick + Drag + Ctrl] Rotate Nodes (Shift: 15° Steps) | [Scroll] Zoom | [Scroll + Ctrl] Rotate Around Cursor | [Esc] Cancel Drag"))

        # The info button at the slider's start opens the session (the nodes,
        # edges and files) and the mouse and keyboard controls on a card above
        # it. The card is a child of the canvas, so it stays open while the
        # network is used; _refresh_session_card keeps it current (after a
        # command too: Command_Engine calls it).
        self.controls_button = ControlsButton(
            translate("Viewer", "Session and controls"),
            controls_text,
            host=self.canvas.native,
            session=self._session_overview,
            controls_title=translate("Viewer", "Mouse and keyboard controls"),
            area=self._session_card_area,
            # The card's pick buttons type the command that declares the file they pick
            # (Command_Declarations.session_file_pickers): the same command path.
            command=self.process_command,
            # Ctrl+C copies a selected path of the card, unless the command line is open: it copies its own text.
            command_line_open=lambda: getattr(self, 'console_mode', False),
            # The background jobs the card lists, and its buttons that arrange them.
            jobs=ViewerJobs(self),
            # The legend card, when open, shares the room with this card (_place_legend).
            card_changed=self._place_legend,
            # Live controller backing the tabbed Session / Physics / Visual / Jobs / Info card.
            session_controller=self._make_session_card_controller(),
        )
        overlay_layout.addWidget(self.controls_button)

        # The Console button, after the info button: the terminal icon and the word,
        # as tall as the boxes after it. It opens the Console, as the `console` command does.
        self.console_button = ConsoleButton(
            translate("Viewer", "Console"),
            translate("Viewer", "Show everything this Viewer has printed: progress, warnings and errors"),
            opened=self.open_console_window,
        )
        overlay_layout.addWidget(self.console_button)
        overlay_layout.addSpacing(SLIDER_BUTTONS_GAP - overlay_layout.spacing())

        # The threshold, to read and to set, then the slider: each number of
        # the box is one of the slider's positions, so each follows the other.
        # When the layout was built with TOP_EDGE_PERCENT (in SSN mode), the box
        # and slider operate linearly in % of all possible node pairs from
        # TOP_EDGE_PERCENT% (left, all loaded edges) down to 0% (right, 0 edges).
        top_percent = top_edge_percent(cfg)
        self._slider_top_edge_percent = top_percent
        self._slider_percent_mode = top_percent is not None
        self._slider_sorted_scores_cache = None

        self._slider_cutoff_allowed = not knn_topology_layout(cfg)
        if not self._slider_cutoff_allowed:
            self.slider_cutoff_active = False
            self.cutoff_mode_button = None
        else:
            self.slider_cutoff_active = bool(getattr(self, 'slider_cutoff_active', False))
            self.cutoff_mode_button = CutoffModeButton(
                toggled=self.set_slider_cutoff_active,
            )

        self.threshold_box = ThresholdSpinBox()
        self.threshold_box.setObjectName("thresholdBox")
        if self._slider_percent_mode:
            self.threshold_box.set_percent_scale(top_percent)
            self.threshold_box.setToolTip(translate(
                "Viewer",
                "Top percentage of all possible node pairs to display (from {top}% down to 0%). "
                "Type a percentage, or use the arrows or the mouse wheel over the box.",
            ).format(top=f"{top_percent:g}"))
            start = 0
            self.current_slider_percent = self.threshold_box.value_at(start)
        else:
            self.threshold_box.set_scale(self.min_threshold, self.max_threshold)
            self.threshold_box.setToolTip(translate(
                "Viewer",
                "Minimum edge score to display. "
                "Type a threshold, or use the arrows or the mouse wheel over the box.",
            ))
            start = self.threshold_box.position_of(self.current_slider_threshold)
            self.current_slider_percent = None
        positions = self.threshold_box.positions

        # Restore saved slider cutoff position & switch state from HDF5 in SSN mode.
        restored_active = False
        saved_slider = getattr(self, '_saved_slider_state', None)
        if self._slider_cutoff_allowed and isinstance(saved_slider, dict):
            if self._slider_percent_mode:
                saved_pct = saved_slider.get("percent")
                saved_thr = saved_slider.get("threshold")
                if saved_pct is not None and math.isfinite(float(saved_pct)):
                    clamped_pct = max(0.0, min(float(top_percent), float(saved_pct)))
                    start = self.threshold_box.position_of(clamped_pct)
                elif saved_thr is not None and math.isfinite(float(saved_thr)):
                    sorted_scores = self._sorted_edge_scores_for_slider()
                    est_pct = score_threshold_to_percent(
                        float(saved_thr), self._slider_node_count(), sorted_scores
                    )
                    clamped_pct = max(0.0, min(float(top_percent), float(est_pct)))
                    start = self.threshold_box.position_of(clamped_pct)
                self.current_slider_percent = self.threshold_box.value_at(start)
                self.current_slider_threshold = self._threshold_for_edge_percent(self.current_slider_percent)
            else:
                saved_thr = saved_slider.get("threshold")
                if saved_thr is not None and math.isfinite(float(saved_thr)):
                    lo_val = self.threshold_box.value_at(0)
                    hi_val = self.threshold_box.value_at(positions)
                    clamped_thr = max(lo_val, min(hi_val, float(saved_thr)))
                    start = self.threshold_box.position_of(clamped_thr)
                    self.current_slider_threshold = self.threshold_box.value_at(start)
            self.slider_cutoff_active = bool(saved_slider.get("active", False))
            restored_active = self.slider_cutoff_active
            self._saved_slider_state = None

        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, positions)
        # The wheel over the slider and a click on its track still move it
        # about a thousandth and a hundredth of the way, however many positions it has.
        self.slider.setSingleStep(max(1, positions // 1000))
        self.slider.setPageStep(max(1, positions // 100))
        self.slider.setValue(start)
        self.threshold_box.show_value(self.threshold_box.value_at(start))
        self.slider.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        # The slider is what gives up room to the buttons and the boxes.
        self.slider.setMinimumWidth(SLIDER_MIN_WIDTH)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.valueChanged.connect(self.on_slider_value_changed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.threshold_box.valueChanged.connect(self._set_threshold_from_box)
        self.threshold_box.editingFinished.connect(self._return_keyboard_to_canvas)
        self.threshold_box.dismissed.connect(self._return_keyboard_to_canvas)

        overlay_layout.addWidget(self.threshold_box)
        if self.cutoff_mode_button is not None:
            self.cutoff_mode_button.show_active(self.slider_cutoff_active)
            overlay_layout.addWidget(self.cutoff_mode_button)
        overlay_layout.addWidget(self.slider)

        # The slider and the box take the window theme, the box in the Zoom box's font.
        self._style_slider_overlay()
        self._update_threshold_box_cutoff_style()
        if restored_active or saved_slider is not None:
            if getattr(self, 'edge_layer', None) is not None:
                self.update_edges()
            if restored_active:
                snap = capture_cutoff_snapshot(self)
                summary = format_cutoff_summary(snap)
                print(f"Restored active slider cutoff: {summary}.")

        # Counterpart readout floating directly above threshold_box while dragging
        # the slider: shows % of all possible pairs in score mode, or the
        # corresponding score cutoff in top-% mode. Pre-measured fixed width so
        # text updates during a drag never move or resize the widget.
        self._score_readout_decimals = score_scale_decimals(self.min_threshold, self.max_threshold)
        self.threshold_drag_readout = ThresholdDragReadout(self.canvas.native)
        self.threshold_box.ensurePolished()
        if self._slider_percent_mode:
            readout_samples = score_readout_samples(
                self.min_threshold, self.max_threshold, self._score_readout_decimals,
            )
        else:
            readout_samples = PERCENT_READOUT_SAMPLES
        self.threshold_drag_readout.configure_width(
            readout_samples, min_width=self.threshold_box.sizeHint().width(),
        )

        # The view's zoom, to read and to set as `zoom` does, at the row's
        # right; a borderless magnifier icon precedes the "Zoom:" label and
        # spin box, and the icon and labels keep the HUD's text colour.
        from desktop.Viewer_Zoom import ZOOM_100_PIXELS_PER_UNIT
        zoom_text_color = self._viewer_color("TEXT_COLOR")
        self.zoom_box = ZoomBox(
            translate("Viewer", "Zoom: {zoom}%"),
            self.canvas.native,
            icon="search",
            icon_color=zoom_text_color,
            accessible_name=translate("Viewer", "Zoom"),
        )
        self.zoom_box.setToolTip(translate(
            "Viewer",
            "A bigger zoom is closer. 100% is {scale} logical pixels per layout unit. "
            "Type a percentage, or use the arrows or the mouse wheel over the box.",
        ).format(scale=f"{ZOOM_100_PIXELS_PER_UNIT:g}"))
        self._style_zoom_box(text_color=zoom_text_color)
        spin_box = self.zoom_box.spin_box
        spin_box.valueChanged.connect(self._zoom_to_box)
        spin_box.editingFinished.connect(self._return_keyboard_to_canvas)
        spin_box.dismissed.connect(self._return_keyboard_to_canvas)

        self.position_slider_overlay()
        self.slider_overlay.show()
        self.zoom_box.show()

    def _session_overview(self):
        """The counts and files the info card lists (ViewerInspectionService.session_overview)."""
        service = getattr(self, 'viewer_inspection', None)
        if service is None:  # The card is built before the service is.
            service = ViewerInspectionService(self, cfg)
        return service.session_overview()

    def _session_card_area(self):
        """Where the info card may be, in canvas px: a margin all round, and clear of the command line at the top."""
        width, height = self.canvas.size
        right = width - SESSION_CARD_MARGIN
        top = SESSION_CARD_TOP
        legend = self._open_legend()
        if legend is not None:
            # Beside the legend card when this card can keep its readable width there; else full width, and
            # below the legend's heading where the two would meet (_place_legend then ends the legend above it).
            left = round(width)
            legend_left = self._top_row_right(left) - legend.card_width(self._top_row_right(left) - SESSION_CARD_MARGIN)
            beside = legend_left - LEGEND_CARD_GAP
            if beside - SESSION_CARD_MARGIN >= SESSION_CARD_MIN_WIDTH:
                right = min(right, beside)
            else:
                card = getattr(getattr(self, 'controls_button', None), 'card', None)
                natural = card.natural_size().width() - 2 * card.SHADOW if card is not None else right
                if SESSION_CARD_MARGIN + min(natural, right - SESSION_CARD_MARGIN) + LEGEND_CARD_GAP > legend_left:
                    top = max(top, self._legend_top() + legend.minimum_card_height() + LEGEND_CARD_GAP)
        return QtCore.QRect(
            SESSION_CARD_MARGIN, top,
            max(0, right - SESSION_CARD_MARGIN), max(0, height - top - SESSION_CARD_MARGIN),
        )

    def _refresh_session_card(self):
        """Bring the info card up to date, if it is open: at no cost when it is not.

        update_edges (the threshold, hide and undo), _update_hud_elements
        (every change to the nodes) and Command_Engine, after every command
        (one may change a file the card shows, as alignment does), call it. It reads counts the Viewer
        already holds, so it adds no work per edge.
        """
        button = getattr(self, 'controls_button', None)
        if button is not None:
            sim = getattr(self, 'live_sim', None)
            if sim is not None:
                button.set_sim_running(bool(getattr(sim, 'is_running', getattr(sim, 'running', False))))
            button.refresh_card()

    def _zoom_to_box(self, percent):
        """Zoom to the percentage set in the Zoom box, as `zoom` does (desktop.Viewer_Zoom.set_zoom)."""
        from desktop.Viewer_Zoom import set_zoom
        self._note_view_motion()
        try:
            set_zoom(self, percent)
        except ValueError as error:
            print(error)
            self._show_click_status(error.args[0])
        self._return_keyboard_to_canvas()
        # The box shows the zoom the view took, or kept.
        self._hud_timer.start()

    def _return_keyboard_to_canvas(self):
        """Give the keyboard back to the network once a box in the slider row is done with it, so [ENTER] opens the command line."""
        if self.zoom_box.spin_box.hasFocus() or self.threshold_box.hasFocus():
            self.canvas.native.setFocus()

    def _build_main_window(self):
        """Set up the main window around the canvas."""
        self.main_window = QtWidgets.QMainWindow()
        from utilities.Viewer_Sessions import ensure_viewer_identity
        ensure_viewer_identity(self)
        alias = self.inspection_session_alias
        # MCP reports the title in English (Viewer_Inspection); the window shows it translated.
        self.inspection_window_title = f"{VIEWER_DISPLAY_NAME} [{alias}]"
        self.main_window.setWindowTitle(f"{translate('Viewer', VIEWER_DISPLAY_NAME)} [{alias}]")
        
        # Set Window Icon
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "logos", "viewer_logo.ico")
        if not os.path.exists(icon_path):
            icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "logos", "viewer_logo.png")
        if os.path.exists(icon_path):
            self.main_window.setWindowIcon(QtGui.QIcon(icon_path))
            
        self.main_window.resize(1200, 800)
        self.main_window.setMinimumHeight(WINDOW_MINIMUM_HEIGHT)

        # Set the Vispy canvas directly as the central widget
        self.main_window.setCentralWidget(self.canvas.native)
        apply_window_swap_interval(self.main_window, vsync_enabled())

        # The window's mode and, for a hidden Viewer, showing and hiding it (desktop.Viewer_Window).
        mode = getattr(self, 'window_mode', HEADLESS if getattr(self, 'headless', False) else NORMAL)
        self.window_control = ViewerWindow(
            self.main_window, mode, requested=getattr(self, 'requested_window_mode', mode),
            fallback_reason=getattr(self, 'window_fallback_reason', None))
        # The slider row is built first: the window keeps the room it needs.
        self._update_window_minimum_width()
        self._install_appearance_tracking()

    def _is_dark_theme(self):
        """Return whether the Viewer is currently using the dark Studio appearance."""
        return bool(is_dark())

    def _viewer_color(self, key, raw_value=None, *, dark=None):
        """Resolve a Viewer color setting through Viewer_Colors for the active appearance."""
        use_dark = self._is_dark_theme() if dark is None else bool(dark)
        return resolve_viewer_color(key, raw_value, cfg_module=cfg, dark=use_dark)

    def _resolved_edge_rgba(self, *, dark=None):
        """Return the resolved (r, g, b, alpha) tuple for network edges."""
        import matplotlib.colors as mcolors
        edge_rgba = list(mcolors.to_rgba(self._viewer_color("EDGE_COLOR", dark=dark)))
        edge_rgba[3] = float(getattr(cfg, "EDGE_ALPHA", 0.1))
        return tuple(float(channel) for channel in edge_rgba)

    def _theme_window(self):
        """Return the top-level Qt window owning this Viewer's titlebar, or canvas.native."""
        main_window = getattr(self, "main_window", None)
        if main_window is not None:
            return main_window
        native = getattr(getattr(self, "canvas", None), "native", None)
        if native is None:
            return None
        top = native.window() if callable(getattr(native, "window", None)) else native
        return top or native

    def _install_appearance_tracking(self):
        """Subscribe this Viewer window to live OS Light/Dark transitions and sync its titlebar."""
        target = self._theme_window()
        if target is None:
            return
        self._appearance_watcher = install_appearance_watcher(
            target, self._on_system_appearance_changed
        )
        apply_window_titlebar_theme(target, self._is_dark_theme())

    def _on_system_appearance_changed(self, dark):
        """Follow live OS Light/Dark transitions when APPEARANCE_MODE is 'system'."""
        if configured_appearance_mode() != "system":
            return
        self.apply_theme(dark=bool(dark))

    def _style_slider_overlay(self):
        """Apply the active Studio theme stylesheet to the bottom slider overlay."""
        overlay = getattr(self, "slider_overlay", None)
        if overlay is None:
            return
        overlay.setStyleSheet("""
            QWidget#sliderOverlay {
                background: transparent;
            }
            QDoubleSpinBox#thresholdBox { font-family: %(font)s; font-size: 12pt; }
            QDoubleSpinBox#thresholdBox[cutoffActive="true"],
            QDoubleSpinBox#thresholdBox[cutoffActive="true"]:hover {
                border-color: %(accent)s;
            }
        """ % {"font": UI_QSS_FONT_STACK, "accent": TOKENS["accent"]})

    def _style_zoom_box(self, *, text_color=None):
        """Apply the active HUD text color to the Zoom box labels and magnifier icon."""
        box = getattr(self, "zoom_box", None)
        if box is None:
            return
        resolved = self._viewer_color("TEXT_COLOR") if text_color is None else text_color
        if callable(getattr(box, "set_icon_color", None)):
            box.set_icon_color(resolved)
        elif getattr(box, "icon_label", None) is not None:
            box.icon_label.set_icon(box.icon_label.icon_name, resolved)
        box.setStyleSheet("""
            QWidget#zoomBox { background: transparent; border: none; }
            QWidget#zoomBox QLabel {
                font-family: %(font)s;
                font-size: 12pt;
                color: %(text_color)s;
                background: transparent;
                border: none;
            }
            QWidget#zoomBox QDoubleSpinBox { font-family: %(font)s; font-size: 12pt; }
        """ % {"font": UI_QSS_FONT_STACK, "text_color": resolved})
        self._sync_hidden_nodes_width()

    def _sync_hidden_nodes_width(self, width=None):
        """Match HiddenNodesOverlay's horizontal span to ZoomBox so their icons and right edges align."""
        hidden = getattr(self, "hidden_text", None)
        box = getattr(self, "zoom_box", None)
        if not isinstance(hidden, HiddenNodesOverlay) or not isinstance(box, QtWidgets.QWidget):
            return
        if width is None:
            if getattr(self, "_zoom_box_positioned", False) and box.width() > 0:
                width = box.width()
            else:
                box.ensurePolished()
                width = box.sizeHint().width()
        if width > 0:
            hidden.target_width = width

    def _ensure_default_color_mask(self):
        """Return the boolean default-color ownership mask, initializing it lazily if needed."""
        import matplotlib.colors as mcolors
        colors = getattr(self, "current_colors", None)
        n_nodes = len(colors) if colors is not None else int(getattr(self, "n_nodes", 0) or 0)
        mask = getattr(self, "default_color_mask", None)
        if mask is None or len(mask) != n_nodes:
            if colors is not None and len(colors) == n_nodes and getattr(colors, "ndim", 0) == 2 and colors.shape[1] >= 3:
                ref_rgb = getattr(self, "_resolved_initial_node_rgb", None)
                if ref_rgb is None:
                    ref_rgb = np.asarray(
                        mcolors.to_rgba(self._viewer_color("INITIAL_NODE_COLOR"))[:3],
                        dtype=np.float32,
                    )
                else:
                    ref_rgb = np.asarray(ref_rgb, dtype=np.float32)
                mask = np.all(
                    np.abs(np.asarray(colors[:, :3], dtype=np.float32) - ref_rgb) <= 1e-5,
                    axis=1,
                )
            else:
                mask = np.ones(n_nodes, dtype=bool)
            self.default_color_mask = np.asarray(mask, dtype=bool).copy()
        elif not isinstance(mask, np.ndarray) or mask.dtype != bool or not mask.flags.writeable:
            self.default_color_mask = np.asarray(mask, dtype=bool).copy()
        return self.default_color_mask

    def _reconcile_default_color_mask(self):
        """Drop any node from default_color_mask whose RGB drifted away from the resolved default RGB."""
        colors = getattr(self, "current_colors", None)
        ref_rgb = getattr(self, "_resolved_initial_node_rgb", None)
        if colors is None or len(colors) == 0 or ref_rgb is None:
            return None
        if getattr(colors, "ndim", 0) != 2 or colors.shape[1] < 3:
            return None
        mask = self._ensure_default_color_mask()
        if len(mask) != len(colors) or not np.any(mask):
            return mask
        ref_rgb_arr = np.asarray(ref_rgb, dtype=np.float32)
        drifted = mask & np.any(
            np.abs(np.asarray(colors[:, :3], dtype=np.float32) - ref_rgb_arr) > 1e-5,
            axis=1,
        )
        if np.any(drifted):
            mask[drifted] = False
        return mask

    def _set_default_color_nodes(self, indices_or_mask, value: bool):
        """Update default_color_mask entries for ``indices_or_mask`` (None/slice/bool mask/indices)."""
        mask = self._ensure_default_color_mask()
        if len(mask) == 0:
            return
        flag = bool(value)
        if indices_or_mask is None:
            mask[:] = flag
            return
        if isinstance(indices_or_mask, slice):
            mask[indices_or_mask] = flag
            return
        if isinstance(indices_or_mask, (int, np.integer)):
            mask[int(indices_or_mask)] = flag
            return
        arr = np.asarray(indices_or_mask)
        if arr.size == 0:
            return
        if arr.dtype == bool:
            if arr.shape == mask.shape:
                mask[arr] = flag
            return
        mask[arr.astype(np.intp, copy=False)] = flag

    def mark_default_color_nodes(self, indices_or_mask=None):
        """Mark nodes as following live Default Node Color updates."""
        self._set_default_color_nodes(indices_or_mask, True)

    def clear_default_color_nodes(self, indices_or_mask=None):
        """Mark nodes as having an explicit color independent of Default Node Color."""
        self._set_default_color_nodes(indices_or_mask, False)

    def _apply_initial_node_color_change(self, *, dark=None):
        """Update default-colored nodes to the newly resolved INITIAL_NODE_COLOR, preserving alpha."""
        import matplotlib.colors as mcolors
        new_rgb = np.asarray(
            mcolors.to_rgba(self._viewer_color("INITIAL_NODE_COLOR", dark=dark))[:3],
            dtype=np.float32,
        )
        colors = getattr(self, "current_colors", None)
        if colors is None or len(colors) == 0:
            self._resolved_initial_node_rgb = new_rgb
            return False
        mask = self._reconcile_default_color_mask()
        if mask is None:
            mask = self._ensure_default_color_mask()
        prev_rgb = getattr(self, "_resolved_initial_node_rgb", None)
        self._resolved_initial_node_rgb = new_rgb
        if not np.any(mask):
            return False
        if (
            prev_rgb is not None
            and np.allclose(np.asarray(prev_rgb, dtype=np.float32), new_rgb, atol=1e-5)
            and np.all(np.abs(np.asarray(colors[mask, :3], dtype=np.float32) - new_rgb) <= 1e-5)
        ):
            return False
        colors[mask, :3] = new_rgb
        return True

    def _refresh_auto_initial_node_colors(self, *, dark=None):
        """Update unmodified auto-colored default nodes on Light/Dark switch, preserving alpha."""
        if not is_auto_color(getattr(cfg, "INITIAL_NODE_COLOR", None)):
            return False
        return self._apply_initial_node_color_change(dark=dark)

    def _sync_viewer_theme_visuals(self, *, dark=None):
        """Re-resolve canvas background, default nodes, edges, markers, HUD, and Zoom box."""
        use_dark = self._is_dark_theme() if dark is None else bool(dark)
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            canvas.bgcolor = self._viewer_color("BACKGROUND_COLOR", dark=use_dark)

        self._refresh_auto_initial_node_colors(dark=use_dark)

        if getattr(self, "edge_layer", None) is not None:
            self.update_edges()

        if getattr(self, "markers", None) is not None and hasattr(self, "current_colors"):
            self.update_nodes()

        self._color_command_box()
        self._color_selection_box()

        text_color = self._viewer_color("TEXT_COLOR", dark=use_dark)
        for attr in ("console_text", "background_job_status_text", "tooltip"):
            visual = getattr(self, attr, None)
            if visual is not None:
                visual.color = text_color

        for display in getattr(self, "hud_displays", {}).values():
            visual = getattr(display, "text_visual", None)
            if visual is not None:
                visual.color = text_color

        if hasattr(self, "hidden_text") and hasattr(self, "visible_mask"):
            self._color_hidden_count()

        if getattr(self, "slider_overlay", None) is not None:
            self._style_slider_overlay()
        if getattr(self, "zoom_box", None) is not None:
            self._style_zoom_box(text_color=text_color)

    def apply_theme(self, dark=None):
        """Switch this open Viewer live between Light and Dark Studio appearance."""
        use_dark = self._is_dark_theme() if dark is None else bool(dark)
        qapp = QtWidgets.QApplication.instance()
        apply_viewer_studio_theme(qapp, dark=use_dark)
        watcher = getattr(self, "_appearance_watcher", None)
        if watcher is not None:
            watcher.sync_state(use_dark)
        target_window = self._theme_window()
        if target_window is not None:
            apply_window_titlebar_theme(target_window, use_dark)
        self._sync_viewer_theme_visuals(dark=use_dark)
        refresh_viewer_overlays_theme(self)
        self._refresh_session_card()
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            canvas.update()

    def _command_line_message(self, command=None):
        """The command being typed (command, if given), as the console line shows it.

        The text holds no cursor glyph: the cursor is the caret, a bar drawn
        over the text (_place_command_caret), so it takes no room in it.
        """
        return Message("Cmd: {command}", command=self.input_buffer if command is None else command)

    def _command_line_shown(self):
        """The command line as the console shows it, and how many of its characters come before the cursor."""
        buffer, cursor = self.input_buffer, self.cursor_pos
        # A mark at the cursor tells where the translation puts the command.
        mark = next(char for char in map(chr, range(0xE000, 0xF900)) if char not in buffer)
        marked = display_text(self._command_line_message(buffer[:cursor] + mark + buffer[cursor:]))
        at = marked.index(mark)
        return _single_line(marked[:at] + marked[at + 1:]), len(_single_line(marked[:at]))

    def _update_console_text(self):
        """Show the command being typed with the caret at the cursor, lit and blinking again from here.

        The line is rewritten, and the canvas drawn again, only when its text
        changed: a key that only moves the cursor moves the caret, and draws
        nothing of the network.
        """
        shown, _cursor = self._command_line_shown()
        if (self.console_text.text == getattr(self, '_console_rendered_text', None)
                and getattr(self, '_console_logical_text', None) == shown):
            self._place_command_caret()
        else:
            Command_Engine.show_status(self, self._command_line_message())
            self.update_console_background()
            self.canvas.update()
        caret = getattr(self, 'command_caret', None)
        if caret is not None:
            caret.steady()

    def _build_command_caret(self):
        """The command line's cursor (desktop.Viewer_Caret): hidden until the line opens."""
        self.command_caret = CommandCaret(self.canvas.native)

    def _hide_command_caret(self):
        """Take the caret away: the command line is closing."""
        caret = getattr(self, 'command_caret', None)
        if caret is not None:
            caret.away()

    def _place_command_caret(self):
        """Put the caret where the cursor falls on the command line, or take it away.

        It shows while the command line is open and the console line shows the
        command, and not while a message has taken the line. The console text
        is laid out first (update_console_background), which calls this.
        """
        caret = getattr(self, 'command_caret', None)
        if caret is None:
            return
        spot = self._command_caret_spot()
        if spot is None:
            caret.away()
        else:
            caret.show_at(*spot)

    def _command_caret_spot(self):
        """The cursor's place on the command line as laid out now: (x, top, height) in canvas px.

        None while the line is closed or shows something else. The text is
        left-anchored; each wrapped line starts at the same x, one line step
        below the one before.
        """
        if not (getattr(self, 'console_mode', False) and self.console_bg.visible):
            return None
        text_visual = self.console_text
        rendered = self._console_rendered_text
        shown, cursor = self._command_line_shown()
        if text_visual.text != rendered or not self._console_logical_text.startswith(shown):
            return None

        # The wrapped lines hold the logical text; a cursor at a line's end is at the start of the next.
        lines = rendered.split('\n')
        line, used = 0, 0
        while line < len(lines) - 1 and cursor >= used + len(lines[line]):
            used += len(lines[line])
            line += 1
        column = min(max(cursor - used, 0), len(lines[line]))

        cfg_hud = self.hud_layout
        inset, height = _vispy_text_cursor_span_pixels(text_visual)
        anchor_y = cfg_hud.get("console_text_anchor_y", "bottom")
        top = cfg_hud["console_text_y"]
        if anchor_y == "top":
            top -= _vispy_text_glyph_height_pixels(text_visual)
        elif anchor_y in ("center", "middle"):
            top -= _vispy_text_glyph_height_pixels(text_visual) / 2.0
        top += inset + line * _vispy_text_line_height_pixels(text_visual)
        x = cfg_hud["console_text_x"] + _vispy_text_width_pixels(text_visual, lines[line][:column])
        return x, top, height

    def _show_click_status(self, message):
        """Show what a click did on the console line.

        While a command is being typed, message follows the command instead
        of replacing it, so the command stays in view; the next key shows
        the command alone again.
        """
        if not getattr(self, 'console_mode', False):
            Command_Engine.show_status(self, message)
            return
        Command_Engine.show_status(
            self,
            JoinedMessage((self._command_line_message(), message), separator=CLICK_STATUS_SEPARATOR),
        )
        self.update_console_background()
        self.canvas.update()

    def _canvas_dpi(self):
        """Return the DPI value VisPy uses to convert text points to pixels."""
        return float(getattr(self.canvas, 'dpi', 96.0))

    def _hud_font_size_points(self):
        """Return a cross-platform VisPy point size for the logical HUD size."""
        logical_pixels = self.hud_layout.get("font_size_px", 16.0)
        return vispy_points_for_logical_pixels(logical_pixels, self._canvas_dpi())

    def _tooltip_font_size_points(self):
        """Normalize the configurable tooltip size to its 96-DPI appearance."""
        return vispy_points_at_reference_dpi(cfg.TEXT_SIZE, self._canvas_dpi())

    def _status_hud_position(self, line_index, size=None):
        """Return one position in the bottom-right HUD stack above the Zoom box.

        Line 0 is Hidden Nodes, line 1 the selected metadata property. Each is
        the right end and middle of its line, a status_line_spacing step above
        the line, or the Zoom box's row, below it.
        """
        if size is None:
            size = self.canvas.size
        cfg_hud = self.hud_layout
        return (
            size[0] - cfg_hud["status_x_offset"],
            _slider_row_centre(size[1]) - (line_index + 1) * cfg_hud["status_line_spacing"],
        )

    def _apply_vispy_text_scaling(self):
        """Apply logical-pixel sizing to static and dynamically-created text."""
        hud_font_size = self._hud_font_size_points()
        for attribute_name in (
            'console_text',
            'background_job_status_text',
            'hidden_text',
        ):
            visual = getattr(self, attribute_name, None)
            if visual is not None:
                visual.font_size = hud_font_size

        tooltip = getattr(self, 'tooltip', None)
        if tooltip is not None:
            tooltip.font_size = self._tooltip_font_size_points()

        for display in getattr(self, 'hud_displays', {}).values():
            visual = getattr(display, 'text_visual', None)
            if visual is not None:
                visual.font_size = hud_font_size

    def _color_command_box(self):
        """Fill the command line's box with a light tint of the theme colour, edged in the colour itself."""
        box = getattr(self, 'console_bg', None)
        if box is not None:
            box.color = Color(TOKENS["tint"], alpha=COMMAND_BOX_OPACITY)
            box.border_color = TOKENS["accent"]

    def _color_selection_box(self):
        """Draw the right-drag selection box in the theme colour, as the command line's box is edged."""
        box = getattr(self, 'selection_box', None)
        if box is not None:
            box.set_data(color=TOKENS["accent"])

    def update_console_background(self):
        """Wrap the console visually and size its background to the rendered rows."""
        if not hasattr(self, 'console_bg') or not hasattr(self, 'console_text'):
            return
        
        cfg_hud = self.hud_layout
        text_visual = self.console_text

        def measure_text_width(text):
            return _vispy_text_width_pixels(text_visual, text)

        left_edge = cfg_hud["console_bg_left_offset"]
        left_gap = cfg_hud["console_text_x"] - cfg_hud["console_bg_left_offset"]
        padding_x = cfg_hud.get("console_bg_padding_x", 20.0)

        # The box runs from left_edge to at most _command_line_right().
        max_width = max(1.0, self._command_line_right() - left_edge)
        available_text_width = max(
            1.0,
            max_width - left_gap - padding_x,
        )

        current_text = text_visual.text or ""
        previous_rendered_text = getattr(self, '_console_rendered_text', None)
        if previous_rendered_text is None or current_text != previous_rendered_text:
            # Overlay output remains one logical line. Newlines supplied by a
            # command are normalized; only the rendered copy receives wrapping.
            logical_text = current_text.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')
            self._console_logical_text = logical_text
        else:
            logical_text = getattr(self, '_console_logical_text', current_text)

        rendered_text = _wrap_console_text_for_display(
            logical_text,
            available_text_width,
            measure_text_width,
        )
        self._console_rendered_text = rendered_text
        if current_text != rendered_text:
            text_visual.text = rendered_text

        rendered_lines = rendered_text.split('\n') if rendered_text else ['']
        text_width = max(
            (measure_text_width(line) for line in rendered_lines),
            default=0.0,
        )

        min_width = min(
            cfg_hud["console_bg_min_width"],
            max_width,
        )
        desired_width = left_gap + text_width + padding_x
        width = min(max_width, max(min_width, desired_width))

        base_height = cfg_hud["console_bg_height"]
        font_line_height = _vispy_text_line_height_pixels(text_visual)
        extra_height = max(0, len(rendered_lines) - 1) * font_line_height
        height = base_height + extra_height
        radius = cfg_hud["console_bg_radius"]
        center_x = left_edge + width / 2.0
        text_y = cfg_hud["console_text_y"]
        text_visual.pos = (cfg_hud["console_text_x"], text_y)
        text_anchor_y = cfg_hud.get("console_text_anchor_y", "bottom")
        if text_anchor_y == "top":
            single_line_center_y = text_y + font_line_height / 2.0
        elif text_anchor_y in ("center", "middle"):
            single_line_center_y = text_y
        else:
            single_line_center_y = text_y - font_line_height / 2.0
        # Keep the single-line top edge fixed so wrapped command lines and the
        # background both extend downward together.
        center_y = (
            single_line_center_y
            + extra_height / 2.0
            + cfg_hud.get("console_bg_y_offset", 0.0)
        )

        _apply_safe_rectangle_geometry(
            self.console_bg,
            center=(center_x, center_y),
            width=width,
            height=height,
            radius=radius,
        )

        self._place_command_caret()
        self.update_background_job_status_layout()

    def update_background_job_status_layout(self):
        """Wrap and position scheduler status beneath the current command box."""
        if (
            not hasattr(self, 'background_job_status_text')
            or not hasattr(self, 'console_bg')
        ):
            return

        cfg_hud = self.hud_layout
        text_visual = self.background_job_status_text

        def measure_text_width(text):
            return _vispy_text_width_pixels(text_visual, text)

        effective_canvas_width = self.canvas.size[0]
        right_padding = cfg_hud.get("background_job_status_right_padding", 20.0)
        available_width = max(
            1.0,
            effective_canvas_width - cfg_hud["console_text_x"] - right_padding,
        )

        current_text = text_visual.text or ""
        previous_rendered_text = getattr(
            self,
            '_background_job_status_rendered_text',
            None,
        )
        if previous_rendered_text is None or current_text != previous_rendered_text:
            logical_text = current_text.replace(
                '\r\n', ' '
            ).replace('\r', ' ').replace('\n', ' ')
            self._background_job_status_logical_text = logical_text
        else:
            logical_text = getattr(
                self,
                '_background_job_status_logical_text',
                current_text,
            )

        rendered_text = _wrap_console_text_for_display(
            logical_text,
            available_width,
            measure_text_width,
        )
        self._background_job_status_rendered_text = rendered_text
        if current_text != rendered_text:
            text_visual.text = rendered_text

        box_bottom = self.console_bg.center[1] + self.console_bg.height / 2.0
        text_visual.pos = (
            cfg_hud["console_text_x"],
            box_bottom + cfg_hud.get("background_job_status_gap", 8.0),
        )
        text_visual.visible = bool(logical_text)

    def set_background_job_status(self, message):
        """Show a scheduler lifecycle message without altering command input."""
        if not hasattr(self, 'background_job_status_text'):
            return
        self.background_job_status_text.text = display_text(message)
        self.update_background_job_status_layout()
        self.canvas.update()

    def clear_background_job_status(self):
        """Hide the previous scheduler status when a new command is opened."""
        if not hasattr(self, 'background_job_status_text'):
            return
        self._background_job_status_logical_text = ""
        self._background_job_status_rendered_text = ""
        self.background_job_status_text.text = ""
        self.background_job_status_text.visible = False
        self.canvas.update()

    def load_and_simulate(self):
            """
            Loads layout. Saves original headers to cache, but uses simplified headers in memory.
            """
            if not os.path.exists(cfg.SAVED_LAYOUT_DIR):
                os.makedirs(cfg.SAVED_LAYOUT_DIR)
                
            # --- Resolve Path ---
            cache_path = resolve_selected_cache(cfg)
            print(f"Target Cache File: {cache_path}")
            if not os.path.exists(cache_path):
                raise RuntimeError(
                    f"Selected cache file does not exist: {cache_path}. "
                    "Please generate the layout cache first using EMAPSSN_Config or Layout_Cache_Generator.py."
                )
            cache_mode = getattr(cfg, 'TARGET_CACHE_MODE', 'existing')

            selected_fasta_path = cfg.NODE_FASTA_FILE
            self._selected_fasta_records = _load_selected_fasta_records(selected_fasta_path)
            self.sequences_map = _build_sequence_lookup(self._selected_fasta_records)
            selected_fasta_headers = [header for header, _ in self._selected_fasta_records]
            current_manifest = cache_manifest.build_manifest_for_files(
                selected_fasta_path,
                cfg.INPUT_HDF5,
                umap_mode=cfg.UMAP_MODE,
                layout_method=getattr(cfg, 'LAYOUT_METHOD', None) or 'umap',
                layout_dimensions=2,
            )
            stored_manifest = cache_manifest.read_manifest(
                os.path.dirname(cache_path), current_manifest["compatibility"]
            )
            self.cache_manifest = stored_manifest
            self.cache_manifest_id = stored_manifest["manifest_id"]
            self.layout_cache_dir = os.path.dirname(cache_path)
            cfg.CACHE_MANIFEST_ID = self.cache_manifest_id

            network_metadata = cache_manifest.validate_network_schema(cfg.INPUT_HDF5)
            cfg.INPUT_IS_EVALUE = network_metadata.network_type == "blast"
            network_label = cache_manifest.network_name_label(cfg.INPUT_HDF5)

            raw_loaded = False

            # --- Try Loading Cache ---
            if cache_mode == 'existing':
                if not os.path.exists(cache_path):
                    raise RuntimeError(f"Selected cache file does not exist: {cache_path}")
                print(f"--- Found Cached Layout! ---")
                try:
                    import json
                    with h5py.File(cache_path, "r") as hf:
                        saved_session_config = cache_manifest.read_cache_session_config(hf)

                        # When launching without an explicit SSN filter on cfg, inherit from the cache's session config.
                        if (
                            not bool(getattr(cfg, 'UMAP_MODE', False))
                            and getattr(cfg, 'TOP_EDGE_PERCENT', None) is None
                            and getattr(cfg, 'SIMILARITY_THRESHOLD', None) is None
                            and isinstance(saved_session_config, dict)
                        ):
                            if saved_session_config.get("top_edge_percent") is not None:
                                cfg.TOP_EDGE_PERCENT = float(saved_session_config["top_edge_percent"])
                                cfg.SIMILARITY_THRESHOLD = None
                            elif saved_session_config.get("similarity_threshold") is not None:
                                cfg.SIMILARITY_THRESHOLD = float(saved_session_config["similarity_threshold"])

                        configured_top_edge_percent = getattr(cfg, 'TOP_EDGE_PERCENT', None)
                        if isinstance(configured_top_edge_percent, str):
                            configured_top_edge_percent = (
                                None
                                if configured_top_edge_percent.strip().lower() in {"", "none"}
                                else float(configured_top_edge_percent)
                            )
                        configured_similarity_threshold = (
                            None
                            if (bool(getattr(cfg, 'UMAP_MODE', False)) or configured_top_edge_percent is not None)
                            else getattr(cfg, 'SIMILARITY_THRESHOLD', None)
                        )
                        if isinstance(configured_similarity_threshold, str):
                            configured_similarity_threshold = (
                                None
                                if configured_similarity_threshold.strip().lower() in {"", "none"}
                                else float(configured_similarity_threshold)
                            )

                        edge_overridden = edge_settings_differ_from_session(
                            saved_session_config, cfg, network_type=network_metadata.network_type
                        )
                        self._edge_settings_overridden = bool(edge_overridden)

                        expected_headers = None
                        expected_edges = None
                        expected_edge_scores = None
                        used_cached_edges = False
                        if not edge_overridden and "connectivity" in hf and "edge_scores" in hf:
                            with h5py.File(cfg.INPUT_HDF5, "r") as raw_data:
                                expected_headers = filter_network_headers(raw_data, selected_fasta_headers)
                            cached_edges = read_cached_edges(hf, len(expected_headers))
                            if cached_edges is not None:
                                expected_edges, expected_edge_scores = cached_edges
                                used_cached_edges = True
                                if (
                                    configured_top_edge_percent is not None
                                    and getattr(cfg, 'SIMILARITY_THRESHOLD', None) is None
                                    and len(expected_edge_scores) > 0
                                ):
                                    cfg.SIMILARITY_THRESHOLD = float(np.min(expected_edge_scores))
                        if not used_cached_edges:
                            with h5py.File(cfg.INPUT_HDF5, "r") as raw_data:
                                expected_headers, expected_edges, expected_edge_scores = prepare_network(
                                    raw_data, settings=cfg, selected_fasta_headers=selected_fasta_headers,
                                )

                        raw_headers = hf["headers"][:]
                        self.full_headers = [h.decode('utf-8') if isinstance(h, bytes) else h for h in raw_headers]
                        self.pos = hf["positions"][:].astype(np.float32)

                        cache_manifest.validate_cache_hdf5(
                            hf, expected_headers, self.cache_manifest_id
                        )
                        from utilities.Cache_Metadata import validate_cache_provenance
                        raw_provenance = validate_cache_provenance(
                            hf.attrs, self.cache_manifest_id
                        )
                        launch_override_params = {
                            key: getattr(cfg, key)
                            for key in (
                                "UMAP_NEIGHBORS",
                                "UMAP_MIN_DIST",
                                "PACMAP_NEIGHBORS",
                                "BOX_SCALE",
                                "PACKING_PADDING",
                                "MAX_FORCE_LIMIT",
                                "MAX_TOTAL_REPULSION_FORCE",
                                *cache_manifest.SESSION_PHYSICS_KEYS,
                            )
                            if hasattr(cfg, key)
                        }
                        launch_override_params["TOP_EDGE_PERCENT"] = configured_top_edge_percent
                        launch_override_params["SIMILARITY_THRESHOLD"] = configured_similarity_threshold
                        self._cache_provenance = apply_provenance_overrides(
                            raw_provenance, launch_override_params
                        )

                        self.n_nodes = len(self.full_headers)

                        if "colors" in hf: self.current_colors = hf["colors"][:]
                        if "default_color_mask" in hf:
                            raw_default_mask = np.asarray(hf["default_color_mask"][:], dtype=bool)
                            if raw_default_mask.ndim == 1 and len(raw_default_mask) == self.n_nodes:
                                self.default_color_mask = raw_default_mask.copy()
                        if "sizes" in hf:
                            self.current_sizes = hf["sizes"][:].astype(np.float32)
                            # Sync/Rescale cached sizes with current cfg.NODE_SIZE
                            old_base = hf.attrs.get("base_node_size", None)
                            if old_base is not None:
                                try:
                                    old_base = float(old_base)
                                    new_base = float(cfg.NODE_SIZE)
                                    if old_base > 0 and old_base != new_base:
                                        self.current_sizes = self.current_sizes * (new_base / old_base)
                                except Exception as e:
                                    print(f"Warning: Failed to rescale cached node sizes: {e}")
                            else:
                                # Backward compatibility: if all sizes are uniform, overwrite with current cfg.NODE_SIZE
                                if len(self.current_sizes) > 0:
                                    first_val = self.current_sizes[0]
                                    if np.allclose(self.current_sizes, first_val):
                                        self.current_sizes.fill(cfg.NODE_SIZE)
                                    else:
                                        # Rescale assuming old base was 10.0
                                        new_base = float(cfg.NODE_SIZE)
                                        self.current_sizes = self.current_sizes * (new_base / 10.0)
                        if "shapes" in hf:
                            raw_shapes = hf["shapes"][:]
                            self.current_shapes = np.array([s.decode('utf-8') if isinstance(s, bytes) else s for s in raw_shapes], dtype=object)
                        if "visible_mask" in hf: self.visible_mask = hf["visible_mask"][:]
                        if "node_render_order" in hf:
                            self.node_render_order = cache_manifest.validate_node_render_order(
                                hf["node_render_order"][:], self.n_nodes
                            ).copy()
                        if "cluster_labels" in hf: self.cluster_labels = hf["cluster_labels"][:]

                        # --- Load Metadata from Cache ---
                        self.metadata = {}
                        if "metadata" in hf:
                            meta_group = hf["metadata"]
                            for prop_name in meta_group.keys():
                                ds = meta_group[prop_name]
                                prop_type = ds.attrs.get("type", "text")
                                raw_vals = ds[:]
                                if prop_type == "number":
                                    values = raw_vals.astype(np.float64)
                                else:
                                    values = np.array([v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in raw_vals], dtype=object)
                                self.metadata[prop_name] = {
                                    "type": prop_type,
                                    "values": values
                                }

                        # --- Load Custom Dynamic Attributes from Cache (Root Level) ---
                        if not hasattr(self, '_cacheable_attrs'):
                            self._cacheable_attrs = set()

                        # Register manually configured attributes
                        for attr_name in CUSTOM_ATTRIBUTES_INIT.keys():
                            self._cacheable_attrs.add(attr_name)

                        # Scan root-level keys for any non-core custom datasets
                        CORE_DATASETS = {
                            "headers", "positions", "colors", "default_color_mask", "sizes", "shapes",
                            "visible_mask", "cluster_labels", "group_labels", "metadata",
                            "connectivity", "edge_scores", "node_render_order"
                        }
                        # A cache is a file people share: a dataset only ever adds a custom attribute, and one
                        # whose name is not a plain public name or is the Viewer's own is skipped.
                        ignored_datasets = []
                        for key in hf.keys():
                            if key not in CORE_DATASETS:
                                ds = hf[key]
                                problem = self._custom_dataset_problem(key, ds)
                                if problem:
                                    ignored_datasets.append(f"{_quoted_for_log(key)} ({problem})")
                                    continue
                                if "is_json" in ds.attrs and ds.attrs["is_json"]:
                                    raw_val = ds[()]
                                    if isinstance(raw_val, bytes):
                                        raw_val = raw_val.decode('utf-8')
                                    setattr(self, key, json.loads(raw_val))
                                else:
                                    setattr(self, key, ds[:])
                                self._cacheable_attrs.add(key)
                        if ignored_datasets:
                            print("Warning: ignoring extra datasets of the cache: " + "; ".join(ignored_datasets) + ".")

                        # --- Safely decode strings/bytes ---
                        if "group_labels" in hf:
                            gl_data = hf["group_labels"][()]
                            if isinstance(gl_data, bytes):
                                gl_data = gl_data.decode('utf-8')
                            self.group_labels = [set(g) for g in json.loads(gl_data)]

                        if "last_cluster_params" in hf.attrs:
                            val = hf.attrs["last_cluster_params"]
                            if isinstance(val, bytes): val = val.decode('utf-8')
                            if isinstance(val, str) and val.startswith('['):
                                self.last_cluster_params = tuple(json.loads(val))
                            else:
                                self.last_cluster_params = tuple(val)

                        if "last_cluster_cutoff" in hf.attrs:
                            raw_cut = hf.attrs["last_cluster_cutoff"]
                            if isinstance(raw_cut, bytes):
                                raw_cut = raw_cut.decode('utf-8')
                            try:
                                parsed_cut = json.loads(raw_cut) if isinstance(raw_cut, str) else raw_cut
                                self.last_cluster_cutoff = parsed_cut if isinstance(parsed_cut, dict) else None
                            except Exception:
                                self.last_cluster_cutoff = None

                        saved_slider_state = {}
                        if "saved_slider_cutoff_active" in hf.attrs:
                            try:
                                saved_slider_state["active"] = bool(hf.attrs["saved_slider_cutoff_active"])
                            except Exception:
                                pass
                        if "saved_slider_threshold" in hf.attrs:
                            try:
                                val = float(hf.attrs["saved_slider_threshold"])
                                if math.isfinite(val):
                                    saved_slider_state["threshold"] = val
                            except (TypeError, ValueError):
                                pass
                        if "saved_slider_percent" in hf.attrs:
                            try:
                                val = float(hf.attrs["saved_slider_percent"])
                                if math.isfinite(val):
                                    saved_slider_state["percent"] = val
                            except (TypeError, ValueError):
                                pass
                        self._saved_slider_state = None if edge_overridden else (saved_slider_state or None)

                    # Shared folder-level metadata.h5 takes precedence over the snapshot's
                    # embedded metadata group so every saved layout in the folder sees the
                    # latest metadata edits (falls back transparently when absent/invalid).
                    folder_metadata = Metadata_Core.read_folder_metadata(
                        self.layout_cache_dir,
                        self.full_headers,
                        expected_manifest_id=self.cache_manifest_id,
                    )
                    if folder_metadata is not None:
                        self.metadata = folder_metadata

                    self.edges = expected_edges.astype(np.int32, copy=False)
                    self.edge_scores = expected_edge_scores.astype(np.float32, copy=False)

                    # Record the active self-describing session config for `save` and inspection.
                    effective_layout_params = json.loads(
                        self._cache_provenance["layout_compatibility_json"]
                    )
                    base_physics = (
                        saved_session_config.get("physics")
                        if isinstance(saved_session_config, dict) and isinstance(saved_session_config.get("physics"), dict)
                        else {}
                    )
                    active_physics = {}
                    for key in cache_manifest.SESSION_PHYSICS_KEYS:
                        if hasattr(cfg, key):
                            active_physics[key] = getattr(cfg, key)
                        elif key in effective_layout_params:
                            active_physics[key] = effective_layout_params[key]
                        elif key in base_physics:
                            active_physics[key] = base_physics[key]
                    project_root = getattr(cfg, 'PROJECT_ROOT', None) or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

                    def _session_path(val, default_dir_key=None):
                        return portable_session_path(
                            val,
                            directories=cfg,
                            project_root=project_root,
                            default_dir_key=default_dir_key,
                        )

                    self._session_config = cache_manifest.build_session_config(
                        layout_dimensions=int(self.pos.shape[1]) if self.pos.ndim == 2 else 2,
                        layout_method=getattr(cfg, 'LAYOUT_METHOD', 'umap') or 'umap',
                        umap_mode=bool(getattr(cfg, 'UMAP_MODE', False)),
                        network_file=_session_path(cfg.INPUT_HDF5, "HDF5_DIR"),
                        network_sha256=self.cache_manifest["compatibility"]["network_sha256"],
                        network_label=network_label,
                        network_type=network_metadata.network_type,
                        score_kind=network_metadata.score_kind,
                        msa_file=_session_path(getattr(cfg, 'MSA_FILE', ''), "MSA_DIR"),
                        embedding_file=_session_path(getattr(cfg, 'EMBED_FILE', ''), "EMBED_DIR"),
                        alignment_score=getattr(cfg, 'ALIGNMENT_SCORE', None),
                        normalization=getattr(cfg, 'NORM_MODE', None),
                        alignment_reference_id=getattr(self, 'active_reference', getattr(cfg, 'ALIGNMENT_REFERENCE', '')),
                        alignment_offset=getattr(self, 'alignment_offset', getattr(cfg, 'ALIGNMENT_OFFSET', 0)),
                        top_edge_percent=configured_top_edge_percent,
                        similarity_threshold=configured_similarity_threshold,
                        min_occupancy_percent=getattr(cfg, 'FILTER_MIN_OCCUPANCY', 10.0),
                        umap_neighbors=getattr(cfg, 'UMAP_NEIGHBORS', 15),
                        umap_min_dist=getattr(cfg, 'UMAP_MIN_DIST', 0.1),
                        pacmap_neighbors=getattr(cfg, 'PACMAP_NEIGHBORS', 10),
                        physics=active_physics,
                        node_count=self.n_nodes,
                        edge_count=int(len(self.edges)),
                        has_clusters=getattr(self, 'cluster_labels', None) is not None,
                        has_groups=any(bool(g) for g in getattr(self, 'group_labels', ()) or ()),
                    )

                    loaded_phys = (
                        self._session_config.get("physics")
                        if isinstance(self._session_config, dict)
                        else None
                    )
                    if isinstance(loaded_phys, dict) and loaded_phys:
                        self._cache_loaded_physics = dict(loaded_phys)
                        self._active_physics_profile = CACHE_LOADED_PROFILE

                    base_box = np.sqrt(self.n_nodes) * 2.5 + 5.0
                    self.box_limit = base_box * cfg.BOX_SCALE

                    raw_loaded = True

                except Exception as e:
                    raise RuntimeError(
                        f"Selected cache is incompatible or invalid: {e}. "
                        "Choose '(New Layout Cache)' in EMAP-SSN Configuration."
                    ) from e

            if not raw_loaded:
                raise RuntimeError(
                    f"Selected cache could not be loaded: {cache_path}. "
                    "Please regenerate the layout cache using EMAPSSN_Config or Layout_Cache_Generator.py."
                )

            self._init_colors()
            # Index the topology now that the layout has arrived, so the first
            # selection does not pay for the build.
            self._adjacency_index()

    def _custom_dataset_problem(self, key, dataset):
        """Why the root dataset ``key`` of a layout cache may not become a custom attribute of this Viewer, or None.

        It may when it is a dataset with a plain public name (an identifier that does not start with "_") that is
        one of CUSTOM_ATTRIBUTES_INIT, one already registered as cacheable, or a name that neither this instance
        nor its class has: a cache never replaces a method or the Viewer's own state.
        """
        if not isinstance(dataset, h5py.Dataset):
            return "not a dataset"
        if not key.isidentifier() or key.startswith('_'):
            return "not a plain public name"
        if key in CUSTOM_ATTRIBUTES_INIT or key in self._cacheable_attrs:
            return None
        if key in vars(self) or hasattr(type(self), key):
            return "the Viewer already has that name"
        return None

    def _init_colors(self):
        import matplotlib.colors as mcolors
        
        n_rgba = mcolors.to_rgba(self._viewer_color("INITIAL_NODE_COLOR"))
        self._resolved_initial_node_rgb = np.asarray(n_rgba[:3], dtype=np.float32)
        self._node_size_base = float(getattr(cfg, "NODE_SIZE", 10) or 10)
        loaded_colors = hasattr(self, 'current_colors')
        # Only initialize if they weren't loaded from the cache
        if not loaded_colors:
            self.current_colors = np.tile(n_rgba, (self.n_nodes, 1)).astype(np.float32)
        loaded_default_mask = (
            getattr(self, 'default_color_mask', None) is not None
            and len(self.default_color_mask) == self.n_nodes
        )
        if loaded_default_mask:
            self.default_color_mask = np.asarray(self.default_color_mask, dtype=bool).copy()
            if loaded_colors and np.any(self.default_color_mask):
                self.current_colors[self.default_color_mask, :3] = self._resolved_initial_node_rgb
        elif loaded_colors:
            self.default_color_mask = np.all(
                np.abs(
                    np.asarray(self.current_colors[:, :3], dtype=np.float32)
                    - self._resolved_initial_node_rgb
                ) <= 1e-5,
                axis=1,
            ).astype(bool, copy=False)
        else:
            self.default_color_mask = np.ones(self.n_nodes, dtype=bool)
        if not hasattr(self, 'current_sizes'): self.current_sizes = np.full(self.n_nodes, cfg.NODE_SIZE, dtype=np.float32)
        if not hasattr(self, 'current_shapes'):
            self.current_shapes = np.empty(self.n_nodes, dtype=object)
            self.current_shapes[:] = 'disc'
        if not hasattr(self, 'visible_mask'): self.visible_mask = np.ones(self.n_nodes, dtype=bool)
        if not hasattr(self, 'node_render_order'):
            self.node_render_order = np.arange(self.n_nodes, dtype=np.int32)
        if not hasattr(self, 'redo_stack'): self.redo_stack = []
        if not hasattr(self, 'selected_indices'): self.selected_indices = []
        if not hasattr(self, 'cluster_labels'): self.cluster_labels = None
        if not hasattr(self, 'group_labels'): self.group_labels = [set() for _ in range(self.n_nodes)]
        if not hasattr(self, 'metadata'): self.metadata = {}
        
        # Layout generation writes the initial metadata group, so the viewer only
        # orders what the cache provides.  "Length" is the first property.
        if self.metadata and "Length" in self.metadata:
            ordered_metadata = {"Length": self.metadata["Length"]}
            for k, v in self.metadata.items():
                if k != "Length":
                    ordered_metadata[k] = v
            self.metadata = ordered_metadata
            
        # Initialize Dynamic Registry
        if not hasattr(self, '_cacheable_attrs'):
            self._cacheable_attrs = set()
            
        # Initialize manual custom attributes from the top-level section
        for attr_name, default_val in CUSTOM_ATTRIBUTES_INIT.items():
            if not hasattr(self, attr_name):
                setattr(self, attr_name, default_val)
            self._cacheable_attrs.add(attr_name)

    def _get_current_state(self, share_with=None):
        """Helper to package the entire visual and spatial state.

        The state is a history entry, and nothing may change what it holds
        afterwards: its arrays are read-only copies, and its groups a
        _GroupLabelsSnapshot. ``share_with``, an earlier full-state entry,
        lends the new entry each array (and the groups) that has not changed
        since that entry was taken; see _history_copy.
        """
        previous = share_with if isinstance(share_with, dict) else {}
        previous_metadata = previous.get('metadata')
        if not isinstance(previous_metadata, dict):
            previous_metadata = {}

        def previous_values(name):
            entry = previous_metadata.get(name)
            return entry.get('values') if isinstance(entry, dict) else None

        return {
            'pos': _history_copy(self.pos, previous.get('pos')) if hasattr(self, 'pos') else None,
            'visible_mask': _history_copy(self.visible_mask, previous.get('visible_mask')) if hasattr(self, 'visible_mask') else None,
            'colors': _history_copy(self.current_colors, previous.get('colors')) if hasattr(self, 'current_colors') else None,
            'default_color_mask': _history_copy(self.default_color_mask, previous.get('default_color_mask')) if getattr(self, 'default_color_mask', None) is not None else None,
            'sizes': _history_copy(self.current_sizes, previous.get('sizes')) if hasattr(self, 'current_sizes') else None,
            'shapes': _history_copy(self.current_shapes, previous.get('shapes')) if hasattr(self, 'current_shapes') else None,
            'node_render_order': _history_copy(self.node_render_order, previous.get('node_render_order')) if hasattr(self, 'node_render_order') else None,
            'clusters': _history_copy(self.cluster_labels, previous.get('clusters')) if getattr(self, 'cluster_labels', None) is not None else None,
            'groups': _GroupLabelsSnapshot.capture(self.group_labels, previous.get('groups')) if getattr(self, 'group_labels', None) is not None else None,
            'last_cluster_params': self.last_cluster_params if getattr(self, 'last_cluster_params', None) is not None else None,
            'last_cluster_cutoff': dict(self.last_cluster_cutoff) if isinstance(getattr(self, 'last_cluster_cutoff', None), dict) else None,
            'metadata': {k: {'type': v['type'], 'values': _history_copy(v['values'], previous_values(k))} for k, v in self.metadata.items()} if getattr(self, 'metadata', None) else {},
            # Just the name of the property the metadata HUD displays, which `spectrum` and `meta show` set.
            'meta_display_prop': getattr(self, 'meta_display_prop', None),
            '_custom_data': self._get_custom_attributes_snapshot(previous.get('_custom_data'))
        }

    def _apply_state(self, state):
        """Helper to unpack a state dictionary and apply it to the viewer."""
        if state['pos'] is not None: self.pos = state['pos'].copy()
        if state['visible_mask'] is not None: self.visible_mask = state['visible_mask'].copy()
        if state['colors'] is not None: self.current_colors = state['colors'].copy()
        saved_default_mask = state.get('default_color_mask')
        if saved_default_mask is not None:
            self.default_color_mask = np.asarray(saved_default_mask, dtype=bool).copy()
            ref_rgb = getattr(self, '_resolved_initial_node_rgb', None)
            if (
                ref_rgb is not None
                and hasattr(self, 'current_colors')
                and len(self.current_colors) == len(self.default_color_mask)
                and np.any(self.default_color_mask)
            ):
                self.current_colors[self.default_color_mask, :3] = np.asarray(ref_rgb, dtype=np.float32)
        elif getattr(self, 'default_color_mask', None) is not None and state['colors'] is not None:
            ref_rgb = getattr(self, '_resolved_initial_node_rgb', None)
            if ref_rgb is not None and len(self.current_colors) == len(self.default_color_mask):
                self.default_color_mask = np.all(
                    np.abs(
                        np.asarray(self.current_colors[:, :3], dtype=np.float32)
                        - np.asarray(ref_rgb, dtype=np.float32)
                    ) <= 1e-5,
                    axis=1,
                ).astype(bool, copy=False)
        if state['sizes'] is not None: self.current_sizes = state['sizes'].copy()
        if state['shapes'] is not None: self.current_shapes = state['shapes'].copy()
        if state.get('node_render_order') is not None:
            self.node_render_order = cache_manifest.validate_node_render_order(
                state['node_render_order'], self.n_nodes
            ).copy()
        else:
            self.node_render_order = np.arange(self.n_nodes, dtype=np.int32)
        
        if state['clusters'] is not None: 
            self.cluster_labels = state['clusters'].copy()
            self.last_cluster_params = state.get('last_cluster_params')
            saved_cutoff = state.get('last_cluster_cutoff')
            self.last_cluster_cutoff = dict(saved_cutoff) if isinstance(saved_cutoff, dict) else None
        else:
            self.cluster_labels = None
            self.last_cluster_params = None
            self.last_cluster_cutoff = None

        groups = state.get('groups')
        if isinstance(groups, _GroupLabelsSnapshot):
            self.group_labels = groups.to_list()
        elif groups is not None:
            # A list of sets, as states saved before _GroupLabelsSnapshot held.
            self.group_labels = [g.copy() for g in groups]
        else:
            self.group_labels = [set() for _ in range(self.n_nodes)]
            
        if state.get('metadata') is not None:
            self.metadata = {k: {'type': v['type'], 'values': v['values'].copy()} for k, v in state['metadata'].items()}
        else:
            self.metadata = {}
            
        if '_custom_data' in state and state['_custom_data'] is not None:
            self._apply_custom_attributes_snapshot(state['_custom_data'])

        # The HUD follows the property the restored state displayed; the redraw
        # of its value comes with the undo or redo that called this.
        if 'meta_display_prop' in state and state['meta_display_prop'] != getattr(self, 'meta_display_prop', None):
            self._restore_metadata_hud_property(state['meta_display_prop'])

        # Clean up any active selections if those nodes are now hidden in this restored state
        if hasattr(self, 'selected_indices'):
            self.selected_indices = [i for i in self.selected_indices if self.visible_mask[i]]
            
        self.update_selection_visual()
        self.update_edges()

    def _get_custom_attributes_snapshot(self, share_with=None):
        """Copy the cacheable attributes undo restores. An array may be the one
        ``share_with``, an earlier entry's custom data, holds (see
        _history_copy); anything else is deep-copied."""
        if not getattr(self, '_cacheable_attrs', None):
            return {}
        previous = share_with if isinstance(share_with, dict) else {}
        snapshot = {}
        for attr_name in self._cacheable_attrs - UNDO_EXCLUDED_ATTRIBUTES:
            val = getattr(self, attr_name, None)
            if isinstance(val, np.ndarray):
                snapshot[attr_name] = _history_copy(val, previous.get(attr_name))
            else:
                import copy
                snapshot[attr_name] = copy.deepcopy(val)
        return snapshot

    def _apply_custom_attributes_snapshot(self, snapshot):
        if not hasattr(self, '_cacheable_attrs'):
            self._cacheable_attrs = set()
        for attr_name, val in snapshot.items():
            if attr_name in UNDO_EXCLUDED_ATTRIBUTES:
                continue
            if isinstance(val, np.ndarray):
                setattr(self, attr_name, val.copy())
            else:
                import copy
                setattr(self, attr_name, copy.deepcopy(val))
            self._cacheable_attrs.add(attr_name)

    def _append_history_entry(self, entry, refresh=True):
        """Append a full-state or compact history entry and clear redo state.

        The Undo and Redo buttons follow, unless refresh is False: the caller tells them later.
        """
        self.position_history.append(entry)
        if len(self.position_history) > 50:
            self.position_history.pop(0)
        self.redo_stack.clear()
        if refresh:
            self._refresh_history_buttons()

    def _save_metadata_cell_history(self, column, row, before, after):
        """Record one metadata cell edit without copying the full network state."""
        self._append_history_entry({
            "_history_kind": "metadata_cell",
            "column": column,
            "row": int(row),
            "before": before,
            "after": after,
        })

    def _save_metadata_column_history(self, removed_columns, hud_property=None):
        """Record deleted metadata columns and their original ordering."""
        self._append_history_entry({
            "_history_kind": "metadata_columns",
            "columns": removed_columns,
            "hud_property": hud_property,
        })

    def _set_metadata_hud_property(self, property_name):
        """Synchronize the optional clicked-node metadata HUD with history."""
        self.meta_display_prop = property_name
        display = getattr(self, "hud_displays", {}).get("meta_display")
        if display is None:
            return
        if property_name is None:
            display.hide()
            return

        node_idx = getattr(self, "selected_node_idx", None)
        entry = getattr(self, "metadata", {}).get(property_name)
        if entry is None or node_idx is None:
            display.show(f"{property_name}: -")
            return

        value = entry["values"][node_idx]
        if value is None or (
            isinstance(value, (float, np.floating)) and np.isnan(value)
        ):
            value_text = "N/A"
        else:
            value_text = str(value).strip() or "N/A"
        display.show(f"{property_name}: {value_text}")

    def _restore_metadata_hud_property(self, property_name):
        """Set the HUD's property as undo or redo restores it, unless the user closed the HUD.

        A HUD closed with `meta show off` stays closed: undo and redo may close
        it or switch the property it shows, but never reopen it. The next
        `meta show` or `spectrum` opens it again.
        """
        if (property_name is not None and getattr(self, "meta_display_prop", None) is None
                and getattr(self, "meta_display_dismissed", False)):
            return
        self._set_metadata_hud_property(property_name)

    def _apply_metadata_history_entry(self, entry, undo):
        """Apply one compact metadata history entry in either direction."""
        kind = entry.get("_history_kind")
        if kind == "metadata_cell":
            column = entry["column"]
            metadata_entry = self.metadata.get(column)
            if metadata_entry is not None:
                value = entry["before"] if undo else entry["after"]
                metadata_entry["values"][entry["row"]] = value
        elif kind == "metadata_columns":
            removed_columns = entry["columns"]
            if undo:
                restored_items = list(self.metadata.items())
                for removed in sorted(
                    removed_columns, key=lambda item: item["index"]
                ):
                    restored_entry = {
                        "type": removed["type"],
                        "values": removed["values"].copy(),
                    }
                    restored_items.insert(
                        min(removed["index"], len(restored_items)),
                        (removed["name"], restored_entry),
                    )
                self.metadata = dict(restored_items)
                if entry.get("hud_property"):
                    self._restore_metadata_hud_property(entry["hud_property"])
            else:
                for removed in removed_columns:
                    self.metadata.pop(removed["name"], None)
                if entry.get("hud_property"):
                    self._set_metadata_hud_property(None)
        else:
            raise ValueError(f"Unsupported history entry kind: {kind}")

    def _latest_full_history_state(self):
        """The newest full-state entry on the undo history, or None."""
        for entry in reversed(self.position_history):
            if not entry.get("_history_kind"):
                return entry
        return None

    def _save_state(self, refresh=True):
        """Saves current state to history and clears redo stack (refresh is as for _append_history_entry)."""
        # The newest full state is the likeliest to match: since it was taken,
        # usually just the last command's field has changed.
        self._append_history_entry(
            self._get_current_state(share_with=self._latest_full_history_state()), refresh=refresh
        )

    def _do_undo(self, announce=True):
        """Undo one step; return whether there was one.

        With announce False, as for each step of `undo N`, it neither reports
        the step nor refreshes the metadata HUD and the web pages: the command
        calls _refresh_after_history once the steps are done.
        """
        _finalize_viewer_repack(self)
        _stop_viewer_live_sim(self)
        metadata_changed = False
        if len(self.position_history) > 0:
            state = self.position_history.pop()
            if state.get("_history_kind"):
                self.redo_stack.append(state)
                self._apply_metadata_history_entry(state, undo=True)
                metadata_changed = True
            else:
                before_metadata = getattr(self, "metadata", None)
                # The current state differs from the one undo restores in
                # what the undone command changed; it shares the rest.
                self.redo_stack.append(self._get_current_state(share_with=state))
                self._apply_state(state)
                metadata_changed = not Metadata_Core.metadata_maps_equal(
                    before_metadata, getattr(self, "metadata", None)
                )
            msg = Message("Undo successful.")
            changed = True
        else:
            msg = Message("Nothing to undo.")
            changed = False
        if metadata_changed:
            if announce:
                self._folder_metadata_dirty = False
                Metadata_Core.sync_folder_metadata(self)
            else:
                self._folder_metadata_dirty = True
        self._refresh_history_buttons()
        if announce:
            Command_Engine.show_status(self, msg)
            print(msg)
            if changed:
                self._refresh_after_history()
        return changed

    def _refresh_after_history(self):
        """What follows undo or redo steps: folder metadata synced if dirty, the metadata HUD redrawn, the web pages told."""
        if getattr(self, "_folder_metadata_dirty", False):
            self._folder_metadata_dirty = False
            Metadata_Core.sync_folder_metadata(self)
        self._redraw_metadata_hud()
        self.broadcast_metadata_state()

    def _redraw_metadata_hud(self):
        """Redraw the visible `meta show` HUD for the clicked node, as undo or
        redo may have changed the value it shows."""
        display = getattr(self, "hud_displays", {}).get("meta_display")
        redraw = getattr(display, "on_node_clicked", None)
        prop = getattr(self, "meta_display_prop", None)
        node_idx = getattr(self, "selected_node_idx", None)
        if (callable(redraw) and getattr(display, "visible", False) and prop
                and node_idx is not None and prop in getattr(self, "metadata", {})):
            redraw(node_idx)

    def _do_redo(self, announce=True):
        """Redo one step; return whether there was one. announce is as for _do_undo."""
        _finalize_viewer_repack(self)
        _stop_viewer_live_sim(self)
        metadata_changed = False
        if len(self.redo_stack) > 0:
            state = self.redo_stack.pop()
            if state.get("_history_kind"):
                self.position_history.append(state)
                self._apply_metadata_history_entry(state, undo=False)
                metadata_changed = True
            else:
                before_metadata = getattr(self, "metadata", None)
                self.position_history.append(self._get_current_state(share_with=state))
                self._apply_state(state)
                metadata_changed = not Metadata_Core.metadata_maps_equal(
                    before_metadata, getattr(self, "metadata", None)
                )
            msg = Message("Redo successful.")
            changed = True
        else:
            msg = Message("Nothing to redo.")
            changed = False
        if metadata_changed:
            if announce:
                self._folder_metadata_dirty = False
                Metadata_Core.sync_folder_metadata(self)
            else:
                self._folder_metadata_dirty = True
        self._refresh_history_buttons()
        if announce:
            Command_Engine.show_status(self, msg)
            print(msg)
            if changed:
                self._refresh_after_history()
        return changed

    def _resolve_runtime_optional_input(self, raw_path, default_dir_key):
        text = str(raw_path or "").strip()
        if not text or text.lower() == "none" or os.path.isfile(text):
            return raw_path
        dirs = {
            key: getattr(cfg, key)
            for key in DIRECTORY_PROFILE_DEFAULTS
            if hasattr(cfg, key) and getattr(cfg, key) is not None
        }
        project_root = getattr(cfg, "PROJECT_ROOT", None) or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        resolved = cache_manifest.resolve_saved_input_path(
            text,
            default_dir_key=default_dir_key,
            project_root=project_root,
            directories=dirs,
        )
        if resolved and os.path.isfile(resolved):
            return resolved
        return raw_path

    def load_global_alignment(self, reuse_loaded=False):
        """
        Loads alignment using the new standalone Alignment_Manager.

        With REUSE_LOADED, the rows already loaded are kept when the MSA file
        is unchanged on disk, and only the numbering is rebuilt; `reference`
        asks for this, since a new reference changes nothing else.
        """
        import Alignment_Manager
        msa_path = self._resolve_runtime_optional_input(getattr(cfg, 'MSA_FILE', ''), "MSA_DIR")
        if msa_path and msa_path != getattr(cfg, 'MSA_FILE', ''):
            cfg.MSA_FILE = msa_path
        self.alignment = Alignment_Manager.Alignment_Manager(
            msa_path,
            full_headers=self.full_headers,
            active_reference=self.active_reference,
            alignment_offset=self.alignment_offset,
            reuse=getattr(self, 'alignment', None) if reuse_loaded else None,
        )
        # Pages that show what the alignment holds ask for it again. A viewer that cannot tell them (it has no web
        # UI) has loaded the alignment all the same.
        broadcast = getattr(self, 'broadcast_event', None)
        if broadcast is not None:
            broadcast({"type": "alignment_changed"})

    def load_embedding(self, reuse_loaded=False):
        """Match the optional embedding file's manifest to the nodes (Embedding_Manager).

        Only the manifest is read here; a command reads the per-residue rows or
        pooled vectors it needs when it runs. With REUSE_LOADED, the manifest
        already read is kept when the file is unchanged on disk.
        """
        import Embedding_Manager
        embed_path = self._resolve_runtime_optional_input(getattr(cfg, 'EMBED_FILE', ''), "EMBED_DIR")
        if embed_path and embed_path != getattr(cfg, 'EMBED_FILE', ''):
            cfg.EMBED_FILE = embed_path
        self.embedding = Embedding_Manager.Embedding_Manager(
            embed_path,
            full_headers=self.full_headers,
            sequences=getattr(self, 'sequences_map', None),
            reuse=getattr(self, 'embedding', None) if reuse_loaded else None,
        )


    def draw_network(self):
        if len(self.edges) > 0:
            edge_rgba = self._resolved_edge_rgba()

            # Sorts the edges by score once; update_edges draws them.
            self.edge_layer = ViewerEdges(
                self.view.scene, self.edges, getattr(self, 'edge_scores', None),
                self.pos, color=edge_rgba, width=cfg.EDGE_WIDTH,
                motion=MotionDetail(setting=fewer_edges_while_moving(cfg)),
            )
            self.edge_layer._applied_color = edge_rgba
        else:
            self.edge_layer = None

        # Left-click rings are interleaved into this marker visual immediately
        # before their nodes so their layer relationship remains exact.
        self.left_click_highlight = None
        self.markers = scene.visuals.Markers(parent=self.view.scene)
        self._install_point_limit_probe()
        self.update_nodes()
        
        # --- MODIFIED: Parent changed to canvas.scene ---
        self.tooltip = scene.visuals.Text(
            text="",
            color=self._viewer_color("TEXT_COLOR"),
            pos=(0, 0),
            anchor_x='left',
            face=self.vispy_ui_face,
            font_size=self._tooltip_font_size_points(),
            parent=self.canvas.scene,
        )

        # ---> NEW: Visuals for Selection Feedback <---
        self.selection_box = scene.visuals.Line(
            method='gl', parent=self.view.scene, name='selection_box',
        )
        self._color_selection_box()
        self.selection_box.visible = False
        
        self.selection_highlight = scene.visuals.Markers(parent=self.view.scene)
        # Initialize with a single dummy point so Vispy builds the internal vertex buffers
        self.selection_highlight.set_data(pos=np.array([[0.0, 0.0]], dtype=np.float32))
        self.selection_highlight.set_gl_state('translucent', depth_test=False)
        self.selection_highlight.visible = False

    def _move_dragged_nodes(self):
        """A drag move under Low Resource Mode's Update Colors After Mouse Release: the
        markers and the edges go where the nodes now are, with the colours
        update_nodes last gave them. The selection and neighbour colouring,
        and the hover pick, are worked out again on release
        (update_selection_visual)."""
        data = getattr(self, '_submitted_marker_data', None)
        order = getattr(self, '_submitted_marker_node_order', None)
        if data is None or order is None or not len(order):
            self.update_nodes()
        else:
            self.markers.set_data(pos=self.pos[order], **data)
            # Both were made for the markers' old places; release remakes them.
            self._hover_markers = None
            self._marker_picker = None
            self.canvas.update()
            self._update_hud_elements()
        self.update_edges()

    def update_selection_visual(self, broadcast=True):
        """Triggers a node update to draw selection edges and ensures the old highlight is hidden.

        broadcast=False leaves the web pages, such as the Meta Data sheet, to
        hear of the selection later, as a node drag under Low Resource Mode's
        Update Web Pages After Mouse Release does on release.
        """
        if hasattr(self, 'selection_highlight'):
            self.selection_highlight.visible = False

        self.update_nodes()
        self.update_edges()

        # Broadcast the selection change to SSE clients
        if broadcast:
            self.broadcast_event({"type": "selection_changed", "indices": self.selected_indices})
    
    def position_slider_overlay(self):
        """Lay out the slider row: the Zoom box at the right, centred on
        the row, and the threshold slider in the room left of it."""
        if hasattr(self, 'slider_overlay') and hasattr(self, 'canvas'):
            canvas_w, canvas_h = self.canvas.size
            right = canvas_w - self.hud_layout["status_x_offset"]
            box = getattr(self, 'zoom_box', None)
            box_room = 0
            if box is not None:
                box.ensurePolished()  # Measured in the stylesheet's font.
                size = box.sizeHint()
                top = _slider_row_centre(canvas_h) - size.height() / 2.0
                box.setGeometry(round(right - size.width()), round(top), size.width(), size.height())
                self._zoom_box_positioned = True
                box_room = size.width() + SLIDER_BOX_GAP
                self._sync_hidden_nodes_width(size.width())
            else:
                self._sync_hidden_nodes_width()
            hidden = getattr(self, 'hidden_text', None)
            if isinstance(hidden, HiddenNodesOverlay):
                hidden.pos = self._status_hud_position(0, (canvas_w, canvas_h))
            overlay_w = max(100, round(right - box_room - SLIDER_ROW_LEFT))
            overlay_y = canvas_h - SLIDER_ROW_HEIGHT - SLIDER_ROW_BOTTOM
            self.slider_overlay.setGeometry(SLIDER_ROW_LEFT, overlay_y, overlay_w, SLIDER_ROW_HEIGHT)
            self._place_threshold_drag_readout()
            # The info card, if open, stays above its button inside the canvas.
            button = getattr(self, 'controls_button', None)
            if button is not None and button.card_is_open():
                self.slider_overlay.layout().activate()
                button.place_card()

    def _slider_node_count(self):
        """Number of nodes in the loaded network, for theoretical max pairs N*(N-1)/2."""
        count = getattr(self, 'n_nodes', None)
        if count is not None:
            return int(count)
        headers = getattr(self, 'full_headers', None)
        if headers is not None:
            return len(headers)
        positions = getattr(self, 'pos', None)
        return len(positions) if positions is not None else 0

    def _sorted_edge_scores_for_slider(self):
        """Descending-sorted non-NaN edge scores, reusing ViewerEdges.order.scores when available."""
        order = getattr(getattr(self, 'edge_layer', None), 'order', None)
        order_scores = getattr(order, 'scores', None)
        if order_scores is not None:
            return order_scores
        raw = getattr(self, 'edge_scores', None)
        if raw is None or len(raw) == 0:
            return np.empty(0, dtype=np.float32)
        key = (id(raw), len(raw))
        cached = getattr(self, '_slider_sorted_scores_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1]
        from desktop.Viewer_Edges import _descending_order
        _, ordered = _descending_order(raw)
        self._slider_sorted_scores_cache = (key, ordered)
        return ordered

    def _threshold_for_edge_percent(self, percent):
        """Map a top-% value to the corresponding similarity/E-value score cutoff."""
        sorted_scores = self._sorted_edge_scores_for_slider()
        return percent_to_score_threshold(
            percent,
            self._slider_top_edge_percent,
            self._slider_node_count(),
            sorted_scores,
            self.min_threshold,
            self.max_threshold,
        )

    def _threshold_drag_readout_text(self):
        """Counterpart value displayed above threshold_box while dragging the slider."""
        threshold = getattr(self, 'current_slider_threshold', self.min_threshold)
        sorted_scores = self._sorted_edge_scores_for_slider()
        if getattr(self, '_slider_percent_mode', False):
            decimals = getattr(
                self, '_score_readout_decimals',
                score_scale_decimals(self.min_threshold, self.max_threshold),
            )
            percent = getattr(self, 'current_slider_percent', None)
            if len(sorted_scores) > 0:
                max_score = float(sorted_scores[0])
                if (percent is not None and percent <= 0.0) or not (sorted_scores[0] >= threshold):
                    return f"> {max_score:.{decimals}f}"
                return f"{float(threshold):.{decimals}f}"
            max_ref = float(self.max_threshold)
            if (percent is not None and percent <= 0.0) or threshold > max_ref:
                return f"> {max_ref:.{decimals}f}"
            return f"{float(threshold):.{decimals}f}"
        order = getattr(getattr(self, 'edge_layer', None), 'order', None)
        qualified = (
            order.count_at_or_above(threshold)
            if getattr(order, 'scores', None) is not None
            else None
        )
        pct = score_threshold_to_percent(
            threshold,
            self._slider_node_count(),
            sorted_scores,
            qualified_count=qualified,
        )
        return format_edge_percent(pct)

    def _place_threshold_drag_readout(self):
        """Place the drag readout centered directly above threshold_box inside the canvas."""
        readout = getattr(self, 'threshold_drag_readout', None)
        box = getattr(self, 'threshold_box', None)
        overlay = getattr(self, 'slider_overlay', None)
        canvas = getattr(self, 'canvas', None)
        if readout is None or box is None or overlay is None or canvas is None:
            return
        overlay.layout().activate()
        readout.place_above(box, canvas.size[0])

    def _update_threshold_drag_readout(self):
        """Refresh the drag readout text in place without moving or resizing."""
        readout = getattr(self, 'threshold_drag_readout', None)
        if readout is None:
            return
        readout.show_text(self._threshold_drag_readout_text())

    def _on_slider_pressed(self):
        """Show the counterpart readout above threshold_box when a slider drag begins."""
        readout = getattr(self, 'threshold_drag_readout', None)
        if readout is None:
            return
        self._update_threshold_drag_readout()
        self._place_threshold_drag_readout()
        readout.show()
        readout.raise_()

    def _update_threshold_box_cutoff_style(self):
        """Highlight threshold_box border in TOKENS['accent'] when Apply is ON and pruning edges."""
        box = getattr(self, 'threshold_box', None)
        if box is None or not hasattr(box, 'property') or not hasattr(box, 'setProperty'):
            return
        active = bool(getattr(self, 'slider_cutoff_active', False))
        pruning = False
        if active:
            snap = capture_cutoff_snapshot(self)
            pruning = snap.loaded_edge_count > 0 and snap.effective_edge_count < snap.loaded_edge_count
        desired = "true" if pruning else "false"
        if box.property("cutoffActive") != desired:
            box.setProperty("cutoffActive", desired)
            style = box.style()
            if style is not None:
                style.unpolish(box)
                style.polish(box)

    def _refresh_selection_highlights_for_cutoff(self):
        """Refresh connected-node highlights when a selection exists and connected highlighting is on."""
        selected = getattr(self, 'selected_indices', None)
        if not selected:
            return
        if not self._connected_node_identification_enabled():
            return
        updater = getattr(self, 'update_nodes', None)
        if callable(updater):
            updater()

    def _notify_cutoff_consumers(self):
        """Notify live simulation (real-time, zero delay) and Play button availability."""
        self._update_threshold_box_cutoff_style()
        sim = getattr(self, 'live_sim', None)
        if sim is not None:
            if hasattr(sim, 'notify_cutoff_changed'):
                sim.notify_cutoff_changed()
            if not sim.running:
                self._sync_simulate_button_availability()

    def set_slider_cutoff_active(self, active):
        """Toggle whether the bottom slider cutoff takes effect on analysis, highlights, and live simulation."""
        allowed = getattr(self, '_slider_cutoff_allowed', True)
        desired = bool(active) and bool(allowed)
        prev = bool(getattr(self, 'slider_cutoff_active', False))
        self.slider_cutoff_active = desired
        button = getattr(self, 'cutoff_mode_button', None)
        if button is not None:
            button.show_active(desired)
        if desired == prev:
            self._update_threshold_box_cutoff_style()
            return
        self._notify_cutoff_consumers()
        self._refresh_selection_highlights_for_cutoff()
        self._refresh_session_card()

    def effective_edges_and_scores(self, snapshot=None):
        """Return effective ``(edges, edge_scores)`` under the given (or current) cutoff snapshot."""
        if snapshot is None:
            snapshot = capture_cutoff_snapshot(self)
        edges = getattr(self, 'edges', None)
        scores = getattr(self, 'edge_scores', None)
        order = getattr(getattr(self, 'edge_layer', None), 'order', None)
        if order is not None and edges is not None and len(order) > len(edges):
            order = None
        return slice_edges_at_cutoff(
            edges,
            scores,
            snapshot.active,
            snapshot.threshold,
            edge_order=order,
        )

    def _get_or_build_msf(self):
        """Return cached ``(edge_order, msf_edges, msf_scores)`` keyed by EdgeOrder/topology."""
        from desktop.Viewer_Edges import EdgeOrder

        edges = getattr(self, 'edges', None)
        scores = getattr(self, 'edge_scores', None)
        n_nodes = self._slider_node_count()
        edge_order = getattr(getattr(self, 'edge_layer', None), 'order', None)
        if edge_order is not None and edges is not None and len(edge_order) <= len(edges):
            key = ("order", id(edge_order), len(edge_order), n_nodes)
        else:
            edge_order = None
            key = ("raw", id(edges), id(scores), 0 if edges is None else len(edges), n_nodes)
        cached = getattr(self, '_msf_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2], cached[3]
        if edge_order is None:
            edges_arr = np.empty((0, 2), dtype=np.int32) if edges is None else edges
            edge_order = EdgeOrder(edges_arr, scores)
        msf_edges, msf_scores = build_maximum_spanning_forest(
            n_nodes, edge_order.edges, edge_order.scores
        )
        self._msf_cache = (key, edge_order, msf_edges, msf_scores)
        return edge_order, msf_edges, msf_scores

    def on_slider_value_changed(self, value):
        if getattr(self, '_slider_percent_mode', False):
            percent = self.threshold_box.value_at(value)
            self.current_slider_percent = percent
            self.current_slider_threshold = self._threshold_for_edge_percent(percent)
            self.threshold_box.show_value(percent)
        else:
            self.current_slider_threshold = self.threshold_box.value_at(value)
            self.threshold_box.show_value(self.current_slider_threshold)
        self._announce_threshold()
        # Real-time live simulation cutoff & threshold-box accent border react immediately (no release wait).
        self._notify_cutoff_consumers()
        slider = getattr(self, 'slider', None)
        dragging = slider is not None and slider.isSliderDown()
        if dragging:
            self._update_threshold_drag_readout()
        # Under Low Resource Mode's Update Colors After Mouse Release a drag shows the
        # threshold as it goes and redraws the edges (and active-cutoff highlights) once, when let go
        # (_on_slider_released).
        if low_resource_drawing(cfg) and dragging:
            return
        self.update_edges()
        if getattr(self, 'slider_cutoff_active', False):
            self._refresh_selection_highlights_for_cutoff()

    def _on_slider_released(self):
        """Hide the drag readout and, under Update Colors After Mouse Release, redraw the edges."""
        readout = getattr(self, 'threshold_drag_readout', None)
        if readout is not None:
            readout.hide()
        if low_resource_drawing(cfg):
            self.update_edges()
            if getattr(self, 'slider_cutoff_active', False):
                self._refresh_selection_highlights_for_cutoff()

    def _announce_threshold(self):
        """Tell the web pages what the threshold is now (the generic threshold_changed event; one per burst of changes)."""
        announcer = getattr(self, '_threshold_announcer', None)
        if announcer is None:
            announcer = self._threshold_announcer = ThresholdAnnouncer(self)
        announcer.changed(self.current_slider_threshold)

    def _set_threshold_from_box(self, threshold):
        """Draw the edges for a threshold (or top-%) set in the box, and move the slider to it."""
        if getattr(self, '_slider_percent_mode', False):
            percent = float(threshold)
            self.current_slider_percent = percent
            self.current_slider_threshold = self._threshold_for_edge_percent(percent)
            shown = percent
        else:
            self.current_slider_threshold = threshold
            shown = threshold
        blocked = self.slider.blockSignals(True)
        try:
            self.slider.setValue(self.threshold_box.position_of(shown))
        finally:
            self.slider.blockSignals(blocked)
        self.threshold_box.show_value(shown)  # What Esc puts back.
        self._announce_threshold()
        self._notify_cutoff_consumers()
        self.update_edges()
        if getattr(self, 'slider_cutoff_active', False):
            self._refresh_selection_highlights_for_cutoff()

    def update_edges(self):
        from Viewer_Visual_State import edge_stages, edges_follow_selection
        edge_layer = getattr(self, 'edge_layer', None)
        if edge_layer is None:
            self._refresh_session_card()
            return
        edge_rgba = self._resolved_edge_rgba()
        visual = getattr(edge_layer, 'visual', None)
        if visual is not None:
            if hasattr(visual, 'set_color'):
                if getattr(visual, '_color', None) != edge_rgba:
                    visual.set_color(edge_rgba)
            elif hasattr(visual, 'set_data'):
                if getattr(edge_layer, '_applied_color', None) != edge_rgba:
                    visual.set_data(color=edge_rgba)
                    edge_layer._applied_color = edge_rgba
        # The edge layer re-sends only what changed: the node positions (a
        # small texture), the visible edges, or the selection's edge list. A
        # threshold change only changes how many score-sorted edges it draws,
        # and, under Edge Opacity's Auto switch, what opacity each one has.
        edge_layer.set_opacity_by_score(edge_opacity_follows_score(cfg))
        if edges_follow_selection(self, cfg):
            active_edges, _ = edge_stages(self, cfg, cache=True)
            drawn = edge_layer.show_edges(self.pos, active_edges)
        else:
            threshold = getattr(
                self, 'current_slider_threshold',
                getattr(cfg, 'SIMILARITY_THRESHOLD', 0.0),
            )
            drawn = edge_layer.show_threshold(
                self.pos, getattr(self, 'visible_mask', None), threshold,
            )
        edge_layer.visible = drawn > 0
        self._refresh_session_card()

    def _normalize_render_order_targets(self, indices, verb):
        """Return unique in-range node indices from a bool mask or integer iterable."""
        if isinstance(indices, np.ndarray):
            values = indices
        elif isinstance(indices, (list, tuple)):
            values = np.asarray(indices)
        else:
            values = np.asarray(list(indices))

        if values.dtype == np.bool_:
            if values.ndim != 1 or len(values) != self.n_nodes:
                raise ValueError(f"Node {verb} mask must match the node count.")
            targets = np.flatnonzero(values)
        else:
            targets = values.astype(np.int64, copy=False).reshape(-1)

        targets = np.unique(targets)
        if targets.size == 0:
            return targets
        if np.any(targets < 0) or np.any(targets >= self.n_nodes):
            raise ValueError(f"Node {verb} indices are outside the network.")
        return targets

    def promote_nodes(self, indices):
        """Move one node group to the front (top) of the persistent render order, preserving relative order."""
        promoted = self._normalize_render_order_targets(indices, "promotion")
        if promoted.size == 0:
            return False

        current_order = getattr(self, 'node_render_order', None)
        if current_order is None:
            current_order = np.arange(self.n_nodes, dtype=np.int32)
        else:
            current_order = cache_manifest.validate_node_render_order(
                current_order, self.n_nodes
            )

        present = np.zeros(self.n_nodes, dtype=bool)
        present[promoted] = True
        move_mask = present[current_order]
        new_order = np.concatenate(
            (current_order[~move_mask], current_order[move_mask])
        ).astype(np.int32, copy=False)
        changed = not np.array_equal(new_order, current_order)
        if changed or getattr(self, 'node_render_order', None) is None:
            self.node_render_order = new_order
        return changed

    def demote_nodes(self, indices):
        """Move one node group to the back (bottom) of the persistent render order, preserving relative order."""
        demoted = self._normalize_render_order_targets(indices, "demotion")
        if demoted.size == 0:
            return False

        current_order = getattr(self, 'node_render_order', None)
        if current_order is None:
            current_order = np.arange(self.n_nodes, dtype=np.int32)
        else:
            current_order = cache_manifest.validate_node_render_order(
                current_order, self.n_nodes
            )

        present = np.zeros(self.n_nodes, dtype=bool)
        present[demoted] = True
        move_mask = present[current_order]
        new_order = np.concatenate(
            (current_order[move_mask], current_order[~move_mask])
        ).astype(np.int32, copy=False)
        changed = not np.array_equal(new_order, current_order)
        if changed or getattr(self, 'node_render_order', None) is None:
            self.node_render_order = new_order
        return changed

    def _valid_node_indices(self, values):
        """Return unique in-range node indices as an ascending array."""
        if values is None:
            return np.empty(0, dtype=np.int32)
        array = np.asarray(list(values) if isinstance(values, set) else values)
        if array.size == 0:
            return np.empty(0, dtype=np.int32)
        indices = array.astype(np.int64, copy=False).reshape(-1)
        indices = indices[(indices >= 0) & (indices < self.n_nodes)]
        if indices.size <= 1:
            return indices.astype(np.int32, copy=False)
        if indices.size <= 256 and self.n_nodes > 4096:
            return np.unique(indices).astype(np.int32, copy=False)
        # A presence mask sorts and deduplicates in one pass over the nodes;
        # np.unique hashes or sorts, which costs more for a large selection.
        present = np.zeros(self.n_nodes, dtype=bool)
        present[indices] = True
        return np.flatnonzero(present).astype(np.int32, copy=False)

    def _selected_node_indices(self):
        """Return command and box-selected node indices."""
        return self._valid_node_indices(getattr(self, 'selected_indices', None))

    def _left_click_node_indices(self):
        """Return ordinary and metadata-driven left-click highlights."""
        highlight_parts = []
        highlighted = self._valid_node_indices(
            getattr(self, 'left_click_highlight_indices', None)
        )
        if len(highlighted):
            highlight_parts.append(highlighted)

        clicked_index = getattr(self, 'selected_node_idx', None)
        if clicked_index is not None:
            highlight_parts.append(np.array([clicked_index], dtype=np.int64))

        if not highlight_parts:
            return np.empty(0, dtype=np.int32)
        return self._valid_node_indices(np.concatenate(highlight_parts))

    def _connected_node_identification_enabled(self, boundary_rgba=None, connected_rgba=None):
        """Return whether connected-node border and ordering work is enabled."""
        import matplotlib.colors as mcolors

        if boundary_rgba is None:
            boundary_rgba = mcolors.to_rgba(_resolve_for_viewer(self, "NODE_BOUNDARY_COLOR"))
        if connected_rgba is None:
            connected_rgba = mcolors.to_rgba(_resolve_for_viewer(self, "CONNECTED_NODE_COLOR"))
        return tuple(boundary_rgba) != tuple(connected_rgba)

    def _ranked_adjacency_index(self):
        """Return the cached rank-sorted CSR ``(indptr, indices, ranks, sorted_scores)``.

        Built once per topology (reusing ``edge_layer.order`` when available) so
        cutoff changes slice neighbour prefixes in O(log degree) without ever
        rebuilding the CSR.
        """
        edges = getattr(self, 'edges', None)
        edge_scores = getattr(self, 'edge_scores', None)
        edge_order = getattr(getattr(self, 'edge_layer', None), 'order', None)
        if edge_order is not None and edges is not None and len(edge_order) > len(edges):
            edge_order = None
        cached = getattr(self, '_adjacency_index_cache', None)
        if (
            cached is not None
            and cached[0] is edges
            and cached[1] is edge_scores
            and cached[2] is edge_order
        ):
            return cached[3], cached[4], cached[5], cached[6]
        indptr, indices, ranks, sorted_scores = _build_adjacency_index(
            edges, self.n_nodes, edge_scores=edge_scores, edge_order=edge_order
        )
        self._adjacency_index_cache = (
            edges, edge_scores, edge_order, indptr, indices, ranks, sorted_scores
        )
        return indptr, indices, ranks, sorted_scores

    def _adjacency_index(self):
        """Return the CSR adjacency index ``(indptr, indices)`` over the loaded topology."""
        ranked = getattr(self, '_ranked_adjacency_index', None)
        if callable(ranked):
            indptr, indices, _ranks, _scores = ranked()
        else:
            indptr, indices, _ranks, _scores = MainViewer._ranked_adjacency_index(self)
        return indptr, indices

    def _effective_edge_rank_limit(self):
        """Active edge count in rank order when Apply is ON, or None in display-only mode."""
        if not getattr(self, 'slider_cutoff_active', False):
            return None
        threshold = getattr(self, 'current_slider_threshold', None)
        if threshold is None:
            return None
        edges = getattr(self, 'edges', None)
        if edges is None or len(edges) == 0:
            return 0
        edge_order = getattr(getattr(self, 'edge_layer', None), 'order', None)
        if edge_order is not None and getattr(edge_order, 'scores', None) is not None and len(edge_order) <= len(edges):
            return int(edge_order.count_at_or_above(threshold))
        _, _, _, sorted_scores = self._ranked_adjacency_index()
        if sorted_scores is not None:
            return int(count_scores_at_or_above(sorted_scores, threshold))
        return len(edges)

    def _connected_to_selected_indices(self, selected):
        """Return nodes adjacent to selected nodes under the effective topology.

        When the SSN ``Apply`` cutoff switch is OFF (default), uses all loaded
        edges; when ON, filters neighbours to edges with ``score >= threshold``
        via O(log degree) prefix slicing on the rank-sorted CSR.
        """
        nodes = self._valid_node_indices(selected).astype(np.int64, copy=False)
        indptr, indices, ranks, _scores = self._ranked_adjacency_index()
        tracker = getattr(self, '_selection_neighbours', None)
        if tracker is None or tracker.indices is not indices or tracker.ranks is not ranks:
            tracker = _SelectionNeighbours(indptr, indices, self.n_nodes, ranks=ranks)
            self._selection_neighbours = tracker
        limit = self._effective_edge_rank_limit()
        return tracker.neighbours_of(nodes, active_edge_limit=limit)

    def visible_node_render_order(self, identify_connected=None):
        """Return the effective low-to-high order for currently visible nodes."""
        base_order = getattr(self, 'node_render_order', None)
        if base_order is None:
            base_order = np.arange(self.n_nodes, dtype=np.int32)
        else:
            base_order = np.asarray(base_order, dtype=np.int32)
            if base_order.ndim != 1 or len(base_order) != self.n_nodes:
                raise ValueError("Node render order does not match the node count.")

        visible = np.asarray(self.visible_mask, dtype=bool)
        selected = self._selected_node_indices()
        left_clicked = self._left_click_node_indices()

        selected = selected[visible[selected]]
        left_clicked = left_clicked[visible[left_clicked]]
        selected_for_connections = selected
        if len(left_clicked):
            selected = selected[~np.isin(selected, left_clicked)]

        if identify_connected is None:
            identify_connected = self._connected_node_identification_enabled()
        if identify_connected and len(selected_for_connections):
            connected = self._connected_to_selected_indices(
                selected_for_connections
            )
            connected = connected[visible[connected]]
            if len(left_clicked):
                connected = connected[~np.isin(connected, left_clicked)]
        else:
            connected = np.empty(0, dtype=np.int32)

        elevated = np.zeros(self.n_nodes, dtype=bool)
        elevated[connected] = True
        elevated[selected] = True
        elevated[left_clicked] = True
        remaining = base_order[visible[base_order] & ~elevated[base_order]]
        return np.concatenate(
            (
                remaining,
                np.sort(connected),
                np.sort(selected),
                np.sort(left_clicked),
            )
        ).astype(np.int32, copy=False)

    def node_outlines(self, identify_connected=None):
        """Return each node's outline colour (RGBA) and width in pixels, by node index.

        Every node has the boundary colour and width set in Config. Selected
        nodes have the hover colour and, while connected-node identification
        is on, their neighbours the connected colour, both 2 pixels wide.
        update_nodes draws these, and print's SVG copies them.
        """
        import matplotlib.colors as mcolors
        bound_rgba = mcolors.to_rgba(_resolve_for_viewer(self, "NODE_BOUNDARY_COLOR"))
        conn_rgba = mcolors.to_rgba(_resolve_for_viewer(self, "CONNECTED_NODE_COLOR"))
        if identify_connected is None:
            identify_connected = self._connected_node_identification_enabled(
                bound_rgba, conn_rgba
            )

        edge_colors = np.zeros((self.n_nodes, 4), dtype=np.float32)
        edge_colors[:] = bound_rgba

        # ---> NEW: Fetch custom boundary width, fallback to 0.5
        b_width = getattr(cfg, 'NODE_BOUNDARY_WIDTH', 0.5)
        edge_widths = np.full(self.n_nodes, b_width, dtype=np.float32)

        if getattr(self, 'selected_indices', None) is not None and len(self.selected_indices) > 0:
            hover_rgba = mcolors.to_rgba(_resolve_for_viewer(self, "HOVER_COLOR"))
            # Converted once: indexing with the list itself converts it again.
            selected = self._selected_node_indices()

            if identify_connected:
                neighbor_indices = self._connected_to_selected_indices(selected)
                if len(neighbor_indices) > 0:
                    edge_colors[neighbor_indices] = conn_rgba
                    edge_widths[neighbor_indices] = 2.0

            edge_colors[selected] = hover_rgba
            edge_widths[selected] = 2.0
        return edge_colors, edge_widths

    def _marker_point_limit(self):
        """The driver's largest point in device pixels, or None while it is not
        known (nothing is clamped). The environment stand-in answers at once;
        otherwise the limit is learned at the markers' first draw
        (_install_point_limit_probe), never by making a context current here."""
        from desktop.Viewer_Markers import POINT_LIMIT_ENV
        if os.environ.get(POINT_LIMIT_ENV, '').strip():
            return read_point_size_limit()
        return getattr(self, '_point_size_limit', None)

    def drawn_marker_sizes(self, sizes, edge_widths):
        """sizes (logical pixels) as the screen draws them: none larger than the
        driver's point limit allows (clamp_marker_sizes), at this canvas's
        pixel scale and the markers' antialias. update_nodes draws these, and
        print's SVG copies them; with no limit known, or none reached, the
        sizes come back unchanged."""
        return clamp_marker_sizes(
            sizes, edge_widths, getattr(getattr(self, 'canvas', None), 'pixel_scale', 1.0),
            getattr(getattr(self, 'markers', None), 'antialias', 1.0), self._marker_point_limit())

    def _install_point_limit_probe(self):
        """Read the driver's point limit once, when the node markers are first
        drawn (the GL context is certainly current then, on screen and in
        canvas.render() for a capture), and send the nodes again if the limit
        changes any of them, before that same draw goes on."""
        markers = self.markers
        original = markers._prepare_draw

        def prepare(*args, **kwargs):
            if not getattr(self, '_point_limit_probed', False):
                self._point_limit_probed = True
                try:
                    self._learn_point_limit()
                except Exception as error:
                    print(f"Warning: the driver's point-size limit was not applied: {error}")
            return original(*args, **kwargs)

        markers._prepare_draw = prepare

    def _learn_point_limit(self):
        limit = read_point_size_limit()
        self._point_size_limit = limit
        data = getattr(self, '_submitted_marker_data', None)
        if limit is None or data is None:
            return
        sizes = np.asarray(data['size'])
        clamped = clamp_marker_sizes(sizes, data['edge_width'], getattr(self.canvas, 'pixel_scale', 1.0),
                                     getattr(self.markers, 'antialias', 1.0), limit)
        if not np.array_equal(clamped, sizes):
            self.update_nodes()

    def update_nodes(self):
        self._reconcile_default_color_mask()
        import matplotlib.colors as mcolors
        # A PNG capture (commands/print.py) sets transient_marks_hidden to leave
        # out the hover colour and the left-click rings. Only their drawing
        # stops: the hover and click state stays, so they return when it is cleared.
        transient_marks = not getattr(self, 'transient_marks_hidden', False)
        hovered = getattr(self, 'hovered_node_idx', None) if transient_marks else None

        sizes = getattr(self, 'current_sizes', cfg.NODE_SIZE)
        shapes = getattr(self, 'current_shapes', None)
        if shapes is None:
            shapes = np.empty(self.n_nodes, dtype=object)
            shapes[:] = 'disc'

        identify_connected = self._connected_node_identification_enabled()
        edge_colors, edge_widths = self.node_outlines(identify_connected)

        # Submit every node attribute in the same effective low-to-high order.
        draw_order = self.visible_node_render_order(
            identify_connected=identify_connected
        )
        self._submitted_visible_node_order = draw_order.copy()
        self._submitted_marker_data = None
        self._unclamped_marker_sizes = None
        self._hover_markers = None
        previous_picker, self._marker_picker = getattr(self, '_marker_picker', None), None
        if len(draw_order) == 0:
            self._submitted_marker_node_order = np.empty(0, dtype=np.int32)
            self._submitted_marker_ring_mask = np.empty(0, dtype=bool)
            self.markers.visible = False
        else:
            self.markers.visible = True

            # A clicked node's enlarged translucent ring and the node itself
            # must share one draw call. Interleave each ring directly before
            # its node; separate VisPy visuals can only be layered as wholes.
            left_clicked = self._left_click_node_indices() if transient_marks else ()
            if len(left_clicked):
                ring_before = np.isin(draw_order, left_clicked)
            else:
                ring_before = np.zeros(len(draw_order), dtype=bool)
            marker_count = len(draw_order) + int(np.count_nonzero(ring_before))
            marker_node_order = np.empty(marker_count, dtype=np.int32)
            marker_ring_mask = np.zeros(marker_count, dtype=bool)

            node_slots = np.arange(len(draw_order)) + np.cumsum(ring_before)
            marker_node_order[node_slots] = draw_order
            ring_slots = node_slots[ring_before] - 1
            marker_node_order[ring_slots] = draw_order[ring_before]
            marker_ring_mask[ring_slots] = True

            self._submitted_marker_node_order = marker_node_order.copy()
            self._submitted_marker_ring_mask = marker_ring_mask.copy()

            # marker_node_order is a 1D int32 fancy index array, so indexing
            # always allocates fresh contiguous copies (no memory aliasing).
            marker_face_colors = self.current_colors[marker_node_order]
            if hovered is not None:
                hover_slots = marker_node_order == hovered
                if np.any(hover_slots):
                    marker_face_colors[hover_slots] = mcolors.to_rgba(_resolve_for_viewer(self, "HOVER_COLOR"))
            marker_edge_colors = edge_colors[marker_node_order]
            marker_edge_widths = edge_widths[marker_node_order]
            if isinstance(sizes, np.ndarray):
                marker_sizes = sizes[marker_node_order]
            else:
                marker_sizes = np.full(marker_count, sizes, dtype=np.float32)

            if len(ring_slots):
                marker_face_colors[ring_slots, 3] *= 0.5
                marker_edge_colors[ring_slots] = 0.0
                marker_edge_widths[ring_slots] = 0.0
                marker_sizes[ring_slots] *= 2.0

            # No point beyond what the driver draws (Viewer_Markers): a larger
            # node is drawn whole at the limit; the picker gets the same sizes.
            requested_sizes = marker_sizes
            marker_sizes = self.drawn_marker_sizes(requested_sizes, marker_edge_widths)
            if marker_sizes is not requested_sizes:
                # Full PNGs apply the point limit at their own pixel density.
                self._unclamped_marker_sizes = requested_sizes

            # One name when every node has the same shape: VisPy looks a list
            # up name by name in Python (3 ms at 60,000 nodes).
            symbol = uniform_symbol(shapes)
            if symbol is None:
                marker_shapes = shapes[marker_node_order]
                if len(draw_order) < len(shapes):
                    symbol = uniform_symbol(marker_shapes)
            else:
                marker_shapes = None
            marker_data = dict(
                face_color=marker_face_colors,
                edge_color=marker_edge_colors,
                size=marker_sizes,
                edge_width=marker_edge_widths,
                symbol=marker_shapes.tolist() if symbol is None else symbol,
            )
            self.markers.set_data(pos=self.pos[marker_node_order], **marker_data)
            # What a node drag under Update Colors After Mouse Release sends again, moved (_move_dragged_nodes).
            self._submitted_marker_data = marker_data
            # What a hover then changes is two face colours (_show_hover_change).
            hover_left_clicked = left_clicked if transient_marks else self._left_click_node_indices()
            self._hover_markers = HoverMarkers(
                self, self.current_colors, sizes, shapes, (edge_colors, edge_widths),
                identify_connected, hover_left_clicked,
                marker_node_order, marker_ring_mask,
                _owned_inputs=True,
            )
            # Which node the cursor is on, as these markers are drawn (pick_hovered_node).
            if symbol is not None:
                codes = uniform_symbol_codes(symbol, marker_count)
            elif self._hover_markers.problem is None:
                codes = self.markers._data['a_symbol'].astype(np.int64)
            else:
                codes = symbol_codes_of(marker_shapes.tolist())
            self._marker_picker = MarkerPicker(
                marker_node_order, marker_ring_mask, self.pos,
                marker_sizes, marker_edge_widths, codes, getattr(self.markers, 'antialias', 1.0),
                previous=previous_picker,
            )
        self.markers.set_gl_state('translucent', depth_test=False)

        self.canvas.update()
        
        # ---> NEW: Force HUD to instantly sync whenever visual state changes
        self._update_hud_elements()
        self._notify_node_update_listeners()

    def _notify_node_update_listeners(self):
        """Tell what follows the nodes that they were drawn again. One that fails does not stop the others or the drawing."""
        for listener in list(getattr(self, 'node_update_listeners', ())):
            try:
                listener()
            except Exception as error:
                print(f"Warning: a node update listener failed: {error}")

    def create_hud(self):
        cfg_hud = self.hud_layout
        hud_font_size = self._hud_font_size_points()

        self.console_bg = scene.visuals.Rectangle(
            center=(
                cfg_hud["console_bg_left_offset"]
                + cfg_hud["console_bg_min_width"] / 2.0,
                cfg_hud["console_text_y"]
                + cfg_hud.get("console_bg_y_offset", 0.0),
            ),
            width=cfg_hud["console_bg_min_width"],
            height=cfg_hud["console_bg_height"],
            radius=min(
                max(cfg_hud["console_bg_radius"], 0.0),
                cfg_hud["console_bg_min_width"] / 2.0,
                cfg_hud["console_bg_height"] / 2.0,
            ),
            parent=self.canvas.scene
        )
        self._color_command_box()
        self.console_bg.visible = False

        self._console_logical_text = ""
        text_color = self._viewer_color("TEXT_COLOR")
        self._console_rendered_text = ""
        self.console_text = scene.visuals.Text(
            text="", 
            bold=True, 
            face=self.vispy_monospace_face,
            font_size=hud_font_size,
            color=text_color, 
            pos=(cfg_hud["console_text_x"], cfg_hud["console_text_y"]), 
            anchor_y=cfg_hud["console_text_anchor_y"], 
            anchor_x=cfg_hud["console_text_anchor_x"], 
            parent=self.canvas.scene
        )

        self._background_job_status_logical_text = ""
        self._background_job_status_rendered_text = ""
        self.background_job_status_text = scene.visuals.Text(
            text="",
            bold=True,
            face=self.vispy_monospace_face,
            font_size=hud_font_size,
            color=text_color,
            pos=(cfg_hud["console_text_x"], cfg_hud["console_text_y"]),
            anchor_y=cfg_hud["console_text_anchor_y"],
            anchor_x=cfg_hud["console_text_anchor_x"],
            parent=self.canvas.scene,
        )
        self.background_job_status_text.visible = False

        # The view's zoom shows in the Zoom box, by the threshold slider
        # (_build_slider_overlay); Hidden Nodes sits above it with a borderless
        # eye-off icon on Qt canvases, falling back to VisPy Text on minimal
        # headless test stubs without a QWidget canvas.
        native = getattr(self.canvas, 'native', None)
        if isinstance(native, QtWidgets.QWidget):
            self.hidden_text = HiddenNodesOverlay(
                native,
                color=text_color,
                pos=self._status_hud_position(0),
                font_size=hud_font_size,
            )
            self._sync_hidden_nodes_width()
            self.hidden_text.show()
        else:
            self.hidden_text = scene.visuals.Text(
                text="",
                bold=False,
                face=self.vispy_ui_face,
                font_size=hud_font_size,
                color=text_color,
                pos=self._status_hud_position(0),
                anchor_y=cfg_hud["status_anchor_y"],
                anchor_x=cfg_hud["status_anchor_x"],
                parent=self.canvas.scene,
            )

    def process_command(self, cmd_str, record_history=True, silent=False):
        from Viewer_Command_Portal import bind
        with bind(None):
            return Command_Engine.execute_command(self, cmd_str, record_history, silent)

    def on_key_press(self, event):
        # --- SAFE KEY DETECTION ---
        # Vispy sometimes fails to map hardware toggles (like CapsLock, NumLock) 
        # and passes None. We must ignore these to prevent attribute errors.
        if getattr(event, 'key', None) is None:
            return

        # --- NEW: Global Escape Interceptor ---
        if event.key == 'Escape':
            event.handled = True  # Block Vispy from closing the window
            if _finalize_viewer_repack(self):
                return
            # A drag in progress comes first: the command line, if open, stays open.
            if self._cancel_drag():
                return
            if self.console_mode:
                self.console_mode = False
                self.console_bg.visible = False
                self._hide_command_caret()
                Command_Engine.show_status(self, "")
                self.canvas.update()
            return

        # --- Console Typing Mode ---
        if self.console_mode:
            event.handled = True 
            
            # Safely extract the key name as a string
            key_name = getattr(event.key, 'name', '') or ''

            # Detect modifiers for Copy/Paste safely
            is_modifier_active = 'Control' in event.modifiers or 'Meta' in event.modifiers
            is_paste = (key_name.lower() == 'v') and is_modifier_active
            is_copy = (key_name.lower() == 'c') and is_modifier_active

            if event.key in ['Enter', 'Return']:
                continued = Command_Engine.continued_command_line(self.input_buffer)
                if continued is not None:
                    # A command that goes on at the next line: it does not run, and nothing goes into the
                    # history until it does. The backslash goes, and the line stays open for the rest.
                    self.input_buffer = continued
                    self.cursor_pos = len(continued)
                    self._update_console_text()
                    self._show_click_status(Message("Continued: type the rest and press Enter."))
                    return
                # The command line closes before the command runs: what the command shows during this Enter
                # (its plan, a queue job's start step when it runs at once) belongs on the console line.
                # Only feedback of a command that runs later, while another is typed, goes to the status line.
                self._hide_command_caret()
                command = self.input_buffer
                self.console_mode = False; self.console_bg.visible = False
                try:
                    self.process_command(command)
                finally:
                    self.canvas.update()
                
            elif event.key == 'Backspace':
                if self.cursor_pos > 0:
                    self.input_buffer = self.input_buffer[:self.cursor_pos-1] + self.input_buffer[self.cursor_pos:]
                    self.cursor_pos -= 1
                    self._update_console_text()
                    
            elif event.key == 'Delete':
                if self.cursor_pos < len(self.input_buffer):
                    self.input_buffer = self.input_buffer[:self.cursor_pos] + self.input_buffer[self.cursor_pos+1:]
                    self._update_console_text()
                    
            elif event.key == 'Left':
                self.cursor_pos = max(0, self.cursor_pos - 1)
                self._update_console_text()
                
            elif event.key == 'Right':
                self.cursor_pos = min(len(self.input_buffer), self.cursor_pos + 1)
                self._update_console_text()
                
            elif event.key == 'Home':
                self.cursor_pos = 0
                self._update_console_text()
                
            elif event.key == 'End':
                self.cursor_pos = len(self.input_buffer)
                self._update_console_text()
                
            elif event.key == 'Up':
                if hasattr(self, 'command_history') and self.command_history:
                    self.history_index = max(0, self.history_index - 1)
                    self.input_buffer = self.command_history[self.history_index]
                    self.cursor_pos = len(self.input_buffer)
                    self._update_console_text()
                    
            elif event.key == 'Down':
                if hasattr(self, 'command_history') and self.command_history:
                    self.history_index = min(len(self.command_history), self.history_index + 1)
                    if self.history_index == len(self.command_history):
                        self.input_buffer = ""
                    else:
                        self.input_buffer = self.command_history[self.history_index]
                    self.cursor_pos = len(self.input_buffer)
                    self._update_console_text()
                    
            elif is_paste:
                try:
                    from vispy import app as vispy_app
                    native_app = vispy_app.use_app().native
                    
                    cb_text = native_app.clipboard().text()
                    if cb_text:
                        # One line: a ' \' that ends a pasted line (a continued command) goes with its break.
                        cb_text = Command_Engine.pasted_command_text(cb_text)
                        self.input_buffer = self.input_buffer[:self.cursor_pos] + cb_text + self.input_buffer[self.cursor_pos:]
                        self.cursor_pos += len(cb_text)
                        self._update_console_text()
                except Exception as e:
                    print(f"Paste failed: {e}")
                    
            elif is_copy:
                try:
                    from vispy import app as vispy_app
                    native_app = vispy_app.use_app().native
                    
                    native_app.clipboard().setText(self.input_buffer)
                    print("Copied command to clipboard.")
                except Exception as e:
                    print(f"Copy failed: {e}")
                    
            elif len(event.text) > 0 and not is_modifier_active and event.key not in ['Shift', 'Alt']:
                self.input_buffer = self.input_buffer[:self.cursor_pos] + event.text + self.input_buffer[self.cursor_pos:]
                self.cursor_pos += len(event.text)
                self._update_console_text()
                
        # --- Opening the Console (and hotkeys) ---
        else:
            key_name = getattr(event.key, 'name', '') or ''
            is_modifier_active = 'Control' in event.modifiers or 'Meta' in event.modifiers
            
            # Handle Undo / Redo
            if (key_name.lower() == 'z') and is_modifier_active:
                # Shift+Z redoes (Cmd+Shift+Z on a Mac), except while a drag or a box is open: Shift is the
                # 8-direction lock there, and Ctrl+Z cancels the gesture whether or not it is held.
                gesture_open = (getattr(self, 'is_multi_dragging', False)
                                or getattr(self, 'is_box_selecting', False)
                                or gesture_is_open(self))
                if 'Shift' in event.modifiers and not gesture_open:
                    self.redo_by_hand()
                else:
                    self.undo_by_hand()
                event.handled = True
                return
            if (key_name.lower() == 'y') and is_modifier_active:
                self.redo_by_hand()
                event.handled = True
                return

            if event.key in ['Enter', 'Return']:
                self.clear_background_job_status()
                self.console_mode = True
                self.input_buffer = ""
                self.cursor_pos = 0
                
                if hasattr(self, 'command_history'):
                    self.history_index = len(self.command_history)
                else:
                    self.history_index = 0
                    
                self.console_bg.visible = True
                self._update_console_text()
                event.handled = True

    def on_key_release(self, event):
        # Ctrl let go ends the turn Ctrl + wheel notches were making.
        if getattr(event, 'key', None) in ('Control', 'Meta'):
            self._end_wheel_turn()

    def on_mouse_press(self, event):
        # Clicks work while a command is typed: the command waits in
        # input_buffer, and a click's message follows it (_show_click_status).
        _finalize_viewer_repack(self, snap_camera=False)
        self._end_wheel_turn()  # a button ends the turn Ctrl + wheel notches were making
        cancel_selection_gesture(self)  # a press on the canvas ends a selection gesture a page drives
        # ---> 1. RIGHT-CLICK LOGIC (Drag & Select) <---
        if event.button == 2:
            self._drag_cancelled = False  # a new press: the drag Esc cancelled is over
            self._drag_in_click = False
            self._remove_on_click = None
            self._drag_turn = None
            self._press_history = None
            self._press_unmoved = False
            self.tooltip.text = ""
            # A right press takes the left-click focus off, and the web pages hear of it as of a
            # clear_left_click_focus. Over a node, update_selection_visual below redraws; over
            # empty space the press redraws here, as the release no longer does for a selection
            # that was empty and stays so.
            had_focus = self._left_click_focus_on()
            if had_focus:
                self.clear_left_click_focus(redraw=False)
            
            # Clear or hide registered HUD displays
            for display in self.hud_displays.values():
                if getattr(display, 'on_right_click', None):
                    display.on_right_click()
            
            tr = self.canvas.scene.node_transform(self.view.scene)
            mouse_world = tr.map(event.pos)[:2]

            # The node the hover highlights here (pick_hovered_node); over
            # no node the press starts a box selection.
            nearest_idx = self.pick_hovered_node(event.pos)
            is_node_clicked = nearest_idx is not None
            self.drag_start_mouse = mouse_world
            self.drag_start_screen = event.pos
            
            if is_node_clicked:
                live_sim_running = _viewer_live_sim_running(self)
                if not live_sim_running:
                    # The snapshot is taken before the press changes the selection; Esc takes it
                    # back with the history around it if the drag is cancelled (_cancel_drag), and
                    # so does the release if the press moved nothing (_settle_press_history).
                    history = getattr(self, 'position_history', [])
                    kept = (list(history), list(getattr(self, 'redo_stack', [])))
                    # The buttons are not told: the snapshot is no step until the nodes move
                    # (_press_step_began), or the release keeps it (_settle_press_history).
                    self._save_state(refresh=False)
                    self._press_history = (kept, history[-1] if history else None)
                    self._press_unmoved = True

                # Modifier logic for individual node clicking. A node not selected yet is added with
                # Shift and is the whole selection without it; a selected one is left as it is: a
                # Shift click removes it only once the button is let go (_remove_if_clicked), and
                # a drag from it, with Ctrl held or not, moves or turns the selection.
                before = list(self.selected_indices)
                shift = 'Shift' in event.modifiers
                ctrl = 'Control' in event.modifiers or 'Meta' in event.modifiers
                was_selected = nearest_idx in before
                if not was_selected:
                    if shift:
                        self.selected_indices.append(nearest_idx)
                    else:
                        self.selected_indices = [nearest_idx]
                if self.selected_indices != before:
                    self._note_hand_selection()
                    self._show_selection_status()

                starts_drag = nearest_idx in self.selected_indices and not knn_topology_layout(cfg)
                # The web pages (the Meta Data sheet) hear of the selection once
                # a drag: now, or under Low Resource Mode's Update Web Pages
                # After Mouse Release on release (on_mouse_release).
                unsent = starts_drag and low_resource_webserver(cfg)
                self.update_selection_visual(broadcast=not unsent)

                if starts_drag:
                    self.is_multi_dragging = True
                    self._drag_selection_unsent = unsent
                    self.drag_start_nodes_pos = self.pos[self.selected_indices, :2].copy()
                    # The wheel turns drag_start_nodes_pos in place; Esc puts back these.
                    self._node_drag_press = (
                        np.array(self.selected_indices, dtype=np.intp), self.drag_start_nodes_pos.copy())
                    self._drag_translation = np.zeros(2)
                    if live_sim_running:
                        self.live_sim.begin_pin(self.selected_indices, self.drag_start_nodes_pos)
                    if was_selected and ctrl:
                        # A turn about the press point, the exact place under the pointer, which
                        # stays the pivot for the whole drag. The pointer is at the pivot, so it
                        # has no angle yet: the first move out of the dead zone takes it
                        # (_turn_by_drag), and the nodes do not move then.
                        self._drag_turn = _Turn(*self._node_drag_press, mouse_world)
                        self._drag_in_click = True
                    elif was_selected and shift:
                        self._remove_on_click = nearest_idx
                        self._drag_in_click = True
                elif was_selected and shift:
                    self._remove_on_click = nearest_idx  # nothing can be dragged, but a click still removes
            else:
                # Clicked empty space: Store the current state, DO NOT clear yet
                self._pre_drag_selection = set(self.selected_indices)
                # What Esc puts back, in the order it had: the selection, and which selections
                # came after the commands that wait in the queue.
                self._box_press = (list(self.selected_indices), getattr(self, 'selection_epoch', 0))
                self._box_selection_unsent = False
                self._last_box_selection = set(self.selected_indices)
                if had_focus:
                    self._redraw_left_click_marks()
                self.is_box_selecting = True
                self.selection_box.set_data(
                    pos=np.zeros((5, 2), dtype=np.float32),
                )
                self.selection_box.visible = True
                
            event.handled = True 
            return
            
        # ---> 2. SHIFT + LEFT-CLICK LOGIC (Copy the Header to Clipboard, on release) <---
        # Vispy Button 1 = Left Click. The node under the press is kept; the copy is made when
        # the button is let go within CLICK_DISTANCE_PIXELS of the press (_copy_on_release), so
        # that a drag copies nothing. Ctrl does nothing of its own: it is a plain click.
        if event.button == 1:
            self._pending_copy = None
            if 'Shift' in event.modifiers:
                nearest_idx = self.pick_hovered_node(event.pos)
                if nearest_idx is not None:
                    self._pending_copy = (nearest_idx, 'header', np.array(event.pos[:2], dtype=float))
                event.handled = True
                return

        # ---> 3. PLAIN LEFT-CLICK LOGIC (Show Highlight) <---
        if event.button == 1:
            # On the node the hover highlights, apply the shared left-click focus.
            nearest_idx = self.pick_hovered_node(event.pos)
            if nearest_idx is not None:
                self.apply_left_click_focus(nearest_idx)
            else:
                # Clicking empty space clears the left-click highlight
                self.clear_left_click_focus()
                
            event.handled = True
            return

    def on_mouse_double_click(self, event):
        """The second press of a double click, which Qt sends in place of a press.

        A Shift + left double click on the node a Shift click was just made on copies the node's
        sequence instead of its header: the header copy that waited for it is dropped, so that
        the status line and the clipboard take one copy, the sequence, which is made when the
        button is let go (_copy_on_release). Any other double click is the press it replaces, and
        does what that press does: so two Shift + right-clicks on a node in quick succession both
        count.
        """
        if event.button == 1 and 'Shift' in event.modifiers:
            node_idx = self.pick_hovered_node(event.pos)
            if node_idx is not None and node_idx == getattr(self, '_header_copy_node', None):
                self._end_wheel_turn()
                self._header_copy_node = None
                self._header_copy_timer.stop()
                self._pending_copy = (node_idx, 'sequence', np.array(event.pos[:2], dtype=float))
                event.handled = True
                return
        self.on_mouse_press(event)

    def _copy_on_release(self, event):
        """The left button was let go: copy what a Shift press chose, if this is a click.

        The node and what to copy are those of the press (on_mouse_press, on_mouse_double_click).
        A release CLICK_DISTANCE_PIXELS or more from the press ends a drag, which copies nothing.
        The sequence of a double click is copied at once; a header waits out the double-click
        interval (_schedule_header_copy). Returns whether a press was waiting, so that the
        release is not taken for anything else.
        """
        pending = getattr(self, '_pending_copy', None)
        if pending is None:
            return False
        self._pending_copy = None
        node_idx, kind, pressed_at = pending
        moved = np.hypot(*(np.array(event.pos[:2], dtype=float) - pressed_at))
        if moved < CLICK_DISTANCE_PIXELS:
            if kind == 'header':
                self._schedule_header_copy(node_idx)
            else:
                self._copy_node_sequence(node_idx)
        return True

    def _schedule_header_copy(self, node_idx):
        """Copy node_idx's header once the double-click interval has passed with no second click on it.

        A second click would make this a double click, which copies the sequence alone
        (on_mouse_double_click): the one copy the user means, and one entry in the clipboard's
        history. A header still waiting for an earlier click on another node is copied now.
        """
        if getattr(self, '_header_copy_node', None) is not None:
            self._copy_waiting_header()
        self._header_copy_node = node_idx
        self._restart_timer('_header_copy_timer', QtWidgets.QApplication.doubleClickInterval() / 1000.0,
                            self._copy_waiting_header)

    def _copy_waiting_header(self, event=None):
        node_idx, self._header_copy_node = getattr(self, '_header_copy_node', None), None
        self._header_copy_timer.stop()
        if node_idx is not None:
            self._copy_node_header(node_idx)

    def _restart_timer(self, name, seconds, callback):
        """Start the one-shot timer kept as self.<name> (made on first use) afresh, to call callback in `seconds`."""
        timer = getattr(self, name, None)
        if timer is None:
            timer = app.Timer(seconds, connect=callback, iterations=1)
            setattr(self, name, timer)
        timer.stop()  # a VisPy timer that is running ignores start()
        timer.start(interval=seconds, iterations=1)

    def _copy_node_header(self, node_idx):
        full_header = self.full_headers[node_idx]
        try:
            # Use Vispy's native app instance, just like in on_key_press
            from vispy import app as vispy_app
            native_app = vispy_app.use_app().native
            native_app.clipboard().setText(full_header)

            self._show_click_status(Message("Copied: {node}", node=full_header))
            print(f"Copied to clipboard: {full_header}")
        except Exception as e:
            self._show_click_status(Message("Copy Failed: {node}", node=full_header))
            print(f"Clipboard Error: {e}")

        self.update_console_background()

    def _copy_node_sequence(self, node_idx):
        full_header = self.full_headers[node_idx]
        rec_id = full_header.split()[0]

        # Lazy-load sequence map if not already loaded
        if not hasattr(self, 'sequences_map'):
            fasta_path = getattr(cfg, 'NODE_FASTA_FILE', None) or getattr(cfg, 'SEQUENCES_FILE', '')
            if fasta_path and os.path.exists(fasta_path):
                try:
                    records = _load_selected_fasta_records(fasta_path)
                    self.sequences_map = _build_sequence_lookup(records)
                except Exception as e:
                    self.sequences_map = {}
                    print(f"Warning: Failed to parse FASTA for sequences: {e}")
            else:
                self.sequences_map = {}

        # Look up sequence
        sequence = None
        if full_header in self.sequences_map:
            sequence = self.sequences_map[full_header]
        elif rec_id in self.sequences_map:
            sequence = self.sequences_map[rec_id]

        if sequence:
            try:
                from vispy import app as vispy_app
                native_app = vispy_app.use_app().native
                native_app.clipboard().setText(sequence)
                self._show_click_status(Message("Copied sequence of: {node}", node=rec_id))
                print(f"Copied sequence to clipboard: {rec_id} ({len(sequence)} aa)")
            except Exception as e:
                self._show_click_status(Message("Copy Failed: {node}", node=rec_id))
                print(f"Clipboard Error: {e}")
        else:
            self._show_click_status(Message("Sequence not found for: {node}", node=rec_id))
            print(f"Sequence not found in FASTA for: {rec_id}")

        self.update_console_background()

    def apply_left_click_focus(self, node_idx):
        """Apply the shared temporary focus used by SSN and metadata clicks."""
        node_idx = int(node_idx)
        self.selected_node_idx = node_idx
        self.left_click_highlight_indices = None
        if getattr(self, 'tooltip', None) is not None:
            self.tooltip.text = ""

        label = self.full_headers[node_idx]
        if getattr(self, 'cluster_labels', None) is not None:
            cluster_id = self.cluster_labels[node_idx]
            if cluster_id == -1:
                label = Message("[Noise] {node}", node=label)
            else:
                label = Message("[Cluster {cluster}] {node}", cluster=cluster_id, node=label)

        if getattr(self, 'group_labels', None) and self.group_labels[node_idx]:
            group_text = ", ".join(sorted(self.group_labels[node_idx]))
            label = Message("{node} [Groups: {groups}]", node=label, groups=group_text)

        print(f"Node clicked: {self.full_headers[node_idx]}")
        if getattr(self, 'console_text', None) is not None:
            self._show_click_status(Message("Clicked: {node}", node=label))

        for display in getattr(self, 'hud_displays', {}).values():
            if getattr(display, 'on_node_clicked', None):
                display.on_node_clicked(node_idx)

        self._redraw_left_click_marks()
        self.broadcast_event({"type": "highlight_row", "index": node_idx})

    def _left_click_focus_on(self):
        """Whether a left click's focus (the halo, the Meta Data row, Tree View's ring) is on."""
        return (getattr(self, 'selected_node_idx', None) is not None
                or getattr(self, 'left_click_highlight_indices', None) is not None)

    def clear_left_click_focus(self, redraw=True):
        """Clear temporary click focus without changing command selection.

        redraw=False leaves the markers to the caller's own redraw.
        """
        self.selected_node_idx = None
        self.left_click_highlight_indices = None
        if getattr(self, 'tooltip', None) is not None:
            self.tooltip.text = ""
        if redraw:
            self._redraw_left_click_marks()
        self.broadcast_event({"type": "highlight_row", "index": None})

    def _redraw_left_click_marks(self):
        """Draw the left-click halo as the click set it.

        A capture (commands/print.py) leaves the halo out, and runs while the Viewer answers the
        mouse, a click and a pan that starts with one included: the markers are then left as they
        are, so that the capture does not take the click for a change of the network.
        """
        if not getattr(self, 'transient_marks_hidden', False):
            self.update_nodes()
    
    def _color_hidden_count(self):
        """Colour the hidden-node count, and return it: the HUD's text colour
        at 0, otherwise the active theme accent text colour."""
        hidden_count = int(np.sum(~self.visible_mask))
        self.hidden_text.color = TOKENS["accent_text"] if hidden_count else _resolve_for_viewer(self, "TEXT_COLOR")
        return hidden_count

    def _update_hud_elements(self, event=None):
        """Updates the zoom indicator, hidden nodes count, and maintains the tooltip pixel gap."""
        effective_size = (self.canvas.size[0], self.canvas.size[1])
        
        # 1. The Zoom box: the view's zoom, and the limits zooms keep to
        box = getattr(self, 'zoom_box', None)
        if box is not None:
            from desktop.Viewer_Zoom import current_zoom, zoom_limits
            zoom = current_zoom(self)
            if zoom is not None:
                box.spin_box.show_zoom(zoom, *zoom_limits(self))

        # 2. Update Hidden Nodes Indicator
        if hasattr(self, 'hidden_text') and hasattr(self, 'visible_mask'):
            self._sync_hidden_nodes_width()
            hidden_count = self._color_hidden_count()
            self.hidden_text.text = translate("Viewer", "Hidden Nodes: {count}").format(count=hidden_count)
            self.hidden_text.pos = self._status_hud_position(0, effective_size)

        # 3. Update Tooltip Distance
        if getattr(self, 'selected_node_idx', None) is not None and getattr(self, 'tooltip', None) and self.tooltip.text != "":
            tr = self.canvas.scene.node_transform(self.view.scene)
            screen_pos = tr.inverse.map(self.pos[self.selected_node_idx])

            self.tooltip.pos = screen_pos[:2] + [15, -15]

        # Keep the one-line console value visually wrapped as the canvas width changes.
        self.update_console_background()

        # 4. Update any registered HUD displays
        for display in self.hud_displays.values():
            if getattr(display, 'update_position', None):
                display.update_position()

        # 5. The info card's counts, if it is open
        self._refresh_session_card()

        self.canvas.update()

    def _initialize_display_tracking(self):
        """Bind DPI notifications after the canvas has its final top-level window."""
        main_window = getattr(self, 'main_window', None)
        window_handle = main_window.windowHandle() if main_window is not None else None

        if window_handle is not getattr(self, '_display_window_handle', None):
            previous_handle = getattr(self, '_display_window_handle', None)
            if previous_handle is not None:
                try:
                    previous_handle.screenChanged.disconnect(self._on_display_screen_changed)
                except (RuntimeError, TypeError):
                    pass

            self._display_window_handle = window_handle
            if window_handle is not None:
                window_handle.screenChanged.connect(self._on_display_screen_changed)

        screen = window_handle.screen() if window_handle is not None else None
        self._bind_active_screen(screen)
        self._schedule_display_refresh()

    def _bind_active_screen(self, screen):
        """Follow DPI and geometry changes from only the window's active screen."""
        signal_bindings = getattr(self, '_active_screen_signal_bindings', [])
        if screen is getattr(self, '_active_screen', None) and signal_bindings:
            return

        for signal, callback in signal_bindings:
            try:
                signal.disconnect(callback)
            except (RuntimeError, TypeError):
                pass

        self._active_screen_signal_bindings = []
        self._active_screen = screen
        if screen is None:
            return

        callback = self._on_active_screen_metrics_changed
        for signal_name in (
            'logicalDotsPerInchChanged',
            'physicalDotsPerInchChanged',
            'geometryChanged',
        ):
            signal = getattr(screen, signal_name, None)
            if signal is None:
                continue
            signal.connect(callback)
            self._active_screen_signal_bindings.append((signal, callback))

    def _on_display_screen_changed(self, screen):
        self._bind_active_screen(screen)
        self._schedule_display_refresh()

    def _on_active_screen_metrics_changed(self, *args):
        self._schedule_display_refresh()

    def _schedule_display_refresh(self):
        """Debounce display notifications until Qt's GL transition settles."""
        if getattr(self, '_display_refresh_pending', False):
            return
        self._display_refresh_pending = True
        QtCore.QTimer.singleShot(100, self._refresh_display_layout)

    def _refresh_display_layout(self):
        """Refresh logical overlays after Qt/VisPy update the framebuffer."""
        self._display_refresh_pending = False
        canvas = getattr(self, 'canvas', None)

        # QOpenGLWidget owns resizeGL and invokes it with a current context.
        # VisPy's Qt backend is already connected to the native window's
        # screenChanged signal. Calling either method manually here happens
        # outside paintGL and can race context migration between monitors.

        for method_name in (
            '_apply_vispy_text_scaling',
            'position_slider_overlay',
            'reposition_expand_btn',
            '_update_hud_elements',
        ):
            method = getattr(self, method_name, None)
            if not callable(method):
                continue
            try:
                method()
            except Exception as e:
                print(f"Warning: Could not refresh {method_name}: {e}")

        if canvas is not None:
            try:
                canvas.update()
            except Exception as e:
                print(f"Warning: Could not redraw canvas after display refresh: {e}")

        self._print_display_diagnostics()

    def _print_display_diagnostics(self):
        """Print current logical/physical display state only when it changes."""
        canvas = getattr(self, 'canvas', None)
        if canvas is None:
            return

        screen = getattr(self, '_active_screen', None)
        native_canvas = getattr(canvas, 'native', None)
        try:
            screen_name = screen.name() if screen is not None else "Unknown display"
            geometry = screen.geometry() if screen is not None else None
            screen_geometry = (
                geometry.x(),
                geometry.y(),
                geometry.width(),
                geometry.height(),
            ) if geometry is not None else (0, 0, 0, 0)
            dpr = (
                float(native_canvas.devicePixelRatioF())
                if native_canvas is not None and hasattr(native_canvas, 'devicePixelRatioF')
                else float(getattr(canvas, 'pixel_scale', 1.0))
            )
            logical_size = tuple(canvas.size)
            physical_size = tuple(canvas.physical_size)
            qapp = QtWidgets.QApplication.instance()
            qt_platform = qapp.platformName() if qapp is not None else "unknown"
        except Exception as e:
            print(f"Warning: Could not read display information: {e}")
            return

        signature = (
            screen_name,
            screen_geometry,
            round(dpr, 6),
            logical_size,
            physical_size,
            qt_platform,
        )
        if signature == getattr(self, '_last_display_signature', None):
            return
        self._last_display_signature = signature

        print(
            "Display: "
            f"{screen_name} | geometry={screen_geometry[2]}x{screen_geometry[3]} "
            f"at ({screen_geometry[0]}, {screen_geometry[1]}) | DPR={dpr:g} | "
            f"Qt platform={qt_platform} | "
            f"canvas logical={logical_size[0]}x{logical_size[1]} | "
            f"physical={physical_size[0]}x{physical_size[1]}"
        )

    def on_resize(self, event): 
        # This runs after VisPy has updated the canvas size, the view and the
        # scene transforms (it is connected last), so the Zoom box reads the
        # camera after its scale has been restored. Refresh the HUD synchronously so
        # pixel-anchored text follows the window instead of waiting for a
        # Qt-backed timer, which can be starved during interactive window
        # resizing.
        if hasattr(self, 'canvas'):
            from desktop.Viewer_Zoom import resize_zoom
            resize_zoom(self)
        if hasattr(self, 'slider_overlay'):
            self.position_slider_overlay()
        if hasattr(self, 'reposition_expand_btn'):
            self.reposition_expand_btn()
        self._update_hud_elements()

    def reposition_expand_btn(self):
        """Place the top-right overlays: the Legend, Play/Stop (SSN mode), Undo and Redo buttons,
        the frame rate, the live simulation RMSD readout, the jobs badge, and the legend card.

        The top-right row sits 10 px inside the canvas's right edge, with the
        frame rate (if shown) FPS_GAP left of the buttons: the rate alone where
        its longest text would leave the command line less than COMMAND_LINE_MIN_WIDTH.
        """
        if hasattr(self, 'canvas'):
            w, _h = self.canvas.size
            left = round(w)
            buttons = getattr(self, 'history_buttons', None)
            if buttons is not None:
                buttons.place(self._top_row_right(left), 25)
            overlay = getattr(self, 'fps_overlay', None)
            if overlay is not None and not getattr(overlay, 'isHidden', lambda: False)():
                command_left = getattr(self, 'hud_layout', {}).get("console_bg_left_offset", 20.0)
                full_right = self._fps_overlay_right(left) - overlay.widest_width(rate_only=False) - FPS_GAP
                overlay.show_rate_only(full_right - command_left < COMMAND_LINE_MIN_WIDTH)
                overlay.place(self._fps_overlay_right(left), 25)
            sim_overlay = getattr(self, 'live_sim_overlay', None)
            sim_visible = sim_overlay is not None and not sim_overlay.isHidden()
            if sim_overlay is not None:
                sim_overlay.place(self._top_row_right(left), 25 + FPS_HEIGHT / 2 + RMSD_GAP)
            badge = getattr(self, 'jobs_badge', None)
            if badge is not None:
                # Under the top-right row (and below the RMSD readout while simulating), right-aligned with it.
                badge_top = 25 + FPS_HEIGHT / 2 + BADGE_GAP
                if sim_visible:
                    badge_top += self._live_sim_overlay_height() + BADGE_GAP
                badge.place(self._top_row_right(left), badge_top)
            self._place_legend()

    def _live_sim_overlay_height(self):
        """Current height (px) of the live simulation overlay (single-line or RMSD + live dt)."""
        sim_overlay = getattr(self, 'live_sim_overlay', None)
        if sim_overlay is None:
            return RMSD_HEIGHT
        current_h = getattr(sim_overlay, 'current_height', None)
        if callable(current_h):
            return int(current_h())
        height_fn = getattr(sim_overlay, 'height', None)
        if callable(height_fn):
            h = int(height_fn())
            if h > 0:
                return h
        return RMSD_HEIGHT

    def _top_row_right(self, left):
        """The right edge of the canvas's top-right row (the Legend, Undo and Redo buttons,
        with the frame rate beside them), in canvas px, 10 px inside ``left``."""
        return left - 10

    def _fps_overlay_right(self, left):
        """The frame rate's right edge, in canvas px, inside ``left``:
        FPS_GAP left of the Legend, Undo and Redo buttons, which take the row's right end."""
        right = self._top_row_right(left)
        buttons = getattr(self, 'history_buttons', None)
        return right if buttons is None else right - buttons.width() - FPS_GAP

    def _build_history_buttons(self):
        """The Undo and Redo buttons (desktop.Viewer_History) at the canvas's top right, with Legend and
        (in SSN mode) Play/Stop and Repack, in every window mode as the other overlays are; nothing shows
        in a window that is not on screen. A click is Ctrl+Z or Ctrl+Y."""
        is_knn = knn_topology_layout(cfg)
        simulate = None if is_knn else self._toggle_live_sim
        repack = None if is_knn else self._repack_layout
        self.history_buttons = HistoryButtons(
            self.canvas, lambda: self._click_history(self.undo_by_hand), lambda: self._click_history(self.redo_by_hand),
            legend=self._toggle_legend, simulate=simulate, repack=repack)
        queue = getattr(self, 'command_queue', None)
        if queue is not None:
            queue.changed.connect(self._refresh_history_buttons)
        self._refresh_history_buttons()
        self._update_window_minimum_width()
        self.reposition_expand_btn()

    def _click_history(self, step):
        """A click on Undo or Redo: step, undo_by_hand or redo_by_hand, as Ctrl+Z or Ctrl+Y call it.

        The keys do nothing while the command line is open, but the buttons can be clicked then: the
        message the step showed follows the command being typed, as a click on the network's does
        (_show_click_status), instead of replacing it.
        """
        typing = getattr(self, 'console_mode', False)
        step()
        if typing and getattr(self, 'console_mode', False):
            self._show_click_status(self.console_text.text)

    def _refresh_history_buttons(self):
        """Enable the Undo and Redo buttons as the keys could act now: called wherever the history or the queue changes.

        A press on a node whose nodes have not moved yet has taken a snapshot that may come
        off again (_settle_press_history): the buttons are as they were before the press, for
        a click that leaves no step would otherwise light Undo for as long as the button is down.
        """
        buttons = getattr(self, 'history_buttons', None)
        if buttons is None:
            return
        history, redo = getattr(self, 'position_history', None), getattr(self, 'redo_stack', None)
        press = getattr(self, '_press_history', None)
        if getattr(self, '_press_unmoved', False) and press is not None and history and history[-1] is press[1]:
            history, redo = history[:-1], press[0][1]  # the steps and the redo steps as the press found them
        buttons.show_state(*history_availability(self, history, redo))
        repack = getattr(self, 'repack_controller', None)
        if repack is not None:
            repack.refresh_availability()

    def _build_jobs_badge(self):
        """The jobs badge (desktop.Viewer_Jobs): shown while a background job waits or runs."""
        self.jobs_badge = JobsBadge(self.canvas)
        self.jobs_badge.clicked.connect(self._open_jobs_tab)
        self.reposition_expand_btn()

    def _open_jobs_tab(self):
        """Open the tabbed Session card directly to the Jobs tab when the Jobs badge is clicked."""
        button = getattr(self, 'controls_button', None)
        if button is not None:
            button.open_to_tab("jobs")

    def _on_live_sim_state_changed(self, running):
        """Sync the open Session card when live physics simulation starts or stops."""
        button = getattr(self, 'controls_button', None)
        if button is not None:
            button.set_sim_running(bool(running))
        self._refresh_session_card()

    def _build_live_sim(self):
        """Real-time SSN physics simulation (desktop.Viewer_Live_Sim): SSN mode only."""
        self.live_sim_overlay = None
        self.live_sim = None
        if knn_topology_layout(cfg):
            return
        buttons = getattr(self, 'history_buttons', None)
        target_width = buttons.width() if buttons is not None else None
        self.live_sim_overlay = LiveSimOverlay(self.canvas, target_width=target_width)
        self.live_sim = LiveSimController(self, self.live_sim_overlay)
        self.live_sim.add_state_callback(self._on_live_sim_state_changed)
        self._sync_simulate_button_availability()
        events = getattr(self.canvas, 'events', None)
        if events is not None and hasattr(events, 'close'):
            events.close.connect(lambda _event: self._shutdown_live_sim())
        qapp = QtWidgets.QApplication.instance()
        if qapp is not None:
            qapp.aboutToQuit.connect(self._shutdown_live_sim)
        self.reposition_expand_btn()

    def _sync_simulate_button_availability(self):
        """Enable or grey out the top-right Play button according to cache physics parameters and edges."""
        buttons = getattr(self, 'history_buttons', None)
        sim = getattr(self, 'live_sim', None)
        if buttons is None or buttons.simulate is None or sim is None:
            return
        if sim.available:
            buttons.show_simulate_enabled(
                True,
                tooltip=QtCore.QCoreApplication.translate("ViewerLiveSim", "Play real-time SSN simulation"),
            )
        else:
            buttons.show_simulate_enabled(False, tooltip=sim.unavailable_reason)
        repack = getattr(self, 'repack_controller', None)
        if repack is not None:
            repack.refresh_availability()

    def _build_repack(self):
        """One-click animated SSN boolean-grid repacking (desktop.Viewer_Repack): SSN mode only."""
        self.repack_controller = None
        if knn_topology_layout(cfg):
            return
        self.repack_controller = RepackController(self)
        self.repack_controller.refresh_availability()

    def _repack_layout(self):
        """Repack button and context-menu handler."""
        repack = getattr(self, 'repack_controller', None)
        if repack is None:
            return False
        return repack.trigger()

    def _toggle_live_sim(self):
        """Play/Stop button handler for real-time SSN simulation."""
        _finalize_viewer_repack(self)
        sim = getattr(self, 'live_sim', None)
        buttons = getattr(self, 'history_buttons', None)
        if sim is None or (not sim.running and not getattr(sim, 'external_running', False) and not sim.available):
            if buttons is not None and buttons.simulate is not None:
                buttons.simulate.show_checked(False)
            return False
        started = sim.toggle()
        if not sim.running and buttons is not None and buttons.simulate is not None:
            buttons.simulate.show_checked(False)
        return started

    def _stop_live_sim_if_running(self):
        """Stop live SSN simulation cleanly if active; return whether it was running."""
        return _stop_viewer_live_sim(self)

    def _pause_live_sim_if_running(self):
        """Pause live SSN simulation cleanly while a command runs; return whether it paused."""
        _finalize_viewer_repack(self)
        return _pause_viewer_live_sim(self)

    def _resume_live_sim_if_paused(self):
        """Resume a paused live SSN simulation after queued commands finish."""
        return _resume_viewer_live_sim(self)

    def _shutdown_live_sim(self):
        """Cleanly terminate any running live simulation, manifold recompute, or repack animation."""
        self.cancel_manifold_recompute()
        repack = getattr(self, 'repack_controller', None)
        if repack is not None:
            repack.shutdown()
        sim = getattr(self, 'live_sim', None)
        if sim is not None:
            sim.shutdown()

    def _apply_live_positions_fast(self):
        """Hot-path per-frame position push during real-time SSN simulation.

        Updates marker ``a_position`` in place and the edge position texture
        without rebuilding ``cKDTree``, ``HoverMarkers``, or full marker arrays.
        """
        markers = getattr(self, 'markers', None)
        order = getattr(self, '_submitted_marker_node_order', None)
        if markers is not None and getattr(markers, 'visible', False) and order is not None and len(order):
            if not update_marker_positions(markers, order, self.pos):
                data = getattr(self, '_submitted_marker_data', None)
                if data is not None:
                    markers.set_data(pos=self.pos[order], **data)
                else:
                    self.update_nodes()
        edge_layer = getattr(self, 'edge_layer', None)
        if edge_layer is not None and edge_layer.visible:
            edge_layer.update_positions_fast(self.pos)
        if (
            getattr(self, 'selected_node_idx', None) is not None
            and getattr(self, 'tooltip', None) is not None
            and self.tooltip.text != ""
        ):
            tr = self.canvas.scene.node_transform(self.view.scene)
            screen_pos = tr.inverse.map(self.pos[self.selected_node_idx])
            self.tooltip.pos = screen_pos[:2] + [15, -15]
        if hasattr(self, 'canvas'):
            self.canvas.update()

    def _build_legend(self):
        """The legend card (desktop.Viewer_Legend) at the canvas's top right, under the top-right row; the row's
        Legend button (_build_history_buttons) opens and closes it.

        It follows what the nodes' colors mean: the node update listeners tell it the nodes were drawn again,
        and it refreshes once per turn of the event loop. A Viewer with no window (headless, or hidden and
        not on screen) has none. It is built after the window theme is applied, which its colors read.
        """
        if getattr(self, 'node_update_listeners', None) is None:
            self.node_update_listeners = []
        self.node_update_listeners.append(self._legend_listener)
        control = getattr(self, 'window_control', None)
        if control is not None:
            control.on_shown = self._legend_listener
        self._ensure_legend()

    def _ensure_legend(self):
        """The legend card, made now if this Viewer shows windows and has none yet; None for a Viewer that does not.

        A hidden Viewer has no card until its window is shown (ViewerWindow.on_shown) or the nodes are drawn
        again while it is.
        """
        card = getattr(self, 'legend_card', None)
        if card is not None:
            return card
        if not self.shows_windows() or not hasattr(self, 'canvas'):
            return None
        card = LegendCard(self, self.canvas.native)
        card.relayout = self._place_legend
        card.toggled = self._legend_toggled
        self.legend_card = card
        card.refresh()
        return card

    def _toggle_legend(self):
        """The Legend button: open the legend card, or close it when it is open."""
        card = self._ensure_legend()
        if card is not None:
            card.toggle()

    def _legend_toggled(self, is_open):
        """The legend card opened or closed (by the button or its x): the button shows it, and the cards are placed again."""
        buttons = getattr(self, 'history_buttons', None)
        if buttons is not None:
            buttons.show_legend_open(is_open)
        self._place_legend()

    def _open_legend(self):
        """The legend card while it is open, else None."""
        card = getattr(self, 'legend_card', None)
        return card if card is not None and card.is_open() else None

    def _legend_top(self):
        """The legend card's top, in canvas px: under the top-right row, below any visible RMSD readout and jobs badge."""
        top = 25 + HISTORY_BUTTON_SIZE / 2 + BADGE_GAP
        sim_overlay = getattr(self, 'live_sim_overlay', None)
        if sim_overlay is not None and not sim_overlay.isHidden():
            top += self._live_sim_overlay_height() + BADGE_GAP
        badge = getattr(self, 'jobs_badge', None)
        if badge is not None and not badge.isHidden():
            top += BADGE_HEIGHT + BADGE_GAP
        return top

    def _legend_listener(self):
        """A node update listener: the legend refreshes once this turn (and exists, once windows are shown)."""
        card = self._ensure_legend()
        if card is not None:
            card.schedule_refresh()

    def _place_legend(self):
        """Put the legend card, when open, under the top-right row, right edges level, clear of the bottom rows.

        Its top is BADGE_GAP under the row, or under the jobs badge while that shows; it stays aligned
        with the row (_top_row_right); and it stops short of the status lines above the
        slider row (_status_hud_position), the card scrolling inside. With the session card (the info
        button's) open too, the session card is placed first, narrowed to end left of the legend card where
        it can stay SESSION_CARD_MIN_WIDTH wide (_session_card_area); where it cannot, the legend card's
        height is cut to end LEGEND_CARD_GAP above the session card's top, so the two never overlap.
        """
        card = getattr(self, 'legend_card', None)
        if card is None or not hasattr(self, 'canvas'):
            return
        width, height = self.canvas.size
        left = round(width)
        right = self._top_row_right(left)
        top = self._legend_top()
        spacing = getattr(self, 'hud_layout', {}).get("status_line_spacing", 36.0)
        bottom = _slider_row_centre(height) - 2 * spacing - spacing / 2 - BADGE_GAP / 2
        room = right - SESSION_CARD_MARGIN
        button = getattr(self, 'controls_button', None)
        if card.is_open() and button is not None and button.card_is_open():
            button.place_card()
            session = QtCore.QRectF(button.card.card_rect()).translated(QtCore.QPointF(button.card.pos()))
            if session.right() + LEGEND_CARD_GAP > right - card.card_width(room):
                bottom = min(bottom, session.top() - LEGEND_CARD_GAP)
        card.place(right, top, bottom, room)

    def select_by_hand(self, nodes, *, announce=True):
        """Make ``nodes`` the selection as a box selection does, and return whether something was selected before.

        The commands hear of it (_note_hand_selection), the highlight is redrawn and the web pages told once
        (update_selection_visual), and the status line says what is selected. With announce False the pages and
        the status line are left for announce_hand_selection, once a gesture ends.
        """
        had_selection = bool(self.selected_indices)
        self.selected_indices = [int(node) for node in nodes]
        self._note_hand_selection()
        self.update_selection_visual(broadcast=announce)
        if announce:
            self._show_selection_status(had_selection)
        return had_selection

    def announce_hand_selection(self, had_selection):
        """Tell the web pages and the status line of a selection select_by_hand(announce=False) made."""
        self.broadcast_event({"type": "selection_changed", "indices": self.selected_indices})
        self._show_selection_status(had_selection)

    def _on_background_jobs_changed(self):
        """A lane or a running job changed: the badge counts again and an open card lists them again."""
        self._refresh_jobs_badge()
        button = getattr(self, 'controls_button', None)
        if button is not None:
            button.refresh_card_jobs()

    def _refresh_jobs_badge(self):
        badge = getattr(self, 'jobs_badge', None)
        if badge is not None:
            badge.show_jobs(job_lines(getattr(self, 'background_job_scheduler', None)))
            self._place_legend()

    def _note_hand_selection(self):
        """A selection was made by hand: it is newer than every command given so far."""
        self.selection_epoch = getattr(self, 'selection_epoch', 0) + 1

    def _show_selection_status(self, had_selection=True):
        """Say on the status line how many nodes a right-click or a box selection left selected.

        "Selection cleared." only if a selection was cleared: had_selection=False says there
        was none before the gesture (as well as after), and then nothing is shown.
        """
        if self.selected_indices:
            self._show_click_status(Message("Selected %n node(s).", n=len(self.selected_indices)))
        elif had_selection:
            self._show_click_status(Message("Selection cleared."))

    def undo_by_hand(self):
        """Ctrl+Z, the Undo button and the Meta Data sheet's undo: take back the newest command that waits or runs, else undo.

        A drag of nodes or a selection box that is open comes first: this cancels it exactly as Esc does
        (_cancel_drag) and does nothing else, so no earlier step is undone and no waiting command is taken
        back; the command that waited for the drag goes on. Otherwise: a command that has not finished has not
        happened yet, and undoing it is not doing it. Returns whether anything was taken back. A Ctrl + wheel
        turn still open ends first, so that it is a step of its own, which this takes back, and its next notch
        starts a new turn.
        """
        self._end_wheel_turn()
        if (getattr(self, 'is_multi_dragging', False) or getattr(self, 'is_box_selecting', False)
                or gesture_is_open(self)):
            return self._cancel_drag()
        queue = getattr(self, 'command_queue', None)
        if queue is not None and queue.pending():
            _cancelled, message = queue.take_back(1)
            Command_Engine.show_status(self, message)
            return True
        if _stop_viewer_live_sim(self):
            return True
        return self._do_undo()

    def redo_by_hand(self):
        """Ctrl+Y, the Redo button and the sheet's redo: nothing to redo while commands wait (they come after the undone steps).

        While a drag of nodes or a selection box is open it does nothing and the gesture goes on (a box press
        leaves the redo steps in place, and redoing one would change the nodes under the box).
        """
        self._end_wheel_turn()  # a turn still open ends first, as for undo_by_hand
        if (getattr(self, 'is_multi_dragging', False) or getattr(self, 'is_box_selecting', False)
                or gesture_is_open(self)):
            return False
        if _viewer_live_sim_running(self):
            return False
        queue = getattr(self, 'command_queue', None)
        if queue is not None and queue.pending():
            message = Message("Nothing to redo: the undone steps were followed by %n waiting command(s).",
                              n=len(queue.pending()))
            Command_Engine.show_status(self, message)
            print(message)
            return False
        return self._do_redo()

    def _build_fps_overlay(self):
        """The frame rate over the canvas's top right, if Config's Show Frame Rate (FPS) is on (desktop.Viewer_Fps)."""
        existing = getattr(self, 'fps_overlay', None)
        if not getattr(cfg, 'SHOW_FPS', False):
            if existing is not None:
                if hasattr(existing, 'timer'):
                    existing.timer.stop()
                existing.hide()
                self._update_window_minimum_width()
                self.reposition_expand_btn()
            else:
                self.fps_overlay = None
            return

        if existing is not None:
            existing.show()
            existing.raise_()
            self._update_window_minimum_width()
            self.reposition_expand_btn()
            return

        def edge_detail():
            layer = getattr(self, 'edge_layer', None)
            visual = getattr(layer, 'visual', None)
            if visual is None or not layer.visible:
                return 1
            return getattr(visual, 'detail', 1)
        def picture_state():
            """What the picture depends on besides the scene nodes' own redraw requests: the camera's
            view, the canvas's size and background, and the edge layer's state."""
            rect = self.view.camera.rect
            visual = getattr(getattr(self, 'edge_layer', None), 'visual', None)
            edges = None if visual is None else (
                getattr(visual, 'generation', 0), bool(visual.visible), getattr(visual, 'detail', 1))
            return (tuple(rect.pos), tuple(rect.size), tuple(self.canvas.size),
                    tuple(self.canvas.bgcolor.rgba), edges)
        self.fps_overlay = FpsOverlay(self.canvas, edge_detail, picture_state=picture_state)
        self.fps_overlay.attach()
        self.fps_overlay.show()
        self._update_window_minimum_width()
        self.reposition_expand_btn()

    def _command_line_right(self):
        """Where the command line's box may reach, in canvas px: as wide as the
        canvas less 40 px, from its left offset, and
        short of the room the top-right row takes: the Legend, Undo and Redo buttons,
        and the frame rate beside them when that is shown, with room for its
        longest text (the rate alone in a narrow window, reposition_expand_btn)."""
        left = getattr(self, 'hud_layout', {}).get("console_bg_left_offset", 20.0)
        room_left = self.canvas.size[0]
        right = left + room_left - 40.0
        overlay = getattr(self, 'fps_overlay', None)
        buttons = getattr(self, 'history_buttons', None)
        if overlay is not None and not getattr(overlay, 'isHidden', lambda: False)():
            right = min(right, self._fps_overlay_right(room_left) - overlay.widest_width() - FPS_GAP)
        elif buttons is not None:
            right = min(right, self._top_row_right(room_left) - buttons.width() - FPS_GAP)
        return right

    # show_existing_dialog is keyword-only so that a Qt signal connected to
    # this (a button's clicked(bool)) never passes it a value.
    def open_page(self, client, *, show_existing_dialog=True):
        """Open the browser page a plugin declared (the "pages" of its plugin manifest).

        client names the page, the id its event stream connects with. Its
        address, its label and that id are the manifest's, so the Viewer
        names no page. Returns whether the page opened; WebPageUnavailable
        when no plugin registered one by that client.
        """
        page = self.web_plugin_registry.page(client)
        return self._open_web_ui(
            page.path,
            page.title,
            page.client,
            show_existing_dialog=show_existing_dialog,
        )

    def open_console_window(self):
        """Open the Console window, which shows what this Viewer's process has printed, and the buttons
        pages and commands registered (add_console_button).

        Returns "opened", or "no_window" when the Viewer shows no windows (headless, or hidden and not
        shown). A Viewer started with --console keeps no output to show: its Console still opens, for the
        buttons, and says in place of the output where the output went.
        The console command reports the result.
        """
        if not self.shows_windows():
            return "no_window"
        from desktop.Console_View import show_console
        show_console(self.main_window, buttons=self.console_button_registry())
        return "opened"

    def _open_web_ui(
        self,
        path,
        label,
        client_id,
        *,
        show_existing_dialog=True,
    ):
        return open_browser_page(
            self,
            path,
            label,
            client_id,
            show_existing_dialog=show_existing_dialog,
        )

    def get_web_url(self, path="/"):
        """Return a URL served by this Viewer instance."""
        self.ensure_web_server()
        if not self.web_server_url:
            raise RuntimeError(Message("This Viewer instance's web server is unavailable."))
        return f"{self.web_server_url}/{str(path).lstrip('/')}"

    def add_console_button(self, name, label, callback, tooltip=None, icon=None):
        """Register a button for the second header row of the Console window; True when it is new.

        A page or a command declares its own, in its backend's activate: ``label`` and ``tooltip`` are
        translated, ``icon`` is the name of a bundled Lucide icon, and a click calls ``callback`` with no
        argument. A button registered while the Console is open appears in it at once, and one registered
        before it opens is there when it does. A name that is registered already changes nothing.
        """
        return self.console_button_registry().add(name, label, callback, tooltip, icon)

    def _register_persisted_console_buttons(self):
        """Run the registration command of each Console button the session had (sidebar_buttons_to_persist).

        The list comes from a layout cache, a file people share, so an entry is run only when it is a bare command
        name, once, and the command's module declares a Console button (Command_Declarations): nothing else a cache
        lists is typed at the command line. The entries that are not run are dropped from the list, so that `save`
        does not write them back, and one line says which and why.
        """
        persisted = getattr(self, 'sidebar_buttons_to_persist', None)
        if persisted is None:
            return
        if not isinstance(persisted, (list, tuple)):  # a cache can hold anything, an array too: never test its truth
            print(f"Warning: ignoring the cache's list of Console buttons: {_quoted_for_log(persisted)} is not a list.")
            self.sidebar_buttons_to_persist = []
            return
        if not persisted:
            return
        names, ignored = [], []
        for entry in persisted:
            if not isinstance(entry, str) or not entry.isidentifier():
                ignored.append(f"{_quoted_for_log(entry)} (not a bare command name)")
            elif entry in names:
                ignored.append(f"{_quoted_for_log(entry)} (listed twice)")
            elif not Command_Declarations.registers_console_button(entry):
                ignored.append(f"{_quoted_for_log(entry)} (not a command with a Console button)")
            else:
                names.append(entry)
        if ignored:
            print("Warning: ignoring entries of the cache's list of Console buttons: " + "; ".join(ignored) + ".")
            self.sidebar_buttons_to_persist = names
        for name in names:
            self.process_command(f"{name} --register-only", record_history=False, silent=True)

    def console_button_registry(self):
        """The ButtonRegistry of the Console's second header row, made when it is first needed."""
        if getattr(self, 'console_buttons', None) is None:
            from desktop.Console_View import ButtonRegistry
            self.console_buttons = ButtonRegistry()
        return self.console_buttons

    def _slider_row_width(self):
        """The canvas width the slider row needs for nothing in it to overlap.

        From the left: the row's margin, the buttons, the threshold box and the slider at
        its least (SLIDER_MIN_WIDTH), the gap, and the Zoom box with its margin at the right
        (position_slider_overlay lays them out so). 0 while the row is not built.
        """
        overlay, box = getattr(self, 'slider_overlay', None), getattr(self, 'zoom_box', None)
        hud_layout = getattr(self, 'hud_layout', None)
        if overlay is None or box is None or hud_layout is None:
            return 0
        # Measured in the stylesheets' fonts, as the row is laid out.
        for widget in (overlay, box, *overlay.findChildren(QtWidgets.QWidget)):
            widget.ensurePolished()
        overlay.layout().invalidate()
        return (SLIDER_ROW_LEFT + overlay.layout().minimumSize().width() + SLIDER_BOX_GAP
                + box.sizeHint().width() + round(hud_layout["status_x_offset"]))

    def _top_row_width(self):
        """The canvas width the top-right row needs for the command line to keep COMMAND_LINE_MIN_WIDTH beside it.

        From the left: the command line's offset and least width, then (FPS_GAP between each) the frame rate when
        the Viewer has one (the rate alone, which is what shows when the room is short), the Legend, Undo and Redo
        buttons, and 10 px right of them (_top_row_right). 0 while the buttons are not built.
        """
        buttons = getattr(self, 'history_buttons', None)
        if buttons is None:
            return 0
        command_left = getattr(self, 'hud_layout', {}).get("console_bg_left_offset", 20.0)
        need = command_left + COMMAND_LINE_MIN_WIDTH + FPS_GAP + buttons.width()
        overlay = getattr(self, 'fps_overlay', None)
        if overlay is not None and not getattr(overlay, 'isHidden', lambda: False)():
            need += FPS_GAP + overlay.widest_width(rate_only=True)
        need += 10
        return math.ceil(need)

    def _update_window_minimum_width(self):
        """Keep the window wide enough for the slider row and for the top-right row.

        The slider row needs _slider_row_width and the top-right row _top_row_width (the command line's
        least width beside the frame rate, the Legend, Undo and Redo buttons).
        """
        window = getattr(self, 'main_window', None)
        if window is not None:
            window.setMinimumWidth(max(self._slider_row_width(), self._top_row_width()))


    def start_web_server(self):
        try:
            from web_ui import Web_Server
            self.web_server = Web_Server.start_server(self)
            port = int(self.web_server.server_address[1])
            self.web_server_url = f"http://{Web_Server.LOOPBACK_HOST}:{port}"
            print(f"WebServer started at {self.web_server_url}")
            return True
        except Exception as e:
            self.web_server = None
            self.web_server_url = None
            print(f"Error starting WebServer: {e}")
            return False

    def ensure_web_server(self):
        """Keep this Viewer attached to one live local web server."""
        from web_ui import Web_Server

        current_server = getattr(self, "web_server", None)
        if Web_Server.is_running(current_server):
            return current_server
        try:
            self.web_server = Web_Server.ensure_server(self, current_server)
        except Exception as error:
            self.web_server = None
            self.web_server_url = None
            raise RuntimeError(
                Message("This Viewer instance's web server is unavailable: {error}", error=error)
            ) from error
        port = int(self.web_server.server_address[1])
        self.web_server_url = f"http://{Web_Server.LOOPBACK_HOST}:{port}"
        print(f"WebServer restarted at {self.web_server_url}")
        return self.web_server

    def shutdown_web_server(self):
        """Release this Viewer's local web server and port exactly once."""
        from web_ui import Web_Server

        server = getattr(self, "web_server", None)
        try:
            Web_Server.stop_server(server)
        except Exception as error:
            print(f"Error stopping WebServer: {error}")
        finally:
            if getattr(self, "web_server", None) is server:
                self.web_server = None
                self.web_server_url = None

    def broadcast_event(self, event):
        if hasattr(self, 'web_server') and self.web_server:
            with self.web_server.queues_lock:
                queues = list(self.web_server.event_queues)
            for q in queues:
                q.put(event)

    def broadcast_metadata_state(self):
        """Broadcast metadata rows and schema as one authoritative state."""
        if not _web_clients_connected(self):
            # Building the rows costs seconds on a large network, and no page
            # is listening. A page that connects later is sent the full
            # current state by get_initial_web_state.
            return
        self.broadcast_event({
            "type": "state_updated",
            "visible_mask": self.visible_mask.tolist(),
            "selected_indices": self.selected_indices,
            "metadata": self.get_serializable_metadata(),
            "columns": ["Node ID"] + list(self.metadata.keys()),
            "types": {
                key: entry["type"] for key, entry in self.metadata.items()
            },
        })

    def handle_web_action(self, data):
        action = data.get("action")
        if action in self.web_action_handlers:
            self.web_action_handlers[action](data)
        else:
            print(f"Warning: No handler registered for web action '{action}'")

    def get_serializable_metadata(self):
        row_count = self.n_nodes
        node_ids = [str(header) for header in self.full_headers[:row_count]]
        if len(node_ids) < row_count:
            raise IndexError("full_headers is shorter than n_nodes")
        keys = ["id", "Node ID"]
        columns = [range(row_count), node_ids]
        for key, entry in self.metadata.items():
            if key in ("id", "Node ID"):
                # The web table finds a row by these two keys, so no
                # metadata column may overwrite them.
                continue
            keys.append(key)
            columns.append(_web_table_column(entry["values"], row_count))
        # Each column is converted once, then the columns are zipped into rows.
        return [dict(zip(keys, row)) for row in zip(*columns)]

    def get_initial_web_state(self):
        state = {
            "rows": self.get_serializable_metadata(),
            "columns": ["Node ID"] + [k for k in self.metadata.keys() if k.lower() != "length"],
            "selected_indices": self.selected_indices,
            "visible_mask": self.visible_mask.tolist(),
        }
        registry = getattr(self, "web_plugin_registry", None)
        if registry is not None:
            return registry.apply_state_providers(state)
        return state

    def on_mouse_wheel(self, event):
        self._hud_timer.start()
        ctrl = 'Control' in event.modifiers or 'Meta' in event.modifiers
        # event.delta[1] is > 0 for scroll up, < 0 for scroll down. macOS and some mouse drivers send
        # Shift + wheel as a sideways scroll, whose notches are in delta[0] (the same way round).
        notches = event.delta[1] or event.delta[0]

        # ---> Ctrl + wheel notches make a turn, which goes on only while Ctrl is held <---
        if getattr(self, '_wheel_turn', None) is not None and not (ctrl and not event.buttons):
            self._end_wheel_turn()

        # ---> Rotate selected nodes if right-click dragging <---
        if getattr(self, 'is_multi_dragging', False) and 2 in event.buttons:
            event.handled = True
            if getattr(self, '_drag_turn', None) is not None:
                return  # a Ctrl + right-drag is turning them already: one turn at a time
            self._note_view_motion()
            # The wheel is no click either, nor is the Shift click it follows any more.
            self._drag_in_click = False
            self._remove_on_click = None
            # A high-resolution wheel or a touchpad reports a fraction of a notch.
            center = self.drag_start_mouse
            self.drag_start_nodes_pos[:] = _rotated_about(
                self.drag_start_nodes_pos, center, notches * ROTATE_DEGREES_PER_NOTCH)

            # The move the last mouse move gave (on_mouse_move), not one worked out again: Shift
            # holds a move to a line, and pressing it to turn must not snap a diagonal move onto
            # a line. The line applies at the next move.
            self.pos[self.selected_indices, :2] = (
                self.drag_start_nodes_pos + getattr(self, '_drag_translation', 0.0))

            self._redraw_moved_nodes()
            return

        # ---> Ctrl + wheel with nodes selected turns them about the cursor <---
        # The camera is kept from zooming by _camera_mouse_event, which asks the same question.
        if self._wheel_turns_nodes(event):
            if notches:
                self._turn_by_wheel(event, notches)
            event.handled = True

    def _wheel_turns_nodes(self, event):
        """Whether a wheel notch turns the selected nodes (Ctrl or Cmd + wheel, no button held, a
        selection, a layout whose nodes move) and so does not zoom; on_mouse_wheel turns them and
        _camera_mouse_event keeps the camera still."""
        modifiers = getattr(event, 'modifiers', ())
        return (('Control' in modifiers or 'Meta' in modifiers) and not getattr(event, 'buttons', ())
                and bool(self.selected_indices) and not knn_topology_layout(cfg))

    def _turn_by_wheel(self, event, notches):
        """Ctrl + wheel with a selection: turn it ROTATE_DEGREES_PER_NOTCH a notch about the cursor.

        The first notch of a turn takes the cursor's place in the network as the pivot, which
        stays until the turn ends (_end_wheel_turn); the notches are one undo step, and Esc
        puts the nodes back as they were (_cancel_drag).
        """
        self._note_view_motion()
        turn = getattr(self, '_wheel_turn', None)
        if turn is None:
            pivot = self.canvas.scene.node_transform(self.view.scene).map(event.pos)[:2]
            indices = np.array(self.selected_indices, dtype=np.intp)
            if not _viewer_live_sim_running(self):
                # The snapshot is taken as a node press takes it, and Esc takes it back as it does.
                history = getattr(self, 'position_history', [])
                kept = (list(history), list(getattr(self, 'redo_stack', [])))
                self._save_state()
                self._press_history = (kept, history[-1] if history else None)
            self._wheel_turn = turn = _Turn(indices, self.pos[indices, :2].copy(), pivot)
            if _viewer_live_sim_running(self):
                self.live_sim.begin_pin(indices, turn.start)
        self._show_turn(turn, turn.degrees + notches * ROTATE_DEGREES_PER_NOTCH)
        self._restart_timer('_wheel_turn_timer', WHEEL_TURN_IDLE_SECONDS, self._end_wheel_turn)

    def _show_turn(self, turn, degrees):
        """Put the nodes of turn where degrees about its pivot takes them, and show them and the angle.

        The status line gives the angle to a tenth of a degree, wrapped into (-180, 180]: after a
        few circles it reads where the nodes stand, not 2869. turn.degrees keeps the whole turn.
        """
        turn.degrees = degrees
        self.pos[turn.indices, :2] = _rotated_about(turn.start, turn.pivot, degrees)
        self._redraw_moved_nodes()
        tenths = round(degrees, 1)  # rounded before it is wrapped, so that -179.96 reads 180, not -180
        shown = f"{round(180.0 - (180.0 - tenths) % 360.0, 1) + 0.0:g}"
        if shown != turn.shown:
            turn.shown = shown
            self._show_click_status(Message("Rotate {angle}°", angle=shown))

    def _press_step_began(self):
        """The nodes a press on a node holds have moved: its undo step is real now, and the buttons show it."""
        if getattr(self, '_press_unmoved', False):
            self._press_unmoved = False
            self._refresh_history_buttons()

    def _redraw_moved_nodes(self):
        """The nodes of a drag or a turn have moved: show them, as a drag does, without telling the web pages."""
        if _viewer_live_sim_running(self):
            wheel_turn = getattr(self, '_wheel_turn', None)
            drag_turn = getattr(self, '_drag_turn', None)
            if wheel_turn is not None:
                indices = wheel_turn.indices
            elif drag_turn is not None:
                indices = drag_turn.indices
            else:
                indices = self.selected_indices
            self.live_sim.update_pin(indices, self.pos[indices, :2])
            self._apply_live_positions_fast()
            return
        self._press_step_began()
        if low_resource_drawing(cfg):
            self._move_dragged_nodes()
        else:
            # A drag moves the selection without changing it: the web pages heard of it on press.
            self.update_selection_visual(broadcast=False)

    def _end_wheel_turn(self, event=None, redraw=None):
        """The turn Ctrl + wheel notches made is over: Ctrl was let go, a button pressed, or a second passed.

        Under Low Resource Mode's Update Colors After Mouse Release the colours and the pick are
        made again now, as a release does (redraw says so for a turn that has put the nodes back).
        """
        turn, self._wheel_turn = getattr(self, '_wheel_turn', None), None
        if turn is None:
            return
        timer = getattr(self, '_wheel_turn_timer', None)
        if timer is not None:
            timer.stop()
        if _viewer_live_sim_running(self):
            self.live_sim.end_pin(turn.indices, self.pos[turn.indices, :2])
            if redraw:
                self._apply_live_positions_fast()
            self._resume_command_queue()
            return
        self._settle_press_history()  # the turn's step stays unless the nodes are where they were
        self._press_history = None  # no cancelling now
        if low_resource_drawing(cfg) if redraw is None else redraw:
            self.update_selection_visual(broadcast=False)
        self._resume_command_queue()

    @staticmethod
    def _angle_about(turn, mouse_world):
        """The angle (radians) of a place in the network about the pivot of turn."""
        return float(np.arctan2(mouse_world[1] - turn.pivot[1], mouse_world[0] - turn.pivot[0]))

    @staticmethod
    def _clear_of_pivot(turn, transform, cursor):
        """Whether the cursor, at canvas place cursor, is outside the dead zone around the pivot of turn.

        The pivot is a place in the network, so its canvas place is looked up each time: the
        dead zone stays round it if the view changes meanwhile.
        """
        pivot = transform.imap(turn.pivot)[:2]
        return np.hypot(*(np.asarray(cursor[:2], dtype=float) - pivot)) >= ROTATE_DEAD_ZONE_PIXELS

    def _turn_by_drag(self, turn, event, mouse_world, transform):
        """The pointer moved during a Ctrl + right-drag: turn the nodes by the angle it has swept about the pivot.

        The angle is added up from the changes between one move and the next, each taken the
        short way round, so that the pointer can go round more than once. It holds still within
        ROTATE_DEAD_ZONE_PIXELS of the pivot, the press point; Shift rounds it to ROTATE_SNAP_DEGREES.
        The pointer's first move out of the dead zone only takes the angle it is at as the one to
        turn from (`last` is None until then), so the nodes do not jump.
        """
        if not self._clear_of_pivot(turn, transform, event.pos):
            return
        angle = self._angle_about(turn, mouse_world)
        if turn.last is not None:
            change = angle - turn.last
            turn.swept += np.arctan2(np.sin(change), np.cos(change))
        turn.last = angle
        degrees = float(np.degrees(turn.swept))
        if 'Shift' in event.modifiers:
            degrees = round(degrees / ROTATE_SNAP_DEGREES) * ROTATE_SNAP_DEGREES
        self._show_turn(turn, degrees)

    def on_mouse_move(self, event):
        # ---> -1. THE REST OF A DRAG THAT ESC CANCELLED <---
        # The right button is still down: its moves do nothing (and the camera, which takes a
        # right-drag for a zoom, is told they are handled), until the button is let go.
        if getattr(self, '_drag_cancelled', False):
            if 2 in event.buttons:
                event.handled = True
                return
            self._drag_cancelled = False  # the release was missed

        tr = self.canvas.scene.node_transform(self.view.scene)
        mouse_world = tr.map(event.pos)[:2]

        # ---> 0. FAILSAFE: CATCH MISSED MOUSE RELEASES <---
        # If we are dragging or boxing, but the right button is NO LONGER held down:
        if getattr(self, 'is_multi_dragging', False) or getattr(self, 'is_box_selecting', False):
            if 2 not in event.buttons:
                self.on_mouse_release(event)
                return

        # ---> 1. MULTI-NODE DRAGGING <---
        if getattr(self, 'is_multi_dragging', False):
            self._note_view_motion()
            event.handled = True
            # A press that may still be a click (Shift on a selected node, or Ctrl) leaves the nodes
            # where they are until the pointer has gone CLICK_DISTANCE_PIXELS from it: then it is
            # a drag, and no click.
            if getattr(self, '_drag_in_click', False):
                moved = np.asarray(event.pos[:2], dtype=float) - np.asarray(self.drag_start_screen[:2], dtype=float)
                if np.hypot(*moved) < CLICK_DISTANCE_PIXELS:
                    return
                self._drag_in_click = False
                self._remove_on_click = None
            turn = getattr(self, '_drag_turn', None)
            if turn is not None:
                self._turn_by_drag(turn, event, mouse_world, tr)
                return
            delta = mouse_world - self.drag_start_mouse
            if 'Shift' in event.modifiers:
                delta = _snapped_offset(delta)  # held to a line, one of eight directions
            self._drag_translation = delta  # the wheel turns the nodes without moving them
            self.pos[self.selected_indices, :2] = self.drag_start_nodes_pos + delta
            self._redraw_moved_nodes()
            return
        # ---> 2. BOX SELECTION DRAWING <---
        if getattr(self, 'is_box_selecting', False):
            x0, y0 = self.drag_start_mouse
            x1, y1 = mouse_world
            
            rect_pts = np.array([
                [x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]
            ], dtype=np.float32)
            self.selection_box.set_data(
                pos=rect_pts,
            )
            
            # --- Dynamic Highlighting Math ---
            if not low_resource_drawing(cfg):
                min_x, max_x = min(x0, x1), max(x0, x1)
                min_y, max_y = min(y0, y1), max(y0, y1)
                xs = self.pos[:, 0]
                ys = self.pos[:, 1]
                mask = (xs >= min_x) & (xs <= max_x) & (ys >= min_y) & (ys <= max_y) & self.visible_mask
                box_indices = set(np.flatnonzero(mask).tolist())
                
                pre_drag = getattr(self, '_pre_drag_selection', set())
                
                if 'Shift' in event.modifiers:
                    current_selection = pre_drag ^ box_indices          # Toggle
                else:
                    current_selection = box_indices                     # Replace

                prev_selection = getattr(self, '_last_box_selection', None)
                if prev_selection is None:
                    prev_selection = set(self.selected_indices)
                if current_selection != prev_selection:
                    self._last_box_selection = current_selection
                    self.selected_indices = list(current_selection)
                    self._note_hand_selection()
                    # Under Low Resource Mode's Update Web Pages After Mouse Release the web
                    # pages (the Meta Data sheet) hear of it once, on release.
                    unsent = low_resource_webserver(cfg)
                    self.update_selection_visual(broadcast=not unsent)
                    self._box_selection_unsent = getattr(self, '_box_selection_unsent', False) or unsent
                else:
                    self._last_box_selection = prev_selection
                    canvas_update = getattr(getattr(self, 'canvas', None), 'update', None)
                    if callable(canvas_update):
                        canvas_update()

            event.handled = True
            return
        # ---> 3. PANNING HUD OVERLAY <---
        # Update if we are panning (Left Click Drag only)
        if 1 in event.buttons:
            self._hud_timer.start()

        # ---> 4. HOVER EFFECT <---
        if not event.buttons:
            previous = getattr(self, 'hovered_node_idx', None)
            hovered = self.pick_hovered_node(event.pos)
            if hovered != previous:
                self.hovered_node_idx = hovered
                self._show_hover_change(previous)

    def _resume_command_queue(self):
        """A drag or box selection ended: a command result that waited for it applies now."""
        queue = getattr(self, 'command_queue', None)
        if queue is not None and queue.pending():
            queue.resume()

    def _cancel_drag(self):
        """Esc, or Ctrl+Z, during a right-button drag, or Esc during a turn by Ctrl + wheel: put everything back as it was at the start.

        A drag of selected nodes puts each node back where it was, a turn of the wheel or of
        Ctrl + right-drag undone too, and leaves the selection as the press made it. The snapshot
        the press took for undo is taken off the history (_take_back_press_history): it holds the
        positions as they were, which are now the positions again, and undo does not restore
        a selection, so it would be a step that undoes nothing. A selection box is hidden and
        the selection from before the press comes back. The rest of the drag does nothing
        (_drag_cancelled), and a command that waited for the drag goes on, as on release. A turn
        by Ctrl + wheel notches puts the nodes back the same way and ends.

        Returns whether there was a drag or a turn to cancel.
        """
        turn = getattr(self, '_wheel_turn', None)
        if turn is not None:
            self.pos[turn.indices, :2] = turn.start
            self._take_back_press_history()
            self._end_wheel_turn(redraw=False)
            if _viewer_live_sim_running(self):
                self._apply_live_positions_fast()
            else:
                self.update_selection_visual(broadcast=False)
            self._clear_turn_status(turn)
            self.canvas.update()
            return True
        if cancel_selection_gesture(self):
            self.canvas.update()
            return True
        if getattr(self, 'is_multi_dragging', False):
            self.is_multi_dragging = False
            press = getattr(self, '_node_drag_press', None)
            if press is not None:
                indices, positions = press
                self.pos[indices, :2] = positions
            self._take_back_press_history()
            turn = self._clear_drag_gesture()
            if turn is not None:
                self._clear_turn_status(turn)
            if _viewer_live_sim_running(self):
                if press is not None:
                    self.live_sim.end_pin(press[0], press[1])
                else:
                    self.live_sim.end_pin()
                if getattr(self, '_drag_selection_unsent', False):
                    self.broadcast_event({"type": "selection_changed", "indices": self.selected_indices})
                self._drag_selection_unsent = False
                self._apply_live_positions_fast()
            else:
                # As a release does: the colours, the edges and the picks for the nodes' places, and
                # the web pages told of the selection if the press held it back.
                self.update_selection_visual(broadcast=getattr(self, '_drag_selection_unsent', True))
                self._drag_selection_unsent = False
        elif getattr(self, 'is_box_selecting', False):
            self.is_box_selecting = False
            self._last_box_selection = None
            self.selection_box.visible = False
            press = getattr(self, '_box_press', None)
            if press is not None:
                selection, epoch = press
                if self.selected_indices != selection:
                    # A live box told the web pages of each selection it made, unless they were
                    # left to hear once, on release: then they still have this one.
                    unsent = getattr(self, '_box_selection_unsent', False)
                    self.selected_indices = list(selection)
                    self.update_selection_visual(broadcast=not unsent)
                self.selection_epoch = epoch  # as if the box had not been drawn
            self._box_selection_unsent = False
        else:
            return False
        self._drag_cancelled = True
        self.canvas.update()
        self._resume_command_queue()
        return True

    def _remove_if_clicked(self, event):
        """The right button was let go: remove the node a Shift press found selected, if this is a click.

        A release within CLICK_DISTANCE_PIXELS of the press, and no move beyond it before (a drag
        forgets the node: _remove_on_click), removes the node from the selection. Returns whether it did.
        """
        node_idx = getattr(self, '_remove_on_click', None)
        if node_idx is None or getattr(event, 'button', None) == 1:
            return False
        self._remove_on_click = None
        moved = np.asarray(event.pos[:2], dtype=float) - np.asarray(self.drag_start_screen[:2], dtype=float)
        if np.hypot(*moved) >= CLICK_DISTANCE_PIXELS or node_idx not in self.selected_indices:
            return False
        self.selected_indices = [index for index in self.selected_indices if index != node_idx]
        self._note_hand_selection()
        return True

    def _clear_drag_gesture(self):
        """A drag of nodes is over, by a release or by Esc: what only it held is forgotten."""
        turn, self._drag_turn = getattr(self, '_drag_turn', None), None
        self._drag_in_click = False
        self._remove_on_click = None
        return turn

    def _clear_turn_status(self, turn):
        """Take the angle of a turn that was cancelled off the status line, leaving a command being typed there."""
        if turn.shown is None:
            return
        if getattr(self, 'console_mode', False):
            self._update_console_text()
        else:
            Command_Engine.show_status(self, "")

    def _take_back_press_history(self):
        """Undo's history as it was before the press of a cancelled drag: the press's snapshot
        off the end, and the steps it cleared from redo given back. Left as it is when
        something else has been added since."""
        press = getattr(self, '_press_history', None)
        self._press_history = None
        self._press_unmoved = False
        history = getattr(self, 'position_history', None)
        redo = getattr(self, 'redo_stack', None)
        if press is None or not history or redo is None:
            return
        (history_before, redo_before), snapshot = press
        if history[-1] is snapshot:
            history[:] = history_before
            redo[:] = redo_before
            self._refresh_history_buttons()

    def _settle_press_history(self):
        """The press on a node, or the turn by Ctrl + wheel, is over: keep its undo step only if it moved the nodes.

        The snapshot the press took holds the nodes' places and the rest of the state, never the
        selection (_cancel_drag says why). A press that left the places as they were, whatever it
        did to the selection (a Ctrl + right-click in a UMAP Viewer, where nothing can move, a
        Shift click that only added or removed a node, a Ctrl + right-drag that never left the
        dead zone), would leave a step that undoes nothing, so it is taken off the history as
        Esc takes it, with the steps it cleared from redo given back (_take_back_press_history).
        A turn by Ctrl + wheel notches that ends at 0 degrees, or at any whole number of circles,
        leaves no step either.
        """
        press = getattr(self, '_press_history', None)
        if press is None:
            return  # no press on a node, and no turn, is waiting
        if press[1] is not None and _holds_same_bits(self.pos, press[1].get('pos')):
            self._take_back_press_history()  # the buttons are told there
        else:
            self._press_step_began()  # a step that stays shows on the buttons whether or not the moves did
        self._press_history = None

    def pick_hovered_node(self, cursor):
        """The node a cursor at canvas position cursor hovers: the topmost one
        whose drawn shape covers the pixel under it, or, over no node, the
        one drawn within a pixel of it (desktop.Viewer_Markers.MarkerPicker).
        Clicks act on this node too, so a click acts on what is highlighted."""
        picker = getattr(self, '_marker_picker', None)
        markers = getattr(self, 'markers', None)
        if picker is None or markers is None or not markers.visible:
            return None
        if _viewer_live_sim_running(self):
            return picker.pick_live(markers.transforms, cursor, self.canvas.pixel_scale, self.pos)
        return picker.pick(markers.transforms, cursor, self.canvas.pixel_scale)

    def _show_hover_change(self, previous):
        """Show hovered_node_idx, the hover having left node previous.

        When nothing else has changed since update_nodes sent the markers,
        only the two nodes' face colours are sent (desktop.Viewer_Markers);
        otherwise every marker is, as update_nodes does for any other change.
        A capture (commands/print.py) leaves the hover colour out, and the
        Viewer stays at work while it draws: the markers are then left as they
        are, so that the capture does not take the mouse moving for a change of
        the network. The HUD follows the mouse all the same.
        """
        if getattr(self, 'transient_marks_hidden', False):
            self.canvas.update()
            self._update_hud_elements()
            return
        if _viewer_live_sim_running(self):
            order = getattr(self, '_submitted_marker_node_order', None)
            ring_mask = getattr(self, '_submitted_marker_ring_mask', None)
            if order is not None and ring_mask is not None:
                import matplotlib.colors as mcolors
                if recolor_hovered_markers(
                    self.markers, order, ring_mask,
                    self.current_colors, mcolors.to_rgba(_resolve_for_viewer(self, "HOVER_COLOR")),
                    previous, self.hovered_node_idx,
                ):
                    self._submitted_marker_data = None
                    self.canvas.update()
                    return
        hover = getattr(self, '_hover_markers', None)
        if hover is not None and hover.apply(self, previous, self.hovered_node_idx):
            # The markers now differ from what update_nodes sent.
            self._submitted_marker_data = None
            self.canvas.update()
            self._update_hud_elements()
            return
        self.update_nodes()
    
    def on_mouse_release(self, event):
        # ---> 0. THE RELEASE THAT ENDS A DRAG ESC CANCELLED <---
        # Nothing is left to do: not the box, nor the right-click's clearing of the selection.
        if getattr(self, '_drag_cancelled', False) and getattr(event, 'button', None) == 2:
            self._drag_cancelled = False
            event.handled = True
            return

        # ---> 0.5 LEFT RELEASE: COPY WHAT A SHIFT PRESS CHOSE <---
        if getattr(event, 'button', None) == 1 and self._copy_on_release(event):
            event.handled = True
            return

        # ---> 1. MULTI-DRAG RELEASE <---
        removed = self._remove_if_clicked(event)
        if removed:
            self._show_selection_status()
        if getattr(self, '_wheel_turn', None) is None:  # a turn of the wheel settles its own step
            self._settle_press_history()  # no cancelling now: the press's step stays, or goes
        if getattr(self, 'is_multi_dragging', False):
            self.is_multi_dragging = False
            press = getattr(self, '_node_drag_press', None)
            self._node_drag_press = self._press_history = None  # no cancelling now
            self._clear_drag_gesture()
            if _viewer_live_sim_running(self):
                drag_indices = press[0] if press is not None else np.asarray(self.selected_indices, dtype=np.intp)
                if len(drag_indices):
                    self.live_sim.end_pin(drag_indices, self.pos[drag_indices, :2])
                else:
                    self.live_sim.end_pin()
                unsent = getattr(self, '_drag_selection_unsent', False)
                self._drag_selection_unsent = False
                if removed:
                    self.update_selection_visual(broadcast=True)
                else:
                    if unsent:
                        self.broadcast_event({"type": "selection_changed", "indices": self.selected_indices})
                    self._apply_live_positions_fast()
            else:
                # A node removed from the selection is news for the web pages, held back or not.
                self.update_selection_visual(broadcast=removed or getattr(self, '_drag_selection_unsent', True))
                self._drag_selection_unsent = False
            self._resume_command_queue()
            event.handled = True
            return
        if removed:  # nothing could be dragged (the kNN layout), but the click removed the node
            self.update_selection_visual()
            event.handled = True
            return
            
        # ---> 2. FINALIZE BOX SELECTION <---
        if getattr(self, 'is_box_selecting', False):
            self.is_box_selecting = False
            self._last_box_selection = None
            self.selection_box.visible = False
            press, self._box_press = getattr(self, '_box_press', None), None  # no cancelling now
            had_selection = bool(press[0]) if press is not None else True
            
            tr = self.canvas.scene.node_transform(self.view.scene)
            mouse_world = tr.map(event.pos)[:2]
            x0, y0 = self.drag_start_mouse
            x1, y1 = mouse_world
            
            # Calculate drag distance in screen coordinates (pixels)
            drag_start_screen = getattr(self, 'drag_start_screen', None)
            if drag_start_screen is None:
                drag_start_screen = event.pos
            dx = event.pos[0] - drag_start_screen[0]
            dy = event.pos[1] - drag_start_screen[1]
            drag_dist_screen = np.hypot(dx, dy)
            
            if low_resource_drawing(cfg) and drag_dist_screen >= CLICK_DISTANCE_PIXELS:
                min_x, max_x = min(x0, x1), max(x0, x1)
                min_y, max_y = min(y0, y1), max(y0, y1)
                xs = self.pos[:, 0]
                ys = self.pos[:, 1]
                mask = (xs >= min_x) & (xs <= max_x) & (ys >= min_y) & (ys <= max_y) & self.visible_mask
                box_indices = set(np.where(mask)[0].tolist())
                
                pre_drag = getattr(self, '_pre_drag_selection', set())
                
                if 'Shift' in event.modifiers:
                    current_selection = pre_drag ^ box_indices          # Toggle
                else:
                    current_selection = box_indices                     # Replace
                    
                self.selected_indices = list(current_selection)
                self._note_hand_selection()
                self.update_selection_visual()
                self._box_selection_unsent = False

            # Single click detection (no drag distance in screen pixels)
            if drag_dist_screen < CLICK_DISTANCE_PIXELS:
                # Over an empty selection a click changes nothing: no new selection for the
                # commands (_note_hand_selection), no news for the pages, no redraw.
                if 'Shift' not in event.modifiers and self.selected_indices:
                    self.selected_indices = []
                    self._note_hand_selection()
                    self.update_selection_visual()
                    self._box_selection_unsent = False
            # A live box under Update Web Pages After Mouse Release sent nothing as it moved.
            if getattr(self, '_box_selection_unsent', False):
                self._box_selection_unsent = False
                self.broadcast_event({"type": "selection_changed", "indices": self.selected_indices})

            self._show_selection_status(had_selection)
            self._resume_command_queue()
                
            event.handled = True
            return

    # =====================================================================
    # Live In-Session Controls (Reload Edges, Physics, Visual, Recompute)
    # =====================================================================

    def _selected_fasta_headers_for_reload(self):
        records = getattr(self, "_selected_fasta_records", None)
        if records:
            return [header for header, _ in records]
        fasta_path = getattr(cfg, "NODE_FASTA_FILE", "")
        if fasta_path and os.path.isfile(fasta_path):
            records = _load_selected_fasta_records(fasta_path)
            self._selected_fasta_records = records
            return [header for header, _ in records]
        return list(getattr(self, "full_headers", ()))

    def _rebuild_edge_layer_and_caches(self, new_edges, new_edge_scores):
        """Swap loaded topology arrays, invalidate caches, and rebuild the VisPy edge layer."""
        old_layer = getattr(self, "edge_layer", None)
        use_pos_tex = None
        if old_layer is not None:
            use_pos_tex = getattr(old_layer, "uses_position_texture", None)
            old_visual = getattr(old_layer, "visual", None)
            if old_visual is not None:
                try:
                    old_visual.parent = None
                except Exception:
                    pass
            old_cache = getattr(old_layer, "image_cache", None)
            if old_cache is not None and hasattr(old_cache, "free"):
                try:
                    old_cache.free()
                except Exception:
                    pass

        edges_arr = np.ascontiguousarray(
            np.asarray(new_edges, dtype=np.int32).reshape(-1, 2)
            if len(new_edges)
            else np.zeros((0, 2), dtype=np.int32)
        )
        scores_arr = np.ascontiguousarray(
            np.asarray(new_edge_scores, dtype=np.float32).reshape(-1)
            if len(new_edge_scores)
            else np.zeros((0,), dtype=np.float32)
        )
        self.edges = edges_arr
        self.edge_scores = scores_arr
        self.connectivity = (
            np.column_stack((edges_arr, scores_arr)).astype(np.float32)
            if len(edges_arr)
            else np.zeros((0, 3), dtype=np.float32)
        )

        # Invalidate every topology-keyed cache so selection, MSF, and edge filters rebuild cleanly.
        self._adjacency_index_cache = None
        self._selection_neighbours = None
        self._msf_cache = None
        self._slider_sorted_scores_cache = None
        self._edge_filter_cache = None

        view = getattr(self, "view", None)
        if len(self.edges) > 0 and view is not None and getattr(view, "scene", None) is not None:
            edge_rgba = self._resolved_edge_rgba()
            self.edge_layer = ViewerEdges(
                view.scene,
                self.edges,
                self.edge_scores,
                self.pos,
                color=edge_rgba,
                width=float(getattr(cfg, "EDGE_WIDTH", 1.0)),
                use_position_texture=use_pos_tex,
                motion=make_edge_layer_motion(cfg),
            )
            self.edge_layer._applied_color = edge_rgba
            visual = getattr(self.edge_layer, "visual", None)
            if visual is not None and hasattr(visual, "order"):
                # Keep edges behind markers (whose default order is 0).
                visual.order = -1
        else:
            self.edge_layer = None

    def _rebuild_slider_for_edges(self, *, top_percent, similarity_threshold):
        """Reset bottom threshold slider bounds and mode (`Top %` vs `Score`) for reloaded edges."""
        scores = getattr(self, "edge_scores", None)
        if top_percent is not None:
            min_val = float(np.min(scores)) if scores is not None and len(scores) > 0 else 0.0
        elif similarity_threshold is not None:
            min_val = float(similarity_threshold)
        elif scores is not None and len(scores) > 0:
            min_val = float(np.min(scores))
        else:
            min_val = 0.0

        max_val = float(np.max(scores)) if scores is not None and len(scores) > 0 else (min_val + 1.0)
        if min_val >= max_val:
            max_val = min_val + 1.0

        self.min_threshold = float(min_val)
        self.max_threshold = float(max_val)
        self.current_slider_threshold = float(min_val)
        self._slider_top_edge_percent = None if top_percent is None else float(top_percent)
        self._slider_percent_mode = top_percent is not None
        self._slider_sorted_scores_cache = None
        self._score_readout_decimals = score_scale_decimals(self.min_threshold, self.max_threshold)

        box = getattr(self, "threshold_box", None)
        slider = getattr(self, "slider", None)
        if box is not None and slider is not None:
            box_blocked = box.blockSignals(True)
            slider_blocked = slider.blockSignals(True)
            try:
                if self._slider_percent_mode:
                    box.set_percent_scale(self._slider_top_edge_percent)
                    box.setToolTip(translate(
                        "Viewer",
                        "Top percentage of all possible node pairs to display (from {top}% down to 0%). "
                        "Type a percentage, or use the arrows or the mouse wheel over the box.",
                    ).format(top=f"{self._slider_top_edge_percent:g}"))
                    start = 0
                    self.current_slider_percent = box.value_at(start)
                    self.current_slider_threshold = self._threshold_for_edge_percent(
                        self.current_slider_percent
                    )
                else:
                    box.set_scale(self.min_threshold, self.max_threshold)
                    box.setToolTip(translate(
                        "Viewer",
                        "Minimum edge score to display. "
                        "Type a threshold, or use the arrows or the mouse wheel over the box.",
                    ))
                    start = box.position_of(self.current_slider_threshold)
                    self.current_slider_percent = None
                    self.current_slider_threshold = box.value_at(start)

                positions = box.positions
                slider.setRange(0, positions)
                slider.setSingleStep(max(1, positions // 1000))
                slider.setPageStep(max(1, positions // 100))
                slider.setValue(start)
                box.show_value(box.value_at(start))
            finally:
                box.blockSignals(box_blocked)
                slider.blockSignals(slider_blocked)

            readout = getattr(self, "threshold_drag_readout", None)
            if readout is not None:
                box.ensurePolished()
                if self._slider_percent_mode:
                    samples = score_readout_samples(
                        self.min_threshold, self.max_threshold, self._score_readout_decimals
                    )
                else:
                    samples = PERCENT_READOUT_SAMPLES
                readout.configure_width(samples, min_width=box.sizeHint().width())
        else:
            self.current_slider_percent = (
                float(top_percent) if self._slider_percent_mode else None
            )

        self._update_threshold_box_cutoff_style()
        self._update_window_minimum_width()
        if hasattr(self, "slider_overlay"):
            self.position_slider_overlay()

    def _prepare_reload_network_edges(
        self,
        *,
        alignment_score=None,
        normalization=None,
        top_edge_percent=None,
        similarity_threshold=None,
        reject_scoring_on_blast=False,
    ):
        """Validate SSN edge-reload settings on the GUI thread and return ``(spec, None)`` or ``(None, error)``."""
        from types import SimpleNamespace

        if active_layout_mode(cfg) != "ssn":
            return None, "Reload Edges is only available for SSN layouts."

        hdf5_path = getattr(cfg, "INPUT_HDF5", "")
        if not hdf5_path or not os.path.isfile(hdf5_path):
            return None, f"Network file not found: {hdf5_path or '(none)'}"

        if top_edge_percent is not None and similarity_threshold is not None:
            return None, "Specify either Top Edge % or Similarity Threshold, not both."

        try:
            net_meta = cache_manifest.validate_network_schema(hdf5_path)
            network_type = net_meta.network_type
        except Exception as error:
            return None, f"Invalid network file: {error}"

        if network_type == "blast":
            if reject_scoring_on_blast and (alignment_score is not None or normalization is not None):
                return (
                    None,
                    "Score mode and normalization are not applicable to BLAST / E-value networks; "
                    "pass only a score or top-% cutoff (e.g. 'cutoff reload 10%').",
                )
            eff_align = "global"
            eff_norm = "alignment_length"
        else:
            raw_align = (
                alignment_score
                if alignment_score is not None
                else getattr(cfg, "ALIGNMENT_SCORE", "global")
            )
            raw_norm = (
                normalization
                if normalization is not None
                else getattr(cfg, "NORM_MODE", "alignment_length")
            )
            eff_align = str(raw_align).strip().lower()
            eff_norm = str(raw_norm).strip().lower()
            if eff_align not in PROFILE_ENUM_VALUES["ALIGNMENT_SCORE"]:
                return None, f"Invalid alignment score mode: {raw_align!r}."
            if eff_norm not in PROFILE_ENUM_VALUES["NORM_MODE"]:
                return None, f"Invalid normalization mode: {raw_norm!r}."
            if eff_align == "local" and eff_norm == "alignment_length":
                return (
                    None,
                    "Normalization 'alignment_length' is unavailable for local alignment scores "
                    "(use 'shorter_sequence', 'longer_sequence', or 'average_sequence').",
                )

        eff_top = None
        eff_thr = None
        if top_edge_percent is not None:
            if isinstance(top_edge_percent, bool):
                return None, "Top Edge % must be a number."
            try:
                eff_top = float(top_edge_percent)
            except (TypeError, ValueError):
                return None, f"Invalid Top Edge %: {top_edge_percent!r}."
            lo, hi = PROFILE_RANGES["TOP_EDGE_PERCENT"]
            if not math.isfinite(eff_top) or eff_top <= lo or eff_top > hi:
                return None, f"Top Edge % must be greater than {lo:g} and at most {hi:g}."
        elif similarity_threshold is not None:
            if isinstance(similarity_threshold, bool):
                return None, "Similarity Threshold must be a number."
            try:
                eff_thr = float(similarity_threshold)
            except (TypeError, ValueError):
                return None, f"Invalid Similarity Threshold: {similarity_threshold!r}."
            if not math.isfinite(eff_thr):
                return None, "Similarity Threshold must be finite."
        else:
            from desktop.Viewer_State import top_edge_percent as _cfg_top_edge_percent
            cur_top = _cfg_top_edge_percent(cfg)
            if cur_top is not None:
                eff_top = float(cur_top)
            else:
                cur_thr = getattr(cfg, "SIMILARITY_THRESHOLD", None)
                if cur_thr is None or cur_thr == "None":
                    return None, "Provide Top Edge % or Similarity Threshold."
                eff_thr = float(cur_thr)

        prep_dict = session_config_to_viewer_settings({
            "layout_method": "ssn",
            "network_type": network_type,
            "alignment_score": eff_align,
            "normalization": eff_norm,
            "top_edge_percent": eff_top,
            "similarity_threshold": eff_thr,
        })
        prep_dict.update({
            "NODE_FASTA_FILE": getattr(cfg, "NODE_FASTA_FILE", ""),
            "INPUT_HDF5": hdf5_path,
            "INPUT_IS_EVALUE": (network_type == "blast"),
            "ALIGNMENT_SCORE": eff_align,
            "NORM_MODE": eff_norm,
            "TOP_EDGE_PERCENT": eff_top,
            "SIMILARITY_THRESHOLD": eff_thr,
        })
        spec = {
            "hdf5_path": hdf5_path,
            "network_type": network_type,
            "eff_align": eff_align,
            "eff_norm": eff_norm,
            "eff_top": eff_top,
            "eff_thr": eff_thr,
            "prep_settings": SimpleNamespace(**prep_dict),
            "selected_fasta_headers": self._selected_fasta_headers_for_reload(),
            "expected_node_count": int(getattr(self, "n_nodes", len(self.pos))),
        }
        return spec, None

    @staticmethod
    def _extract_reloaded_network_edges(spec):
        """Extract filtered edges from ``INPUT_HDF5`` off the GUI thread (pure HDF5/NumPy, no Viewer mutation)."""
        prep_settings = spec["prep_settings"]
        with h5py.File(spec["hdf5_path"], "r") as raw_data:
            expected_headers, new_edges, new_scores = prepare_network(
                raw_data,
                settings=prep_settings,
                selected_fasta_headers=spec["selected_fasta_headers"],
            )
        if len(expected_headers) != spec["expected_node_count"]:
            raise RuntimeError(
                f"Reloaded network has {len(expected_headers)} nodes, expected {spec['expected_node_count']}."
            )
        resolved_threshold = (
            float(prep_settings.SIMILARITY_THRESHOLD)
            if prep_settings.SIMILARITY_THRESHOLD is not None
            else None
        )
        return new_edges, new_scores, resolved_threshold

    def _commit_reloaded_network_edges(self, spec, new_edges, new_scores, resolved_threshold):
        """Commit extracted SSN edges on the GUI thread and reset Effective Cutoff OFF at the new baseline."""
        network_type = spec["network_type"]
        eff_align = spec["eff_align"]
        eff_norm = spec["eff_norm"]
        eff_top = spec["eff_top"]
        eff_thr = spec["eff_thr"]

        _finalize_viewer_repack(self)
        _stop_viewer_live_sim(self)

        cfg.INPUT_IS_EVALUE = (network_type == "blast")
        if network_type != "blast":
            cfg.ALIGNMENT_SCORE = eff_align
            cfg.NORM_MODE = eff_norm
        cfg.TOP_EDGE_PERCENT = eff_top
        cfg.SIMILARITY_THRESHOLD = resolved_threshold

        self._rebuild_edge_layer_and_caches(new_edges, new_scores)
        self._rebuild_slider_for_edges(
            top_percent=eff_top,
            similarity_threshold=cfg.SIMILARITY_THRESHOLD,
        )

        setter = getattr(self, "set_slider_cutoff_active", None)
        if callable(setter):
            setter(False)
        else:
            self.slider_cutoff_active = False

        prov = getattr(self, "_cache_provenance", None)
        if isinstance(prov, dict):
            self._cache_provenance = apply_provenance_overrides(
                prov,
                {
                    "ALIGNMENT_SCORE": eff_align,
                    "NORM_MODE": eff_norm,
                    "TOP_EDGE_PERCENT": eff_top,
                    "SIMILARITY_THRESHOLD": None if eff_top is not None else eff_thr,
                },
            )

        sc = getattr(self, "_session_config", None)
        if isinstance(sc, dict):
            if network_type == "blast":
                sc["alignment_score"] = None
                sc["normalization"] = None
            else:
                sc["alignment_score"] = eff_align
                sc["normalization"] = eff_norm
            sc["top_edge_percent"] = eff_top
            sc["similarity_threshold"] = None if eff_top is not None else eff_thr
            sc["edge_count"] = int(len(self.edges))

        announcer = getattr(self, "_announce_threshold", None)
        if callable(announcer):
            announcer()
        notifier = getattr(self, "_notify_cutoff_consumers", None)
        if callable(notifier):
            notifier()
        if hasattr(self, "update_edges"):
            self.update_edges()
        if hasattr(self, "update_nodes"):
            self.update_nodes()
        self._sync_simulate_button_availability()
        self._refresh_session_card()
        canvas = getattr(self, "canvas", None)
        if canvas is not None and hasattr(canvas, "update"):
            canvas.update()
        return f"Reloaded {len(self.edges):,} edges."

    def reload_network_edges(
        self,
        *,
        alignment_score=None,
        normalization=None,
        top_edge_percent=None,
        similarity_threshold=None,
    ):
        """Explicit, non-undoable SSN edge reload from ``INPUT_HDF5``.

        Preserves current node positions, colors, sizes, shapes, visibility, render
        order, clusters, groups, and selection while swapping edges and updating
        ``cfg``, ``_session_config``, ``_cache_provenance``, and the bottom slider.
        Atomic on error: leaves existing edges untouched if extraction fails.
        """
        spec, err = self._prepare_reload_network_edges(
            alignment_score=alignment_score,
            normalization=normalization,
            top_edge_percent=top_edge_percent,
            similarity_threshold=similarity_threshold,
        )
        if err is not None:
            return False, err

        try:
            new_edges, new_scores, resolved_threshold = self._extract_reloaded_network_edges(spec)
        except Exception as error:
            return False, f"Failed to reload network edges: {error}"

        msg = self._commit_reloaded_network_edges(spec, new_edges, new_scores, resolved_threshold)
        return True, msg

    @staticmethod
    def _coerce_profile_value(key, raw, default):
        """Coerce and validate one Physics or Visual profile value against Viewer_State bounds."""
        if key in VIEWER_COLOR_SETTINGS:
            normalized = normalize_color_setting(raw, key=key)
            if not is_valid_viewer_color(normalized, key=key):
                raise ValueError(f"{key}: invalid color {raw!r}.")
            return normalized
        if isinstance(default, bool):
            if isinstance(raw, bool):
                val = raw
            elif isinstance(raw, str) and raw.strip().lower() in {"true", "1", "t", "y", "yes"}:
                val = True
            elif isinstance(raw, str) and raw.strip().lower() in {"false", "0", "f", "n", "no"}:
                val = False
            else:
                raise ValueError(f"{key}: expected a boolean, got {raw!r}.")
            return val
        if isinstance(default, int):
            if isinstance(raw, bool):
                raise ValueError(f"{key}: expected an integer, got {raw!r}.")
            try:
                num = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key}: expected an integer, got {raw!r}.") from exc
            if not math.isfinite(num) or not num.is_integer():
                raise ValueError(f"{key}: expected an integer, got {raw!r}.")
            val = int(num)
        elif isinstance(default, float):
            if isinstance(raw, bool):
                raise ValueError(f"{key}: expected a number, got {raw!r}.")
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key}: expected a number, got {raw!r}.") from exc
            if not math.isfinite(val):
                raise ValueError(f"{key}: expected a finite number, got {raw!r}.")
        else:
            if not isinstance(raw, str):
                raise ValueError(f"{key}: expected text, got {raw!r}.")
            val = raw.strip()
            if key == "PACKING_GEOMETRY":
                low = val.lower()
                if low == "square":
                    val = "Square"
                elif low == "circle":
                    val = "Circle"
            elif key == "LAYOUT_DEVICE_SELECTION":
                try:
                    from utilities import Hardware_Acceleration as hw
                    val = hw.normalize_device_selection(val)
                except Exception:
                    val = val.lower() or "auto"

        if key in PROFILE_ENUM_VALUES and val not in PROFILE_ENUM_VALUES[key]:
            allowed = ", ".join(sorted(PROFILE_ENUM_VALUES[key]))
            raise ValueError(f"{key}: expected one of {allowed}, got {val!r}.")
        if key in PROFILE_RANGES:
            lo, hi = PROFILE_RANGES[key]
            if not (lo <= val <= hi):
                raise ValueError(f"{key}: expected value between {lo} and {hi}, got {val!r}.")
        if key == "DT" and val <= 0.0:
            raise ValueError(f"DT: expected a positive number, got {val!r}.")
        if key == "MAX_STEPS" and val < 1:
            raise ValueError(f"MAX_STEPS: expected at least 1, got {val!r}.")
        if key in ("RMSD_THRESHOLD", "PERCENTAGE_DROP_THRESHOLD") and val < 0.0:
            raise ValueError(f"{key}: cannot be negative, got {val!r}.")
        return val

    def _current_physics_settings_dict(self):
        sc = getattr(self, "_session_config", None)
        sc_phys = sc.get("physics") if isinstance(sc, dict) and isinstance(sc.get("physics"), dict) else {}
        result = {}
        for key, default in PHYSICS_PROFILE_DEFAULTS.items():
            raw = getattr(cfg, key, sc_phys.get(key, default))
            try:
                result[key] = self._coerce_profile_value(key, raw, default)
            except ValueError:
                result[key] = default
        return result

    def apply_physics_settings(self, updates):
        """Validate and apply Physics tab updates live, hot-pushing forces during active ``play``."""
        if not isinstance(updates, dict):
            raise ValueError("Physics updates must be a mapping.")

        sim = getattr(self, "live_sim", None)
        sim_running = bool(sim is not None and getattr(sim, "is_running", getattr(sim, "running", False)))

        validated = {}
        for key, raw in updates.items():
            if key not in PHYSICS_PROFILE_DEFAULTS:
                continue
            if key == "LAYOUT_DEVICE_SELECTION" and sim_running:
                # Compute Device is gated while simulation is running.
                continue
            validated[key] = self._coerce_profile_value(key, raw, PHYSICS_PROFILE_DEFAULTS[key])

        if validated:
            for key, value in validated.items():
                setattr(cfg, key, value)

            sc = getattr(self, "_session_config", None)
            if isinstance(sc, dict):
                phys = sc.get("physics")
                if isinstance(phys, dict) and phys and not getattr(self, "_cache_loaded_physics", None):
                    self._cache_loaded_physics = dict(phys)
                if not isinstance(phys, dict):
                    phys = {}
                    sc["physics"] = phys
                phys.update(validated)

            prov = getattr(self, "_cache_provenance", None)
            if isinstance(prov, dict):
                self._cache_provenance = apply_provenance_overrides(prov, validated)

            repack = getattr(self, "repack_controller", None)
            if repack is not None and any(
                k in validated for k in ("PACKING_GEOMETRY", "PACKING_GRID_SIZE")
            ):
                new_packing, packing_err = extract_ssn_packing_params(
                    getattr(self, "_cache_provenance", None)
                )
                if new_packing is not None:
                    repack._packing_params = new_packing
                    repack._params_error = None
                elif isinstance(getattr(repack, "_packing_params", None), dict):
                    for pk in ("PACKING_GEOMETRY", "PACKING_GRID_SIZE"):
                        if pk in validated:
                            repack._packing_params[pk] = validated[pk]
                else:
                    repack._params_error = packing_err
                if hasattr(repack, "refresh_availability"):
                    repack.refresh_availability()

            if sim is not None:
                if hasattr(sim, "refresh_physics_params"):
                    sim.refresh_physics_params(validated)
                elif sim_running and hasattr(sim, "update_force_params"):
                    sim.update_force_params(
                        spring_k=validated.get("SPRING_K"),
                        coulomb_k=validated.get("COULOMB_K"),
                        coulomb_cutoff=validated.get("COULOMB_CUTOFF"),
                        damping=validated.get("DAMPING"),
                    )

            self._active_physics_profile = "(custom)"

        return self._current_physics_settings_dict()

    def _current_visual_settings_dict(self):
        all_defaults = {**VISUAL_PROFILE_DEFAULTS, **DESKTOP_VISUAL_PROFILE_DEFAULTS}
        result = {}
        for key, default in all_defaults.items():
            raw = getattr(cfg, key, default)
            try:
                result[key] = self._coerce_profile_value(key, raw, default)
            except ValueError:
                result[key] = default
        return result

    def apply_visual_settings(self, updates):
        """Apply Visual Effects settings live to the open canvas (session-only, never writes disk)."""
        if not isinstance(updates, dict):
            raise ValueError("Visual updates must be a mapping.")

        all_defaults = {**VISUAL_PROFILE_DEFAULTS, **DESKTOP_VISUAL_PROFILE_DEFAULTS}
        validated = {}
        for key, raw in updates.items():
            if key not in all_defaults:
                continue
            validated[key] = self._coerce_profile_value(key, raw, all_defaults[key])

        if not validated:
            return self._current_visual_settings_dict()

        old_base = float(getattr(self, "_node_size_base", getattr(cfg, "NODE_SIZE", 10)) or 10)
        for key, value in validated.items():
            setattr(cfg, key, value)

        need_nodes = False
        need_edges = False
        need_canvas = False

        # 1. Node Size: proportional rescaling preserves relative per-node `style` ratios.
        if "NODE_SIZE" in validated:
            new_size = int(validated["NODE_SIZE"])
            self._node_size_base = float(new_size)
            sizes = getattr(self, "current_sizes", None)
            if sizes is not None and old_base > 0.0 and float(new_size) != old_base:
                self.current_sizes = (np.asarray(sizes, dtype=np.float32) * (float(new_size) / old_base)).astype(
                    np.float32
                )
            need_nodes = True

        # 2. Text Size: refresh tooltip, HUD, and any group/cluster label visuals.
        if "TEXT_SIZE" in validated:
            if hasattr(self, "_apply_vispy_text_scaling"):
                self._apply_vispy_text_scaling()
            tip_pts = self._tooltip_font_size_points() if hasattr(self, "canvas") else None
            if tip_pts is not None:
                for visual in getattr(self, "label_visuals", ()):
                    if hasattr(visual, "font_size"):
                        visual.font_size = tip_pts
            if hasattr(self, "console_bg") and hasattr(self, "console_text"):
                self.update_console_background()
            need_canvas = True

        # 3. Edge Width: update VisPy edge visual width directly.
        if "EDGE_WIDTH" in validated:
            width_val = float(validated["EDGE_WIDTH"])
            visual = getattr(getattr(self, "edge_layer", None), "visual", None)
            if visual is not None:
                if hasattr(visual, "set_width"):
                    visual.set_width(width_val)
                elif hasattr(visual, "set_data"):
                    visual.set_data(width=width_val)
            need_canvas = True

        # 4. Node Boundary Width
        if "NODE_BOUNDARY_WIDTH" in validated:
            need_nodes = True

        # 5. Edge Alpha & Auto Edge Alpha (SSN only)
        if "EDGE_ALPHA" in validated or "AUTO_EDGE_ALPHA" in validated:
            need_edges = True

        # 6. Viewer Colors (all 7, supporting "auto")
        if "BACKGROUND_COLOR" in validated:
            canvas = getattr(self, "canvas", None)
            if canvas is not None:
                canvas.bgcolor = self._viewer_color("BACKGROUND_COLOR")
            need_canvas = True

        if "TEXT_COLOR" in validated:
            text_color = self._viewer_color("TEXT_COLOR")
            for attr in ("console_text", "background_job_status_text", "tooltip"):
                visual = getattr(self, attr, None)
                if visual is not None:
                    visual.color = text_color
            for display in getattr(self, "hud_displays", {}).values():
                visual = getattr(display, "text_visual", None)
                if visual is not None:
                    visual.color = text_color
            for visual in getattr(self, "label_visuals", ()):
                if hasattr(visual, "color"):
                    visual.color = text_color
            if hasattr(self, "hidden_text") and hasattr(self, "visible_mask"):
                self._color_hidden_count()
            if getattr(self, "zoom_box", None) is not None:
                self._style_zoom_box(text_color=text_color)
            need_canvas = True

        if "EDGE_COLOR" in validated:
            need_edges = True

        if "INITIAL_NODE_COLOR" in validated:
            self._apply_initial_node_color_change()
            need_nodes = True

        for marker_color_key in ("HOVER_COLOR", "CONNECTED_NODE_COLOR", "NODE_BOUNDARY_COLOR"):
            if marker_color_key in validated:
                need_nodes = True

        # 7. Performance & Diagnostics Toggles (all cfg flags were updated above)
        if sync_edge_layer_motion(getattr(self, "edge_layer", None), cfg):
            need_edges = True

        if "SHOW_FPS" in validated:
            if getattr(self, "canvas", None) is not None:
                self._build_fps_overlay()
                if hasattr(self, "console_bg") and hasattr(self, "console_text"):
                    self.update_console_background()
            need_canvas = True

        if need_edges and getattr(self, "edge_layer", None) is not None:
            self.update_edges()
        if need_nodes and getattr(self, "markers", None) is not None and hasattr(self, "current_colors"):
            self.update_nodes()
        if need_canvas:
            canvas = getattr(self, "canvas", None)
            if canvas is not None and hasattr(canvas, "update"):
                canvas.update()

        self._active_visual_profile = "(custom)"
        return self._current_visual_settings_dict()

    def save_visual_settings_to_custom(self, *, settings_path=None):
        """Persist current live Visual Effects settings to Config's ``(custom)`` profile atomically."""
        from pathlib import Path

        target = Path(settings_path or getattr(cfg, "DEFAULT_SETTINGS_FILE", "viewer_settings.json"))
        existing = {}
        if target.exists():
            try:
                with open(target, "r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if not isinstance(loaded, dict):
                    return False, f"Settings file '{target.name}' does not hold a JSON object."
                existing = dict(migrate_low_resource_mode(loaded))
            except (OSError, UnicodeError, ValueError) as error:
                return False, f"Could not read '{target.name}': {error}"

        visual_values = self._current_visual_settings_dict()
        existing.update(visual_values)
        try:
            cfg._atomic_write_json(target, existing)
        except Exception as error:
            return False, f"Failed to save visual settings: {error}"

        self._active_visual_profile = "(custom)"
        return True, f"Saved visual settings to (custom) in {target.name}."

    _LIVE_PHYSICS_SAVE_KEYS = (
        "LAYOUT_DEVICE_SELECTION",
        "SPRING_K",
        "COULOMB_K",
        "COULOMB_CUTOFF",
        "DAMPING",
        "AUTO_DT",
        "DT",
        "RMSD_WINDOW",
        "PACKING_GEOMETRY",
        "PACKING_GRID_SIZE",
    )

    def save_physics_settings_to_custom(self, *, settings_path=None):
        """Persist active live/repack Physics settings to Config's ``(custom)`` profile atomically.

        Preserves all unrelated settings as well as initial-layout-only physics keys
        (``MAX_STEPS``, ``RMSD_THRESHOLD``, ``PERCENTAGE_DROP_THRESHOLD``,
        ``ENABLE_PROGRESSIVE_SIMULATION``) already stored in ``viewer_settings.json``.
        """
        from pathlib import Path

        target = Path(settings_path or getattr(cfg, "DEFAULT_SETTINGS_FILE", "viewer_settings.json"))
        existing = {}
        if target.exists():
            try:
                with open(target, "r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if not isinstance(loaded, dict):
                    return False, f"Settings file '{target.name}' does not hold a JSON object."
                existing = dict(migrate_low_resource_mode(loaded))
            except (OSError, UnicodeError, ValueError) as error:
                return False, f"Could not read '{target.name}': {error}"

        physics_values = self._current_physics_settings_dict()
        for key in self._LIVE_PHYSICS_SAVE_KEYS:
            if key in physics_values:
                existing[key] = physics_values[key]
        try:
            cfg._atomic_write_json(target, existing)
        except Exception as error:
            return False, f"Failed to save physics settings: {error}"

        self._active_physics_profile = "(custom)"
        return True, f"Saved physics settings to (custom) in {target.name}."

    save_physics_settings_to_config = save_physics_settings_to_custom

    def apply_alignment_occupancy(self, min_occupancy):
        """Validate ``FILTER_MIN_OCCUPANCY`` in ``[0, 100]`` and refresh any loaded alignment live."""
        if isinstance(min_occupancy, bool):
            return False, "Min Occupancy % must be a number between 0 and 100."
        try:
            value = float(min_occupancy)
        except (TypeError, ValueError):
            return False, f"Invalid Min Occupancy %: {min_occupancy!r}."
        lo, hi = PROFILE_RANGES["FILTER_MIN_OCCUPANCY"]
        if not math.isfinite(value) or not (lo <= value <= hi):
            return False, f"Min Occupancy % must be between {lo:g} and {hi:g}."

        cfg.FILTER_MIN_OCCUPANCY = value
        sc = getattr(self, "_session_config", None)
        if isinstance(sc, dict):
            sc["min_occupancy_percent"] = value

        alignment = getattr(self, "alignment", None)
        if alignment is not None and getattr(alignment, "aln", None) is not None:
            self.load_global_alignment(reuse_loaded=True)
            raw_valid_cols = getattr(self.alignment, "valid_cols", None)
            valid_count = 0 if raw_valid_cols is None else len(raw_valid_cols)
            self._refresh_session_card()
            return True, f"Min occupancy updated to {value:g}% ({valid_count} valid columns)."

        self._refresh_session_card()
        return True, f"Min occupancy set to {value:g}%."

    def _apply_manifold_recompute_result(self, result):
        """Commit recomputed UMAP/PaCMAP edges, config, provenance, and session state on GUI thread."""
        if result.network_type != "blast":
            if result.alignment_score is not None:
                cfg.ALIGNMENT_SCORE = result.alignment_score
            if result.normalization is not None:
                cfg.NORM_MODE = result.normalization
        if result.method == "umap":
            if result.umap_neighbors is not None:
                cfg.UMAP_NEIGHBORS = int(result.umap_neighbors)
            if result.umap_min_dist is not None:
                cfg.UMAP_MIN_DIST = float(result.umap_min_dist)
        elif result.method == "pacmap":
            if result.pacmap_neighbors is not None:
                cfg.PACMAP_NEIGHBORS = int(result.pacmap_neighbors)
        if getattr(result, "seed_explicit", False):
            cfg.LAYOUT_SEED = result.layout_seed

        if result.edges is not None and result.edge_scores is not None:
            self._rebuild_edge_layer_and_caches(result.edges, result.edge_scores)

        prov = getattr(self, "_cache_provenance", None)
        if isinstance(prov, dict):
            override_map = {
                "UMAP_NEIGHBORS": getattr(cfg, "UMAP_NEIGHBORS", INPUT_PROFILE_DEFAULTS["UMAP_NEIGHBORS"]),
                "UMAP_MIN_DIST": getattr(cfg, "UMAP_MIN_DIST", INPUT_PROFILE_DEFAULTS["UMAP_MIN_DIST"]),
                "PACMAP_NEIGHBORS": getattr(cfg, "PACMAP_NEIGHBORS", INPUT_PROFILE_DEFAULTS["PACMAP_NEIGHBORS"]),
            }
            if getattr(result, "seed_explicit", False):
                override_map["LAYOUT_SEED"] = result.layout_seed
            if result.network_type != "blast":
                override_map["ALIGNMENT_SCORE"] = getattr(cfg, "ALIGNMENT_SCORE", "global")
                override_map["NORM_MODE"] = getattr(cfg, "NORM_MODE", "alignment_length")
            self._cache_provenance = apply_provenance_overrides(prov, override_map)

        sc = getattr(self, "_session_config", None)
        if isinstance(sc, dict):
            if result.network_type == "blast":
                sc["alignment_score"] = None
                sc["normalization"] = None
            else:
                sc["alignment_score"] = result.alignment_score
                sc["normalization"] = result.normalization
            if result.method == "umap":
                sc["umap_neighbors"] = int(result.umap_neighbors)
                sc["umap_min_dist"] = float(result.umap_min_dist)
            elif result.method == "pacmap":
                sc["pacmap_neighbors"] = int(result.pacmap_neighbors)
            if getattr(result, "seed_explicit", False):
                sc["layout_seed"] = result.layout_seed
            if result.edges is not None:
                sc["edge_count"] = int(len(result.edges))

        if hasattr(self, "update_nodes"):
            self.update_nodes()
        if hasattr(self, "update_edges"):
            self.update_edges()
        if hasattr(self, "_refresh_history_buttons"):
            self._refresh_history_buttons()
        self._refresh_session_card()

        # Fit view to the newly scaled manifold coordinates when a real camera is attached.
        camera = getattr(getattr(self, "view", None), "camera", None)
        if camera is not None and hasattr(camera, "set_range"):
            try:
                from desktop.Viewer_Zoom import fit_zoom
                fit_zoom(self)
            except Exception:
                pass

        canvas = getattr(self, "canvas", None)
        if canvas is not None and hasattr(canvas, "update"):
            canvas.update()

    def _prepare_manifold_recompute(
        self,
        *,
        alignment_score=None,
        normalization=None,
        umap_neighbors=None,
        umap_min_dist=None,
        pacmap_neighbors=None,
        layout_seed=None,
        seed_explicit=False,
        reject_scoring_on_blast=False,
        managed_by_queue=False,
        on_progress=None,
        on_finished=None,
        frame_interval=5,
    ):
        """Validate UMAP/PaCMAP recompute settings and construct a ``ManifoldRecomputeSession``."""
        method = active_layout_mode(cfg)
        if method == "ssn":
            return None, "Recompute Layout is only available for UMAP and PaCMAP layouts."

        active = getattr(self, "_manifold_recompute_session", None)
        if active is not None and getattr(active, "running", False):
            return None, "A manifold layout recompute is already running."

        hdf5_path = getattr(cfg, "INPUT_HDF5", "")
        if not hdf5_path or not os.path.isfile(hdf5_path):
            return None, f"Network file not found: {hdf5_path or '(none)'}"

        try:
            net_meta = cache_manifest.validate_network_schema(hdf5_path)
            network_type = net_meta.network_type
        except Exception as error:
            return None, f"Invalid network file: {error}"

        if network_type == "blast":
            if reject_scoring_on_blast and (alignment_score is not None or normalization is not None):
                return (
                    None,
                    "Score mode and normalization are not applicable to BLAST / E-value networks.",
                )
            eff_align = None
            eff_norm = None
        else:
            raw_align = (
                alignment_score
                if alignment_score is not None
                else getattr(cfg, "ALIGNMENT_SCORE", "global")
            )
            raw_norm = (
                normalization
                if normalization is not None
                else getattr(cfg, "NORM_MODE", "alignment_length")
            )
            eff_align = str(raw_align).strip().lower()
            eff_norm = str(raw_norm).strip().lower()
            if eff_align not in PROFILE_ENUM_VALUES["ALIGNMENT_SCORE"]:
                return None, f"Invalid alignment score mode: {raw_align!r}."
            if eff_norm not in PROFILE_ENUM_VALUES["NORM_MODE"]:
                return None, f"Invalid normalization mode: {raw_norm!r}."
            if eff_align == "local" and eff_norm == "alignment_length":
                return (
                    None,
                    "Normalization 'alignment_length' is unavailable for local alignment scores "
                    "(use 'shorter_sequence', 'longer_sequence', or 'average_sequence').",
                )

        try:
            eff_umap_k = self._coerce_profile_value(
                "UMAP_NEIGHBORS",
                getattr(cfg, "UMAP_NEIGHBORS", INPUT_PROFILE_DEFAULTS["UMAP_NEIGHBORS"])
                if umap_neighbors is None else umap_neighbors,
                INPUT_PROFILE_DEFAULTS["UMAP_NEIGHBORS"],
            )
            eff_umap_md = self._coerce_profile_value(
                "UMAP_MIN_DIST",
                getattr(cfg, "UMAP_MIN_DIST", INPUT_PROFILE_DEFAULTS["UMAP_MIN_DIST"])
                if umap_min_dist is None else umap_min_dist,
                INPUT_PROFILE_DEFAULTS["UMAP_MIN_DIST"],
            )
            eff_pacmap_k = self._coerce_profile_value(
                "PACMAP_NEIGHBORS",
                getattr(cfg, "PACMAP_NEIGHBORS", INPUT_PROFILE_DEFAULTS["PACMAP_NEIGHBORS"])
                if pacmap_neighbors is None else pacmap_neighbors,
                INPUT_PROFILE_DEFAULTS["PACMAP_NEIGHBORS"],
            )
        except ValueError as error:
            return None, str(error)

        if seed_explicit:
            if layout_seed is not None:
                if isinstance(layout_seed, bool) or not isinstance(layout_seed, int) or layout_seed < 0:
                    return None, f"LAYOUT_SEED must be a non-negative integer or none; got {layout_seed!r}."
            eff_seed = layout_seed
        else:
            eff_seed = getattr(cfg, "LAYOUT_SEED", 42)
            prov = getattr(self, "_cache_provenance", None)
            if isinstance(prov, dict) and isinstance(prov.get("layout_compatibility_json"), str):
                try:
                    parsed_prov = json.loads(prov["layout_compatibility_json"])
                    if isinstance(parsed_prov, dict) and "LAYOUT_SEED" in parsed_prov:
                        eff_seed = parsed_prov["LAYOUT_SEED"]
                except (TypeError, ValueError):
                    pass

        session = ManifoldRecomputeSession(
            self,
            method=method,
            input_hdf5=hdf5_path,
            node_fasta_file=getattr(cfg, "NODE_FASTA_FILE", ""),
            selected_fasta_headers=self._selected_fasta_headers_for_reload(),
            network_type=network_type,
            alignment_score=eff_align,
            normalization=eff_norm,
            umap_neighbors=eff_umap_k,
            umap_min_dist=eff_umap_md,
            pacmap_neighbors=eff_pacmap_k,
            box_scale=float(getattr(cfg, "BOX_SCALE", 2.0)),
            layout_seed=eff_seed,
            seed_explicit=bool(seed_explicit),
            managed_by_queue=bool(managed_by_queue),
            frame_interval=frame_interval,
            on_progress=on_progress,
            on_finished=on_finished,
        )
        return session, None

    def start_manifold_recompute(
        self,
        *,
        alignment_score=None,
        normalization=None,
        umap_neighbors=None,
        umap_min_dist=None,
        pacmap_neighbors=None,
        on_progress=None,
        on_finished=None,
        frame_interval=5,
    ):
        """Launch an off-UI-thread UMAP or PaCMAP layout recompute session."""
        session, err = self._prepare_manifold_recompute(
            alignment_score=alignment_score,
            normalization=normalization,
            umap_neighbors=umap_neighbors,
            umap_min_dist=umap_min_dist,
            pacmap_neighbors=pacmap_neighbors,
            on_progress=on_progress,
            on_finished=on_finished,
            frame_interval=frame_interval,
        )
        if err is not None:
            return False, err
        self._manifold_recompute_session = session
        session.start()
        label = "PaCMAP" if session.method == "pacmap" else "UMAP"
        return True, f"Started {label} layout recompute."

    def cancel_manifold_recompute(self):
        """Cancel any active UMAP/PaCMAP recompute session cleanly."""
        session = getattr(self, "_manifold_recompute_session", None)
        if session is not None:
            session.cancel()

    def _make_session_card_controller(self):
        """Return the duck-typed Session Card controller bound to this Viewer."""
        ctrl = getattr(self, "_session_card_controller", None)
        if ctrl is None:
            ctrl = ViewerSessionCardController(self)
            self._session_card_controller = ctrl
        return ctrl


CACHE_LOADED_PROFILE = "(cache saved)"


class ViewerSessionCardController:
    """Duck-typed controller bridging the tabbed Viewer Session Card to live Viewer APIs."""

    _SECTION_MAP = {
        "physics": ("simulation_physics", PHYSICS_PROFILE_DEFAULTS),
        "simulation_physics": ("simulation_physics", PHYSICS_PROFILE_DEFAULTS),
        "visual": ("visual_effects", {**VISUAL_PROFILE_DEFAULTS, **DESKTOP_VISUAL_PROFILE_DEFAULTS}),
        "visual_effects": ("visual_effects", {**VISUAL_PROFILE_DEFAULTS, **DESKTOP_VISUAL_PROFILE_DEFAULTS}),
    }

    def __init__(self, viewer):
        self._viewer = viewer

    def layout_mode(self) -> str:
        """Return ``'ssn'``, ``'umap'``, or ``'pacmap'``."""
        return active_layout_mode(cfg)

    def network_type(self) -> str:
        """Return ``'alignment'`` or ``'blast'``."""
        sc = getattr(self._viewer, "_session_config", None)
        if isinstance(sc, dict) and sc.get("network_type") in ("alignment", "blast"):
            return sc["network_type"]
        return "blast" if getattr(cfg, "INPUT_IS_EVALUE", False) else "alignment"

    def score_kind(self) -> str:
        """Return ``'evalue'`` or ``'efi_alignment_score'``."""
        sc = getattr(self._viewer, "_session_config", None)
        if isinstance(sc, dict) and sc.get("score_kind") in cache_manifest.SCORE_KINDS:
            return sc["score_kind"]
        manifest = getattr(self._viewer, "cache_manifest", None)
        if isinstance(manifest, dict) and manifest.get("score_kind") in cache_manifest.SCORE_KINDS:
            return manifest["score_kind"]
        return cache_manifest.SCORE_KIND_EVALUE

    def is_sim_running(self) -> bool:
        """Whether live SSN simulation (interactive or target run) is currently active."""
        sim = getattr(self._viewer, "live_sim", None)
        return bool(sim is not None and getattr(sim, "is_running", getattr(sim, "running", False)))

    def is_manifold_running(self) -> bool:
        """Whether an off-UI-thread UMAP/PaCMAP recompute is currently active."""
        sess = getattr(self._viewer, "_manifold_recompute_session", None)
        return bool(sess is not None and getattr(sess, "running", False))

    def register_sim_state_callback(self, callback):
        """Subscribe ``callback(is_running: bool)`` to live simulation start/stop transitions."""
        sim = getattr(self._viewer, "live_sim", None)
        if sim is not None and hasattr(sim, "add_state_callback"):
            sim.add_state_callback(callback)

    def unregister_sim_state_callback(self, callback):
        """Unsubscribe a previously registered simulation state callback."""
        sim = getattr(self._viewer, "live_sim", None)
        if sim is not None and hasattr(sim, "remove_state_callback"):
            sim.remove_state_callback(callback)

    def get_session_settings(self) -> dict:
        """Return current Tab 1 session settings, attachment flags, and loaded edge pool."""
        viewer = self._viewer
        alignment = getattr(viewer, "alignment", None)
        has_alignment = bool(alignment is not None and getattr(alignment, "aln", None) is not None)
        has_reference = bool(has_alignment and getattr(alignment, "has_reference", False))
        raw_ref = getattr(viewer, "active_reference", getattr(cfg, "ALIGNMENT_REFERENCE", ""))
        if has_reference and getattr(alignment, "resolved_ref_full", None):
            ref_id = str(alignment.resolved_ref_full)
        else:
            ref_id = "" if raw_ref is None or str(raw_ref).strip().lower() == "none" else str(raw_ref).strip()
        offset = (
            int(getattr(alignment, "offset", 0))
            if has_reference
            else int(getattr(viewer, "alignment_offset", getattr(cfg, "ALIGNMENT_OFFSET", 0)) or 0)
        )

        net_type = self.network_type()
        mode = self.layout_mode()
        raw_align = getattr(cfg, "ALIGNMENT_SCORE", None)
        raw_norm = getattr(cfg, "NORM_MODE", None)
        align_score = None if net_type == "blast" else (raw_align or INPUT_PROFILE_DEFAULTS["ALIGNMENT_SCORE"])
        norm_mode = None if net_type == "blast" else (raw_norm or INPUT_PROFILE_DEFAULTS["NORM_MODE"])
        top_pct = None if mode != "ssn" else top_edge_percent(cfg)
        raw_thr = getattr(cfg, "SIMILARITY_THRESHOLD", None)
        if mode != "ssn" or top_pct is not None or raw_thr is None or str(raw_thr).strip() in ("", "None"):
            sim_thr = None
        else:
            try:
                sim_thr = float(raw_thr)
            except (TypeError, ValueError):
                sim_thr = None

        def _cfg_int(attr, default):
            raw = getattr(cfg, attr, None)
            if raw is None:
                return int(default)
            try:
                return int(raw)
            except (TypeError, ValueError):
                return int(default)

        def _cfg_float(attr, default):
            raw = getattr(cfg, attr, None)
            if raw is None:
                return float(default)
            try:
                return float(raw)
            except (TypeError, ValueError):
                return float(default)

        umap_k = _cfg_int("UMAP_NEIGHBORS", INPUT_PROFILE_DEFAULTS["UMAP_NEIGHBORS"])
        umap_md = _cfg_float("UMAP_MIN_DIST", INPUT_PROFILE_DEFAULTS["UMAP_MIN_DIST"])
        pacmap_k = _cfg_int("PACMAP_NEIGHBORS", INPUT_PROFILE_DEFAULTS["PACMAP_NEIGHBORS"])
        min_occ = _cfg_float("FILTER_MIN_OCCUPANCY", INPUT_PROFILE_DEFAULTS["FILTER_MIN_OCCUPANCY"])

        raw_edges = getattr(viewer, "edges", None)
        edge_count = 0 if raw_edges is None else int(len(raw_edges))
        loaded_pool = {
            "ALIGNMENT_SCORE": align_score,
            "NORM_MODE": norm_mode,
            "TOP_EDGE_PERCENT": top_pct,
            "SIMILARITY_THRESHOLD": sim_thr,
            "UMAP_NEIGHBORS": umap_k,
            "UMAP_MIN_DIST": umap_md,
            "PACMAP_NEIGHBORS": pacmap_k,
            "EDGE_COUNT": edge_count,
        }
        return {
            "MSA_FILE": str(getattr(cfg, "MSA_FILE", "") or ""),
            "EMBED_FILE": str(getattr(cfg, "EMBED_FILE", "") or ""),
            "ALIGNMENT_REFERENCE": ref_id,
            "ALIGNMENT_OFFSET": offset,
            "FILTER_MIN_OCCUPANCY": min_occ,
            "ALIGNMENT_SCORE": align_score,
            "NORM_MODE": norm_mode,
            "TOP_EDGE_PERCENT": top_pct,
            "SIMILARITY_THRESHOLD": sim_thr,
            "UMAP_NEIGHBORS": umap_k,
            "UMAP_MIN_DIST": umap_md,
            "PACMAP_NEIGHBORS": pacmap_k,
            "LAYOUT_MODE": mode,
            "NETWORK_TYPE": net_type,
            "SCORE_KIND": self.score_kind(),
            "HAS_ALIGNMENT": has_alignment,
            "HAS_REFERENCE": has_reference,
            "LOADED_EDGE_POOL": loaded_pool,
        }

    def _cache_loaded_physics(self) -> dict | None:
        """Return a copy of the cache's original saved physics values, or None if unavailable."""
        snap = getattr(self._viewer, "_cache_loaded_physics", None)
        if isinstance(snap, dict) and snap:
            return dict(snap)
        sc = getattr(self._viewer, "_session_config", None)
        if isinstance(sc, dict):
            phys = sc.get("physics")
            if isinstance(phys, dict) and phys:
                self._viewer._cache_loaded_physics = dict(phys)
                return dict(phys)
        return None

    def get_physics_settings(self) -> dict:
        """Return current Tab 2 physics settings plus available devices and active profile."""
        data = self._viewer._current_physics_settings_dict()
        try:
            from utilities import Hardware_Acceleration as hw
            devices = list(hw.device_selection_options())
        except Exception:
            devices = [("Auto Benchmark", "auto"), ("CPU [cpu]", "cpu")]
        data["_available_devices"] = devices
        default_profile = CACHE_LOADED_PROFILE if self._cache_loaded_physics() is not None else "(custom)"
        data["_active_profile"] = getattr(self._viewer, "_active_physics_profile", default_profile)
        return data

    def get_visual_settings(self) -> dict:
        """Return current Tab 3 visual settings plus active profile and appearance flag."""
        data = self._viewer._current_visual_settings_dict()
        data["_active_profile"] = getattr(self._viewer, "_active_visual_profile", "(custom)")
        data["_is_dark"] = bool(self._viewer._is_dark_theme())
        return data

    def _saved_config_root(self):
        base_dirs = {
            key: getattr(cfg, key, DIRECTORY_PROFILE_DEFAULTS[key])
            for key in ("INPUT_FILE_DIR", "CACHE_FILE_DIR", "ANALYSIS_RESULT_DIR", "EMBED_DIR")
        }
        return cfg._resolved_saved_config_root(
            getattr(cfg, "SAVED_CONFIG_DIR", cfg.DEFAULT_SAVED_CONFIG_DIR),
            base_directories=base_dirs,
        )

    def _resolve_section(self, section: str):
        key = str(section or "").strip().lower()
        if key not in self._SECTION_MAP:
            raise ValueError(f"Unknown profile section: {section!r}. Expected 'physics' or 'visual'.")
        return self._SECTION_MAP[key]

    def list_profiles(self, section: str) -> list[str]:
        """List available Config profiles for ``'physics'`` or ``'visual'``."""
        tab_id, _defaults = self._resolve_section(section)
        named = cfg._discover_profile_names(self._saved_config_root(), tab_id)
        profiles = ["(custom)", "(default)", *named]
        if tab_id == "simulation_physics" and self._cache_loaded_physics() is not None:
            return [CACHE_LOADED_PROFILE, *profiles]
        return profiles

    def _profile_file_path(self, tab_id: str, name: str):
        folder = self._saved_config_root() / tab_id
        candidate = folder / f"{name}.json"
        if candidate.exists():
            return candidate
        try:
            for entry in folder.iterdir():
                if (
                    entry.is_file()
                    and entry.suffix.lower() == ".json"
                    and entry.stem.casefold() == str(name).casefold()
                ):
                    return entry
        except (FileNotFoundError, NotADirectoryError, OSError):
            pass
        return candidate

    def load_profile(self, section: str, name: str) -> dict:
        """Load a saved Config profile (``(custom)``, ``(default)``, or named) and apply live."""
        from pathlib import Path

        tab_id, defaults = self._resolve_section(section)
        profile_name = str(name or "").strip()
        if not profile_name:
            raise ValueError("Profile name cannot be empty.")

        if profile_name == CACHE_LOADED_PROFILE and tab_id == "simulation_physics":
            cached = self._cache_loaded_physics()
            if cached is None:
                raise ValueError("No cache-loaded physics settings are available for this session.")
            raw_data = dict(defaults)
            for key in defaults:
                if key in cached:
                    raw_data[key] = cached[key]
        elif profile_name == "(default)":
            raw_data = dict(defaults)
        elif profile_name == "(custom)":
            settings_file = Path(getattr(cfg, "DEFAULT_SETTINGS_FILE", "viewer_settings.json"))
            raw_data = dict(defaults)
            if settings_file.is_file():
                with open(settings_file, "r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if not isinstance(loaded, dict):
                    raise ValueError(f"Settings file '{settings_file.name}' is not a JSON object.")
                loaded = migrate_low_resource_mode(loaded)
                for key in defaults:
                    if key in loaded:
                        raw_data[key] = loaded[key]
        else:
            path = self._profile_file_path(tab_id, profile_name)
            if not path.is_file():
                raise FileNotFoundError(f"Profile '{profile_name}' not found for {section}.")
            with open(path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if not isinstance(loaded, dict):
                raise ValueError(f"Profile '{profile_name}' is not a JSON object.")
            if tab_id == "visual_effects":
                loaded = migrate_low_resource_mode(loaded)
            raw_data = dict(defaults)
            for key in defaults:
                if key in loaded:
                    raw_data[key] = loaded[key]

        if tab_id == "simulation_physics":
            self._viewer.apply_physics_settings(raw_data)
            self._viewer._active_physics_profile = profile_name
            return self.get_physics_settings()

        self._viewer.apply_visual_settings(raw_data)
        self._viewer._active_visual_profile = profile_name
        return self.get_visual_settings()

    def apply_reference_and_offset(self, reference_id: str, offset: int) -> tuple[bool, str]:
        """Update Alignment Reference ID and Alignment Offset directly on the active Viewer."""
        from utilities.Sequence_Utils import reference_header_matches

        viewer = self._viewer
        if isinstance(offset, bool):
            return False, "Alignment offset must be an integer."
        try:
            off_val = int(offset)
        except (TypeError, ValueError):
            return False, f"Invalid alignment offset: {offset!r}."
        lo, hi = PROFILE_RANGES["ALIGNMENT_OFFSET"]
        if not (lo <= off_val <= hi):
            return False, f"Alignment offset must be between {lo} and {hi}."

        ref_text = "" if reference_id is None else str(reference_id).strip()
        if ref_text.lower() == "none":
            ref_text = ""

        alignment = getattr(viewer, "alignment", None)
        has_alignment = bool(alignment is not None and getattr(alignment, "aln", None) is not None)
        cur_ref = getattr(viewer, "active_reference", "")
        cur_ref = "" if cur_ref is None or str(cur_ref).strip().lower() == "none" else str(cur_ref).strip()
        cur_resolved = getattr(alignment, "resolved_ref_full", "") if (has_alignment and getattr(alignment, "has_reference", False)) else ""

        messages = []
        if ref_text == "":
            # Clear reference -> revert to pure occupancy mode.
            if cur_ref or cur_resolved:
                viewer.active_reference = ""
                viewer.resolved_ref_full = None
                cfg.ALIGNMENT_REFERENCE = ""
                viewer.alignment_offset = 0
                cfg.ALIGNMENT_OFFSET = 0
                if has_alignment:
                    viewer.load_global_alignment(reuse_loaded=True)
                messages.append("Alignment reference cleared (occupancy mode).")
            elif off_val != 0 and has_alignment:
                return False, "Alignment offset requires an active alignment reference."
            else:
                viewer.alignment_offset = off_val
                cfg.ALIGNMENT_OFFSET = off_val
        else:
            ref_changed = (ref_text != cur_ref and ref_text != cur_resolved) or not (
                has_alignment and getattr(alignment, "has_reference", False)
            )
            if ref_changed:
                matches = reference_header_matches(getattr(viewer, "full_headers", ()), ref_text)
                aln = getattr(alignment, "aln", None) if has_alignment else None
                if aln is None:
                    resolved_header = matches[0] if matches else None
                else:
                    resolved_header = next(
                        (match for match in matches if aln.find_reference_index(match) != -1),
                        None,
                    )
                if resolved_header is None:
                    if matches:
                        missing = matches[0] if len(matches) == 1 else ref_text
                        return False, f"Error: '{missing}' is not in the loaded alignment, so it cannot be the reference."
                    return False, f"Error: Reference '{ref_text}' not found."

                if has_alignment:
                    backup_alignment = viewer.alignment
                    backup_active_ref = getattr(viewer, "active_reference", "")
                    backup_resolved_ref = getattr(viewer, "resolved_ref_full", None)
                    viewer.active_reference = resolved_header
                    try:
                        viewer.load_global_alignment(reuse_loaded=True)
                    except Exception as error:
                        viewer.alignment = backup_alignment
                        viewer.active_reference = backup_active_ref
                        viewer.resolved_ref_full = backup_resolved_ref
                        return False, str(error)

                    reloaded = getattr(viewer, "alignment", None)
                    if (
                        reloaded is not None
                        and getattr(reloaded, "aln", None) is not None
                        and getattr(reloaded, "has_reference", False)
                    ):
                        viewer.resolved_ref_full = reloaded.resolved_ref_full
                        cfg.ALIGNMENT_REFERENCE = reloaded.resolved_ref_full
                        messages.append(f"Reference set to {cfg.ALIGNMENT_REFERENCE}.")
                    else:
                        reason = getattr(reloaded, "load_failure", None)
                        viewer.alignment = backup_alignment
                        viewer.active_reference = backup_active_ref
                        viewer.resolved_ref_full = backup_resolved_ref
                        if reason is not None:
                            return False, f"Error: Could not reload the current MSA for reference '{ref_text}'. {reason}"
                        return False, f"Error: '{resolved_header}' is not in the loaded alignment, so it cannot be the reference."
                else:
                    viewer.active_reference = resolved_header
                    cfg.ALIGNMENT_REFERENCE = resolved_header
                    messages.append(f"Reference set to {resolved_header}.")

            # Apply offset directly to the active alignment manager when a reference is active.
            alignment = getattr(viewer, "alignment", None)
            has_ref_now = bool(alignment is not None and getattr(alignment, "has_reference", False))
            cur_off = (
                int(getattr(alignment, "offset", 0))
                if has_ref_now
                else int(getattr(viewer, "alignment_offset", 0) or 0)
            )
            if off_val != cur_off:
                if has_ref_now:
                    if not alignment.set_offset(off_val):
                        return False, f"Failed to set offset {off_val}."
                    viewer.alignment_offset = off_val
                    cfg.ALIGNMENT_OFFSET = off_val
                    messages.append(f"Offset set to {off_val}.")
                elif not has_alignment:
                    viewer.alignment_offset = off_val
                    cfg.ALIGNMENT_OFFSET = off_val
                    messages.append(f"Offset set to {off_val}.")
                else:
                    return False, "Alignment offset requires an active alignment reference."

        sc = getattr(viewer, "_session_config", None)
        if isinstance(sc, dict):
            sc["alignment_reference_id"] = str(getattr(viewer, "active_reference", "") or "")
            sc["alignment_offset"] = int(getattr(viewer, "alignment_offset", 0) or 0)
        viewer._refresh_session_card()
        return True, " ".join(messages) if messages else "Alignment reference and offset unchanged."

    def apply_min_occupancy(self, value: float) -> tuple[bool, str]:
        return self._viewer.apply_alignment_occupancy(value)

    def reload_edges(
        self,
        *,
        alignment_score=None,
        normalization=None,
        top_edge_percent=None,
        similarity_threshold=None,
    ) -> tuple[bool, str]:
        return self._viewer.reload_network_edges(
            alignment_score=alignment_score,
            normalization=normalization,
            top_edge_percent=top_edge_percent,
            similarity_threshold=similarity_threshold,
        )

    def start_manifold_recompute(
        self,
        *,
        alignment_score=None,
        normalization=None,
        umap_neighbors=None,
        umap_min_dist=None,
        pacmap_neighbors=None,
        on_progress=None,
        on_finished=None,
    ) -> tuple[bool, str]:
        return self._viewer.start_manifold_recompute(
            alignment_score=alignment_score,
            normalization=normalization,
            umap_neighbors=umap_neighbors,
            umap_min_dist=umap_min_dist,
            pacmap_neighbors=pacmap_neighbors,
            on_progress=on_progress,
            on_finished=on_finished,
        )

    def cancel_manifold_recompute(self) -> None:
        self._viewer.cancel_manifold_recompute()

    def apply_physics_settings(self, updates: dict) -> dict:
        self._viewer.apply_physics_settings(updates)
        return self.get_physics_settings()

    def apply_visual_settings(self, updates: dict) -> dict:
        self._viewer.apply_visual_settings(updates)
        return self.get_visual_settings()

    def save_visual_to_custom(self) -> tuple[bool, str]:
        return self._viewer.save_visual_settings_to_custom()

    def save_physics_settings_to_config(self) -> tuple[bool, str]:
        return self._viewer.save_physics_settings_to_custom()

    def save_physics_to_custom(self) -> tuple[bool, str]:
        return self.save_physics_settings_to_config()


if __name__ == '__main__':
    from utilities.Console_Capture import install_qt_message_handler
    install_qt_message_handler()  # Qt's warnings reach the Console tagged; a no-op without a capture
    set_app_user_model_id(APP_USER_MODEL_IDS["viewer"])  # the taskbar says EMAP-SSN, grouped apart from Config
    # Set the identity before VisPy creates QApplication or any native window.
    QtWidgets.QApplication.setApplicationVersion(APPLICATION_VERSION)
    configure_linux_qt_desktop_identity(
        QtWidgets.QApplication, VIEWER_DESKTOP_FILE_NAME
    )
    viewer = MainViewer()
    app.run()
