# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Visual layout cache card selector and network thumbnail renderer for Config.

Replaces the legacy cache dropdown + single preview box on Tab 1 with a
scrollable list of interactive Studio-themed cards. Each layout cache card
renders an asynchronous miniature network preview on the left (directly from
the cache's HDF5 ``positions`` and optional ``colors`` / ``sizes`` /
``visible_mask`` / ``node_render_order``) and a minimalist 3-row summary on the
right: Row 0 pairs the bold cache filename with snug right-justified scoring /
filter pill badges, followed by aligned ``MSA:`` and ``Embed:`` file rows.
Complete untruncated details (including local saved timestamp, unabbreviated
scoring/filter labels, MSA reference ID/offset, and node/edge counts) are
formatted for the shared Tip Panel via ``build_cache_card_tip_html``.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import html
import os

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QScrollArea,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)
import shiboken6

import Cache_Manifest as cache_manifest
from desktop.Desktop_App import translate
from desktop.Studio_Theme import TOKENS, high_contrast, is_dark, status_color, studio_icon
from desktop.Tip_Panel import status_mark, wrappable
from utilities.App_Settings import AppSettingsError, read_app_settings, save_app_setting


THUMBNAIL_WIDTH = 92
THUMBNAIL_HEIGHT = 72
NEW_LAYOUT_THUMBNAIL_HEIGHT = THUMBNAIL_HEIGHT
THUMBNAIL_DPR = 2
THUMBNAIL_CACHE_LIMIT = 64
MAX_CARD_LIST_HEIGHT = 248
MIN_RESIZABLE_CARD_LIST_HEIGHT = 60
MAX_RESIZABLE_CARD_LIST_HEIGHT = 1200
CACHE_RESIZE_HANDLE_HEIGHT = 20
CACHE_RESIZE_GRIP_WIDTH = 36
CACHE_RESIZE_GRIP_ACTIVE_WIDTH = 44
CACHE_RESIZE_GRIP_HEIGHT = 4
CACHE_RESIZE_GRIP_GAP = 10
CACHE_RESIZE_HIT_PAD_X = 10
CACHE_CARD_LIST_HEIGHT_SETTING = "CONFIG_CACHE_CARD_LIST_HEIGHT"
VR_CACHE_CARD_LIST_HEIGHT_SETTING = "VR_CONFIG_CACHE_CARD_LIST_HEIGHT"
CARD_ROW_SPACING = 6
CARD_COLUMN_SPACING = 8
MIN_TWO_COL_CARD_WIDTH = 450
CARD_PAD_X_LEFT = 8
CARD_PAD_X_RIGHT = 10
CARD_PAD_Y = 10
CARD_TITLE_PIXEL_SIZE = 16
BADGE_PIXEL_SIZE = 11
BADGE_HEIGHT = 20
BADGE_RADIUS = 5.0
BADGE_GAP = 4
BADGE_PAD_X = 6
BADGE_MIN_WIDTH = 0
CARD_HEADER_GAP = 8
CARD_HEADER_TO_DETAIL_GAP = 8
CARD_BADGE_TO_DETAIL_GAP = CARD_HEADER_TO_DETAIL_GAP
CARD_DETAIL_ROW_GAP = 6
CARD_NEW_HEADER_TO_BODY_GAP = 4
CARD_NEW_BODY_TO_INPUT_GAP = 4
CARD_FRAME_BORDER_V = 2
META_STATUS_SLOT_WIDTH = 14
META_STATUS_ICON_SIZE = 14
META_ICON_TO_LABEL_GAP = 5
META_LABEL_TO_VALUE_GAP = 6
INLINE_INPUT_MIN_WIDTH = 110
INLINE_INPUT_EXTRA_WIDTH = 28
ELLIPSIS_TEXT = "..."
PHYSICS_TABLE_LABEL_GAP = 7
PHYSICS_TABLE_COL_GAP = 20
PHYSICS_TABLE_CELL_SLOP = 3
PHYSICS_TABLE_COLUMN_CANDIDATES = (6, 4, 3, 2, 1)
PHYSICS_TABLE_DEFAULT_COLUMNS = 4


def saved_cache_list_height(settings=None, *, setting_key=CACHE_CARD_LIST_HEIGHT_SETTING):
    """Return the saved custom cache card list height cap (px), or None for default."""
    if settings is None:
        try:
            settings = read_app_settings()
        except AppSettingsError:
            return None
    if not isinstance(settings, dict):
        return None
    value = settings.get(setting_key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(
        MIN_RESIZABLE_CARD_LIST_HEIGHT,
        min(MAX_RESIZABLE_CARD_LIST_HEIGHT, int(round(value))),
    )


def save_cache_list_height(height, *, setting_key=CACHE_CARD_LIST_HEIGHT_SETTING):
    """Persist the user-resized cache card list height cap in app_settings.json.

    Passing ``None`` or ``MAX_CARD_LIST_HEIGHT`` clears the custom cap (stores
    ``None``) so future default changes are never overridden.
    """
    if height is None:
        stored = None
    else:
        clamped = max(
            MIN_RESIZABLE_CARD_LIST_HEIGHT,
            min(MAX_RESIZABLE_CARD_LIST_HEIGHT, int(round(height))),
        )
        stored = None if clamped == MAX_CARD_LIST_HEIGHT else clamped
    try:
        save_app_setting(setting_key, stored)
    except (AppSettingsError, OSError):
        return False
    return True


def _card_display_name(name):
    """Strip a trailing ``.h5`` extension (case-insensitive) for card titles."""
    text = str(name or "")
    if len(text) > 3 and text[-3:].lower() == ".h5":
        return text[:-3]
    return text


def _blend_hex(base_hex, overlay_hex, alpha):
    """Blend ``overlay_hex`` over ``base_hex`` at ``alpha`` (0..1) and return ``#rrggbb``."""
    base = QColor(str(base_hex or "#ffffff"))
    over = QColor(str(overlay_hex or "#5b5bd6"))
    if not base.isValid():
        base = QColor("#ffffff")
    if not over.isValid():
        return base.name()
    a = max(0.0, min(1.0, float(alpha)))
    inv = 1.0 - a
    r = round(base.red() * inv + over.red() * a)
    g = round(base.green() * inv + over.green() * a)
    b = round(base.blue() * inv + over.blue() * a)
    return f"#{r:02x}{g:02x}{b:02x}"


def _selected_card_bg_hex():
    """Return the selected card background color (exact Studio tip-panel tint)."""
    return TOKENS["tint"]


def _hex_to_rgb_f32(hex_color, fallback=(0.27, 0.53, 1.0)):
    color = QColor(str(hex_color or "").strip())
    if not color.isValid():
        return np.asarray(fallback, dtype=np.float32)
    return np.asarray(
        (color.redF(), color.greenF(), color.blueF()), dtype=np.float32
    )


def _disc_offsets(radius_px):
    """Return (dx, dy, coverage) arrays for an anti-aliased disc stamp."""
    extent = max(1, int(np.ceil(radius_px + 0.5)))
    grid = np.arange(-extent, extent + 1, dtype=np.int32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    dist = np.sqrt(xx.astype(np.float32) ** 2 + yy.astype(np.float32) ** 2)
    coverage = np.clip(radius_px + 0.5 - dist, 0.0, 1.0)
    mask = coverage > 0.05
    return xx[mask], yy[mask], coverage[mask].astype(np.float32)


def _rasterize_large_network(
    px, py, rgba, *, phys_w, phys_h, bg_rgb, radius_px
):
    """Fast vectorized anti-aliased node rasterizer for large networks.

    When ``bg_rgb`` is ``None``, renders onto a transparent RGBA canvas using
    Porter-Duff source-over compositing so the network blends directly onto
    the card surface without an inner frame or halo.
    """
    transparent_bg = bg_rgb is None
    if transparent_bg:
        premul_rgb = np.zeros((phys_h, phys_w, 3), dtype=np.float32)
        alpha_buf = np.zeros((phys_h, phys_w), dtype=np.float32)
    else:
        canvas = np.empty((phys_h, phys_w, 3), dtype=np.float32)
        canvas[:, :] = bg_rgb

    n_pts = len(px)
    max_points = 32000
    if n_pts > max_points:
        # Keep a deterministic stride plus the front-most tail in render order.
        tail = min(6000, n_pts // 3)
        head_budget = max_points - tail
        head_idx = np.linspace(0, n_pts - tail - 1, head_budget, dtype=np.int64)
        tail_idx = np.arange(n_pts - tail, n_pts, dtype=np.int64)
        keep = np.concatenate((head_idx, tail_idx))
        px = px[keep]
        py = py[keep]
        rgba = rgba[keep]

    ix = np.clip(np.rint(px).astype(np.int32), 0, phys_w - 1)
    iy = np.clip(np.rint(py).astype(np.int32), 0, phys_h - 1)

    dx_arr, dy_arr, cov_arr = _disc_offsets(radius_px)
    # Paint outer soft fringe first, then inner core so cores stay crisp.
    order = np.argsort(cov_arr)
    dx_arr = dx_arr[order]
    dy_arr = dy_arr[order]
    cov_arr = cov_arr[order]

    alphas = np.clip(rgba[:, 3], 0.0, 1.0)
    rgb = np.clip(rgba[:, :3], 0.0, 1.0)

    def paint_subset(sub_ix, sub_iy, sub_rgb, sub_alpha):
        if len(sub_ix) == 0:
            return
        # Deduplicate exact pixel hits keeping the last node in render order so
        # dense overlapping nodes stay fast and translucent layers don't darken.
        flat_keys = sub_iy.astype(np.int64) * phys_w + sub_ix.astype(np.int64)
        _, rev_idx = np.unique(flat_keys[::-1], return_index=True)
        chosen = np.sort((len(flat_keys) - 1) - rev_idx)
        ux = sub_ix[chosen]
        uy = sub_iy[chosen]
        uc = sub_rgb[chosen]
        ua = sub_alpha[chosen]
        for dx, dy, cov in zip(dx_arr, dy_arr, cov_arr):
            tx = ux + int(dx)
            ty = uy + int(dy)
            valid = (tx >= 0) & (tx < phys_w) & (ty >= 0) & (ty < phys_h)
            if not np.any(valid):
                continue
            vx = tx[valid]
            vy = ty[valid]
            src_a = ua[valid] * float(cov)
            w = src_a[:, None]
            if transparent_bg:
                inv = 1.0 - src_a
                premul_rgb[vy, vx] = uc[valid] * w + premul_rgb[vy, vx] * inv[:, None]
                alpha_buf[vy, vx] = src_a + alpha_buf[vy, vx] * inv
            else:
                canvas[vy, vx] = canvas[vy, vx] * (1.0 - w) + uc[valid] * w

    translucent = alphas < 0.85
    if np.any(translucent):
        paint_subset(ix[translucent], iy[translucent], rgb[translucent], alphas[translucent])
    solid = ~translucent
    if np.any(solid):
        paint_subset(ix[solid], iy[solid], rgb[solid], alphas[solid])

    out = np.empty((phys_h, phys_w, 4), dtype=np.uint8)
    if transparent_bg:
        nonzero = alpha_buf > 1e-6
        safe_a = np.where(nonzero, alpha_buf, 1.0)
        straight_rgb = np.where(nonzero[:, :, None], premul_rgb / safe_a[:, :, None], 0.0)
        out[:, :, :3] = np.clip(np.rint(straight_rgb * 255.0), 0, 255).astype(np.uint8)
        out[:, :, 3] = np.clip(np.rint(alpha_buf * 255.0), 0, 255).astype(np.uint8)
    else:
        out[:, :, :3] = np.clip(np.rint(canvas * 255.0), 0, 255).astype(np.uint8)
        out[:, :, 3] = 255
    img = QImage(
        out.data,
        phys_w,
        phys_h,
        phys_w * 4,
        QImage.Format.Format_RGBA8888,
    )
    return img.copy()


def _rasterize_small_network(
    px, py, rgba, rel_sizes, *, phys_w, phys_h, bg_hex, boundary_hex, base_radius
):
    """Anti-aliased QPainter rasterizer for small-to-medium networks (<= 2500 nodes)."""
    image = QImage(phys_w, phys_h, QImage.Format.Format_ARGB32_Premultiplied)
    if bg_hex is None:
        image.fill(Qt.GlobalColor.transparent)
    else:
        bg_color = QColor(str(bg_hex or "#ffffff"))
        if not bg_color.isValid():
            bg_color = QColor("#ffffff")
        image.fill(bg_color)

    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    draw_outline = len(px) <= 650
    outline_color = QColor(str(boundary_hex or "#09090b"))
    if not outline_color.isValid():
        outline_color = QColor("#09090b")
    outline_color.setAlpha(155)
    outline_pen = QPen(outline_color, max(0.7, base_radius * 0.22))

    # Quantize to uint8 once for fast QColor creation.
    rgba_u8 = np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)
    radii = (base_radius * rel_sizes).astype(np.float32)

    for i in range(len(px)):
        r = float(radii[i])
        r_u8, g_u8, b_u8, a_u8 = (
            int(rgba_u8[i, 0]),
            int(rgba_u8[i, 1]),
            int(rgba_u8[i, 2]),
            int(rgba_u8[i, 3]),
        )
        if a_u8 == 0:
            continue
        fill = QColor(r_u8, g_u8, b_u8, a_u8)
        painter.setBrush(fill)
        if draw_outline and a_u8 >= 150:
            painter.setPen(outline_pen)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(float(px[i]), float(py[i])), r, r)

    painter.end()
    return image


def render_cache_thumbnail_image(
    cache_path,
    *,
    width=THUMBNAIL_WIDTH,
    height=THUMBNAIL_HEIGHT,
    dpr=THUMBNAIL_DPR,
    bg_hex=None,
    default_node_hex="#4488ff",
    boundary_hex="#09090b",
):
    """Render a miniature 2D/3D network preview ``QImage`` from a layout cache ``.h5`` file.

    Thread-safe: constructs only ``QImage`` (never ``QPixmap``) so it can run
    safely on a background ``QThread``. When ``bg_hex`` is ``None`` (the default),
    renders onto a transparent RGBA canvas so the network blends directly onto
    any card background; when ``bg_hex`` is provided, fills with that color.
    For 3D layout caches (``positions.shape[1] >= 3``), uses an orthographic XY
    projection with back-to-front Z depth-sorting (unless an explicit non-trivial
    ``node_render_order`` overrides) and subtle Z-depth brightness/size modulation;
    2D caches remain 100% unchanged.
    Returns ``None`` when the cache cannot be read or has no visible finite
    node coordinates.
    """
    if not cache_path or not os.path.isfile(cache_path):
        return None
    import h5py

    try:
        with h5py.File(cache_path, "r") as hf:
            if "positions" not in hf:
                return None
            pos_raw = hf["positions"][:]
            if pos_raw.ndim != 2 or pos_raw.shape[0] == 0 or pos_raw.shape[1] < 2:
                return None
            n_total = int(pos_raw.shape[0])
            xy = np.asarray(pos_raw[:, :2], dtype=np.float32)
            is_3d = pos_raw.shape[1] >= 3
            z_raw = np.asarray(pos_raw[:, 2], dtype=np.float32) if is_3d else None

            visible = None
            if "visible_mask" in hf and len(hf["visible_mask"]) == n_total:
                visible = np.asarray(hf["visible_mask"][:], dtype=bool)

            colors = None
            if "colors" in hf and hf["colors"].ndim == 2 and hf["colors"].shape[0] == n_total:
                raw_colors = np.asarray(hf["colors"][:], dtype=np.float32)
                if raw_colors.max(initial=0.0) > 1.001:
                    raw_colors = raw_colors / 255.0
                if raw_colors.shape[1] == 4:
                    colors = np.clip(raw_colors, 0.0, 1.0)
                elif raw_colors.shape[1] == 3:
                    colors = np.ones((n_total, 4), dtype=np.float32)
                    colors[:, :3] = np.clip(raw_colors, 0.0, 1.0)

            sizes = None
            if "sizes" in hf and len(hf["sizes"]) == n_total:
                raw_sizes = np.asarray(hf["sizes"][:], dtype=np.float32)
                finite_pos = raw_sizes[np.isfinite(raw_sizes) & (raw_sizes > 0)]
                if len(finite_pos) > 0:
                    median_size = float(np.median(finite_pos))
                    if median_size > 0:
                        sizes = np.clip(raw_sizes / median_size, 0.55, 1.8)

            render_order = None
            if "node_render_order" in hf and len(hf["node_render_order"]) == n_total:
                raw_order = np.asarray(hf["node_render_order"][:], dtype=np.int64)
                if raw_order.ndim == 1 and raw_order.min() >= 0 and raw_order.max() < n_total:
                    render_order = raw_order
    except Exception:
        return None

    has_explicit_render_order = (
        render_order is not None
        and not np.array_equal(render_order, np.arange(n_total, dtype=np.int64))
    )
    if render_order is not None:
        xy = xy[render_order]
        if z_raw is not None:
            z_raw = z_raw[render_order]
        if visible is not None:
            visible = visible[render_order]
        if colors is not None:
            colors = colors[render_order]
        if sizes is not None:
            sizes = sizes[render_order]

    keep = np.isfinite(xy).all(axis=1)
    if z_raw is not None:
        keep &= np.isfinite(z_raw)
    if visible is not None:
        keep &= visible
    if not np.any(keep):
        return None

    xy = xy[keep]
    n_vis = len(xy)
    if colors is not None:
        rgba = colors[keep]
    else:
        default_rgb = _hex_to_rgb_f32(default_node_hex)
        rgba = np.empty((n_vis, 4), dtype=np.float32)
        rgba[:, :3] = default_rgb
        rgba[:, 3] = 1.0
    rel_sizes = sizes[keep] if sizes is not None else np.ones(n_vis, dtype=np.float32)

    if is_3d and z_raw is not None:
        z_vis = z_raw[keep]
        if not has_explicit_render_order:
            depth_order = np.argsort(z_vis, kind="stable")
            xy = xy[depth_order]
            z_vis = z_vis[depth_order]
            rgba = rgba[depth_order]
            rel_sizes = rel_sizes[depth_order]
        z_min = float(z_vis.min())
        z_max = float(z_vis.max())
        span_z = z_max - z_min
        if span_z >= 1e-6:
            # Subtle Z-depth cues: farther points slightly darker & smaller,
            # nearer points slightly brighter & larger for crisp 3D legibility.
            z_norm = (z_vis - z_min) / span_z
            shade = (0.72 + 0.34 * z_norm).astype(np.float32)
            rgba = rgba.copy()
            rgba[:, :3] = np.clip(rgba[:, :3] * shade[:, None], 0.0, 1.0)
            rel_sizes = rel_sizes * (0.82 + 0.36 * z_norm).astype(np.float32)

    phys_w = max(16, int(round(width * dpr)))
    phys_h = max(16, int(round(height * dpr)))
    pad = max(6.0, min(phys_w, phys_h) * 0.11)
    inner_w = max(1.0, phys_w - 2.0 * pad)
    inner_h = max(1.0, phys_h - 2.0 * pad)

    min_x = float(xy[:, 0].min())
    max_x = float(xy[:, 0].max())
    min_y = float(xy[:, 1].min())
    max_y = float(xy[:, 1].max())
    span_x = max_x - min_x
    span_y = max_y - min_y

    if span_x < 1e-6 and span_y < 1e-6:
        px = np.full(n_vis, phys_w * 0.5, dtype=np.float32)
        py = np.full(n_vis, phys_h * 0.5, dtype=np.float32)
    else:
        scale_x = inner_w / span_x if span_x >= 1e-6 else float("inf")
        scale_y = inner_h / span_y if span_y >= 1e-6 else float("inf")
        scale = min(scale_x, scale_y)
        draw_w = span_x * scale
        draw_h = span_y * scale
        offset_x = (phys_w - draw_w) * 0.5
        offset_y = (phys_h - draw_h) * 0.5
        px = (xy[:, 0] - min_x) * scale + offset_x
        # Flip Y so Cartesian +Y goes upward, matching the 2D Viewer canvas.
        py = (max_y - xy[:, 1]) * scale + offset_y

    if n_vis <= 60:
        base_r = 3.1 * dpr
    elif n_vis <= 300:
        base_r = 2.3 * dpr
    elif n_vis <= 1200:
        base_r = 1.65 * dpr
    elif n_vis <= 2500:
        base_r = 1.35 * dpr
    elif n_vis <= 15000:
        base_r = 1.15 * dpr
    else:
        base_r = 0.9 * dpr

    if n_vis <= 2500:
        image = _rasterize_small_network(
            px,
            py,
            rgba,
            rel_sizes,
            phys_w=phys_w,
            phys_h=phys_h,
            bg_hex=bg_hex,
            boundary_hex=boundary_hex,
            base_radius=base_r,
        )
    else:
        bg_rgb = (
            None
            if bg_hex is None
            else _hex_to_rgb_f32(bg_hex, fallback=(1.0, 1.0, 1.0))
        )
        image = _rasterize_large_network(
            px,
            py,
            rgba,
            phys_w=phys_w,
            phys_h=phys_h,
            bg_rgb=bg_rgb,
            radius_px=base_r,
        )
    image.setDevicePixelRatio(float(dpr))
    return image


class _ThumbnailWorker(QThread):
    """Renders a batch of cache thumbnails off the UI thread."""

    thumbnail_ready = Signal(int, str, object, object)

    def __init__(
        self, generation, tasks, *, bg_hex=None, default_node_hex="#4488ff", boundary_hex="#09090b"
    ):
        super().__init__()
        self.generation = generation
        self.tasks = list(tasks)  # list of (rel_path, abs_path, cache_key)
        self.bg_hex = bg_hex
        self.default_node_hex = default_node_hex
        self.boundary_hex = boundary_hex

    def run(self):
        for rel_path, abs_path, cache_key in self.tasks:
            if self.isInterruptionRequested():
                return
            img = render_cache_thumbnail_image(
                abs_path,
                width=THUMBNAIL_WIDTH,
                height=THUMBNAIL_HEIGHT,
                dpr=THUMBNAIL_DPR,
                bg_hex=self.bg_hex,
                default_node_hex=self.default_node_hex,
                boundary_hex=self.boundary_hex,
            )
            if self.isInterruptionRequested():
                return
            self.thumbnail_ready.emit(self.generation, rel_path, cache_key, img)


def _format_cache_timestamp(raw_utc):
    """Parse an ISO-8601 UTC timestamp and format it in the local system timezone."""
    if not raw_utc or not isinstance(raw_utc, str):
        return ""
    text = raw_utc.strip()
    if not text:
        return ""
    # Preserve plain date-only strings without shifting timezone.
    if len(text) <= 10 and "T" not in text and " " not in text:
        return text
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    dt = None
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        for fmt in (
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%d %H:%M",
        ):
            try:
                dt = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
    if dt is None:
        return text
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone().strftime("%Y-%m-%d %H:%M")


def _short_normalization_name(norm_mode):
    names = {
        "alignment_length": translate("Config", "Alignment Length", "normalization"),
        "shorter_sequence": translate("Config", "Shorter Sequence", "normalization"),
        "longer_sequence": translate("Config", "Longer Sequence", "normalization"),
        "average_sequence": translate("Config", "Average Sequence", "normalization"),
    }
    return names.get(norm_mode, norm_mode)


def _short_badge_normalization_name(norm_mode):
    names = {
        "alignment_length": translate("Config", "Align"),
        "shorter_sequence": translate("Config", "Short"),
        "longer_sequence": translate("Config", "Long"),
        "average_sequence": translate("Config", "Avg"),
    }
    return names.get(norm_mode, norm_mode)


def _gte_symbol(font=None):
    """Return ``≥`` when supported by ``font`` (verified for Noto Sans), else ``>=``."""
    try:
        if font is None:
            app = QApplication.instance()
            font = app.font() if app is not None else None
        if font is not None and not QFontMetrics(font).inFontUcs4(0x2265):
            return ">="
    except Exception:
        pass
    return "\u2265"


def build_cache_card_badges(session_config, *, font=None):
    """Return ``[(label, role), ...]`` pill badges for Row 0 of a saved cache card.

    ``role`` is ``"neutral"`` (scoring mode, normalization, or unset cutoff) or
    ``"accent"`` (method-specific cutoff or manifold parameter highlighted in
    the active theme color).
    """
    if not isinstance(session_config, dict):
        return []

    badges = []
    net_type = str(session_config.get("network_type") or "alignment").strip().lower()
    if net_type == "blast":
        score_kind = session_config.get("score_kind") or cache_manifest.SCORE_KIND_EVALUE
        badges.append(("BLAST", "neutral"))
        if score_kind == cache_manifest.SCORE_KIND_EFI:
            badges.append(("EFI", "neutral"))
        else:
            evalue_badge = translate("Config", "-Log10 E")
            badges.append((evalue_badge, "neutral"))
    else:
        score_mode = str(session_config.get("alignment_score") or "").strip().lower()
        norm_mode = str(session_config.get("normalization") or "").strip()
        score_labels = {
            "global": translate("Config", "Global", "alignment score"),
            "local": translate("Config", "Local", "alignment score"),
        }
        score_label = score_labels.get(score_mode, score_mode.title() if score_mode else "")
        norm_label = _short_badge_normalization_name(norm_mode) if norm_mode else ""
        if score_label:
            badges.append((score_label, "neutral"))
        if norm_label:
            badges.append((norm_label, "neutral"))

    method = str(session_config.get("layout_method") or "ssn").strip().lower()
    if method == "umap":
        k_val = int(session_config.get("umap_neighbors", 15))
        md_val = float(session_config.get("umap_min_dist", 0.1))
        badges.append((f"k={k_val}", "accent"))
        badges.append((f"md={md_val:g}", "accent"))
        return badges

    if method == "pacmap":
        k_val = int(session_config.get("pacmap_neighbors", 10))
        badges.append((f"k={k_val}", "accent"))
        return badges

    top_pct = session_config.get("top_edge_percent")
    thresh = session_config.get("similarity_threshold")
    if top_pct is not None:
        cutoff_label = translate("Config", "Top {pct:g}%").format(pct=float(top_pct))
        badges.append((cutoff_label, "accent"))
    elif thresh is not None:
        gte = _gte_symbol(font)
        badges.append((f"{gte} {float(thresh):g}", "accent"))
    else:
        unset_label = translate("Config", "(unset)")
        badges.append((unset_label, "neutral"))

    return badges


def format_cache_card_scoring_filter(session_config):
    """Return ``(scoring_text, filter_text)`` combined cleanly for one card line.

    Intentionally concise: omits Needleman-Wunsch/Smith-Waterman parentheticals,
    Min Occupancy, Physics parameters, and node/edge counts.
    """
    if not isinstance(session_config, dict):
        return "", ""

    net_type = str(session_config.get("network_type") or "alignment").strip().lower()
    if net_type == "blast":
        net_label = (session_config.get("network_label") or "BLAST").strip()
        score_kind = session_config.get("score_kind") or cache_manifest.SCORE_KIND_EVALUE
        if score_kind == cache_manifest.SCORE_KIND_EFI:
            scoring_text = translate("Config", "EFI Alignment Score")
            if net_label and "efi" not in net_label.lower():
                scoring_text = f"{net_label} ({scoring_text})"
        else:
            evalue_label = translate("Config", "-Log10 E-Value")
            scoring_text = f"{net_label} ({evalue_label})"
    else:
        score_mode = str(session_config.get("alignment_score") or "").strip().lower()
        norm_mode = str(session_config.get("normalization") or "").strip()
        score_labels = {
            "global": translate("Config", "Global", "alignment score"),
            "local": translate("Config", "Local", "alignment score"),
        }
        score_label = score_labels.get(score_mode, score_mode.title() if score_mode else "")
        norm_label = _short_normalization_name(norm_mode) if norm_mode else ""
        if score_label and norm_label:
            scoring_text = f"{score_label} ({norm_label})"
        else:
            scoring_text = score_label or norm_label

    method = str(session_config.get("layout_method") or "ssn").strip().lower()
    if method == "umap":
        k_val = int(session_config.get("umap_neighbors", 15))
        md_val = float(session_config.get("umap_min_dist", 0.1))
        filter_text = translate("Config", "UMAP k={k}, min_dist={md:g}").format(
            k=k_val, md=md_val
        )
    elif method == "pacmap":
        k_val = int(session_config.get("pacmap_neighbors", 10))
        filter_text = translate("Config", "PaCMAP k={k}").format(k=k_val)
    else:
        top_pct = session_config.get("top_edge_percent")
        thresh = session_config.get("similarity_threshold")
        if top_pct is not None:
            filter_text = translate("Config", "Top {pct:g}%").format(pct=float(top_pct))
        elif thresh is not None:
            filter_text = translate("Config", "Score {score:g}").format(score=float(thresh))
        else:
            filter_text = translate("Config", "(unset)")

    return scoring_text, filter_text


def build_cache_card_details_html(info):
    """Build compact 3-line HTML details for the right side of a layout cache card.

    Shows:
      1. Combined Scoring & Filter line
      2. MSA filename (+ status badge)
      3. Embedding filename (+ status badge)
    MSA reference IDs, alignment offsets, physics, and node/edge counts are
    intentionally omitted.
    """
    muted = TOKENS["text_muted"]
    subtle = TOKENS["text_subtle"]
    primary_txt = TOKENS["text"]
    soft = TOKENS["text_soft"]

    if not isinstance(info, dict):
        empty_msg = translate("Config", "No saved session configuration.")
        return f'<div style="color: {subtle};">{html.escape(empty_msg)}</div>'

    sc = info.get("session_config")
    if not isinstance(sc, dict):
        empty_msg = translate("Config", "No saved session configuration.")
        return f'<div style="color: {subtle};">{html.escape(empty_msg)}</div>'

    lines = []

    # 1. Combined Scoring · Filter
    scoring_text, filter_text = format_cache_card_scoring_filter(sc)
    summary_parts = []
    if scoring_text:
        summary_parts.append(f'<span style="color: {soft};">{html.escape(scoring_text)}</span>')
    if filter_text:
        summary_parts.append(
            f'<span style="color: {primary_txt}; font-weight: 600;">{html.escape(filter_text)}</span>'
        )
    if summary_parts:
        lines.append(
            '<div style="margin: 0px 0px 2px 0px; line-height: 125%;">'
            + f' <span style="color: {subtle};">·</span> '.join(summary_parts)
            + "</div>"
        )

    def file_row(label_text, value_html):
        return (
            f'<tr><td valign="top" style="color: {muted}; font-weight: 600; '
            f'white-space: nowrap; padding: 0px 6px 0px 0px;">{html.escape(label_text)}</td>'
            f'<td valign="top" width="100%" style="color: {soft}; padding: 0px;">{value_html}</td></tr>'
        )

    rows = []
    none_lbl = translate("Config", "(none)")
    missing_lbl = translate("Config", "missing")
    msa_lbl = translate("Config", "MSA:")
    embed_lbl = translate("Config", "Embed:")

    # 2. MSA (+ status)
    msa_raw = (sc.get("msa_file") or "").strip()
    if msa_raw:
        msa_name = html.escape(wrappable(os.path.basename(msa_raw)))
        badge_html = ""
        if info.get("msa_exists") is True:
            badge_html = f" {status_mark('success')}"
        elif info.get("msa_exists") is False:
            badge_html = (
                f' {status_mark("warning")} '
                f'<span style="color: {status_color("warning")};">'
                f"{html.escape(missing_lbl)}</span>"
            )
        msa_html = f'<span style="color: {primary_txt};">{msa_name}</span>{badge_html}'
    else:
        msa_html = f'<span style="color: {subtle};">{html.escape(none_lbl)}</span>'
    rows.append(file_row(msa_lbl, msa_html))

    # 3. Embedding (+ status)
    embed_raw = (sc.get("embedding_file") or "").strip()
    if embed_raw:
        embed_name = html.escape(wrappable(os.path.basename(embed_raw)))
        badge_html = ""
        if info.get("embedding_exists") is True:
            badge_html = f" {status_mark('success')}"
        elif info.get("embedding_exists") is False:
            badge_html = (
                f' {status_mark("warning")} '
                f'<span style="color: {status_color("warning")};">'
                f"{html.escape(missing_lbl)}</span>"
            )
        embed_html = f'<span style="color: {primary_txt};">{embed_name}</span>{badge_html}'
    else:
        embed_html = f'<span style="color: {subtle};">{html.escape(none_lbl)}</span>'
    rows.append(file_row(embed_lbl, embed_html))

    lines.append(
        '<table width="100%" cellspacing="0" cellpadding="0" style="margin: 0px;">'
        + "".join(rows)
        + "</table>"
    )
    return "".join(lines)


def build_cache_card_metadata_rows(info):
    """Build ``(fallback_runs, msa_spec, embed_spec)`` for a saved layout cache card.

    Each spec dict contains ``label``, ``value``, ``status`` (``"exists"``,
    ``"missing"``, ``"unverified"``, or ``"none"``), and ``tooltip``.
    MSA reference IDs and alignment offsets are intentionally omitted so the
    card stays compact and scannable.
    """
    if not isinstance(info, dict) or not isinstance(info.get("session_config"), dict):
        empty_msg = translate("Config", "No saved session configuration.")
        return [(empty_msg, "text_subtle", False)], None, None

    sc = info["session_config"]
    none_lbl = translate("Config", "(none)")
    missing_lbl = translate("Config", "missing")
    msa_lbl = translate("Config", "MSA:")
    embed_lbl = translate("Config", "Embed:")

    def _row_spec(label, raw_path, exists_flag):
        raw_str = (raw_path or "").strip()
        if not raw_str:
            return {
                "label": label,
                "value": none_lbl,
                "status": "none",
                "tooltip": f"{label} {none_lbl}",
            }
        filename = os.path.basename(raw_str)
        if exists_flag is True:
            status = "exists"
            tooltip = f"{label} {filename}"
        elif exists_flag is False:
            status = "missing"
            tooltip = f"{label} {filename} ({missing_lbl})"
        else:
            status = "unverified"
            tooltip = f"{label} {filename}"
        return {
            "label": label,
            "value": filename,
            "status": status,
            "tooltip": tooltip,
        }

    msa_spec = _row_spec(msa_lbl, sc.get("msa_file"), info.get("msa_exists"))
    embed_spec = _row_spec(embed_lbl, sc.get("embedding_file"), info.get("embedding_exists"))
    return [], msa_spec, embed_spec


def _extract_cache_timestamp(info, *, cache_entry_meta=None):
    """Extract and format the local saved timestamp from cache metadata."""
    sc = None
    if isinstance(info, dict) and isinstance(info.get("session_config"), dict):
        sc = info["session_config"]
    elif isinstance(cache_entry_meta, dict) and isinstance(
        cache_entry_meta.get("session_config"), dict
    ):
        sc = cache_entry_meta["session_config"]

    raw_ts = None
    if isinstance(sc, dict):
        raw_ts = sc.get("saved_at_utc")
    if not raw_ts and isinstance(info, dict):
        raw_ts = info.get("modified_utc")
    if not raw_ts and isinstance(cache_entry_meta, dict):
        raw_ts = cache_entry_meta.get("modified_utc")
    return _format_cache_timestamp(raw_ts)


def build_cache_card_tooltip(info, *, fallback_title=""):
    """Return a clean plain-text summary tooltip (full filename + local saved timestamp)."""
    filename = ""
    if isinstance(info, dict):
        filename = str(info.get("filename") or "").strip()
        if not filename and info.get("path"):
            filename = os.path.basename(str(info["path"]))
    if not filename:
        filename = str(fallback_title or "").strip()
    local_ts = _extract_cache_timestamp(info)
    if filename and local_ts:
        saved_text = translate("Config", "Saved {timestamp}").format(timestamp=local_ts)
        return f"{filename} \u00b7 {saved_text}"
    if local_ts:
        return translate("Config", "Saved {timestamp}").format(timestamp=local_ts)
    return filename


def _format_tip_number(value):
    """Format a numeric session parameter compactly without trailing zeros."""
    if value is None or isinstance(value, bool):
        return ""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value).strip()
    if num == 0.0:
        return "0"
    return f"{num:g}"


def _format_cache_tip_layout_parts(session_config):
    """Return ``[(text, highlight), ...]`` unabbreviated layout/scoring/filter items for Tip Panel."""
    if not isinstance(session_config, dict):
        return []

    net_type = str(session_config.get("network_type") or "alignment").strip().lower()
    scoring_parts = []
    if net_type == "blast":
        net_label = str(session_config.get("network_label") or "BLAST").strip() or "BLAST"
        score_kind = session_config.get("score_kind") or cache_manifest.SCORE_KIND_EVALUE
        if score_kind == cache_manifest.SCORE_KIND_EFI:
            efi_label = translate("Config", "EFI Alignment Score")
            base_label = net_label[:-4] if net_label.lower().endswith("-efi") else net_label
            base_label = base_label.strip() or "BLAST"
            scoring_parts.append((f"{base_label} ({efi_label})", False))
        else:
            evalue_label = translate("Config", "-Log10 E-Value")
            scoring_parts.append((f"{net_label} ({evalue_label})", False))
    else:
        score_mode = str(session_config.get("alignment_score") or "").strip().lower()
        norm_mode = str(session_config.get("normalization") or "").strip()
        full_score_labels = {
            "global": translate("Config", "Global (Needleman-Wunsch)"),
            "local": translate("Config", "Local (Smith-Waterman)"),
        }
        score_label = full_score_labels.get(
            score_mode, score_mode.title() if score_mode else ""
        )
        norm_label = _short_normalization_name(norm_mode) if norm_mode else ""
        if score_label:
            scoring_parts.append((score_label, False))
        if norm_label:
            scoring_parts.append((norm_label, False))

    trailing_parts = []
    raw_min_occ = session_config.get("min_occupancy_percent")
    if raw_min_occ is not None and not isinstance(raw_min_occ, bool):
        occ_str = _format_tip_number(raw_min_occ)
        if occ_str:
            trailing_parts.append(
                (translate("Config", "Min Occupancy {pct}%").format(pct=occ_str), False)
            )

    method = str(session_config.get("layout_method") or "ssn").strip().lower()
    if method == "umap":
        k_val = int(session_config.get("umap_neighbors", 15))
        md_val = float(session_config.get("umap_min_dist", 0.1))
        method_text = translate("Config", "UMAP (k={k}, min_dist={md:g})").format(
            k=k_val, md=md_val
        )
        return [*scoring_parts, (method_text, True), *trailing_parts]
    if method == "pacmap":
        k_val = int(session_config.get("pacmap_neighbors", 10))
        method_text = translate("Config", "PaCMAP (k={k})").format(k=k_val)
        return [*scoring_parts, (method_text, True), *trailing_parts]

    top_pct = session_config.get("top_edge_percent")
    thresh = session_config.get("similarity_threshold")
    if top_pct is not None:
        filter_text = translate("Config", "Top {pct:g}%").format(pct=float(top_pct))
        filter_part = (filter_text, True)
    elif thresh is not None:
        gte = _gte_symbol()
        filter_text = translate("Config", "Score {gte} {score:g}").format(
            gte=gte, score=float(thresh)
        )
        filter_part = (filter_text, True)
    else:
        unset_lbl = translate("Config", "(unset)")
        filter_part = (unset_lbl, False)
    return [*scoring_parts, filter_part, *trailing_parts]


def _format_cache_tip_physics_entries(physics):
    """Return ordered ``[(label, value), ...]`` pairs for the SSN Physics Tip Panel table."""
    if not isinstance(physics, dict) or not physics:
        return []

    entries = []
    auto_lbl = translate("Config", "Auto")
    on_lbl = translate("Config", "On")
    off_lbl = translate("Config", "Off")

    # Row 1: Spring K, Coulomb K, Coulomb Cutoff, Damping
    for key, label in (
        ("SPRING_K", translate("Config", "Spring K")),
        ("COULOMB_K", translate("Config", "Coulomb K")),
        ("COULOMB_CUTOFF", translate("Config", "Coulomb Cutoff")),
        ("DAMPING", translate("Config", "Damping")),
    ):
        if key in physics and physics[key] is not None:
            val_str = _format_tip_number(physics[key])
            if val_str:
                entries.append((label, val_str))

    # Row 2: Step (DT), Max Steps, RMSD, Drop
    has_dt = "DT" in physics and physics["DT"] is not None
    has_auto_dt = "AUTO_DT" in physics and physics["AUTO_DT"] is not None
    if has_dt or has_auto_dt:
        auto_dt = bool(physics.get("AUTO_DT"))
        dt_str = _format_tip_number(physics.get("DT")) if has_dt else ""
        if auto_dt:
            step_val = f"{dt_str} ({auto_lbl})" if dt_str else auto_lbl
        else:
            step_val = dt_str or off_lbl
        entries.append((translate("Config", "Step (DT)"), step_val))

    if "MAX_STEPS" in physics and physics["MAX_STEPS"] is not None:
        try:
            max_steps_str = f"{int(physics['MAX_STEPS']):,}"
        except (TypeError, ValueError):
            max_steps_str = str(physics["MAX_STEPS"]).strip()
        if max_steps_str:
            entries.append((translate("Config", "Max Steps"), max_steps_str))

    if "RMSD_THRESHOLD" in physics and physics["RMSD_THRESHOLD"] is not None:
        rmsd_str = _format_tip_number(physics["RMSD_THRESHOLD"])
        if rmsd_str:
            entries.append((translate("Config", "RMSD"), rmsd_str))

    if (
        "PERCENTAGE_DROP_THRESHOLD" in physics
        and physics["PERCENTAGE_DROP_THRESHOLD"] is not None
    ):
        drop_num = _format_tip_number(physics["PERCENTAGE_DROP_THRESHOLD"])
        if drop_num:
            entries.append((translate("Config", "Drop"), f"{drop_num}%"))

    # Row 3: Window, Progressive, Packing, Device
    if "RMSD_WINDOW" in physics and physics["RMSD_WINDOW"] is not None:
        try:
            win_str = str(int(physics["RMSD_WINDOW"]))
        except (TypeError, ValueError):
            win_str = str(physics["RMSD_WINDOW"]).strip()
        if win_str:
            entries.append((translate("Config", "Window"), win_str))

    if (
        "ENABLE_PROGRESSIVE_SIMULATION" in physics
        and physics["ENABLE_PROGRESSIVE_SIMULATION"] is not None
    ):
        prog_val = on_lbl if bool(physics["ENABLE_PROGRESSIVE_SIMULATION"]) else off_lbl
        entries.append((translate("Config", "Progressive"), prog_val))

    has_geom = "PACKING_GEOMETRY" in physics and bool(
        str(physics.get("PACKING_GEOMETRY") or "").strip()
    )
    has_grid = "PACKING_GRID_SIZE" in physics and physics["PACKING_GRID_SIZE"] is not None
    if has_geom or has_grid:
        raw_geom = str(physics.get("PACKING_GEOMETRY") or "").strip()
        geom_map = {
            "square": translate("Config", "Square", "packing geometry"),
            "circle": translate("Config", "Circle", "packing geometry"),
        }
        geom_lbl = geom_map.get(raw_geom.lower(), raw_geom)
        grid_str = _format_tip_number(physics["PACKING_GRID_SIZE"]) if has_grid else ""
        if geom_lbl and grid_str:
            pack_val = f"{geom_lbl} ({grid_str})"
        else:
            pack_val = geom_lbl or grid_str
        if pack_val:
            entries.append((translate("Config", "Packing"), pack_val))

    if "LAYOUT_DEVICE_SELECTION" in physics:
        raw_dev = str(physics.get("LAYOUT_DEVICE_SELECTION") or "").strip()
        dev_val = auto_lbl if (not raw_dev or raw_dev.lower() == "auto") else raw_dev
        entries.append((translate("Config", "Device"), dev_val))

    return entries


def _measure_physics_table_width(entries, cols, font=None):
    """Return conservative pixel width needed by ``cols`` aligned (label, value) column pairs."""
    if not entries or cols <= 0:
        return 0
    if font is None:
        app = QApplication.instance()
        font = app.font() if app is not None else QFont()
    label_font = QFont(font)
    label_font.setWeight(QFont.Weight.DemiBold)
    value_font = QFont(font)
    value_font.setWeight(QFont.Weight.Normal)
    fm_lbl = QFontMetrics(label_font)
    fm_val = QFontMetrics(value_font)

    total_w = 0
    for col_idx in range(cols):
        col_items = entries[col_idx::cols]
        max_lbl_w = (
            max((fm_lbl.horizontalAdvance(f"{lbl}:") for lbl, _ in col_items), default=0)
            + PHYSICS_TABLE_CELL_SLOP
        )
        max_val_w = (
            max((fm_val.horizontalAdvance(str(val)) for _, val in col_items), default=0)
            + PHYSICS_TABLE_CELL_SLOP
        )
        total_w += (
            max_lbl_w
            + PHYSICS_TABLE_LABEL_GAP
            + max_val_w
            + (PHYSICS_TABLE_COL_GAP if col_idx < cols - 1 else 0)
        )
    return total_w


def _choose_physics_table_columns(
    entries,
    available_width,
    font=None,
    candidates=PHYSICS_TABLE_COLUMN_CANDIDATES,
):
    """Choose the widest column count from ``candidates`` that fits inside ``available_width``.

    When ``available_width`` is ``None``, defaults cleanly to ``4`` (clamped to
    ``len(entries)``) for deterministic backwards-compatible HTML output.
    """
    if not entries:
        return 1
    if available_width is None:
        return max(1, min(PHYSICS_TABLE_DEFAULT_COLUMNS, len(entries)))
    avail = int(available_width)
    if avail <= 0:
        return 1
    for cols in candidates:
        cols_int = int(cols)
        if cols_int <= 0:
            continue
        if cols_int > len(entries) and cols_int != 1:
            continue
        if _measure_physics_table_width(entries, cols_int, font=font) <= avail:
            return cols_int
    return 1


def _build_cache_tip_physics_table_html(
    physics,
    *,
    primary_txt,
    muted,
    separator,
    available_width=None,
    font=None,
):
    """Build a responsive Studio-themed HTML table with aligned label and value cells."""
    entries = _format_cache_tip_physics_entries(physics)
    if not entries:
        return ""

    cols = _choose_physics_table_columns(entries, available_width, font=font)
    trs = []
    for row_start in range(0, len(entries), cols):
        chunk = entries[row_start : row_start + cols]
        is_first = row_start == 0
        top_css = (
            f"border-top: 1px solid {separator}; padding-top: 5px;"
            if is_first
            else "padding-top: 2px;"
        )
        tds = []
        if cols == 1:
            label, val = chunk[0]
            tds.append(
                f'<td valign="top" style="{top_css} color: {muted}; font-weight: 600; '
                f'white-space: nowrap; padding-right: {PHYSICS_TABLE_LABEL_GAP}px; '
                f'padding-bottom: 1px; line-height: 120%;">{html.escape(label)}:</td>'
            )
            tds.append(
                f'<td width="100%" valign="top" style="{top_css} color: {primary_txt}; '
                f'padding-bottom: 1px; line-height: 120%;">'
                f"{html.escape(wrappable(val))}</td>"
            )
        else:
            for col_idx in range(cols):
                pad_r = 0 if col_idx == cols - 1 else PHYSICS_TABLE_COL_GAP
                if col_idx < len(chunk):
                    label, val = chunk[col_idx]
                    tds.append(
                        f'<td valign="top" style="{top_css} color: {muted}; font-weight: 600; '
                        f'white-space: nowrap; padding-right: {PHYSICS_TABLE_LABEL_GAP}px; '
                        f'padding-bottom: 1px; line-height: 120%;">{html.escape(label)}:</td>'
                    )
                    tds.append(
                        f'<td valign="top" style="{top_css} color: {primary_txt}; '
                        f'white-space: nowrap; padding-right: {pad_r}px; '
                        f'padding-bottom: 1px; line-height: 120%;">'
                        f"{html.escape(wrappable(val))}</td>"
                    )
                else:
                    tds.append(f'<td style="{top_css} padding-bottom: 1px;"></td>')
                    tds.append(f'<td style="{top_css} padding-bottom: 1px;"></td>')
            # Trailing elastic spacer keeps the hairline divider full-width without
            # stretching the snugly aligned label/value columns.
            tds.append(f'<td width="100%" style="{top_css} padding-bottom: 1px;"></td>')
        trs.append("<tr>" + "".join(tds) + "</tr>")

    return (
        '<table width="100%" cellspacing="0" cellpadding="0" '
        'style="margin: 6px 0px 0px 0px;">'
        + "".join(trs)
        + "</table>"
    )


def build_cache_card_tip_html(
    info,
    *,
    cache_entry_meta=None,
    available_width=None,
    font=None,
):
    """Build full, untruncated Studio-themed Tip Panel HTML for a saved layout cache card.

    Reads live ``TOKENS`` so Light, Dark, Theme Color, and High Contrast modes stay
    in sync. Suitable for ``SpacedTipLabel.setReport(html, "info")``.
    """
    primary_txt = TOKENS["text"]
    soft = TOKENS["text_soft"]
    muted = TOKENS["text_muted"]
    subtle = TOKENS["text_subtle"]
    separator = TOKENS["separator"]
    dot_sep = f' <span style="color: {subtle};">\u00b7</span> '

    merged = {}
    if isinstance(cache_entry_meta, dict):
        merged.update(cache_entry_meta)
    if isinstance(info, dict):
        for key, value in info.items():
            if value is not None or key not in merged:
                merged[key] = value

    sc = None
    meta_sc = (
        cache_entry_meta.get("session_config")
        if isinstance(cache_entry_meta, dict)
        and isinstance(cache_entry_meta.get("session_config"), dict)
        else None
    )
    info_sc = (
        info.get("session_config")
        if isinstance(info, dict) and isinstance(info.get("session_config"), dict)
        else None
    )
    if meta_sc is not None or info_sc is not None:
        sc = {}
        if meta_sc is not None:
            sc.update(meta_sc)
        if info_sc is not None:
            sc.update(info_sc)

    if not merged and sc is None:
        empty_msg = translate("Config", "No saved session configuration.")
        return (
            f'<p style="margin: 0px; line-height: 120%; color: {subtle};">'
            f"{html.escape(empty_msg)}</p>"
        )

    parts = []

    # 1. Title line: full untruncated filename (card-title size, bold) + local saved date/time.
    filename = str(merged.get("filename") or "").strip()
    if not filename and merged.get("path"):
        filename = os.path.basename(str(merged["path"]))
    local_ts = _extract_cache_timestamp(
        {**merged, "session_config": sc}, cache_entry_meta=cache_entry_meta
    )
    title_spans = []
    if filename:
        title_spans.append(
            f'<span style="font-size: {CARD_TITLE_PIXEL_SIZE}px; font-weight: 600; '
            f'color: {primary_txt};">{html.escape(wrappable(filename))}</span>'
        )
    if local_ts:
        saved_text = translate("Config", "Saved {timestamp}").format(timestamp=local_ts)
        title_spans.append(
            f'<span style="color: {muted};">{html.escape(saved_text)}</span>'
        )
    if title_spans:
        parts.append(
            '<p style="margin: 0px; line-height: 125%;">'
            + dot_sep.join(title_spans)
            + "</p>"
        )

    # 2. Unabbreviated Layout / Scoring / Filter / Min Occupancy summary line.
    if isinstance(sc, dict):
        layout_parts = _format_cache_tip_layout_parts(sc)
        if layout_parts:
            summary_spans = []
            for text, highlight in layout_parts:
                if highlight:
                    summary_spans.append(
                        f'<span style="color: {primary_txt}; font-weight: 600;">'
                        f"{html.escape(text)}</span>"
                    )
                else:
                    summary_spans.append(
                        f'<span style="color: {soft};">{html.escape(text)}</span>'
                    )
            top_margin = 3 if parts else 0
            parts.append(
                f'<p style="margin: {top_margin}px 0px 0px 0px; line-height: 120%;">'
                + dot_sep.join(summary_spans)
                + "</p>"
            )
    else:
        empty_msg = translate("Config", "No saved session configuration.")
        top_margin = 3 if parts else 0
        parts.append(
            f'<p style="margin: {top_margin}px 0px 0px 0px; line-height: 120%; '
            f'color: {subtle};">{html.escape(empty_msg)}</p>'
        )

    has_icon_col = isinstance(sc, dict)

    def _detail_row(label_text, value_html, *, icon_html=""):
        icon_cell = (
            f'<td width="19" valign="top" style="padding: 2px 5px 1px 0px;">{icon_html}</td>'
            if has_icon_col
            else ""
        )
        return (
            f"<tr>{icon_cell}"
            f'<td valign="top" style="color: {muted}; font-weight: 600; '
            f'white-space: nowrap; padding: 1px 8px 1px 0px; line-height: 120%;">'
            f"{html.escape(label_text)}</td>"
            f'<td valign="top" width="100%" style="color: {soft}; '
            f'padding: 1px 0px 1px 0px; line-height: 120%;">{value_html}</td></tr>'
        )

    rows = []
    missing_lbl = translate("Config", "missing")
    none_lbl = translate("Config", "(none)")

    def _file_row_parts(raw_path, exists_flag):
        raw_str = str(raw_path or "").strip()
        if not raw_str:
            return "", f'<span style="color: {subtle};">{html.escape(none_lbl)}</span>'
        name_html = html.escape(wrappable(os.path.basename(raw_str)))
        if exists_flag is True:
            return status_mark("success"), f'<span style="color: {primary_txt};">{name_html}</span>'
        if exists_flag is False:
            return (
                status_mark("warning"),
                f'<span style="color: {primary_txt};">{name_html}</span> '
                f'<span style="color: {status_color("warning")};">'
                f"({html.escape(missing_lbl)})</span>",
            )
        return "", f'<span style="color: {primary_txt};">{name_html}</span>'

    if isinstance(sc, dict):
        # 3. MSA row: leading status icon + full filename (or "(none)").
        msa_lbl = translate("Config", "MSA:")
        msa_icon, msa_value_html = _file_row_parts(sc.get("msa_file"), merged.get("msa_exists"))
        rows.append(_detail_row(msa_lbl, msa_value_html, icon_html=msa_icon))

        # 4. Embedding row: leading status icon + full filename (or "(none)").
        embed_lbl = translate("Config", "Embedding:")
        embed_icon, embed_value_html = _file_row_parts(
            sc.get("embedding_file"), merged.get("embedding_exists")
        )
        rows.append(_detail_row(embed_lbl, embed_value_html, icon_html=embed_icon))

        # 5. Dedicated Reference row: alignment reference ID (+ offset) or "(none)".
        ref_lbl = translate("Config", "Reference:")
        ref_id = str(sc.get("alignment_reference_id") or "").strip()
        raw_offset = sc.get("alignment_offset", 0)
        try:
            offset_val = (
                int(raw_offset)
                if raw_offset not in (None, "", "None")
                and not isinstance(raw_offset, bool)
                else 0
            )
        except (TypeError, ValueError):
            offset_val = 0
        if ref_id:
            ref_display = f"{ref_id} ({offset_val:+d})" if offset_val != 0 else ref_id
            ref_value_html = (
                f'<span style="color: {primary_txt};">'
                f"{html.escape(wrappable(ref_display))}</span>"
            )
        elif offset_val != 0:
            offset_text = translate("Config", "Offset: {offset}").format(
                offset=f"{offset_val:+d}"
            )
            ref_value_html = f'<span style="color: {muted};">{html.escape(offset_text)}</span>'
        else:
            ref_value_html = f'<span style="color: {subtle};">{html.escape(none_lbl)}</span>'
        rows.append(_detail_row(ref_lbl, ref_value_html))

    # 6. Saved network size (node / edge count) when present in metadata.
    raw_nodes = merged.get("node_count")
    if raw_nodes is None and isinstance(sc, dict):
        raw_nodes = sc.get("node_count")
    raw_edges = merged.get("edge_count")
    if raw_edges is None and isinstance(sc, dict):
        raw_edges = sc.get("edge_count")

    size_parts = []
    if raw_nodes is not None and not isinstance(raw_nodes, bool):
        try:
            nodes_text = translate("Config", "{count} nodes").format(
                count=f"{int(raw_nodes):,}"
            )
            size_parts.append(f'<span style="color: {soft};">{html.escape(nodes_text)}</span>')
        except (TypeError, ValueError):
            pass
    if raw_edges is not None and not isinstance(raw_edges, bool):
        try:
            edges_text = translate("Config", "{count} edges").format(
                count=f"{int(raw_edges):,}"
            )
            size_parts.append(f'<span style="color: {soft};">{html.escape(edges_text)}</span>')
        except (TypeError, ValueError):
            pass
    if size_parts:
        network_lbl = translate("Config", "Network:")
        rows.append(_detail_row(network_lbl, dot_sep.join(size_parts)))

    if rows:
        top_margin = 5 if parts else 0
        parts.append(
            f'<table width="100%" cellspacing="0" cellpadding="0" '
            f'style="margin: {top_margin}px 0px 0px 0px;">'
            + "".join(rows)
            + "</table>"
        )

    # 7. Structured Physics simulation parameter table for SSN caches (omitted for UMAP/PaCMAP).
    if isinstance(sc, dict):
        method = str(sc.get("layout_method") or "ssn").strip().lower()
        physics = sc.get("physics")
        if method not in ("umap", "pacmap") and isinstance(physics, dict) and physics:
            physics_html = _build_cache_tip_physics_table_html(
                physics,
                primary_txt=primary_txt,
                muted=muted,
                separator=separator,
                available_width=available_width,
                font=font,
            )
            if physics_html:
                parts.append(physics_html)

    # 8. Subtle discoverability hint for launching directly from the card.
    launch_hint = translate(
        "Config",
        "Double-click this card to launch directly with its saved settings; use Save & Run to apply overrides.",
    )
    parts.append(
        f'<p style="margin: 6px 0px 0px 0px; line-height: 120%; color: {subtle};">'
        f"{html.escape(launch_hint)}</p>"
    )

    return "".join(parts)


def compute_metadata_label_column_width(font=None):
    """Measure the aligned prefix column width from the translated ``MSA:`` and ``Embed:`` labels."""
    if font is None:
        app = QApplication.instance()
        font = app.font() if app is not None else QFont()
    label_font = QFont(font)
    label_font.setWeight(QFont.Weight.DemiBold)
    fm = QFontMetrics(label_font)
    msa_lbl = translate("Config", "MSA:")
    embed_lbl = translate("Config", "Embed:")
    return max(fm.horizontalAdvance(msa_lbl), fm.horizontalAdvance(embed_lbl))


def compute_uniform_card_height(font=None):
    """Compute one identical fixed pixel height shared by EVERY layout cache card."""
    if font is None:
        app = QApplication.instance()
        font = app.font() if app is not None else QFont()
    fm_body = QFontMetrics(font)

    title_font = QFont(font)
    title_font.setPixelSize(CARD_TITLE_PIXEL_SIZE)
    title_font.setWeight(QFont.Weight.DemiBold)
    fm_title = QFontMetrics(title_font)

    badge_font = QFont(font)
    badge_font.setPixelSize(BADGE_PIXEL_SIZE)
    fm_badge = QFontMetrics(badge_font)

    badge_row_h = max(BADGE_HEIGHT, fm_badge.height() + 5)
    header_h = max(fm_title.height(), badge_row_h, 20)
    detail_row_h = max(fm_body.height(), META_STATUS_ICON_SIZE + 2, 16)
    saved_body_h = (
        header_h
        + CARD_HEADER_TO_DETAIL_GAP
        + 2 * detail_row_h
        + CARD_DETAIL_ROW_GAP
    )
    subtitle_h = max(fm_body.height(), 16)
    inline_input_h = max(fm_body.height() + 8, 25)
    new_body_h = (
        header_h
        + CARD_NEW_HEADER_TO_BODY_GAP
        + subtitle_h
        + CARD_NEW_BODY_TO_INPUT_GAP
        + inline_input_h
    )
    content_h = max(THUMBNAIL_HEIGHT, saved_body_h, new_body_h)
    return int(content_h + 2 * CARD_PAD_Y + CARD_FRAME_BORDER_V)


def _elide_text_right(fm, text, max_width, ellipsis=ELLIPSIS_TEXT):
    """Truncate ``text`` at the right edge with ``ellipsis`` so it fits in ``max_width``."""
    text = str(text or "")
    if max_width <= 0 or not text:
        return ""
    if fm.horizontalAdvance(text) <= max_width:
        return text
    ell_w = fm.horizontalAdvance(ellipsis)
    if ell_w > max_width:
        dots = ""
        for ch in ellipsis:
            if fm.horizontalAdvance(dots + ch) <= max_width:
                dots += ch
            else:
                break
        return dots
    budget = max_width - ell_w
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fm.horizontalAdvance(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    prefix = text[:lo].rstrip(" \u00b7")
    return prefix + ellipsis


class _ThumbnailBox(QWidget):
    """Left-hand preview slot (92 x 72 px): borderless transparent for saved caches, dashed '+' for New Layout."""

    def __init__(self, *, is_new_layout=False, parent=None):
        super().__init__(parent)
        self._is_new_layout = is_new_layout
        self._selected = False
        self._pixmap = None
        self._state = "new" if is_new_layout else "loading"
        self.setFixedSize(THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_selected(self, selected):
        if self._selected != bool(selected):
            self._selected = bool(selected)
            self.update()

    def set_pixmap(self, pixmap):
        self._pixmap = pixmap
        self._state = "ready" if (pixmap is not None and not pixmap.isNull()) else "empty"
        self.update()

    def has_pixmap(self):
        return self._pixmap is not None and not self._pixmap.isNull()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        if self._is_new_layout:
            rect = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
            path = QPainterPath()
            path.addRoundedRect(rect, 6.0, 6.0)
            if self._selected:
                if high_contrast():
                    border_hex = TOKENS["accent"]
                elif is_dark():
                    border_hex = _blend_hex(TOKENS["separator"], TOKENS["accent"], 0.25)
                else:
                    border_hex = TOKENS["separator"]
            else:
                border_hex = TOKENS["field_border"]
            pen = QPen(QColor(border_hex), 1.0, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawPath(path)
            icon_color = TOKENS["accent"] if self._selected else TOKENS["text_muted"]
            icon = studio_icon("plus", icon_color)
            icon_size = 20
            cx = int((self.width() - icon_size) // 2)
            cy = int((self.height() - icon_size) // 2)
            icon.paint(painter, cx, cy, icon_size, icon_size)
            painter.end()
            return

        # Saved layout cache cards: borderless transparent network directly on the card surface.
        if self._pixmap is not None and not self._pixmap.isNull():
            painter.drawPixmap(self.rect(), self._pixmap)
        else:
            icon_name = "loader-circle" if self._state == "loading" else "layout-grid"
            icon = studio_icon(icon_name, TOKENS["text_subtle"])
            icon_size = 20
            cx = int((self.width() - icon_size) // 2)
            cy = int((self.height() - icon_size) // 2)
            icon.paint(painter, cx, cy, icon_size, icon_size)
        painter.end()


class ElidedLabel(QLabel):
    """Single-line label that elides long names cleanly without widening its row."""

    def __init__(self, text="", parent=None, *, elide_mode=Qt.TextElideMode.ElideMiddle):
        super().__init__(text, parent)
        self._elide_mode = elide_mode
        self._text_color = None
        self._pixel_size = None
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def set_text_color(self, hex_color, *, bold=False, pixel_size=None):
        self._text_color = str(hex_color or "") or None
        if pixel_size is not None:
            self._pixel_size = int(pixel_size)
        weight = " font-weight: 600;" if bold else " font-weight: 400;"
        color_rule = f" color: {self._text_color};" if self._text_color else ""
        size_rule = f" font-size: {self._pixel_size}px;" if self._pixel_size else ""
        self.setStyleSheet(
            f"QLabel {{{color_rule}{weight}{size_rule} background: transparent; }}"
        )
        font = self.font()
        if self._pixel_size:
            font.setPixelSize(self._pixel_size)
        font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        self.setFont(font)
        self.updateGeometry()
        self.update()

    def elided_text(self, width=None):
        avail_w = max(0, self.contentsRect().width() if width is None else int(width))
        fm = self.fontMetrics()
        if self._elide_mode == Qt.TextElideMode.ElideRight:
            return _elide_text_right(fm, self.text(), avail_w)
        return fm.elidedText(self.text(), self._elide_mode, avail_w)

    def is_elided(self, width=None):
        avail_w = max(0, self.contentsRect().width() if width is None else int(width))
        return self.fontMetrics().horizontalAdvance(self.text()) > avail_w

    def sizeHint(self):
        fm = self.fontMetrics()
        return QSize(min(max(fm.horizontalAdvance(self.text()), 40), 140), max(fm.height(), 16))

    def minimumSizeHint(self):
        return QSize(0, max(self.fontMetrics().height(), 16))

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setFont(self.font())
        rect = self.contentsRect()
        elided = self.elided_text(rect.width())
        if self._text_color:
            color = QColor(self._text_color)
        else:
            color = self.palette().color(self.foregroundRole())
        painter.setPen(color)
        painter.drawText(
            rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            elided,
        )
        painter.end()


_ElidedLabel = ElidedLabel


class _ElidedRichLine(QWidget):
    """Single-line multi-run rich text widget that paints styled segments with ``...`` elision."""

    def __init__(self, segments=(), parent=None):
        super().__init__(parent)
        self._segments = []
        self._status_tail = []
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.set_segments(segments)
        self._sync_height()

    @staticmethod
    def _resolve_color(color_spec):
        if not color_spec:
            return QColor(TOKENS["text"])
        spec = str(color_spec)
        if spec.startswith("status:"):
            return QColor(status_color(spec.split(":", 1)[1]))
        if spec in TOKENS:
            return QColor(TOKENS[spec])
        color = QColor(spec)
        return color if color.isValid() else QColor(TOKENS["text"])

    def _font_for(self, bold):
        font = QFont(self.font())
        font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        return font

    def _sync_height(self):
        h = max(QFontMetrics(self.font()).height(), 16)
        if self.minimumHeight() != h or self.maximumHeight() != h:
            self.setFixedHeight(h)

    @staticmethod
    def _normalize_segments(segments):
        normalized = []
        for seg in segments or ():
            if len(seg) == 3:
                txt, color_spec, bold = seg
                txt_str = str(txt)
                if txt_str:
                    normalized.append(("text", txt_str, color_spec, bool(bold)))
            elif len(seg) == 4 and seg[0] == "text":
                txt_str = str(seg[1])
                if txt_str:
                    normalized.append(("text", txt_str, seg[2], bool(seg[3])))
            elif len(seg) == 4 and seg[0] == "icon":
                normalized.append(("icon", str(seg[1]), seg[2], int(seg[3])))
        return normalized

    def set_segments(self, segments, *, status_tail=()):
        self._segments = self._normalize_segments(segments)
        self._status_tail = self._normalize_segments(status_tail)
        self.update()

    def full_plain_text(self):
        return "".join(seg[1] for seg in self._segments if seg[0] == "text")

    @staticmethod
    def _measure_segments(segments, fm_normal, fm_bold):
        measured = []
        total_w = 0
        for seg in segments:
            if seg[0] == "text":
                _, txt, color_spec, bold = seg
                fm = fm_bold if bold else fm_normal
                w = fm.horizontalAdvance(txt)
                measured.append(("text", w, txt, color_spec, bold, fm))
                total_w += w
            else:
                _, icon_name, color_spec, icon_size = seg
                measured.append(("icon", icon_size, icon_name, color_spec, False, None))
                total_w += icon_size
        return measured, total_w

    @staticmethod
    def _truncate_measured(measured, max_width, fm_normal, fm_bold):
        ell_w = fm_normal.horizontalAdvance(ELLIPSIS_TEXT)
        if max_width < ell_w:
            dots = ""
            for ch in ELLIPSIS_TEXT:
                if fm_normal.horizontalAdvance(dots + ch) <= max_width:
                    dots += ch
                else:
                    break
            if dots:
                return [
                    ("text", 0, fm_normal.horizontalAdvance(dots), dots, "text_subtle", False)
                ], fm_normal.horizontalAdvance(dots)
            return [], 0

        budget = max_width - ell_w
        ops = []
        x = 0
        ell_color = "text_subtle"
        ell_bold = False
        for entry in measured:
            kind, w = entry[0], entry[1]
            if x + w <= budget:
                if kind == "text":
                    _, _, txt, color_spec, bold, _ = entry
                    ops.append(("text", x, w, txt, color_spec, bold))
                    if txt.strip():
                        ell_color = color_spec
                        ell_bold = bold
                else:
                    _, size, icon_name, color_spec, _, _ = entry
                    ops.append(("icon", x, size, icon_name, color_spec))
                x += w
                continue

            rem = budget - x
            if kind == "text" and rem > 0:
                _, _, txt, color_spec, bold, fm = entry
                lo, hi = 0, len(txt)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if fm.horizontalAdvance(txt[:mid]) <= rem:
                        lo = mid
                    else:
                        hi = mid - 1
                trimmed = txt[:lo].rstrip(" \u00b7")
                if trimmed:
                    tw = fm.horizontalAdvance(trimmed)
                    ops.append(("text", x, tw, trimmed, color_spec, bold))
                    x += tw
                    ell_color = color_spec
                    ell_bold = bold
            break

        # Strip dangling whitespace or middle-dot separators immediately before "..."
        while ops and ops[-1][0] == "text":
            _, ox, _ow, otxt, ocol, obold = ops[-1]
            stripped = otxt.rstrip(" \u00b7")
            if not stripped:
                ops.pop()
                x = ox
            elif len(stripped) < len(otxt):
                fm_last = fm_bold if obold else fm_normal
                sw = fm_last.horizontalAdvance(stripped)
                ops[-1] = ("text", ox, sw, stripped, ocol, obold)
                x = ox + sw
                break
            else:
                break

        ell_fm = fm_bold if ell_bold else fm_normal
        final_ell_w = ell_fm.horizontalAdvance(ELLIPSIS_TEXT)
        if x + final_ell_w > max_width:
            ell_bold = False
            final_ell_w = ell_w
        ops.append(("text", x, final_ell_w, ELLIPSIS_TEXT, ell_color, ell_bold))
        return ops, x + final_ell_w

    def _layout_runs(self, max_width):
        if max_width <= 0 or not self._segments:
            return [], bool(self._segments)

        normal_font = self._font_for(False)
        bold_font = self._font_for(True)
        fm_normal = QFontMetrics(normal_font)
        fm_bold = QFontMetrics(bold_font)

        measured, total_w = self._measure_segments(self._segments, fm_normal, fm_bold)
        if total_w <= max_width:
            ops = []
            x = 0
            for entry in measured:
                if entry[0] == "text":
                    _, w, txt, color_spec, bold, _ = entry
                    ops.append(("text", x, w, txt, color_spec, bold))
                else:
                    _, size, icon_name, color_spec, _, _ = entry
                    ops.append(("icon", x, size, icon_name, color_spec))
                x += entry[1]
            return ops, False

        # When a compact file status tail (green check / amber warning+missing) would be
        # clipped off because the filename itself overflows, keep the status badge right
        # after "..." as long as enough room remains for a readable prefix.
        if self._status_tail:
            tail_idx = None
            tail_len = len(self._status_tail)
            for idx in range(len(self._segments) - tail_len + 1):
                if self._segments[idx : idx + tail_len] == self._status_tail:
                    tail_idx = idx
                    break
            if tail_idx is not None:
                prefix_measured = measured[:tail_idx]
                tail_measured = measured[tail_idx : tail_idx + tail_len]
                prefix_w = sum(e[1] for e in prefix_measured)
                tail_w = sum(e[1] for e in tail_measured)
                if prefix_w + tail_w > max_width and (max_width - tail_w) >= 72:
                    ops, end_x = self._truncate_measured(
                        prefix_measured, max_width - tail_w, fm_normal, fm_bold
                    )
                    x = end_x
                    for entry in tail_measured:
                        if entry[0] == "text":
                            _, w, txt, color_spec, bold, _ = entry
                            ops.append(("text", x, w, txt, color_spec, bold))
                        else:
                            _, size, icon_name, color_spec, _, _ = entry
                            ops.append(("icon", x, size, icon_name, color_spec))
                        x += entry[1]
                    return ops, True

        ops, _ = self._truncate_measured(measured, max_width, fm_normal, fm_bold)
        return ops, True

    def rendered_text(self, width=None):
        avail_w = max(0, self.contentsRect().width() if width is None else int(width))
        ops, _ = self._layout_runs(avail_w)
        return "".join(op[3] for op in ops if op[0] == "text")

    def is_elided(self, width=None):
        avail_w = max(0, self.contentsRect().width() if width is None else int(width))
        _, elided = self._layout_runs(avail_w)
        return bool(elided)

    def sizeHint(self):
        return QSize(60, max(QFontMetrics(self.font()).height(), 16))

    def minimumSizeHint(self):
        return QSize(0, max(QFontMetrics(self.font()).height(), 16))

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._sync_height()
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.contentsRect()
        if rect.width() <= 0 or rect.height() <= 0 or not self._segments:
            painter.end()
            return
        ops, _ = self._layout_runs(rect.width())
        normal_font = self._font_for(False)
        bold_font = self._font_for(True)
        fm_base = QFontMetrics(normal_font)
        baseline_y = rect.y() + (rect.height() + fm_base.ascent() - fm_base.descent()) // 2
        for op in ops:
            if op[0] == "text":
                _, ox, _ow, txt, color_spec, bold = op
                painter.setFont(bold_font if bold else normal_font)
                painter.setPen(self._resolve_color(color_spec))
                painter.drawText(rect.x() + ox, baseline_y, txt)
            else:
                _, ox, size, icon_name, color_spec = op
                icon = studio_icon(icon_name, self._resolve_color(color_spec).name())
                iy = rect.y() + (rect.height() - size) // 2
                icon.paint(painter, rect.x() + ox, iy, size, size)
        painter.end()


class _CacheMetadataRow(QWidget):
    """Single-line aligned metadata row: ``[leading status icon] Label:  elided_filename``."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._label_text = ""
        self._value_text = ""
        self._status = "none"
        self._label_column_width = 0
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._sync_height()

    def _font_for(self, bold):
        font = QFont(self.font())
        font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        return font

    def _sync_height(self):
        h = max(QFontMetrics(self.font()).height(), META_STATUS_ICON_SIZE + 2, 16)
        if self.minimumHeight() != h or self.maximumHeight() != h:
            self.setFixedHeight(h)

    @property
    def status(self):
        return self._status

    @property
    def label_text(self):
        return self._label_text

    @property
    def value_text(self):
        return self._value_text

    @property
    def icon_name(self):
        if self._status == "exists":
            return "check"
        if self._status == "missing":
            return "triangle-alert"
        return None

    @property
    def icon_color(self):
        if self._status == "exists":
            return TOKENS["success"]
        if self._status == "missing":
            return TOKENS["warning"]
        return None

    @property
    def label_color(self):
        return TOKENS["text_soft"] if high_contrast() else TOKENS["text_muted"]

    @property
    def value_color(self):
        if self._status == "none":
            return TOKENS["text_muted"] if high_contrast() else TOKENS["text_subtle"]
        return TOKENS["text"]

    def set_row(self, *, label="", value="", status="none", tooltip=""):
        self._label_text = str(label or "")
        self._value_text = str(value or "")
        self._status = str(status or "none")
        tip_text = str(tooltip or "")
        self.setToolTip(tip_text)
        self.setAccessibleName(tip_text or self.full_plain_text())
        self.update()

    def set_label_column_width(self, width):
        w = max(0, int(width))
        if self._label_column_width != w:
            self._label_column_width = w
            self.update()

    def _effective_label_width(self):
        if self._label_column_width > 0:
            return self._label_column_width
        fm_bold = QFontMetrics(self._font_for(True))
        return fm_bold.horizontalAdvance(self._label_text)

    def _column_rects(self, total_width=None, total_height=None):
        rect = self.contentsRect()
        x0 = rect.x() if total_width is None else 0
        y0 = rect.y() if total_height is None else 0
        w = rect.width() if total_width is None else max(0, int(total_width))
        h = rect.height() if total_height is None else max(0, int(total_height))

        icon_slot = QRect(x0, y0, min(META_STATUS_SLOT_WIDTH, w), h)
        label_x = x0 + META_STATUS_SLOT_WIDTH + META_ICON_TO_LABEL_GAP
        label_w = self._effective_label_width()
        label_rect = QRect(label_x, y0, max(0, min(label_w, x0 + w - label_x)), h)
        value_x = label_x + label_w + META_LABEL_TO_VALUE_GAP
        value_w = max(0, (x0 + w) - value_x)
        value_rect = QRect(value_x, y0, value_w, h)
        return icon_slot, label_rect, value_rect

    def icon_slot_rect(self):
        return self._column_rects()[0]

    def label_rect(self):
        return self._column_rects()[1]

    def value_rect(self):
        return self._column_rects()[2]

    def elided_value_text(self, width=None):
        _, _, value_rect = self._column_rects(total_width=width)
        fm = QFontMetrics(self._font_for(False))
        return _elide_text_right(fm, self._value_text, value_rect.width())

    def is_elided(self, width=None):
        _, _, value_rect = self._column_rects(total_width=width)
        fm = QFontMetrics(self._font_for(False))
        return fm.horizontalAdvance(self._value_text) > value_rect.width()

    def full_plain_text(self):
        if self._label_text and self._value_text:
            return f"{self._label_text} {self._value_text}"
        return self._label_text or self._value_text

    def rendered_text(self, width=None):
        elided = self.elided_value_text(width)
        if self._label_text and elided:
            return f"{self._label_text} {elided}"
        return self._label_text or elided

    def sizeHint(self):
        return QSize(
            60,
            max(QFontMetrics(self.font()).height(), META_STATUS_ICON_SIZE + 2, 16),
        )

    def minimumSizeHint(self):
        return QSize(
            0,
            max(QFontMetrics(self.font()).height(), META_STATUS_ICON_SIZE + 2, 16),
        )

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._sync_height()
            self.update()

    def paintEvent(self, _event):
        rect = self.contentsRect()
        if rect.width() <= 0 or rect.height() <= 0:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        icon_slot, label_rect, value_rect = self._column_rects()
        normal_font = self._font_for(False)
        bold_font = self._font_for(True)
        fm_normal = QFontMetrics(normal_font)
        baseline_y = (
            rect.y() + (rect.height() + fm_normal.ascent() - fm_normal.descent()) // 2
        )

        # 1. Fixed-width leading status icon slot (empty aligned spacer when unconfigured).
        icon_name = self.icon_name
        icon_hex = self.icon_color
        if icon_name and icon_hex and icon_slot.width() >= META_STATUS_ICON_SIZE:
            icon = studio_icon(icon_name, icon_hex)
            ix = icon_slot.x() + (icon_slot.width() - META_STATUS_ICON_SIZE) // 2
            iy = icon_slot.y() + (icon_slot.height() - META_STATUS_ICON_SIZE) // 2
            icon.paint(painter, ix, iy, META_STATUS_ICON_SIZE, META_STATUS_ICON_SIZE)

        # 2. Fixed-width aligned label prefix ("MSA:" / "Embed:").
        if self._label_text and label_rect.width() > 0:
            fm_bold = QFontMetrics(bold_font)
            label_draw = _elide_text_right(fm_bold, self._label_text, label_rect.width())
            if label_draw:
                painter.setFont(bold_font)
                painter.setPen(QColor(self.label_color))
                painter.drawText(label_rect.x(), baseline_y, label_draw)

        # 3. Single-line right-elided filename (or "(none)") flush to the right padding.
        if self._value_text and value_rect.width() > 0:
            elided = _elide_text_right(fm_normal, self._value_text, value_rect.width())
            if elided:
                painter.setFont(normal_font)
                painter.setPen(QColor(self.value_color))
                painter.drawText(value_rect.x(), baseline_y, elided)

        painter.end()


class _BadgeRowWidget(QWidget):
    """Right-justified Row 0 strip of crisp compact pill badges (neutral + theme-accent)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._badges = []  # list of (label, role)
        self._selected = False
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._sync_height()

    def _badge_font(self, bold=False):
        font = QFont(self.font())
        font.setPixelSize(BADGE_PIXEL_SIZE)
        font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        return font

    def _badge_height(self):
        fm = QFontMetrics(self._badge_font(False))
        return max(BADGE_HEIGHT, fm.height() + 5)

    def _pill_width(self, label, role):
        font = self._badge_font(bold=(role == "accent"))
        fm = QFontMetrics(font)
        return max(BADGE_MIN_WIDTH, fm.horizontalAdvance(label) + 2 * BADGE_PAD_X)

    def natural_width(self):
        if not self._badges:
            return 0
        widths = [self._pill_width(label, role) for label, role in self._badges]
        return sum(widths) + BADGE_GAP * (len(widths) - 1)

    def _sync_height(self):
        h = self._badge_height()
        if self.minimumHeight() != h or self.maximumHeight() != h:
            self.setFixedHeight(h)

    def set_badges(self, badges):
        self._badges = [(str(label), str(role)) for label, role in (badges or ()) if str(label)]
        self.updateGeometry()
        self.update()

    def set_selected(self, selected):
        if self._selected != bool(selected):
            self._selected = bool(selected)
            self.update()

    def badge_specs(self):
        """Return ``[{"text": str, "role": "neutral"|"accent", "bg": hex, "border": hex, "fg": hex}, ...]``."""
        result = []
        for label, role in self._badges:
            bg, border, fg = self._pill_colors(role)
            result.append(
                {"text": label, "role": role, "bg": bg, "border": border, "fg": fg}
            )
        return result

    def _pill_colors(self, role):
        if role == "accent":
            bg = TOKENS["accent_soft"]
            border = TOKENS["accent"] if high_contrast() else TOKENS["separator"]
            fg = TOKENS["accent"]
        else:
            bg = (
                TOKENS["surface"]
                if (self._selected and not is_dark())
                else TOKENS["surface_muted"]
            )
            border = (
                TOKENS["field_border"]
                if (is_dark() or high_contrast())
                else TOKENS["border"]
            )
            fg = TOKENS["text"] if high_contrast() else TOKENS["text_soft"]
        return bg, border, fg

    def sizeHint(self):
        return QSize(self.natural_width(), self._badge_height())

    def minimumSizeHint(self):
        return QSize(0, self._badge_height())

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._sync_height()
            self.updateGeometry()
            self.update()

    def paintEvent(self, _event):
        if not self._badges:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.contentsRect()
        avail_w = rect.width()
        if avail_w <= 0 or rect.height() <= 0:
            painter.end()
            return

        total_w = self.natural_width()
        x = rect.x() + max(0, avail_w - total_w)
        right_limit = rect.x() + avail_w
        pill_h = rect.height()
        for label, role in self._badges:
            is_accent = role == "accent"
            font = self._badge_font(bold=is_accent)
            fm = QFontMetrics(font)
            pill_w = self._pill_width(label, role)
            rem = right_limit - x
            if rem < 18:
                break
            draw_text = label
            if pill_w > rem:
                pill_w = rem
                draw_text = _elide_text_right(fm, label, max(0, pill_w - 2 * BADGE_PAD_X))
                if not draw_text:
                    break

            bg_hex, border_hex, fg_hex = self._pill_colors(role)
            pill_rect = QRectF(x + 0.5, rect.y() + 0.5, pill_w - 1.0, pill_h - 1.0)
            path = QPainterPath()
            path.addRoundedRect(pill_rect, BADGE_RADIUS, BADGE_RADIUS)
            painter.fillPath(path, QColor(bg_hex))
            painter.setPen(QPen(QColor(border_hex), 1.0))
            painter.drawPath(path)

            painter.setFont(font)
            painter.setPen(QColor(fg_hex))
            painter.drawText(
                QRect(x, rect.y(), pill_w, pill_h),
                int(Qt.AlignmentFlag.AlignCenter),
                draw_text,
            )
            x += pill_w + BADGE_GAP
        painter.end()


class CacheLayoutCard(QFrame):
    """One clickable uniform-height card inside ``CacheCardListWidget``."""

    clicked = Signal(int)
    doubleClicked = Signal(int)

    def __init__(
        self,
        index,
        text,
        data,
        *,
        info=None,
        cache_entry_meta=None,
        is_new_layout=False,
        parent=None,
    ):
        super().__init__(parent)
        self.index = index
        self.display_text = str(text)
        self.data = data
        self.info = info
        self.cache_entry_meta = cache_entry_meta
        self.is_new_layout = bool(is_new_layout)
        self._selected = False
        self._hovered = False
        self._attached_input = None
        self._last_inline_placeholder = ""
        self._details_html = ""

        self.setObjectName("cacheLayoutCard")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(CARD_PAD_X_LEFT, CARD_PAD_Y, CARD_PAD_X_RIGHT, CARD_PAD_Y)
        outer.setSpacing(12)

        self.thumbnail_box = _ThumbnailBox(is_new_layout=self.is_new_layout, parent=self)
        outer.addWidget(self.thumbnail_box, 0, Qt.AlignmentFlag.AlignVCenter)

        body = QVBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        outer.addLayout(body, 1)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(CARD_HEADER_GAP)
        body.addLayout(header)

        title_text = (
            self.display_text
            if self.is_new_layout
            else _card_display_name(
                (info.get("filename") if isinstance(info, dict) else None)
                or self.display_text
            )
        )
        self.title_label = _ElidedLabel(
            title_text, self, elide_mode=Qt.TextElideMode.ElideRight
        )
        self.title_label.setObjectName("cacheCardTitle")
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        header.addWidget(self.title_label, 1)

        self._new_input_host = None
        self.badge_row = None
        self.subtitle_line = None
        self.fallback_line = None
        self.msa_line = None
        self.embed_line = None
        self.detail_lines = []

        if self.is_new_layout:
            body.addSpacing(CARD_NEW_HEADER_TO_BODY_GAP)
            self.subtitle_line = _ElidedRichLine(parent=self)
            self.subtitle_line.setObjectName("cacheCardSubtitle")
            body.addWidget(self.subtitle_line)
            self.detail_lines = [self.subtitle_line]
            body.addSpacing(CARD_NEW_BODY_TO_INPUT_GAP)
            body.addStretch(1)

            self._new_input_host = QHBoxLayout()
            self._new_input_host.setContentsMargins(0, 0, 0, 0)
            self._new_input_host.setSpacing(6)
            self._new_input_host.addStretch(1)
            body.addLayout(self._new_input_host)
        else:
            self.badge_row = _BadgeRowWidget(self)
            self.badge_row.setObjectName("cacheCardBadges")
            header.addWidget(
                self.badge_row,
                0,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            )

            body.addSpacing(CARD_HEADER_TO_DETAIL_GAP)
            self.fallback_line = _ElidedRichLine(parent=self)
            self.fallback_line.setObjectName("cacheCardFallback")
            self.fallback_line.setVisible(False)
            body.addWidget(self.fallback_line)

            self.msa_line = _CacheMetadataRow(parent=self)
            self.msa_line.setObjectName("cacheCardMsaLine")
            body.addWidget(self.msa_line)

            body.addSpacing(CARD_DETAIL_ROW_GAP)
            self.embed_line = _CacheMetadataRow(parent=self)
            self.embed_line.setObjectName("cacheCardEmbedLine")
            body.addWidget(self.embed_line)
            self.detail_lines = [self.msa_line, self.embed_line]
            body.addStretch(1)

        self._sync_uniform_height()
        self.refresh_content()
        self.refresh_theme()

    def uniform_card_height(self):
        return compute_uniform_card_height(self.font())

    def _sync_new_input_bottom_margin(self):
        if not self.is_new_layout or self._new_input_host is None:
            return
        inner_h = max(0, self.uniform_card_height() - 2 * CARD_PAD_Y - CARD_FRAME_BORDER_V)
        extra_h = max(0, inner_h - THUMBNAIL_HEIGHT)
        if extra_h <= 0:
            bottom_margin = 0
        else:
            # _ThumbnailBox is vertically centered inside inner_h; match its bottom inset
            # while guaranteeing enough room for the title, header gap, and inline input.
            thumb_bottom_inset = extra_h - (extra_h // 2)
            header_h = max(self.title_label.sizeHint().height(), 20)
            subtitle_h = (
                self.subtitle_line.height()
                if self.subtitle_line is not None and self.subtitle_line.height() > 0
                else max(QFontMetrics(self.font()).height(), 16)
            )
            if self._attached_input is not None:
                input_h = max(self._attached_input.sizeHint().height(), 24)
            else:
                input_h = max(QFontMetrics(self.font()).height() + 8, 25)
            max_margin = max(
                0,
                inner_h
                - header_h
                - CARD_NEW_HEADER_TO_BODY_GAP
                - subtitle_h
                - CARD_NEW_BODY_TO_INPUT_GAP
                - input_h,
            )
            bottom_margin = min(thumb_bottom_inset, max_margin)
        if self._new_input_host.contentsMargins().bottom() != bottom_margin:
            self._new_input_host.setContentsMargins(0, 0, 0, bottom_margin)

    def _sync_uniform_height(self):
        h = self.uniform_card_height()
        if self.minimumHeight() != h or self.maximumHeight() != h:
            self.setFixedHeight(h)
        self._sync_new_input_bottom_margin()

    def sizeHint(self):
        return QSize(THUMBNAIL_WIDTH + 160, self.uniform_card_height())

    def minimumSizeHint(self):
        return QSize(THUMBNAIL_WIDTH + 60, self.uniform_card_height())

    def attach_new_cache_input(self, line_edit):
        """Place the persistent new-cache filename QLineEdit inside the New Layout card."""
        if not self.is_new_layout or self._new_input_host is None or line_edit is None:
            return
        if self._attached_input is not None and self._attached_input is not line_edit:
            self._disconnect_inline_input(self._attached_input)
            self._new_input_host.removeWidget(self._attached_input)
        is_new_attachment = self._attached_input is not line_edit
        self._attached_input = line_edit
        line_edit.setObjectName("newCacheInlineInput")
        line_edit.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if line_edit.parentWidget() is not self:
            line_edit.setParent(self)
        if self._new_input_host.indexOf(line_edit) < 0:
            self._new_input_host.insertWidget(
                0,
                line_edit,
                0,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
            )
        if is_new_attachment:
            line_edit.textChanged.connect(self._on_inline_input_text_changed)
            line_edit.installEventFilter(self)
        self._style_inline_input()
        self._sync_new_layout_visibility()
        self._sync_new_input_bottom_margin()
        self.sync_new_cache_input_width()

    def _disconnect_inline_input(self, line_edit):
        try:
            line_edit.textChanged.disconnect(self._on_inline_input_text_changed)
        except (RuntimeError, TypeError):
            pass
        try:
            line_edit.removeEventFilter(self)
        except RuntimeError:
            pass

    def _on_inline_input_text_changed(self, _text):
        self.sync_new_cache_input_width()

    def _available_inline_input_width(self, *, available_card_width=None):
        layout = self.layout()
        if layout is not None:
            left_m, _, right_m, _ = layout.getContentsMargins()
            spacing = layout.spacing()
        else:
            left_m, right_m, spacing = CARD_PAD_X_LEFT, CARD_PAD_X_RIGHT, 12
        frame_w = max(0, self.width() - self.contentsRect().width())
        if frame_w == 0:
            frame_w = 2
        chrome = left_m + right_m + THUMBNAIL_WIDTH + spacing + frame_w

        if available_card_width is not None and int(available_card_width) > chrome + 40:
            return max(40, int(available_card_width) - chrome)

        card_w = self.width()
        if card_w <= chrome + 40:
            parent = self.parentWidget()
            if parent is not None and parent.width() > 0:
                p_layout = parent.layout()
                if isinstance(p_layout, _AdaptiveCacheCardsLayout):
                    card_w = p_layout.card_width_for_total_width(parent.width())
                else:
                    parent_w = parent.width()
                    if p_layout is not None:
                        pl, _, pr, _ = p_layout.getContentsMargins()
                        parent_w -= pl + pr
                    if parent_w > card_w:
                        card_w = parent_w
        if card_w <= chrome + 40:
            return None
        return max(40, int(card_w) - chrome)

    def sync_new_cache_input_width(self, *, available_card_width=None):
        """Size the inline new-cache QLineEdit tightly to its text/placeholder, clamped to card body."""
        line_edit = self._attached_input
        if not self.is_new_layout or line_edit is None:
            return
        fm = line_edit.fontMetrics()
        placeholder = line_edit.placeholderText() or "version_00.h5"
        sample = line_edit.text() or placeholder
        floor_w = max(
            fm.horizontalAdvance(placeholder) + INLINE_INPUT_EXTRA_WIDTH,
            INLINE_INPUT_MIN_WIDTH,
        )
        desired_w = max(
            fm.horizontalAdvance(sample) + INLINE_INPUT_EXTRA_WIDTH,
            floor_w,
        )
        max_avail = self._available_inline_input_width(
            available_card_width=available_card_width
        )
        clamped_w = min(desired_w, max_avail) if max_avail is not None else desired_w
        clamped_w = max(40, int(clamped_w))
        self._last_inline_placeholder = line_edit.placeholderText()
        if line_edit.minimumWidth() != clamped_w or line_edit.maximumWidth() != clamped_w:
            line_edit.setFixedWidth(clamped_w)

    def _style_inline_input(self):
        if self._attached_input is None:
            return
        radius = TOKENS["radius"]
        self._attached_input.setStyleSheet(
            f"QLineEdit#newCacheInlineInput {{ "
            f"background: {TOKENS['field']}; color: {TOKENS['text']}; "
            f"border: 1px solid {TOKENS['field_border']}; border-radius: {radius}px; "
            f"padding: 2px 8px; min-height: 18px; "
            f"selection-background-color: {TOKENS['accent_soft']}; "
            f"selection-color: {TOKENS['text']}; }} "
            f"QLineEdit#newCacheInlineInput:hover, "
            f"QLineEdit#newCacheInlineInput:focus {{ "
            f"background: {TOKENS['field']}; color: {TOKENS['text']}; "
            f"border: 1px solid {TOKENS['field_border_hover']}; border-radius: {radius}px; "
            f"padding: 2px 8px; }} "
            f"QLineEdit#newCacheInlineInput:disabled {{ "
            f"background: {TOKENS['field_disabled']}; color: {TOKENS['text_disabled']}; "
            f"border: 1px solid {TOKENS['border']}; }}"
        )

    def detach_new_cache_input(self, fallback_parent):
        """Safely detach the persistent new-cache QLineEdit before destroying this card."""
        if self._attached_input is None:
            return
        line_edit = self._attached_input
        self._attached_input = None
        self._disconnect_inline_input(line_edit)
        if self._new_input_host is not None:
            self._new_input_host.removeWidget(line_edit)
        line_edit.setMinimumWidth(0)
        line_edit.setMaximumWidth(16777215)
        line_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        line_edit.hide()
        line_edit.setParent(fallback_parent)

    def eventFilter(self, watched, event):
        if watched is self._attached_input and self.is_new_layout:
            etype = event.type()
            if etype in (
                QEvent.Type.Show,
                QEvent.Type.FontChange,
                QEvent.Type.StyleChange,
                QEvent.Type.Polish,
            ):
                self.sync_new_cache_input_width()
            elif (
                etype == QEvent.Type.UpdateRequest
                and watched.placeholderText() != self._last_inline_placeholder
            ):
                self.sync_new_cache_input_width()
        return super().eventFilter(watched, event)

    def _sync_new_layout_visibility(self):
        if not self.is_new_layout or self.subtitle_line is None:
            return
        self.subtitle_line.setVisible(True)

    def set_selected(self, selected):
        selected = bool(selected)
        if self._selected != selected:
            self._selected = selected
            self.thumbnail_box.set_selected(selected)
            if self.badge_row is not None:
                self.badge_row.set_selected(selected)
            self._sync_new_layout_visibility()
            self.refresh_theme()
        if selected and self.is_new_layout:
            self.sync_new_cache_input_width()

    def is_selected(self):
        return self._selected

    def set_thumbnail_pixmap(self, pixmap):
        self.thumbnail_box.set_pixmap(pixmap)

    def details_html(self):
        return self._details_html

    def tip_html(self, *, cache_entry_meta=None, available_width=None, font=None):
        """Return full untruncated Tip Panel HTML for this card."""
        if self.is_new_layout:
            return self._details_html
        meta = self.cache_entry_meta if cache_entry_meta is None else cache_entry_meta
        return build_cache_card_tip_html(
            self.info,
            cache_entry_meta=meta,
            available_width=available_width,
            font=font,
        )

    def badge_specs(self):
        """Return pill badge metadata dicts for saved cache cards (empty for New Layout)."""
        if self.badge_row is None:
            return []
        return self.badge_row.badge_specs()

    def _sync_metadata_label_column_width(self):
        if self.msa_line is None and self.embed_line is None:
            return
        sample_font = (
            self.msa_line.font() if self.msa_line is not None else self.font()
        )
        label_w = compute_metadata_label_column_width(sample_font)
        if self.msa_line is not None:
            self.msa_line.set_label_column_width(label_w)
        if self.embed_line is not None:
            self.embed_line.set_label_column_width(label_w)

    def refresh_content(self):
        if self.is_new_layout:
            hint = translate(
                "Config",
                "Generate a new layout cache in this workspace.",
            )
            self._details_html = (
                f'<span style="color: {TOKENS["text_muted"]};">{html.escape(hint)}</span>'
            )
            if self.subtitle_line is not None:
                self.subtitle_line.set_segments([(hint, "text_muted", False)])
        else:
            self._details_html = build_cache_card_details_html(self.info)
            self.setToolTip(
                build_cache_card_tooltip(
                    self.info, fallback_title=self.display_text
                )
            )
            sc = self.info.get("session_config") if isinstance(self.info, dict) else None
            badges = build_cache_card_badges(sc, font=self.font()) if isinstance(sc, dict) else []
            fallback_runs, msa_spec, embed_spec = build_cache_card_metadata_rows(self.info)
            if self.badge_row is not None:
                self.badge_row.set_badges(badges)
                self.badge_row.setVisible(bool(badges))
            if self.fallback_line is not None:
                self.fallback_line.set_segments(fallback_runs)
                self.fallback_line.setVisible(bool(fallback_runs) and not badges)
            self._sync_metadata_label_column_width()
            if self.msa_line is not None:
                if msa_spec is not None:
                    self.msa_line.set_row(**msa_spec)
                    self.msa_line.setVisible(True)
                else:
                    self.msa_line.set_row()
                    self.msa_line.setVisible(False)
            if self.embed_line is not None:
                if embed_spec is not None:
                    self.embed_line.set_row(**embed_spec)
                    self.embed_line.setVisible(True)
                else:
                    self.embed_line.set_row()
                    self.embed_line.setVisible(False)

    def refresh_theme(self):
        radius = TOKENS["radius"]
        if self._selected:
            bg = _selected_card_bg_hex()
            border = TOKENS["accent"] if high_contrast() else TOKENS["separator"]
        else:
            bg = TOKENS["surface"]
            if self._hovered:
                border = TOKENS["field_border_hover"]
            else:
                border = TOKENS["field_border"] if high_contrast() else TOKENS["border"]
        self.setStyleSheet(
            f"QFrame#cacheLayoutCard {{ background: {bg}; "
            f"border: 1px solid {border}; border-radius: {radius}px; "
            f"padding: 0px; }}"
        )
        self.title_label.set_text_color(
            TOKENS["text"], bold=True, pixel_size=CARD_TITLE_PIXEL_SIZE
        )
        self._style_inline_input()
        self.sync_new_cache_input_width()
        self._sync_uniform_height()
        self._sync_metadata_label_column_width()
        self.refresh_content()
        self.thumbnail_box.update()
        if self.badge_row is not None:
            self.badge_row.set_selected(self._selected)
            self.badge_row.update()
        if self.fallback_line is not None:
            self.fallback_line.update()
        for line in self.detail_lines:
            line.update()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._sync_uniform_height()
            self._sync_metadata_label_column_width()

    def showEvent(self, event):
        super().showEvent(event)
        if self.is_new_layout:
            self.sync_new_cache_input_width()

    def resizeEvent(self, event):
        if self.is_new_layout:
            self.sync_new_cache_input_width(available_card_width=event.size().width())
        super().resizeEvent(event)

    def enterEvent(self, event):
        self._hovered = True
        if not self._selected:
            self.refresh_theme()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        if not self._selected:
            self.refresh_theme()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.clicked.emit(self.index)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.isEnabled()
            and not self.is_new_layout
        ):
            self.doubleClicked.emit(self.index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            if self.isEnabled():
                self.clicked.emit(self.index)
                event.accept()
                return
        super().keyPressEvent(event)


class _AdaptiveCacheCardsLayout(QLayout):
    """Uniform adaptive 2 -> 1 column grid layout for ALL cache cards (including ``New Layout``).

    Every card participates equally in the grid with identical height and exact
    equal column width ``(inner_w - CARD_COLUMN_SPACING) // 2`` whenever the
    available inner width is at least ``2 * MIN_TWO_COL_CARD_WIDTH +
    CARD_COLUMN_SPACING``; otherwise all cards stack in a single column.
    """

    def __init__(
        self,
        parent=None,
        *,
        owner=None,
        row_spacing=CARD_ROW_SPACING,
        column_spacing=CARD_COLUMN_SPACING,
        min_two_col_card_width=MIN_TWO_COL_CARD_WIDTH,
    ):
        super().__init__(parent)
        self._owner = owner
        self._items = []
        self.row_spacing = max(0, int(row_spacing))
        self.column_spacing = max(0, int(column_spacing))
        self.min_two_col_card_width = max(120, int(min_two_col_card_width))
        self._last_height = None
        self._active_columns = 1
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(self.row_spacing)
        if parent is not None:
            parent.installEventFilter(self)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def invalidate(self):
        self._last_height = None
        super().invalidate()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.LayoutRequest:
            watched.updateGeometry()
        return super().eventFilter(watched, event)

    def expandingDirections(self):
        return Qt.Orientation.Horizontal

    def hasHeightForWidth(self):
        return True

    def two_column_min_width(self):
        return 2 * self.min_two_col_card_width + self.column_spacing

    def active_columns(self):
        return self._active_columns

    def _active_items(self):
        return [
            item
            for item in self._items
            if item is not None and not item.isEmpty() and item.widget() is not None
        ]

    def columns_for_width(self, total_width, *, right_margin=None):
        """Return 2 when 2+ cards are present and inner width meets the two-column threshold, else 1."""
        if len(self._active_items()) <= 1:
            return 1
        left, _top, right, _bottom = self.getContentsMargins()
        if right_margin is not None:
            right = int(right_margin)
        inner_width = max(0, int(total_width) - left - right)
        if inner_width >= self.two_column_min_width():
            return 2
        return 1

    def card_width_for_total_width(self, total_width, *, right_margin=None):
        left, _top, right, _bottom = self.getContentsMargins()
        if right_margin is not None:
            right = int(right_margin)
        inner_w = max(1, int(total_width) - left - right)
        cols = self.columns_for_width(total_width, right_margin=right)
        return (inner_w - self.column_spacing) // 2 if cols == 2 else inner_w

    @staticmethod
    def _build_rows(active, cols):
        cols = max(1, int(cols))
        return [active[i : i + cols] for i in range(0, len(active), cols)]

    @staticmethod
    def _measure_card_height(card, _card_w=None):
        card.ensurePolished()
        if hasattr(card, "uniform_card_height"):
            return int(card.uniform_card_height())
        return compute_uniform_card_height(card.font())

    def _sync_owner_column_props(self, cols):
        self._active_columns = cols
        if self._owner is not None:
            self._owner.setProperty("cardColumns", cols)
            self._owner.setProperty("existingCardColumns", cols)

    def _arrange(self, rect, *, apply, right_margin_override=None):
        left, top, right, bottom = self.getContentsMargins()
        if right_margin_override is not None:
            right = int(right_margin_override)
        active = self._active_items()
        if not active:
            if apply:
                self._sync_owner_column_props(1)
            return top + bottom

        inner_w = max(1, int(rect.width()) - left - right)
        cols = self.columns_for_width(rect.width(), right_margin=right)
        if apply:
            self._sync_owner_column_props(cols)

        rows = self._build_rows(active, cols)
        col_w = (inner_w - self.column_spacing) // 2 if cols == 2 else inner_w
        col_xs = (rect.x() + left, rect.x() + left + col_w + self.column_spacing)
        row_h = max(self._measure_card_height(item.widget(), col_w) for item in active)

        y = rect.y() + top
        for row_idx, row_items in enumerate(rows):
            if row_idx > 0:
                y += self.row_spacing
            if apply:
                for col_i, item in enumerate(row_items):
                    item.widget().setGeometry(QRect(col_xs[col_i], y, col_w, row_h))
            y += row_h

        return (y - (rect.y() + top)) + top + bottom

    def heightForWidth(self, width):
        return self._arrange(QRect(0, 0, max(1, int(width)), 0), apply=False)

    def height_for_width_with_margins(self, width, *, right_margin=0):
        return self._arrange(
            QRect(0, 0, max(1, int(width)), 0),
            apply=False,
            right_margin_override=right_margin,
        )

    def minimumSize(self):
        left, top, right, bottom = self.getContentsMargins()
        active = self._active_items()
        if not active:
            return QSize(left + right, top + bottom)
        parent = self.parentWidget()
        probe_w = parent.width() if (parent is not None and parent.width() > 0) else 320
        return QSize(left + right + THUMBNAIL_WIDTH + 60, self.heightForWidth(probe_w))

    def sizeHint(self):
        left, top, right, bottom = self.getContentsMargins()
        active = self._active_items()
        if not active:
            return QSize(left + right, top + bottom)
        parent = self.parentWidget()
        probe_w = parent.width() if (parent is not None and parent.width() > 0) else 320
        return QSize(probe_w, self.heightForWidth(probe_w))

    def setGeometry(self, rect):
        super().setGeometry(rect)
        height = self._arrange(rect, apply=True)
        parent = self.parentWidget()
        if parent is not None and self._last_height != height:
            self._last_height = height
            QTimer.singleShot(
                0,
                parent,
                lambda p=parent: p.updateGeometry() if shiboken6.isValid(p) else None,
            )


class _CardsHostWidget(QWidget):
    """Cards container whose minimum height follows its actual width instead of narrow-wrap hints."""

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        if self.width() > 0 and self.hasHeightForWidth():
            return QSize(hint.width(), self.heightForWidth(self.width()))
        return hint


class _CacheCardScrollArea(QScrollArea):
    """Scroll area that forwards wheel events to parent scroll areas when not overflowing."""

    def wheelEvent(self, event):
        bar = self.verticalScrollBar()
        if bar is None or bar.maximum() <= 0:
            event.ignore()
            return
        super().wheelEvent(event)


class _DummyView:
    """Minimal compatibility shim for ``cb_cache_file.view().isVisible()``."""

    @staticmethod
    def isVisible():
        return False


class CacheCardListWidget(QFrame):
    """Scrollable Studio-themed cache card selector replacing the old cache dropdown + preview."""

    currentIndexChanged = Signal(int)
    activated = Signal(int)
    cardDoubleClicked = Signal(int)
    resizeBoundsChanged = Signal(bool)

    def __init__(self, new_cache_input, *, refresh_callback=None, parent=None):
        super().__init__(parent)
        self.setObjectName("cacheCardListFrame")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._new_cache_input = new_cache_input
        if self._new_cache_input is not None:
            self._new_cache_input.setParent(self)
            self._new_cache_input.hide()
        self.refresh_callback = refresh_callback
        self._items = []  # list of dict(text, data, info, card)
        self._current_index = -1
        self._status_text = ""
        self._status_kind = "subtle"
        self._showing_status = False
        self._view_shim = _DummyView()
        self._max_list_height = MAX_CARD_LIST_HEIGHT
        self._can_resize = False
        self._pending_resize_bounds_emit = False
        self._resize_bounds_listeners = []
        self._last_cards_layout_sig = None

        self._thumb_cache = OrderedDict()  # key -> QPixmap
        self._thumb_generation = 0
        self._thumb_workers = {}
        self._thumb_palette = (None, "#4488ff", "#09090b")
        self._card_created_callback = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._status_label = QLabel(self)
        self._status_label.setObjectName("cacheCardStatusText")
        self._status_label.setTextFormat(Qt.TextFormat.RichText)
        self._status_label.setWordWrap(True)
        self._status_label.setMinimumWidth(0)
        self._status_label.setContentsMargins(0, 2, 0, 2)
        self._status_label.setVisible(False)
        outer.addWidget(self._status_label)

        self.scroll_area = _CacheCardScrollArea(self)
        self.scroll_area.setObjectName("cacheCardScrollArea")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        outer.addWidget(self.scroll_area)

        self._cards_host = _CardsHostWidget()
        self._cards_host.setObjectName("cacheCardsHost")
        self._cards_layout = _AdaptiveCacheCardsLayout(self._cards_host, owner=self)
        self.setProperty("cardColumns", 1)
        self.setProperty("existingCardColumns", 1)
        self.scroll_area.setWidget(self._cards_host)

        self.refresh_theme()
        self._update_list_height()

    # --- Selector API (compatible with ConfigGUI & tests) ---

    def count(self):
        return len(self._items)

    def currentIndex(self):
        return self._current_index

    def currentData(self):
        return self.itemData(self._current_index)

    def currentText(self):
        return self.itemText(self._current_index)

    def itemData(self, index):
        if 0 <= index < len(self._items):
            return self._items[index]["data"]
        return None

    def itemText(self, index):
        if 0 <= index < len(self._items):
            return self._items[index]["text"]
        return ""

    def itemInfo(self, index):
        if 0 <= index < len(self._items):
            return self._items[index]["info"]
        return None

    def findData(self, data):
        for index, item in enumerate(self._items):
            if item["data"] == data:
                return index
        return -1

    def findText(self, text):
        target = str(text)
        for index, item in enumerate(self._items):
            if item["text"] == target:
                return index
        return -1

    def new_layout_index(self):
        """Return the index of the ``New Layout`` card, or ``-1`` if absent."""
        for index, item in enumerate(self._items):
            if item["card"].is_new_layout:
                return index
        return -1

    def is_new_layout_index(self, index=None):
        """Return whether ``index`` (defaulting to ``currentIndex()``) is the ``New Layout`` card."""
        idx = self._current_index if index is None else index
        if 0 <= idx < len(self._items):
            return bool(self._items[idx]["card"].is_new_layout)
        return False

    def setItemText(self, index, text):
        if 0 <= index < len(self._items):
            new_text = str(text)
            self._items[index]["text"] = new_text
            card = self._items[index]["card"]
            card.display_text = new_text
            if card.is_new_layout:
                card.title_label.setText(new_text)
            elif not (isinstance(card.info, dict) and card.info.get("filename")):
                card.title_label.setText(_card_display_name(new_text))

    def cardWidgets(self):
        return [item["card"] for item in self._items]

    def card_columns(self):
        """Return the active uniform grid column count (1 or 2) used for all layout cache cards."""
        return int(self._cards_layout.active_columns())

    def existing_card_columns(self):
        """Compatibility alias for ``card_columns()`` (uniform grid column count: 1 or 2)."""
        return self.card_columns()

    def two_column_min_width(self):
        """Minimum inner width required to pack layout cache cards in 2 uniform columns."""
        return int(self._cards_layout.two_column_min_width())

    def cardDetailsHtml(self, index=None):
        idx = self._current_index if index is None else index
        if 0 <= idx < len(self._items):
            return self._items[idx]["card"].details_html()
        return ""

    def cardTipHtml(self, index=None, *, cache_entry_meta=None, available_width=None, font=None):
        idx = self._current_index if index is None else index
        if 0 <= idx < len(self._items):
            return self._items[idx]["card"].tip_html(
                cache_entry_meta=cache_entry_meta,
                available_width=available_width,
                font=font,
            )
        return ""

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        for item in self._items:
            item["card"].setEnabled(bool(enabled))

    def set_card_created_callback(self, callback):
        self._card_created_callback = callback
        if callback is not None:
            for item in self._items:
                callback(item["card"])

    def statusText(self):
        return self._status_label.text()

    def view(self):
        return self._view_shim

    def showPopup(self):
        if self.refresh_callback:
            self.refresh_callback()

    def hidePopup(self):
        pass

    def clear(self):
        self._cancel_thumbnail_workers()
        if self._new_cache_input is not None:
            for item in self._items:
                item["card"].detach_new_cache_input(self)
        for item in self._items:
            card = item["card"]
            self._cards_layout.removeWidget(card)
            card.hide()
            card.deleteLater()
        self._items.clear()
        self._last_cards_layout_sig = None
        old_index = self._current_index
        self._current_index = -1
        self._showing_status = False
        self._update_list_height()
        if old_index != -1 and not self.signalsBlocked():
            self.currentIndexChanged.emit(-1)

    def addItem(self, text, userData=None, *, info=None, cache_entry_meta=None):
        self._showing_status = False
        self._status_label.setVisible(False)
        self.scroll_area.setVisible(True)
        index = len(self._items)
        is_new_layout = userData is None
        card = CacheLayoutCard(
            index,
            text,
            userData,
            info=info,
            cache_entry_meta=cache_entry_meta,
            is_new_layout=is_new_layout,
            parent=self._cards_host,
        )
        if is_new_layout and self._new_cache_input is not None:
            card.attach_new_cache_input(self._new_cache_input)
        card.clicked.connect(self._on_card_clicked)
        card.doubleClicked.connect(self._on_card_double_clicked)
        card.setVisible(True)
        self._cards_layout.addWidget(card)
        self._items.append({
            "text": str(text),
            "data": userData,
            "info": info,
            "card": card,
        })
        self._last_cards_layout_sig = None
        if self._current_index < 0:
            self._apply_selection(0, emit_change=not self.signalsBlocked())
        if self._card_created_callback is not None:
            self._card_created_callback(card)
        self._update_list_height()
        return card

    def setCurrentIndex(self, index):
        if not (0 <= index < len(self._items)):
            index = -1
        self._apply_selection(index, emit_change=not self.signalsBlocked())

    def _on_card_clicked(self, index):
        if not self.isEnabled():
            return
        self._apply_selection(index, emit_change=not self.signalsBlocked())
        if not self.signalsBlocked():
            self.activated.emit(index)

    def _on_card_double_clicked(self, index):
        if not self.isEnabled() or not (0 <= index < len(self._items)):
            return
        item = self._items[index]
        if item["card"].is_new_layout or item["data"] is None:
            return
        self._apply_selection(index, emit_change=not self.signalsBlocked())
        if not self.signalsBlocked():
            self.cardDoubleClicked.emit(index)

    def _apply_selection(self, index, *, emit_change):
        changed = index != self._current_index
        self._current_index = index
        for i, item in enumerate(self._items):
            item["card"].set_selected(i == index)
        if 0 <= index < len(self._items):
            card = self._items[index]["card"]
            self.scroll_area.ensureWidgetVisible(card, 0, 8)
        self._update_list_height()
        if changed and emit_change:
            self.currentIndexChanged.emit(index)

    def setStatusMessage(self, text, status="subtle"):
        """Show a compact single-line status banner when no workspace cards are available."""
        self._status_text = str(text or "")
        self._status_kind = status
        self._showing_status = True
        self._last_cards_layout_sig = None
        color = status_color(status)
        weight = " font-weight: 600;" if status == "danger" else ""
        prefix = f"{status_mark('danger')} " if status == "danger" else ""
        self._status_label.setText(
            f'<div style="color: {color};{weight} line-height: 130%;">'
            f"{prefix}{html.escape(wrappable(self._status_text))}</div>"
        )
        self._status_label.setVisible(True)
        self.scroll_area.setVisible(False)
        self._update_list_height()

    def _measure_card_height(self, card, card_w=None):
        return _AdaptiveCacheCardsLayout._measure_card_height(card, card_w)

    def _effective_list_width(self):
        avail_w = self.width() if self.width() > 0 else 320
        if not self.isVisible() and avail_w <= 100:
            avail_w = 320
        return avail_w

    def max_list_height(self):
        """Return the configured maximum height cap (px) for the card list."""
        return int(self._max_list_height)

    def _activate_ancestor_layouts(self):
        """Relayout immediate non-scrolling ancestors synchronously so height changes paint in one frame."""
        ancestors = []
        widget = self.parentWidget()
        while widget is not None and not isinstance(widget, QScrollArea):
            if widget.layout() is not None:
                ancestors.append(widget)
            if widget.isWindow():
                break
            widget = widget.parentWidget()
        for ancestor in ancestors:
            ancestor.layout().activate()

    def set_max_list_height(self, height):
        """Update the maximum height cap (px), clamped to valid bounds, and relayout."""
        clamped = max(
            MIN_RESIZABLE_CARD_LIST_HEIGHT,
            min(MAX_RESIZABLE_CARD_LIST_HEIGHT, int(round(height))),
        )
        if clamped != self._max_list_height:
            self._max_list_height = clamped
            # Suspend paints on the enclosing tab page while updating fixed height
            # and activating ancestor layouts synchronously so no intermediate frame
            # paints mid-transition.
            paint_root = None
            cursor = self.parentWidget()
            while cursor is not None and not isinstance(cursor, QScrollArea):
                paint_root = cursor
                if cursor.isWindow():
                    break
                cursor = cursor.parentWidget()
            restore_updates = paint_root is not None and paint_root.updatesEnabled()
            if restore_updates:
                paint_root.setUpdatesEnabled(False)
            try:
                self._update_list_height()
                self._activate_ancestor_layouts()
            finally:
                if restore_updates:
                    paint_root.setUpdatesEnabled(True)
                    paint_root.update()
        return self._max_list_height

    def reset_max_list_height(self):
        """Reset the maximum height cap back to ``MAX_CARD_LIST_HEIGHT``."""
        return self.set_max_list_height(MAX_CARD_LIST_HEIGHT)

    def resize_height_bounds(self):
        """Return ``(min_h, max_h)`` height bounds for the current card list at its width.

        Returns ``(cur_h, cur_h)`` when showing a status banner or 0-1 rows of
        cards (non-resizable). Otherwise ``min_h`` preserves at least one full
        card row and ``max_h`` allows expanding up to the full card height
        (clamped to ``MAX_RESIZABLE_CARD_LIST_HEIGHT``).
        """
        if self._showing_status or not self._items:
            cur_h = self.minimumHeight() if self.minimumHeight() > 0 else self.height()
            cur_h = max(24, int(cur_h))
            return (cur_h, cur_h)

        avail_w = self._effective_list_width()
        cols = max(1, self._cards_layout.columns_for_width(avail_w, right_margin=0))
        first_row_cards = [item["card"] for item in self._items[:cols]]
        single_row_h = max(self._measure_card_height(card) for card in first_row_cards) + 2
        total_no_scroll = self._cards_layout.height_for_width_with_margins(
            avail_w, right_margin=0
        )
        full_h = min(total_no_scroll + 2, MAX_RESIZABLE_CARD_LIST_HEIGHT)
        min_h = min(single_row_h, full_h)
        max_h = max(min_h, full_h)
        return (int(min_h), int(max_h))

    def can_resize(self):
        """Return True when the current card list spans multiple rows and can be resized."""
        min_h, max_h = self.resize_height_bounds()
        return max_h > min_h

    def add_resize_bounds_listener(self, callback):
        """Register a callback notified whenever ``can_resize()`` changes, even while signals are blocked."""
        if callback is not None and callback not in self._resize_bounds_listeners:
            self._resize_bounds_listeners.append(callback)

    def blockSignals(self, block):
        previous = super().blockSignals(block)
        if not block and self._pending_resize_bounds_emit and not self.signalsBlocked():
            self._pending_resize_bounds_emit = False
            self.resizeBoundsChanged.emit(self._can_resize)
        return previous

    def _notify_resize_bounds(self):
        can_resize = self.can_resize()
        if can_resize == self._can_resize:
            return
        self._can_resize = can_resize
        for listener in list(self._resize_bounds_listeners):
            try:
                listener(can_resize)
            except RuntimeError:
                self._resize_bounds_listeners.remove(listener)
        if self.signalsBlocked():
            self._pending_resize_bounds_emit = True
        else:
            self._pending_resize_bounds_emit = False
            self.resizeBoundsChanged.emit(can_resize)

    def _update_list_height(self):
        avail_w = self._effective_list_width()
        if self._showing_status or not self._items:
            self._cards_layout.setContentsMargins(0, 0, 0, 0)
            self._cards_layout._sync_owner_column_props(1)
            if self._showing_status:
                measured_h = (
                    self._status_label.heightForWidth(avail_w)
                    if self._status_label.hasHeightForWidth()
                    else self._status_label.sizeHint().height()
                )
                target = max(24, measured_h)
            else:
                target = 24
        else:
            # Measure total packed height (1-col or 2-col at avail_w) without scrollbar
            # so non-overflowing lists sit flush edge-to-edge with zero vertical scrollbar,
            # and overflowing lists reserve 6 px right padding beside the scrollbar.
            total_no_scroll = self._cards_layout.height_for_width_with_margins(
                avail_w, right_margin=0
            )
            full_h = total_no_scroll + 2
            cols_no_scroll = max(
                1, self._cards_layout.columns_for_width(avail_w, right_margin=0)
            )
            first_row_cards = [item["card"] for item in self._items[:cols_no_scroll]]
            single_row_h = (
                max(self._measure_card_height(card) for card in first_row_cards) + 2
            )
            effective_cap = max(
                int(self._max_list_height),
                min(single_row_h, full_h),
            )
            overflowing = full_h > effective_cap
            if overflowing:
                new_right = 6
                target = effective_cap
                vbar_policy = Qt.ScrollBarPolicy.ScrollBarAsNeeded
            else:
                new_right = 0
                target = min(effective_cap, full_h)
                vbar_policy = Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            if self.scroll_area.verticalScrollBarPolicy() != vbar_policy:
                self.scroll_area.setVerticalScrollBarPolicy(vbar_policy)
            _l, _t, cur_right, _b = self._cards_layout.getContentsMargins()
            if cur_right != new_right:
                self._cards_layout.setContentsMargins(0, 0, new_right, 0)
            if not overflowing:
                # When all cards fit with no vertical scrollbar, measure at full avail_w
                # rather than a stale pre-hide viewport width from an overflowing state.
                effective_w = avail_w
            else:
                viewport_w = self.scroll_area.viewport().width()
                if viewport_w <= 0 or (not self.isVisible() and viewport_w <= 100):
                    effective_w = avail_w
                elif abs(viewport_w - avail_w) > 24:
                    effective_w = avail_w
                else:
                    effective_w = viewport_w
            cols = self._cards_layout.columns_for_width(effective_w)
            self._cards_layout._sync_owner_column_props(cols)
            layout_sig = (len(self._items), new_right, effective_w, cols)
            if layout_sig != self._last_cards_layout_sig:
                self._last_cards_layout_sig = layout_sig
                expected_card_w = self._cards_layout.card_width_for_total_width(
                    effective_w
                )
                self._cards_layout.invalidate()
                self._cards_host.updateGeometry()
                for item in self._items:
                    card = item["card"]
                    if card.is_new_layout:
                        card.sync_new_cache_input_width(
                            available_card_width=expected_card_w
                        )
        if target != self.height() or target != self.minimumHeight():
            self.setFixedHeight(target)
            self.updateGeometry()
        self._notify_resize_bounds()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self._last_cards_layout_sig = None
            self._update_list_height()
            self._cards_layout.activate()

    def keyPressEvent(self, event):
        if self.isEnabled() and self._items:
            key = event.key()
            if key in (
                Qt.Key.Key_Down,
                Qt.Key.Key_Up,
                Qt.Key.Key_Left,
                Qt.Key.Key_Right,
            ):
                count = len(self._items)
                if self._current_index < 0:
                    self._on_card_clicked(0)
                    event.accept()
                    return
                cols = max(1, self.card_columns())
                idx = self._current_index
                target_idx = None
                if key == Qt.Key.Key_Down:
                    if idx + cols < count:
                        target_idx = idx + cols
                    elif (idx // cols) + 1 < (count + cols - 1) // cols:
                        target_idx = count - 1
                    else:
                        target_idx = idx
                elif key == Qt.Key.Key_Up:
                    target_idx = idx - cols if idx - cols >= 0 else idx
                elif key == Qt.Key.Key_Right:
                    target_idx = min(count - 1, idx + 1)
                elif key == Qt.Key.Key_Left:
                    target_idx = max(0, idx - 1)
                if target_idx is not None:
                    self._on_card_clicked(target_idx)
                    event.accept()
                    return
        super().keyPressEvent(event)

    def refresh_theme(self):
        self.setStyleSheet(
            "QFrame#cacheCardListFrame { background: transparent; border: none; }"
        )
        self._last_cards_layout_sig = None
        if self._showing_status and self._status_text:
            self.setStatusMessage(self._status_text, self._status_kind)
        for item in self._items:
            item["card"].refresh_theme()
        self._update_list_height()

    # --- Asynchronous Network Thumbnails ---

    def _cancel_thumbnail_workers(self):
        self._thumb_generation += 1
        for worker in self._thumb_workers.values():
            worker.requestInterruption()

    def shutdown(self):
        """Stop any running thumbnail worker cleanly before window close."""
        self._cancel_thumbnail_workers()
        for worker in list(self._thumb_workers.values()):
            worker.wait(3000)

    def request_thumbnails(self, *, bg_hex=None, default_node_hex="#4488ff", boundary_hex="#09090b"):
        """Populate card thumbnails from cache or render missing ones on a background thread.

        Saved cache card thumbnails always render onto a transparent RGBA canvas
        (``bg_hex=None``) so networks sit directly on each card's surface/tint.
        """
        self._thumb_palette = (bg_hex, default_node_hex, boundary_hex)
        self._cancel_thumbnail_workers()
        generation = self._thumb_generation
        pending = []

        for item in self._items:
            if item["data"] is None:
                continue
            info = item["info"]
            abs_path = info.get("path") if isinstance(info, dict) else None
            if not abs_path or not os.path.isfile(abs_path):
                item["card"].set_thumbnail_pixmap(None)
                continue
            try:
                stat = os.stat(abs_path)
                file_sig = (os.path.abspath(abs_path), stat.st_mtime_ns, stat.st_size)
            except OSError:
                item["card"].set_thumbnail_pixmap(None)
                continue
            cache_key = (file_sig, None, default_node_hex, boundary_hex)
            cached = self._thumb_cache.get(cache_key)
            if cached is not None:
                self._thumb_cache.move_to_end(cache_key)
                item["card"].set_thumbnail_pixmap(cached)
            else:
                pending.append((item["data"], abs_path, cache_key))

        if not pending:
            return

        worker = _ThumbnailWorker(
            generation,
            pending,
            bg_hex=None,
            default_node_hex=default_node_hex,
            boundary_hex=boundary_hex,
        )
        self._thumb_workers[generation] = worker
        worker.thumbnail_ready.connect(self._on_thumbnail_ready)
        worker.finished.connect(lambda gen=generation: self._cleanup_thumbnail_worker(gen))
        worker.start()

    def _on_thumbnail_ready(self, generation, rel_path, cache_key, image):
        pixmap = None
        if isinstance(image, QImage) and not image.isNull():
            pixmap = QPixmap.fromImage(image)
            pixmap.setDevicePixelRatio(float(THUMBNAIL_DPR))
            self._thumb_cache[cache_key] = pixmap
            self._thumb_cache.move_to_end(cache_key)
            while len(self._thumb_cache) > THUMBNAIL_CACHE_LIMIT:
                self._thumb_cache.popitem(last=False)

        if generation != self._thumb_generation:
            return
        idx = self.findData(rel_path)
        if idx >= 0:
            self._items[idx]["card"].set_thumbnail_pixmap(pixmap)

    def _cleanup_thumbnail_worker(self, generation):
        worker = self._thumb_workers.pop(generation, None)
        if worker is not None:
            worker.deleteLater()


class CacheResizeHandle(QWidget):
    """Interactive Studio-themed divider with a theme-colored center drag handle.

    When ``CacheCardListWidget`` spans multiple rows, draws two calm horizontal
    separator segments with symmetric gaps flanking a theme-colored centered pill
    handle, and restricts drag, double-click reset, resize cursor, hover styling,
    and tooltip strictly to the center handle hit region. When only 0-1 rows or a
    status banner are shown, degrades cleanly to a single continuous horizontal
    separator line.
    """

    heightCommitted = Signal(int)

    def __init__(
        self,
        target_list,
        *,
        object_name="cache_file_separator",
        height=CACHE_RESIZE_HANDLE_HEIGHT,
        parent=None,
    ):
        super().__init__(parent)
        self._target_list = target_list
        self._resizable = False
        self._hovered = False
        self._dragging = False
        self._drag_moved = False
        self._start_global_y = 0.0
        self._start_height = 0

        self.setObjectName(object_name)
        self.setFixedHeight(max(12, int(height)))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setMouseTracking(True)

        if target_list is not None:
            target_list.add_resize_bounds_listener(self._on_target_bounds_changed)
            self.set_resizable(target_list.can_resize())
        else:
            self.set_resizable(False)

    def _on_target_bounds_changed(self, can_resize):
        if shiboken6.isValid(self):
            self.set_resizable(can_resize)

    def is_resizable(self):
        return bool(self._resizable)

    def _grip_rect(self):
        """Return the ``QRectF`` of the painted center pill (empty when non-resizable)."""
        rect = self.rect()
        if not self._resizable or rect.width() <= 0 or rect.height() <= 0:
            return QRectF()
        base_w = (
            CACHE_RESIZE_GRIP_ACTIVE_WIDTH
            if self._dragging
            else CACHE_RESIZE_GRIP_WIDTH
        )
        grip_w = float(min(base_w, max(12, rect.width() - 16)))
        grip_h = float(CACHE_RESIZE_GRIP_HEIGHT)
        gx = (rect.width() - grip_w) / 2.0
        gy = (rect.height() - grip_h) / 2.0
        return QRectF(gx, gy, grip_w, grip_h)

    def handle_hit_rect(self):
        """Return the ``QRect`` hit region around the center pill (empty when non-resizable)."""
        rect = self.rect()
        if not self._resizable or rect.width() <= 0 or rect.height() <= 0:
            return QRect()
        pill_w = min(CACHE_RESIZE_GRIP_WIDTH, max(12, rect.width() - 16))
        hit_w = min(rect.width(), pill_w + 2 * CACHE_RESIZE_HIT_PAD_X)
        hit_x = (rect.width() - hit_w) // 2
        return QRect(hit_x, 0, hit_w, rect.height())

    def is_on_handle(self, pos):
        """Return True when widget-local ``pos`` lies inside ``handle_hit_rect()``."""
        if not self._resizable or pos is None:
            return False
        pt = pos.toPoint() if hasattr(pos, "toPoint") else pos
        return self.handle_hit_rect().contains(pt)

    def resize_tooltip_text(self):
        """Return the translated resize hint when resizable, else an empty string."""
        if not self._resizable:
            return ""
        return translate(
            "Config",
            "Drag to resize the cache card area. Double-click to reset.",
        )

    def _update_tooltip(self):
        self.setToolTip(self.resize_tooltip_text())

    def _sync_hover_state(self, local_pos=None):
        over = self.is_on_handle(local_pos) if local_pos is not None else False
        cursor = (
            Qt.CursorShape.SplitVCursor
            if (self._dragging or over)
            else Qt.CursorShape.ArrowCursor
        )
        if self.cursor().shape() != cursor:
            self.setCursor(cursor)
        if self._hovered != over:
            self._hovered = over
            self.update()

    def set_resizable(self, resizable):
        resizable = bool(resizable)
        if not resizable and self._dragging:
            self._dragging = False
            self._drag_moved = False
        changed = self._resizable != resizable
        self._resizable = resizable
        self._update_tooltip()
        local_pos = self.mapFromGlobal(QCursor.pos()) if (resizable and self.underMouse()) else None
        self._sync_hover_state(local_pos)
        if changed:
            self.update()

    def refresh_theme(self):
        self.update()

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip:
            if not self.is_on_handle(event.pos()):
                QToolTip.hideText()
                event.ignore()
                return True
        return super().event(event)

    def enterEvent(self, event):
        self._sync_hover_state(event.position())
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._sync_hover_state(None)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._target_list is not None
            and self.is_on_handle(event.position())
        ):
            self._dragging = True
            self._drag_moved = False
            self._start_global_y = float(event.globalPosition().y())
            self._start_height = int(self._target_list.height())
            self._sync_hover_state(event.position())
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging and self._resizable and self._target_list is not None:
            min_h, max_h = self._target_list.resize_height_bounds()
            if max_h <= min_h:
                self._dragging = False
                self._sync_hover_state(event.position())
                self.update()
                event.accept()
                return
            dy = float(event.globalPosition().y()) - self._start_global_y
            new_h = max(min_h, min(max_h, int(round(self._start_height + dy))))
            if abs(dy) >= 1.0 or new_h != self._start_height:
                self._drag_moved = True
            # Avoid shrinking a previously saved larger cap when pulling downward
            # on a workspace whose cards already fit completely.
            if not (
                dy > 0
                and self._start_height >= max_h
                and self._target_list.max_list_height() >= max_h
            ):
                self._target_list.set_max_list_height(new_h)
            event.accept()
            return
        self._sync_hover_state(event.position())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            moved = self._drag_moved
            self._dragging = False
            self._drag_moved = False
            self._sync_hover_state(event.position())
            self.update()
            if moved and self._target_list is not None:
                self.heightCommitted.emit(self._target_list.max_list_height())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._target_list is not None
            and self.is_on_handle(event.position())
        ):
            self._dragging = False
            self._drag_moved = False
            reset_h = self._target_list.reset_max_list_height()
            self._sync_hover_state(event.position())
            self.update()
            self.heightCommitted.emit(reset_h)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, _event):
        rect = self.rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        line_h = float(TOKENS.get("separator_thickness", 2))
        mid_y = rect.height() / 2.0
        line_y = float(round(mid_y - line_h / 2.0))
        sep_color = QColor(TOKENS["separator"])

        if not self._resizable:
            painter.fillRect(
                QRectF(0.0, line_y, float(rect.width()), line_h),
                sep_color,
            )
            painter.end()
            return

        pill_rect = self._grip_rect()
        gap = float(CACHE_RESIZE_GRIP_GAP)
        left_end = pill_rect.left() - gap
        right_start = pill_rect.right() + gap
        seg_radius = line_h / 2.0

        if left_end > 0.0:
            left_path = QPainterPath()
            left_path.addRoundedRect(
                QRectF(0.0, line_y, left_end, line_h), seg_radius, seg_radius
            )
            painter.fillPath(left_path, sep_color)

        right_w = float(rect.width()) - right_start
        if right_w > 0.0:
            right_path = QPainterPath()
            right_path.addRoundedRect(
                QRectF(right_start, line_y, right_w, line_h), seg_radius, seg_radius
            )
            painter.fillPath(right_path, sep_color)

        if self._dragging:
            pill_hex = TOKENS["primary_pressed"]
        elif self._hovered:
            pill_hex = TOKENS["primary_hover"]
        else:
            pill_hex = TOKENS["primary"]

        pill_path = QPainterPath()
        pill_path.addRoundedRect(
            pill_rect, pill_rect.height() / 2.0, pill_rect.height() / 2.0
        )
        painter.fillPath(pill_path, QColor(pill_hex))

        painter.end()
