# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Viewer's node markers on a hover: what changes, and how little to send.

MainViewer.update_nodes sends every marker attribute again, which a colour,
selection, hide or size change needs. A hover changes one face colour (two,
with the node it leaves), so HoverMarkers rewrites only those markers'
records in VisPy's marker buffer. That buffer is VisPy's own (MarkersVisual's
``_data`` and ``_vbo``, as in VisPy VISPY_VERSION): HoverMarkers checks its
layout when update_nodes sends the markers, and if it is not the expected one
it says so once and every hover sends the markers whole, as before.

uniform_symbol lets update_nodes pass one symbol name when every node has
the same shape, which spares VisPy a Python lookup per node.

MarkerPicker finds the node the cursor is on as the markers are drawn: the
topmost one whose drawn shape covers the pixel under the cursor, by the
signed distances VisPy's marker shaders use, at the display's scale.
"""

from __future__ import annotations

import ctypes
import functools
import types

import numpy as np

# The VisPy release whose MarkersVisual buffer layout this module writes into
# (tests/test_viewer_markers pins it).
VISPY_VERSION = "0.17.0"
MARKER_FIELDS = ('a_position', 'a_fg_color', 'a_bg_color', 'a_size', 'a_edgewidth', 'a_symbol')


def _can_view_object_pointers(array):
    """Whether ``array`` is a non-empty 1D C-contiguous object ndarray whose
    raw ``PyObject*`` pointer buffer can be compared directly."""
    return (
        isinstance(array, np.ndarray)
        and array.dtype == object
        and array.ndim == 1
        and array.flags.c_contiguous
        and array.size > 0
        and array.ctypes.data != 0
    )


def _object_array_pointers(array):
    """Element pointers of a 1D C-contiguous object ndarray, as unsigned ints."""
    pointers = (ctypes.c_void_p * array.size).from_address(array.ctypes.data)
    return np.frombuffer(pointers, dtype=np.uintp)


def uniform_symbol(shapes):
    """The one symbol every marker has, or None when they differ (or there are none)."""
    n = len(shapes)
    if n == 0:
        return None
    first = shapes[0]
    if not isinstance(first, str):
        return None
    if n == 1:
        return first
    if _can_view_object_pointers(shapes):
        ptrs = _object_array_pointers(shapes)
        first_ptr = ptrs[0]
        if ptrs[1] == first_ptr:
            if bool(np.all(ptrs == first_ptr)):
                return first
            diff = ptrs != first_ptr
            return first if bool(np.all(shapes[diff] == first)) else None
        if shapes[1] != first:
            return None
        return first if bool(np.all(shapes == first)) else None
    if isinstance(shapes, np.ndarray):
        return first if bool(np.all(shapes == first)) else None
    if isinstance(shapes, list):
        if shapes[1] != first:
            return None
        return first if shapes.count(first) == n else None
    return first if all(item == first for item in shapes) else None


def marker_layout_problem(markers, count):
    """Why VisPy's marker buffer is not the layout HoverMarkers writes into,
    or None when it is: a structured array ``_data`` of MARKER_FIELDS, one
    record a marker, and a vertex buffer ``_vbo`` of the same records."""
    data = getattr(markers, '_data', None)
    vbo = getattr(markers, '_vbo', None)
    if not isinstance(data, np.ndarray) or data.dtype.names != MARKER_FIELDS:
        return f"its marker records are {getattr(getattr(data, 'dtype', None), 'names', None)}"
    if data['a_bg_color'].shape[1:] != (4,) or data.dtype['a_bg_color'].base != np.float32:
        return "its face colours are not four float32 values"
    if len(data) != count:
        return f"it holds {len(data)} markers, not {count}"
    if vbo is None or not hasattr(vbo, 'set_subdata') or getattr(vbo, 'size', None) != count \
            or getattr(vbo, 'dtype', None) != data.dtype:
        return "its vertex buffer does not hold the marker records"
    return None


def update_marker_positions(markers, marker_node_order, positions):
    """Update only ``a_position`` in VisPy's marker buffer in place.

    Avoids rebuilding colours, sizes, shapes, outlines, HoverMarkers and
    MarkerPicker on every frame of a live simulation. Returns True when
    updated in place, or False when VisPy's internal buffer layout does not
    match (the caller then falls back to ``markers.set_data``).
    """
    order = np.asarray(marker_node_order)
    if len(order) == 0:
        return True
    if marker_layout_problem(markers, len(order)) is not None:
        return False
    data = markers._data
    vbo = markers._vbo
    xy = np.asarray(positions, dtype=np.float32)[:, :2]
    pos_field = data['a_position']
    pos_field[:, :2] = xy[order]
    if pos_field.shape[1] > 2:
        pos_field[:, 2] = 0.0
    vbo.set_data(data, copy=False)
    markers.update()
    return True


def recolor_hovered_markers(markers, marker_node_order, marker_ring_mask,
                            current_colors, hover_rgba, left, reached):
    """Recolour only the two nodes a hover leaves and reaches in ``markers._data``.

    Used during live simulation where ``a_position`` moves continuously so
    ``HoverMarkers``'s position-equality guard would otherwise trigger a full
    ``update_nodes()``. Returns True when updated in place.
    """
    order = np.asarray(marker_node_order)
    if len(order) == 0:
        return True
    if marker_layout_problem(markers, len(order)) is not None:
        return False
    from vispy.color import ColorArray
    data = markers._data
    vbo = markers._vbo
    ring_mask = np.asarray(marker_ring_mask, dtype=bool)
    for node in {left, reached} - {None}:
        slots = np.flatnonzero(order == node)
        if len(slots) == 0:
            continue
        rows = np.repeat(current_colors[node:node + 1], len(slots), axis=0)
        if node == reached:
            rows[:] = hover_rgba
        rows[ring_mask[slots], 3] *= 0.5
        data['a_bg_color'][slots] = ColorArray(rows).rgba
        first, last = int(slots.min()), int(slots.max())
        vbo.set_subdata(data[first:last + 1], offset=first, copy=True)
    markers.update()
    return True


# --------------------------------------------------------------------------
# The largest point the graphics driver draws.
#
# VisPy draws a marker as a GL point of T = size + 4 * (outline + 1.5 * antialias)
# device pixels (size and outline in logical pixels times the display scale).
# A driver draws no point beyond GL_ALIASED_POINT_SIZE_RANGE's upper value (64
# on Apple's) and clamps the square, while the shader still draws the disc of
# the size asked for: the node is cut off. clamp_marker_sizes keeps T within
# the limit, so a larger node is drawn whole at the limit.

POINT_LIMIT_ENV = 'SSN_MARKER_POINT_LIMIT'
_GL_ALIASED_POINT_SIZE_RANGE = 0x846D


def read_point_size_limit():
    """The largest point, in device pixels, the driver draws, or None when
    unknown (then nothing is clamped). The environment variable
    SSN_MARKER_POINT_LIMIT, when set to a number, overrides the driver (tests
    stand in for a driver with a small limit); otherwise the upper value of
    GL_ALIASED_POINT_SIZE_RANGE is read from the current context, so call it only where one is current
    (while drawing)."""
    import os
    text = os.environ.get(POINT_LIMIT_ENV, '').strip()
    if text:
        try:
            value = float(text)
        except ValueError:
            value = 0.0
        return value if np.isfinite(value) and value > 0 else None
    try:
        from vispy.gloo import gl
        value = float(np.asarray(gl.glGetParameter(_GL_ALIASED_POINT_SIZE_RANGE)).ravel()[1])
    except Exception:
        return None
    return value if np.isfinite(value) and value >= 1.0 else None


def clamp_marker_sizes(sizes, edge_widths, pixel_scale, antialias, limit):
    """sizes (logical pixels) with none larger than the limit allows: the point
    VisPy draws, size * scale + 4 * (edge * scale + 1.5 * antialias) device
    pixels, then fits the limit. Sizes already within it come back unchanged,
    bit for bit; with no limit, all of them do."""
    sizes = np.asarray(sizes)
    if limit is None or sizes.size == 0:
        return sizes
    scale = float(pixel_scale)
    padding = 4.0 * (np.asarray(edge_widths, dtype=np.float64) * scale + 1.5 * float(antialias))
    room = np.maximum((float(limit) - padding) / scale, 1.0 / scale)
    if not bool(np.any(sizes > room)):
        return sizes
    return np.minimum(sizes, room.astype(sizes.dtype, copy=False))


_STANDARD_OUTLINE_METHOD_NAMES = (
    'node_outlines',
    'visible_node_render_order',
    '_connected_node_identification_enabled',
    '_selected_node_indices',
    '_left_click_node_indices',
    '_connected_to_selected_indices',
    '_ranked_adjacency_index',
    '_effective_edge_rank_limit',
    '_valid_node_indices',
)


@functools.lru_cache(maxsize=1)
def _standard_viewer_outline_methods():
    """Original ``MainViewer`` method functions used by the HoverMarkers fast check."""
    from EMAPSSN_Viewer import MainViewer
    methods = {}
    for name in _STANDARD_OUTLINE_METHOD_NAMES:
        fn = MainViewer.__dict__.get(name)
        if not isinstance(fn, types.FunctionType) or fn.__module__ != 'EMAPSSN_Viewer':
            return None
        methods[name] = fn
    return methods


def _uses_standard_outline_methods(viewer):
    """Return True when ``viewer`` uses unmodified ``MainViewer`` outline/order methods."""
    methods = _standard_viewer_outline_methods()
    if methods is None:
        return False
    inst_dict = getattr(viewer, '__dict__', None)
    if inst_dict is None:
        return False
    cls = type(viewer)
    for name, expected in methods.items():
        if name in inst_dict or getattr(cls, name, None) is not expected:
            return False
    return True


def _resolve_viewer_color_setting(viewer, key, cfg_module):
    """Resolve Viewer color setting ``key`` identically to ``MainViewer``."""
    helper = getattr(viewer, "_viewer_color", None)
    if callable(helper):
        return helper(key)
    from desktop.Viewer_Colors import resolve_viewer_color
    return resolve_viewer_color(key, cfg_module=cfg_module)


class HoverMarkers:
    """What update_nodes sent, so that a hover can rewrite two face colours.

    capture() records the inputs update_nodes drew from. apply() first checks
    that they are still what the markers show (colours, sizes, shapes,
    positions, hidden nodes, outlines, draw order, click rings); a hover then
    recolours the markers of the node it leaves and the node it reaches, each
    as update_nodes colours it, and sends those records alone. When anything
    else has changed, or the buffer layout is not VisPy's expected one, apply()
    returns False and the caller sends the markers whole.
    """

    _layout_reported = False

    def __init__(self, viewer, colors_source, sizes, shapes, outlines, identify_connected,
                 left_clicked, marker_node_order, marker_ring_mask, report=None,
                 *, _owned_inputs=False):
        report = print if report is None else report
        markers = viewer.markers
        self.problem = marker_layout_problem(markers, len(marker_node_order))
        if self.problem is not None and not HoverMarkers._layout_reported:
            HoverMarkers._layout_reported = True
            report(f"Nodes: hover updates send every marker, as VisPy's marker buffer is not "
                   f"the expected one ({self.problem}; VisPy {_vispy_version()}).")
        self._data = getattr(markers, '_data', None)
        self._colors = np.array(colors_source, copy=True)
        self._sizes = np.array(sizes, copy=True)
        self._shapes = np.array(shapes, copy=True)
        self._shapes_ptrs = (
            _object_array_pointers(self._shapes)
            if _can_view_object_pointers(self._shapes)
            else None
        )
        self._positions = np.array(viewer.pos, copy=True)
        self._visible = np.array(viewer.visible_mask, dtype=bool, copy=True)
        if _owned_inputs:
            self._outlines = tuple(np.asarray(part) for part in outlines)
            self._left_clicked = np.asarray(left_clicked)
            self.marker_node_order = np.asarray(marker_node_order)
            self.marker_ring_mask = np.asarray(marker_ring_mask, dtype=bool)
        else:
            self._outlines = tuple(np.array(part, copy=True) for part in outlines)
            self._left_clicked = np.array(left_clicked, copy=True)
            self.marker_node_order = np.array(marker_node_order, copy=True)
            self.marker_ring_mask = np.array(marker_ring_mask, dtype=bool, copy=True)
        self._draw_order = np.array(viewer._submitted_visible_node_order, copy=True)
        self._identify = bool(identify_connected)
        self._structured_slots = bool(_owned_inputs)
        self._node_slot = None
        self._fast_state_ready = False
        self._capture_fast_state(viewer)

    def _capture_fast_state(self, viewer):
        """Snapshot the scalar/input dependencies of ``node_outlines`` and
        ``visible_node_render_order`` so steady-state hovers skip rebuilding
        full-N outline and draw-order arrays."""
        if not _uses_standard_outline_methods(viewer):
            return
        import EMAPSSN_Config as cfg
        import matplotlib.colors as mcolors
        self._n_nodes = getattr(viewer, 'n_nodes', len(self._colors))
        self._bound_rgba = mcolors.to_rgba(_resolve_viewer_color_setting(viewer, "NODE_BOUNDARY_COLOR", cfg))
        self._conn_rgba = mcolors.to_rgba(_resolve_viewer_color_setting(viewer, "CONNECTED_NODE_COLOR", cfg))
        self._hover_rgba = mcolors.to_rgba(_resolve_viewer_color_setting(viewer, "HOVER_COLOR", cfg))
        self._boundary_width = np.float32(getattr(cfg, 'NODE_BOUNDARY_WIDTH', 0.5))
        selected_raw = getattr(viewer, 'selected_indices', None)
        self._selected_indices_norm = viewer._selected_node_indices()
        self._selected_list_snapshot = list(selected_raw) if isinstance(selected_raw, list) else None
        self._selected_node_idx = getattr(viewer, 'selected_node_idx', None)
        lch = getattr(viewer, 'left_click_highlight_indices', None)
        self._lch_is_none = lch is None
        self._lch_list_snapshot = list(lch) if isinstance(lch, list) else None
        base_order = getattr(viewer, 'node_render_order', None)
        self._base_order = None if base_order is None else np.array(base_order, dtype=np.int32, copy=True)
        self._edges = getattr(viewer, 'edges', None)
        self._edge_scores = getattr(viewer, 'edge_scores', None)
        self._edge_order = getattr(getattr(viewer, 'edge_layer', None), 'order', None)
        self._adjacency_cache = getattr(viewer, '_adjacency_index_cache', None)
        self._slider_cutoff_active = bool(getattr(viewer, 'slider_cutoff_active', False))
        self._slider_threshold = (
            getattr(viewer, 'current_slider_threshold', None) if self._slider_cutoff_active else None
        )
        self._edge_rank_limit = (
            viewer._effective_edge_rank_limit() if self._slider_cutoff_active else None
        )
        self._fast_state_ready = True

    def _shapes_unchanged(self, shapes):
        if shapes is None or len(shapes) != len(self._shapes):
            return False
        if self._shapes_ptrs is not None and _can_view_object_pointers(shapes):
            cur_ptrs = _object_array_pointers(shapes)
            if np.array_equal(cur_ptrs, self._shapes_ptrs):
                return True
            diff = cur_ptrs != self._shapes_ptrs
            return bool(np.all(shapes[diff] == self._shapes[diff]))
        return bool(np.all(shapes == self._shapes))

    def _unchanged(self, viewer):
        import EMAPSSN_Config as cfg
        if getattr(viewer, 'transient_marks_hidden', False):
            return False
        if getattr(viewer.markers, '_data', None) is not self._data:
            return False
        colors = viewer.current_colors
        if colors.dtype != self._colors.dtype or not np.array_equal(colors, self._colors):
            return False
        sizes = getattr(viewer, 'current_sizes', cfg.NODE_SIZE)
        if not np.array_equal(np.asarray(sizes), self._sizes):
            return False
        if not np.array_equal(viewer.pos, self._positions):
            return False
        visible = viewer.visible_mask
        if not (isinstance(visible, np.ndarray) and visible.dtype == np.bool_):
            visible = np.asarray(visible, dtype=bool)
        if not np.array_equal(visible, self._visible):
            return False
        shapes = getattr(viewer, 'current_shapes', None)
        if not self._shapes_unchanged(shapes):
            return False

        if self._fast_state_ready and _uses_standard_outline_methods(viewer):
            if getattr(viewer, 'n_nodes', None) != self._n_nodes:
                return False
            import matplotlib.colors as mcolors
            bound_rgba = mcolors.to_rgba(_resolve_viewer_color_setting(viewer, "NODE_BOUNDARY_COLOR", cfg))
            conn_rgba = mcolors.to_rgba(_resolve_viewer_color_setting(viewer, "CONNECTED_NODE_COLOR", cfg))
            identify = bound_rgba != conn_rgba
            if identify != self._identify:
                return False

            lch = getattr(viewer, 'left_click_highlight_indices', None)
            left_same = (
                getattr(viewer, 'selected_node_idx', None) == self._selected_node_idx
                and (
                    (self._lch_is_none and lch is None)
                    or (
                        self._lch_list_snapshot is not None
                        and isinstance(lch, list)
                        and lch == self._lch_list_snapshot
                    )
                )
            )
            if not left_same:
                if not np.array_equal(viewer._left_click_node_indices(), self._left_clicked):
                    return False

            selected_raw = getattr(viewer, 'selected_indices', None)
            if selected_raw is None or len(selected_raw) == 0:
                selected_same = len(self._selected_indices_norm) == 0
            elif (
                self._selected_list_snapshot is not None
                and isinstance(selected_raw, list)
                and selected_raw == self._selected_list_snapshot
            ):
                selected_same = True
            else:
                selected_same = np.array_equal(
                    viewer._selected_node_indices(), self._selected_indices_norm
                )

            b_width = np.float32(getattr(cfg, 'NODE_BOUNDARY_WIDTH', 0.5))
            has_selected = len(self._selected_indices_norm) > 0
            outlines_inputs_same = (
                selected_same
                and bound_rgba == self._bound_rgba
                and b_width == self._boundary_width
            )
            if outlines_inputs_same and has_selected:
                hover_rgba = mcolors.to_rgba(_resolve_viewer_color_setting(viewer, "HOVER_COLOR", cfg))
                if hover_rgba != self._hover_rgba or (identify and conn_rgba != self._conn_rgba):
                    outlines_inputs_same = False

            adjacency_same = True
            if identify and has_selected and selected_same:
                edges = getattr(viewer, 'edges', None)
                edge_scores = getattr(viewer, 'edge_scores', None)
                edge_order = getattr(getattr(viewer, 'edge_layer', None), 'order', None)
                cutoff_active = bool(getattr(viewer, 'slider_cutoff_active', False))
                threshold = getattr(viewer, 'current_slider_threshold', None) if cutoff_active else None
                adjacency_same = (
                    self._adjacency_cache is not None
                    and edges is self._edges
                    and edge_scores is self._edge_scores
                    and edge_order is self._edge_order
                    and getattr(viewer, '_adjacency_index_cache', None) is self._adjacency_cache
                    and cutoff_active == self._slider_cutoff_active
                    and (
                        not cutoff_active
                        or threshold == self._slider_threshold
                        or viewer._effective_edge_rank_limit() == self._edge_rank_limit
                    )
                )

            if not (outlines_inputs_same and adjacency_same):
                outlines = viewer.node_outlines(identify)
                if not all(np.array_equal(now, then) for now, then in zip(outlines, self._outlines)):
                    return False

            base_order = getattr(viewer, 'node_render_order', None)
            if self._base_order is None:
                base_order_same = base_order is None
            elif base_order is None:
                base_order_same = False
            else:
                base_order_same = (
                    isinstance(base_order, np.ndarray)
                    and base_order.dtype == np.int32
                    and np.array_equal(base_order, self._base_order)
                )
            if selected_same and adjacency_same and base_order_same:
                return True
            return np.array_equal(
                viewer.visible_node_render_order(identify_connected=identify),
                self._draw_order,
            )

        identify = viewer._connected_node_identification_enabled()
        if identify != self._identify:
            return False
        outlines = viewer.node_outlines(identify)
        if not all(np.array_equal(now, then) for now, then in zip(outlines, self._outlines)):
            return False
        if not np.array_equal(viewer._left_click_node_indices(), self._left_clicked):
            return False
        return np.array_equal(viewer.visible_node_render_order(identify_connected=identify),
                              self._draw_order)

    def _slots_for(self, node):
        """Return marker buffer slot indices for ``node`` (O(1) via lazy index)."""
        if not self._structured_slots:
            return np.flatnonzero(self.marker_node_order == node)
        node_slot = self._node_slot
        if node_slot is None:
            node_slot = np.full(len(self._colors), -1, dtype=np.int32)
            order = self.marker_node_order
            if np.any(self.marker_ring_mask):
                non_ring = np.flatnonzero(~self.marker_ring_mask)
                node_slot[order[non_ring]] = non_ring
            else:
                node_slot[order] = np.arange(len(order), dtype=np.int32)
            self._node_slot = node_slot
        if node < 0 or node >= len(node_slot):
            return np.empty(0, dtype=np.intp)
        slot = int(node_slot[node])
        if slot < 0:
            return np.empty(0, dtype=np.intp)
        if slot > 0 and self.marker_ring_mask[slot - 1] and int(self.marker_node_order[slot - 1]) == node:
            return np.array([slot - 1, slot], dtype=np.intp)
        return np.array([slot], dtype=np.intp)

    def apply(self, viewer, left, reached):
        """Show the hover moving from node ``left`` to node ``reached`` (either
        may be None). Returns False, having changed nothing, when the markers
        must be sent whole instead."""
        if self.problem is not None or not self._unchanged(viewer):
            return False
        import EMAPSSN_Config as cfg
        import matplotlib.colors as mcolors
        from vispy.color import ColorArray
        data = self._data
        vbo = viewer.markers._vbo
        hover_rgba = None
        if reached is not None:
            hover_rgba = mcolors.to_rgba(_resolve_viewer_color_setting(viewer, "HOVER_COLOR", cfg))
        for node in {left, reached} - {None}:
            slots = self._slots_for(node)
            if len(slots) == 0:
                continue  # a hidden node has no marker
            # The face colours update_nodes gives these markers: the node's
            # colour, the hover colour while it is hovered, and half the
            # opacity on a click ring.
            rows = np.repeat(viewer.current_colors[node:node + 1], len(slots), axis=0)
            if node == reached:
                rows[:] = hover_rgba
            rows[self.marker_ring_mask[slots], 3] *= 0.5
            data['a_bg_color'][slots] = ColorArray(rows).rgba
            # A click ring sits right before its node, so the slots run on.
            first, last = int(slots.min()), int(slots.max())
            vbo.set_subdata(data[first:last + 1], offset=first, copy=True)
        viewer.markers.update()
        return True


def _vispy_version():
    try:
        import vispy
        return vispy.__version__
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------
# Which node the cursor is on.
#
# VisPy draws each marker as a point sprite T = size + 4 * (outline + 1.5 *
# antialias) device pixels across, and its fragment shader keeps the pixels
# where the symbol's signed distance r is at most half the outline width plus
# the antialias band (vispy/visuals/markers.py). The distances below are those
# shaders' arithmetic, with (dx, dy) = (gl_PointCoord - 0.5) * T: the pixel
# centre less the marker's centre in framebuffer pixels, with y pointing down
# (VisPy's framebuffer coordinates point it up).

_SQRT2 = np.sqrt(2.0)
_SQRT3 = np.sqrt(3.0)


def _disc(dx, dy, s):
    return np.hypot(dx, dy) - s / 2.0


def _arrow(dx, dy, s):
    ady = np.abs(dy)
    r1 = np.abs(dx) + ady - s / 2.0
    r2 = dx + 0.25 * s + ady - s / 2.0
    return np.maximum(r1, -r2) / _SQRT2


def _ring(dx, dy, s):
    length = np.hypot(dx, dy)
    return np.maximum(length - s / 2.0, -(length - s / 4.0))


def _clobber(dx, dy, s):
    pi = 3.14159265358979323846264
    radius = 0.32 * s
    shift = 0.36 / _SQRT3 * s
    x, y = dx, dy - 0.25 * shift
    angles = (-pi / 2, -pi / 2 + 2 * pi / 3, -pi / 2 + 4 * pi / 3)
    return np.minimum.reduce([np.hypot(x - np.cos(t) * shift, y - np.sin(t) * shift) - radius
                              for t in angles])


def _square(dx, dy, s):
    return np.maximum(np.abs(dx), np.abs(dy)) - s / 2.0


def _x(dx, dy, s):
    u, w = np.abs((dx + dy) / _SQRT2), np.abs((dy - dx) / _SQRT2)
    vbar = np.maximum(u - s / 6.0, w - s / 2.0)
    hbar = np.maximum(w - s / 6.0, u - s / 2.0)
    return np.minimum(vbar, hbar)


def _diamond(dx, dy, s):
    return (np.abs(dx) + np.abs(dy) - s / 2.0) / _SQRT2


def _vbar(dx, dy, s):
    return np.maximum(np.abs(dx) - s / 6.0, np.abs(dy) - s / 2.0)


def _hbar(dx, dy, s):
    return np.maximum(np.abs(dy) - s / 6.0, np.abs(dx) - s / 2.0)


def _cross(dx, dy, s):
    return np.minimum(_vbar(dx, dy, s), _hbar(dx, dy, s))


def _tailed_arrow(dx, dy, s):
    half = s / 2.0
    ady = np.abs(dy)
    arrow = np.maximum(np.abs(dx) + ady - half, -(dx + 0.25 * s + ady - half))
    upper_bottom = ady - s / 8.0 / _SQRT2
    left = -dx - half
    right = dx + ady - half
    bar = np.maximum(upper_bottom, left)
    slanted = right >= bar
    bar = np.where(slanted, right, bar)
    scale = np.where(slanted, _SQRT2, 1.0)
    return np.where(arrow <= bar, arrow / _SQRT2, bar / scale)


def _triangle(dx, dy, s, sign):
    height = sign * s * _SQRT3 / 2.0
    bottom = sign * (dy - height / 2.0)
    rotated = _SQRT3 / 2.0 * dx - 0.5 * (dy - height / 6.0) + height / 6.0
    counter = -_SQRT3 / 2.0 * dx - 0.5 * (dy - height / 6.0) + height / 6.0
    edges = np.maximum(sign * (rotated - height / 2.0), sign * (counter - height / 2.0))
    return np.maximum(edges, bottom)


def _star(dx, dy, s):
    pi2_5 = 3.141592653589 * 2.0 / 5.0
    pi2_20 = 3.141592653589 / 10.0
    shift_y = -0.05 * s
    top = -s / 2.0
    star = None
    for i in range(5):
        if i == 0:
            spike_x, spike_y = dx, dy + shift_y
        else:
            angle = i * pi2_5
            spike_x = np.cos(angle) * dx - np.sin(angle) * (dy + shift_y)
            spike_y = np.sin(angle) * dx + np.cos(angle) * (dy + shift_y)
        rot18x = np.cos(pi2_20) * spike_x - np.sin(pi2_20) * (spike_y - top)
        rot_18x = np.cos(pi2_20) * spike_x + np.sin(pi2_20) * (spike_y - top)
        spike = np.maximum(spike_y - s / 10.0, np.maximum(rot18x, -rot_18x))
        star = spike if star is None else np.minimum(star, spike)
    return star


def _cross_lines(dx, dy, s):
    vbar = np.maximum(np.abs(dx), np.abs(dy) - s / 2.0)
    hbar = np.maximum(np.abs(dy), np.abs(dx) - s / 2.0)
    return np.minimum(vbar, hbar)


_DISTANCES = {
    'disc': _disc, 'arrow': _arrow, 'ring': _ring, 'clobber': _clobber, 'square': _square,
    'x': _x, 'diamond': _diamond, 'vbar': _vbar, 'hbar': _hbar, 'cross': _cross,
    'tailed_arrow': _tailed_arrow,
    'triangle_up': lambda dx, dy, s: _triangle(dx, dy, s, 1.0),
    'triangle_down': lambda dx, dy, s: _triangle(dx, dy, s, -1.0),
    'star': _star, 'cross_lines': _cross_lines,
}


@functools.lru_cache(maxsize=1)
def _symbol_codes():
    """VisPy's shader code for each symbol name, and the name for each code."""
    from vispy.visuals.markers import symbol_shader_values, symbol_shaders
    return dict(symbol_shader_values), {i: name for i, name in enumerate(symbol_shaders)}


def marker_distance(codes, dx, dy, size):
    """VisPy's signed distance of each pixel offset (dx, dy) from its marker's
    outline: symbol code codes, drawn size device pixels across."""
    _, names = _symbol_codes()
    codes = np.asarray(codes).astype(np.int64)
    dx, dy, size = (np.asarray(value, dtype=np.float64) for value in (dx, dy, size))
    result = np.full(dx.shape, np.inf)
    for code in np.unique(codes):
        chosen = codes == code
        result[chosen] = _DISTANCES[names[int(code)]](dx[chosen], dy[chosen], size[chosen])
    return result


def uniform_symbol_codes(symbol, count):
    """The shader's symbol code repeated ``count`` times for one symbol name."""
    values, _ = _symbol_codes()
    return np.full(count, values[symbol], dtype=np.int64)


def symbol_codes_of(shapes):
    """The shader's symbol code for each shape name."""
    values, _ = _symbol_codes()
    single = uniform_symbol(shapes)
    if single is not None:
        return np.full(len(shapes), values[single], dtype=np.int64)
    return np.array([values[name] for name in shapes], dtype=np.int64)


# Over no node, the cursor still hovers a node whose drawn shape is within
# this many logical pixels: about the slack the old circular pick gave a
# default node (its radius was two thirds of the node size).
HOVER_MARGIN_PX = 1.0


@functools.lru_cache(maxsize=8)
def _margin_rings(radius):
    """Whole-pixel offsets within radius of a pixel, grouped by distance,
    nearest first: [(0, 0)], then the four at 1, the four at sqrt(2), and so on."""
    reach = int(np.floor(radius))
    ys, xs = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    offsets = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    distances = np.round(np.hypot(offsets[:, 0], offsets[:, 1]), 9)
    keep = distances <= radius + 1e-9
    offsets, distances = offsets[keep], distances[keep]
    return tuple(offsets[distances == value] for value in np.unique(distances))


class MarkerPicker:
    """Which node the cursor is on, as the markers are drawn.

    The node whose drawn shape covers the pixel under the cursor and is drawn
    last (on top) wins; click rings, a clicked node's halo, are not nodes.
    Over no node, the topmost node drawn at the nearest pixel within
    HOVER_MARGIN_PX wins. Candidates come from a k-d tree of the markers, so a pick costs the
    markers near the cursor, not every node.
    """

    def __init__(self, marker_node_order, marker_ring_mask, node_positions, sizes, edge_widths,
                 codes, antialias, previous=None):
        ring_mask = np.asarray(marker_ring_mask, dtype=bool)
        if np.any(ring_mask):
            keep = ~ring_mask
            self.slots = np.flatnonzero(keep)
            self.nodes = np.asarray(marker_node_order)[keep]
            self.sizes = np.asarray(sizes, dtype=np.float32)[keep]
            self.edge_widths = np.asarray(edge_widths, dtype=np.float32)[keep]
            self.codes = np.asarray(codes)[keep].astype(np.int64, copy=False)
        else:
            count = len(ring_mask)
            self.slots = np.arange(count, dtype=np.intp)
            self.nodes = np.array(marker_node_order, copy=True)
            self.sizes = np.array(sizes, dtype=np.float32, copy=True)
            self.edge_widths = np.array(edge_widths, dtype=np.float32, copy=True)
            self.codes = np.array(codes, dtype=np.int64, copy=True)
        # Every node's position, by node number, as the markers are sent (float32):
        # a copy, never a view of the Viewer's positions, which a drag moves in
        # place. Through a view the next picker would see no node moved and keep
        # a tree of the old places (moved nodes could then not be picked).
        self.node_positions = np.array(np.asarray(node_positions)[:, :2], dtype=np.float32)
        self.positions = self.node_positions[self.nodes]
        self.antialias = float(antialias)
        self._max_size = float(self.sizes.max()) if len(self.sizes) else 0.0
        self._max_edge_width = float(self.edge_widths.max()) if len(self.edge_widths) else 0.0
        self._marker_of_node = np.full(len(self.node_positions), -1, dtype=np.int64)
        self._marker_of_node[self.nodes] = np.arange(len(self.nodes))
        # The k-d tree indexes nodes by position, so a recolour, a selection or
        # a hide keeps the last one; only moved nodes build it again.
        self._tree = None
        if (previous is not None and previous._tree is not None
                and np.array_equal(previous.node_positions, self.node_positions)):
            self._tree = previous._tree

    def _candidates(self, point, radius):
        """The drawn markers (indices into self.nodes) whose node lies within radius of point."""
        if self._tree is None:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.node_positions.astype(np.float64))
        nodes = np.asarray(self._tree.query_ball_point(point, radius), dtype=np.int64)
        markers = self._marker_of_node[nodes] if len(nodes) else nodes
        return markers[markers >= 0]

    def _candidates_live(self, live_xy, point, radius):
        """Fast zero-KDTree bounding-box filter over moving positions (<0.1 ms at 100k nodes)."""
        px, py = float(point[0]), float(point[1])
        r = float(radius)
        nodes = np.flatnonzero(
            (np.abs(live_xy[:, 0] - px) <= r) & (np.abs(live_xy[:, 1] - py) <= r)
        )
        if len(nodes) == 0:
            return nodes
        markers = self._marker_of_node[nodes]
        return markers[markers >= 0]

    def _pick_impl(self, transforms, cursor, pixel_scale, live_positions=None):
        if len(self.nodes) == 0:
            return None
        to_framebuffer = transforms.get_transform('visual', 'framebuffer')
        canvas_to_framebuffer = transforms.get_transform('canvas', 'framebuffer')
        scale = float(pixel_scale)
        # The device pixel under the cursor: the one whose top-left corner a
        # whole-pixel cursor position names, as on screen; then its centre in
        # framebuffer pixels.
        device = np.floor(np.asarray(cursor, dtype=np.float64)[:2] * scale)
        pixel = np.asarray(canvas_to_framebuffer.map((device + 0.5) / scale))[:2]
        # How far a marker's pixels reach: half its sprite's diagonal.
        sprite = self._max_size * scale + 4.0 * (self._max_edge_width * scale + 1.5 * self.antialias)
        reach = sprite / 2.0 * _SQRT2 + HOVER_MARGIN_PX * scale
        origin, unit_x, unit_y = (np.asarray(row)[:2] for row in to_framebuffer.map(
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])))
        per_unit = min(np.hypot(*(unit_x - origin)), np.hypot(*(unit_y - origin)))
        if not np.isfinite(per_unit) or per_unit <= 0:
            return None
        point = np.asarray(to_framebuffer.imap(pixel))[:2]
        if live_positions is not None:
            live_xy = np.asarray(live_positions, dtype=np.float32)[:, :2]
            if len(live_xy) != len(self._marker_of_node):
                return None
            found = self._candidates_live(live_xy, point, reach / per_unit)
            if len(found) == 0:
                return None
            centres = np.asarray(to_framebuffer.map(live_xy[self.nodes[found]]))[:, :2]
        else:
            found = self._candidates(point, reach / per_unit)
            if len(found) == 0:
                return None
            centres = np.asarray(to_framebuffer.map(self.positions[found]))[:, :2]
        size = self.sizes[found] * scale
        outline = self.edge_widths[found] * scale
        total = size + 4.0 * (outline + 1.5 * self.antialias)
        slots = self.slots[found]
        # The pixel under the cursor first, then the pixels around it within
        # the margin, nearest first: the topmost node drawn at the nearest of
        # them is the one hovered.
        for offsets in _margin_rings(HOVER_MARGIN_PX * scale):
            px = pixel[0] + offsets[:, 0][None, :]
            py = pixel[1] + offsets[:, 1][None, :]
            dx = px - centres[:, 0][:, None]
            dy = centres[:, 1][:, None] - py
            distance = marker_distance(np.repeat(self.codes[found][:, None], len(offsets), axis=1),
                                       dx, dy, np.repeat(size[:, None], len(offsets), axis=1))
            reach_px = (0.5 * outline + self.antialias)[:, None]
            half = (total / 2.0)[:, None]
            covered = ((size > 0)[:, None] & (np.abs(dx) < half) & (np.abs(dy) < half)
                       & (distance <= reach_px))
            hit = covered.any(axis=1)
            if hit.any():
                return int(self.nodes[found[hit][np.argmax(slots[hit])]])
        return None

    def pick(self, transforms, cursor, pixel_scale):
        """The node under cursor (canvas pixels, as mouse events give them),
        or None. transforms is the markers' TransformSystem."""
        return self._pick_impl(transforms, cursor, pixel_scale)

    def pick_live(self, transforms, cursor, pixel_scale, live_positions):
        """Pick against ``live_positions`` without rebuilding the k-d tree."""
        return self._pick_impl(transforms, cursor, pixel_scale, live_positions=live_positions)
