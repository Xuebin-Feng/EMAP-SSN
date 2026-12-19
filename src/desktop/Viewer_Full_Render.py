# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Render full-network tiles with one output pixel per logical pixel."""

from contextlib import contextmanager

from vispy import gloo

from desktop.Viewer_Markers import clamp_marker_sizes


@contextmanager
def _export_markers(viewer):
    """Reapply the driver's point limit at export scale only for affected markers.

    The Viewer normally submits the requested sizes unchanged. On a high-DPI
    display it may already have shrunk large markers to fit the device limit.
    Restore the screen data before the event loop gets control between tiles.
    """
    requested = getattr(viewer, '_unclamped_marker_sizes', None)
    data = getattr(viewer, '_submitted_marker_data', None)
    if requested is None or data is None:
        yield
        return
    markers = viewer.markers
    sizes = clamp_marker_sizes(requested, data['edge_width'], 1.0,
                               markers.antialias, viewer._marker_point_limit())
    positions = viewer.pos[viewer._submitted_marker_node_order]
    try:
        markers.set_data(pos=positions, **dict(data, size=sizes))
        yield
    finally:
        markers.set_data(pos=positions, **data)


def render_tile(viewer, is_transparent):
    """Draw a tile, with black and white backgrounds for transparency.

    SceneCanvas.render(size=...) alone changes the framebuffer size but
    leaves VisPy's canvas transform at monitor density. Map the full physical
    canvas onto a logical-sized framebuffer so the marker and edge shaders
    also see a pixel scale of one. pop_fbo restores the screen transforms.
    """
    canvas = viewer.canvas
    if not hasattr(canvas, 'push_fbo'):
        # A simple renderer without a separate physical framebuffer.
        if is_transparent:
            return canvas.render(bgcolor='black'), canvas.render(bgcolor='white')
        return (canvas.render(),)

    canvas.set_current()
    backgrounds = ('black', 'white') if is_transparent else (canvas.bgcolor,)
    with _export_markers(viewer):
        return tuple(_draw_background(canvas, background) for background in backgrounds)


def _draw_background(canvas, background):
    # Each read can unbind its framebuffer. Push and pop a complete frame
    # for each background, as in two independent SceneCanvas.render calls.
    size = tuple(canvas.size)
    color = gloo.RenderBuffer(size[::-1])
    depth = gloo.RenderBuffer(size[::-1])
    fbo = gloo.FrameBuffer(color=color, depth=depth)
    canvas.push_fbo(fbo, (0, 0), size)
    try:
        canvas.transforms.configure(viewport=(0, 0, *size), fbo_size=size,
                                    fbo_rect=(0, 0, *canvas.physical_size))
        canvas.context.clear(color=background, depth=True)
        canvas.draw_visual(canvas.scene)
        return fbo.read()
    finally:
        canvas.pop_fbo()
        for resource in (fbo, color, depth):
            delete = getattr(resource, 'delete', None)
            if callable(delete):
                delete()
