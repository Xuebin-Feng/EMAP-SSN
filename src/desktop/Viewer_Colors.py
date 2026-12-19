# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Authoritative color resolver for the 2D Viewer's theme-adaptive and fixed colors.

Six Viewer color settings (``AUTO_COLOR_SETTINGS``) default to ``"auto"`` and resolve to
contrast-checked Light or Dark palette entries in ``AUTO_VIEWER_COLORS`` based on the
active Studio appearance mode. ``NODE_BOUNDARY_COLOR`` is intentionally fixed at
``#09090b`` (Zinc-950) across both modes and does not accept ``"auto"``.

Any explicit concrete color chosen by the user (hex code or named matplotlib/Qt color)
is preserved identically across Light and Dark modes. Every Viewer visual, command, and
backend consumer resolves colors through :func:`resolve_viewer_color` so literal
``"auto"`` is never passed to ``matplotlib.colors.to_rgba()`` or Qt painters.
"""

from __future__ import annotations

import sys

AUTO_COLOR = "auto"

# Zinc-950: crisp contrast on white and calm, clean overlap separation on #111113.
FIXED_DEFAULT_NODE_BOUNDARY_COLOR = "#09090b"

AUTO_VIEWER_COLORS = {
    "light": {
        "BACKGROUND_COLOR": "#ffffff",
        "TEXT_COLOR": "#52525b",
        "EDGE_COLOR": "#000000",
        "INITIAL_NODE_COLOR": "#4488ff",
        "HOVER_COLOR": "#ffaa00",
        "CONNECTED_NODE_COLOR": "#ff0000",
    },
    "dark": {
        "BACKGROUND_COLOR": "#111113",
        "TEXT_COLOR": "#a1a1aa",
        "EDGE_COLOR": "#d4d4d8",
        "INITIAL_NODE_COLOR": "#60a5fa",
        "HOVER_COLOR": "#fbbf24",
        "CONNECTED_NODE_COLOR": "#f87171",
    },
}

# The six Viewer color settings that support "auto" (explicitly excludes NODE_BOUNDARY_COLOR).
AUTO_COLOR_SETTINGS = tuple(AUTO_VIEWER_COLORS["light"])

# All seven Viewer color settings (six auto-capable + fixed NODE_BOUNDARY_COLOR).
VIEWER_COLOR_SETTINGS = (*AUTO_COLOR_SETTINGS, "NODE_BOUNDARY_COLOR")


def supports_auto_color(key: str) -> bool:
    """Return True if Viewer color setting ``key`` supports ``"auto"``."""
    return key in AUTO_COLOR_SETTINGS


def is_auto_color(value: object) -> bool:
    """Return True if ``value`` is the ``"auto"`` sentinel (case-insensitive)."""
    return isinstance(value, str) and value.strip().lower() == AUTO_COLOR


def normalize_color_setting(value: object, *, key: str | None = None) -> str:
    """Normalize a color setting string, folding ``"Auto"``/``"AUTO"`` to ``"auto"`` where supported."""
    if value is None:
        return ""
    stripped = value.strip() if isinstance(value, str) else str(value).strip()
    if is_auto_color(stripped) and (key is None or supports_auto_color(key)):
        return AUTO_COLOR
    return stripped


def auto_color_pair(key: str) -> tuple[str, str] | None:
    """Return ``(light_hex, dark_hex)`` for an auto-capable setting, or ``None``."""
    if not supports_auto_color(key):
        return None
    return (AUTO_VIEWER_COLORS["light"][key], AUTO_VIEWER_COLORS["dark"][key])


def is_valid_viewer_color(value: object, *, key: str | None = None) -> bool:
    """Return True if ``value`` is a valid Viewer color string (or ``"auto"`` where supported)."""
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped:
        return False
    if is_auto_color(stripped):
        return key is None or supports_auto_color(key)
    from matplotlib.colors import is_color_like
    return bool(is_color_like(stripped))


def _current_dark_mode() -> bool:
    """Read Studio_Theme.is_dark() safely without importing PySide6 in headless processes."""
    module = sys.modules.get("desktop.Studio_Theme") or sys.modules.get("Studio_Theme")
    if module is None:
        return False
    is_dark_fn = getattr(module, "is_dark", None)
    try:
        return bool(is_dark_fn()) if callable(is_dark_fn) else False
    except Exception:
        return False


def resolve_viewer_color(
    key: str,
    raw_value: object = None,
    *,
    cfg_module: object = None,
    dark: bool | None = None,
    fallback: str | None = None,
) -> str:
    """Resolve Viewer color setting ``key`` to a concrete color string for Light or Dark mode.

    - When ``dark`` is None, reads ``Studio_Theme.is_dark()`` (defaulting to False).
    - When ``raw_value`` is None, looks up ``getattr(cfg_module, key, None)`` (lazily
      importing ``EMAPSSN_Config`` if ``cfg_module`` is None).
    - If ``raw_value`` is ``"auto"`` (case-insensitive) and ``key`` supports ``"auto"``,
      returns the matching Light or Dark entry from ``AUTO_VIEWER_COLORS``.
    - Otherwise if ``raw_value`` is a valid non-empty color string, returns it unchanged
      so user-specified fixed colors remain identical across Light and Dark modes.
    - Otherwise falls back to ``fallback``, ``AUTO_VIEWER_COLORS[mode][key]``, or
      ``FIXED_DEFAULT_NODE_BOUNDARY_COLOR`` for ``NODE_BOUNDARY_COLOR``.
    """
    use_dark = _current_dark_mode() if dark is None else bool(dark)
    if raw_value is None:
        source = cfg_module
        if source is None:
            try:
                import EMAPSSN_Config as source
            except Exception:
                source = None
        if source is not None:
            raw_value = getattr(source, key, None)

    mode = "dark" if use_dark else "light"
    if is_auto_color(raw_value) and supports_auto_color(key):
        return AUTO_VIEWER_COLORS[mode][key]

    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if stripped and not is_auto_color(stripped) and is_valid_viewer_color(stripped, key=key):
            return stripped

    if fallback is not None:
        return fallback
    if key in AUTO_VIEWER_COLORS[mode]:
        return AUTO_VIEWER_COLORS[mode][key]
    if key == "NODE_BOUNDARY_COLOR":
        return FIXED_DEFAULT_NODE_BOUNDARY_COLOR
    return AUTO_VIEWER_COLORS[mode]["TEXT_COLOR"]


__all__ = [
    "AUTO_COLOR",
    "AUTO_COLOR_SETTINGS",
    "AUTO_VIEWER_COLORS",
    "FIXED_DEFAULT_NODE_BOUNDARY_COLOR",
    "VIEWER_COLOR_SETTINGS",
    "auto_color_pair",
    "is_auto_color",
    "is_valid_viewer_color",
    "normalize_color_setting",
    "resolve_viewer_color",
    "supports_auto_color",
]
