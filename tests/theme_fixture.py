# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Give a test class's windows the shipped window theme, and take it away afterwards.

The windows measure their controls under the Studio stylesheet
(desktop.Studio_Theme.apply_studio_theme), so tests that check sizes build them
under it. The stylesheet belongs to the whole QApplication, which every test
module in a run shares, so the class gets the previous style, palette,
stylesheet and theme colour back when it ends, and later modules measure as
before. The class itself runs in the default theme colour, without high
contrast mode.

Not collected by unittest; import with ``from tests.theme_fixture import ...``.
"""
import importlib.util
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtGui import QPalette  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
import shiboken6  # noqa: E402

from desktop.Studio_Theme import (  # noqa: E402
    DEFAULT_THEME_COLOR,
    apply_studio_theme,
    high_contrast,
    is_dark,
    set_theme_color,
    studio_stylesheet,
    theme_color,
    theme_tokens,
)

_APPLIED_THEME = None


def flush_qt_widgets(app=None):
    """Drain pending Qt events and force DeferredDelete destruction of closed widgets."""
    app = QApplication.instance() if app is None else app
    if app is None:
        return
    for _ in range(2):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def destroy_widget(widget, app=None):
    """Stop Config timers if present, close, schedule deletion, and flush DeferredDelete."""
    if widget is not None and shiboken6.isValid(widget):
        timer = getattr(widget, "_cache_recheck_timer", None)
        if timer is not None and shiboken6.isValid(timer):
            timer.stop()
        try:
            widget.close()
        except RuntimeError:
            pass
        if shiboken6.isValid(widget):
            widget.deleteLater()
    flush_qt_widgets(app)


def _apply_theme_if_needed(app, color=DEFAULT_THEME_COLOR, *, high_contrast=False, dark=False):
    """Apply the Studio theme only when the active colour/contrast/appearance actually differs."""
    global _APPLIED_THEME
    want = (color, bool(high_contrast), bool(dark))
    expected_sheet = studio_stylesheet(theme_tokens(want[0], high_contrast=want[1], dark=want[2]))
    if (
        _APPLIED_THEME == want
        and theme_color() == want[0]
        and is_high_contrast() == want[1]
        and is_dark() == want[2]
        and app.styleSheet() == expected_sheet
    ):
        return
    apply_studio_theme(app, want[0], high_contrast=want[1], dark=want[2])
    _APPLIED_THEME = (theme_color(), is_high_contrast(), is_dark())


def is_high_contrast():
    return high_contrast()


def contrast(first, second):
    """The WCAG contrast ratio of two #rrggbb colours."""
    def luminance(color):
        channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    light, dark = sorted((luminance(first), luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def apply_theme_for_class(test_class, app):
    """Apply the window theme, in the default colour, to ``app`` until ``test_class`` finishes."""
    style, palette, sheet = app.style().name(), QPalette(app.palette()), app.styleSheet()
    color, contrast_mode, dark_mode = theme_color(), high_contrast(), is_dark()

    def restore():
        global _APPLIED_THEME
        # Free closed/deleteLater widgets before any style/stylesheet/palette restore
        # so Qt never re-polishes dead widget trees across test classes.
        flush_qt_widgets(app)
        if (theme_color(), high_contrast(), is_dark()) != (color, contrast_mode, dark_mode):
            set_theme_color(color, high_contrast=contrast_mode, dark=dark_mode)
        if app.styleSheet() != sheet:
            app.setStyleSheet(sheet)
            _APPLIED_THEME = None
        if style and app.style().name().lower() != style.lower():
            app.setStyle(style)
            _APPLIED_THEME = None
        if app.palette() != palette:
            app.setPalette(palette)
        if not sheet:
            _APPLIED_THEME = None

    _apply_theme_if_needed(app, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)
    test_class.addClassCleanup(restore)


def load_update_icons():
    """Load src/resources/icons/Update_Icons.py as a module."""
    path = SRC / "resources" / "icons" / "Update_Icons.py"
    spec = importlib.util.spec_from_file_location("update_icons_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
