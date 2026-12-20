# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The shared window theme (desktop.Studio_Theme) and its bundled Lucide icons."""
import os
from pathlib import Path
import re
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import QEvent, QSize, Qt  # noqa: E402
from PySide6.QtGui import QColor, QIcon, QPalette  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QFrame,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from desktop import Studio_Theme  # noqa: E402
from desktop.Studio_Theme import (  # noqa: E402
    DEFAULT_THEME_COLOR,
    HINT_ICON_OFFSET,
    HINT_ICON_SIZE,
    HINT_TEXT_INDENT,
    LUCIDE_DIR,
    TOKENS,
    CardShadows,
    IconLabel,
    StudioIconEngine,
    add_hint_icon,
    apply_studio_theme,
    coloured_svg,
    icon_button,
    icon_svg,
    refresh_widget_tree_theme,
    set_role,
    set_theme_color,
    studio_icon,
    studio_palette,
    studio_stylesheet,
    theme_tokens,
)
from tests.theme_fixture import apply_theme_for_class, load_update_icons  # noqa: E402


def flush(app):
    for _ in range(4):
        app.processEvents()


class StudioThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def test_the_application_gets_fusion_the_palette_and_the_stylesheet(self):
        self.assertEqual(self.app.styleSheet(), studio_stylesheet())
        # Under a stylesheet, style() is Qt's unnamed wrapper around the base style.
        self.app.setStyleSheet("")
        try:
            self.assertEqual(self.app.style().name().lower(), "fusion")
        finally:
            self.app.setStyleSheet(studio_stylesheet())
        palette = self.app.palette()
        self.assertEqual(palette.color(QPalette.ColorRole.Window).name(), TOKENS["window"])
        self.assertEqual(palette.color(QPalette.ColorRole.Highlight).name(), TOKENS["accent"])
        self.assertEqual(
            palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text).name(),
            TOKENS["text_disabled"],
        )
        self.assertEqual(studio_palette().color(QPalette.ColorRole.Base).name(), TOKENS["field"])

    def test_every_image_the_stylesheet_names_exists(self):
        urls = re.findall(r'url\("([^"]+)"\)', studio_stylesheet())
        self.assertTrue(urls)
        for url in urls:
            with self.subTest(url=url):
                self.assertTrue(Path(url).is_file())

    def test_a_role_restyles_a_shown_button(self):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        button = QPushButton("Save && Run", host)
        button.resize(120, 30)
        host.resize(140, 40)
        host.show()
        flush(self.app)
        set_role(button, "primary")
        flush(self.app)
        self.assertEqual(button.property("role"), "primary")
        image = button.grab().toImage()
        # Away from the text and the rounded corners, the fill is the primary colour.
        self.assertEqual(image.pixelColor(10, image.height() // 2).name(), TOKENS["primary"])

    def test_a_toolbars_checked_button_shows_a_tint_of_the_theme_colour(self):
        from PySide6.QtGui import QAction
        from PySide6.QtWidgets import QMainWindow, QToolBar

        window = QMainWindow()
        self.addCleanup(window.deleteLater)
        toolbar = QToolBar(window)
        window.addToolBar(toolbar)
        plain = QAction(studio_icon("x"), "Plain", toolbar)
        checked = QAction(studio_icon("x"), "Checked", toolbar)
        checked.setCheckable(True)
        checked.setChecked(True)
        toolbar.addAction(plain)
        toolbar.addAction(checked)
        window.resize(200, 80)
        window.show()
        flush(self.app)

        def corner_fill(action):
            # Inside the button's padding but clear of the 16 px icon, as the
            # toolbar shows it: a plain button is transparent on the strip.
            button = toolbar.widgetForAction(action)
            image = toolbar.grab().toImage()
            return image.pixelColor(button.x() + 4, button.y() + button.height() // 2).name()

        self.assertEqual(corner_fill(checked), TOKENS["accent_soft"])
        self.assertEqual(corner_fill(plain), TOKENS["window"])
        self.assertEqual(toolbar.grab().toImage().pixelColor(100, toolbar.height() - 1).name(),
                         TOKENS["border"])
        # Only a toolbar's buttons: a bare QToolButton rule would reach a tab bar's arrows too.
        selectors = re.findall(r"^([^{}\n/]+)\{", studio_stylesheet(), re.MULTILINE)
        for selector in selectors:
            for part in selector.split(","):
                if "QToolButton" in part:
                    self.assertRegex(part.strip(), r"^(QToolBar|QTabBar) QToolButton", part)

    def test_the_hint_card_keeps_its_info_icon_clear_of_the_text(self):
        label = QLabel("Click or tab to an input to see helpful tips here.")
        self.addCleanup(label.deleteLater)
        icon = add_hint_icon(label)
        self.assertEqual(label.property("role"), "hint")
        self.assertIsInstance(icon, IconLabel)
        self.assertEqual(icon.parent(), label)
        self.assertEqual((icon.x(), icon.y()), (HINT_ICON_OFFSET, HINT_ICON_OFFSET))
        self.assertGreater(HINT_TEXT_INDENT, HINT_ICON_OFFSET + HINT_ICON_SIZE)

    def test_card_shadows_darken_the_edge_below_a_card(self):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.setAutoFillBackground(True)
        palette = host.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#ffffff"))
        host.setPalette(palette)
        card = QWidget(host)
        card.setGeometry(20, 20, 100, 60)
        host.resize(140, 110)
        plain = host.grab().toImage().pixelColor(70, 81)
        CardShadows(host, [card])
        host.show()
        flush(self.app)
        shaded = host.grab().toImage().pixelColor(70, 81)
        self.assertEqual(plain.name(), "#ffffff")
        self.assertLess(shaded.lightness(), plain.lightness())


    def test_a_focused_switch_shows_its_whole_ring_past_its_own_edges(self):
        from desktop.Desktop_App import ToggleSwitch

        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.setAutoFillBackground(True)
        palette = host.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#ffffff"))
        host.setPalette(palette)
        # A wrapper that hugs the switch, as a layout row's cell does.
        wrapper = QWidget(host)
        switch = ToggleSwitch(parent=wrapper)
        wrapper.setGeometry(20, 20, switch.width(), switch.height())
        other = QPushButton("Other", host)
        other.move(90, 20)
        host.resize(200, 70)
        host.show()
        host.activateWindow()
        other.setFocus()
        flush(self.app)

        def left_of_track():
            # The ring's left side, a pixel and a half outside the switch.
            image = host.grab().toImage()
            return image.pixelColor(20 - 2, 20 + switch.height() // 2)

        self.assertEqual(left_of_track().name(), "#ffffff")
        switch.setFocus()
        flush(self.app)
        self.assertTrue(switch.hasFocus())
        ring = left_of_track()
        accent = QColor(TOKENS["accent"])
        self.assertLess(abs(ring.red() - accent.red()) + abs(ring.green() - accent.green())
                        + abs(ring.blue() - accent.blue()), 60, ring.name())

    def test_a_switch_ring_left_without_its_attributes_raises_nothing(self):
        from desktop.Desktop_App import ToggleSwitch

        host = QWidget()
        self.addCleanup(host.deleteLater)
        switch = ToggleSwitch(parent=host)
        ring = switch._focus_ring
        # As Python's garbage collector leaves it while a closing window's widgets still have events.
        ring.__dict__.clear()
        self.assertFalse(ring.eventFilter(host, QEvent(QEvent.Type.Paint)))
        self.assertFalse(ring.eventFilter(switch, QEvent(QEvent.Type.FocusIn)))

    def test_closing_a_shaded_window_raises_nothing(self):
        from PySide6.QtTest import QTest

        host = QWidget()
        card = QWidget(host)
        card.setGeometry(10, 10, 50, 30)
        CardShadows(host, [card])
        host.show()
        flush(self.app)
        # The cards get Hide and Move events while their host is destroyed.
        host.deleteLater()
        QTest.qWait(50)
        card = host = None

    def test_dark_stylesheet_and_palette_have_valid_arrows_and_dark_surfaces(self):
        dark = theme_tokens(DEFAULT_THEME_COLOR, dark=True)
        sheet = studio_stylesheet(dark)
        urls = re.findall(r'url\("([^"]+)"\)', sheet)
        self.assertTrue(urls)
        for url in urls:
            with self.subTest(url=url):
                self.assertTrue(Path(url).is_file())
        # Disabled primary button uses muted light text on dark grey, not dark-on-dark primary_text.
        self.assertIn(
            f"background: {dark['primary_disabled']}; border-color: {dark['primary_disabled']}; color: {dark['text_muted']};",
            sheet,
        )
        palette = studio_palette(dark)
        self.assertEqual(palette.color(QPalette.ColorRole.Window).name(), dark["window"])
        self.assertEqual(palette.color(QPalette.ColorRole.Base).name(), dark["field"])
        self.assertEqual(palette.color(QPalette.ColorRole.Button).name(), dark["surface"])
        self.assertEqual(palette.color(QPalette.ColorRole.HighlightedText).name(), dark["primary_text"])
        # Bevel Light role is derived from dark surface, not left at default #ffffff.
        self.assertLess(palette.color(QPalette.ColorRole.Light).lightness(), 80)

    def test_dark_black_switch_draws_visible_dark_knob_when_on(self):
        from desktop.Desktop_App import ToggleSwitch

        self.addCleanup(apply_studio_theme, self.app, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)
        apply_studio_theme(self.app, "black", high_contrast=False, dark=True)
        switch = ToggleSwitch()
        self.addCleanup(switch.deleteLater)
        switch.setChecked(True)
        image = switch.grab().toImage()
        ratio = image.devicePixelRatio()
        # Center of the ON knob on the right side of the 34 px track: dark primary_text on #fafafa track.
        knob_pixel = image.pixelColor(round(24 * ratio), image.height() // 2)
        self.assertEqual(knob_pixel.name(), TOKENS["primary_text"])

    def test_card_shadows_adapt_to_dark_mode_and_refresh_cleanly(self):
        self.addCleanup(apply_studio_theme, self.app, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)
        apply_studio_theme(self.app, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)
        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.setAutoFillBackground(True)
        palette = host.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#303034"))
        host.setPalette(palette)
        card = QWidget(host)
        card.setGeometry(20, 20, 100, 60)
        host.resize(140, 110)
        shadows = CardShadows(host, [card])
        self.assertEqual(shadows.radius, TOKENS["radius_card"])
        host.show()
        flush(self.app)
        light_shadow = host.grab().toImage().pixelColor(70, 81)
        apply_studio_theme(self.app, DEFAULT_THEME_COLOR, high_contrast=False, dark=True)
        shadows.refresh()
        flush(self.app)
        dark_shadow = host.grab().toImage().pixelColor(70, 81)
        # Dark mode shadow uses stronger black layers, darkening the neutral backdrop further.
        self.assertLess(dark_shadow.lightness(), light_shadow.lightness())

    def test_refresh_widget_tree_theme_repaints_live_controls_and_preserves_focus_and_scroll(self):
        from desktop.Desktop_App import ToggleSwitch

        self.addCleanup(apply_studio_theme, self.app, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)
        apply_studio_theme(self.app, "purple", high_contrast=False, dark=False)
        window = QMainWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        central = QWidget()
        layout = QVBoxLayout(central)
        window.setCentralWidget(central)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        field = QLineEdit("alpha beta")
        switch = ToggleSwitch()
        switch.setChecked(True)
        folder_btn = icon_button("folder-open")
        folder_btn.setFixedSize(30, 30)
        hint_label = QLabel("Helpful hint")
        hint_icon = add_hint_icon(hint_label)
        separator = set_role(QFrame(), "separator")
        separator.setFixedHeight(TOKENS["separator_thickness"])
        content_layout.addWidget(field)
        content_layout.addWidget(switch)
        content_layout.addWidget(folder_btn)
        content_layout.addWidget(hint_label)
        content_layout.addWidget(separator)
        for index in range(25):
            content_layout.addWidget(QPushButton(f"Item {index}"))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        layout.addWidget(scroll)
        CardShadows(central, [scroll])

        window.resize(360, 260)
        window.show()
        window.activateWindow()
        flush(self.app)
        field.setFocus()
        field.setCursorPosition(5)
        field.setSelection(1, 4)
        scroll.verticalScrollBar().setValue(80)
        flush(self.app)

        def opaque_colors(widget):
            image = widget.grab().toImage()
            return {
                image.pixelColor(x, y).name()
                for x in range(image.width())
                for y in range(image.height())
                if image.pixelColor(x, y).alpha() == 255
            }

        light_subtle = TOKENS["text_subtle"]
        self.assertEqual(hint_icon.icon_color, light_subtle)
        self.assertIn(light_subtle, opaque_colors(folder_btn))
        self.assertIn(light_subtle, opaque_colors(hint_icon))
        self.assertIn(TOKENS["switch_on"], opaque_colors(switch))

        apply_studio_theme(self.app, "teal", high_contrast=True, dark=True)
        refresh_widget_tree_theme(window)
        flush(self.app)

        dark_subtle = TOKENS["text_subtle"]
        self.assertNotEqual(dark_subtle, light_subtle)
        self.assertEqual(hint_icon.icon_color, dark_subtle)
        self.assertIn(dark_subtle, opaque_colors(folder_btn))
        self.assertIn(dark_subtle, opaque_colors(hint_icon))
        self.assertIn(TOKENS["switch_on"], opaque_colors(switch))
        self.assertIn(TOKENS["separator"], opaque_colors(separator))
        # Focus, cursor, selection, and scroll position survive the live theme refresh untouched.
        self.assertIs(self.app.focusWidget(), field)
        self.assertEqual(field.cursorPosition(), 5)
        self.assertEqual(field.selectedText(), "lpha")
        self.assertEqual(scroll.verticalScrollBar().value(), 80)


class StudioIconTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_the_bundled_icons_are_up_to_date(self):
        self.assertEqual(load_update_icons().check(), [])

    def test_every_icon_the_code_names_is_bundled(self):
        bundled = {path.stem for path in LUCIDE_DIR.glob("*.svg")}
        pattern = re.compile(
            r'(?:studio_icon|IconLabel|icon_button)\(\s*"([a-z0-9-]+)"|\bicon="([a-z0-9-]+)"'
        )
        named = set()
        for path in SRC.rglob("*.py"):
            for match in pattern.finditer(path.read_text(encoding="utf-8", errors="replace")):
                named.add(match.group(1) or match.group(2))
        self.assertTrue(named)
        self.assertEqual(sorted(named - bundled), [])

    def test_an_icon_draws_in_the_colour_asked_for_at_the_screens_pixel_ratio(self):
        icon = studio_icon("x", "#ff0000", "#00ff00")
        normal = icon.pixmap(QSize(24, 24), 2.0)
        self.assertEqual(normal.devicePixelRatio(), 2.0)
        self.assertEqual((normal.width(), normal.height()), (48, 48))

        def colours(pixmap):
            image = pixmap.toImage()
            return {image.pixelColor(x, y).name()
                    for x in range(image.width()) for y in range(image.height())
                    if image.pixelColor(x, y).alpha() == 255}

        self.assertIn("#ff0000", colours(normal))
        disabled = icon.pixmap(QSize(24, 24), 2.0, QIcon.Mode.Disabled)
        self.assertIn("#00ff00", colours(disabled))
        self.assertNotIn("#ff0000", colours(disabled))

    def test_current_colour_is_written_into_the_svg(self):
        text = icon_svg("check")
        self.assertIn('stroke="currentColor"', text)
        self.assertNotIn("currentColor", coloured_svg(text, "#123456"))
        self.assertIn('stroke="#123456"', coloured_svg(text, "#123456"))

    def test_a_missing_icon_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            icon_svg("no-such-icon")

    def test_dynamic_studio_icon_resolves_tokens_on_paint_and_keeps_explicit_hex_static(self):
        self.addCleanup(set_theme_color, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)
        set_theme_color("purple", high_contrast=False, dark=False)

        def opaque_colors(pixmap):
            image = pixmap.toImage()
            return {
                image.pixelColor(x, y).name()
                for x in range(image.width())
                for y in range(image.height())
                if image.pixelColor(x, y).alpha() == 255
            }

        default_icon = studio_icon("folder-open")
        token_icon = studio_icon("check", "accent", "text_muted")
        kw_token_icon = studio_icon("palette", color_token="primary", disabled_token="text_disabled")
        static_icon = studio_icon("x", "#ff0000", "#00ff00")

        # Light Purple
        light_subtle, light_disabled = TOKENS["text_subtle"], TOKENS["text_disabled"]
        light_accent, light_muted = TOKENS["accent"], TOKENS["text_muted"]
        self.assertIn(light_subtle, opaque_colors(default_icon.pixmap(QSize(24, 24), 2.0)))
        self.assertIn(light_disabled, opaque_colors(default_icon.pixmap(QSize(24, 24), 2.0, QIcon.Mode.Disabled)))
        self.assertIn(light_accent, opaque_colors(token_icon.pixmap(QSize(24, 24), 2.0)))
        self.assertIn(light_muted, opaque_colors(token_icon.pixmap(QSize(24, 24), 2.0, QIcon.Mode.Disabled)))
        self.assertIn(TOKENS["primary"], opaque_colors(kw_token_icon.pixmap(QSize(24, 24), 2.0)))
        self.assertIn("#ff0000", opaque_colors(static_icon.pixmap(QSize(24, 24), 2.0)))

        # Switch live to Dark Teal: dynamic icons update immediately without recreating the QIcon!
        set_theme_color("teal", high_contrast=False, dark=True)
        dark_subtle, dark_disabled = TOKENS["text_subtle"], TOKENS["text_disabled"]
        dark_accent, dark_muted = TOKENS["accent"], TOKENS["text_muted"]
        self.assertNotEqual(dark_subtle, light_subtle)
        self.assertIn(dark_subtle, opaque_colors(default_icon.pixmap(QSize(24, 24), 2.0)))
        self.assertIn(dark_disabled, opaque_colors(default_icon.pixmap(QSize(24, 24), 2.0, QIcon.Mode.Disabled)))
        self.assertIn(dark_accent, opaque_colors(token_icon.pixmap(QSize(24, 24), 2.0)))
        self.assertIn(dark_muted, opaque_colors(token_icon.pixmap(QSize(24, 24), 2.0, QIcon.Mode.Disabled)))
        self.assertIn(TOKENS["primary"], opaque_colors(kw_token_icon.pixmap(QSize(24, 24), 2.0)))
        # Explicit hex icon stays unchanged.
        self.assertIn("#ff0000", opaque_colors(static_icon.pixmap(QSize(24, 24), 2.0)))
        self.assertIn("#00ff00", opaque_colors(static_icon.pixmap(QSize(24, 24), 2.0, QIcon.Mode.Disabled)))

        # Renderer cache reuses (name, resolved_hex) entries across icons and repaints.
        self.assertIn(("folder-open", light_subtle), Studio_Theme._SVG_RENDERERS)
        self.assertIn(("folder-open", dark_subtle), Studio_Theme._SVG_RENDERERS)
        cached = Studio_Theme._SVG_RENDERERS[("folder-open", dark_subtle)]
        engine = StudioIconEngine("folder-open")
        cloned = engine.clone()
        self.assertIs(cloned._renderer(QIcon.Mode.Normal), cached)
        set_theme_color("green", high_contrast=False, dark=False)
        self.assertEqual(cloned.resolved_color(QIcon.Mode.Normal), TOKENS["text_subtle"])
        with self.assertRaises(KeyError):
            studio_icon("check", color_token="not_a_token")

    def test_icon_label_tracks_dynamic_tokens_and_explicit_hex(self):
        self.addCleanup(set_theme_color, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)
        set_theme_color("purple", high_contrast=False, dark=False)
        dynamic_label = IconLabel("info")
        token_label = IconLabel("check", color_token="danger")
        static_label = IconLabel("x", color="#123456")
        self.addCleanup(dynamic_label.deleteLater)
        self.addCleanup(token_label.deleteLater)
        self.addCleanup(static_label.deleteLater)

        self.assertEqual(dynamic_label.icon_color, TOKENS["text_subtle"])
        self.assertEqual(token_label.icon_color, TOKENS["danger"])
        self.assertEqual(static_label.icon_color, "#123456")

        set_theme_color("teal", high_contrast=True, dark=True)
        self.assertEqual(dynamic_label.icon_color, TOKENS["text_subtle"])
        self.assertEqual(token_label.icon_color, TOKENS["danger"])
        self.assertEqual(static_label.icon_color, "#123456")


if __name__ == "__main__":
    unittest.main()
