# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The theme colours: their shades, the colour switch, and redrawing a window in a colour.

A theme colour is a family: every shade has a fixed depth, and the family
gives only the hue, except Black, the look before the theme colours. Config,
VR Config and Tools each keep their own colour in app_settings.json, chosen
with a circle at the end of the language row that opens a palette; choosing
one saves it and redraws that window in it at once, keeping everything it
shows. The Viewer takes Config's colour when it starts.

High contrast mode is one setting for every window (HIGH_CONTRAST), turned on
and off with a button before the circle. It darkens field edges, switches that
are off, scroll handles and red text; the window where it is switched redraws
at once, and the Viewer takes it, with its pages, when it starts.
"""

import ast
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import QPoint, Qt  # noqa: E402
import shiboken6  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox, QFrame, QTextBrowser, QVBoxLayout, QWidget  # noqa: E402

from desktop import Desktop_App  # noqa: E402
from desktop.Desktop_App import (  # noqa: E402
    APPEARANCE_MODES,
    APPEARANCE_MODE_SETTING,
    CONFIG_THEME_SETTING,
    DEFAULT_APPEARANCE_MODE,
    HIGH_CONTRAST_SETTING,
    TOOLS_THEME_SETTING,
    AppearanceButton,
    AppearancePopup,
    HighContrastButton,
    ThemeColorButton,
    ThemeColorPalette,
    apply_saved_theme,
    apply_window_titlebar_theme,
    choose_appearance_mode,
    choose_high_contrast,
    choose_theme_color,
    configured_appearance_mode,
    configured_high_contrast,
    configured_theme_color,
    install_appearance_watcher,
    redraw_in_appearance_mode,
    redraw_in_high_contrast,
    redraw_in_theme_color,
    resolved_dark_mode,
    sync_app_color_scheme,
    system_prefers_dark,
    theme_color_name,
    theme_swatch,
)
from desktop.Studio_Theme import (  # noqa: E402
    ACCENT_SHADES,
    BLACK_ACCENTS,
    HIGH_CONTRAST_SHADES,
    HIGH_CONTRAST_TINTS,
    HIGH_CONTRAST_TINTS_DARK,
    NEUTRAL_SHADES,
    TINTED_SHADES_DARK,
    DEFAULT_THEME_COLOR,
    THEME_COLORS,
    TOKENS,
    apply_studio_theme,
    high_contrast,
    icon_svg,
    is_dark,
    page_tokens,
    qss_icon_path,
    set_theme_color,
    studio_stylesheet,
    theme_color,
    theme_tokens,
    tinted_tokens,
    web_page_properties,
    web_theme_css,
)
from desktop.Theme_Colors import scroll_bar_rules, shade_set  # noqa: E402
from utilities.App_Settings import read_app_settings  # noqa: E402
from tests.theme_fixture import apply_theme_for_class, contrast  # noqa: E402


def flush(app):
    for _ in range(4):
        app.processEvents()


def oklab_lightness(color):
    """The OKLab lightness of a #rrggbb colour."""
    channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s


class ThemeColorShadeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_theme_color, theme_color())

    def test_every_colour_keeps_the_contrast_of_the_look_before(self):
        for color in THEME_COLORS:
            tokens = theme_tokens(color)
            with self.subTest(color=color):
                self.assertGreaterEqual(contrast(tokens["primary"], tokens["primary_text"]), 4.5)
                self.assertGreaterEqual(contrast(tokens["accent"], "#ffffff"), 4.5)
                self.assertGreaterEqual(contrast(tokens["text_subtle"], "#ffffff"), 4.5)
                self.assertGreaterEqual(contrast(tokens["text_muted"], tokens["surface_muted"]), 4.5)
                self.assertGreaterEqual(contrast(tokens["text"], "#ffffff"), 15)
                # The Viewer's hidden-node count, text on its white canvas.
                self.assertGreaterEqual(contrast(tokens["accent_text"], "#ffffff"), 7)
                dark = page_tokens(color, dark=True)
                self.assertGreaterEqual(contrast(dark["primary"], dark["primary_text"]), 4.5)
                self.assertGreaterEqual(contrast(dark["text_subtle"], dark["surface"]), 4.5)

    def test_every_colour_has_the_same_tokens(self):
        for color in THEME_COLORS:
            with self.subTest(color=color):
                self.assertEqual(theme_tokens(color).keys(), theme_tokens(DEFAULT_THEME_COLOR).keys())
                self.assertEqual(page_tokens(color).keys(), page_tokens(DEFAULT_THEME_COLOR).keys())
                self.assertEqual(page_tokens(color, dark=True).keys(),
                                 page_tokens(DEFAULT_THEME_COLOR, dark=True).keys())

    def test_only_the_accents_take_the_colour(self):
        # Borders, icons, greyed-out fields and the rest are the same greys in every colour.
        for color in THEME_COLORS:
            with self.subTest(color=color):
                tokens = theme_tokens(color)
                self.assertEqual({token: tokens[token] for token in NEUTRAL_SHADES["light"]},
                                 NEUTRAL_SHADES["light"])
                dark = page_tokens(color, dark=True)
                self.assertEqual({token: dark[token] for token in NEUTRAL_SHADES["dark_page"]},
                                 NEUTRAL_SHADES["dark_page"])
        self.assertEqual(set(ACCENT_SHADES["light"]), {
            "primary", "primary_hover", "primary_pressed", "primary_text", "primary_focus",
            "accent", "accent_soft", "switch_on", "switch_on_hover", "track", "tint", "tint_hover",
            "histogram", "separator", "accent_text",
        })
        self.assertEqual(theme_tokens("teal")["text_subtle"], "#71717a")
        self.assertEqual(theme_tokens("teal")["field_border"], "#dcdce0")
        # The lines between sections are thicker than a card's 1 px hairline.
        self.assertGreaterEqual(theme_tokens("teal")["separator_thickness"], 2)
        self.assertIn(f"max-height: {TOKENS['separator_thickness']}px", studio_stylesheet())

    def test_purple_keeps_the_first_accent_and_black_has_no_colour(self):
        self.assertEqual(theme_tokens("purple")["accent"], "#5b5bd6")
        self.assertEqual(theme_tokens("purple")["primary"], "#5b5bd6")
        black = theme_tokens("black")
        expected = {"window": "#fafafa", "track": "#efeff1", "border": "#e4e4e7", "text_subtle": "#71717a",
                    "primary": "#18181b", "primary_text": "#fafafa", "accent": "#52525b",
                    "accent_soft": "#e4e4e7", "switch_on": "#18181b", "tooltip": "#18181b",
                    "separator": "#d4d4d8", "accent_text": "#52525b"}
        self.assertEqual({token: black[token] for token in expected}, expected)
        self.assertEqual(web_page_properties("black", dark=True)["--primary"], "#fafafa")
        # Every colour Black uses, on the page too, is a grey: red, green and blue equal or nearly.
        colours = list(black.values()) + list(page_tokens("black").values()) \
            + list(page_tokens("black", dark=True).values())
        for colour in colours:
            if isinstance(colour, str) and colour.startswith("#") and colour not in (
                    black["success"], black["warning"], black["danger"]):
                channels = [int(colour[index:index + 2], 16) for index in (1, 3, 5)]
                self.assertLessEqual(max(channels) - min(channels), 12, colour)

    def test_a_colour_family_changes_the_hue_not_the_depth(self):
        # Equal accents of two families differ, at the same OKLCH lightness.
        purple, teal = theme_tokens("purple"), theme_tokens("teal")
        for token in ("primary", "primary_focus", "accent", "accent_soft", "switch_on", "track", "tint",
                      "separator", "accent_text"):
            with self.subTest(token=token):
                self.assertNotEqual(purple[token], teal[token])
                self.assertAlmostEqual(oklab_lightness(purple[token]), oklab_lightness(teal[token]),
                                       delta=0.005)

    def test_setting_a_colour_changes_the_tokens_in_place(self):
        tokens = TOKENS
        set_theme_color("green")
        self.assertIs(TOKENS, tokens)
        self.assertEqual(theme_color(), "green")
        self.assertEqual(TOKENS["primary"], theme_tokens("green")["primary"])
        with self.assertRaisesRegex(ValueError, "no theme colour named 'mauve'"):
            set_theme_color("mauve")
        self.assertEqual(theme_color(), "green")

    def test_the_colour_maths_is_one_qt_free_module_studio_theme_and_the_splash_share(self):
        from desktop import Studio_Theme, Theme_Colors

        names = ("THEME_COLORS", "DEFAULT_THEME_COLOR", "ACCENT_CHROMA", "NEUTRAL_SHADES", "ACCENT_SHADES",
                 "BLACK_ACCENTS", "oklch_hex", "shade_set", "scroll_bar_rules")
        studio = ast.parse(Path(Studio_Theme.__file__).read_text(encoding="utf-8"))
        defined = {node.name for node in studio.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        defined |= {target.id for node in studio.body if isinstance(node, ast.Assign)
                    for target in node.targets if isinstance(target, ast.Name)}
        for name in names:
            with self.subTest(name=name):
                self.assertIs(getattr(Studio_Theme, name), getattr(Theme_Colors, name))
                self.assertNotIn(name, defined)  # one copy: Studio_Theme imports it
        # The module needs nothing but the standard library: the splash imports it before Qt has more than its core.
        tree = ast.parse(Path(Theme_Colors.__file__).read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertEqual(imported, {"__future__", "math"})

    def test_the_windows_tokens_and_the_pages_are_drawn_from_the_shared_sets(self):
        from desktop import Theme_Colors

        for color in THEME_COLORS:
            with self.subTest(color=color):
                light = Theme_Colors.shade_set("light", color)
                self.assertEqual({name: theme_tokens(color)[name] for name in light}, light)
                self.assertEqual(page_tokens(color, dark=True), Theme_Colors.shade_set("dark_page", color))
                self.assertEqual(page_tokens(color), {**light, **Theme_Colors.shade_set("light_page", color)})
        with self.assertRaisesRegex(ValueError, "no theme colour named 'mauve'"):
            Theme_Colors.shade_set("light", "mauve")

    def test_every_colour_has_its_stylesheet_arrows(self):
        for color in THEME_COLORS:
            tokens = theme_tokens(color)
            for token in ("text_subtle", "text_disabled"):
                with self.subTest(color=color, token=token):
                    self.assertTrue(qss_icon_path("chevron-down", token, tokens).is_file())
            self.assertIn(tokens["primary"], studio_stylesheet(tokens))

    def test_the_scroll_bar_rules_are_in_the_windows_stylesheet_once_in_every_colour(self):
        for color in THEME_COLORS:
            tokens = theme_tokens(color)
            sheet = studio_stylesheet(tokens)
            with self.subTest(color=color):
                # The handle is the "scroll" token and, under the mouse, "scroll_hover"; the text is written once, here.
                self.assertEqual(sheet.count(scroll_bar_rules(tokens["scroll"], tokens["scroll_hover"])), 1)
                self.assertEqual(sheet.count("QScrollBar::handle"), 4)
                self.assertEqual(sheet.count("QAbstractScrollArea::corner"), 1)

    def test_the_scroll_bar_rules_draw_the_handle_and_its_hover_in_the_colours_given_light_and_dark(self):
        template = scroll_bar_rules("HANDLE", "HOVER")
        for kind in ("light", "dark_page"):
            for color in THEME_COLORS:
                tokens = shade_set(kind, color)
                rules = scroll_bar_rules(tokens["scroll"], tokens["text_disabled"])
                with self.subTest(kind=kind, color=color):
                    # Only the four handle rules carry a colour; everything else is the same text in every theme.
                    self.assertEqual(rules, template.replace("HANDLE", tokens["scroll"]).replace("HOVER", tokens["text_disabled"]))
                    self.assertEqual(template.count("HANDLE"), 2)
                    self.assertEqual(template.count("HOVER"), 2)
                    self.assertIn(f"QScrollBar::handle:vertical {{ background: {tokens['scroll']}; ", rules)
                    self.assertIn(f"QScrollBar::handle:horizontal {{ background: {tokens['scroll']}; ", rules)
                    self.assertIn(f"QScrollBar::handle:vertical:hover {{ background: {tokens['text_disabled']}; }}", rules)
                    self.assertIn(f"QScrollBar::handle:horizontal:hover {{ background: {tokens['text_disabled']}; }}", rules)

    def test_the_hover_the_windows_draw_is_the_pages_scroll_hover_in_light_and_dark(self):
        self.addCleanup(set_theme_color, DEFAULT_THEME_COLOR, high_contrast=False)
        for color in THEME_COLORS:
            with self.subTest(color=color):
                # The windows and the light pages share one scroll_hover, the disabled text's grey; so does dark mode.
                self.assertEqual(theme_tokens(color)["scroll_hover"], page_tokens(color)["scroll_hover"])
                self.assertEqual(shade_set("light", color)["scroll_hover"], shade_set("light", color)["text_disabled"])
                self.assertEqual(shade_set("dark_page", color)["text_disabled"], shade_set("dark_page", color)["scroll_hover"])
                self.assertEqual(shade_set("dark_page", color)["scroll"], "#3f3f46")
                # The help pane in Tools draws its handle's hover as before: in the tint of the disabled text.
                set_theme_color(color, high_contrast=False)
                self.assertEqual(tinted_tokens()["scroll_hover"], tinted_tokens()["text_disabled"])

    def test_each_colour_has_a_name(self):
        names = [theme_color_name(color) for color in THEME_COLORS]
        self.assertEqual(names, ["Purple", "Blue", "Teal", "Green", "Orange", "Red", "Pink", "Black"])


class ComboPopupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def test_a_dropdown_shows_every_entry_without_scrolling(self):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        layout = QVBoxLayout(host)
        combos = []
        for count in (2, 3, 6):
            combo = QComboBox()
            combo.addItems([f"entry {index}" for index in range(count)])
            layout.addWidget(combo)
            combos.append(combo)
        host.move(200, 200)
        host.show()
        flush(self.app)
        for combo in combos:
            with self.subTest(entries=combo.count()):
                combo.showPopup()
                flush(self.app)
                view = combo.view()
                popup = view.window()
                rows = sum(view.visualRect(combo.model().index(row, 0)).height()
                           for row in range(combo.count()))
                self.assertGreaterEqual(view.viewport().height(), rows)
                self.assertEqual(view.verticalScrollBar().maximum(), 0)
                # The list opens below its field.
                self.assertGreaterEqual(popup.geometry().top(),
                                        combo.mapToGlobal(QPoint(0, combo.height())).y() - 1)
                # Fusion's own popup showed a scroll arrow; the list makes none.
                scrollers = [child for child in popup.findChildren(QWidget)
                             if shiboken6.isValid(child)
                             and "Scroller" in child.metaObject().className() and child.isVisible()]
                self.assertEqual(scrollers, [])
                combo.hidePopup()
                flush(self.app)


class ThemeColorSwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = Path(folder.name) / "app_settings.json"
        patcher = mock.patch.dict(os.environ, {"SSN_APP_SETTINGS_PATH": str(self.settings)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.host = QWidget()
        self.addCleanup(self.host.deleteLater)
        self.host.setGeometry(300, 300, 400, 200)

    def button(self, color=None):
        button = ThemeColorButton(CONFIG_THEME_SETTING, self.host, color=color)
        button.move(300, 150)
        self.host.show()
        flush(self.app)
        return button

    def test_the_saved_colour_is_read_with_a_default(self):
        self.assertEqual(configured_theme_color(CONFIG_THEME_SETTING), DEFAULT_THEME_COLOR)
        self.assertEqual(configured_theme_color(CONFIG_THEME_SETTING, {"CONFIG_THEME_COLOR": "teal"}), "teal")
        self.assertEqual(configured_theme_color(TOOLS_THEME_SETTING, {"CONFIG_THEME_COLOR": "teal"}),
                         DEFAULT_THEME_COLOR)
        with mock.patch.object(Desktop_App, "_warn_once") as warn:
            self.assertEqual(configured_theme_color(CONFIG_THEME_SETTING, {"CONFIG_THEME_COLOR": "mauve"}),
                             DEFAULT_THEME_COLOR)
        warn.assert_called_once()
        self.settings.write_text("{not json", encoding="utf-8")
        with mock.patch.object(Desktop_App, "_warn_once") as warn:
            self.assertEqual(configured_theme_color(CONFIG_THEME_SETTING), DEFAULT_THEME_COLOR)
        warn.assert_called_once()

    def test_the_circle_names_its_colour_and_starts_at_the_saved_one(self):
        self.settings.write_text('{"CONFIG_THEME_COLOR": "orange"}', encoding="utf-8")
        button = self.button()
        self.assertEqual(button.color(), "orange")
        self.assertEqual(button.toolTip(), "Theme color: Orange")
        self.assertEqual(button.accessibleName(), "Theme color: Orange")
        self.assertEqual(button.text(), "")

    def test_a_click_opens_the_palette_above_the_circle(self):
        button = self.button("blue")
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        flush(self.app)
        popup = button.palette_popup
        self.assertIsInstance(popup, ThemeColorPalette)
        self.assertTrue(popup.isVisible())
        self.assertEqual(popup.colors, list(THEME_COLORS))
        self.assertEqual(popup.colors[popup.hovered], "blue")
        card = popup.card_rect().translated(popup.mapToGlobal(QPoint(0, 0)).toPointF())
        circle = button.mapToGlobal(QPoint(0, 0))
        self.assertLessEqual(card.bottom(), circle.y())
        self.assertAlmostEqual(card.right(), circle.x() + button.width(), delta=1)
        popup.close()

    def test_the_arrow_keys_and_enter_choose_a_colour(self):
        button = self.button("purple")
        chosen = []
        button.color_chosen.connect(chosen.append)
        popup = button.open_palette()
        flush(self.app)
        QTest.keyClick(popup, Qt.Key.Key_Right)
        QTest.keyClick(popup, Qt.Key.Key_Right)
        QTest.keyClick(popup, Qt.Key.Key_Left)
        self.assertEqual(popup.colors[popup.hovered], "blue")
        QTest.keyClick(popup, Qt.Key.Key_Return)
        self.assertEqual(chosen, ["blue"])
        self.assertFalse(popup.isVisible())

    def test_a_click_on_a_circle_chooses_it_and_escape_chooses_nothing(self):
        button = self.button("purple")
        chosen = []
        button.color_chosen.connect(chosen.append)
        popup = button.open_palette()
        flush(self.app)
        QTest.keyClick(popup, Qt.Key.Key_Escape)
        self.assertFalse(popup.isVisible())
        self.assertEqual(chosen, [])
        popup = button.open_palette()
        flush(self.app)
        black = popup.colors.index("black")
        QTest.mouseClick(popup, Qt.MouseButton.LeftButton, pos=popup.swatch_rect(black).center().toPoint())
        self.assertEqual(chosen, ["black"])

    def test_the_language_row_ends_in_the_circle(self):
        selector = Desktop_App.LanguageSelector(self.host)
        button = ThemeColorButton(CONFIG_THEME_SETTING, self.host)
        row = Desktop_App.language_selector_row(selector, button)
        widgets = [row.itemAt(index).widget() for index in range(row.count())]
        widgets = [widget for widget in widgets if widget is not None]
        self.assertEqual(widgets[-2:], [selector, button])


class WindowThemeColorTests(unittest.TestCase):
    """Config and Tools: the circle, and a redraw in the chosen colour."""

    @classmethod
    def setUpClass(cls):
        from tests.config_gui_loader import load_config_namespace

        cls.app = QApplication.instance() or QApplication([])
        cls.namespace = load_config_namespace()
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = Path(folder.name) / "app_settings.json"
        patcher = mock.patch.dict(os.environ, {"SSN_APP_SETTINGS_PATH": str(self.settings)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(apply_studio_theme, self.app, DEFAULT_THEME_COLOR)

    def track(self, window):
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        return window

    def open_config(self):
        from tests.config_gui_loader import open_config_window

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        window = self.track(open_config_window(self.namespace["ConfigGUI"], folder.name))
        window.show()
        flush(self.app)
        return window

    def open_tools(self):
        import EMAPSSN_Tools
        from tests.tools_gui_fixtures import isolated_tools_project

        isolated_tools_project(self)
        patcher = mock.patch("EMAPSSN_Tools.ResponsiveTextBrowser", QTextBrowser)
        patcher.start()
        self.addCleanup(patcher.stop)
        window = self.track(EMAPSSN_Tools.ToolsGUI())
        window.show()
        flush(self.app)
        return window

    def test_the_circle_sits_after_the_language_dropdown(self):
        for window in (self.open_config(), self.open_tools()):
            with self.subTest(window=type(window).__name__):
                switch, language = window.theme_switch, window.language_selector
                self.assertEqual(switch.color(), theme_color())
                self.assertGreater(switch.mapTo(window, QPoint(0, 0)).x(),
                                   language.mapTo(window, QPoint(language.width(), 0)).x())
                self.assertAlmostEqual(switch.mapTo(window, switch.rect().center()).y(),
                                       language.mapTo(window, language.rect().center()).y(), delta=1)

    def test_choosing_a_colour_saves_it_for_config_and_redraws_keeping_the_fields(self):
        window = self.open_config()
        # The lines between sections take a light shade of the colour, not the cards' grey hairline.
        purple = theme_tokens(DEFAULT_THEME_COLOR)["separator"]
        self.assertNotEqual(purple, theme_tokens(DEFAULT_THEME_COLOR)["border"])
        self.assertEqual(self.section_line_colours(window), {purple})
        window.inputs["ALIGNMENT_REFERENCE"].setText("REF_7")
        window.tabs.setCurrentIndex(1)
        with mock.patch.object(self.namespace["ConfigGUI"], "_read_custom_settings", return_value={}):
            window.theme_switch.color_chosen.emit("teal")
        self.assertEqual(read_app_settings(), {"CONFIG_THEME_COLOR": "teal"})
        self.assertFalse(window.isVisible())
        replacement = self.track(Desktop_App._redrawn_windows[-1])
        self.assertIsNot(replacement, window)
        self.assertEqual(theme_color(), "teal")
        self.assertEqual(replacement.theme_switch.color(), "teal")
        self.assertEqual(replacement.inputs["ALIGNMENT_REFERENCE"].text(), "REF_7")
        self.assertEqual(replacement.tabs.currentIndex(), 1)
        self.assertIn(theme_tokens("teal")["primary"], self.app.styleSheet())
        self.assertEqual(self.section_line_colours(replacement), {theme_tokens("teal")["separator"]})

    def test_tools_keeps_its_own_colour(self):
        window = self.open_tools()
        window.theme_switch.color_chosen.emit("green")
        self.assertEqual(read_app_settings(), {"TOOLS_THEME_COLOR": "green"})
        replacement = self.track(Desktop_App._redrawn_windows[-1])
        self.assertEqual(replacement.theme_switch.color(), "green")
        self.assertEqual(replacement.theme_switch.theme_setting, TOOLS_THEME_SETTING)
        self.assertEqual(self.section_line_colours(replacement), {theme_tokens("green")["separator"]})

    def section_line_colours(self, window):
        """The colours of the lines between the window's shown sections (the "separator" role)."""
        flush(self.app)
        lines = [frame for frame in window.findChildren(QFrame)
                 if frame.property("role") == "separator" and frame.isVisible()]
        self.assertTrue(lines, f"{type(window).__name__} shows no section line")
        colours = set()
        for line in lines:
            # As thick as the theme's separator_thickness, drawn in the colour all the way through.
            self.assertEqual(line.height(), TOKENS["separator_thickness"], line.objectName())
            image = line.grab().toImage()
            colours |= {image.pixelColor(image.width() // 2, y).name() for y in range(image.height())}
        return colours

    def test_the_same_colour_needs_no_redraw(self):
        window = self.open_config()
        self.assertIs(window.switch_theme_color(theme_color()), window)
        self.assertTrue(window.isVisible())

    def test_a_colour_that_cannot_be_saved_changes_nothing(self):
        window = self.open_config()
        self.settings.write_text("{not json", encoding="utf-8")
        with mock.patch.object(Desktop_App.QMessageBox, "critical") as critical:
            self.assertIs(choose_theme_color(window, "red"), window)
        critical.assert_called_once()
        self.assertTrue(window.isVisible())
        self.assertEqual(theme_color(), DEFAULT_THEME_COLOR)
        self.assertEqual(self.settings.read_text(encoding="utf-8"), "{not json")

    def test_a_redraw_that_fails_keeps_the_window_and_its_colour(self):
        window = self.open_config()

        def broken():
            raise RuntimeError("cannot build")

        with self.assertRaisesRegex(RuntimeError, "cannot build"):
            redraw_in_theme_color(window, "pink", broken)
        self.assertTrue(window.isVisible())
        self.assertEqual(theme_color(), DEFAULT_THEME_COLOR)
        self.assertNotIn(theme_tokens("pink")["primary"], self.app.styleSheet())


class StartupThemeColorTests(unittest.TestCase):
    """Each window starts in its own saved colour and the saved high contrast mode; the Viewer in Config's colour."""

    def test_each_window_starts_in_its_colour(self):
        for script, setting in (("EMAPSSN_Config.py", "CONFIG_THEME_SETTING"),
                                ("EMAPSSN_Tools.py", "TOOLS_THEME_SETTING"),
                                ("EMAPSSN_Viewer.py", "CONFIG_THEME_SETTING")):
            with self.subTest(script=script):
                source = (SRC / script).read_text(encoding="utf-8")
                calls = [ast.unparse(node) for node in ast.walk(ast.parse(source))
                         if isinstance(node, ast.Call) and ast.unparse(node.func) == "apply_saved_theme"]
                self.assertEqual(len(calls), 1, calls)
                self.assertTrue(calls[0].endswith(f", {setting})"), calls[0])
                self.assertNotIn("apply_studio_theme(", source)

    def test_the_colour_and_the_mode_come_from_one_reading_of_the_settings(self):
        app = QApplication.instance() or QApplication([])
        apply_theme_for_class(type(self), app)
        self.addCleanup(apply_studio_theme, app, DEFAULT_THEME_COLOR, high_contrast=False)
        with mock.patch.object(Desktop_App, "read_app_settings",
                               return_value={"CONFIG_THEME_COLOR": "teal", "HIGH_CONTRAST": True}) as read:
            apply_saved_theme(app, CONFIG_THEME_SETTING)
        read.assert_called_once_with()
        self.assertEqual((theme_color(), high_contrast()), ("teal", True))
        self.assertIn(HIGH_CONTRAST_SHADES["light"]["field_border"], app.styleSheet())
        apply_saved_theme(app, TOOLS_THEME_SETTING, {})
        self.assertEqual((theme_color(), high_contrast()), (DEFAULT_THEME_COLOR, False))
        self.assertNotIn(HIGH_CONTRAST_SHADES["light"]["field_border"], app.styleSheet())


class HighContrastShadeTests(unittest.TestCase):
    """High contrast mode's greys: edges 3:1 or more in every colour, light and dark, and nothing else changed."""

    def tearDown(self):
        set_theme_color(DEFAULT_THEME_COLOR, high_contrast=False)

    def test_off_is_the_look_as_it_was(self):
        self.assertFalse(high_contrast())
        for color in THEME_COLORS:
            with self.subTest(color=color):
                self.assertEqual(theme_tokens(color), theme_tokens(color, high_contrast=False))
                for kind in ("light", "light_page", "dark_page"):
                    self.assertEqual(shade_set(kind, color), shade_set(kind, color, high_contrast=False))

    def test_only_the_edges_switches_scroll_handles_and_red_change(self):
        for color in THEME_COLORS:
            for kind in ("light", "light_page", "dark_page"):
                normal, high = shade_set(kind, color), shade_set(kind, color, high_contrast=True)
                with self.subTest(color=color, kind=kind):
                    self.assertEqual(set(high), set(normal))
                    self.assertEqual({name for name in normal if normal[name] != high[name]},
                                     set(HIGH_CONTRAST_SHADES[kind]))

    def test_edges_switches_and_scroll_handles_stand_out_three_to_one_in_every_colour(self):
        for color in THEME_COLORS:
            light = page_tokens(color, high_contrast=True)
            dark = page_tokens(color, dark=True, high_contrast=True)
            with self.subTest(color=color):
                for background in (light["surface"], light["window"], light["surface_muted"]):
                    self.assertGreaterEqual(contrast(light["field_border"], background), 3)
                self.assertGreaterEqual(contrast(light["switch_off"], light["switch_thumb"]), 3)
                self.assertGreaterEqual(contrast(light["switch_off"], light["surface"]), 3)
                self.assertGreaterEqual(contrast(light["scroll"], light["window"]), 3)
                for background in (dark["surface"], dark["window"], dark["surface_muted"]):
                    self.assertGreaterEqual(contrast(dark["field_border"], background), 3)
                self.assertGreaterEqual(contrast(dark["switch_off"], dark["switch_thumb"]), 3)
                self.assertGreaterEqual(contrast(dark["switch_off"], dark["surface"]), 3)
                self.assertGreaterEqual(contrast(dark["scroll"], dark["surface"]), 3)
                # Red text on white and on the pages' light danger tint.
                self.assertGreaterEqual(contrast(light["danger"], "#ffffff"), 4.5)
                self.assertGreaterEqual(contrast(light["danger"], "#fef2f2"), 4.5)
                # Under the mouse, each stands out further still.
                for tokens in (light, dark):
                    for rest, hover in (("field_border", "field_border_hover"), ("switch_off", "switch_off_hover"),
                                        ("scroll", "scroll_hover")):
                        self.assertGreater(contrast(tokens[hover], tokens["surface"]),
                                           contrast(tokens[rest], tokens["surface"]))

    def test_the_windows_stylesheet_draws_the_darker_greys(self):
        for color in THEME_COLORS:
            tokens = theme_tokens(color, high_contrast=True)
            sheet = studio_stylesheet(tokens)
            with self.subTest(color=color):
                self.assertEqual(sheet.count(scroll_bar_rules(tokens["scroll"], tokens["scroll_hover"])), 1)
                self.assertIn(tokens["field_border"], sheet)
                self.assertNotIn(theme_tokens(color)["field_border"], sheet)

    def test_the_help_pane_of_tools_takes_a_darker_handle_in_its_tint(self):
        self.assertEqual(set(HIGH_CONTRAST_TINTS), {"scroll", "scroll_hover"})
        for color in THEME_COLORS:
            with self.subTest(color=color):
                set_theme_color(color, high_contrast=False)
                normal = tinted_tokens()
                set_theme_color(color, high_contrast=True)
                tinted = tinted_tokens()
                self.assertGreaterEqual(contrast(tinted["scroll"], tinted["surface"]), 3)
                self.assertGreater(contrast(tinted["scroll"], tinted["surface"]), contrast(normal["scroll"], normal["surface"]))
                self.assertGreater(contrast(tinted["scroll_hover"], tinted["surface"]),
                                   contrast(tinted["scroll"], tinted["surface"]))

    def test_a_colour_keeps_the_mode_and_the_mode_keeps_the_colour(self):
        set_theme_color("teal", high_contrast=True)
        self.assertEqual(TOKENS, theme_tokens("teal", high_contrast=True))
        set_theme_color("green")
        self.assertTrue(high_contrast())
        self.assertEqual(TOKENS, theme_tokens("green", high_contrast=True))
        set_theme_color("green", high_contrast=False)
        self.assertEqual(TOKENS, theme_tokens("green"))

    def test_the_pages_take_the_darker_greys_light_and_dark(self):
        for dark, kind in ((False, "light"), (True, "dark_page")):
            properties = web_page_properties("teal", dark=dark, high_contrast=True)
            with self.subTest(dark=dark):
                for prop, token in (("--field-border", "field_border"), ("--field-border-hover", "field_border_hover"),
                                    ("--switch-off", "switch_off"), ("--switch-off-hover", "switch_off_hover"),
                                    ("--scroll", "scroll"), ("--scroll-hover", "scroll_hover")):
                    self.assertEqual(properties[prop], HIGH_CONTRAST_SHADES[kind][token])
        self.assertNotEqual(web_theme_css("teal", high_contrast=True), web_theme_css("teal", high_contrast=False))
        set_theme_color("teal", high_contrast=True)
        self.assertEqual(web_theme_css(), web_theme_css("teal", high_contrast=True))


class HighContrastButtonTests(unittest.TestCase):
    """The setting and the button that turns it on and off."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = Path(folder.name) / "app_settings.json"
        patcher = mock.patch.dict(os.environ, {"SSN_APP_SETTINGS_PATH": str(self.settings)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.host = QWidget()
        self.addCleanup(self.host.deleteLater)
        self.host.setGeometry(300, 300, 400, 200)
        self.addCleanup(set_theme_color, DEFAULT_THEME_COLOR, high_contrast=False)

    def test_the_saved_mode_is_off_unless_it_is_true(self):
        self.assertFalse(configured_high_contrast())
        self.assertTrue(configured_high_contrast({HIGH_CONTRAST_SETTING: True}))
        self.assertFalse(configured_high_contrast({HIGH_CONTRAST_SETTING: False}))
        with mock.patch.object(Desktop_App, "_warn_once") as warn:
            self.assertFalse(configured_high_contrast({HIGH_CONTRAST_SETTING: "yes"}))
        warn.assert_called_once()
        self.settings.write_text("{not json", encoding="utf-8")
        with mock.patch.object(Desktop_App, "_warn_once") as warn:
            self.assertFalse(configured_high_contrast())
        warn.assert_called_once()

    def test_the_button_shows_the_mode_and_says_what_it_does(self):
        off = HighContrastButton(self.host)
        self.assertFalse(off.isChecked())
        self.assertEqual(off.text(), "")
        self.assertEqual(off.accessibleName(), "High contrast mode")
        self.assertEqual(off.toolTip(),
                         "High contrast mode: off\nOther open windows and the Viewer take it when they next start.")
        set_theme_color(DEFAULT_THEME_COLOR, high_contrast=True)
        on = HighContrastButton(self.host)
        self.assertTrue(on.isChecked())
        self.assertTrue(on.toolTip().startswith("High contrast mode: on\n"))
        self.assertFalse(HighContrastButton(self.host, on=False).isChecked())
        self.assertIn("lucide-contrast", icon_svg("contrast"))

    def test_a_click_or_space_turns_it_over_and_asks_for_the_new_mode(self):
        button = HighContrastButton(self.host)
        button.move(300, 150)
        self.host.show()
        flush(self.app)
        chosen = []
        button.high_contrast_chosen.connect(chosen.append)
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.assertEqual(chosen, [True])
        self.assertTrue(button.isChecked())
        QTest.keyClick(button, Qt.Key.Key_Space)
        self.assertEqual(chosen, [True, False])
        self.assertFalse(button.isChecked())

    def test_while_on_it_sits_on_a_soft_square_of_the_theme_colour(self):
        set_theme_color("teal", high_contrast=False)
        squares = {}
        for on in (False, True):
            image = HighContrastButton(self.host, on=on).grab().toImage()
            ratio = image.devicePixelRatio()
            # Inside the square, left of the icon.
            squares[on] = image.pixelColor(round(3 * ratio), image.height() // 2).name()
        self.assertEqual(squares[True], TOKENS["accent_soft"])
        self.assertNotEqual(squares[False], TOKENS["accent_soft"])

    def test_the_button_sits_between_the_dropdown_and_the_circle(self):
        selector = Desktop_App.LanguageSelector(self.host)
        circle = ThemeColorButton(CONFIG_THEME_SETTING, self.host)
        button = HighContrastButton(self.host)
        row = Desktop_App.language_selector_row(selector, circle, contrast_switch=button)
        widgets = [row.itemAt(index).widget() for index in range(row.count())]
        self.assertEqual([widget for widget in widgets if widget is not None][-3:], [selector, button, circle])


class WindowHighContrastTests(unittest.TestCase):
    """Config and Tools: the button, saving the mode for every window, and a redraw with it."""

    setUpClass = classmethod(WindowThemeColorTests.setUpClass.__func__)
    track = WindowThemeColorTests.track
    open_config = WindowThemeColorTests.open_config
    open_tools = WindowThemeColorTests.open_tools

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = Path(folder.name) / "app_settings.json"
        patcher = mock.patch.dict(os.environ, {"SSN_APP_SETTINGS_PATH": str(self.settings)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(apply_studio_theme, self.app, DEFAULT_THEME_COLOR, high_contrast=False)

    def click(self, window, button):
        with mock.patch.object(self.namespace["ConfigGUI"], "_read_custom_settings", return_value={}):
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        flush(self.app)

    def test_the_button_sits_between_the_language_dropdown_and_the_circle(self):
        for window in (self.open_config(), self.open_tools()):
            with self.subTest(window=type(window).__name__):
                button, language, circle = window.contrast_switch, window.language_selector, window.theme_switch
                self.assertFalse(button.isChecked())

                def left(widget):
                    return widget.mapTo(window, QPoint(0, 0)).x()

                self.assertGreater(left(button), left(language) + language.width())
                self.assertGreater(left(circle), left(button) + button.width())
                self.assertAlmostEqual(button.mapTo(window, button.rect().center()).y(),
                                       circle.mapTo(window, circle.rect().center()).y(), delta=1)

    def test_turning_it_on_saves_it_for_every_window_and_redraws_keeping_the_fields(self):
        self.settings.write_text('{"TOOLS_THEME_COLOR": "green"}', encoding="utf-8")
        window = self.open_config()
        window.inputs["ALIGNMENT_REFERENCE"].setText("REF_7")
        window.tabs.setCurrentIndex(1)
        self.click(window, window.contrast_switch)
        self.assertEqual(read_app_settings(), {"TOOLS_THEME_COLOR": "green", HIGH_CONTRAST_SETTING: True})
        self.assertFalse(window.isVisible())
        replacement = self.track(Desktop_App._redrawn_windows[-1])
        self.assertIsNot(replacement, window)
        self.assertEqual((theme_color(), high_contrast()), (DEFAULT_THEME_COLOR, True))
        self.assertTrue(replacement.contrast_switch.isChecked())
        self.assertEqual(replacement.inputs["ALIGNMENT_REFERENCE"].text(), "REF_7")
        self.assertEqual(replacement.tabs.currentIndex(), 1)
        self.assertIn(HIGH_CONTRAST_SHADES["light"]["field_border"], self.app.styleSheet())
        # And off again.
        self.click(replacement, replacement.contrast_switch)
        self.assertIs(read_app_settings()[HIGH_CONTRAST_SETTING], False)
        again = self.track(Desktop_App._redrawn_windows[-1])
        self.assertFalse(high_contrast())
        self.assertFalse(again.contrast_switch.isChecked())
        self.assertNotIn(HIGH_CONTRAST_SHADES["light"]["field_border"], self.app.styleSheet())

    def test_tools_saves_the_same_setting(self):
        window = self.open_tools()
        QTest.mouseClick(window.contrast_switch, Qt.MouseButton.LeftButton)
        flush(self.app)
        self.assertEqual(read_app_settings(), {HIGH_CONTRAST_SETTING: True})
        replacement = self.track(Desktop_App._redrawn_windows[-1])
        self.assertTrue(replacement.contrast_switch.isChecked())
        self.assertEqual(replacement.theme_switch.theme_setting, TOOLS_THEME_SETTING)

    def test_a_new_colour_keeps_high_contrast_mode(self):
        apply_studio_theme(self.app, DEFAULT_THEME_COLOR, high_contrast=True)
        window = self.open_config()
        self.assertTrue(window.contrast_switch.isChecked())
        with mock.patch.object(self.namespace["ConfigGUI"], "_read_custom_settings", return_value={}):
            window.theme_switch.color_chosen.emit("teal")
        replacement = self.track(Desktop_App._redrawn_windows[-1])
        self.assertEqual((theme_color(), high_contrast()), ("teal", True))
        self.assertTrue(replacement.contrast_switch.isChecked())

    def test_the_same_mode_needs_no_redraw(self):
        window = self.open_config()
        self.assertIs(window.switch_high_contrast(False), window)
        self.assertTrue(window.isVisible())

    def test_a_mode_that_cannot_be_saved_changes_nothing(self):
        window = self.open_config()
        self.settings.write_text("{not json", encoding="utf-8")
        window.contrast_switch.setChecked(True)  # as a click leaves it
        with mock.patch.object(Desktop_App.QMessageBox, "critical") as critical:
            self.assertIs(choose_high_contrast(window, True), window)
        critical.assert_called_once()
        self.assertTrue(window.isVisible())
        self.assertFalse(window.contrast_switch.isChecked())
        self.assertFalse(high_contrast())
        self.assertEqual(self.settings.read_text(encoding="utf-8"), "{not json")

    def test_a_redraw_that_fails_keeps_the_window_and_its_mode(self):
        window = self.open_config()

        def broken():
            raise RuntimeError("cannot build")

        with self.assertRaisesRegex(RuntimeError, "cannot build"):
            redraw_in_high_contrast(window, True, broken)
        self.assertTrue(window.isVisible())
        self.assertFalse(high_contrast())
        self.assertNotIn(HIGH_CONTRAST_SHADES["light"]["field_border"], self.app.styleSheet())


class DarkDesktopThemeShadeTests(unittest.TestCase):
    """The first-class dark desktop shade set: key parity, WCAG contrast, tints, and QSS arrows."""

    def setUp(self):
        self.addCleanup(set_theme_color, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)

    def test_dark_shade_sets_match_light_keys_exactly(self):
        self.assertEqual(set(NEUTRAL_SHADES["dark"]), set(NEUTRAL_SHADES["light"]))
        self.assertEqual(set(HIGH_CONTRAST_SHADES["dark"]), set(HIGH_CONTRAST_SHADES["light"]))
        self.assertEqual(set(ACCENT_SHADES["dark"]), set(ACCENT_SHADES["light"]))
        self.assertEqual(set(BLACK_ACCENTS["dark"]), set(BLACK_ACCENTS["light"]))
        for color in THEME_COLORS:
            with self.subTest(color=color):
                self.assertEqual(theme_tokens(color, dark=True).keys(), theme_tokens(color, dark=False).keys())
                self.assertEqual(
                    theme_tokens(color, high_contrast=True, dark=True).keys(),
                    theme_tokens(color, dark=True).keys(),
                )

    def test_dark_desktop_tokens_meet_wcag_contrast_in_every_colour(self):
        for color in THEME_COLORS:
            tokens = theme_tokens(color, dark=True)
            hc = theme_tokens(color, high_contrast=True, dark=True)
            with self.subTest(color=color):
                self.assertGreaterEqual(contrast(tokens["primary"], tokens["primary_text"]), 4.5)
                self.assertGreaterEqual(contrast(tokens["accent"], tokens["surface"]), 4.5)
                self.assertGreaterEqual(contrast(tokens["text"], tokens["surface"]), 15)
                self.assertGreaterEqual(contrast(tokens["text_subtle"], tokens["surface"]), 4.5)
                self.assertGreaterEqual(contrast(tokens["text_muted"], tokens["surface_muted"]), 4.5)
                self.assertGreaterEqual(contrast(tokens["accent_text"], tokens["surface"]), 7)
                self.assertGreaterEqual(contrast(tokens["danger"], tokens["surface"]), 4.5)
                # High-contrast dark: 3:1+ borders, off switches, scroll handles, and stronger hover.
                for background in (hc["surface"], hc["window"], hc["surface_muted"], hc["field"]):
                    self.assertGreaterEqual(contrast(hc["field_border"], background), 3)
                self.assertGreaterEqual(contrast(hc["switch_off"], hc["surface"]), 3)
                self.assertGreaterEqual(contrast(hc["switch_off"], "#ffffff"), 3)
                self.assertGreaterEqual(contrast(hc["scroll"], hc["surface"]), 3)
                self.assertGreaterEqual(contrast(hc["scroll"], hc["window"]), 3)
                self.assertGreaterEqual(contrast(hc["danger"], hc["surface"]), 4.5)
                for rest, hover in (("field_border", "field_border_hover"),
                                    ("switch_off", "switch_off_hover"),
                                    ("scroll", "scroll_hover")):
                    self.assertGreater(contrast(hc[hover], hc["surface"]),
                                       contrast(hc[rest], hc["surface"]))

    def test_dark_black_is_achromatic_and_chromatic_families_share_lightness(self):
        black = theme_tokens("black", dark=True)
        for key, value in black.items():
            if isinstance(value, str) and value.startswith("#") and key not in ("success", "warning", "danger"):
                channels = [int(value[index:index + 2], 16) for index in (1, 3, 5)]
                self.assertLessEqual(max(channels) - min(channels), 12, f"{key}={value}")
        purple, teal = theme_tokens("purple", dark=True), theme_tokens("teal", dark=True)
        for token in ("primary", "primary_focus", "accent", "accent_soft", "switch_on",
                      "track", "tint", "separator", "accent_text"):
            with self.subTest(token=token):
                self.assertNotEqual(purple[token], teal[token])
                self.assertAlmostEqual(oklab_lightness(purple[token]), oklab_lightness(teal[token]), delta=0.005)

    def test_dark_tinted_tokens_and_high_contrast_tints(self):
        self.assertEqual(set(HIGH_CONTRAST_TINTS_DARK), {"scroll", "scroll_hover"})
        self.assertEqual(set(TINTED_SHADES_DARK), {
            "surface_muted", "border", "text", "text_soft", "text_muted",
            "text_subtle", "text_disabled", "scroll", "scroll_hover",
        })
        for color in THEME_COLORS:
            with self.subTest(color=color):
                set_theme_color(color, high_contrast=False, dark=True)
                self.assertTrue(is_dark())
                normal = tinted_tokens()
                self.assertEqual(normal["scroll_hover"], normal["text_disabled"])
                self.assertGreaterEqual(contrast(normal["text"], normal["surface"]), 15)
                self.assertGreaterEqual(contrast(normal["text_muted"], normal["surface_muted"]), 4.5)
                set_theme_color(color, high_contrast=True, dark=True)
                hc = tinted_tokens()
                self.assertGreaterEqual(contrast(hc["scroll"], hc["surface"]), 3)
                self.assertGreater(contrast(hc["scroll"], hc["surface"]),
                                   contrast(normal["scroll"], normal["surface"]))
                self.assertGreater(contrast(hc["scroll_hover"], hc["surface"]),
                                   contrast(hc["scroll"], hc["surface"]))
                # Explicit dark=False override works even when TOKENS is dark.
                self.assertEqual(tinted_tokens(color, dark=False)["surface"], "#ffffff")

    def test_dark_mode_state_persists_across_colour_and_contrast_changes(self):
        set_theme_color("teal", high_contrast=False, dark=True)
        self.assertTrue(is_dark())
        self.assertEqual(TOKENS, theme_tokens("teal", high_contrast=False, dark=True))
        set_theme_color("green")
        self.assertTrue(is_dark())
        self.assertEqual(TOKENS, theme_tokens("green", high_contrast=False, dark=True))
        set_theme_color("green", high_contrast=True)
        self.assertTrue(is_dark())
        self.assertEqual(TOKENS, theme_tokens("green", high_contrast=True, dark=True))
        self.assertEqual(theme_swatch("black").name(), "#fafafa")
        set_theme_color("green", dark=False)
        self.assertFalse(is_dark())
        self.assertEqual(theme_swatch("black").name(), "#18181b")

    def test_every_dark_colour_has_pre_generated_qss_arrows(self):
        for color in THEME_COLORS:
            tokens = theme_tokens(color, dark=True)
            for name in ("chevron-up", "chevron-down", "chevron-left", "chevron-right"):
                for token in ("text_subtle", "text_disabled"):
                    with self.subTest(color=color, name=name, token=token):
                        self.assertTrue(qss_icon_path(name, token, tokens).is_file())


class AppearanceModeTests(unittest.TestCase):
    """APPEARANCE_MODE setting, OS scheme resolution, live watcher, Windows titlebar, and AppearanceButton."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = Path(folder.name) / "app_settings.json"
        patcher = mock.patch.dict(os.environ, {"SSN_APP_SETTINGS_PATH": str(self.settings)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(apply_studio_theme, self.app, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)
        self.host = QWidget()
        self.addCleanup(self.host.deleteLater)
        self.host.setGeometry(300, 300, 400, 200)

    def test_configured_appearance_mode_reads_and_validates(self):
        self.assertEqual(APPEARANCE_MODES, ("system", "light", "dark"))
        self.assertEqual(DEFAULT_APPEARANCE_MODE, "system")
        self.assertEqual(configured_appearance_mode(), "system")
        self.assertEqual(configured_appearance_mode({APPEARANCE_MODE_SETTING: "dark"}), "dark")
        self.assertEqual(configured_appearance_mode({APPEARANCE_MODE_SETTING: "LIGHT"}), "light")
        self.assertEqual(configured_appearance_mode({APPEARANCE_MODE_SETTING: " system "}), "system")
        with mock.patch.object(Desktop_App, "_warn_once") as warn:
            self.assertEqual(configured_appearance_mode({APPEARANCE_MODE_SETTING: "sepia"}), "system")
        warn.assert_called_once()
        self.settings.write_text("{not json", encoding="utf-8")
        with mock.patch.object(Desktop_App, "_warn_once") as warn:
            self.assertEqual(configured_appearance_mode(), "system")
        warn.assert_called_once()

    def test_system_prefers_dark_and_resolved_dark_mode_and_sync(self):
        class FakeHints:
            def __init__(self, scheme):
                self._scheme = scheme
                self.set_calls = []

            def colorScheme(self):
                return self._scheme

            def setColorScheme(self, scheme):
                self.set_calls.append(scheme)
                self._scheme = scheme

        class FakeApp:
            def __init__(self, scheme):
                self._hints = FakeHints(scheme)

            def styleHints(self):
                return self._hints

        dark_os = FakeApp(Qt.ColorScheme.Dark)
        light_os = FakeApp(Qt.ColorScheme.Light)
        unknown_os = FakeApp(Qt.ColorScheme.Unknown)
        self.assertTrue(system_prefers_dark(dark_os))
        self.assertFalse(system_prefers_dark(light_os))
        self.assertFalse(system_prefers_dark(unknown_os))

        self.assertTrue(resolved_dark_mode("dark", light_os))
        self.assertFalse(resolved_dark_mode("light", dark_os))
        self.assertTrue(resolved_dark_mode("system", dark_os))
        self.assertFalse(resolved_dark_mode("system", light_os))
        self.assertTrue(resolved_dark_mode(None, light_os, {APPEARANCE_MODE_SETTING: "dark"}))

        sync_app_color_scheme(light_os, "dark")
        sync_app_color_scheme(light_os, "light")
        sync_app_color_scheme(light_os, "system")
        self.assertEqual(
            light_os._hints.set_calls,
            [Qt.ColorScheme.Dark, Qt.ColorScheme.Light, Qt.ColorScheme.Unknown],
        )

    def test_apply_saved_theme_reads_once_and_applies_appearance_mode(self):
        with mock.patch.object(
            Desktop_App, "read_app_settings",
            return_value={
                "CONFIG_THEME_COLOR": "blue",
                "HIGH_CONTRAST": True,
                APPEARANCE_MODE_SETTING: "dark",
            },
        ) as read:
            result = apply_saved_theme(self.app, CONFIG_THEME_SETTING)
        self.assertIsNone(result)
        read.assert_called_once_with()
        self.assertEqual((theme_color(), high_contrast(), is_dark()), ("blue", True, True))
        self.assertIn(NEUTRAL_SHADES["dark"]["window"], self.app.styleSheet())
        self.assertIn(HIGH_CONTRAST_SHADES["dark"]["field_border"], self.app.styleSheet())

        apply_saved_theme(self.app, CONFIG_THEME_SETTING, {APPEARANCE_MODE_SETTING: "light"})
        self.assertEqual((theme_color(), high_contrast(), is_dark()), (DEFAULT_THEME_COLOR, False, False))

    def test_install_appearance_watcher_follows_os_only_in_system_mode_and_cleans_up(self):
        from PySide6.QtCore import QObject, Signal

        class FakeHints(QObject):
            colorSchemeChanged = Signal(object)

            def __init__(self):
                super().__init__()
                self._scheme = Qt.ColorScheme.Light

            def colorScheme(self):
                return self._scheme

            def setColorScheme(self, scheme):
                self._scheme = scheme
                self.colorSchemeChanged.emit(scheme)

        class FakeApp:
            def __init__(self):
                self._hints = FakeHints()

            def styleHints(self):
                return self._hints

        fake_app = FakeApp()
        widget = QWidget()
        events = []
        watcher = install_appearance_watcher(widget, events.append, app=fake_app)

        # In "system" mode, flipping to dark then light invokes on_change once per transition.
        fake_app._hints.colorSchemeChanged.emit(Qt.ColorScheme.Dark)
        fake_app._hints.colorSchemeChanged.emit(Qt.ColorScheme.Dark)  # duplicate ignored
        fake_app._hints.colorSchemeChanged.emit(Qt.ColorScheme.Light)
        self.assertEqual(events, [True, False])

        # Programmatic sync_app_color_scheme does not re-trigger watcher.
        sync_app_color_scheme(fake_app, "dark")
        self.assertEqual(events, [True, False])

        # Forced "light" mode ignores OS scheme changes.
        self.settings.write_text('{"APPEARANCE_MODE": "light"}', encoding="utf-8")
        fake_app._hints.colorSchemeChanged.emit(Qt.ColorScheme.Dark)
        self.assertEqual(events, [True, False])

        # Switching back to "system" resumes watching, and disconnecting/destroying stops it.
        self.settings.write_text('{"APPEARANCE_MODE": "system"}', encoding="utf-8")
        fake_app._hints.colorSchemeChanged.emit(Qt.ColorScheme.Dark)
        self.assertEqual(events, [True, False, True])

        watcher.disconnect_watcher()
        fake_app._hints.colorSchemeChanged.emit(Qt.ColorScheme.Light)
        self.assertEqual(events, [True, False, True])
        widget.deleteLater()

    def test_apply_window_titlebar_theme_noop_offscreen_and_uses_dwm_on_windows(self):
        self.host.show()
        flush(self.app)
        # On offscreen Qt platform, returns False safely without invoking DWM.
        self.assertFalse(apply_window_titlebar_theme(self.host, True))

        # Verify Windows DWM attribute 20 and fallback to 19 with mocked platform & dwmapi.
        dwm_calls = []

        def fake_dwm(hwnd, attr, val_ptr, size):
            dwm_calls.append((attr.value, val_ptr._obj.value))
            return 1 if attr.value == 20 else 0

        fake_dwmapi = mock.Mock()
        fake_dwmapi.DwmSetWindowAttribute.side_effect = fake_dwm
        fake_ctypes = mock.MagicMock()
        import ctypes as real_ctypes
        fake_ctypes.c_int = real_ctypes.c_int
        fake_ctypes.c_uint = real_ctypes.c_uint
        fake_ctypes.c_void_p = real_ctypes.c_void_p
        fake_ctypes.byref = real_ctypes.byref
        fake_ctypes.sizeof = real_ctypes.sizeof
        fake_ctypes.windll.dwmapi = fake_dwmapi

        with mock.patch.object(sys, "platform", "win32"), \
             mock.patch.object(Desktop_App.QGuiApplication, "platformName", return_value="windows"), \
             mock.patch.dict(sys.modules, {"ctypes": fake_ctypes}):
            self.assertTrue(apply_window_titlebar_theme(self.host, True))
        self.assertEqual(dwm_calls, [(20, 1), (19, 1)])

    def test_appearance_button_icons_tooltips_and_popup_selection(self):
        btn_sys_light = AppearanceButton(self.host, mode="system", dark=False)
        self.assertEqual(btn_sys_light.mode(), "system")
        self.assertEqual(btn_sys_light.icon_name(), "sun")
        self.assertEqual(btn_sys_light.toolTip(), "Appearance: System (Light)")

        btn_sys_dark = AppearanceButton(self.host, mode="system", dark=True)
        self.assertEqual(btn_sys_dark.icon_name(), "moon")
        self.assertEqual(btn_sys_dark.toolTip(), "Appearance: System (Dark)")

        btn_light = AppearanceButton(self.host, mode="light")
        self.assertEqual(btn_light.icon_name(), "sun")
        self.assertEqual(btn_light.toolTip(), "Appearance: Light")

        btn_dark = AppearanceButton(self.host, mode="dark")
        self.assertEqual(btn_dark.icon_name(), "moon")
        self.assertEqual(btn_dark.toolTip(), "Appearance: Dark")

        btn_sys_light.move(300, 150)
        self.host.show()
        flush(self.app)
        chosen = []
        btn_sys_light.appearance_changed.connect(chosen.append)

        # Keyboard navigation: Down -> Light, Down -> Dark, Return chooses Dark.
        popup = btn_sys_light.open_menu()
        flush(self.app)
        self.assertIsInstance(popup, AppearancePopup)
        self.assertTrue(popup.isVisible())
        QTest.keyClick(popup, Qt.Key.Key_Down)
        QTest.keyClick(popup, Qt.Key.Key_Down)
        QTest.keyClick(popup, Qt.Key.Key_Return)
        self.assertEqual(chosen, ["dark"])
        self.assertFalse(popup.isVisible())

        # Escape closes without emitting.
        popup = btn_sys_light.open_menu()
        flush(self.app)
        QTest.keyClick(popup, Qt.Key.Key_Escape)
        self.assertFalse(popup.isVisible())
        self.assertEqual(chosen, ["dark"])

        # Mouse click on Light row chooses "light".
        popup = btn_sys_light.open_menu()
        flush(self.app)
        QTest.mouseClick(popup, Qt.MouseButton.LeftButton, pos=popup.row_rect(1).center().toPoint())
        self.assertEqual(chosen, ["dark", "light"])

    def test_language_selector_row_places_appearance_button_before_contrast_and_circle(self):
        selector = Desktop_App.LanguageSelector(self.host)
        appearance = AppearanceButton(self.host)
        contrast_btn = HighContrastButton(self.host)
        circle = ThemeColorButton(CONFIG_THEME_SETTING, self.host)
        row = Desktop_App.language_selector_row(
            selector, circle, contrast_switch=contrast_btn, appearance_switch=appearance
        )
        widgets = [row.itemAt(i).widget() for i in range(row.count())]
        widgets = [w for w in widgets if w is not None]
        self.assertEqual(widgets[-4:], [selector, appearance, contrast_btn, circle])

    def test_choose_and_redraw_in_appearance_mode_and_rollback(self):
        class MiniWindow(QWidget):
            def __init__(self, mode="system"):
                super().__init__()
                self.appearance_switch = AppearanceButton(self, mode=mode)
                self.switched = []

            def switch_appearance_mode(self, mode):
                self.switched.append(mode)
                return redraw_in_appearance_mode(self, mode, lambda: MiniWindow(mode))

        window = MiniWindow()
        self.addCleanup(window.deleteLater)
        window.show()
        flush(self.app)

        # Save + redraw into dark mode.
        replacement = choose_appearance_mode(window, "dark")
        self.addCleanup(replacement.deleteLater)
        self.addCleanup(replacement.close)
        self.assertIsNot(replacement, window)
        self.assertEqual(read_app_settings()[APPEARANCE_MODE_SETTING], "dark")
        self.assertTrue(is_dark())
        self.assertEqual(replacement.appearance_switch.mode(), "dark")
        self.assertIn(NEUTRAL_SHADES["dark"]["window"], self.app.styleSheet())

        # Failed build restores dark mode without closing replacement.
        def broken():
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            redraw_in_appearance_mode(replacement, "light", broken)
        self.assertTrue(is_dark())
        self.assertTrue(replacement.isVisible())

        # Unwritable settings shows critical dialog and leaves mode and button unchanged.
        self.settings.write_text("{not json", encoding="utf-8")
        with mock.patch.object(Desktop_App.QMessageBox, "critical") as critical:
            self.assertIs(choose_appearance_mode(replacement, "light"), replacement)
        critical.assert_called_once()
        self.assertTrue(is_dark())
        self.assertEqual(replacement.appearance_switch.mode(), "dark")


if __name__ == "__main__":
    unittest.main()
