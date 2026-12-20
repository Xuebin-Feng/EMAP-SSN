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
    apply_appearance_mode_in_place,
    apply_high_contrast_in_place,
    apply_saved_theme,
    apply_theme_color_in_place,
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
        chosen = []
        button.color_chosen.connect(chosen.append)
        button.set_color("teal")
        self.assertEqual(button.color(), "teal")
        self.assertEqual(button.toolTip(), "Theme color: Teal")
        self.assertEqual(button.accessibleName(), "Theme color: Teal")
        self.assertEqual(chosen, [])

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
        redrawn_before = list(Desktop_App._redrawn_windows)
        # The lines between sections take a light shade of the colour, not the cards' grey hairline.
        purple = theme_tokens(DEFAULT_THEME_COLOR)["separator"]
        self.assertNotEqual(purple, theme_tokens(DEFAULT_THEME_COLOR)["border"])
        self.assertEqual(self.section_line_colours(window), {purple})
        window.inputs["ALIGNMENT_REFERENCE"].setText("REF_7")
        window.tabs.setCurrentIndex(1)
        window.theme_switch.color_chosen.emit("teal")
        flush(self.app)
        self.assertEqual(read_app_settings(), {"CONFIG_THEME_COLOR": "teal"})
        # Live in-place switch: exact same window stays open, zero close/rebuild!
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(window.isVisible())
        self.assertEqual(theme_color(), "teal")
        self.assertEqual(window.theme_switch.color(), "teal")
        self.assertEqual(window.theme_switch.toolTip(), "Theme color: Teal")
        self.assertEqual(window.inputs["ALIGNMENT_REFERENCE"].text(), "REF_7")
        self.assertEqual(window.tabs.currentIndex(), 1)
        self.assertIn(theme_tokens("teal")["primary"], self.app.styleSheet())
        self.assertEqual(self.section_line_colours(window), {theme_tokens("teal")["separator"]})

    def test_tools_keeps_its_own_colour(self):
        window = self.open_tools()
        redrawn_before = list(Desktop_App._redrawn_windows)
        window.tabs.setCurrentIndex(1)
        window.dir_inputs["FASTA_DIR"].setText("custom_fasta_dir")
        window.theme_switch.color_chosen.emit("green")
        flush(self.app)
        self.assertEqual(read_app_settings(), {"TOOLS_THEME_COLOR": "green"})
        # Live in-place switch: same window stays open, no close/rebuild!
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(window.isVisible())
        self.assertEqual(theme_color(), "green")
        self.assertEqual(window.theme_switch.color(), "green")
        self.assertEqual(window.theme_switch.toolTip(), "Theme color: Green")
        self.assertEqual(window.theme_switch.theme_setting, TOOLS_THEME_SETTING)
        self.assertEqual(window.tabs.currentIndex(), 1)
        self.assertEqual(window.dir_inputs["FASTA_DIR"].text(), "custom_fasta_dir")
        self.assertIn(theme_tokens("green")["primary"], self.app.styleSheet())
        self.assertEqual(self.section_line_colours(window), {theme_tokens("green")["separator"]})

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
        redrawn_before = list(Desktop_App._redrawn_windows)
        window.inputs["ALIGNMENT_REFERENCE"].setText("REF_7")
        window.tabs.setCurrentIndex(1)
        self.click(window, window.contrast_switch)
        self.assertEqual(read_app_settings(), {"TOOLS_THEME_COLOR": "green", HIGH_CONTRAST_SETTING: True})
        # Live in-place switch: exact same window stays visible, zero rebuild!
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(window.isVisible())
        self.assertEqual((theme_color(), high_contrast()), (DEFAULT_THEME_COLOR, True))
        self.assertTrue(window.contrast_switch.isChecked())
        self.assertEqual(window.inputs["ALIGNMENT_REFERENCE"].text(), "REF_7")
        self.assertEqual(window.tabs.currentIndex(), 1)
        self.assertIn(HIGH_CONTRAST_SHADES["light"]["field_border"], self.app.styleSheet())
        # And off again in place.
        self.click(window, window.contrast_switch)
        self.assertIs(read_app_settings()[HIGH_CONTRAST_SETTING], False)
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(window.isVisible())
        self.assertFalse(high_contrast())
        self.assertFalse(window.contrast_switch.isChecked())
        self.assertNotIn(HIGH_CONTRAST_SHADES["light"]["field_border"], self.app.styleSheet())

    def test_tools_saves_the_same_setting(self):
        window = self.open_tools()
        redrawn_before = list(Desktop_App._redrawn_windows)
        QTest.mouseClick(window.contrast_switch, Qt.MouseButton.LeftButton)
        flush(self.app)
        self.assertEqual(read_app_settings(), {HIGH_CONTRAST_SETTING: True})
        # Live in-place switch: exact same window stays visible, zero rebuild!
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(window.isVisible())
        self.assertTrue(high_contrast())
        self.assertTrue(window.contrast_switch.isChecked())
        self.assertEqual(window.theme_switch.theme_setting, TOOLS_THEME_SETTING)
        self.assertIn(HIGH_CONTRAST_SHADES["light"]["field_border"], self.app.styleSheet())
        # And off again in place.
        QTest.mouseClick(window.contrast_switch, Qt.MouseButton.LeftButton)
        flush(self.app)
        self.assertIs(read_app_settings()[HIGH_CONTRAST_SETTING], False)
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(window.isVisible())
        self.assertFalse(high_contrast())
        self.assertFalse(window.contrast_switch.isChecked())
        self.assertNotIn(HIGH_CONTRAST_SHADES["light"]["field_border"], self.app.styleSheet())

    def test_a_new_colour_keeps_high_contrast_mode(self):
        apply_studio_theme(self.app, DEFAULT_THEME_COLOR, high_contrast=True)
        window = self.open_config()
        redrawn_before = list(Desktop_App._redrawn_windows)
        self.assertTrue(window.contrast_switch.isChecked())
        window.theme_switch.color_chosen.emit("teal")
        flush(self.app)
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(window.isVisible())
        self.assertEqual((theme_color(), high_contrast()), ("teal", True))
        self.assertEqual(window.theme_switch.color(), "teal")
        self.assertTrue(window.contrast_switch.isChecked())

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
        self.addCleanup(self._reset_color_scheme_tracking)
        self._reset_color_scheme_tracking()
        self.host = QWidget()
        self.addCleanup(self.host.deleteLater)
        self.host.setGeometry(300, 300, 400, 200)

    def _reset_color_scheme_tracking(self):
        sync_app_color_scheme(self.app, "system")
        Desktop_App._applied_color_scheme_override = None
        Desktop_App._applied_color_scheme_app = None
        Desktop_App._cached_os_prefers_dark = None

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
        self.assertIs(Desktop_App._cached_os_prefers_dark, True)
        fake_app._hints.colorSchemeChanged.emit(Qt.ColorScheme.Dark)  # duplicate ignored
        fake_app._hints.colorSchemeChanged.emit(Qt.ColorScheme.Light)
        self.assertIs(Desktop_App._cached_os_prefers_dark, False)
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

    def test_in_place_theme_helpers_sync_controls_titlebar_and_roll_back_on_error(self):
        class LiveMiniWindow(QWidget):
            def __init__(self):
                super().__init__()
                self.appearance_switch = AppearanceButton(self, mode="system", dark=False)
                self.contrast_switch = HighContrastButton(self, on=False)
                self.theme_switch = ThemeColorButton(CONFIG_THEME_SETTING, self, color=DEFAULT_THEME_COLOR)
                self.refresh_calls = 0

            def refresh(self):
                self.refresh_calls += 1

        window = LiveMiniWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        watcher = install_appearance_watcher(window, lambda _dark: None)
        self.addCleanup(watcher.disconnect_watcher)
        window.show()
        flush(self.app)
        redrawn_before = list(Desktop_App._redrawn_windows)

        with mock.patch.object(Desktop_App, "apply_window_titlebar_theme") as titlebar:
            # 1. Theme colour in place.
            switched = apply_theme_color_in_place(window, "teal", on_refresh=window.refresh)
            self.assertIs(switched, window)
            self.assertTrue(window.isVisible())
            self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
            self.assertEqual(theme_color(), "teal")
            self.assertEqual(window.theme_switch.color(), "teal")
            self.assertEqual(window.theme_switch.toolTip(), "Theme color: Teal")
            self.assertIn(theme_tokens("teal")["primary"], self.app.styleSheet())
            self.assertEqual(window.refresh_calls, 1)
            titlebar.assert_called_with(window, False)

            # 2. High contrast in place.
            switched = apply_high_contrast_in_place(window, True, on_refresh=window.refresh)
            self.assertIs(switched, window)
            self.assertTrue(high_contrast())
            self.assertTrue(window.contrast_switch.isChecked())
            self.assertIn(HIGH_CONTRAST_SHADES["light"]["field_border"], self.app.styleSheet())
            self.assertEqual(window.refresh_calls, 2)

            # 3. Appearance mode -> dark in place.
            switched = apply_appearance_mode_in_place(window, "dark", on_refresh=window.refresh)
            self.assertIs(switched, window)
            self.assertTrue(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "dark")
            self.assertEqual(window.appearance_switch.icon_name(), "moon")
            self.assertTrue(watcher._last_dark)
            self.assertIn(NEUTRAL_SHADES["dark"]["window"], self.app.styleSheet())
            self.assertIn(HIGH_CONTRAST_SHADES["dark"]["field_border"], self.app.styleSheet())
            self.assertEqual(window.refresh_calls, 3)
            titlebar.assert_called_with(window, True)

            # 4. Rollback on exception in on_refresh restores tokens, stylesheet, and switcher controls.
            def broken():
                raise RuntimeError("refresh boom")

            with self.assertRaisesRegex(RuntimeError, "refresh boom"):
                apply_theme_color_in_place(window, "orange", on_refresh=broken)
            self.assertEqual(theme_color(), "teal")
            self.assertEqual(window.theme_switch.color(), "teal")
            self.assertTrue(window.isVisible())

            with self.assertRaisesRegex(RuntimeError, "refresh boom"):
                apply_high_contrast_in_place(window, False, on_refresh=broken)
            self.assertTrue(high_contrast())
            self.assertTrue(window.contrast_switch.isChecked())

            with self.assertRaisesRegex(RuntimeError, "refresh boom"):
                apply_appearance_mode_in_place(window, "light", on_refresh=broken)
            self.assertTrue(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "dark")
            self.assertEqual(window.appearance_switch.icon_name(), "moon")
            self.assertIn(NEUTRAL_SHADES["dark"]["window"], self.app.styleSheet())

            # 5. Live OS flip under "system" mode updates dark without changing mode off "system".
            switched = apply_appearance_mode_in_place(window, "system", on_refresh=window.refresh, dark=False)
            self.assertIs(switched, window)
            self.assertFalse(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "system")
            self.assertEqual(window.appearance_switch.icon_name(), "sun")
            self.assertFalse(watcher._last_dark)

    def test_manual_dark_and_light_overrides_preserve_true_system_label_and_icon(self):
        class Qt68Hints:
            """Simulates Qt 6.8+ QStyleHints where setColorScheme overrides colorScheme()."""

            def __init__(self, os_scheme):
                self._os_scheme = os_scheme
                self._override = None
                self.unset_calls = 0

            def colorScheme(self):
                return self._override if self._override is not None else self._os_scheme

            def setColorScheme(self, scheme):
                self._override = None if scheme == Qt.ColorScheme.Unknown else scheme

            def unsetColorScheme(self):
                self.unset_calls += 1
                self._override = None

        class HostWindow(QWidget):
            def __init__(self):
                super().__init__()
                self.appearance_switch = AppearanceButton(self, mode="system")

        # 1. OS = Light -> switch to manual Dark -> popup still shows "System (Light)" + sun.
        light_hints = Qt68Hints(Qt.ColorScheme.Light)
        with mock.patch.object(self.app, "styleHints", return_value=light_hints):
            sync_app_color_scheme(self.app, "system")
            window = HostWindow()
            self.addCleanup(window.deleteLater)
            self.addCleanup(window.close)
            window.setGeometry(300, 300, 320, 180)
            window.show()
            flush(self.app)
            self.assertFalse(system_prefers_dark())
            self.assertEqual(window.appearance_switch.icon_name(), "sun")

            apply_appearance_mode_in_place(window, "dark")
            flush(self.app)
            self.assertEqual(light_hints.colorScheme(), Qt.ColorScheme.Dark)  # Qt itself is overridden
            self.assertTrue(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "dark")
            self.assertEqual(window.appearance_switch.icon_name(), "moon")
            self.assertFalse(system_prefers_dark())
            self.assertFalse(system_prefers_dark(self.app))

            popup = window.appearance_switch.open_menu()
            flush(self.app)
            self.assertEqual(popup._labels[0], "System (Light)")
            self.assertEqual(popup._row_icon_name("system"), "sun")
            popup.close()

            # Switching back to "system" unsets Qt's override and restores Light cleanly.
            apply_appearance_mode_in_place(window, "system")
            flush(self.app)
            self.assertGreaterEqual(light_hints.unset_calls, 1)
            self.assertEqual(light_hints.colorScheme(), Qt.ColorScheme.Light)
            self.assertFalse(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "system")
            self.assertEqual(window.appearance_switch.icon_name(), "sun")
            self.assertEqual(window.appearance_switch.toolTip(), "Appearance: System (Light)")

            # On a real desktop platform while manually overridden, live native OS flips reflect immediately.
            apply_appearance_mode_in_place(window, "dark")
            with mock.patch.object(Desktop_App.QGuiApplication, "platformName", return_value="windows"), \
                 mock.patch.object(Desktop_App, "_native_os_prefers_dark", side_effect=[True, False]):
                self.assertTrue(system_prefers_dark())
                self.assertFalse(system_prefers_dark())

        # 2. OS = Dark -> switch to manual Light -> popup still shows "System (Dark)" + moon.
        dark_hints = Qt68Hints(Qt.ColorScheme.Dark)
        with mock.patch.object(self.app, "styleHints", return_value=dark_hints):
            sync_app_color_scheme(self.app, "system")
            apply_appearance_mode_in_place(window, "system")
            flush(self.app)
            self.assertTrue(is_dark())
            self.assertEqual(window.appearance_switch.icon_name(), "moon")

            apply_appearance_mode_in_place(window, "light")
            flush(self.app)
            self.assertEqual(dark_hints.colorScheme(), Qt.ColorScheme.Light)  # Qt itself is overridden
            self.assertFalse(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "light")
            self.assertEqual(window.appearance_switch.icon_name(), "sun")
            self.assertTrue(system_prefers_dark())

            popup = window.appearance_switch.open_menu()
            flush(self.app)
            self.assertEqual(popup._labels[0], "System (Dark)")
            self.assertEqual(popup._row_icon_name("system"), "moon")
            popup.close()

            # Restoring "system" returns cleanly to Dark.
            apply_appearance_mode_in_place(window, "system")
            flush(self.app)
            self.assertTrue(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "system")
            self.assertEqual(window.appearance_switch.icon_name(), "moon")

    def test_native_os_prefers_dark_windows_winreg_and_macos_plist(self):
        import plistlib

        # Windows: AppsUseLightTheme == 1 -> False (Light), 0 -> True (Dark), unreadable -> None.
        class FakeKey:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        fake_winreg = mock.MagicMock()
        fake_winreg.HKEY_CURRENT_USER = 0x80000001
        fake_winreg.OpenKey.return_value = FakeKey()

        with mock.patch.object(sys, "platform", "win32"), \
             mock.patch.dict(sys.modules, {"winreg": fake_winreg}):
            fake_winreg.QueryValueEx.return_value = (1, 4)
            self.assertIs(Desktop_App._native_os_prefers_dark(), False)
            fake_winreg.QueryValueEx.return_value = (0, 4)
            self.assertIs(Desktop_App._native_os_prefers_dark(), True)
            fake_winreg.OpenKey.side_effect = FileNotFoundError("missing key")
            self.assertIsNone(Desktop_App._native_os_prefers_dark())

        # macOS: GlobalPreferences plist AppleInterfaceStyle == "Dark" -> True, missing -> False.
        with tempfile.TemporaryDirectory() as fake_home:
            prefs_dir = Path(fake_home) / "Library" / "Preferences"
            plist_path = prefs_dir / ".GlobalPreferences.plist"
            with mock.patch.object(sys, "platform", "darwin"), \
                 mock.patch.object(Desktop_App.Path, "home", return_value=Path(fake_home)):
                self.assertIsNone(Desktop_App._native_os_prefers_dark())
                prefs_dir.mkdir(parents=True)
                with plist_path.open("wb") as handle:
                    plistlib.dump({"AppleInterfaceStyle": "Dark"}, handle)
                self.assertIs(Desktop_App._native_os_prefers_dark(), True)
                with plist_path.open("wb") as handle:
                    plistlib.dump({}, handle)
                self.assertIs(Desktop_App._native_os_prefers_dark(), False)

        # Other platforms return None.
        with mock.patch.object(sys, "platform", "linux"):
            self.assertIsNone(Desktop_App._native_os_prefers_dark())

    def test_theme_transition_overlay_lifecycle_resize_rapid_switches_and_offscreen_skip(self):
        from PySide6.QtWidgets import QLineEdit

        window = QWidget()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        layout = QVBoxLayout(window)
        edit = QLineEdit("keep focus")
        layout.addWidget(edit)
        window.resize(320, 200)

        # Hidden window and default offscreen platform skip creating an overlay cleanly.
        self.assertIsNone(Desktop_App._begin_theme_transition(None, force=True))
        self.assertIsNone(Desktop_App._begin_theme_transition(window, force=True))

        window.show()
        window.activateWindow()
        edit.setFocus()
        edit.setSelection(0, 4)
        flush(self.app)
        self.assertIsNone(Desktop_App._begin_theme_transition(window))
        self.assertIsNone(getattr(window, "_theme_transition_overlay", None))
        self.assertIsNone(Desktop_App._begin_theme_transition(window, duration_ms=0, force=True))

        # 1. Forced overlay captures snapshot, stays mouse-transparent & focus-preserving, animates 1->0, cleans up.
        overlay = Desktop_App._begin_theme_transition(window, duration_ms=60, force=True)
        self.assertIsInstance(overlay, Desktop_App._ThemeTransitionOverlay)
        self.assertIsNotNone(overlay._pixmap)
        self.assertFalse(overlay._pixmap.isNull())
        self.assertTrue(overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertTrue(overlay.testAttribute(Qt.WidgetAttribute.WA_NoSystemBackground))
        self.assertTrue(overlay.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
        self.assertEqual(overlay.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(overlay.geometry(), window.rect())
        self.assertIs(window._theme_transition_overlay, overlay)
        self.assertEqual(overlay.opacity, 1.0)
        self.assertIs(self.app.focusWidget(), edit)
        self.assertEqual(edit.selectedText(), "keep")

        seen_opacities = [overlay.opacity]
        orig_on_value = overlay._on_value_changed

        def record_value(value):
            orig_on_value(value)
            seen_opacities.append(overlay.opacity)

        overlay._on_value_changed = record_value
        overlay.start()
        # Exercise paintEvent explicitly mid-fade via grab() to verify 2D pixmap blit is error-free.
        self.assertFalse(overlay.grab().isNull())
        for _ in range(40):
            if overlay.finished:
                break
            QTest.qWait(15)
            self.app.processEvents()
        flush(self.app)
        self.assertTrue(overlay.finished)
        self.assertEqual(overlay.opacity, 0.0)
        self.assertGreater(len(seen_opacities), 1)
        self.assertEqual(seen_opacities[0], 1.0)
        self.assertEqual(seen_opacities[-1], 0.0)
        self.assertIsNone(overlay._pixmap)
        self.assertIsNone(window._theme_transition_overlay)
        self.assertEqual(window.findChildren(Desktop_App._ThemeTransitionOverlay), [])

        # 2. Cancels cleanly on window resize and window hide (no stretched or lingering snapshot).
        resize_ov = Desktop_App._begin_theme_transition(window, duration_ms=300, force=True)
        resize_ov.start()
        self.assertFalse(resize_ov.finished)
        window.resize(360, 240)
        flush(self.app)
        self.assertTrue(resize_ov.finished)
        self.assertIsNone(resize_ov._pixmap)
        self.assertIsNone(window._theme_transition_overlay)
        self.assertEqual(window.findChildren(Desktop_App._ThemeTransitionOverlay), [])

        hide_ov = Desktop_App._begin_theme_transition(window, duration_ms=300, force=True)
        hide_ov.start()
        self.assertFalse(hide_ov.finished)
        window.hide()
        flush(self.app)
        self.assertTrue(hide_ov.finished)
        self.assertIsNone(window._theme_transition_overlay)
        window.show()
        flush(self.app)

        # 3. Rapid consecutive switches cancel the previous overlay without leaking overlays.
        ov1 = Desktop_App._begin_theme_transition(window, duration_ms=300, force=True)
        ov1.start()
        QTest.qWait(20)
        self.app.processEvents()
        ov2 = Desktop_App._begin_theme_transition(window, duration_ms=300, force=True)
        ov2.start()
        self.assertTrue(ov1.finished)
        self.assertIsNone(ov1._pixmap)
        self.assertFalse(ov2.finished)
        self.assertIs(window._theme_transition_overlay, ov2)
        self.assertEqual(window.findChildren(Desktop_App._ThemeTransitionOverlay), [ov2])

        ov3 = Desktop_App._begin_theme_transition(window, duration_ms=50, force=True)
        ov3.start()
        self.assertTrue(ov2.finished)
        self.assertIs(window._theme_transition_overlay, ov3)
        self.assertEqual(window.findChildren(Desktop_App._ThemeTransitionOverlay), [ov3])
        for _ in range(40):
            if ov3.finished:
                break
            QTest.qWait(15)
            self.app.processEvents()
        flush(self.app)
        self.assertTrue(ov3.finished)
        self.assertIsNone(window._theme_transition_overlay)
        self.assertEqual(window.findChildren(Desktop_App._ThemeTransitionOverlay), [])

        # 4. In-place theme helper starts overlay on non-offscreen platforms and cancels on error rollback.
        with mock.patch.object(Desktop_App.QGuiApplication, "platformName", return_value="windows"), \
             mock.patch.object(Desktop_App, "apply_window_titlebar_theme", return_value=False), \
             mock.patch.object(Desktop_App, "THEME_TRANSITION_MS", 50):
            apply_theme_color_in_place(window, "teal")
            live_ov = window._theme_transition_overlay
            self.assertIsInstance(live_ov, Desktop_App._ThemeTransitionOverlay)
            apply_high_contrast_in_place(window, True)
            hc_ov = window._theme_transition_overlay
            self.assertIsInstance(hc_ov, Desktop_App._ThemeTransitionOverlay)
            self.assertTrue(live_ov.finished)
            self.assertIsNot(hc_ov, live_ov)
            for _ in range(40):
                if hc_ov.finished:
                    break
                QTest.qWait(15)
                self.app.processEvents()
            flush(self.app)
            self.assertTrue(hc_ov.finished)
            self.assertIsNone(window._theme_transition_overlay)

            def broken():
                raise RuntimeError("transition rollback")

            with self.assertRaisesRegex(RuntimeError, "transition rollback"):
                apply_appearance_mode_in_place(window, "dark", on_refresh=broken)
            flush(self.app)
            self.assertIsNone(window._theme_transition_overlay)
            self.assertEqual(window.findChildren(Desktop_App._ThemeTransitionOverlay), [])


class ConfigLiveInPlaceThemeTests(unittest.TestCase):
    """Desktop Config live in-place Light/Dark, Theme Color, and High Contrast switching."""

    @classmethod
    def setUpClass(cls):
        from utilities import Hardware_Acceleration  # noqa: F401 - torch before PySide6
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
        self.addCleanup(
            apply_studio_theme, self.app, DEFAULT_THEME_COLOR, high_contrast=False, dark=False
        )

    def _open_workspace_config(self):
        import json
        import time
        import h5py
        import numpy as np
        import Cache_Manifest as cache_manifest
        from tests.config_gui_loader import open_config_window

        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)

        fasta_dir = root / "inputs" / "Sequence_Sets"
        hdf5_dir = root / "inputs" / "Networks_EValues"
        layouts_dir = root / "cache" / "Saved_Layouts"
        for folder in (fasta_dir, hdf5_dir, layouts_dir):
            folder.mkdir(parents=True, exist_ok=True)

        fasta = fasta_dir / "Sample.fasta"
        fasta.write_text(">seqA\nAAAA\n>seqB\nAAAT\n>seqC\nAATT\n", encoding="utf-8")
        net = hdf5_dir / "Sample_[ankh_large].h5"
        with h5py.File(net, "w") as hf:
            hf.attrs["model_name"] = "ankh_large"
            hf.create_dataset("headers", data=[b"seqA", b"seqB", b"seqC"])
            hf.create_dataset("i", data=np.asarray([0, 0, 1], dtype=np.uint16))
            hf.create_dataset("j", data=np.asarray([1, 2, 2], dtype=np.uint16))
            hf.create_dataset("g_score", data=np.asarray([50.0, 40.0, 30.0], dtype=np.float32))
            hf.create_dataset("l_score", data=np.asarray([45.0, 35.0, 25.0], dtype=np.float32))
            hf.create_dataset("g_len", data=np.asarray([100, 100, 100], dtype=np.int32))
            hf.create_dataset("l_len", data=np.asarray([90, 90, 90], dtype=np.int32))
            hf.create_dataset("seq_lens", data=np.asarray([100, 100, 100], dtype=np.int32))

        seq_fp = cache_manifest.fingerprint_file(fasta)
        net_fp = cache_manifest.fingerprint_file(net)
        compat = cache_manifest.build_workspace_compatibility(
            seq_fp["sha256"], net_fp["sha256"], layout_mode="physics"
        )
        manifest = cache_manifest.build_workspace_manifest(
            seq_fp, net_fp, compat, network_type="alignment"
        )
        ws_folder = layouts_dir / cache_manifest.build_workspace_folder_name(
            fasta, net, layout_mode="physics"
        )
        cache_manifest.write_manifest_atomic(ws_folder, manifest)
        session_cfg = {
            "schema_version": 2,
            "layout_method": "ssn",
            "layout_dimensions": 2,
            "network_type": "alignment",
            "alignment_score": "global",
            "normalization": "alignment_length",
            "top_edge_percent": 10.0,
            "similarity_threshold": None,
            "min_occupancy_percent": 10.0,
            "msa_file": None,
            "embedding_file": None,
            "alignment_reference_id": "",
            "alignment_offset": 0,
            "physics": {"SPRING_K": 2.5},
            "node_count": 3,
            "edge_count": 2,
            "saved_at_utc": "2026-12-19T14:10:00Z",
        }
        with h5py.File(ws_folder / "version_01.h5", "w") as hf:
            hf.attrs["cache_manifest_id"] = manifest["manifest_id"]
            hf.attrs["layout_dimensions"] = 2
            hf.attrs[cache_manifest.SESSION_CONFIG_ATTR] = json.dumps(session_cfg)
            hf.create_dataset(
                "positions",
                data=np.asarray([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]], dtype=np.float32),
            )
            hf.create_dataset("connectivity", data=np.asarray([[0, 1], [1, 2]], dtype=np.int32))
            hf.create_dataset("edge_scores", data=np.asarray([1.0, 0.8], dtype=np.float32))

        window = open_config_window(self.namespace["ConfigGUI"], root)
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        window.resize(1200, 800)
        window.show()
        window.activateWindow()
        flush(self.app)

        window.cb_fasta.refresh_callback()
        window.cb_hdf5.refresh_callback()
        window.cb_fasta.setCurrentText(fasta.name)
        window.cb_hdf5.setCurrentText(net.name)
        deadline = time.monotonic() + 5.0
        while (
            window._cache_hash_pending_keys is not None or window._cache_hash_workers
        ) and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        flush(self.app)
        return window, ws_folder

    def _wait_thumbnail_palette(self, window, expected_bg, timeout_s=5.0):
        import time

        card = window.cache_card_list.cardWidgets()[0]
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            flush(self.app)
            if (
                window.cache_card_list._thumb_palette[0] == expected_bg
                and not window.cache_card_list._thumb_workers
                and card.thumbnail_box.has_pixmap()
            ):
                break
            time.sleep(0.02)
        flush(self.app)
        return card

    def test_config_switches_theme_contrast_and_appearance_live_in_place_preserving_state(self):
        from desktop.Studio_Theme import status_color
        from tests.tip_panel_fixtures import images, left_press, svg_of

        window, ws_folder = self._open_workspace_config()
        redrawn_before = list(Desktop_App._redrawn_windows)

        # Populate statistics report, an override badge, custom solid color, unsaved text, and focus.
        report = {
            "model": "ankh_large",
            "fasta": "Sample.fasta",
            "nodes": 3,
            "blast": False,
            "score_mode": "global",
            "normalization": "alignment_length",
            "stored_edges": 3,
            "possible_edges": 3,
            "maximum": 0.9,
            "minimum": 0.2,
            "mean": 0.5,
            "rows": [("0.20", "3", "100.0%"), ("0.50", "2", "66.7%")],
        }
        window.show_statistics(report)
        window.inputs["BACKGROUND_COLOR"].setText("auto")
        window.inputs["TEXT_COLOR"].setText("#334455")
        window.spin_top.setOptionalValue(5.0)
        window.inputs["ALIGNMENT_REFERENCE"].setText("SEQ_UNSAVED_LIVE")
        window.inputs["ALIGNMENT_REFERENCE"].setFocus()
        window.inputs["ALIGNMENT_REFERENCE"].setSelection(4, 7)
        flush(self.app)
        self.assertEqual(window.inputs["ALIGNMENT_REFERENCE"].cursorPosition(), 11)
        self.assertEqual(window.inputs["ALIGNMENT_REFERENCE"].selectedText(), "UNSAVED")

        # Wait for Light-mode transparent thumbnail (auto node color #4488ff on card tint).
        card = self._wait_thumbnail_palette(window, "#ffffff")
        light_thumb_img = card.thumbnail_box._pixmap.toImage()
        self.assertEqual(light_thumb_img.pixelColor(1, 1).alpha(), 0)
        self.assertIn("#4488ff", self._opaque_colors(light_thumb_img))
        light_card_img = card.grab().toImage()
        thumb_rect = card.thumbnail_box.geometry()
        light_dpr = light_card_img.devicePixelRatio()
        light_card_corner = light_card_img.pixelColor(
            int(round((thumb_rect.x() + 1) * light_dpr)),
            int(round((thumb_rect.y() + 1) * light_dpr)),
        )
        self.assertEqual(light_card_corner.name(), TOKENS["tint"])
        self.assertGreater(light_card_corner.lightness(), 200)

        # Show an active FieldTip with a live "auto" swatch (EDGE_COLOR light = #000000).
        self.app.sendEvent(window.labels["EDGE_COLOR"], left_press())
        flush(self.app)
        self.assertTrue(
            any('fill="#000000"' in svg_of(img) for img in images(window.tip_panel.text()))
        )

        # Verify Light-mode starting values.
        self.assertIn(TOKENS["text"], window.labels["TARGET_CACHE_FILE"].styleSheet())
        self.assertIn("font-weight: 400", window.labels["TARGET_CACHE_FILE"].styleSheet())
        self.assertEqual(window.lbl_cache_section_meta.text(), ws_folder.name)
        self.assertIn(status_color("success"), window.lbl_cache_section_meta.styleSheet())
        self.assertIn("font-weight: 600", window.lbl_cache_section_meta.styleSheet())
        self.assertIn(TOKENS["primary"], window.btn_open_cache.styleSheet())
        self.assertIn(TOKENS["border"], window.stat_display.toHtml())
        self.assertIn(TOKENS["field_border"], window.color_swatches["TEXT_COLOR"].styleSheet())
        top_badge = window.override_badges["TOP_EDGE_PERCENT"]
        self.assertTrue(top_badge.isVisibleTo(window))
        light_warning = TOKENS["warning"]
        self.assertIn(light_warning, self._opaque_colors(top_badge.grab().toImage()))

        with mock.patch.object(Desktop_App, "apply_window_titlebar_theme") as titlebar, \
             mock.patch.object(window._card_shadows, "refresh", wraps=window._card_shadows.refresh) as shadow_refresh:
            # 1. Switch Theme Color -> Teal in place.
            switched = window.switch_theme_color("teal")
            flush(self.app)
            self.assertIs(switched, window)
            self.assertTrue(window.isVisible())
            self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
            self.assertEqual(theme_color(), "teal")
            self.assertEqual(window.theme_switch.color(), "teal")
            self.assertIn(theme_tokens("teal")["primary"], window.btn_open_cache.styleSheet())
            self.assertIn(theme_tokens("teal")["tint"], card.styleSheet())
            self.assertGreaterEqual(shadow_refresh.call_count, 1)

            # 2. Switch High Contrast -> True in place.
            switched = window.switch_high_contrast(True)
            flush(self.app)
            self.assertIs(switched, window)
            self.assertTrue(window.isVisible())
            self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
            self.assertTrue(high_contrast())
            self.assertTrue(window.contrast_switch.isChecked())
            self.assertIn(TOKENS["field_border"], window.color_swatches["TEXT_COLOR"].styleSheet())
            self.assertIn(TOKENS["accent"], card.styleSheet())

            # 3. Switch Appearance Mode -> Dark in place.
            switched = window.switch_appearance_mode("dark")
            flush(self.app)
            self.assertIs(switched, window)
            self.assertTrue(window.isVisible())
            self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
            self.assertTrue(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "dark")
            self.assertEqual(window.appearance_switch.icon_name(), "moon")
            titlebar.assert_called_with(window, True)

            # Verify every inline / custom-painted / rich-text piece updated to Dark Teal HC!
            self.assertIn(TOKENS["text"], window.labels["TARGET_CACHE_FILE"].styleSheet())
            self.assertIn("font-weight: 400", window.labels["TARGET_CACHE_FILE"].styleSheet())
            self.assertIn(status_color("success"), window.lbl_cache_section_meta.styleSheet())
            self.assertIn("font-weight: 600", window.lbl_cache_section_meta.styleSheet())
            self.assertIn(TOKENS["primary"], window.btn_open_cache.styleSheet())
            self.assertIn(TOKENS["border"], window.stat_display.toHtml())
            self.assertIn(TOKENS["text_muted"], window.stat_display.toHtml())
            self.assertIn(TOKENS["field_border"], window.color_swatches["TEXT_COLOR"].styleSheet())
            self.assertFalse(window.color_swatches["BACKGROUND_COLOR"].pixmap().isNull())
            # Override badge repainted in dark warning amber!
            self.assertNotEqual(TOKENS["warning"], light_warning)
            self.assertIn(TOKENS["warning"], self._opaque_colors(top_badge.grab().toImage()))
            # Tip panel auto swatch updated to Dark Mode EDGE_COLOR (#d4d4d8)!
            self.assertTrue(
                any('fill="#d4d4d8"' in svg_of(img) for img in images(window.tip_panel.text()))
            )
            # Network thumbnail stays transparent at corners, blends onto Dark card tint,
            # and re-renders auto-colored nodes with the Dark Mode palette (#60a5fa)!
            card = self._wait_thumbnail_palette(window, "#111113")
            dark_thumb_img = card.thumbnail_box._pixmap.toImage()
            self.assertEqual(dark_thumb_img.pixelColor(1, 1).alpha(), 0)
            dark_thumb_colors = self._opaque_colors(dark_thumb_img)
            self.assertIn("#60a5fa", dark_thumb_colors)
            self.assertNotIn("#4488ff", dark_thumb_colors)
            dark_card_img = card.grab().toImage()
            thumb_rect = card.thumbnail_box.geometry()
            dark_dpr = dark_card_img.devicePixelRatio()
            dark_card_corner = dark_card_img.pixelColor(
                int(round((thumb_rect.x() + 1) * dark_dpr)),
                int(round((thumb_rect.y() + 1) * dark_dpr)),
            )
            self.assertEqual(dark_card_corner.name(), TOKENS["tint"])
            self.assertLess(dark_card_corner.lightness(), 60)
            self.assertNotEqual(dark_card_corner.name(), light_card_corner.name())

            # Focus, cursor, selection, unsaved edits, and override badge survived intact!
            self.assertIs(self.app.focusWidget(), window.inputs["ALIGNMENT_REFERENCE"])
            self.assertEqual(window.inputs["ALIGNMENT_REFERENCE"].text(), "SEQ_UNSAVED_LIVE")
            self.assertEqual(window.inputs["ALIGNMENT_REFERENCE"].cursorPosition(), 11)
            self.assertEqual(window.inputs["ALIGNMENT_REFERENCE"].selectedText(), "UNSAVED")
            self.assertAlmostEqual(window.spin_top.optionalValue(), 5.0)
            self.assertTrue(top_badge.isVisibleTo(window))

            # 4. Run Consistency Check and switch Dark -> System(Light) -> OS flip Dark in place:
            #    consistency report HTML updates live with each theme transition!
            window.run_consistency_check()
            flush(self.app)
            self.assertIsNotNone(window._last_consistency_checks)
            dark_consistency_html = window.tip_panel.text()
            self.assertIn(TOKENS["text"], dark_consistency_html)

            switched = window.switch_appearance_mode("system")
            flush(self.app)
            self.assertIs(switched, window)
            self.assertFalse(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "system")
            self.assertEqual(window.appearance_switch.icon_name(), "sun")
            light_consistency_html = window.tip_panel.text()
            self.assertNotEqual(light_consistency_html, dark_consistency_html)
            self.assertIn(TOKENS["text"], light_consistency_html)

            # Live OS dark flip via _on_system_appearance_changed updates the same window in place!
            live_dark = window._on_system_appearance_changed(True)
            flush(self.app)
            self.assertIs(live_dark, window)
            self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
            self.assertTrue(window.isVisible())
            self.assertTrue(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "system")
            self.assertEqual(window.appearance_switch.icon_name(), "moon")
            self.assertIn(TOKENS["text"], window.tip_panel.text())
            self.assertNotEqual(window.tip_panel.text(), light_consistency_html)

            # 5. Simulated running statistics state survives live switch untouched!
            window._statistics_request = ("f", "h", "global", "alignment_length", (None, None))
            window._update_statistics_button()
            window._statistics_percent = -1
            window._statistics_status_html = None
            window._show_statistics_progress(0.42)
            self.assertFalse(window.btn_stats.isEnabled())
            switched = window.switch_appearance_mode("light")
            flush(self.app)
            self.assertIs(switched, window)
            self.assertFalse(window.btn_stats.isEnabled())
            self.assertIsNotNone(window._statistics_request)
            self.assertIn("42 %", window.tip_panel.text())
            self.assertEqual(window._statistics_status_html, window.tip_panel.text())
            # Navigating away from consistency report to status did NOT let consistency report overwrite it!
            self.assertNotIn("FASTA vs HDF5", window.tip_panel.text())
            window._statistics_request = None
            window._update_statistics_button()

            # 6. Active saved-cache detail report in Tip Panel refreshes live across Light/Dark/Color/HC!
            self.assertEqual(window.cache_card_list.new_layout_index(), 1)
            self.assertFalse(window.cache_card_list.is_new_layout_index(0))
            QTest.mouseClick(card, Qt.MouseButton.LeftButton)
            flush(self.app)
            self.assertFalse(window.tip_panel.shows_tip())
            self.assertIn("version_01.h5", window.tip_panel.text())
            self.assertIn("Global (Needleman-Wunsch)", window.tip_panel.text())
            self.assertIn("3 nodes", window.tip_panel.text())
            self.assertIn("2 edges", window.tip_panel.text())
            light_cache_tip_html = window.tip_panel.text()
            self.assertIn(TOKENS["text"], light_cache_tip_html)

            self.assertIs(window.switch_appearance_mode("dark"), window)
            flush(self.app)
            dark_cache_tip_html = window.tip_panel.text()
            self.assertNotEqual(dark_cache_tip_html, light_cache_tip_html)
            self.assertIn(TOKENS["text"], dark_cache_tip_html)
            self.assertIn("version_01.h5", dark_cache_tip_html)

            self.assertIs(window.switch_theme_color("blue"), window)
            self.assertIs(window.switch_high_contrast(False), window)
            flush(self.app)
            self.assertIn("version_01.h5", window.tip_panel.text())
            self.assertIn(TOKENS["text"], window.tip_panel.text())

            self.assertIs(window.switch_appearance_mode("light"), window)
            flush(self.app)
            self.assertIn("version_01.h5", window.tip_panel.text())
            self.assertIn(TOKENS["text"], window.tip_panel.text())

            # 7. Cache header status color ("danger" when no matching cache exists) updates live too!
            from tests.config_gui_loader import choose_layout
            choose_layout(window, "umap")
            flush(self.app)
            self.assertEqual(window.lbl_cache_section_meta.text(), "No matching layout cache")
            self.assertIn(status_color("danger"), window.lbl_cache_section_meta.styleSheet())
            self.assertIn("font-weight: 600", window.lbl_cache_section_meta.styleSheet())
            light_danger = status_color("danger")
            self.assertIs(window.switch_appearance_mode("dark"), window)
            flush(self.app)
            self.assertNotEqual(status_color("danger"), light_danger)
            self.assertIn(status_color("danger"), window.lbl_cache_section_meta.styleSheet())
            self.assertIn("font-weight: 600", window.lbl_cache_section_meta.styleSheet())
            self.assertEqual(window.btn_open_cache.styleSheet(), "")

    @staticmethod
    def _opaque_colors(image):
        return {
            image.pixelColor(x, y).name()
            for x in range(image.width())
            for y in range(image.height())
            if image.pixelColor(x, y).alpha() == 255
        }


if __name__ == "__main__":
    unittest.main()
