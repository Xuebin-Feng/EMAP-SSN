# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Buttons sized by their text (desktop.Desktop_App, "Buttons Sized by Their Text").

Toggle switches and compact text buttons (such as the Config's edge-filter
switch) take their width from their text (and icon) plus BUTTON_TEXT_PADDING at
each end, so a longer text, such as a translation, widens a button instead of
being cut off. A toggle covers both of its texts, so toggling never resizes it;
it is drawn as a switch after the words its texts share.
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utilities import Hardware_Acceleration as _preload  # noqa: F401 - load torch before PySide6
from PySide6.QtGui import QColor, QFont, QFontMetrics
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QTextBrowser, QWidget,
)

from desktop.Desktop_App import (
    BUTTON_TEXT_PADDING,
    TOGGLE_SWITCH_HEIGHT,
    HighContrastButton,
    ToggleSwitch,
    clipped_button_text,
    configure_qt_application_fonts,
    fit_buttons_to_text,
)
from tests.theme_fixture import apply_theme_for_class, destroy_widget, flush_qt_widgets  # noqa: E402
from desktop.Studio_Theme import (
    SWITCH_HEIGHT,
    SWITCH_LABEL_GAP,
    SWITCH_STYLESHEET,
    SWITCH_WIDTH,
    TOKENS,
    switch_label,
)


def flush(app):
    for _ in range(4):
        app.processEvents()


def bold_advance(font, text):
    bold = QFont(font)
    bold.setBold(True)
    return QFontMetrics(bold).horizontalAdvance(text)


def switch_width(font, texts):
    """A switch's width: its texts in bold plus padding, or the drawn label and switch if wider."""
    label = switch_label(texts)
    drawn = SWITCH_WIDTH + (
        QFontMetrics(font).horizontalAdvance(label) + SWITCH_LABEL_GAP if label else 0
    )
    return max(max(bold_advance(font, text) for text in texts) + 2 * BUTTON_TEXT_PADDING, drawn)


class TextSizedTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_qt_application_fonts(cls.app)
        # Measured as shipped: the window theme's padding and borders count.
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def assert_text_shows_whole(self, button):
        """The room the button's style leaves for its text holds all of it."""
        self.assertEqual(clipped_button_text(button), 0, button.text())

    def assert_switches_fit_both_texts(self, window):
        """Every checkable button with text is a ToggleSwitch whose size fits both its texts.

        The high contrast button is an icon with no text, so it has none to fit.
        """
        switches = [button for button in window.findChildren(QPushButton)
                    if button.isCheckable() and not isinstance(button, HighContrastButton)]
        self.assertTrue(switches)
        for switch in switches:
            with self.subTest(switch=switch.objectName() or switch.text()):
                self.assertIsInstance(switch, ToggleSwitch)
                sizes, texts = set(), []
                for _ in range(2):
                    switch.toggle()
                    flush(self.app)
                    self.assert_text_shows_whole(switch)
                    sizes.add((switch.width(), switch.height()))
                    texts.append(switch.text())
                needed = switch_width(switch.font(), switch.state_texts())
                self.assertEqual(sizes, {(needed, TOGGLE_SWITCH_HEIGHT)}, texts)


class ToggleSwitchTests(TextSizedTestCase):
    def test_width_fits_the_longer_text_and_never_changes(self):
        cases = (("ON", "OFF"), ("Auto ON", "Auto OFF"),
                 # Translations may make either text the longer one.
                 ("Automatisch eingeschaltet", "AUS"), ("I", "Complètement désactivé"),
                 ("自动 开", "自动 关"))
        for on_text, off_text in cases:
            with self.subTest(on=on_text, off=off_text):
                switch = ToggleSwitch(on_text, off_text)
                self.addCleanup(switch.deleteLater)
                switch.show()
                expected = switch_width(switch.font(), (off_text, on_text))
                # The texts in bold, padded, as the pill it replaced was sized.
                self.assertGreaterEqual(
                    expected,
                    max(bold_advance(switch.font(), text) for text in (on_text, off_text))
                    + 2 * BUTTON_TEXT_PADDING,
                )
                for checked in (False, True, False, True):
                    switch.setChecked(checked)
                    flush(self.app)
                    self.assertEqual(switch.text(), on_text if checked else off_text)
                    self.assertEqual(switch.styleSheet(), SWITCH_STYLESHEET)
                    self.assertEqual(
                        (switch.width(), switch.height()), (expected, TOGGLE_SWITCH_HEIGHT)
                    )
                    self.assert_text_shows_whole(switch)

    def test_the_label_is_the_words_both_texts_share(self):
        self.assertEqual(switch_label(("OFF", "ON")), "")
        self.assertEqual(switch_label(("Auto OFF", "Auto ON")), "Auto")
        self.assertEqual(switch_label(("自动 关", "自动 开")), "自动")
        self.assertEqual(switch_label(("关闭", "开启")), "")

    def test_the_drawn_switch_fits_and_its_knob_moves(self):
        for texts in (("ON", "OFF"), ("Auto ON", "Auto OFF")):
            with self.subTest(texts=texts):
                switch = ToggleSwitch(*texts)
                self.addCleanup(switch.deleteLater)
                label = switch_label(switch.state_texts())
                left = (switch.fontMetrics().horizontalAdvance(label) + SWITCH_LABEL_GAP
                        if label else 0)
                self.assertLessEqual(left + SWITCH_WIDTH, switch.width())
                # The knob's centre when off and when on, in the middle row.
                y = TOGGLE_SWITCH_HEIGHT // 2
                knob = SWITCH_HEIGHT // 2
                off_x, on_x = left + knob, left + SWITCH_WIDTH - knob
                colours = {}
                for checked in (False, True):
                    switch.setChecked(checked)
                    image = switch.grab().toImage()
                    colours[checked] = (image.pixelColor(off_x, y), image.pixelColor(on_x, y))
                white = QColor("#ffffff")
                # Off: the white knob sits left, on the light track; on: it sits right, on the dark track.
                self.assertEqual(colours[False][0], white)
                self.assertEqual(colours[False][1], QColor(TOKENS["switch_off"]))
                self.assertEqual(colours[True][1], white)
                self.assertEqual(colours[True][0], QColor(TOKENS["switch_on"]))

    def test_a_new_switch_reads_off_until_checked(self):
        switch = ToggleSwitch()
        self.addCleanup(switch.deleteLater)
        self.assertTrue(switch.isCheckable())
        self.assertFalse(switch.isChecked())
        self.assertEqual((switch.text(), switch.styleSheet()), ("OFF", SWITCH_STYLESHEET))
        switch.setChecked(True)
        self.assertEqual((switch.text(), switch.styleSheet()), ("ON", SWITCH_STYLESHEET))


class FitButtonsToTextTests(TextSizedTestCase):
    def test_buttons_share_the_widest_text_plus_padding(self):
        buttons = [QPushButton(text) for text in ("Pick", "A label a translation made longer")]
        for button in buttons:
            self.addCleanup(button.deleteLater)
        width = fit_buttons_to_text(*buttons)
        widest = QFontMetrics(buttons[0].font()).horizontalAdvance(buttons[1].text())
        self.assertEqual(width, widest + 2 * BUTTON_TEXT_PADDING)
        for button in buttons:
            self.assertEqual((button.minimumWidth(), button.maximumWidth()), (width, width))
            self.assert_text_shows_whole(button)

    def test_a_style_that_keeps_more_room_than_the_padding_still_shows_all_text(self):
        """Stylesheet padding wider than the padding would clip; the width grows."""
        button = QPushButton("Export")
        self.addCleanup(button.deleteLater)
        button.setStyleSheet("padding: 10px 30px;")
        width = fit_buttons_to_text(button)
        self.assertGreater(
            width, button.fontMetrics().horizontalAdvance("Export") + 2 * BUTTON_TEXT_PADDING
        )
        self.assert_text_shows_whole(button)

    def test_text_is_measured_as_the_button_shows_it(self):
        """'&&' shows as '&', and a lone '&' only marks the shortcut key."""
        from desktop.Desktop_App import text_button_width

        button = QPushButton("Save && Run")
        self.addCleanup(button.deleteLater)
        metrics = QFontMetrics(button.font())
        for text, shown in (("Save && Run", "Save & Run"), ("&Export", "Export")):
            with self.subTest(text=text):
                self.assertEqual(
                    text_button_width([text], button.font()),
                    metrics.horizontalAdvance(shown) + 2 * BUTTON_TEXT_PADDING,
                )
        width = fit_buttons_to_text(button)
        self.assertEqual(width, metrics.horizontalAdvance("Save & Run") + 2 * BUTTON_TEXT_PADDING)

    def test_text_is_measured_in_the_font_a_stylesheet_sets(self):
        window = QMainWindow()
        self.addCleanup(window.deleteLater)
        window.setStyleSheet("QWidget#panel QPushButton { font-size: 24pt; font-weight: bold; }")
        panel = QWidget()
        panel.setObjectName("panel")
        window.setCentralWidget(panel)
        styled = QPushButton("Meta Data", panel)
        plain = QPushButton("Meta Data")
        self.addCleanup(plain.deleteLater)
        self.assertGreater(fit_buttons_to_text(styled), fit_buttons_to_text(plain))
        self.assertTrue(styled.font().bold())
        self.assertEqual(
            styled.width(),
            styled.fontMetrics().horizontalAdvance("Meta Data") + 2 * BUTTON_TEXT_PADDING,
        )


class ConfigWindowTests(TextSizedTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from tests.config_gui_loader import load_config_namespace, open_config_window

        cls.namespace = load_config_namespace()
        cls.open_config_window = staticmethod(open_config_window)
        cls.temp_directory = tempfile.TemporaryDirectory()
        cls.window = open_config_window(cls.namespace["ConfigGUI"], cls.temp_directory.name)
        cls.window.show()
        flush(cls.app)

    @classmethod
    def tearDownClass(cls):
        destroy_widget(cls.window, cls.app)
        cls.window = None
        cls.temp_directory.cleanup()

    def test_switches_fit_both_texts(self):
        self.assert_switches_fit_both_texts(self.window)

    def test_color_pick_buttons_use_palette_icon_and_edge_switch_fits_its_text(self):
        """Color pickers use 30 px palette icon buttons; compact text buttons fit longer translations."""
        picks = [
            button for button in self.window.findChildren(QPushButton)
            if button.objectName() == "colorPickButton"
        ]
        self.assertEqual(len(picks), 7)
        for button in picks:
            self.assertEqual(button.text(), "")
            self.assertFalse(button.icon().isNull())
            self.assertEqual(button.property("role"), "icon")
            self.assertEqual(button.width(), 30)
            self.assertEqual(button.toolTip(), "Pick color")
            self.assertEqual(button.accessibleName(), "Pick color")

        # Verify Config's compact text button (edge filter switch) fits both its texts without clipping.
        switch_btn = self.window.btn_switch_edge_filter
        self.assert_text_shows_whole(switch_btn)
        switch_btn.click()
        flush(self.app)
        self.assert_text_shows_whole(switch_btn)
        switch_btn.click()
        flush(self.app)


class ToolsWindowTests(TextSizedTestCase):
    @classmethod
    def setUpClass(cls):
        import json
        import EMAPSSN_Tools
        from tools.tool_helpers.Tool_Pipeline import DEFAULT_DIRECTORY_PATHS

        super().setUpClass()
        cls._temp_dir = tempfile.TemporaryDirectory()
        root = Path(cls._temp_dir.name)
        document = {
            "DIRECTORIES": {
                key: str(root / relative_path)
                for key, relative_path in DEFAULT_DIRECTORY_PATHS.items()
            }
        }
        (root / "tools_settings.json").write_text(json.dumps(document, indent=4), encoding="utf-8")
        cls._root_patch = patch.object(EMAPSSN_Tools, "_PROJECT_ROOT", str(root))
        cls._browser_patch = patch("EMAPSSN_Tools.ResponsiveTextBrowser", QTextBrowser)
        cls._root_patch.start()
        cls._browser_patch.start()
        cls.window = EMAPSSN_Tools.ToolsGUI()
        cls.window.resize(1800, 1000)
        cls.window.show()
        flush(cls.app)

    @classmethod
    def tearDownClass(cls):
        destroy_widget(cls.window, cls.app)
        cls.window = None
        cls._browser_patch.stop()
        cls._root_patch.stop()
        cls._temp_dir.cleanup()

    def open_tools_window(self, **replacements):
        """A Tools window built while EMAPSSN_Tools uses ``replacements``."""
        import contextlib
        import EMAPSSN_Tools

        with contextlib.ExitStack() as stack:
            for name, replacement in replacements.items():
                stack.enter_context(patch.object(EMAPSSN_Tools, name, replacement))
            window = EMAPSSN_Tools.ToolsGUI()
        self.addCleanup(destroy_widget, window, self.app)
        window.resize(1800, 1000)
        window.show()
        flush(self.app)
        return window

    def assert_cards_share_one_section_edge(self, window):
        """On every tab, each card's buttons fit their text inside the left
        section, and its title and fields start at one shared x after it.
        Returns that x and the widest row of header buttons."""
        from PySide6.QtCore import QPoint
        from PySide6.QtWidgets import QFormLayout, QLabel
        from desktop.Desktop_App import text_button_width

        starts, action_widths, checked = set(), [], 0
        for index in range(window.tabs.count()):
            window.tabs.setCurrentIndex(index)
            flush(self.app)
            for form in window._tool_form_layouts:
                card = form.parentWidget()
                if not card.isVisible():
                    continue
                title = card.findChild(QLabel, "toolTitle")
                header = title.parentWidget()
                starts.add(header.property("sharedTitleStartX"))
                title_x = title.mapTo(card, QPoint()).x()
                buttons = header.findChildren(QPushButton)
                action_widths.append(buttons[0].parentWidget().sizeHint().width())
                for button in buttons:
                    with self.subTest(tab=index, button=button.text()):
                        self.assertEqual(
                            button.width(), text_button_width([button.text()], button.font())
                        )
                        self.assert_text_shows_whole(button)
                        self.assertLessEqual(
                            button.mapTo(card, QPoint(button.width(), 0)).x(),
                            title_x - form.horizontalSpacing(),
                        )
                for row in range(form.rowCount()):
                    label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
                    field = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
                    if label is None or field is None or field.widget() is None:
                        continue
                    with self.subTest(tab=index, label=label.widget().text()):
                        self.assertEqual(field.widget().mapTo(card, QPoint()).x(), title_x)
                    checked += 1
        self.assertGreater(checked, 20)
        self.assertEqual(len(starts), 1)
        return starts.pop(), max(action_widths)

    def test_switches_fit_both_texts(self):
        self.assert_switches_fit_both_texts(self.window)

    def test_cards_split_into_left_and_right_sections_on_every_tab(self):
        self.assert_cards_share_one_section_edge(self.window)

    def test_longer_button_texts_widen_every_left_section(self):
        """Header button texts about twice as long, as a translation may make
        them, push every card's title and fields right, on every tab."""
        english_start, _ = self.assert_cards_share_one_section_edge(self.window)

        class LongerButton(QPushButton):
            def __init__(self, text="", *args, **kwargs):
                if text in ("Save && Run", "Export", "Save Directories"):
                    text = f"{text} {'~' * len(text)}"
                super().__init__(text, *args, **kwargs)

        window = self.open_tools_window(QPushButton=LongerButton)
        start, widest_actions = self.assert_cards_share_one_section_edge(window)
        spacing = window._tool_form_layouts[0].horizontalSpacing()
        self.assertGreater(start, english_start)
        self.assertEqual(start, widest_actions + spacing)


if __name__ == "__main__":
    unittest.main()
