# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Config's Low Resource Mode section (EMAPSSN_Config.py, Visual Effects tab).

Under a padded line like the saved-config row's (the tab's sections have no
titles), a switch per category (Fewer Edges Drawn While Moving, No Zoom
Animation, Update Colors After Mouse Release, Update Web Pages After Mouse
Release) and Show Frame Rate (FPS), all off by default. The section uses an
adaptive 3 -> 2 -> 1 column layout (AdaptiveSwitchGridLayout): three columns
in two rows (3 + 2) when wide, two columns in three rows (2 + 2 + 1) at medium
widths (aligning column 1 with the colour grid above when both are two-column
and both switch columns fit), and one column in five rows when narrow. Within
every active column, labels take that column's longest label's width and its
switches align vertically a LOW_RESOURCE_SWITCH_GAP after them, independent of
the window's shared label column and the colour fields above. These tests check
the section's place, spacing, adaptive 3 -> 2 -> 1 transitions in English and
Chinese, zero clipping/overlap/horizontal scroll across repeated resizes,
independence from the shared label column, saving and loading, legacy single
switch migration, tips, and UMAP/PaCMAP enabled state.
The settings themselves are in test_low_resource_mode.
"""
import json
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

from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402
from desktop.Viewer_Motion import MIN_SUBSET_SEGMENTS  # noqa: E402
from desktop.Viewer_State import (  # noqa: E402
    DESKTOP_VISUAL_PROFILE_DEFAULTS, LEGACY_LOW_RESOURCE_KEY, LOW_RESOURCE_DEFAULTS, VISUAL_PROFILE_DEFAULTS,
    migrate_low_resource_mode,
)
from tests.config_gui_loader import choose_layout  # noqa: E402
from tests.theme_fixture import apply_theme_for_class, destroy_widget, flush_qt_widgets  # noqa: E402

# Every key of the Visual Effects tab's profile, as the desktop Config has them.
WINDOW_VISUAL_DEFAULTS = {**VISUAL_PROFILE_DEFAULTS, **DESKTOP_VISUAL_PROFILE_DEFAULTS}
SWITCHES = ("FEWER_EDGES_WHILE_MOVING", "LOW_RESOURCE_ANIMATIONS", "LOW_RESOURCE_DRAWING",
            "LOW_RESOURCE_WEBSERVER", "SHOW_FPS")
OLD_CATEGORIES = tuple(LOW_RESOURCE_DEFAULTS)   # what LOW_RESOURCE_MODE stood for
LABELS = {"FEWER_EDGES_WHILE_MOVING": "Fewer Edges Drawn While Moving:",
          "LOW_RESOURCE_ANIMATIONS": "No Zoom Animation:",
          "LOW_RESOURCE_DRAWING": "Update Colors After Mouse Release:",
          "LOW_RESOURCE_WEBSERVER": "Update Web Pages After Mouse Release:",
          "SHOW_FPS": "Show Frame Rate (FPS):"}


class SectionGeometry:
    """The section's adaptive 3 -> 2 -> 1 geometry, checked in cls.window / cls.namespace.

    A mixin: the English and the Chinese test classes run these on windows
    built under each language.
    """

    ROWS_BY_COLS = {
        3: (
            ("FEWER_EDGES_WHILE_MOVING", "LOW_RESOURCE_ANIMATIONS", "LOW_RESOURCE_DRAWING"),
            ("LOW_RESOURCE_WEBSERVER", "SHOW_FPS"),
        ),
        2: (
            ("FEWER_EDGES_WHILE_MOVING", "LOW_RESOURCE_ANIMATIONS"),
            ("LOW_RESOURCE_DRAWING", "LOW_RESOURCE_WEBSERVER"),
            ("SHOW_FPS",),
        ),
        1: tuple((key,) for key in SWITCHES),
    }
    COLOUR_SECOND_LABELS = ("TEXT_COLOR", "HOVER_COLOR", "EDGE_COLOR")
    # Whether the section's widest label is wider than the shared label column
    # (it is in English; Chinese labels are shorter than the column's 190 px).
    WIDER_THAN_LABEL_COLUMN = True

    def x(self, widget, window=None):
        from PySide6.QtCore import QPoint
        return widget.mapTo(window or self.window, QPoint(0, 0)).x()

    def y(self, widget, window=None):
        from PySide6.QtCore import QPoint
        return widget.mapTo(window or self.window, QPoint(0, 0)).y()

    def natural(self, label):
        """A label's own width: a fresh copy, as a fixed-width one hints its fixed width."""
        from PySide6.QtWidgets import QLabel, QStackedWidget
        if isinstance(label, QStackedWidget):       # the Inputs tab's per-mode labels
            return max(self.natural(label.widget(i)) for i in range(label.count()))
        fresh = QLabel(label.text())
        fresh.setFont(label.font())
        try:
            return fresh.sizeHint().width()
        finally:
            fresh.deleteLater()

    def field(self, key, window=None):
        """The cell a setting's input fills: its wrapper, or the input itself."""
        widget = (window or self.window).inputs[key]
        parent = widget.parentWidget()
        return parent if parent.objectName() == "wrapper" else widget

    def section(self, window=None):
        """The Low Resource Mode section widget on Tab 3."""
        win = window or self.window
        return win.tabs.widget(2).widget().findChild(QWidget, "lowResourceSection")

    def row_group(self, key, window=None):
        """The row layout's widget a setting's label is in."""
        return (window or self.window).labels[key].parentWidget()

    def assert_label_texts(self):
        raise NotImplementedError

    def long_label_window(self, size=None):
        """A window built with every label much longer, as a translation may make it, at
        the narrowest width the window allows: the section stacks there in any language."""
        QLabel = self.namespace["QLabel"]

        class LongLabel(QLabel):
            def __init__(self, text="", *args, **kwargs):
                if isinstance(text, str) and text:
                    text = f"{text} {'~' * max(len(text) // 2, 24)}"
                super().__init__(text, *args, **kwargs)

        return self.window_with_labels(LongLabel)

    def window_with_labels(self, label_class):
        """A window built with label_class in place of QLabel, at the narrowest width it allows."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        from tests.config_gui_loader import open_config_window
        with mock.patch.dict(self.namespace, {"QLabel": label_class}):
            window = open_config_window(self.namespace["ConfigGUI"], temp.name)
        window._cache_hash_request_id += 1
        for worker in window._cache_hash_workers.values():
            worker.requestInterruption()
            worker.wait()
        window._cache_hash_workers.clear()
        self.addCleanup(destroy_widget, window, self.app)
        window.show()
        window.tabs.setCurrentIndex(2)
        window.resize(window.minimumSizeHint().width(), 1500)
        for _ in range(4):
            self.app.processEvents()
        return window

    def resize_section(self, target_width, window=None):
        """Resize window and splitter so lowResourceSection gets target_width when reachable."""
        window = window or self.window
        section = self.section(window)
        scroll = window.tabs.widget(2)
        chrome = scroll.width() - section.width()
        tab_width = max(scroll.minimumWidth(), target_width + chrome)
        right_min = max(326, window.right_panel.minimumSizeHint().width())
        window.resize(max(window.minimumSizeHint().width(), tab_width + right_min + 40), 900)
        window.main_split.setSizes([tab_width + 4, right_min])
        for _ in range(4):
            self.app.processEvents()
        delta = target_width - section.width()
        if delta != 0:
            left, right = window.main_split.sizes()
            if right - delta < right_min:
                window.resize(window.width() + (right_min - (right - delta)), 900)
                for _ in range(2):
                    self.app.processEvents()
                left, right = window.main_split.sizes()
            window.main_split.setSizes([max(1, left + delta), max(right_min, right - delta)])
            for _ in range(4):
                self.app.processEvents()
        return section.width()

    def assert_section_invariants(self, expected_cols, window=None, *, check_no_horizontal_scroll=True):
        """Check exact row/column grouping, label widths, switch alignment, containment, and zero scroll."""
        window = window or self.window
        section = self.section(window)
        layout = section.layout()
        scroll = window.tabs.widget(2)
        page = scroll.widget()
        gap = self.namespace["LOW_RESOURCE_SWITCH_GAP"]
        row_gap = self.namespace["CONFIG_TAB_ROW_SPACING"]
        margin = self.x(window.labels["NODE_SIZE"], window)
        expected_rows = self.ROWS_BY_COLS[expected_cols]

        self.assertEqual(section.property("columnCount"), expected_cols)
        self.assertEqual(section.property("stacked"), expected_cols == 1)
        self.assertEqual(section.height(), layout.heightForWidth(section.width()))
        if check_no_horizontal_scroll:
            self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)

        # Row ordering and grouping.
        tops = [self.y(window.labels[keys[0]], window) for keys in expected_rows]
        self.assertEqual(tops, sorted(set(tops)))
        rows_seen = [[key for key in SWITCHES if self.y(window.labels[key], window) == top]
                     for top in tops]
        self.assertEqual(rows_seen, [list(keys) for keys in expected_rows])

        # Exact vertical spacing between consecutive rows.
        for prev_keys, next_keys in zip(expected_rows, expected_rows[1:]):
            prev_bottom = max(self.y(window.labels[k], window) + window.labels[k].height()
                              for k in prev_keys)
            next_top = min(self.y(window.labels[k], window) for k in next_keys)
            self.assertEqual(next_top - prev_bottom, row_gap)

        # Per-column label widths, x alignment, switch alignment, and non-clipping.
        col_xs = []
        col_right_edges = []
        for col in range(expected_cols):
            col_keys = [row[col] for row in expected_rows if len(row) > col]
            expected_label_w = max(self.natural(window.labels[k]) for k in col_keys)
            xs = {self.x(window.labels[k], window) for k in col_keys}
            self.assertEqual(len(xs), 1, (expected_cols, col, xs))
            col_x = next(iter(xs))
            col_xs.append(col_x)
            if col == 0:
                self.assertEqual(col_x, margin)
                self.assertEqual(col_x, self.x(window.labels["BACKGROUND_COLOR"], window))
            field_xs = set()
            max_field_right = 0
            for key in col_keys:
                label = window.labels[key]
                field = self.field(key, window)
                switch = window.inputs[key]
                with self.subTest(cols=expected_cols, col=col, key=key):
                    self.assertEqual(label.width(), expected_label_w)
                    self.assertGreaterEqual(label.width(), self.natural(label))
                    self.assertEqual(self.x(field, window), col_x + expected_label_w + gap)
                    self.assertEqual(self.x(switch, window), self.x(field, window))
                    self.assertGreaterEqual(field.width(), switch.width())
                    self.assertGreaterEqual(switch.width(), switch.sizeHint().width())
                field_xs.add(self.x(field, window))
                max_field_right = max(max_field_right, self.x(field, window) + field.width())
            self.assertEqual(len(field_xs), 1, (expected_cols, col, field_xs))
            col_right_edges.append(max_field_right)

        # Inter-column spacing is at least layout.column_spacing.
        for col in range(expected_cols - 1):
            self.assertGreaterEqual(col_xs[col + 1] - col_right_edges[col], layout.column_spacing)

        # All direct child widgets fit strictly inside section.rect() with zero overlap.
        children = [layout.itemAt(i).widget() for i in range(layout.count())]
        for index, child in enumerate(children):
            self.assertTrue(section.rect().contains(child.geometry()), child)
            for other in children[index + 1:]:
                self.assertFalse(child.geometry().intersects(other.geometry()), (child, other))

        # Section stays within tab content bounds.
        content_right = self.x(page, window) + page.width() - (margin - self.x(page, window))
        for key in SWITCHES:
            field = self.field(key, window)
            self.assertLessEqual(self.x(field, window) + field.width(), content_right, key)

    def test_wide_width_lays_out_three_columns_in_two_rows(self):
        window = self.window
        gap = self.namespace["LOW_RESOURCE_SWITCH_GAP"]
        self.assertEqual(gap, 2 * self.namespace["CONFIG_FIELD_HORIZONTAL_SPACING"])
        self.assert_label_texts()
        layout = self.section().layout()
        size = window.size()
        split = window.main_split.sizes()
        try:
            self.resize_section(layout.width_for_columns(3) + 120)
            self.assert_section_invariants(3)
            # Visual gaps between columns 0->1 and 1->2 stay balanced (within 1 px).
            sw0_right = self.x(window.inputs["FEWER_EDGES_WHILE_MOVING"]) + window.inputs["FEWER_EDGES_WHILE_MOVING"].width()
            lbl1_x = self.x(window.labels["LOW_RESOURCE_ANIMATIONS"])
            sw1_right = self.x(window.inputs["LOW_RESOURCE_ANIMATIONS"]) + window.inputs["LOW_RESOURCE_ANIMATIONS"].width()
            lbl2_x = self.x(window.labels["LOW_RESOURCE_DRAWING"])
            self.assertLessEqual(abs((lbl1_x - sw0_right) - (lbl2_x - sw1_right)), 1)
        finally:
            window.resize(size)
            window.main_split.setSizes(split)
            for _ in range(4):
                self.app.processEvents()

    def test_medium_width_lays_out_two_columns_in_three_rows(self):
        window = self.window
        layout = self.section().layout()
        colour = self.row_group("TEXT_COLOR")
        w2 = layout.width_for_columns(2)
        w3 = layout.width_for_columns(3)
        self.assertLess(w2, w3)
        size = window.size()
        split = window.main_split.sizes()
        try:
            # Test a medium width cleanly between 2-col and 3-col breakpoints.
            target = (w2 + w3) // 2
            actual = self.resize_section(target)
            self.assertGreaterEqual(actual, w2)
            self.assertLess(actual, w3)
            self.assert_section_invariants(2)

            # When the colour grid is also two-column in this 2-col band (e.g. English),
            # column 1 aligns with Text Color's x whenever both switch columns fit.
            colour_wide = colour.layout()._wide_width()
            if colour_wide < w3:
                aligned_target = max(colour_wide, w2) + min(20, (w3 - max(colour_wide, w2)) // 2)
                if aligned_target < w3:
                    self.resize_section(aligned_target)
                    self.assert_section_invariants(2)
                    self.assertFalse(colour.property("stacked"))
                    second_col_x = self.x(window.labels["TEXT_COLOR"])
                    for key in ("LOW_RESOURCE_ANIMATIONS", "LOW_RESOURCE_WEBSERVER"):
                        self.assertEqual(self.x(window.labels[key]), second_col_x, key)
        finally:
            window.resize(size)
            window.main_split.setSizes(split)
            for _ in range(4):
                self.app.processEvents()

    def test_narrow_width_collapses_to_one_column_in_five_rows(self):
        # A window with longer labels always collapses to 1 column at minimum width in any language.
        window = self.long_label_window()
        self.assert_section_invariants(1, window, check_no_horizontal_scroll=False)
        # In languages where 2 columns exceed the narrowest standard tab width (English),
        # the normal window itself collapses to 1 column when narrowed, with zero horizontal scroll.
        layout = self.section().layout()
        size = self.window.size()
        split = self.window.main_split.sizes()
        try:
            actual = self.resize_section(layout.width_for_columns(2) - 20)
            if self.WIDER_THAN_LABEL_COLUMN:
                self.assertLess(actual, layout.width_for_columns(2))
            if actual < layout.width_for_columns(2):
                self.assert_section_invariants(1)
        finally:
            self.window.resize(size)
            self.window.main_split.setSizes(split)
            for _ in range(4):
                self.app.processEvents()

    def test_repeated_resize_transitions_keep_valid_geometry_and_zero_horizontal_scroll(self):
        window = self.window
        layout = self.section().layout()
        w2 = layout.width_for_columns(2)
        w3 = layout.width_for_columns(3)
        size = window.size()
        split = window.main_split.sizes()
        seen_cols = set()
        # Wide -> medium -> narrow -> medium -> wide -> exact breakpoints -> narrow -> wide.
        targets = [
            w3 + 220,
            (w2 + w3) // 2,
            w2 - 30,
            w2,
            w3 - 1,
            w3,
            w3 + 400,
            w2 - 50,
            (w2 + w3) // 2,
            w3 + 150,
        ]
        try:
            for target in targets:
                actual = self.resize_section(target)
                expected_cols = layout.column_count_for_width(actual)
                seen_cols.add(expected_cols)
                with self.subTest(target=target, actual=actual, expected_cols=expected_cols):
                    self.assert_section_invariants(expected_cols)
        finally:
            window.resize(size)
            window.main_split.setSizes(split)
            for _ in range(4):
                self.app.processEvents()
        self.assertIn(3, seen_cols)
        self.assertIn(2, seen_cols)
        if self.WIDER_THAN_LABEL_COLUMN:
            self.assertIn(1, seen_cols)

    def test_long_switch_labels_adapt_cleanly_across_all_three_modes_without_clipping(self):
        """Long switch labels transition 1 -> 2 (balanced fallback when colour grid's
        second column is too tight, then aligned when it fits) -> 3 without clipping."""
        QLabel = self.namespace["QLabel"]
        texts = {self.window.labels[key].text() for key in SWITCHES}

        class LongSwitchLabel(QLabel):
            def __init__(self, text="", *args, **kwargs):
                if text in texts:
                    text = f"{text} {'~' * 50}"
                super().__init__(text, *args, **kwargs)

        window = self.window_with_labels(LongSwitchLabel)
        layout = self.section(window).layout()
        w2 = layout.width_for_columns(2)
        w3 = layout.width_for_columns(3)
        colour = self.row_group("TEXT_COLOR", window)
        self.assertGreater(w2, colour.layout()._wide_width())

        # Narrow -> 1 column
        self.resize_section(w2 - 40, window)
        self.assert_section_invariants(1, window)
        # Just wide enough for 2 columns -> 2 columns without clipping (even if colour grid col 1 is tighter)
        self.resize_section(w2 + 4, window)
        self.assert_section_invariants(2, window)
        # Wide enough for 3 columns -> 3 columns in 2 rows
        self.resize_section(w3 + 60, window)
        self.assert_section_invariants(3, window)
        # Compress back down: 3 -> 2 -> 1
        self.resize_section((w2 + w3) // 2, window)
        self.assert_section_invariants(2, window)
        self.resize_section(w2 - 40, window)
        self.assert_section_invariants(1, window)

    def test_the_section_leaves_the_shared_columns_as_they_were(self):
        from desktop.Adaptive_Switch_Grid import AdaptiveSwitchGridLayout
        window = self.window
        section = {window.labels[key] for key in SWITCHES}
        column = list(dict.fromkeys(window._label_column))
        # Not in the window's shared label column, which is the longest of the other labels.
        self.assertFalse(section & set(column))
        self.assertEqual(window.label_column_width, max(self.natural(label) for label in column))
        # The colour grid's second column fits the colour labels alone ("Connected Node
        # Color:" in English), not "Update Web Pages After Mouse Release:".
        second = [window.labels[key] for key in self.COLOUR_SECOND_LABELS]
        widest = max(self.natural(label) for label in second)
        for label in second:
            with self.subTest(label=label.text()):
                self.assertEqual(label.width(), widest)
        section_widest = max(self.natural(label) for label in section)
        self.assertGreater(section_widest, widest)
        if self.WIDER_THAN_LABEL_COLUMN:
            self.assertGreater(section_widest, window.label_column_width)
        else:
            self.assertLess(section_widest, window.label_column_width)
        # The section is its own adaptive grid below the colour rows, not cells of it.
        sec_widget = self.section()
        self.assertIsInstance(sec_widget.layout(), AdaptiveSwitchGridLayout)
        for key in SWITCHES:
            self.assertIs(window.labels[key].parentWidget(), sec_widget, key)
            self.assertIs(self.field(key).parentWidget(), sec_widget, key)
        self.assertNotEqual(self.row_group("TEXT_COLOR").objectName(), "lowResourceSection")

    def test_no_tab_needs_more_than_the_minimum_width_it_keeps(self):
        window = self.window
        floor = window.minimumSizeHint().width()
        for index in range(window.tabs.count()):
            scroll = window.tabs.widget(index)
            with self.subTest(tab=index):
                self.assertLessEqual(scroll.widget().minimumSizeHint().width(), scroll.minimumWidth())
        # The section does not set the window's minimum: without it the window needs the same width.
        section = self.section()
        try:
            section.setVisible(False)
            self.app.processEvents()
            self.assertEqual(window.minimumSizeHint().width(), floor)
        finally:
            section.setVisible(True)
            self.app.processEvents()


class ConfigSectionTests(SectionGeometry, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from utilities import Hardware_Acceleration  # noqa: F401 - torch before PySide6
        from tests.config_gui_loader import load_config_namespace, open_config_window

        cls.namespace = load_config_namespace()
        cls.app = QApplication.instance() or QApplication([])
        cls.namespace["configure_qt_application_fonts"](cls.app)
        apply_theme_for_class(cls, cls.app)
        cls.temp = tempfile.TemporaryDirectory()
        cls.window = open_config_window(cls.namespace["ConfigGUI"], cls.temp.name)
        cls.window._cache_hash_request_id += 1
        for worker in cls.window._cache_hash_workers.values():
            worker.requestInterruption()
            worker.wait()
        cls.window._cache_hash_workers.clear()
        cls.window.resize(1300, 900)
        cls.window.show()
        cls.window.tabs.setCurrentIndex(2)
        cls.app.processEvents()

    @classmethod
    def tearDownClass(cls):
        destroy_widget(cls.window, cls.app)
        cls.window = None
        cls.temp.cleanup()

    def assert_label_texts(self):
        for key, text in LABELS.items():
            self.assertEqual(self.window.labels[key].text(), text, key)

    @staticmethod
    def containing_layout(layout, widget):
        for index in range(layout.count()):
            item = layout.itemAt(index)
            if item.widget() is widget:
                return layout, index
            if item.layout() is not None:
                found = ConfigSectionTests.containing_layout(item.layout(), widget)
                if found is not None:
                    return found
        return None

    def test_the_section_sits_under_a_line_like_the_saved_config_one(self):
        from PySide6.QtWidgets import QFrame, QLabel
        separator = self.window.findChild(QFrame, "lowResourceSeparator")
        saved_config = self.window.profile_separators["visual_effects"]
        self.assertIs(separator, self.window.low_resource_separator)
        self.assertEqual(separator.property("role"), "separator")
        self.assertEqual(separator.height(), saved_config.height())
        self.assertEqual(separator.parentWidget().layout().contentsMargins(),
                         saved_config.parentWidget().layout().contentsMargins())
        # Under the last colour row, over the switches, with no title: the
        # tab's other sections have none.
        self.assertLess(self.y(self.window.inputs["NODE_BOUNDARY_COLOR"]), self.y(separator))
        self.assertLess(self.y(separator), self.y(self.window.inputs["FEWER_EDGES_WHILE_MOVING"]))
        self.assertIsNone(self.window.findChild(QLabel, "lowResourceTitle"))
        page = self.window.tabs.widget(2).widget()
        self.assertFalse([label.text() for label in page.findChildren(QLabel)
                          if label.text() in ("Low Resource Mode", "Low Resource Mode:")])

        # The rows above and below keep the saved-config line's distances to it.
        def gaps(wrapper):
            layout, index = self.containing_layout(wrapper.parentWidget().layout(), wrapper)
            above, below = layout.itemAt(index - 1).geometry(), layout.itemAt(index + 1).geometry()
            line = wrapper.geometry()
            return line.top() - above.bottom(), below.top() - line.bottom()
        self.assertEqual(gaps(separator.parentWidget()), gaps(saved_config.parentWidget()))

    def test_the_switches_are_toggle_switches_with_tips(self):
        from desktop.Desktop_App import ToggleSwitch
        for key in SWITCHES:
            with self.subTest(key=key):
                self.assertIsInstance(self.window.inputs[key], ToggleSwitch)
                self.assertIn(key, self.window.tip_db_keys)

    def test_the_section_is_clear_of_the_shared_label_column_in_the_wide_window_too(self):
        # In English the section's labels are wider than the shared label column, yet the
        # fields of every other row still start at that column.
        window = self.window
        self.assertGreater(max(self.natural(window.labels[key]) for key in SWITCHES),
                           window.label_column_width)
        self.assertEqual(self.x(self.field("NODE_SIZE")),
                         self.x(window.labels["NODE_SIZE"]) + window.label_column_width
                         + self.namespace["CONFIG_FIELD_HORIZONTAL_SPACING"])

    def test_all_off_by_default_and_saved_as_the_categories(self):
        window = self.window
        for key in SWITCHES:
            self.assertFalse(window.inputs[key].isChecked(), key)
        chosen = {"FEWER_EDGES_WHILE_MOVING": True, "LOW_RESOURCE_ANIMATIONS": False,
                  "LOW_RESOURCE_DRAWING": True, "LOW_RESOURCE_WEBSERVER": False, "SHOW_FPS": True}
        for key, value in chosen.items():
            window.inputs[key].setChecked(value)
        try:
            for key, value in chosen.items():
                self.assertIs(window.collect_data()[key], value)
            custom = dict(window._custom_settings, **{LEGACY_LOW_RESOURCE_KEY: True})
            with mock.patch.object(window, "_custom_settings", migrate_low_resource_mode(custom)):
                writes, custom_settings, _, _ = window._prepare_profile_writes()
            self.assertNotIn(LEGACY_LOW_RESOURCE_KEY, custom_settings)
            for key, value in chosen.items():
                self.assertIs(custom_settings[key], value, key)
            # And back: a saved visual profile loads into the switches.
            window._apply_profile_data("visual_effects", dict(WINDOW_VISUAL_DEFAULTS))
            self.assertFalse(any(window.inputs[key].isChecked() for key in SWITCHES))
            window._apply_profile_data("visual_effects", {**WINDOW_VISUAL_DEFAULTS, **chosen})
            self.assertEqual({key: window.inputs[key].isChecked() for key in SWITCHES}, chosen)
        finally:
            window._apply_profile_data("visual_effects", dict(WINDOW_VISUAL_DEFAULTS))

    def test_settings_files_and_profiles_with_the_old_switch_load_as_the_categories(self):
        gui = self.namespace["ConfigGUI"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "viewer_settings.json"
            cases = (({LEGACY_LOW_RESOURCE_KEY: True}, {key: True for key in OLD_CATEGORIES}),
                     ({LEGACY_LOW_RESOURCE_KEY: False}, {key: False for key in OLD_CATEGORIES}),
                     ({LEGACY_LOW_RESOURCE_KEY: True, "LOW_RESOURCE_WEBSERVER": False},
                      {"LOW_RESOURCE_WEBSERVER": False}))
            for saved, expected in cases:
                with self.subTest(saved=saved):
                    path.write_text(json.dumps({"NODE_SIZE": 12, **saved}), encoding="utf-8")
                    with mock.patch.dict(gui._read_custom_settings.__globals__,
                                         {"DEFAULT_SETTINGS_FILE": str(path)}):
                        loaded = gui._read_custom_settings(self.window)
                    self.assertEqual(loaded, {"NODE_SIZE": 12, **expected})
            # A saved Visual Effects profile.
            profile = Path(folder) / "old.json"
            profile.write_text(json.dumps({"NODE_SIZE": 12, LEGACY_LOW_RESOURCE_KEY: True}), encoding="utf-8")
            with mock.patch.object(self.window, "_profile_path", return_value=profile):
                data = self.window._named_profile_data("visual_effects", "old")
        self.assertEqual({key: data[key] for key in SWITCHES},
                         {"FEWER_EDGES_WHILE_MOVING": False, "SHOW_FPS": False,
                          **{key: True for key in OLD_CATEGORIES}})
        self.assertEqual(data["NODE_SIZE"], 12)

    def test_the_tips_say_what_each_category_covers(self):
        tips = self.window.tip_db_keys
        self.assertNotIn(LEGACY_LOW_RESOURCE_KEY, tips)
        text = {key: " ".join([tips[key].summary, *tips[key].details,
                               *(note.text for note in tips[key].notes)]) for key in SWITCHES}
        self.assertIn("`SSN_EDGE_MOTION_LOD=0`", text["FEWER_EDGES_WHILE_MOVING"])
        self.assertIn("Prints and captures", text["FEWER_EDGES_WHILE_MOVING"])
        self.assertIn("glide", text["LOW_RESOURCE_ANIMATIONS"])
        # The sidebar is off since the Console took its buttons, so its slide is no longer offered.
        self.assertNotIn("sidebar", text["LOW_RESOURCE_ANIMATIONS"])
        for words in ("threshold slider", "neighbour colouring", "selection box"):
            self.assertIn(words, text["LOW_RESOURCE_DRAWING"])
        self.assertIn("Meta Data sheet", text["LOW_RESOURCE_WEBSERVER"])
        self.assertIn("selection box", text["LOW_RESOURCE_WEBSERVER"])
        self.assertIn("node drag", text["LOW_RESOURCE_WEBSERVER"])
        self.assertIn("Idle", text["SHOW_FPS"])
        # The old tip's promise, edges hidden while panning and zooming, is gone.
        for key in SWITCHES:
            self.assertNotIn("pan/zoom", text[key])
            self.assertNotIn("hides", text[key])

    # What each switch still does in a Viewer opened in UMAP mode (Layout Method set to
    # UMAP or PaCMAP) is shown in test_low_resource_mode.UmapModeTests: Fewer Edges Drawn While
    # Moving, for a selection of 250,000 edges or more; the zoom animation and
    # the frame rate, in full; Update Colors After Mouse Release, for
    # the threshold slider and the selection box; Update Web Pages After Mouse
    # Release, for the selection box. Nodes cannot be dragged there. So no switch
    # has lost every effect, and none is greyed.

    def test_the_tips_tell_which_parts_do_not_apply_in_umap_mode(self):
        window = self.window
        self.assertEqual(window.labels["LAYOUT_METHOD"].text().rstrip(":"), "Method")
        tips = window.tip_db_keys

        def text(key):
            return " ".join([tips[key].summary, *tips[key].details, *(note.text for note in tips[key].notes)])

        for key in ("FEWER_EDGES_WHILE_MOVING", "LOW_RESOURCE_DRAWING", "LOW_RESOURCE_WEBSERVER"):
            with self.subTest(key=key):
                self.assertIn("Layout Method", text(key))
                self.assertIn("cannot be dragged", text(key))
        # What still applies is named.
        self.assertIn("threshold slider and the selection box apply", text("LOW_RESOURCE_DRAWING"))
        self.assertIn("only the selection box applies", text("LOW_RESOURCE_WEBSERVER"))
        # Thinning starts at the Viewer's minimum, and a UMAP selection can reach it.
        self.assertIn(f"{MIN_SUBSET_SEGMENTS:,}", text("FEWER_EDGES_WHILE_MOVING"))
        self.assertIn(f"Fewer than {MIN_SUBSET_SEGMENTS:,} edges are always drawn in full.",
                      tips["FEWER_EDGES_WHILE_MOVING"].details)
        self.assertIn("selected nodes' edges", text("FEWER_EDGES_WHILE_MOVING"))
        # Switches with nothing to qualify say nothing of UMAP.
        for key in ("LOW_RESOURCE_ANIMATIONS", "SHOW_FPS"):
            self.assertNotIn("UMAP", text(key))

    def test_no_switch_is_greyed_in_umap_mode_and_none_changes_value(self):
        window = self.window
        chosen = {"FEWER_EDGES_WHILE_MOVING": True, "LOW_RESOURCE_ANIMATIONS": False,
                  "LOW_RESOURCE_DRAWING": True, "LOW_RESOURCE_WEBSERVER": True, "SHOW_FPS": False}
        for key, value in chosen.items():
            window.inputs[key].setChecked(value)

        def enabled():
            return {key: (window.labels[key].isEnabled(), window.inputs[key].isEnabled(),
                          self.field(key).isEnabled()) for key in SWITCHES}

        everything_on = {key: (True, True, True) for key in SWITCHES}
        inputs_defaults = dict(self.namespace["TAB_PROFILE_SPECS"]["inputs_outputs"]["defaults"])
        try:
            for shown_tab in (2, 0):                      # whichever tab is shown
                window.tabs.setCurrentIndex(shown_tab)
                self.app.processEvents()
                choose_layout(window, "ssn")
                self.assertEqual(enabled(), everything_on)
                for method in ("umap", "pacmap"):         # chosen
                    choose_layout(window, method)
                    self.assertEqual(enabled(), everything_on)
                choose_layout(window, "ssn")
                self.assertEqual(enabled(), everything_on)
            # A saved Inputs profile loaded with UMAP on, then off.
            window._apply_profile_data("inputs_outputs", {**inputs_defaults, "UMAP_MODE": True})
            self.assertTrue(window.uses_manifold_layout())
            self.assertEqual(enabled(), everything_on)
            window._apply_profile_data("inputs_outputs", {**inputs_defaults, "UMAP_MODE": False})
            self.assertEqual(enabled(), everything_on)
            # Their values were never touched.
            self.assertEqual({key: window.inputs[key].isChecked() for key in SWITCHES}, chosen)
        finally:
            choose_layout(window, "ssn")
            window.tabs.setCurrentIndex(2)
            window._apply_profile_data("visual_effects", dict(WINDOW_VISUAL_DEFAULTS))

    def test_a_window_opened_with_umap_on_shows_every_switch_enabled_on_either_tab(self):
        from tests.config_gui_loader import directory_globals, directory_settings
        gui = self.namespace["ConfigGUI"]
        globals_of_gui = gui._read_custom_settings.__globals__
        with tempfile.TemporaryDirectory() as folder:
            saved = {**directory_settings(folder), "UMAP_MODE": True, "UMAP_NEIGHBORS": 20,
                     "FEWER_EDGES_WHILE_MOVING": True, "LOW_RESOURCE_WEBSERVER": True}
            # open_config_window with these settings in place of the directory ones alone.
            with mock.patch.dict(globals_of_gui, directory_globals(globals_of_gui, folder)),                     mock.patch.object(gui, "_read_custom_settings", return_value=saved):
                window = gui()
            try:
                window._cache_hash_request_id += 1
                for worker in window._cache_hash_workers.values():
                    worker.requestInterruption()
                    worker.wait()
                window._cache_hash_workers.clear()
                window.show()
                for shown_tab in (0, 1, 2, 3):
                    window.tabs.setCurrentIndex(shown_tab)
                    self.app.processEvents()
                    self.assertTrue(window.uses_manifold_layout())
                    for key in SWITCHES:
                        with self.subTest(tab=shown_tab, key=key):
                            self.assertTrue(window.labels[key].isEnabled())
                            self.assertTrue(window.inputs[key].isEnabled())
                # The saved values show, and the UMAP-only fields are enabled with them.
                self.assertTrue(window.inputs["FEWER_EDGES_WHILE_MOVING"].isChecked())
                self.assertTrue(window.inputs["LOW_RESOURCE_WEBSERVER"].isChecked())
                self.assertFalse(window.inputs["LOW_RESOURCE_DRAWING"].isChecked())
                self.assertTrue(window.inputs["UMAP_NEIGHBORS"].isEnabled())
            finally:
                destroy_widget(window, self.app)


class ChineseConfigSectionTests(SectionGeometry, unittest.TestCase):
    """The section in a Config opened in Simplified Chinese (the catalog's drafts)."""

    # Its labels are shorter than the shared label column, 190 px in Chinese.
    WIDER_THAN_LABEL_COLUMN = False

    @classmethod
    def setUpClass(cls):
        from utilities import Hardware_Acceleration  # noqa: F401 - torch before PySide6
        from desktop.Desktop_App import install_translations
        from tests.config_gui_loader import load_config_namespace, open_config_window

        cls.namespace = load_config_namespace()
        cls.app = QApplication.instance() or QApplication([])
        font = cls.app.font()
        cls.addClassCleanup(cls.app.setFont, font)
        installed = install_translations(cls.app, "zh_CN")
        cls.addClassCleanup(installed.remove)
        cls.namespace["configure_qt_application_fonts"](cls.app)
        apply_theme_for_class(cls, cls.app)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.window = open_config_window(cls.namespace["ConfigGUI"], cls.temp.name)
        cls.addClassCleanup(destroy_widget, cls.window, cls.app)
        cls.window._cache_hash_request_id += 1
        for worker in cls.window._cache_hash_workers.values():
            worker.requestInterruption()
            worker.wait()
        cls.window._cache_hash_workers.clear()
        cls.window.resize(1300, 900)
        cls.window.show()
        cls.window.tabs.setCurrentIndex(2)
        cls.app.processEvents()

    def assert_label_texts(self):
        for key, text in LABELS.items():
            shown = self.window.labels[key].text()
            self.assertNotEqual(shown, text, key)              # translated
            self.assertTrue(any("一" <= character <= "鿿" for character in shown), key)
            self.assertTrue(shown.endswith(("：", ":")), key)


class AdaptiveSwitchGridLayoutTests(unittest.TestCase):
    """Standalone unit tests for desktop.Adaptive_Switch_Grid.AdaptiveSwitchGridLayout."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def _build_host(self, widths, *, control_width=50, control_height=28,
                    spacing=24, column_spacing=24, row_spacing=12):
        from PySide6.QtWidgets import QLabel
        from desktop.Adaptive_Switch_Grid import AdaptiveSwitchGridLayout

        host = QWidget()
        self.addCleanup(host.deleteLater)
        pairs = []
        for idx, width in enumerate(widths):
            label = QLabel(f"Option {idx}:")
            label.setMinimumWidth(width)
            control = QWidget()
            control.setMinimumSize(control_width, control_height)
            pairs.append((label, control))
        layout = AdaptiveSwitchGridLayout(
            host,
            pairs,
            spacing=spacing,
            column_spacing=column_spacing,
            row_spacing=row_spacing,
        )
        return host, layout, pairs

    def test_exact_3_to_2_to_1_breakpoints_and_heights(self):
        from PySide6.QtCore import QRect

        # Five items with known widths matching English proportions.
        host, layout, pairs = self._build_host([194, 117, 202, 229, 132], control_width=51)
        w3 = layout.width_for_columns(3)
        w2 = layout.width_for_columns(2)
        w1 = layout.width_for_columns(1)

        self.assertEqual(w3, (229 + 24 + 51) + 24 + (132 + 24 + 51) + 24 + (202 + 24 + 51))
        self.assertEqual(w2, (202 + 24 + 51) + 24 + (229 + 24 + 51))
        self.assertEqual(w1, 229 + 24 + 51)
        self.assertEqual(layout.minimumSize().width(), w1)
        self.assertEqual(layout.sizeHint().width(), w3)
        self.assertTrue(layout.hasHeightForWidth())

        # Verify exact transitions at every boundary and back up.
        for width, expected_cols, expected_rows in (
            (w3 + 120, 3, 2),
            (w3, 3, 2),
            (w3 - 1, 2, 3),
            (w2, 2, 3),
            (w2 - 1, 1, 5),
            (w1, 1, 5),
            (w2, 2, 3),
            (w3, 3, 2),
        ):
            height = layout.heightForWidth(width)
            layout.setGeometry(QRect(0, 0, width, height))
            self.assertEqual(host.property("columnCount"), expected_cols, width)
            self.assertEqual(host.property("stacked"), expected_cols == 1, width)
            row_tops = sorted({label.y() for label, _ in pairs})
            self.assertEqual(len(row_tops), expected_rows, width)
            # Zero overlap and strict containment inside host rect.
            rect = QRect(0, 0, width, height)
            widgets = [w for pair in pairs for w in pair]
            for i, widget in enumerate(widgets):
                self.assertTrue(rect.contains(widget.geometry()), (width, i))
                for other in widgets[i + 1:]:
                    self.assertFalse(widget.geometry().intersects(other.geometry()), (width, i))

    def test_empty_and_small_item_counts(self):
        from PySide6.QtCore import QRect

        host, layout, _ = self._build_host([])
        self.assertEqual(layout.column_count_for_width(500), 1)
        self.assertEqual(layout.heightForWidth(500), 0)
        layout.setGeometry(QRect(0, 0, 500, 0))
        self.assertEqual(host.property("columnCount"), 1)

        host2, layout2, pairs2 = self._build_host([100, 120])
        self.assertEqual(layout2.column_count_for_width(1000), 2)
        h = layout2.heightForWidth(1000)
        layout2.setGeometry(QRect(0, 0, 1000, h))
        self.assertEqual(host2.property("columnCount"), 2)
        self.assertEqual(pairs2[0][0].y(), pairs2[1][0].y())

    def test_contents_margins_and_two_column_reference_alignment(self):
        from PySide6.QtCore import QRect

        host, layout, pairs = self._build_host([194, 117, 202, 229, 132], control_width=51)
        bare_w3 = layout.width_for_columns(3)
        bare_w2 = layout.width_for_columns(2)
        layout.setContentsMargins(10, 6, 14, 8)
        self.assertEqual(layout.width_for_columns(3), bare_w3 + 24)
        self.assertEqual(layout.width_for_columns(2), bare_w2 + 24)
        h3 = layout.heightForWidth(bare_w3 + 24)
        layout.setGeometry(QRect(0, 0, bare_w3 + 24, h3))
        self.assertEqual(pairs[0][0].x(), 10)
        self.assertEqual(pairs[0][0].y(), 6)

        # Reset margins and verify two_column_reference alignment and safe fallback.
        layout.setContentsMargins(0, 0, 0, 0)

        class StubReference:
            column_spacing = 24

            def __init__(self, wide_at, split):
                self._wide = wide_at
                self._split = split

            def _wide_width(self):
                return self._wide

            def column_widths(self, width):
                first = self._split(width)
                return [first, width - self.column_spacing - first]

        # When reference is wide and both switch columns fit ([420, 336] >= [277, 304]), align to reference.
        layout.two_column_reference = StubReference(739, lambda w: 420)
        self.assertEqual(layout.column_widths(780, cols=2), [420, 336])
        # When reference's second column is too narrow for col 1 (304 px), fall back evenly without clipping.
        layout.two_column_reference = StubReference(739, lambda w: 500)
        fallback = layout.column_widths(780, cols=2)
        self.assertGreaterEqual(fallback[0], 277)
        self.assertGreaterEqual(fallback[1], 304)
        self.assertEqual(sum(fallback) + 24, 780)
        # When width is below reference._wide_width(), fall back evenly.
        layout.two_column_reference = StubReference(800, lambda w: 420)
        stacked_ref = layout.column_widths(700, cols=2)
        self.assertNotEqual(stacked_ref[0], 420)
        self.assertEqual(sum(stacked_ref) + 24, 700)


if __name__ == "__main__":
    unittest.main()
