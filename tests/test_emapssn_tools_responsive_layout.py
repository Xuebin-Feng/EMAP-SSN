# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QComboBox, QLineEdit, QScrollArea, QTextBrowser, QWidget
import EMAPSSN_Tools
from EMAPSSN_Tools import ResponsiveFieldLayout, configure_qt_application_fonts
from tests.theme_fixture import destroy_widget, flush_qt_widgets


class ResponsiveToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.tool_helpers.Tool_Pipeline import DEFAULT_DIRECTORY_PATHS

        cls.app = QApplication.instance() or QApplication([])
        configure_qt_application_fonts(cls.app)
        cls._temp_dir = tempfile.TemporaryDirectory()
        root = Path(cls._temp_dir.name)
        document = {
            "DIRECTORIES": {
                key: str(root / relative_path)
                for key, relative_path in DEFAULT_DIRECTORY_PATHS.items()
            }
        }
        (root / "tools_settings.json").write_text(json.dumps(document, indent=4), encoding="utf-8")
        cls._patches = [
            mock.patch.object(EMAPSSN_Tools, "_PROJECT_ROOT", str(root)),
            mock.patch.object(EMAPSSN_Tools, "ResponsiveTextBrowser", QTextBrowser),
        ]
        for patcher in cls._patches:
            patcher.start()
        cls.window = EMAPSSN_Tools.ToolsGUI()
        cls.window.show()
        for _ in range(4):
            cls.app.processEvents()
        cls._initial_size = cls.window.size()
        cls._initial_splitter = list(cls.window.splitter.sizes())
        cls._initial_dir_texts = {k: e.text() for k, e in cls.window.dir_inputs.items()}
        cls._initial_combos = {
            combo: (combo.count(), combo.currentIndex())
            for combo in cls.window.findChildren(QComboBox)
        }

    @classmethod
    def tearDownClass(cls):
        destroy_widget(cls.window, cls.app)
        cls.window = None
        for patcher in reversed(cls._patches):
            patcher.stop()
        cls._temp_dir.cleanup()

    def setUp(self):
        self.window = self.__class__.window
        self._reset_window_state()
        self.addCleanup(self._reset_window_state)

    def _reset_window_state(self):
        cls = self.__class__
        window = self.window
        if not window.isVisible():
            window.show()
        window.tabs.setCurrentIndex(0)
        for key, text in cls._initial_dir_texts.items():
            editor = window.dir_inputs[key]
            if editor.text() != text:
                editor.setText(text)
        for combo, (orig_count, orig_index) in cls._initial_combos.items():
            while combo.count() > orig_count:
                combo.removeItem(combo.count() - 1)
            if combo.currentIndex() != orig_index:
                combo.setCurrentIndex(orig_index)
        if window.size() != cls._initial_size:
            window.resize(cls._initial_size)
        if list(window.splitter.sizes()) != cls._initial_splitter:
            window.splitter.setSizes(cls._initial_splitter)
        for scroll in window.findChildren(QScrollArea):
            scroll.horizontalScrollBar().setValue(0)
            scroll.verticalScrollBar().setValue(0)
        self.flush()
        flush_qt_widgets(self.app)

    def flush(self):
        for _ in range(4):
            self.app.processEvents()

    def resize_panel(self, width):
        # The right column (help and footer) four pixels over its narrowest, so the footer's
        # contents set it, not this test.
        right = self.window.splitter.widget(1).minimumSizeHint().width() + 4
        self.window.resize(width + right + 34, 850)
        # QTabWidget adds four pixels outside its scroll page.
        self.window.splitter.setSizes([width + 4, right])
        self.flush()
        delta = width - self.window.tabs.currentWidget().width()
        left, right = self.window.splitter.sizes()
        self.window.splitter.setSizes([left + delta, right - delta])
        self.flush()

    def assert_layout_geometry(self, parent):
        """Check real layout children, including compound controls and headers."""
        for widget in [parent] + parent.findChildren(QWidget):
            layout = widget.layout()
            if layout is None:
                continue
            children = [layout.itemAt(i).widget() for i in range(layout.count())]
            children = [child for child in children
                        if child is not None and child.isVisibleTo(parent)]
            for index, child in enumerate(children):
                name = f"{widget.objectName()}/{child.objectName()} {type(child).__name__}"
                self.assertTrue(widget.rect().contains(child.geometry()), name)
                for other in children[index + 1:]:
                    self.assertFalse(child.geometry().intersects(other.geometry()), name)
                if isinstance(layout, ResponsiveFieldLayout):
                    self.assertGreaterEqual(child.width(), child.minimumSizeHint().width(), name)

    def test_all_tabs_fit_and_restore_rows_across_repeated_resizes(self):
        # Long text must not change the page minimum or resize breakpoints.
        for combo in self.window.findChildren(QComboBox):
            combo.addItem("A very long filename or model option " * 12, "layout-test")
        for editor in self.window.dir_inputs.values():
            editor.setText("C:/long-directory/" * 20)
        for width in (600, 800, 1000, 1400, 600, 1400):
            self.resize_panel(width)
            for index in range(self.window.tabs.count()):
                with self.subTest(width=width, tab=index):
                    self.window.tabs.setCurrentIndex(index)
                    self.flush()
                    scroll = self.window.tabs.widget(index)
                    self.assertEqual(scroll.width(), width)
                    self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
                    self.assertEqual(scroll.widget().minimumWidth(), 0)
                    self.assert_layout_geometry(scroll.widget())
            group = self.window.findChild(
                QWidget, "compactRow_MODEL_NAME_SAVING_MODE_DEVICE_SELECTION"
            )
            if width in (600, 1400):
                self.assertEqual(group.property("stacked"), width == 600)

    def test_exceptional_control_minimum_keeps_scroll_fallback_and_stacks_label(self):
        self.window.tabs.setCurrentIndex(0)
        group = self.window.findChild(
            QWidget, "compactRow_MODEL_NAME_SAVING_MODE_DEVICE_SELECTION"
        )
        label, control = group.layout().pairs[0]
        orig_min_width = control.minimumWidth()
        self.addCleanup(lambda: (control.setMinimumWidth(orig_min_width), control.updateGeometry()))
        control.setMinimumWidth(700)
        self.resize_panel(600)
        scroll = self.window.tabs.currentWidget()
        self.assertGreater(scroll.horizontalScrollBar().maximum(), 0)
        self.assertGreaterEqual(control.width(), 700)
        self.assertGreater(control.y(), label.geometry().bottom())
        self.assert_layout_geometry(scroll.widget())

    def test_resize_preserves_settings_focus_and_manual_control_connections(self):
        path = next(path for path in self.window.script_data
                    if path.endswith("Embedding_PWA.py"))
        inputs = self.window.script_data[path]["inputs"]
        toggle = inputs["MANUAL_REF_SEQ"]["widget"]
        editor = inputs["REF_SEQUENCE"]["widget"]
        orig_checked, orig_text = toggle.isChecked(), editor.text()
        self.addCleanup(lambda: (toggle.setChecked(orig_checked), editor.setText(orig_text)))
        self.assertIsInstance(editor, QLineEdit)
        tab_index = next(index for index in range(self.window.tabs.count())
                         if self.window.tabs.tabText(index) == "Manual Tools")
        self.window.tabs.setCurrentIndex(tab_index)
        toggle.setChecked(True)
        editor.setText("ACDEFGHIKLMNPQRSTVWY")
        self.flush()
        editor.setFocus(Qt.FocusReason.OtherFocusReason)
        before = self.window._collect_tool_settings(path)
        for width in (600, 1400, 800, 600):
            self.resize_panel(width)
            self.assertIs(self.app.focusWidget(), editor)
            self.assertEqual(self.window._collect_tool_settings(path), before)
            self.assertTrue(editor.isEnabled())
        toggle.setChecked(False)
        self.assertFalse(editor.isEnabled())
        toggle.setChecked(True)
        self.assertTrue(editor.isEnabled())
        self.assertEqual(editor.text(), "ACDEFGHIKLMNPQRSTVWY")
        self.window.tabs.setCurrentIndex(0)
        self.window.tabs.setCurrentIndex(tab_index)
        self.flush()
        self.assertEqual(self.window._collect_tool_settings(path), before)

    def test_sanitize_puts_the_length_filter_on_its_bounds_row(self):
        # Row 2: Show Length Histogram, then Remove Header Substring. Row 3:
        # Enable Length Filter, then Min and Max Seq Length, which it turns on.
        path, data = next((path, data) for path, data in self.window.script_data.items()
                          if path.endswith("Sanitize_Sequences.py"))
        inputs = data["inputs"]
        self.window.tabs.setCurrentIndex(0)
        self.resize_panel(1400)
        rows = [self.window.findChild(QWidget, "compactRow_" + name) for name in (
            "INPUT_FASTA_OVER_WRITE",
            "SHOW_LENGTH_HISTOGRAM_REMOVE_BY_HEADER_STRING",
            "ENABLE_LENGTH_FILTER_MIN_SEQ_LENGTH_MAX_SEQ_LENGTH",
        )]
        self.assertNotIn(None, rows)
        self.assertIsNone(self.window.findChild(QWidget, "compactRow_MIN_SEQ_LENGTH_MAX_SEQ_LENGTH"))
        card = rows[0].parentWidget()
        tops = [row.mapTo(card, QPoint(0, 0)).y() for row in rows]
        self.assertEqual(tops, sorted(tops))
        for row in rows:
            self.assertFalse(row.property("stacked"), row.objectName())
        filter_row = rows[2].layout().pairs
        self.assertEqual([control for _, control in filter_row],
                         [inputs[name]["widget"] for name in
                          ("ENABLE_LENGTH_FILTER", "MIN_SEQ_LENGTH", "MAX_SEQ_LENGTH")])
        xs = [control.mapTo(card, QPoint(0, 0)).x() for _, control in filter_row]
        self.assertEqual(xs, sorted(xs))
        # The second column starts at the same x on both switch rows.
        second_labels = [row.layout().pairs[1][0] for row in rows[1:]]
        self.assertEqual(len({label.mapTo(card, QPoint(0, 0)).x() for label in second_labels}), 1)
        # The histogram is on by default, and the filter still turns its bounds on and off.
        self.assertTrue(inputs["SHOW_LENGTH_HISTOGRAM"]["widget"].isChecked())
        switch = inputs["ENABLE_LENGTH_FILTER"]["widget"]
        for checked in (True, False):
            switch.setChecked(checked)
            for name in ("MIN_SEQ_LENGTH", "MAX_SEQ_LENGTH"):
                self.assertEqual(inputs[name]["widget"].isEnabled(), checked, name)
        self.assert_layout_geometry(self.window.tabs.currentWidget().widget())

    def test_parse_blast_puts_the_three_column_fields_on_one_row_and_follows_the_score(self):
        names = ("QUERY_COLUMN", "SUBJECT_COLUMN", "EVALUE_COLUMN")
        all_columns = names + ("BITSCORE_COLUMN",)
        path = next(path for path in self.window.script_data
                    if path.endswith("Parse_BLAST_Output.py"))
        inputs = self.window.script_data[path]["inputs"]
        row = self.window.findChild(QWidget, "compactRow_" + "_".join(names))
        self.assertIsNotNone(row)
        self.assertEqual([control for _, control in row.layout().pairs],
                         [inputs[name]["widget"] for name in names])
        tab = next(index for index in range(self.window.tabs.count())
                   if self.window.tabs.widget(index).isAncestorOf(row))
        self.window.tabs.setCurrentIndex(tab)
        for width in (600, 1400):
            self.resize_panel(width)
            with self.subTest(width=width):
                self.assert_layout_geometry(self.window.tabs.widget(tab).widget())
                # The fields stack once the row is too narrow for them.
                self.assertEqual(row.property("stacked"), width == 600)
        # Only the layout and the score decide which of the columns are read.
        layout = inputs["BLAST_LAYOUT"]["widget"]
        score = inputs["SCORE_METRIC"]["widget"]
        for layout_value, score_value, enabled in (
            ("standard_outfmt6", "evalue", set()),
            ("custom_columns", "evalue", {"QUERY_COLUMN", "SUBJECT_COLUMN", "EVALUE_COLUMN"}),
            ("custom_columns", "efi_alignment_score",
             {"QUERY_COLUMN", "SUBJECT_COLUMN", "BITSCORE_COLUMN"}),
            ("outfmt7_fields", "efi_alignment_score", set()),
        ):
            with self.subTest(layout=layout_value, score=score_value):
                layout.setCurrentIndex(layout.findData(layout_value))
                score.setCurrentIndex(score.findData(score_value))
                self.assertEqual({name for name in all_columns if inputs[name]["widget"].isEnabled()},
                                 enabled)

    @staticmethod
    def column_starts(row, control, card):
        """Left edges, in the card, of a control's label and of the control."""
        label = next(label for label, widget in row.layout().pairs if widget is control)
        return label.mapTo(card, QPoint(0, 0)).x(), control.mapTo(card, QPoint(0, 0)).x()

    def test_score_lines_up_with_the_column_above_or_below_it(self):
        def rows(script, *groups):
            path = next(path for path in self.window.script_data if path.endswith(script))
            found = [self.window.findChild(QWidget, "compactRow_" + "_".join(group))
                     for group in groups]
            for group, row in zip(groups, found):
                self.assertIsNotNone(row, group)
                inputs = self.window.script_data[path]["inputs"]
                self.assertEqual([control for _, control in row.layout().pairs],
                                 [inputs[name]["widget"] for name in group])
            tab = next(index for index in range(self.window.tabs.count())
                       if self.window.tabs.widget(index).isAncestorOf(found[0]))
            self.window.tabs.setCurrentIndex(tab)
            return found, found[0].parentWidget()

        def inputs_of(script):
            return self.window.script_data[next(
                path for path in self.window.script_data if path.endswith(script))]["inputs"]

        align = inputs_of("Align_Substitution_Matrix.py")
        parse = inputs_of("Parse_BLAST_Output.py")
        # The BLASTP directory shares a row with Score, which starts where the matrix does.
        (matrix_row, blast_row), card = rows(
            "Align_Substitution_Matrix.py",
            ("INPUT_FASTA", "MATRIX"), ("BLASTP_DIR", "SCORE_METRIC"))
        self.assertLess(matrix_row.mapTo(card, QPoint(0, 0)).y(),
                        blast_row.mapTo(card, QPoint(0, 0)).y())
        for width in (1250, 1400, 1800):
            self.resize_panel(width)
            with self.subTest(script="Align_Substitution_Matrix", width=width):
                self.assertFalse(matrix_row.property("stacked"))
                self.assertFalse(blast_row.property("stacked"))
                self.assertEqual(self.column_starts(blast_row, align["SCORE_METRIC"]["widget"], card),
                                 self.column_starts(matrix_row, align["MATRIX"]["widget"], card))
                self.assert_layout_geometry(self.window.tabs.currentWidget().widget())
        # The hardware section keeps the batch size and the workers.
        self.assertIsNotNone(self.window.findChild(QWidget, "compactRow_BATCH_SIZE_NUM_THREADS"))

        # Score, Bit Score Column and EValue Column, the last columns of three rows, start
        # at one x, label and field alike. The rows are side by side or stacked together.
        (fasta_row, layout_row, column_row), card = rows(
            "Parse_BLAST_Output.py", ("INPUT_FASTA", "SCORE_METRIC"),
            ("BLAST_LAYOUT", "BITSCORE_COLUMN"),
            ("QUERY_COLUMN", "SUBJECT_COLUMN", "EVALUE_COLUMN"))
        ys = [row.mapTo(card, QPoint(0, 0)).y() for row in (fasta_row, layout_row, column_row)]
        self.assertEqual(ys, sorted(set(ys)))
        last = [(fasta_row, parse["SCORE_METRIC"]["widget"]),
                (layout_row, parse["BITSCORE_COLUMN"]["widget"]),
                (column_row, parse["EVALUE_COLUMN"]["widget"])]
        for width in (1250, 1800, 2200):
            self.resize_panel(width)
            with self.subTest(script="Parse_BLAST_Output", width=width):
                for row in (fasta_row, layout_row, column_row):
                    self.assertFalse(row.property("stacked"))
                starts = {self.column_starts(row, control, card) for row, control in last}
                self.assertEqual(len(starts), 1, starts)
                self.assert_layout_geometry(self.window.tabs.currentWidget().widget())
        # No width has some of the three side by side and the others stacked.
        widest = max(row.layout()._own_wide_width() for row in (fasta_row, layout_row, column_row))
        for row in (fasta_row, layout_row, column_row):
            self.assertEqual(row.layout()._wide_width(), widest)
        for width in range(900, 1300, 25):
            self.resize_panel(width)
            with self.subTest(script="Parse_BLAST_Output", stacking=width):
                self.assertEqual(len({bool(row.property("stacked"))
                                      for row in (fasta_row, layout_row, column_row)}), 1)

    def test_tab_follows_the_rows_of_the_two_blast_tools(self):
        for script, order in (
            ("Align_Substitution_Matrix.py",
             ("INPUT_FASTA", "MATRIX", "BLASTP_DIR", "SCORE_METRIC", "BATCH_SIZE", "NUM_THREADS")),
            ("Parse_BLAST_Output.py",
             ("INPUT_BLAST_TABULAR", "INPUT_FASTA", "SCORE_METRIC", "BLAST_LAYOUT",
              "BITSCORE_COLUMN", "QUERY_COLUMN", "SUBJECT_COLUMN", "EVALUE_COLUMN")),
        ):
            path = next(path for path in self.window.script_data if path.endswith(script))
            inputs = self.window.script_data[path]["inputs"]
            owner = {}
            for name in order:
                widget = inputs[name]["widget"]
                for member in [widget] + widget.findChildren(QWidget):
                    owner[member] = name
            seen, current = [], inputs[order[0]]["widget"]
            for _ in range(500):
                name = owner.get(current)
                if name and current.focusPolicy() != Qt.FocusPolicy.NoFocus and name not in seen[-1:]:
                    seen.append(name)
                current = current.nextInFocusChain()
                if len(seen) == len(order):
                    break
            self.assertEqual(tuple(seen), order, script)

    def test_the_manual_tools_put_the_similarity_matrix_between_its_neighbours(self):
        # Pairwise alignment: Alignment Mode, Similarity Matrix, Generate Report, above the gap
        # penalties. Database search: Generate FASTA File, Similarity Matrix, CPU Workers, below
        # the gap penalties and above the device. Left to right on a wide row, top to bottom
        # once it stacks (a switch in the first or last place leaves the combo boxes the room).
        cases = (
            ("Embedding_PWA.py", ("ALIGNMENT_MODE", "SIMILARITY_MATRIX", "GENERATE_REPORT"),
             ("ALIGNMENT_MODE", "GENERATE_REPORT"), [], ["LOCAL_GAP_P_GLOBAL_GAP_P"]),
            ("Embedding_SSEARCH.py", ("GENERATE_FASTA", "SIMILARITY_MATRIX", "WORKERS"),
             ("GENERATE_FASTA", "WORKERS"), ["LOCAL_GAP_P_GLOBAL_GAP_P"],
             ["DEVICE_SELECTION_ACCELERATOR_PRECISION"]),
        )
        for script, names, old_pair, above, below in cases:
            path = next(path for path in self.window.script_data if path.endswith(script))
            inputs = self.window.script_data[path]["inputs"]
            row = self.window.findChild(QWidget, "compactRow_" + "_".join(names))
            self.assertIsNotNone(row, script)
            self.assertIsNone(self.window.findChild(QWidget, "compactRow_" + "_".join(old_pair)), script)
            self.assertEqual([control for _, control in row.layout().pairs],
                             [inputs[name]["widget"] for name in names])
            self.assertEqual(row.layout().pairs[1][0].text(), "Similarity Matrix:")
            tab = next(index for index in range(self.window.tabs.count())
                       if self.window.tabs.widget(index).isAncestorOf(row))
            self.window.tabs.setCurrentIndex(tab)
            card = row.parentWidget()
            # A long item must not widen the combo box's minimum, or the row would stack too soon.
            combo = inputs["SIMILARITY_MATRIX"]["widget"]
            minimum = combo.minimumSizeHint().width()
            combo.addItem("A very long filename or model option " * 12, "layout-test")
            self.assertEqual(combo.minimumSizeHint().width(), minimum)
            for width in (600, 1400):
                self.resize_panel(width)
                with self.subTest(script=script, width=width):
                    self.assert_layout_geometry(self.window.tabs.widget(tab).widget())
                    self.assertEqual(row.property("stacked"), width == 600)
                    corners = [(label.mapTo(card, QPoint(0, 0)), control.mapTo(card, QPoint(0, 0)))
                               for label, control in row.layout().pairs]
                    axis = (lambda point: point.y()) if width == 600 else (lambda point: point.x())
                    starts = [axis(label) for label, _ in corners]
                    self.assertEqual(starts, sorted(set(starts)))
                    self.assertEqual([axis(control) for _, control in corners],
                                     sorted(axis(control) for _, control in corners))
                    top = row.mapTo(card, QPoint(0, 0)).y()
                    for name in above:
                        self.assertLess(card.findChild(QWidget, "compactRow_" + name).mapTo(
                            card, QPoint(0, 0)).y(), top, name)
                    for name in below:
                        self.assertGreater(card.findChild(QWidget, "compactRow_" + name).mapTo(
                            card, QPoint(0, 0)).y(), top, name)
            self.assertEqual(self.window._collect_tool_settings(path)["SIMILARITY_MATRIX"], "BLOSUM62")

    def test_the_blast_directory_row_keeps_its_field_and_two_buttons_at_every_width(self):
        path = next(path for path in self.window.script_data
                    if path.endswith("Align_Substitution_Matrix.py"))
        control = self.window.script_data[path]["inputs"]["BLASTP_DIR"]["widget"]
        orig_text = control.line_edit.text()
        self.addCleanup(control.line_edit.setText, orig_text)
        control.line_edit.setText("C:/a-very-long-folder/" * 20)
        tab = next(index for index in range(self.window.tabs.count())
                   if self.window.tabs.widget(index).isAncestorOf(control))
        self.window.tabs.setCurrentIndex(tab)
        for width in (600, 1400, 600):
            self.resize_panel(width)
            with self.subTest(width=width):
                scroll = self.window.tabs.widget(tab)
                self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
                self.assert_layout_geometry(scroll.widget())
                download, browse = control.download_button, control.browse_button
                self.assertTrue(download.isVisibleTo(scroll) and browse.isVisibleTo(scroll))
                self.assertGreater(control.line_edit.width(), 100)
                # Field, then Download, then Browse, left to right on one line.
                self.assertLess(control.line_edit.geometry().right(), download.geometry().left())
                self.assertLess(download.geometry().right(), browse.geometry().left())
                self.assertEqual(download.y(), browse.y())
                self.assertLessEqual(browse.geometry().right(), control.rect().right())

    def test_exit_fills_the_row_under_the_help_and_the_tip_panel_reaches_the_bottom(self):
        window = self.window

        def box(widget):
            return widget.rect().translated(widget.mapTo(window, QPoint(0, 0)))

        # The help panel at its narrowest, then wider.
        for help_width in (None, 560):
            self.resize_panel(1000)
            if help_width:
                left_width, right_width = window.splitter.sizes()
                window.splitter.setSizes([left_width + right_width - help_width, help_width])
                self.flush()
            exit_button, language, help_card = (
                box(widget) for widget in (window.btn_exit, window.language_selector, window.script_desc_text)
            )
            tip, left = box(window.tip_panel), box(window.left_widget)
            globe = box(window.findChild(QWidget, "languageGlobe"))
            with self.subTest(help_width=help_width):
                self.assertTrue(window.right_widget.isAncestorOf(window.btn_exit))
                self.assertEqual(exit_button.left(), help_card.left())
                self.assertGreater(exit_button.top(), help_card.bottom())
                # Exit takes all the room up to the globe before the dropdown.
                self.assertLess(exit_button.right(), globe.left())
                self.assertLessEqual(globe.left() - exit_button.right(), 12)
                if help_width:
                    self.assertGreater(exit_button.width(), window.btn_exit.minimumSizeHint().width() + 100)
                self.assertAlmostEqual(exit_button.center().y(), language.center().y(), delta=1)
                # Nothing below the tip panel: it ends where the left side does, level with the row.
                self.assertEqual(tip.bottom(), left.bottom())
                self.assertGreaterEqual(tip.bottom(), exit_button.bottom())
        window.btn_exit.click()
        self.flush()
        self.assertFalse(window.isVisible())


if __name__ == "__main__":
    unittest.main()
