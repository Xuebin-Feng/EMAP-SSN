# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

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

from tests.config_cache_fixtures import stop_cache_hash_workers
from tests.config_gui_loader import choose_layout, load_config_namespace, open_config_window
from tests.theme_fixture import apply_theme_for_class, destroy_widget, flush_qt_widgets


class ResponsiveConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load GUI definitions without the launcher, IPC, or application event loop.
        cls.namespace = load_config_namespace()
        cls.gui_class = cls.namespace["ConfigGUI"]
        cls.app = cls.namespace["QApplication"].instance() or cls.namespace["QApplication"]([])
        cls.namespace["configure_qt_application_fonts"](cls.app)
        apply_theme_for_class(cls, cls.app)
        cls.directory = tempfile.TemporaryDirectory()
        cls.window = open_config_window(cls.gui_class, cls.directory.name)
        stop_cache_hash_workers(cls.window)
        cls.window.show()
        for _ in range(4):
            cls.app.processEvents()
        cls._initial_size = cls.window.size()
        cls._initial_main_split = list(cls.window.main_split.sizes())
        cls._initial_left_split = list(cls.window.left_split.sizes())
        cl = cls.window.cb_cache_file
        cls._initial_cache = (
            cl.currentIndex(),
            cl.isEnabled(),
            [(cl.itemText(i), cl.itemData(i)) for i in range(cl.count())],
        )
        cls._initial_file_combos = {
            key: (cls.window.inputs[key].count(), cls.window.inputs[key].currentIndex())
            for key in ("NODE_FASTA_FILE", "MSA_FILE", "INPUT_HDF5")
        }
        cls._initial_text_color = cls.window.inputs["TEXT_COLOR"].text()
        cls._initial_node_size = cls.window.inputs["NODE_SIZE"].value()
        cls._initial_umap_k = cls.window.spin_umap_k.value()
        cls._initial_umap_md = cls.window.spin_umap_md.value()
        cls._initial_pacmap_k = cls.window.spin_pacmap_k.value()
        cls._initial_cache_meta = cls.window.lbl_cache_section_meta.text()

    @classmethod
    def tearDownClass(cls):
        destroy_widget(cls.window, cls.app)
        cls.window = None
        cls.directory.cleanup()

    def setUp(self):
        self.window = self.__class__.window
        self._reset_window_state()
        self.addCleanup(self._reset_window_state)

    def _reset_window_state(self):
        cls = self.__class__
        window = self.window
        window.tabs.setCurrentIndex(0)
        for key, selector in window.profile_selectors.items():
            if selector.currentText() != "(custom)":
                selector.setCurrentText("(custom)")
            if window.profile_name_inputs[key].text():
                window.profile_name_inputs[key].clear()
        choose_layout(window, "ssn")
        window._set_edge_filter_mode("similarity_threshold")
        window.spin_thresh.setOptionalValue(None)
        window.spin_top.setOptionalValue(None)
        window.spin_umap_k.setValue(cls._initial_umap_k)
        window.spin_umap_md.setValue(cls._initial_umap_md)
        window.spin_pacmap_k.setValue(cls._initial_pacmap_k)
        if window.line_ref.text():
            window.line_ref.clear()
        window.spin_alignment_offset.setValue(0)
        if window.inputs["TEXT_COLOR"].text() != cls._initial_text_color:
            window.inputs["TEXT_COLOR"].setText(cls._initial_text_color)
        if window.inputs["NODE_SIZE"].value() != cls._initial_node_size:
            window.inputs["NODE_SIZE"].setValue(cls._initial_node_size)
        for key, (orig_count, orig_idx) in cls._initial_file_combos.items():
            combo = window.inputs[key]
            combo.blockSignals(True)
            while combo.count() > orig_count:
                combo.removeItem(combo.count() - 1)
            combo.setCurrentIndex(orig_idx)
            combo.blockSignals(False)
        cl = window.cb_cache_file
        cur_cache = [(cl.itemText(i), cl.itemData(i)) for i in range(cl.count())]
        if (
            cur_cache != cls._initial_cache[2]
            or cl.currentIndex() != cls._initial_cache[0]
            or cl.isEnabled() != cls._initial_cache[1]
        ):
            cl.blockSignals(True)
            cl.clear()
            for text, data in cls._initial_cache[2]:
                cl.addItem(text, data)
            cl.setEnabled(cls._initial_cache[1])
            cl.setCurrentIndex(cls._initial_cache[0])
            cl.blockSignals(False)
        window._toggle_new_cache_input()
        if window.line_new_cache.text():
            window.line_new_cache.clear()
        if window.stat_display.toPlainText():
            window.stat_display.clear()
        if window.lbl_cache_section_meta.text() != cls._initial_cache_meta:
            window._update_cache_section_meta(cls._initial_cache_meta, "subtle")
        if window.size() != cls._initial_size:
            window.resize(cls._initial_size)
        if list(window.main_split.sizes()) != cls._initial_main_split:
            window.main_split.setSizes(cls._initial_main_split)
        if list(window.left_split.sizes()) != cls._initial_left_split:
            window.left_split.setSizes(cls._initial_left_split)
        for scroll in window.findChildren(self.namespace["QScrollArea"]):
            scroll.horizontalScrollBar().setValue(0)
            scroll.verticalScrollBar().setValue(0)
        window.activateWindow()
        self.flush()
        flush_qt_widgets(self.app)

    def flush(self):
        for _ in range(4):
            self.app.processEvents()

    def resize_panel(self, width, window=None):
        window = self.window if window is None else window
        right_min = max(326, window.right_panel.minimumSizeHint().width())
        window.resize(width + right_min + 34, 850)
        window.main_split.setSizes([width + 4, right_min])
        self.flush()
        delta = width - window.tabs.currentWidget().width()
        left, right = window.main_split.sizes()
        window.main_split.setSizes([left + delta, right - delta])
        self.flush()

    def natural_width(self, label):
        """Width a label's text needs.

        QLabel expands its size hint to its minimum width, so a label in the
        fixed-width column is measured on a fresh copy.
        """
        if isinstance(label, self.namespace["QStackedWidget"]):
            return max(self.natural_width(label.widget(i)) for i in range(label.count()))
        probe = self.namespace["QLabel"](label.text())
        probe.setFont(label.font())
        try:
            return probe.sizeHint().width()
        finally:
            probe.deleteLater()

    def assert_fields_follow_the_label_column(self, window):
        """Each label at a tab's left edge shows its whole text, and its field starts
        a field spacing after the label column. The column's own labels span it;
        a stacked row's later labels keep their width. The Low Resource Mode
        section has columns of its own and is left out (its labels are checked
        in test_emapssn_config_low_resource). Returns how many labels were
        checked."""
        from PySide6.QtCore import QPoint
        from PySide6.QtWidgets import QLabel, QWidget
        margin = self.namespace["CONFIG_TAB_CONTENT_MARGIN"]
        field_x = (margin + window.label_column_width
                   + self.namespace["CONFIG_FIELD_HORIZONTAL_SPACING"])
        column = set(window._label_column)
        checked = 0
        for index in range(window.tabs.count()):
            window.tabs.setCurrentIndex(index)
            self.flush()
            page = window.tabs.currentWidget().widget()
            excluded = [
                sec for name in ("lowResourceSection", "cacheSelectionSection")
                if (sec := page.findChild(QWidget, name)) is not None
            ]
            visible = [widget for widget in page.findChildren(QWidget)
                       if widget.isVisibleTo(page)
                       and not any(sec.isAncestorOf(widget) for sec in excluded)]
            corner = {widget: widget.mapTo(page, QPoint()) for widget in visible}
            for label in visible:
                if not isinstance(label, QLabel) or not label.text():
                    continue
                if corner[label].x() != margin:
                    continue
                top, bottom = corner[label].y(), corner[label].y() + label.height()
                beside = [corner[other].x() for other in visible
                          if not other.isAncestorOf(label)
                          and corner[other].x() >= margin + label.width()
                          and corner[other].y() < bottom
                          and corner[other].y() + other.height() > top]
                with self.subTest(tab=index, label=label.text()):
                    if column & {label, label.parentWidget()}:
                        self.assertEqual(label.width(), window.label_column_width)
                    self.assertGreaterEqual(label.width(), self.natural_width(label))
                    self.assertEqual(min(beside), field_x)
                checked += 1
        return checked

    def assert_geometry(self, parent):
        QWidget = self.namespace["QWidget"]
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

    def show_optional_names(self):
        for key, selector in self.window.profile_selectors.items():
            selector.setCurrentText("(new)")
            self.window.profile_name_inputs[key].setText("A long profile name " * 8)
        combo = self.window.cb_cache_file
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("A long existing cache filename " * 8, "existing.h5")
        combo.addItem("New Layout", None)
        combo.setCurrentIndex(combo.new_layout_index())
        combo.setEnabled(True)
        combo.blockSignals(False)
        self.window._toggle_new_cache_input()
        self.window.line_new_cache.setText("new-layout-name")
        self.flush()

    def test_all_tabs_and_optional_fields_fit_repeated_resizes(self):
        self.show_optional_names()
        stacking_rows = {0: {"filterRow"}, 1: {"physicsSlidersRow1", "convergenceRow0"},
                         2: {"visualRow5"}}
        # The narrowest page the window allows: Fusion sizes a tab widget 4 px
        # wider than its page, a frame the theme's card replaces.
        self.resize_panel(0)
        narrowest = self.window.tabs.currentWidget().width()
        self.assertLessEqual(narrowest, 600 + 4)
        for width in (600, 800, 1000, 1400, 600, 1400):
            self.resize_panel(width)
            for index in range(self.window.tabs.count()):
                with self.subTest(width=width, tab=index):
                    self.window.tabs.setCurrentIndex(index)
                    self.flush()
                    scroll = self.window.tabs.currentWidget()
                    self.assertEqual(scroll.width(), max(width, narrowest))
                    self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
                    self.assert_geometry(scroll.widget())
                    if width in (600, 1400):
                        expected = stacking_rows.get(index, set())
                        groups = {widget.objectName(): widget
                                  for widget in scroll.widget().findChildren(
                                      self.namespace["QWidget"]
                                  ) if widget.objectName() in expected}
                        self.assertEqual(set(groups), expected)
                        for group in groups.values():
                            self.assertEqual(group.property("stacked"), width == 600)
            self.assert_geometry(self.window.left_bottom_widget)

    def test_optional_name_wrap_and_hidden_space(self):
        self.show_optional_names()
        self.window.tabs.setCurrentIndex(3)
        self.resize_panel(600)
        selector = self.window.profile_selectors["directories"]
        name = self.window.profile_name_inputs["directories"]
        folder = self.window.profile_folder_buttons["directories"]
        orig_sel_min, orig_name_min = selector.minimumWidth(), name.minimumWidth()
        self.addCleanup(lambda: (
            selector.setMinimumWidth(orig_sel_min),
            name.setMinimumWidth(orig_name_min),
        ))
        # Explicit wider editor minima exercise the second-row case.
        selector.setMinimumWidth(180)
        name.setMinimumWidth(180)
        self.flush()
        self.assertGreater(name.y(), selector.geometry().bottom())
        self.assertEqual(folder.y(), selector.y())
        before = name.parentWidget().height()
        selector.setCurrentText("(custom)")
        self.flush()
        self.assertTrue(name.isHidden())
        self.assertLess(name.parentWidget().height(), before)
        self.assert_geometry(self.window.tabs.currentWidget().widget())
        self.resize_panel(1400)
        selector.setCurrentText("(new)")
        self.flush()
        self.assertEqual(name.y(), selector.y())

    def test_resize_preserves_values_focus_signals_and_help(self):
        from PySide6.QtCore import QEvent, QPoint
        from PySide6.QtGui import QHelpEvent
        self.show_optional_names()
        self.window.tabs.setCurrentIndex(0)
        self.window.line_ref.setText("reference-id")
        self.window.spin_alignment_offset.setValue(17)
        choose_layout(self.window, "umap")
        self.window.spin_umap_k.setValue(23)
        self.window.inputs["TEXT_COLOR"].setText("#123456")
        self.window.inputs["NODE_SIZE"].setValue(12)
        self.flush()
        self.window.line_ref.setFocus()
        self.flush()
        snapshot = self.window.collect_data()
        for width in (600, 1400, 800, 600):
            self.resize_panel(width)
            self.assertIs(self.app.focusWidget(), self.window.line_ref)
            self.assertEqual(self.window.collect_data(), snapshot)
            self.assertTrue(self.window.spin_alignment_offset.isEnabled())
            self.assertTrue(self.window.spin_umap_k.isEnabled())
        choose_layout(self.window, "ssn")
        self.assertFalse(self.window.spin_umap_k.isEnabled())
        choose_layout(self.window, "umap")
        self.window.line_ref.clear()
        self.assertFalse(self.window.spin_alignment_offset.isEnabled())
        self.window.line_ref.setText("reference-id")
        self.app.sendEvent(self.window.labels["UMAP_NEIGHBORS"],
                           QHelpEvent(QEvent.Type.ToolTip, QPoint(1, 1), QPoint(1, 1)))
        self.assertIn("UMAP", self.window.tip_panel.text())
        self.assertIn("#123456", self.window.color_swatches["TEXT_COLOR"].styleSheet())
        for key in ("visual_effects", "simulation_physics"):
            self.window.profile_selectors[key].setCurrentText("(default)")
        self.resize_panel(1400)
        self.assertFalse(self.window.inputs["NODE_SIZE"].isEnabled())
        self.assertFalse(self.window.inputs["DAMPING"].isEnabled())
        self.window.profile_selectors["visual_effects"].setCurrentText("(new)")
        self.assertTrue(self.window.inputs["NODE_SIZE"].isEnabled())

    def test_labels_stay_beside_long_file_selectors_and_stacked_fields(self):
        from PySide6.QtCore import QPoint
        self.resize_panel(600)
        self.window.tabs.setCurrentIndex(0)
        for key in ("NODE_FASTA_FILE", "MSA_FILE", "INPUT_HDF5"):
            combo = self.window.inputs[key]
            combo.addItem("Very_long_sequence_or_alignment_filename_" * 15)
            combo.setCurrentIndex(combo.count() - 1)
        self.flush()
        page = self.window.tabs.currentWidget().widget()
        for key in ("NODE_FASTA_FILE", "MSA_FILE", "INPUT_HDF5", "UMAP_NEIGHBORS",
                    "UMAP_MIN_DIST", "PACMAP_NEIGHBORS", "SIMILARITY_THRESHOLD",
                    "TOP_EDGE_PERCENT", "FILTER_MIN_OCCUPANCY"):
            if key.startswith("UMAP_"):
                choose_layout(self.window, "umap")
            elif key == "PACMAP_NEIGHBORS":
                choose_layout(self.window, "pacmap")
            else:
                choose_layout(self.window, "ssn")
                if key == "TOP_EDGE_PERCENT":
                    self.window._set_edge_filter_mode("top_edge_percent")
                elif key == "SIMILARITY_THRESHOLD":
                    self.window._set_edge_filter_mode("similarity_threshold")
            self.flush()
            label = self.window.labels[key]
            field = self.window.inputs[key]
            label_pos = label.mapTo(page, QPoint(0, 0))
            field_pos = field.mapTo(page, QPoint(0, 0))
            self.assertGreater(field_pos.x(), label_pos.x(), key)
            self.assertLess(abs((label_pos.y() + label.height() / 2)
                                - (field_pos.y() + field.height() / 2)), 3, key)
        self.assertEqual(self.window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)

    def test_long_file_names_listed_at_launch_do_not_widen_the_window(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name) / "inputs" / "Networks_EValues"
        folder.mkdir(parents=True)
        name = "A_long_network_filename_" * 6 + "network.h5"
        (folder / name).touch()
        # The Inputs tab lists its folders as it is built, before its scroll
        # area first measures it, and a combo box keeps that first minimum.
        # It lists the test's folder, not the checkout's (open_config_window).
        listed = []
        create = self.gui_class.create_inputs_tab

        def create_inputs_tab(window):
            create(window)
            listed.extend(window.cb_hdf5.itemText(i) for i in range(window.cb_hdf5.count()))

        with patch.object(self.gui_class, "create_inputs_tab", create_inputs_tab):
            window = self.open_window_with(folder=temp.name)
        self.assertEqual(listed, ["", name])
        # As narrow as the (empty) sequence set list.
        self.assertEqual(window.cb_hdf5.minimumSizeHint().width(),
                         window.cb_fasta.minimumSizeHint().width())
        window.tabs.setCurrentIndex(0)
        self.resize_panel(600, window)
        self.assertEqual(window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)

    def test_input_order_and_shared_rows(self):
        from PySide6.QtCore import QPoint
        self.window.tabs.setCurrentIndex(0)
        self.resize_panel(1400)
        page = self.window.tabs.currentWidget().widget()
        def pos(key):
            return self.window.labels[key].mapTo(page, QPoint())
        order = [pos(key).y() for key in (
            "NODE_FASTA_FILE", "INPUT_HDF5", "TARGET_CACHE_FILE", "MSA_FILE",
            "EMBED_FILE", "ALIGNMENT_SCORE", "ALIGNMENT_REFERENCE", "SIMILARITY_THRESHOLD")]
        self.assertEqual(order, sorted(set(order)))
        # Top Workspace Header: Row 1 (Sequence Set) and Row 2 (Network Edges Input) are full-width;
        # Row 3 (Layout Cache: header) places [btn_open_cache] Method: [cb_layout_method] flush right.
        self.assertEqual(self.window.cb_fasta.width(), self.window.cb_hdf5.width())
        self.assertEqual(
            self.window.btn_open_fasta.mapTo(page, QPoint(self.window.btn_open_fasta.width(), 0)).x(),
            self.window.btn_open_hdf5.mapTo(page, QPoint(self.window.btn_open_hdf5.width(), 0)).x(),
        )
        self.assertEqual(pos("TARGET_CACHE_FILE").y(), pos("LAYOUT_METHOD").y())
        self.assertLess(pos("TARGET_CACHE_FILE").x(), pos("LAYOUT_METHOD").x())
        cache_btn_right = self.window.btn_open_cache.mapTo(
            page, QPoint(self.window.btn_open_cache.width(), 0)
        ).x()
        self.assertLess(cache_btn_right, pos("LAYOUT_METHOD").x())
        self.assertLess(
            pos("LAYOUT_METHOD").x() + self.window.labels["LAYOUT_METHOD"].width(),
            self.window.cb_layout_method.mapTo(page, QPoint()).x(),
        )
        self.assertFalse(hasattr(self.window, "cache_section_top_separator"))
        # Layout Cache: header + borderless cards sit directly below Row 2, above the bottom solid divider.
        card_list_y = self.window.cache_card_list.mapTo(page, QPoint()).y()
        sep_y = self.window.cache_file_separator.mapTo(page, QPoint()).y()
        self.assertGreater(pos("TARGET_CACHE_FILE").y(), pos("INPUT_HDF5").y())
        self.assertGreater(card_list_y, pos("TARGET_CACHE_FILE").y())
        self.assertGreater(sep_y, card_list_y)
        self.assertGreater(pos("MSA_FILE").y(), sep_y)
        # Below divider: 3 aligned two-column rows.
        self.assertEqual(pos("ALIGNMENT_SCORE").y(), pos("NORM_MODE").y())
        self.assertEqual(pos("ALIGNMENT_REFERENCE").y(), pos("ALIGNMENT_OFFSET").y())
        self.assertLess(pos("ALIGNMENT_REFERENCE").x(), pos("ALIGNMENT_OFFSET").x())
        self.assertEqual(pos("SIMILARITY_THRESHOLD").y(), pos("FILTER_MIN_OCCUPANCY").y())
        self.assertLess(pos("SIMILARITY_THRESHOLD").x(), pos("FILTER_MIN_OCCUPANCY").x())
        # The switch button sits between the edge-filter spinbox and Min Occupancy %.
        switch_pos = self.window.btn_switch_edge_filter.mapTo(page, QPoint())
        thresh_right = self.window.spin_thresh.mapTo(page, QPoint(self.window.spin_thresh.width(), 0)).x()
        self.assertGreaterEqual(switch_pos.x(), thresh_right)
        self.assertLess(switch_pos.x() + self.window.btn_switch_edge_filter.width(), pos("FILTER_MIN_OCCUPANCY").x())
        # Right-column controls flush with row right edge; Method: flush with cacheHeaderRow right edge.
        row = self.window.findChild(self.namespace["QWidget"], "alignmentReferenceRow")
        offset = self.window.spin_alignment_offset
        self.assertEqual(offset.mapTo(row, QPoint(offset.width(), 0)).x(), row.width())
        occ_right = self.window.spin_min_occ.mapTo(page, QPoint(self.window.spin_min_occ.width(), 0)).x()
        offset_right = offset.mapTo(page, QPoint(offset.width(), 0)).x()
        norm_right = self.window.cb_norm_mode.mapTo(page, QPoint(self.window.cb_norm_mode.width(), 0)).x()
        self.assertEqual({offset_right, occ_right, norm_right}, {offset_right})
        method = self.window.cb_layout_method
        self.assertEqual(method.geometry().right(), method.parentWidget().width() - 1)

    def test_umap_swaps_fields_preserving_both_modes(self):
        window = self.window
        values = {"SIMILARITY_THRESHOLD": "0.75", "TOP_EDGE_PERCENT": "0.0",
                  "UMAP_NEIGHBORS": "37", "UMAP_MIN_DIST": "0.42",
                  "PACMAP_NEIGHBORS": "19", "UMAP_MODE": True}
        profile = window._normalize_profile_data("inputs_outputs", {
            **window._collect_tab_profile_data("inputs_outputs"), **values})
        window._apply_profile_data("inputs_outputs", profile)
        self.flush()
        # Legacy profile with TOP_EDGE_PERCENT set initializes SSN edge filter to top_edge_percent.
        self.assertEqual(window.edge_filter_mode(), "top_edge_percent")
        self.assertTrue(window.spin_umap_k.isVisible())
        self.assertTrue(window.spin_umap_md.isVisible())
        self.assertTrue(window.spin_min_occ.isVisible())
        for width in (1400, 600, 800, 1400):
            self.resize_panel(width)
            for layout_choice in ("umap", "ssn", "pacmap", "ssn"):
                choose_layout(window, layout_choice)
                self.flush()
                is_umap = layout_choice == "umap"
                is_pacmap = layout_choice == "pacmap"
                is_ssn = layout_choice == "ssn"
                for key in ("UMAP_NEIGHBORS", "UMAP_MIN_DIST"):
                    self.assertEqual(window.inputs[key].isVisible(), is_umap)
                    self.assertEqual(window.labels[key].isVisible(), is_umap)
                self.assertEqual(window.inputs["PACMAP_NEIGHBORS"].isVisible(), is_pacmap)
                self.assertEqual(window.labels["PACMAP_NEIGHBORS"].isVisible(), is_pacmap)
                # Min Occupancy % stays visible and enabled in every layout method.
                self.assertTrue(window.spin_min_occ.isVisible())
                self.assertTrue(window.spin_min_occ.isEnabled())
                self.assertTrue(window.labels["FILTER_MIN_OCCUPANCY"].isVisible())
                # In SSN mode, only the active edge filter and the switch button are visible.
                self.assertEqual(window.btn_switch_edge_filter.isVisible(), is_ssn)
                self.assertEqual(window.spin_top.isVisible(), is_ssn)
                self.assertEqual(window.labels["TOP_EDGE_PERCENT"].isVisible(), is_ssn)
                self.assertFalse(window.spin_thresh.isVisible())
                self.assertFalse(window.labels["SIMILARITY_THRESHOLD"].isVisible())
                data = window.collect_data()
                self.assertEqual(data["UMAP_MODE"], not is_ssn)
                self.assertEqual(float(data["TOP_EDGE_PERCENT"]), 0.0)
                self.assertEqual(data["SIMILARITY_THRESHOLD"], "None")
                self.assertEqual(int(data["UMAP_NEIGHBORS"]), 37)
                self.assertAlmostEqual(float(data["UMAP_MIN_DIST"]), 0.42)
                self.assertEqual(int(data["PACMAP_NEIGHBORS"]), 19)
                self.assert_geometry(window.tabs.currentWidget().widget())
        # Toggling back to similarity_threshold reveals the preserved 0.75 value.
        window.btn_switch_edge_filter.click()
        self.flush()
        self.assertEqual(window.edge_filter_mode(), "similarity_threshold")
        self.assertEqual(window.spin_thresh.optionalValue(), 0.75)
        self.assertTrue(window.spin_thresh.isVisible())
        self.assertFalse(window.spin_top.isVisible())
        data = window.collect_data()
        self.assertEqual(float(data["SIMILARITY_THRESHOLD"]), 0.75)
        self.assertEqual(data["TOP_EDGE_PERCENT"], "None")

    def test_input_columns_align_across_rows_and_modes(self):
        from PySide6.QtCore import QPoint
        self.window.tabs.setCurrentIndex(0)
        page = self.window.tabs.currentWidget().widget()
        states = (
            ("ssn", "similarity_threshold", "SIMILARITY_THRESHOLD"),
            ("ssn", "top_edge_percent", "TOP_EDGE_PERCENT"),
            ("umap", None, "UMAP_NEIGHBORS"),
            ("pacmap", None, "PACMAP_NEIGHBORS"),
        )
        for width in (1400, 1000, 600, 1400):
            self.resize_panel(width)
            for layout_choice, filter_mode, first in states:
                choose_layout(self.window, layout_choice)
                if filter_mode is not None:
                    self.window._set_edge_filter_mode(filter_mode)
                self.flush()
                with self.subTest(width=width, layout=layout_choice, filter_mode=filter_mode):
                    for keys in (("ALIGNMENT_SCORE", "ALIGNMENT_REFERENCE", first),
                                 ("NORM_MODE", "ALIGNMENT_OFFSET", "FILTER_MIN_OCCUPANCY")):
                        for widgets in (self.window.labels, self.window.inputs):
                            starts = [widgets[key].mapTo(page, QPoint()).x() for key in keys]
                            self.assertEqual(len(set(starts)), 1, (width, layout_choice, keys, starts))
                    # Full-width Row 1, full-width Row 2, and Layout Cache + Method: header align cleanly.
                    self.assertEqual(
                        self.window.cb_fasta.mapTo(page, QPoint()).x(),
                        self.window.cb_hdf5.mapTo(page, QPoint()).x(),
                    )
                    self.assertEqual(self.window.cb_fasta.width(), self.window.cb_hdf5.width())
                    self.assertEqual(self.window.cb_hdf5.width(), self.window.cb_msa.width())
                    self.assertTrue(self.window.cb_layout_method.isVisibleTo(page))
                    self.assertTrue(self.window.labels["LAYOUT_METHOD"].isVisibleTo(page))
                    method_right = self.window.cb_layout_method.mapTo(
                        page, QPoint(self.window.cb_layout_method.width(), 0)
                    ).x()
                    self.assertEqual(
                        method_right,
                        self.window.btn_open_fasta.mapTo(
                            page, QPoint(self.window.btn_open_fasta.width(), 0)
                        ).x(),
                    )
                    self.assertEqual(
                        method_right,
                        self.window.btn_open_hdf5.mapTo(
                            page, QPoint(self.window.btn_open_hdf5.width(), 0)
                        ).x(),
                    )
                    cache_btn_right = self.window.btn_open_cache.mapTo(
                        page, QPoint(self.window.btn_open_cache.width(), 0)
                    ).x()
                    method_lbl_x = self.window.labels["LAYOUT_METHOD"].mapTo(page, QPoint()).x()
                    self.assertLess(cache_btn_right, method_lbl_x)
                    self.assertLess(
                        method_lbl_x + self.window.labels["LAYOUT_METHOD"].width(),
                        self.window.cb_layout_method.mapTo(page, QPoint()).x(),
                    )
                    if layout_choice == "umap":
                        k_right = self.window.spin_umap_k.mapTo(
                            page, QPoint(self.window.spin_umap_k.width(), 0)
                        ).x()
                        md_lbl = self.window.labels["UMAP_MIN_DIST"]
                        md_lbl_x = md_lbl.mapTo(page, QPoint()).x()
                        md_x = self.window.spin_umap_md.mapTo(page, QPoint()).x()
                        self.assertLess(k_right, md_lbl_x)
                        self.assertLess(md_lbl_x + md_lbl.width(), md_x)
                    self.assert_geometry(page)

    def test_the_statistics_report_fits_at_launch_size_and_keeps_markup_as_text(self):
        report_html = self.namespace["statistics_report_html"]
        summary = [
            "Fasta Node Subset: a<b>&c.fasta",
            "Stored Edges: 1904331 (Max possible: 90872421)",
            "Max: 0.9971 | Min: 0.1120 | Avg: 0.4021",
        ]
        headings = ("Threshold", "Count", "Percentage")
        rows = [(f"{step / 10:.1f}", "1904331", "2.10%") for step in range(1, 10)]
        self.window.resize(1000, 650)
        self.flush()
        report = self.window.stat_display
        report.setHtml(report_html(summary, headings, rows))
        self.flush()
        text = report.toPlainText()
        # File names and translations are text, not markup.
        self.assertIn("Fasta Node Subset: a<b>&c.fasta", text)
        # The summary wraps and the table keeps each row whole: nothing scrolls sideways.
        self.assertEqual(report.horizontalScrollBar().maximum(), 0)
        tables = [frame for frame in report.document().rootFrame().childFrames()
                  if frame.__class__.__name__ == "QTextTable"]
        self.assertEqual(len(tables), 1)
        self.assertEqual((tables[0].rows(), tables[0].columns()), (10, 3))
        self.assertEqual(tables[0].cellAt(0, 0).firstCursorPosition().block().text(), "Threshold")

    def test_alignment_offset_spans_stacked_rows_and_keeps_its_wide_width(self):
        from PySide6.QtCore import QPoint
        self.window.tabs.setCurrentIndex(0)
        page = self.window.tabs.currentWidget().widget()
        offset = self.window.spin_alignment_offset
        label = self.window.lbl_alignment_offset
        row = self.window.findChild(self.namespace["QWidget"], "alignmentReferenceRow")

        def right(widget):
            return widget.mapTo(page, QPoint(widget.width(), 0)).x()

        for width in (1400, 600, 800, 1400):
            self.resize_panel(width)
            with self.subTest(width=width):
                stacked = row.width() < row.layout()._wide_width()
                self.assertEqual(row.property("stacked"), stacked)
                self.assertGreaterEqual(label.width(), label.sizeHint().width())
                if stacked:
                    self.assertEqual(right(offset), right(self.window.line_ref))
                    self.assertEqual(right(offset), right(self.window.spin_min_occ))
                else:
                    # Shares Column 2 cleanly with Normalization Mode and Min Occupancy %.
                    self.assertEqual(offset.width(), self.window.spin_min_occ.width())
                    self.assertGreaterEqual(offset.width(), offset.minimumSizeHint().width())

    def test_the_last_column_holds_alignment_offset_and_layout_method_in_step(self):
        """Row 1 (Sequence Set) and Row 2 (Network Edges Input) match full width, while Row 3
        (Layout Cache: header) keeps [btn_open_cache] immediately left of Method: [cb_layout_method]
        flush right at every width, eliding long folder names cleanly without clipping."""
        from PySide6.QtCore import QPoint
        window = self.window
        window.tabs.setCurrentIndex(0)
        page = window.tabs.currentWidget().widget()
        combo, combo_label = window.cb_layout_method, window.labels["LAYOUT_METHOD"]
        cache_btn, fasta_btn, hdf5_btn = window.btn_open_cache, window.btn_open_fasta, window.btn_open_hdf5
        cache_header = window.findChild(self.namespace["QWidget"], "cacheHeaderRow")
        self.assertIs(cache_header, window.cache_header)

        def x(widget):
            return widget.mapTo(page, QPoint(0, 0)).x()

        def right(widget):
            return widget.mapTo(page, QPoint(widget.width(), 0)).x()

        # Populate a very long workspace folder name to confirm ElidedLabel never pushes Method: off-edge.
        long_folder = "Very_Long_Workspace_Cache_Folder_Name_For_Elision_Check_[ankh_large]_2026_v99"
        window._update_cache_section_meta(long_folder, "success", bold=True)
        self.flush()

        method_cluster_width = combo_label.sizeHint().width() + 8 + combo.minimumSizeHint().width()
        for width in (1400, 1200, 1000, 800, 600, 1400):
            self.resize_panel(width)
            with self.subTest(width=width):
                self.assertEqual(window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)
                self.assertGreaterEqual(combo_label.width(), combo_label.sizeHint().width())
                header_right = right(cache_header)
                self.assertEqual(right(fasta_btn), header_right)
                self.assertEqual(right(hdf5_btn), header_right)
                self.assertEqual(right(combo), header_right)
                self.assertEqual(x(window.cb_fasta), x(window.cb_hdf5))
                self.assertEqual(window.cb_fasta.width(), window.cb_hdf5.width())
                self.assertEqual(combo_label.width(), combo_label.sizeHint().width())
                self.assertEqual(right(combo) - x(combo_label), method_cluster_width)
                self.assertEqual(x(combo_label) - right(cache_btn), 12)
                self.assertLess(right(window.lbl_cache_section_meta), x(cache_btn))
                if width == 600:
                    self.assertTrue(window.lbl_cache_section_meta.is_elided())
                self.assert_geometry(cache_header)

        # Even when the meta status text is hidden/empty, the right cluster stays flush right.
        window._update_cache_section_meta("", "subtle")
        self.flush()
        self.assertEqual(right(combo), right(cache_header))
        self.assertEqual(x(combo_label) - right(cache_btn), 12)

        # Keyboard Tab order follows visual reading order across Rows 1 -> 2 -> 3 -> cards -> MSA.
        expected_chain = [
            window.cb_fasta,
            window.btn_open_fasta,
            window.cb_hdf5,
            window.btn_open_hdf5,
            window.btn_open_cache,
            window.cb_layout_method,
            window.cache_card_list,
            window.cb_msa,
        ]
        observed = []
        cur = window.cb_fasta
        seen = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            if cur in expected_chain:
                observed.append(cur)
            cur = cur.nextInFocusChain()
        self.assertEqual(observed, expected_chain)

    def test_the_layout_method_dropdown_shows_pacmap_in_full_at_every_width(self):
        """Its minimum is at least what a dropdown holding only PaCMAP is sized to, the label's width
        and the field's are the same stacked or side by side, and the longest text of its three
        choices is PaCMAP."""
        from PySide6.QtWidgets import QComboBox
        window = self.window
        combo = window.cb_layout_method
        window.tabs.setCurrentIndex(0)
        reference = QComboBox(combo.parentWidget())
        reference.addItem("PaCMAP")
        reference.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.addCleanup(reference.deleteLater)
        needed = reference.sizeHint().width()
        # It was given its own length before anything measured it, and kept it: a combo with none
        # is given twelve characters later (_prepare_responsive_layouts).
        self.assertEqual(combo.minimumContentsLength(), self.namespace["LAYOUT_METHOD_MINIMUM_CHARACTERS"])
        metrics = combo.fontMetrics()
        longest = max((combo.itemText(i) for i in range(combo.count())), key=metrics.horizontalAdvance)
        self.assertEqual(longest, "PaCMAP")
        self.assertGreaterEqual(combo.minimumSizeHint().width(), needed)
        # ...and no more than a few px past it: the last column starts only as far left as needed.
        self.assertLess(combo.minimumSizeHint().width() - needed, 8)
        for width in (1400, 1000, 600, 1400):
            self.resize_panel(width)
            with self.subTest(width=width):
                self.assertGreaterEqual(combo.width(), needed)
        # The narrowest window, with the report collapsed.
        self.window.resize(0, 850)
        self.window.main_split.setSizes([sum(self.window.main_split.sizes()), 0])
        self.flush()
        self.assertGreaterEqual(combo.width(), needed)

    def test_the_first_column_narrows_before_the_rest_of_the_row(self):
        """The aligned rows split into halves while both halves fit. Narrower, the
        first column gives way, down to its own minimum, while the rest of the row
        keeps its minimum. The fields stay side by side down to the width they
        need, which the narrowest window has room for once the report is
        collapsed: 798 px with Windows' unhinted text, a few more with Linux's, whose
        FreeType draws the row's labels wider."""
        from PySide6.QtCore import QPoint
        rows = [self.window.findChild(self.namespace["QWidget"], name) for name in
                ("alignmentModeRow", "alignmentReferenceRow", "filterRow")]
        need = rows[0].layout()._wide_width()
        self.assertEqual({row.layout()._wide_width() for row in rows}, {need})
        gap = self.namespace["CONFIG_FIELD_HORIZONTAL_SPACING"]
        first_min = max(row.layout()._column_minima()[0] for row in rows)
        self.resize_panel(1300)
        margin = self.window.tabs.currentWidget().width() - rows[0].width()

        def columns(row_width):
            """The first column's width and the rest of the row's."""
            self.resize_panel(row_width + margin)
            self.assertEqual(rows[0].width(), row_width)
            self.assertFalse(any(row.property("stacked") for row in rows), row_width)
            second = self.window.labels["NORM_MODE"].mapTo(rows[0], QPoint()).x()
            return second - gap, row_width - second

        first, rest = columns(1300 - margin)
        self.assertLessEqual(abs(first - rest), 1)
        rest_min = need - gap - first_min
        # Halves still, at the narrowest width where both halves fit.
        halves_floor = 2 * max(first_min, rest_min) + gap
        if halves_floor >= need:
            h_first, h_rest = columns(halves_floor)
            self.assertEqual((h_first, h_rest), (max(first_min, rest_min), max(first_min, rest_min)))
        self.assertEqual(columns(need + 40), (max(first_min, min((need + 40 - gap) // 2, need + 40 - gap - rest_min)),
                                              (need + 40) - gap - max(first_min, min((need + 40 - gap) // 2, need + 40 - gap - rest_min))))
        self.assertEqual(columns(need), (first_min, rest_min))
        self.resize_panel(need - 1 + margin)
        self.assertTrue(all(row.property("stacked") for row in rows))

        # The narrowest window, with the report collapsed, keeps them side by side.
        self.window.resize(0, 850)
        self.window.main_split.setSizes([sum(self.window.main_split.sizes()), 0])
        self.flush()
        self.assertEqual(self.window.width(), self.window.minimumWidth())
        self.assertLessEqual(need, rows[0].width())
        self.assertFalse(any(row.property("stacked") for row in rows))
        self.assert_geometry(self.window.tabs.currentWidget().widget())

    def test_narrowed_fields_keep_room_for_their_usual_values(self):
        """Each field narrowed for the full layout is at least as wide as Qt makes
        a box for a usual value: occupancy and Top Edge % 10.00, an offset of
        -999, a threshold to three decimals, and six characters of a
        normalization mode."""
        from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox
        window = self.window
        parent = window.spin_alignment_offset.parentWidget()

        def spin_box(low, high, decimals=None):
            box = QSpinBox(parent) if decimals is None else QDoubleSpinBox(parent)
            if decimals is not None:
                box.setDecimals(decimals)
            box.setRange(low, high)
            return box

        combo = QComboBox(parent)
        combo.addItem(window.cb_norm_mode.itemText(0)[:6])
        usual = {
            "FILTER_MIN_OCCUPANCY": spin_box(0, 10, 2),
            "TOP_EDGE_PERCENT": spin_box(0, 10, 2),
            "ALIGNMENT_OFFSET": spin_box(-999, 0),
            "SIMILARITY_THRESHOLD": spin_box(0, 1, 3),
            "NORM_MODE": combo,
        }
        for key, reference in usual.items():
            with self.subTest(field=key):
                self.assertGreaterEqual(window.inputs[key].minimumSizeHint().width(),
                                        reference.minimumSizeHint().width())
            reference.deleteLater()

    def test_alignment_offset_ignores_hover_wheel_but_accepts_keyboard(self):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtTest import QTest
        self.window.line_ref.setText("reference")
        offset = self.window.spin_alignment_offset
        offset.setValue(17)
        self.window.line_ref.setFocus()
        self.flush()
        self.assertFalse(offset.hasFocus())
        event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        self.app.sendEvent(offset, event)
        self.assertEqual(offset.value(), 17)
        self.assertFalse(event.isAccepted())
        offset.setFocus()
        QTest.keyClick(offset, Qt.Key.Key_Up)
        self.assertEqual(offset.value(), 18)

    def test_edge_filter_switch_button_toggles_mode_preserves_values_and_keeps_fixed_width(self):
        from PySide6.QtCore import QPoint
        window = self.window
        self.resize_panel(1400)
        choose_layout(window, "ssn")
        self.assertFalse(hasattr(window, "btn_clear_top_edge"))
        switch = window.btn_switch_edge_filter
        self.assertEqual(switch.objectName(), "switchEdgeFilterButton")
        self.assertEqual(switch.property("role"), "compact")
        self.assertEqual(switch.styleSheet(), "")

        # Starts in similarity_threshold mode by default.
        self.assertEqual(window.edge_filter_mode(), "similarity_threshold")
        self.assertEqual(switch.text(), "Use Top %")
        self.assertTrue(window.spin_thresh.isVisible())
        self.assertTrue(window.spin_thresh.isEnabled())
        self.assertFalse(window.spin_top.isVisible())
        self.assertFalse(window.spin_top.isEnabled())
        window.spin_thresh.setOptionalValue(0.75)
        self.flush()

        page = window.tabs.currentWidget().widget()
        switch_width_thresh = switch.width()
        spin_x_thresh = window.spin_thresh.mapTo(page, QPoint()).x()
        spin_w_thresh = window.spin_thresh.width()

        # Switch to Top Edge % mode: fixed button width and spinbox geometry do not jitter.
        switch.click()
        self.flush()
        self.assertEqual(window.edge_filter_mode(), "top_edge_percent")
        self.assertEqual(switch.text(), "Use Score")
        self.assertEqual(switch.width(), switch_width_thresh)
        self.assertEqual(window.spin_top.mapTo(page, QPoint()).x(), spin_x_thresh)
        self.assertEqual(window.spin_top.width(), spin_w_thresh)
        self.assertTrue(window.spin_top.isVisible())
        self.assertTrue(window.spin_top.isEnabled())
        self.assertTrue(window.labels["TOP_EDGE_PERCENT"].isVisible())
        self.assertTrue(window.labels["TOP_EDGE_PERCENT"].isEnabled())
        self.assertFalse(window.spin_thresh.isVisible())
        self.assertFalse(window.spin_thresh.isEnabled())
        self.assertFalse(window.labels["SIMILARITY_THRESHOLD"].isEnabled())

        for value in (5.0, 0.0):
            window.spin_top.setOptionalValue(value)
            self.flush()
            self.assertEqual(window._effective_edge_filter_values(), (None, value))
            self.assertEqual(window.collect_data()["TOP_EDGE_PERCENT"], str(value))
            self.assertEqual(window.collect_data()["SIMILARITY_THRESHOLD"], "None")
            self.assertEqual(window._widget_profile_value("TOP_EDGE_PERCENT"), str(value))
            self.assertEqual(window._widget_profile_value("SIMILARITY_THRESHOLD"), "None")
            cache_values = window._cache_setting_values()
            self.assertEqual(cache_values["top_edge_percent"], value)
            self.assertIsNone(cache_values["similarity_threshold"])

        # Switch back to Similarity Threshold mode: 0.75 is preserved in memory, Top Edge % suppressed.
        switch.click()
        self.flush()
        self.assertEqual(window.edge_filter_mode(), "similarity_threshold")
        self.assertEqual(switch.text(), "Use Top %")
        self.assertEqual(window.spin_thresh.optionalValue(), 0.75)
        self.assertEqual(window.spin_top.optionalValue(), 0.0)
        self.assertEqual(window._effective_edge_filter_values(), (0.75, None))
        self.assertEqual(window.collect_data()["SIMILARITY_THRESHOLD"], "0.75")
        self.assertEqual(window.collect_data()["TOP_EDGE_PERCENT"], "None")
        self.assertEqual(window._widget_profile_value("SIMILARITY_THRESHOLD"), "0.75")
        self.assertEqual(window._widget_profile_value("TOP_EDGE_PERCENT"), "None")
        cache_values = window._cache_setting_values()
        self.assertEqual(cache_values["similarity_threshold"], 0.75)
        self.assertIsNone(cache_values["top_edge_percent"])

        # Switching to UMAP/PaCMAP disables and hides SSN filter controls; returning restores active mode.
        switch.click()
        self.assertEqual(window.edge_filter_mode(), "top_edge_percent")
        for manifold in ("umap", "pacmap"):
            choose_layout(window, manifold)
            self.flush()
            self.assertFalse(switch.isEnabled())
            self.assertFalse(switch.isVisible())
            self.assertFalse(window.spin_thresh.isEnabled())
            self.assertFalse(window.spin_top.isEnabled())
            self.assertTrue(window.spin_min_occ.isEnabled())
            self.assertTrue(window.spin_min_occ.isVisible())
        choose_layout(window, "ssn")
        self.flush()
        self.assertEqual(window.edge_filter_mode(), "top_edge_percent")
        self.assertTrue(switch.isEnabled())
        self.assertTrue(switch.isVisible())
        self.assertTrue(window.spin_top.isEnabled())
        self.assertFalse(window.spin_thresh.isEnabled())

    def test_edge_filter_mode_persistence_profiles_legacy_load_and_export(self):
        import json
        from tests.config_gui_loader import directory_globals, directory_settings

        def open_saved(saved):
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            ns = self.gui_class._read_custom_settings.__globals__
            with patch.dict(ns, directory_globals(ns, folder.name)), patch.object(
                self.gui_class, "_read_custom_settings",
                return_value={**directory_settings(folder.name), **saved},
            ):
                win = self.gui_class()
            self.addCleanup(destroy_widget, win, self.app)
            stop_cache_hash_workers(win)
            return win

        # Startup / backward-compatibility loading rules.
        cases = (
            ({}, "similarity_threshold", None, None),
            ({"SIMILARITY_THRESHOLD": "0.45", "TOP_EDGE_PERCENT": "None"}, "similarity_threshold", 0.45, None),
            ({"SIMILARITY_THRESHOLD": "None", "TOP_EDGE_PERCENT": "5.0"}, "top_edge_percent", None, 5.0),
            ({"SIMILARITY_THRESHOLD": "None", "TOP_EDGE_PERCENT": "0.0"}, "top_edge_percent", None, 0.0),
            ({"SIMILARITY_THRESHOLD": "0.45", "TOP_EDGE_PERCENT": "5.0"}, "top_edge_percent", 0.45, 5.0),
        )
        for saved, expected_mode, expected_thresh, expected_top in cases:
            with self.subTest(saved=saved):
                win = open_saved(saved)
                self.assertEqual(win.edge_filter_mode(), expected_mode)
                self.assertEqual(win.spin_thresh.optionalValue(), expected_thresh)
                self.assertEqual(win.spin_top.optionalValue(), expected_top)
                if expected_mode == "top_edge_percent":
                    self.assertEqual(win._effective_edge_filter_values(), (None, expected_top))
                else:
                    self.assertEqual(win._effective_edge_filter_values(), (expected_thresh, None))

        # Saving Tab 1 (no Saved Config bar) persists only the active filter to viewer_settings.json.
        window = open_saved({"SIMILARITY_THRESHOLD": "0.6", "TOP_EDGE_PERCENT": "3.5"})
        self.assertEqual(window.edge_filter_mode(), "top_edge_percent")
        self.assertNotIn("inputs_outputs", window.profile_selectors)
        globals_dict = window.save_settings.__globals__
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir, "profiles")
            settings_path = Path(temp_dir, "viewer_settings.json")
            with patch.dict(globals_dict, {"DEFAULT_SETTINGS_FILE": str(settings_path)}):
                window._custom_settings = {"SAVED_CONFIG_DIR": str(root)}
                window.inputs["SAVED_CONFIG_DIR"].setText(str(root))
                window._saved_config_directory_committed()
                window.spin_thresh.setOptionalValue(0.6)
                window.spin_top.setOptionalValue(3.5)
                window._set_edge_filter_mode("top_edge_percent")

                self.assertTrue(window.save_settings())
                top_saved = json.loads(settings_path.read_text(encoding="utf-8"))
                self.assertEqual(top_saved["TOP_EDGE_PERCENT"], "3.5")
                self.assertEqual(top_saved["SIMILARITY_THRESHOLD"], "None")

                reloaded_top = open_saved(top_saved)
                self.assertEqual(reloaded_top.edge_filter_mode(), "top_edge_percent")
                self.assertEqual(reloaded_top.spin_top.optionalValue(), 3.5)
                self.assertIsNone(reloaded_top.spin_thresh.optionalValue())

                # Switch mode to similarity_threshold (0.6 still in memory) and save again.
                window.btn_switch_edge_filter.click()
                self.assertEqual(window.edge_filter_mode(), "similarity_threshold")
                self.assertEqual(window.spin_thresh.optionalValue(), 0.6)
                self.assertTrue(window.save_settings())
                score_saved = json.loads(settings_path.read_text(encoding="utf-8"))
                self.assertEqual(score_saved["SIMILARITY_THRESHOLD"], "0.6")
                self.assertEqual(score_saved["TOP_EDGE_PERCENT"], "None")

                reloaded_score = open_saved(score_saved)
                self.assertEqual(reloaded_score.edge_filter_mode(), "similarity_threshold")
                self.assertEqual(reloaded_score.spin_thresh.optionalValue(), 0.6)
                self.assertIsNone(reloaded_score.spin_top.optionalValue())

        # Carry-over (language/theme redraw) preserves active mode AND remembered inactive value.
        window.spin_thresh.setOptionalValue(0.55)
        window.spin_top.setOptionalValue(4.25)
        window._set_edge_filter_mode("similarity_threshold")
        carried = window.language_carry_over()
        self.assertEqual(carried["edge_filter_mode"], "similarity_threshold")
        restored = open_saved({})
        restored._restore_carried(carried)
        self.assertEqual(restored.edge_filter_mode(), "similarity_threshold")
        self.assertEqual(restored.spin_thresh.optionalValue(), 0.55)
        self.assertEqual(restored.spin_top.optionalValue(), 4.25)
        self.assertEqual(restored._effective_edge_filter_values(), (0.55, None))

        # Layout export & save_and_run emit only the active filter in SSN and None/None in manifold mode.
        restored.inputs["NODE_FASTA_FILE"].clear()
        restored.inputs["NODE_FASTA_FILE"].addItem("set.fasta")
        restored.inputs["INPUT_HDF5"].clear()
        restored.inputs["INPUT_HDF5"].addItem("net.h5")

        def make_cache_ready(win):
            saved_dir = os.path.abspath(win._resolved_directory_input("SAVED_LAYOUT_DIR"))
            win._cache_launch_allowed = True
            win.current_cache_folder = str(Path(saved_dir) / "folder")
            win.cb_cache_file.clear()
            win.cb_cache_file.addItem("New Layout", None)
            win.line_new_cache.setText("version_00")

        choose_layout(restored, "ssn")
        restored._set_edge_filter_mode("similarity_threshold")
        make_cache_ready(restored)
        export_thresh = restored._collect_layout_generation_settings()
        self.assertEqual((export_thresh.SIMILARITY_THRESHOLD, export_thresh.TOP_EDGE_PERCENT), (0.55, None))

        restored._set_edge_filter_mode("top_edge_percent")
        make_cache_ready(restored)
        export_top = restored._collect_layout_generation_settings()
        self.assertEqual((export_top.SIMILARITY_THRESHOLD, export_top.TOP_EDGE_PERCENT), (None, 4.25))

        captured = []
        with patch.object(restored, "save_settings", return_value=True), patch.object(
            self.namespace["QMessageBox"], "critical"
        ) as critical, patch.dict(
            restored.save_and_run.__globals__,
            {
                "_create_viewer_settings_snapshot": lambda payload: (captured.append(dict(payload)), "snap.json")[1],
                "_create_layout_settings_snapshot": lambda doc: "layout.json",
                "_handoff_to_layout_generator": lambda *a, **k: None,
            },
        ), patch.object(
            restored.save_and_run.__globals__["Hardware_Utils"], "resolve_device_selection", return_value="cpu"
        ):
            choose_layout(restored, "ssn")
            restored._set_edge_filter_mode("similarity_threshold")
            make_cache_ready(restored)
            restored.save_and_run()
            critical.assert_not_called()
            self.assertEqual((captured[-1]["SIMILARITY_THRESHOLD"], captured[-1]["TOP_EDGE_PERCENT"]), (0.55, None))

            restored._set_edge_filter_mode("top_edge_percent")
            make_cache_ready(restored)
            restored.save_and_run()
            critical.assert_not_called()
            self.assertEqual((captured[-1]["SIMILARITY_THRESHOLD"], captured[-1]["TOP_EDGE_PERCENT"]), (None, 4.25))

            choose_layout(restored, "umap")
            make_cache_ready(restored)
            restored.save_and_run()
            critical.assert_not_called()
            self.assertEqual((captured[-1]["SIMILARITY_THRESHOLD"], captured[-1]["TOP_EDGE_PERCENT"]), (None, None))

    def test_filter_row_controls_share_exact_vertical_alignment_across_layout_modes(self):
        from PySide6.QtCore import QPoint
        self.window.tabs.setCurrentIndex(0)
        self.resize_panel(1150)
        window = self.window
        reference_y = None
        reference_h = None
        for mode, widgets in (
            ("ssn", (window.spin_thresh, window.btn_switch_edge_filter, window.spin_min_occ)),
            ("umap", (window.spin_umap_k, window.spin_umap_md, window.spin_min_occ)),
            ("pacmap", (window.spin_pacmap_k, window.spin_min_occ)),
        ):
            choose_layout(window, mode)
            self.flush()
            with self.subTest(mode=mode):
                for widget in widgets:
                    self.assertTrue(widget.isVisible())
                    top_y = widget.mapTo(window, QPoint(0, 0)).y()
                    if reference_y is None:
                        reference_y = top_y
                        reference_h = widget.height()
                    self.assertEqual(top_y, reference_y)
                    self.assertEqual(widget.height(), reference_h)
        # Row 1 (Sequence Set) and Row 3 (Layout Cache folder button + Method:) controls align vertically.
        self.assertEqual(
            window.cb_fasta.mapTo(window, QPoint(0, 0)).y(),
            window.btn_open_fasta.mapTo(window, QPoint(0, 0)).y(),
        )
        self.assertEqual(
            window.btn_open_cache.mapTo(window, QPoint(0, 0)).y(),
            window.cb_layout_method.mapTo(window, QPoint(0, 0)).y(),
        )
        self.assertEqual(
            window.btn_open_cache.height(),
            window.cb_layout_method.height(),
        )

    def test_action_row_fills_width_and_stays_at_panel_bottom(self):
        from PySide6.QtWidgets import QWidget
        row = self.window.findChild(QWidget, "configActionButtons")
        layout = row.layout()
        for width in (600, 1400, 600):
            self.resize_panel(width)
            for bottom_height in (200, 350):
                self.window.left_split.setSizes([450, bottom_height])
                self.flush()
                panel = self.window.left_bottom_widget
                # The buttons end level with the report card beside them.
                self.assertEqual(panel.height() - row.geometry().bottom() - 1, 0)
                self.assertEqual(row.height(), layout.heightForWidth(row.width()))
                self.assertEqual(layout.itemAt(0).widget().x(), 0)
                self.assertEqual(layout.itemAt(4).widget().geometry().right(), row.width() - 1)
                self.assert_geometry(panel)

    def test_action_buttons_wrap_in_order_and_restore(self):
        from PySide6.QtCore import QRect
        from PySide6.QtWidgets import QPushButton, QWidget
        from desktop.Desktop_App import ResponsiveFlowLayout
        container = QWidget()
        layout = ResponsiveFlowLayout(container)
        buttons = [QPushButton(text) for text in (
            "Save & Run", "Export Layout Settings", "Consistency Check", "Save", "Exit"
        )]
        for button in buttons:
            layout.addWidget(button)
        container.show()
        for width in (300, 1000, 300):
            height = layout.heightForWidth(width)
            container.resize(width, height)
            layout.setGeometry(QRect(0, 0, width, height))
            self.flush()
            self.assert_geometry(container)
            positions = [(button.y(), button.x()) for button in buttons]
            self.assertEqual(positions, sorted(positions))
            self.assertEqual(len({button.y() for button in buttons}) > 1, width == 300)
        destroy_widget(container, self.app)

    def test_explicit_minimum_retains_horizontal_scroll_fallback(self):
        self.window.tabs.setCurrentIndex(0)
        orig_min = self.window.line_ref.minimumWidth()
        self.addCleanup(lambda: (self.window.line_ref.setMinimumWidth(orig_min), self.window.line_ref.updateGeometry()))
        self.window.line_ref.setMinimumWidth(700)
        self.resize_panel(600)
        self.assertGreater(self.window.tabs.currentWidget().horizontalScrollBar().maximum(), 0)
        self.assertGreaterEqual(self.window.line_ref.width(), 700)
        self.assert_geometry(self.window.tabs.currentWidget().widget())

    def test_label_column_is_the_longest_label_on_every_tab(self):
        window = self.window
        column = list(dict.fromkeys(window._label_column))
        self.assertGreater(len(column), 30)
        self.assertEqual(window.label_column_width,
                         max(self.natural_width(label) for label in column))
        # Stacked rows move their later labels into the column (600 px).
        for width in (1400, 600):
            self.resize_panel(width)
            with self.subTest(width=width):
                self.assertGreater(self.assert_fields_follow_the_label_column(window), 30)

    def open_window_with(self, *, folder=None, **classes):
        """A window built while the module uses ``classes`` in place of its own."""
        with patch.dict(self.namespace, classes):
            window = open_config_window(self.gui_class, self.directory.name if folder is None else folder)
        stop_cache_hash_workers(window)
        self.addCleanup(destroy_widget, window, self.app)
        window.show()
        self.flush()
        return window

    def test_a_later_label_longer_than_the_first_column_widens_it(self):
        """A stacked row moves its later labels into the column, so the longest
        of those counts too, or that row's fields would start further right."""
        QLabel = self.namespace["QLabel"]

        class LongLabel(QLabel):
            def __init__(self, text="", *args, **kwargs):
                if text == "Highlight Color:":
                    text = f"{text} {'~' * 30}"
                super().__init__(text, *args, **kwargs)

        window = self.open_window_with(QLabel=LongLabel)
        longest = window.labels["HOVER_COLOR"]
        self.assertEqual(window.label_column_width, self.natural_width(longest))
        self.assertGreater(window.label_column_width, self.window.label_column_width)
        for width in (1600, 700):
            self.resize_panel(width, window)
            with self.subTest(width=width):
                self.assertGreater(self.assert_fields_follow_the_label_column(window), 30)

    def test_the_low_resource_switches_labels_leave_the_shared_columns_alone(self):
        """The Visual Effects tab's Low Resource Mode section has columns of its own,
        so however long its labels are, the label column all tabs share and the colour
        grid's second column stay as they were, and every tab's fields stay in line."""
        QLabel = self.namespace["QLabel"]
        switch_labels = {self.window.labels[key].text()
                         for key in self.namespace["LOW_RESOURCE_SWITCH_LABELS"]}
        self.assertEqual(len(switch_labels), 5)

        class LongSwitchLabel(QLabel):
            def __init__(self, text="", *args, **kwargs):
                if text in switch_labels:
                    text = f"{text} {'~' * 40}"
                super().__init__(text, *args, **kwargs)

        window = self.open_window_with(QLabel=LongSwitchLabel)
        longest = max(self.natural_width(window.labels[key])
                      for key in self.namespace["LOW_RESOURCE_SWITCH_LABELS"])
        self.assertGreater(longest, self.window.label_column_width + 100)
        self.assertEqual(window.label_column_width, self.window.label_column_width)
        for key in ("TEXT_COLOR", "HOVER_COLOR", "EDGE_COLOR"):
            self.assertEqual(window.labels[key].width(), self.window.labels[key].width(), key)
        for width in (1600, 700):
            self.resize_panel(width, window)
            with self.subTest(width=width):
                self.assertGreater(self.assert_fields_follow_the_label_column(window), 30)

    def test_longer_labels_widen_the_column_without_clipping(self):
        """Labels and switch texts half again as long, as a translation may make
        them, move the fields and widen the switches; nothing overlaps or clips."""
        ResponsiveFieldLayout = self.namespace["ResponsiveFieldLayout"]
        QLabel = self.namespace["QLabel"]
        ToggleSwitch = self.namespace["ToggleSwitch"]

        def longer(text):
            return f"{text} {'~' * (len(text) // 2)}" if isinstance(text, str) and text else text

        class LongLabel(QLabel):
            def __init__(self, text="", *args, **kwargs):
                super().__init__(longer(text), *args, **kwargs)

        class LongToggle(ToggleSwitch):
            def __init__(self, on_text="ON", off_text="OFF", parent=None):
                super().__init__(longer(on_text), longer(off_text), parent)

        from desktop.Desktop_App import BUTTON_TEXT_PADDING

        window = self.open_window_with(QLabel=LongLabel, ToggleSwitch=LongToggle)
        self.assertGreater(window.label_column_width, self.window.label_column_width + 40)
        switches = window.findChildren(LongToggle)
        # Progressive simulation, Auto step size, Auto edge opacity, and the five Low Resource Mode switches.
        self.assertEqual(len(switches), 8)
        for switch in switches:
            text_width = switch.fontMetrics().horizontalAdvance(switch.text())
            self.assertGreaterEqual(switch.width() - text_width, 2 * BUTTON_TEXT_PADDING)
        for width in (1600, 700):
            self.resize_panel(width, window)
            with self.subTest(width=width):
                self.assertGreater(self.assert_fields_follow_the_label_column(window), 30)
            for index in range(window.tabs.count()):
                window.tabs.setCurrentIndex(index)
                self.flush()
                scroll = window.tabs.currentWidget()
                page = scroll.widget()
                self.assert_geometry(page)
                if width == 1600:
                    self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
                for group in page.findChildren(self.namespace["QWidget"]):
                    if not isinstance(group.layout(), ResponsiveFieldLayout):
                        continue
                    for label, _control in group.layout().pairs:
                        if label.isVisibleTo(page):
                            with self.subTest(width=width, label=group.objectName()):
                                self.assertGreaterEqual(label.width(),
                                                        self.natural_width(label))

    def test_fixed_width_labels_get_the_width_they_ask_for(self):
        """A label given a fixed width gets its size hint, not its text's advance.
        Linux font hinting can draw a text past its advance, which cut a pixel
        off "Min % Drop Threshold:" there. A right contents margin makes every
        label need 1 px more than its text's advance, on every platform."""
        QLabel = self.namespace["QLabel"]

        class OverhangLabel(QLabel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.setContentsMargins(0, 0, 1, 0)

        window = self.open_window_with(QLabel=OverhangLabel)
        fixed = [label for label in window.findChildren(OverhangLabel)
                 if label.text() and label.minimumWidth() == label.maximumWidth()]
        self.assertIn(window.labels["PERCENTAGE_DROP_THRESHOLD"], fixed)
        for width in (1600, 700):
            self.resize_panel(width, window)
            for label in fixed:
                with self.subTest(width=width, label=label.text()):
                    # QLabel's size hint is at least its minimum width, so this
                    # fails only when the fixed width is narrower than the text.
                    self.assertGreaterEqual(label.width(), label.sizeHint().width())

    def test_statistics_hint_wraps_inside_the_report(self):
        """At the window's default size the hint shown before the first report
        is wider than the report; it wraps there, in the report's font."""
        from PySide6.QtGui import QFontMetrics
        from PySide6.QtWidgets import QLabel, QTextEdit
        report = self.window.stat_display
        hint = report.findChild(QLabel, "wrappedPlaceholder")
        margin = int(report.document().documentMargin())
        self.assertTrue(hint.isVisible())
        self.assertEqual(hint.text(), report.placeholderText())
        self.assertEqual(QTextEdit.placeholderText(report), "")
        self.assertEqual(hint.font().family(), report.viewport().font().family())
        self.assertEqual(hint.geometry(),
                         report.viewport().rect().adjusted(margin, margin, -margin, -margin))
        self.assertGreater(QFontMetrics(hint.font()).horizontalAdvance(hint.text()), hint.width())
        self.assertLessEqual(hint.heightForWidth(hint.width()), hint.height())

        report.setPlainText("====== Network Statistics ======")
        self.assertFalse(hint.isVisible())


class WrappedPlaceholderTests(unittest.TestCase):
    """Desktop_App.WrappedPlaceholderTextEdit, the Config's statistics report:
    Qt shows only the first line of a QTextEdit's placeholder, so this box
    shows it word-wrapped instead."""

    HINT = "Select Fasta subset and HDF5 Network file, then click compute."

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def flush(self):
        for _ in range(4):
            self.app.processEvents()

    def show(self, widget, width):
        self.addCleanup(destroy_widget, widget, self.app)
        widget.resize(width, 200)
        widget.show()
        self.flush()

    def make_box(self):
        from desktop.Desktop_App import WrappedPlaceholderTextEdit
        box = WrappedPlaceholderTextEdit()
        box.setPlaceholderText(self.HINT)
        return box

    @staticmethod
    def hint(box):
        from PySide6.QtWidgets import QLabel
        return box.findChild(QLabel, "wrappedPlaceholder")

    def assert_hint_fills_the_viewport(self, box):
        margin = int(box.document().documentMargin())
        self.assertEqual(self.hint(box).geometry(),
                         box.viewport().rect().adjusted(margin, margin, -margin, -margin))

    def test_the_hint_wraps_where_qt_draws_a_placeholder(self):
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QFontMetrics, QPalette
        from PySide6.QtWidgets import QTextEdit
        box = self.make_box()
        self.show(box, 180)
        hint = self.hint(box)
        self.assertTrue(hint.isVisible())
        self.assert_hint_fills_the_viewport(box)
        self.assertGreater(QFontMetrics(hint.font()).horizontalAdvance(self.HINT), hint.width())
        self.assertGreater(hint.heightForWidth(hint.width()), QFontMetrics(hint.font()).height())
        self.assertLessEqual(hint.heightForWidth(hint.width()), hint.height())
        self.assertEqual(hint.foregroundRole(), QPalette.ColorRole.PlaceholderText)
        self.assertTrue(hint.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        # Qt's own placeholder stays empty, so the hint isn't drawn twice.
        self.assertEqual(box.placeholderText(), self.HINT)
        self.assertEqual(QTextEdit.placeholderText(box), "")

    def test_the_hint_shows_only_while_the_box_is_empty(self):
        box = self.make_box()
        self.show(box, 300)
        for fill, shown in ((lambda: box.setPlainText("A report"), False), (box.clear, True),
                            (lambda: box.setHtml("<b>A report</b>"), False), (box.clear, True),
                            (lambda: box.setPlaceholderText(""), False)):
            fill()
            self.flush()
            with self.subTest(text=box.toPlainText(), placeholder=box.placeholderText()):
                self.assertEqual(self.hint(box).isVisible(), shown)

    def test_the_hint_follows_the_box_size(self):
        box = self.make_box()
        self.show(box, 300)
        for width in (180, 520, 240):
            box.resize(width, 160)
            self.flush()
            with self.subTest(width=width):
                self.assert_hint_fills_the_viewport(box)

    def test_the_hint_keeps_the_box_font_when_the_box_moves_into_a_layout(self):
        # In the Config's order: Qt resets a styled box's child labels to the
        # application font when the box moves into its panel's layout.
        from PySide6.QtWidgets import QVBoxLayout, QWidget
        from desktop.Desktop_App import qt_monospace_font
        box = self.make_box()
        box.setFont(qt_monospace_font(box.font()))
        box.setStyleSheet("background-color: #f5f5f5;")
        panel = QWidget()
        QVBoxLayout(panel).addWidget(box)
        self.show(panel, 300)
        self.assertEqual(self.hint(box).font().family(), qt_monospace_font().family())
        self.assertEqual(self.hint(box).font(), box.viewport().font())


class ResponsiveColumnsLayoutTests(unittest.TestCase):
    """Equal columns side by side while they fit, else one full-width row each."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def test_columns_split_evenly_then_stack_and_say_so(self):
        from PySide6.QtCore import QRect
        from PySide6.QtWidgets import QWidget
        from desktop.Desktop_App import ResponsiveColumnsLayout

        host = QWidget()
        self.addCleanup(host.deleteLater)
        switches = []
        layout = ResponsiveColumnsLayout(host, spacing=24, on_stack=switches.append)
        first, second = QWidget(), QWidget()
        for widget, minimum in ((first, 200), (second, 300)):
            widget.setMinimumWidth(minimum)
            widget.setFixedHeight(40)
            layout.addWidget(widget)
        # Only the widest column counts towards the minimum, so the host can stack.
        self.assertEqual(layout.minimumSize().width(), 300)

        layout.setGeometry(QRect(0, 0, 724, 200))  # two columns of 350 px
        self.assertEqual(first.geometry(), QRect(0, 0, 350, 40))
        self.assertEqual(second.geometry(), QRect(374, 0, 350, 40))
        self.assertIs(host.property("stacked"), False)

        layout.setGeometry(QRect(0, 0, 500, 200))  # 238 px each: below 300
        self.assertEqual(first.geometry(), QRect(0, 0, 500, 40))
        self.assertEqual(second.geometry(), QRect(0, 64, 500, 40))
        self.assertIs(host.property("stacked"), True)
        self.assertEqual(layout.heightForWidth(500), 104)

        for _ in range(3):
            self.app.processEvents()
        self.assertEqual(switches, [False, True])



class StackedLabelWidthTests(unittest.TestCase):
    """ResponsiveFieldLayout(stacked_label_width=...): rows whose labels differ stack with
    their controls in one line, and stay out of the window's shared label column."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def row(self, texts, **options):
        from PySide6.QtWidgets import QLabel, QLineEdit, QWidget
        from desktop.Desktop_App import ResponsiveFieldLayout

        host = QWidget()
        self.addCleanup(host.deleteLater)
        pairs = [(QLabel(text), QLineEdit()) for text in texts]
        layout = ResponsiveFieldLayout(host, pairs, tuple(1 for _ in pairs), spacing=12,
                                       wrap_labels=False, **options)
        return host, layout

    def stacked_control_x(self, host, layout):
        from PySide6.QtCore import QRect
        layout.setGeometry(QRect(0, 0, 40, 400))      # narrower than any one column
        self.assertIs(host.property("stacked"), True)
        return [control.geometry().x() for _label, control in layout.pairs]

    def test_stacked_rows_share_the_given_label_width(self):
        _, bare = self.row(["Short:", "A longer label:"])
        bare_hints = [bare._label_width(label) for label, _ in bare.pairs]
        # Without it, a row's labels are as wide as its widest, which differs row to row.
        host_a, plain = self.row(["Short:", "A longer label:"])
        host_b, plain_single = self.row(["Brief:"])
        self.assertEqual(self.stacked_control_x(host_a, plain), [max(bare_hints) + 12] * 2)
        self.assertNotEqual(self.stacked_control_x(host_b, plain_single)[0], max(bare_hints) + 12)
        # With it, they share it, whatever their own labels.
        width = max(bare_hints) + 40
        host_a, row_a = self.row(["Short:", "A longer label:"], stacked_label_width=width)
        host_b, row_b = self.row(["Brief:"], stacked_label_width=width)
        self.assertEqual(self.stacked_control_x(host_a, row_a), [width + 12] * 2)
        self.assertEqual(self.stacked_control_x(host_b, row_b), [width + 12])
        # A label wider than the given width keeps its room.
        host_c, row_c = self.row(["A longer label:"], stacked_label_width=5)
        self.assertEqual(self.stacked_control_x(host_c, row_c), [bare._label_width(bare.pairs[1][0]) + 12])

    def test_the_minimum_counts_the_stacked_label_width_and_wide_rows_are_unchanged(self):
        from PySide6.QtCore import QRect
        host, layout = self.row(["Short:", "A longer label:"], stacked_label_width=300)
        control = max(layout._minimum(control).width() for _, control in layout.pairs)
        self.assertEqual(layout.minimumSize().width(), 300 + 12 + control)
        # Wide, each pair keeps its own label's width.
        _, plain = self.row(["Short:", "A longer label:"])
        for candidate in (layout, plain):
            candidate.setGeometry(QRect(0, 0, 2000, 400))
        self.assertIs(host.property("stacked"), False)
        self.assertEqual([control.geometry().x() for _l, control in layout.pairs],
                         [control.geometry().x() for _l, control in plain.pairs])
        self.assertIsNone(plain.stacked_label_width)


if __name__ == "__main__":
    unittest.main()
