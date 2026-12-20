# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive UI tests for the tabbed Viewer Session Card (desktop.Viewer_Session_Card)."""

from copy import deepcopy
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QGuiApplication, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QWidget,
)

from desktop.Desktop_App import ToggleSwitch  # noqa: E402
from desktop.Studio_Theme import TOKENS, apply_studio_theme  # noqa: E402
from desktop.Viewer_Colors import AUTO_COLOR, FIXED_DEFAULT_NODE_BOUNDARY_COLOR  # noqa: E402
from desktop.Viewer_Jobs import JobLane, JobRow  # noqa: E402
from desktop.Viewer_Session_Card import (  # noqa: E402
    EDGE_FILTER_MODE_SCORE,
    EDGE_FILTER_MODE_TOP_PERCENT,
    ManifoldSessionCard,
    PhysicsTab,
    SSNSessionCard,
    ViewerSessionCardBase,
    create_session_card,
)
from desktop.Viewer_State import (  # noqa: E402
    DESKTOP_VISUAL_PROFILE_DEFAULTS,
    INPUT_PROFILE_DEFAULTS,
    PHYSICS_PROFILE_DEFAULTS,
    VISUAL_PROFILE_DEFAULTS,
)
from desktop.Viewer_Widgets import ControlsButton, ControlsCard, PathField  # noqa: E402
from tests.theme_fixture import apply_theme_for_class  # noqa: E402
from tests.viewer_fixtures import RecordingCanvas, flush, shipped_actions  # noqa: E402
from utilities import Help_Pages  # noqa: E402


class FakeJobsSource:
    def __init__(self, lanes=()):
        self.current = list(lanes)
        self.calls = []

    def lanes(self):
        return list(self.current)

    def move(self, job_id, offset):
        self.calls.append(("move", job_id, offset))

    def remove(self, job_id):
        self.calls.append(("remove", job_id))

    def dismiss(self, job_id):
        self.calls.append(("dismiss", job_id))

    def open_log(self, job_id):
        self.calls.append(("log", job_id))


class FakeSessionController:
    """In-memory duck-typed stand-in for the Stage 2A Viewer session controller."""

    def __init__(
        self,
        *,
        mode="ssn",
        net_type="alignment",
        score_kind="efi_alignment_score",
        sim_running=False,
        manifold_running=False,
        has_alignment=True,
        top_edge_percent=None,
        similarity_threshold=0.5,
    ):
        self._mode = mode
        self._net_type = net_type
        self._score_kind = score_kind
        self._sim_running = sim_running
        self._manifold_running = manifold_running
        self.calls = []
        self.last_progress_cb = None
        self.last_finished_cb = None
        self.reload_result = (True, "Reloaded 1,234 edges.")
        self.recompute_result = (True, "Computing...")
        self.save_visual_result = (True, "Saved to (custom)")
        self.reference_result = (True, "Reference updated.")
        self.min_occ_result = (True, "Min occupancy updated.")

        self.session_settings = {
            **deepcopy(INPUT_PROFILE_DEFAULTS),
            "ALIGNMENT_SCORE": "global",
            "NORM_MODE": "alignment_length",
            "ALIGNMENT_REFERENCE": "",
            "ALIGNMENT_OFFSET": 0,
            "TOP_EDGE_PERCENT": top_edge_percent,
            "SIMILARITY_THRESHOLD": similarity_threshold,
            "FILTER_MIN_OCCUPANCY": 10.0,
            "UMAP_NEIGHBORS": 15,
            "UMAP_MIN_DIST": 0.1,
            "PACMAP_NEIGHBORS": 10,
            "HAS_ALIGNMENT": has_alignment,
            "HAS_REFERENCE": False,
            "LOADED_EDGE_POOL": {
                "ALIGNMENT_SCORE": "global",
                "NORM_MODE": "alignment_length",
                "TOP_EDGE_PERCENT": top_edge_percent,
                "SIMILARITY_THRESHOLD": similarity_threshold,
            },
        }
        self.physics_profiles = {
            "(default)": deepcopy(PHYSICS_PROFILE_DEFAULTS),
            "Fast": {
                **deepcopy(PHYSICS_PROFILE_DEFAULTS),
                "SPRING_K": 12.0,
                "COULOMB_K": 18.0,
                "DAMPING": 0.65,
                "AUTO_DT": True,
                "PACKING_GEOMETRY": "Circle",
                "PACKING_GRID_SIZE": 25.0,
            },
        }
        self.physics_settings = {
            **deepcopy(PHYSICS_PROFILE_DEFAULTS),
            "_available_devices": [
                ("Auto Benchmark", "auto"),
                ("CPU (Numba)", "cpu"),
                ("CUDA:0 (RTX 4090)", "cuda:0"),
            ],
            "_active_profile": "(default)",
        }
        self.visual_profiles = {
            "(default)": {**deepcopy(VISUAL_PROFILE_DEFAULTS), **deepcopy(DESKTOP_VISUAL_PROFILE_DEFAULTS)},
            "High Contrast": {
                **deepcopy(VISUAL_PROFILE_DEFAULTS),
                **deepcopy(DESKTOP_VISUAL_PROFILE_DEFAULTS),
                "NODE_SIZE": 16,
                "EDGE_WIDTH": 2.0,
                "EDGE_ALPHA": 0.5,
                "AUTO_EDGE_ALPHA": True,
                "BACKGROUND_COLOR": "#000000",
                "SHOW_FPS": True,
            },
        }
        self.visual_settings = {
            **deepcopy(VISUAL_PROFILE_DEFAULTS),
            **deepcopy(DESKTOP_VISUAL_PROFILE_DEFAULTS),
            "_active_profile": "(default)",
            "_is_dark": False,
        }

    def layout_mode(self):
        return self._mode

    def network_type(self):
        return self._net_type

    def score_kind(self):
        return self._score_kind

    def is_sim_running(self):
        return self._sim_running

    def is_manifold_running(self):
        return self._manifold_running

    def get_session_settings(self):
        return deepcopy(self.session_settings)

    def get_physics_settings(self):
        return deepcopy(self.physics_settings)

    def get_visual_settings(self):
        return deepcopy(self.visual_settings)

    def list_profiles(self, section):
        if section == "physics":
            return list(self.physics_profiles.keys())
        return list(self.visual_profiles.keys())

    def load_profile(self, section, name):
        self.calls.append(("load_profile", section, name))
        if section == "physics":
            data = deepcopy(self.physics_profiles[name])
            self.physics_settings.update(data)
            self.physics_settings["_active_profile"] = name
            return deepcopy(self.physics_settings)
        data = deepcopy(self.visual_profiles[name])
        self.visual_settings.update(data)
        self.visual_settings["_active_profile"] = name
        return deepcopy(self.visual_settings)

    def apply_reference_and_offset(self, reference_id, offset):
        self.calls.append(("apply_reference_and_offset", reference_id, offset))
        ok, msg = self.reference_result
        if ok:
            self.session_settings["ALIGNMENT_REFERENCE"] = reference_id
            self.session_settings["ALIGNMENT_OFFSET"] = offset
            self.session_settings["HAS_REFERENCE"] = bool(reference_id)
        return ok, msg

    def apply_min_occupancy(self, value):
        self.calls.append(("apply_min_occupancy", value))
        ok, msg = self.min_occ_result
        if ok:
            self.session_settings["FILTER_MIN_OCCUPANCY"] = value
        return ok, msg

    def reload_edges(self, *, alignment_score=None, normalization=None, top_edge_percent=None, similarity_threshold=None):
        self.calls.append((
            "reload_edges",
            {
                "alignment_score": alignment_score,
                "normalization": normalization,
                "top_edge_percent": top_edge_percent,
                "similarity_threshold": similarity_threshold,
            },
        ))
        ok, msg = self.reload_result
        if ok:
            if alignment_score is not None:
                self.session_settings["ALIGNMENT_SCORE"] = alignment_score
            if normalization is not None:
                self.session_settings["NORM_MODE"] = normalization
            self.session_settings["TOP_EDGE_PERCENT"] = top_edge_percent
            self.session_settings["SIMILARITY_THRESHOLD"] = similarity_threshold
            self.session_settings["LOADED_EDGE_POOL"] = {
                "ALIGNMENT_SCORE": self.session_settings["ALIGNMENT_SCORE"],
                "NORM_MODE": self.session_settings["NORM_MODE"],
                "TOP_EDGE_PERCENT": top_edge_percent,
                "SIMILARITY_THRESHOLD": similarity_threshold,
            }
        return ok, msg

    def start_manifold_recompute(
        self,
        *,
        alignment_score=None,
        normalization=None,
        umap_neighbors=None,
        umap_min_dist=None,
        pacmap_neighbors=None,
        on_progress=None,
        on_finished=None,
    ):
        self.calls.append((
            "start_manifold_recompute",
            {
                "alignment_score": alignment_score,
                "normalization": normalization,
                "umap_neighbors": umap_neighbors,
                "umap_min_dist": umap_min_dist,
                "pacmap_neighbors": pacmap_neighbors,
            },
        ))
        self.last_progress_cb = on_progress
        self.last_finished_cb = on_finished
        ok, msg = self.recompute_result
        if ok:
            self._manifold_running = True
        return ok, msg

    def cancel_manifold_recompute(self):
        self.calls.append(("cancel_manifold_recompute",))
        self._manifold_running = False

    def apply_physics_settings(self, updates):
        self.calls.append(("apply_physics_settings", dict(updates)))
        self.physics_settings.update(updates)
        return deepcopy(self.physics_settings)

    def apply_visual_settings(self, updates):
        self.calls.append(("apply_visual_settings", dict(updates)))
        self.visual_settings.update(updates)
        return deepcopy(self.visual_settings)

    def save_visual_to_custom(self):
        self.calls.append(("save_visual_to_custom",))
        ok, msg = self.save_visual_result
        if ok:
            self.visual_profiles["(custom)"] = {
                k: v for k, v in self.visual_settings.items() if not k.startswith("_")
            }
            self.visual_settings["_active_profile"] = "(custom)"
        return ok, msg


def _send_wheel(widget, delta=-120, position=None):
    point = QPointF(widget.rect().center() if position is None else position)
    event = QWheelEvent(
        point,
        QPointF(widget.mapToGlobal(point.toPoint())),
        QPoint(0, 0),
        QPoint(0, delta),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)


class ViewerSessionCardTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.files = {
            "node_fasta": self.root / "Input_Files" / "Sequence_Sets" / "set.fasta",
            "network_hdf5": self.root / "Input_Files" / "Networks_EValues" / "network.h5",
            "msa": self.root / "Input_Files" / "Multiple_Alignments" / "aln.fasta",
            "embedding": self.root / "Embeddings" / "embed.h5",
            "layout_cache": self.root / "Cache_Files" / "Saved_Layouts" / "cache" / "version_00.h5",
        }
        for path in self.files.values():
            path.parent.mkdir(parents=True)
            path.write_text("x", encoding="utf-8")
        self.info = {
            "node_count": 3817,
            "visible_node_count": 3756,
            "edge_count": 728285,
            "shown_edge_count": 727459,
            "inputs": {key: str(path) for key, path in self.files.items()},
            "directories": {
                "INPUT_FILE_DIR": str(self.root / "Input_Files"),
                "CACHE_FILE_DIR": str(self.root / "Cache_Files"),
                "ANALYSIS_RESULT_DIR": str(self.root / "Analysis_Results"),
                "EMBED_DIR": str(self.root / "Embeddings"),
            },
            "project_root": str(self.root),
        }
        self.command = mock.Mock()
        self.command_line_open = False
        self.jobs = FakeJobsSource()
        self.host = RecordingCanvas()
        self.addCleanup(self._cleanup_host)
        self.host.setGeometry(10, 0, 1020, 820)
        self.host.show()
        flush(self.app)

    def _cleanup_host(self):
        self.host.hide()
        self.host.deleteLater()
        flush(self.app)

    def make_button(self, controller, *, manifold=False, jobs=None):
        btn = ControlsButton(
            "Session and controls",
            shipped_actions(manifold=manifold),
            self.host,
            host=self.host,
            session=lambda: self.info,
            controls_title="Mouse and keyboard controls",
            area=lambda: self.host.rect().adjusted(8, 8, -8, -8),
            command=self.command,
            command_line_open=lambda: self.command_line_open,
            jobs=self.jobs if jobs is None else jobs,
            session_controller=controller,
        )
        btn.move(20, 770)
        btn.show()
        flush(self.app)
        return btn


class CardVariantsAndTabsTests(ViewerSessionCardTestCase):
    def test_ssn_card_has_five_tabs_and_manifold_card_has_four_tabs(self):
        ssn_ctrl = FakeSessionController(mode="ssn")
        ssn_card = create_session_card(
            "Session and controls",
            shipped_actions(),
            parent=self.host,
            session=lambda: self.info,
            jobs=self.jobs,
            session_controller=ssn_ctrl,
        )
        self.addCleanup(ssn_card.close)
        self.assertIsInstance(ssn_card, SSNSessionCard)
        self.assertEqual(ssn_card.tab_keys(), ("session", "physics", "visual", "jobs", "info"))
        self.assertIsNotNone(ssn_card.physics_tab)
        self.assertIn("AUTO_EDGE_ALPHA", ssn_card.visual_tab.controls)
        self.assertEqual(ssn_card.session_tab.method_badge.text(), "SSN")

        for mode, badge in (("umap", "UMAP"), ("pacmap", "PaCMAP")):
            ctrl = FakeSessionController(mode=mode)
            card = create_session_card(
                "Session and controls",
                shipped_actions(manifold=True),
                parent=self.host,
                session=lambda: self.info,
                jobs=self.jobs,
                session_controller=ctrl,
            )
            self.addCleanup(card.close)
            self.assertIsInstance(card, ManifoldSessionCard)
            self.assertEqual(card.tab_keys(), ("session", "visual", "jobs", "info"))
            self.assertIsNone(card.physics_tab)
            self.assertIsNone(card.tab_button("physics"))
            self.assertNotIn("AUTO_EDGE_ALPHA", card.visual_tab.controls)
            self.assertEqual(card.session_tab.method_badge.text(), badge)
            self.assertFalse(card.set_active_tab("physics"))

    def test_controls_card_delegates_with_controller_and_preserves_legacy_without(self):
        legacy = ControlsCard("x", shipped_actions(), parent=self.host, session=lambda: self.info)
        self.addCleanup(legacy.close)
        self.assertIs(type(legacy), ControlsCard)

        tabbed = ControlsCard(
            "x",
            shipped_actions(),
            parent=self.host,
            session=lambda: self.info,
            session_controller=FakeSessionController(mode="ssn"),
        )
        self.addCleanup(tabbed.close)
        self.assertIsInstance(tabbed, SSNSessionCard)

    def test_list_of_commands_moved_from_header_into_info_tab(self):
        ctrl = FakeSessionController(mode="ssn")
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        flush(self.app)

        header_widgets = [
            card.header_layout.itemAt(i).widget()
            for i in range(card.header_layout.count())
            if card.header_layout.itemAt(i).widget() is not None
        ]
        self.assertEqual([w.objectName() for w in header_widgets], ["sessionTabTrack", "controlsClose"])
        self.assertNotIn(card.commands_button, header_widgets)
        self.assertTrue(card.info_tab.isAncestorOf(card.commands_button))
        self.assertEqual(card.commands_button.text(), "List of commands")

        # Verify opening command list and missing-doc disabled state inside Info tab.
        card.set_active_tab("info")
        flush(self.app)
        self.assertEqual(len(card.descriptions), 14)

        docs = self.root / "docs"
        docs.mkdir()
        (docs / "list_of_commands.html").write_text("<html></html>", encoding="utf-8")
        with mock.patch.object(Help_Pages, "DOCS_DIR", docs), \
                mock.patch("desktop.Viewer_Session_Card.installed_language", return_value=None), \
                mock.patch("desktop.Viewer_Session_Card.Desktop_Open") as opener:
            card.show_command_list_availability()
            self.assertTrue(card.commands_button.isEnabled())
            QTest.mouseClick(card.commands_button, Qt.MouseButton.LeftButton)
            opener.open_path.assert_called_once()
            self.assertEqual(Path(opener.open_path.call_args.args[0]), docs / "list_of_commands.html")

        empty_docs = self.root / "no_docs"
        empty_docs.mkdir()
        with mock.patch.object(Help_Pages, "DOCS_DIR", empty_docs), \
                mock.patch("desktop.Viewer_Session_Card.Desktop_Open") as opener:
            card.show_command_list_availability()
            self.assertFalse(card.commands_button.isEnabled())
            self.assertIn("docs/list_of_commands.html", card.commands_button.toolTip())
            self.assertFalse(card.open_command_list())
            opener.open_path.assert_not_called()

    def test_stable_width_across_all_tabs(self):
        ctrl = FakeSessionController(mode="ssn")
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        flush(self.app)
        widths = []
        for tab_key in card.tab_keys():
            card.set_active_tab(tab_key)
            flush(self.app)
            widths.append(card.width())
        self.assertEqual(len(set(widths)), 1, f"Card width jumped across tabs: {widths}")


class SSNSessionTabTests(ViewerSessionCardTestCase):
    def test_reload_edges_is_explicit_and_dirty_gated(self):
        ctrl = FakeSessionController(mode="ssn", top_edge_percent=None, similarity_threshold=0.5)
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        flush(self.app)
        tab = card.session_tab

        self.assertEqual(tab.edge_filter_mode(), EDGE_FILTER_MODE_SCORE)
        self.assertFalse(tab.reload_edges_button.isEnabled())
        self.assertEqual(ctrl.calls, [])

        # Editing cutoff enables Reload Edges WITHOUT auto-reloading.
        tab.threshold_spin.setValue(0.75)
        self.assertTrue(tab.reload_edges_button.isEnabled())
        self.assertEqual(ctrl.calls, [])

        # Returning to original loaded cutoff disables Reload Edges again.
        tab.threshold_spin.setValue(0.5)
        self.assertFalse(tab.reload_edges_button.isEnabled())

        # Switching to Top Edge % mode and setting 2.5% enables Reload Edges.
        QTest.mouseClick(tab.switch_edge_filter_button, Qt.MouseButton.LeftButton)
        self.assertEqual(tab.edge_filter_mode(), EDGE_FILTER_MODE_TOP_PERCENT)
        self.assertEqual(tab.switch_edge_filter_button.text(), "Use Score")
        tab.top_percent_spin.setValue(2.5)
        self.assertTrue(tab.reload_edges_button.isEnabled())
        self.assertEqual(ctrl.calls, [])

        # Changing Alignment Score Mode to local drops alignment_length normalization.
        local_idx = tab.score_mode_combo.findData("local")
        tab.score_mode_combo.setCurrentIndex(local_idx)
        self.assertEqual(tab.norm_mode_combo.findData("alignment_length"), -1)
        self.assertEqual(tab.norm_mode_combo.currentData(), "longer_sequence")

        # Clicking Reload Edges calls controller once with exact kwargs and resets dirty state.
        QTest.mouseClick(tab.reload_edges_button, Qt.MouseButton.LeftButton)
        reload_calls = [c for c in ctrl.calls if c[0] == "reload_edges"]
        self.assertEqual(len(reload_calls), 1)
        self.assertEqual(
            reload_calls[0][1],
            {
                "alignment_score": "local",
                "normalization": "longer_sequence",
                "top_edge_percent": 2.5,
                "similarity_threshold": None,
            },
        )
        self.assertIn("Reloaded", tab.status_label.text())
        self.assertFalse(tab.reload_edges_button.isEnabled())

    def test_reload_edges_error_shows_inline_feedback_without_disabling_retry(self):
        ctrl = FakeSessionController(mode="ssn", top_edge_percent=1.0, similarity_threshold=None)
        ctrl.reload_result = (False, "HDF5 dataset missing")
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        flush(self.app)
        tab = card.session_tab

        self.assertEqual(tab.edge_filter_mode(), EDGE_FILTER_MODE_TOP_PERCENT)
        tab.top_percent_spin.setValue(5.0)
        self.assertTrue(tab.reload_edges_button.isEnabled())
        QTest.mouseClick(tab.reload_edges_button, Qt.MouseButton.LeftButton)
        self.assertEqual(tab.status_label.text(), "HDF5 dataset missing")
        self.assertEqual(tab.status_label.property("status"), "danger")
        self.assertTrue(tab.reload_edges_button.isEnabled())

    def test_blast_network_disables_score_and_normalization_and_passes_none(self):
        ctrl = FakeSessionController(mode="ssn", net_type="blast", similarity_threshold=10.0)
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        flush(self.app)
        tab = card.session_tab

        self.assertFalse(tab.score_mode_combo.isEnabled())
        self.assertFalse(tab.norm_mode_combo.isEnabled())
        self.assertEqual(tab.score_mode_combo.currentIndex(), -1)
        self.assertEqual(tab.norm_mode_combo.currentIndex(), -1)

        tab.threshold_spin.setValue(25.0)
        self.assertTrue(tab.reload_edges_button.isEnabled())
        QTest.mouseClick(tab.reload_edges_button, Qt.MouseButton.LeftButton)
        reload_calls = [c for c in ctrl.calls if c[0] == "reload_edges"]
        self.assertEqual(reload_calls[0][1]["alignment_score"], None)
        self.assertEqual(reload_calls[0][1]["normalization"], None)
        self.assertEqual(reload_calls[0][1]["similarity_threshold"], 25.0)

    def test_alignment_reference_offset_and_min_occupancy_controls(self):
        ctrl = FakeSessionController(mode="ssn", has_alignment=True)
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        flush(self.app)
        tab = card.session_tab

        self.assertTrue(tab.reference_edit.isEnabled())
        self.assertFalse(tab.offset_spin.isEnabled())

        tab.reference_edit.setFocus()
        tab.reference_edit.setText("SEQ_A")
        self.assertTrue(tab.offset_spin.isEnabled())
        QTest.keyClick(tab.reference_edit, Qt.Key.Key_Return)
        self.assertIn(("apply_reference_and_offset", "SEQ_A", 0), ctrl.calls)

        tab.offset_spin.setValue(42)
        self.assertIn(("apply_reference_and_offset", "SEQ_A", 42), ctrl.calls)

        tab.min_occupancy_spin.setValue(25.5)
        self.assertIn(("apply_min_occupancy", 25.5), ctrl.calls)

        # When HAS_ALIGNMENT is False, alignment inputs disable cleanly.
        ctrl.session_settings["HAS_ALIGNMENT"] = False
        card.refresh()
        self.assertFalse(tab.reference_edit.isEnabled())
        self.assertFalse(tab.offset_spin.isEnabled())
        self.assertFalse(tab.min_occupancy_spin.isEnabled())


class ManifoldSessionTabTests(ViewerSessionCardTestCase):
    def test_umap_recompute_progress_and_cancel_flow(self):
        ctrl = FakeSessionController(mode="umap", net_type="alignment")
        btn = self.make_button(ctrl, manifold=True)
        card = btn.toggle_card()
        flush(self.app)
        tab = card.session_tab

        self.assertIsNotNone(tab.umap_neighbors_spin)
        self.assertIsNotNone(tab.umap_min_dist_spin)
        self.assertIsNone(tab.pacmap_neighbors_spin)
        self.assertIsNone(tab.reload_edges_button)
        self.assertEqual(tab.recompute_button.text(), "Recompute Layout")

        tab.umap_neighbors_spin.setValue(30)
        tab.umap_min_dist_spin.setValue(0.25)
        QTest.mouseClick(tab.recompute_button, Qt.MouseButton.LeftButton)

        start_calls = [c for c in ctrl.calls if c[0] == "start_manifold_recompute"]
        self.assertEqual(len(start_calls), 1)
        self.assertEqual(start_calls[0][1]["umap_neighbors"], 30)
        self.assertAlmostEqual(start_calls[0][1]["umap_min_dist"], 0.25)
        self.assertEqual(tab.recompute_button.text(), "Cancel")
        self.assertFalse(tab.umap_neighbors_spin.isEnabled())
        self.assertFalse(tab.umap_min_dist_spin.isEnabled())

        # Progress callback supports Stage 2A's (status, fraction) signature and (fraction, status).
        ctrl.last_progress_cb("Optimizing embedding", 0.6)
        self.assertIn("60%", tab.progress_label.text())
        self.assertIn("Optimizing embedding", tab.progress_label.text())
        ctrl.last_progress_cb("Building k-NN graph...", None)
        self.assertEqual(tab.progress_label.text(), "Building k-NN graph...")

        # Clicking Cancel invokes cancel_manifold_recompute and restores idle UI.
        QTest.mouseClick(tab.recompute_button, Qt.MouseButton.LeftButton)
        self.assertIn(("cancel_manifold_recompute",), ctrl.calls)
        self.assertEqual(tab.recompute_button.text(), "Recompute Layout")
        self.assertTrue(tab.umap_neighbors_spin.isEnabled())

    def test_pacmap_recompute_and_completion_callback(self):
        ctrl = FakeSessionController(mode="pacmap", net_type="blast")
        btn = self.make_button(ctrl, manifold=True)
        card = btn.toggle_card()
        flush(self.app)
        tab = card.session_tab

        self.assertIsNotNone(tab.pacmap_neighbors_spin)
        self.assertIsNone(tab.umap_neighbors_spin)
        self.assertFalse(tab.score_mode_combo.isEnabled())
        self.assertFalse(tab.norm_mode_combo.isEnabled())

        tab.pacmap_neighbors_spin.setValue(18)
        QTest.mouseClick(tab.recompute_button, Qt.MouseButton.LeftButton)
        start_calls = [c for c in ctrl.calls if c[0] == "start_manifold_recompute"]
        self.assertEqual(start_calls[0][1]["pacmap_neighbors"], 18)
        self.assertIsNone(start_calls[0][1]["alignment_score"])
        self.assertIsNone(start_calls[0][1]["normalization"])

        ctrl.last_progress_cb(150, 450, "Phase 2")
        self.assertIn("33%", tab.progress_label.text())
        self.assertIn("Phase 2", tab.progress_label.text())

        ctrl._manifold_running = False
        ctrl.last_finished_cb(True, "PaCMAP finished.")
        self.assertEqual(tab.recompute_button.text(), "Recompute Layout")
        self.assertEqual(tab.progress_label.text(), "PaCMAP finished.")
        self.assertEqual(tab.progress_label.property("status"), "success")


class PhysicsTabTests(ViewerSessionCardTestCase):
    def test_device_gating_live_forces_integration_and_profile_switching(self):
        ctrl = FakeSessionController(mode="ssn", sim_running=True)
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        card.set_active_tab("physics")
        flush(self.app)
        ptab = card.physics_tab

        # Compute device is disabled while simulation is running, with exact tooltip.
        self.assertFalse(ptab.device_combo.isEnabled())
        self.assertEqual(ptab.device_combo.toolTip(), PhysicsTab.DEVICE_LOCKED_TOOLTIP)

        # Live forces stay enabled and stream updates immediately even while running.
        self.assertTrue(ptab.controls["SPRING_K"].slider.isEnabled())
        ptab.controls["SPRING_K"].slider.setValue(95)  # 9.5
        self.assertIn(("apply_physics_settings", {"SPRING_K": 9.5}), ctrl.calls)

        ptab.controls["DAMPING"].spinbox.setValue(1.25)
        self.assertIn(("apply_physics_settings", {"DAMPING": 1.25}), ctrl.calls)

        # Stopping simulation unlocks Compute Device immediately via ControlsButton.set_sim_running.
        ctrl._sim_running = False
        btn.set_sim_running(False)
        self.assertTrue(ptab.device_combo.isEnabled())
        cuda_idx = ptab.device_combo.findData("cuda:0")
        ptab.device_combo.setCurrentIndex(cuda_idx)
        self.assertIn(("apply_physics_settings", {"LAYOUT_DEVICE_SELECTION": "cuda:0"}), ctrl.calls)

        # Auto DT disables DT spinbox and reports change.
        self.assertTrue(ptab.dt_spin.isEnabled())
        ptab.dt_spin.setValue(0.002)
        self.assertIn(("apply_physics_settings", {"DT": 0.002}), ctrl.calls)
        ptab.auto_dt_switch.setChecked(True)
        self.assertFalse(ptab.dt_spin.isEnabled())
        self.assertIn(("apply_physics_settings", {"AUTO_DT": True}), ctrl.calls)

        # Integration, stopping & packing controls report changes.
        ptab.max_steps_spin.setValue(25000)
        self.assertIn(("apply_physics_settings", {"MAX_STEPS": 25000}), ctrl.calls)
        ptab.rmsd_threshold_spin.setValue(0.0005)
        self.assertIn(("apply_physics_settings", {"RMSD_THRESHOLD": 0.0005}), ctrl.calls)
        ptab.pct_drop_spin.setValue(0.25)
        self.assertIn(("apply_physics_settings", {"PERCENTAGE_DROP_THRESHOLD": 0.25}), ctrl.calls)
        ptab.rmsd_window_row.spinbox.setValue(200)
        self.assertIn(("apply_physics_settings", {"RMSD_WINDOW": 200}), ctrl.calls)
        ptab.progressive_switch.setChecked(True)
        self.assertIn(("apply_physics_settings", {"ENABLE_PROGRESSIVE_SIMULATION": True}), ctrl.calls)
        circle_idx = ptab.packing_geometry_combo.findData("Circle")
        ptab.packing_geometry_combo.setCurrentIndex(circle_idx)
        self.assertIn(("apply_physics_settings", {"PACKING_GEOMETRY": "Circle"}), ctrl.calls)
        ptab.packing_grid_row.spinbox.setValue(40.0)
        self.assertIn(("apply_physics_settings", {"PACKING_GRID_SIZE": 40.0}), ctrl.calls)

        # Saved Config profile switch calls load_profile and updates UI without spurious apply calls.
        ctrl.calls.clear()
        fast_idx = ptab.profile_combo.findText("Fast")
        ptab.profile_combo.setCurrentIndex(fast_idx)
        self.assertEqual(ctrl.calls, [("load_profile", "physics", "Fast")])
        self.assertAlmostEqual(ptab.controls["SPRING_K"].value(), 12.0)
        self.assertAlmostEqual(ptab.controls["COULOMB_K"].value(), 18.0)
        self.assertTrue(ptab.auto_dt_switch.isChecked())
        self.assertEqual(ptab.packing_geometry_combo.currentData(), "Circle")


class VisualTabTests(ViewerSessionCardTestCase):
    def test_visual_sliders_auto_edge_alpha_colors_switches_and_save(self):
        ctrl = FakeSessionController(mode="ssn")
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        card.set_active_tab("visual")
        flush(self.app)
        vtab = card.visual_tab

        # Live slider updates
        vtab.controls["NODE_SIZE"].slider.setValue(14)
        self.assertIn(("apply_visual_settings", {"NODE_SIZE": 14}), ctrl.calls)

        # Edge Opacity Auto switch disables slider/spinbox on SSN card
        self.assertIn("AUTO_EDGE_ALPHA", vtab.controls)
        vtab.controls["AUTO_EDGE_ALPHA"].setChecked(True)
        self.assertFalse(vtab.controls["EDGE_ALPHA"].slider.isEnabled())
        self.assertFalse(vtab.controls["EDGE_ALPHA"].spinbox.isEnabled())
        self.assertIn(("apply_visual_settings", {"AUTO_EDGE_ALPHA": True}), ctrl.calls)

        # All 7 color rows present; first 6 support auto, NODE_BOUNDARY_COLOR does not.
        self.assertEqual(len(vtab.color_rows), 7)
        for key in (
            "BACKGROUND_COLOR",
            "TEXT_COLOR",
            "INITIAL_NODE_COLOR",
            "HOVER_COLOR",
            "CONNECTED_NODE_COLOR",
            "EDGE_COLOR",
        ):
            self.assertTrue(vtab.color_rows[key].allow_auto, key)
            self.assertIsNotNone(vtab.color_rows[key].auto_pair, key)
            self.assertEqual(vtab.color_rows[key].value(), AUTO_COLOR, key)
        boundary = vtab.color_rows["NODE_BOUNDARY_COLOR"]
        self.assertFalse(boundary.allow_auto)
        self.assertIsNone(boundary.auto_pair)
        self.assertEqual(boundary.value(), FIXED_DEFAULT_NODE_BOUNDARY_COLOR)

        # Typing valid hex color updates live; invalid text on boundary ("auto") reverts on commit.
        bg = vtab.color_rows["BACKGROUND_COLOR"]
        bg.field.setText("#223344")
        self.assertIn(("apply_visual_settings", {"BACKGROUND_COLOR": "#223344"}), ctrl.calls)

        boundary.field.setFocus()
        boundary.field.setText("auto")
        QTest.keyClick(boundary.field, Qt.Key.Key_Return)
        self.assertEqual(boundary.field.text(), FIXED_DEFAULT_NODE_BOUNDARY_COLOR)

        # ColorPicker popup supports selecting auto on auto-capable colors.
        picker = bg.open_picker()
        self.addCleanup(bg.close_picker)
        self.assertIsNotNone(picker.auto_button)
        QTest.mouseClick(picker.auto_button, Qt.MouseButton.LeftButton)
        self.assertEqual(bg.value(), AUTO_COLOR)
        self.assertIn(("apply_visual_settings", {"BACKGROUND_COLOR": AUTO_COLOR}), ctrl.calls)

        # All 5 performance & diagnostics switches update live.
        for key in (
            "FEWER_EDGES_WHILE_MOVING",
            "LOW_RESOURCE_ANIMATIONS",
            "LOW_RESOURCE_DRAWING",
            "LOW_RESOURCE_WEBSERVER",
            "SHOW_FPS",
        ):
            vtab.controls[key].setChecked(True)
            self.assertIn(("apply_visual_settings", {key: True}), ctrl.calls)

        # Save button persists to (custom) and displays inline feedback.
        QTest.mouseClick(vtab.save_button, Qt.MouseButton.LeftButton)
        self.assertIn(("save_visual_to_custom",), ctrl.calls)
        self.assertTrue(vtab.save_feedback_label.isVisible())
        self.assertEqual(vtab.save_feedback_label.text(), "Saved to (custom)")
        self.assertEqual(vtab.save_feedback_label.property("status"), "success")

        # Profile dropdown switches profiles cleanly without double-applying.
        ctrl.calls.clear()
        hc_idx = vtab.profile_combo.findText("High Contrast")
        vtab.profile_combo.setCurrentIndex(hc_idx)
        self.assertEqual(ctrl.calls, [("load_profile", "visual", "High Contrast")])
        self.assertEqual(vtab.controls["NODE_SIZE"].value(), 16)
        self.assertEqual(vtab.color_rows["BACKGROUND_COLOR"].value(), "#000000")
        self.assertTrue(vtab.controls["SHOW_FPS"].isChecked())


class JobsTabAndButtonNavigationTests(ViewerSessionCardTestCase):
    def test_jobs_tab_badge_open_to_tab_and_last_tab_memory(self):
        ctrl = FakeSessionController(mode="ssn")
        jobs = FakeJobsSource([
            JobLane("files", "Files", (
                JobRow(1, "running", "print -> map.png", "/out/1", 1, 100.0),
                JobRow(2, "queued", "label -> a.xlsx", "/out/2", 2),
            ))
        ])
        btn = self.make_button(ctrl, jobs=jobs)

        # Opening directly to Jobs tab jumps straight there and displays live badge count.
        card = btn.open_to_tab("jobs")
        flush(self.app)
        self.assertEqual(card.active_tab(), "jobs")
        self.assertEqual(card.jobs_badge_count(), 2)
        self.assertEqual(card.tab_button("jobs").text(), "Jobs (2)")
        self.assertTrue(card.tab_button("jobs").property("hasBadge"))
        self.assertFalse(card.tab_button("jobs").property("hasFailed"))

        # Updating jobs refreshes count and failure highlight live.
        jobs.current = [
            JobLane("folding", "Folding", (
                JobRow(3, "failed", "esmfold", "", error="OOM"),
            ))
        ]
        btn.refresh_card_jobs()
        flush(self.app)
        self.assertEqual(card.jobs_badge_count(), 1)
        self.assertEqual(card.tab_button("jobs").text(), "Jobs (1)")
        self.assertTrue(card.tab_button("jobs").property("hasFailed"))

        # Clearing jobs removes count from Jobs tab label.
        jobs.current = []
        btn.refresh_card_jobs()
        flush(self.app)
        self.assertEqual(card.jobs_badge_count(), 0)
        self.assertEqual(card.tab_button("jobs").text(), "Jobs")

        # Switching to Visual, closing, and toggling reopens on Visual (last active tab memory).
        card.set_active_tab("visual")
        card.close()
        flush(self.app)
        self.assertFalse(btn.card_is_open())

        reopened = btn.toggle_card()
        flush(self.app)
        self.assertEqual(reopened.active_tab(), "visual")

        # Calling open_to_tab("jobs") while open switches tab without closing card.
        same = btn.open_to_tab("jobs")
        self.assertIs(same, reopened)
        self.assertTrue(btn.card_is_open())
        self.assertEqual(reopened.active_tab(), "jobs")


class ThemeFocusAndIsolationTests(ViewerSessionCardTestCase):
    def test_light_dark_high_contrast_and_theme_color_refresh(self):
        self.addCleanup(apply_studio_theme, self.app, "purple", high_contrast=False, dark=False)
        for mode in ("ssn", "umap"):
            ctrl = FakeSessionController(mode=mode)
            btn = self.make_button(ctrl, manifold=(mode != "ssn"))
            card = btn.toggle_card()
            flush(self.app)
            for color, dark, hc in (
                ("purple", False, False),
                ("purple", True, False),
                ("teal", True, True),
                ("blue", False, True),
            ):
                apply_studio_theme(self.app, color, high_contrast=hc, dark=dark)
                btn.refresh_theme()
                flush(self.app)
                self.assertIn(TOKENS["text"], card.styleSheet())
                self.assertIn(TOKENS["track"], card.styleSheet())
            card.close()
            flush(self.app)

    def test_keyboard_focus_discipline_and_canvas_isolation(self):
        ctrl = FakeSessionController(mode="ssn")
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        flush(self.app)

        # Non-text controls keep NoFocus.
        for key in card.tab_keys():
            self.assertEqual(card.tab_button(key).focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(card.close_button.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(card.commands_button.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(card.session_tab.reload_edges_button.focusPolicy(), Qt.FocusPolicy.NoFocus)
        for field in card.path_fields.values():
            self.assertEqual(field.focusPolicy(), Qt.FocusPolicy.NoFocus)
        for sw in card.findChildren(ToggleSwitch):
            self.assertEqual(sw.focusPolicy(), Qt.FocusPolicy.NoFocus)
        for sl in card.findChildren(QSlider):
            self.assertEqual(sl.focusPolicy(), Qt.FocusPolicy.NoFocus)

        # Editable inputs use ClickFocus and return focus to canvas on Enter / Esc.
        ref = card.session_tab.reference_edit
        self.assertEqual(ref.focusPolicy(), Qt.FocusPolicy.ClickFocus)
        with mock.patch.object(self.host, "setFocus") as return_focus:
            ref.setFocus()
            ref.setText("TEMP_ID")
            QTest.keyClick(ref, Qt.Key.Key_Escape)
            self.assertEqual(ref.text(), "")
            return_focus.assert_called()

        with mock.patch.object(self.host, "setFocus") as return_focus:
            ref.setFocus()
            ref.setText("REAL_ID")
            QTest.keyClick(ref, Qt.Key.Key_Return)
            self.assertEqual(ref.text(), "REAL_ID")
            return_focus.assert_called()

        # Spinbox Esc reverts uncommitted typed text and returns focus to canvas.
        occ = card.session_tab.min_occupancy_spin
        self.assertEqual(occ.focusPolicy(), Qt.FocusPolicy.ClickFocus)
        with mock.patch.object(self.host, "setFocus") as return_focus:
            occ.setFocus()
            occ.lineEdit().setText("99.99%")
            QTest.keyClick(occ, Qt.Key.Key_Escape)
            self.assertEqual(occ.value(), 10.0)
            self.assertEqual(occ.lineEdit().text(), "10.00%")
            return_focus.assert_called()

        # PathField Ctrl+C copy works when canvas has focus.
        clipboard = QGuiApplication.clipboard()
        clipboard.setText("before")
        pfield = card.path_fields["node_fasta"]
        pfield.selectAll()
        QTest.keyClick(self.host, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(clipboard.text(), pfield.text())

        # Mouse and wheel inside card never leak to canvas; shadow margin still reaches canvas.
        self.host.seen.clear()
        inside = card.card_rect().center().toPoint()
        QTest.mousePress(card, Qt.MouseButton.LeftButton, pos=inside)
        QTest.mouseRelease(card, Qt.MouseButton.LeftButton, pos=inside)
        _send_wheel(card, -120, QPointF(inside))
        self.assertEqual(self.host.seen, [])

        shadow_corner = QPoint(2, 2)
        self.assertFalse(card.card_rect().contains(QPointF(shadow_corner)))
        QTest.mousePress(card, Qt.MouseButton.LeftButton, pos=shadow_corner)
        QTest.mouseRelease(card, Qt.MouseButton.LeftButton, pos=shadow_corner)
        self.assertEqual(self.host.seen, ["press", "release"])


class ViewerWiringEndToEndTests(unittest.TestCase):
    """End-to-end MainViewer wiring: ControlsButton -> SSN/Manifold cards, JobsBadge -> Jobs tab."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        import EMAPSSN_Config as cfg

        self._saved_cfg = dict(cfg.__dict__)
        self.addCleanup(self._restore_cfg)

    def _restore_cfg(self):
        import EMAPSSN_Config as cfg

        cfg.__dict__.clear()
        cfg.__dict__.update(self._saved_cfg)
        apply_studio_theme(self.app, "purple", high_contrast=False, dark=False)

    def _make_wired_viewer(self, *, umap_mode=False, layout_method="umap"):
        from types import SimpleNamespace
        import EMAPSSN_Config as cfg
        from EMAPSSN_Viewer import MainViewer, ViewerSessionCardController

        cfg.UMAP_MODE = bool(umap_mode)
        cfg.LAYOUT_METHOD = layout_method
        cfg.ALIGNMENT_SCORE = "global"
        cfg.NORM_MODE = "alignment_length"
        cfg.TOP_EDGE_PERCENT = None
        cfg.SIMILARITY_THRESHOLD = None if umap_mode else 0.5
        cfg.UMAP_NEIGHBORS = 15
        cfg.UMAP_MIN_DIST = 0.1
        cfg.PACMAP_NEIGHBORS = 10
        cfg.FILTER_MIN_OCCUPANCY = 10.0
        cfg.INPUT_IS_EVALUE = False

        native = QWidget()
        native.setGeometry(10, 0, 1200, 800)
        native.show()
        self.addCleanup(self._cleanup_widget, native)

        viewer = MainViewer.__new__(MainViewer)
        viewer.canvas = SimpleNamespace(native=native, size=(1200, 800), update=mock.Mock())
        viewer.hud_layout = {"status_x_offset": 10.0, "status_line_spacing": 38.0}
        viewer._hud_timer = mock.Mock()
        viewer.min_threshold, viewer.max_threshold = 0.0, 1.0
        viewer.current_slider_threshold = 0.5
        viewer.update_edges = mock.Mock()
        viewer.reposition_expand_btn = mock.Mock()
        viewer._place_legend = mock.Mock()
        viewer.open_console_window = mock.Mock()
        viewer.process_command = mock.Mock()
        viewer.edges = []
        viewer.full_headers = []
        viewer._session_overview = lambda: {
            "node_count": 42,
            "visible_node_count": 42,
            "edge_count": 120,
            "shown_edge_count": 120,
            "inputs": {},
            "directories": {},
            "project_root": "",
        }
        viewer._build_slider_overlay()
        viewer._build_jobs_badge()
        flush(self.app)
        self.assertIsInstance(viewer.controls_button.session_controller, ViewerSessionCardController)
        return viewer

    def _cleanup_widget(self, widget):
        widget.hide()
        widget.deleteLater()
        flush(self.app)

    def test_main_viewer_builds_ssn_card_and_syncs_sim_state_and_theme(self):
        from types import SimpleNamespace

        viewer = self._make_wired_viewer(umap_mode=False)
        viewer.live_sim = SimpleNamespace(is_running=False)
        card = viewer.controls_button.toggle_card()
        flush(self.app)
        self.assertIsInstance(card, SSNSessionCard)
        self.assertEqual(card.tab_keys(), ("session", "physics", "visual", "jobs", "info"))

        # Live simulation state transition gates and ungates Compute Device in the open Physics tab.
        card.set_active_tab("physics")
        flush(self.app)
        self.assertTrue(card.physics_tab.device_combo.isEnabled())
        viewer.live_sim.is_running = True
        viewer._on_live_sim_state_changed(True)
        self.assertFalse(card.physics_tab.device_combo.isEnabled())
        viewer.live_sim.is_running = False
        viewer._on_live_sim_state_changed(False)
        self.assertTrue(card.physics_tab.device_combo.isEnabled())

        # Theme switch refreshes the open tabbed card cleanly.
        viewer.apply_theme(dark=True)
        flush(self.app)
        self.assertIn(TOKENS["track"], card.styleSheet())
        self.assertIn(TOKENS["text"], card.styleSheet())
        card.close()
        flush(self.app)

    def test_main_viewer_builds_manifold_card_for_umap_and_pacmap(self):
        for method, badge in (("umap", "UMAP"), ("pacmap", "PaCMAP")):
            with self.subTest(method=method):
                viewer = self._make_wired_viewer(umap_mode=True, layout_method=method)
                card = viewer.controls_button.toggle_card()
                flush(self.app)
                self.assertIsInstance(card, ManifoldSessionCard)
                self.assertEqual(card.tab_keys(), ("session", "visual", "jobs", "info"))
                self.assertIsNone(card.physics_tab)
                self.assertEqual(card.session_tab.method_badge.text(), badge)
                card.close()
                flush(self.app)

    def test_clicking_jobs_badge_opens_directly_to_jobs_tab(self):
        viewer = self._make_wired_viewer(umap_mode=False)
        viewer.jobs_badge.show_jobs(["#1 running: fold"])
        viewer.jobs_badge.place(1180, 60)
        flush(self.app)
        self.assertFalse(viewer.controls_button.card_is_open())

        # Clicking the Jobs badge from closed opens the Session Card straight on the Jobs tab.
        QTest.mouseClick(viewer.jobs_badge, Qt.MouseButton.LeftButton)
        flush(self.app)
        self.assertTrue(viewer.controls_button.card_is_open())
        card = viewer.controls_button.card
        self.assertIsInstance(card, SSNSessionCard)
        self.assertEqual(card.active_tab(), "jobs")

        # Switching to Visual and clicking Jobs badge again jumps straight back to Jobs without closing.
        card.set_active_tab("visual")
        flush(self.app)
        self.assertEqual(card.active_tab(), "visual")
        QTest.mouseClick(viewer.jobs_badge, Qt.MouseButton.LeftButton)
        flush(self.app)
        self.assertTrue(viewer.controls_button.card_is_open())
        self.assertIs(viewer.controls_button.card, card)
        self.assertEqual(card.active_tab(), "jobs")
        card.close()
        flush(self.app)


if __name__ == "__main__":
    unittest.main()
