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

from PySide6.QtCore import QPoint, QPointF, QRect, Qt, QTranslator  # noqa: E402
from PySide6.QtGui import QFont, QGuiApplication, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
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
    CACHE_LOADED_PROFILE,
    EDGE_FILTER_MODE_SCORE,
    EDGE_FILTER_MODE_TOP_PERCENT,
    ManifoldSessionCard,
    PhysicsTab,
    SSNSessionCard,
    ViewerSessionCardBase,
    _SettingsHistory,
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


ZH_CATALOG_QM = SRC / "resources" / "languages" / "zh_CN" / "emapssn_zh_CN.qm"


def _use_zh_translator(case, app):
    """Install the compiled zh_CN QTranslator without mutating QFontDatabase across test modules."""
    translator = QTranslator()
    case.assertTrue(translator.load(str(ZH_CATALOG_QM)), f"Missing compiled catalog: {ZH_CATALOG_QM}")
    case.assertTrue(app.installTranslator(translator))
    case.addCleanup(app.removeTranslator, translator)
    return translator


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
        self.save_physics_result = (True, "Saved to (custom)")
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

    def save_physics_settings_to_config(self):
        self.calls.append(("save_physics_settings_to_config",))
        ok, msg = self.save_physics_result
        if ok:
            self.physics_profiles["(custom)"] = {
                k: v for k, v in self.physics_settings.items() if not k.startswith("_")
            }
            self.physics_settings["_active_profile"] = "(custom)"
        return ok, msg

    save_physics_to_custom = save_physics_settings_to_config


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

    def test_controls_card_always_delegates_to_session_card(self):
        default_card = ControlsCard("x", shipped_actions(), parent=self.host, session=lambda: self.info)
        self.addCleanup(default_card.close)
        self.assertIsInstance(default_card, SSNSessionCard)

        tabbed = ControlsCard(
            "x",
            shipped_actions(),
            parent=self.host,
            session=lambda: self.info,
            session_controller=FakeSessionController(mode="ssn"),
        )
        self.addCleanup(tabbed.close)
        self.assertIsInstance(tabbed, SSNSessionCard)

        manifold = ControlsCard(
            "x",
            shipped_actions(manifold=True),
            parent=self.host,
            session=lambda: self.info,
            session_controller=FakeSessionController(mode="umap"),
        )
        self.addCleanup(manifold.close)
        self.assertIsInstance(manifold, ManifoldSessionCard)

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

        # No redundant top separator directly beneath the card tab bar; Info tab has its own heading separator.
        outer_widgets = [
            card.layout().itemAt(i).widget()
            for i in range(card.layout().count())
            if card.layout().itemAt(i).widget() is not None
        ]
        self.assertNotIn("controlsSeparator", [w.objectName() for w in outer_widgets])
        info_seps = [w for w in card.info_tab.findChildren(QFrame) if w.objectName() == "controlsSeparator"]
        self.assertEqual(len(info_seps), 1)

        # Verify opening command list, bottom-left placement, unclipped descriptions, and disabled state in Info tab.
        card.set_active_tab("info")
        flush(self.app)
        self.assertEqual(len(card.descriptions), 14)

        heading_bottom = card.info_tab.heading.mapTo(card.info_tab, QPoint(0, card.info_tab.heading.height())).y()
        sep_top = info_seps[0].mapTo(card.info_tab, QPoint(0, 0)).y()
        sep_bottom = sep_top + info_seps[0].height()
        first_desc_top = card.descriptions[0].mapTo(card.info_tab, QPoint(0, 0)).y()
        self.assertGreaterEqual(sep_top, heading_bottom)
        self.assertLessEqual(sep_bottom, first_desc_top)

        # List of commands sits in the bottom-left corner below the controls grid.
        cmd_pos = card.commands_button.mapTo(card.info_tab, QPoint(0, 0))
        last_desc = card.descriptions[-1]
        last_desc_bottom = last_desc.mapTo(card.info_tab, QPoint(0, last_desc.height())).y()
        self.assertLessEqual(cmd_pos.x(), 4)
        self.assertGreaterEqual(cmd_pos.y(), last_desc_bottom)

        # Every description stretches across the right column and never clips vertically.
        desc_widths = set()
        for desc in card.descriptions:
            desc_widths.add(desc.width())
            self.assertGreaterEqual(
                desc.height(),
                desc.heightForWidth(desc.width()),
                f"Info description clipped vertically: {desc.text()!r}",
            )
            self.assertGreaterEqual(desc.height(), desc.fontMetrics().height())
        self.assertEqual(len(desc_widths), 1, f"Info descriptions did not share full right column width: {desc_widths}")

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

    def test_unified_top_header_row_separators_and_heading_typography(self):
        ctrl = FakeSessionController(mode="ssn")
        btn = self.make_button(ctrl, jobs=FakeJobsSource([]))
        card = btn.toggle_card()
        flush(self.app)

        first_sep_ys = {}
        for tab_key in card.tab_keys():
            card.set_active_tab(tab_key)
            flush(self.app)
            pane = card._tab_panes[tab_key]
            seps = sorted(
                w.mapTo(pane, QPoint(0, 0)).y()
                for w in pane.findChildren(QFrame)
                if w.objectName() == "controlsSeparator"
            )
            self.assertGreaterEqual(len(seps), 1, f"Tab {tab_key!r} is missing its top-row separator")
            first_sep_ys[tab_key] = seps[0]
            if tab_key in ("session", "physics", "jobs"):
                self.assertEqual(
                    card._tab_scrolls[tab_key].verticalScrollBar().maximum(),
                    0,
                    f"Tab {tab_key!r} should fit without a vertical scrollbar",
                )
            elif tab_key == "info":
                # Under bundled UI fonts all 14 control descriptions stay single-line and Info fits without scrolling;
                # under Qt's wide fallback offscreen bitmap font, wrapped descriptions scroll cleanly instead of clipping.
                if all(d.height() <= d.fontMetrics().height() * 1.5 for d in card.descriptions):
                    self.assertEqual(
                        card._tab_scrolls[tab_key].verticalScrollBar().maximum(),
                        0,
                        "Single-line Info tab should fit without a vertical scrollbar",
                    )

        # Every tab's first solid separator aligns at the exact same vertical rhythm.
        self.assertEqual(
            len(set(first_sep_ys.values())),
            1,
            f"First horizontal separator y differed across tabs: {first_sep_ys}",
        )

        # Jobs and Info headings match Session tab's normal text font (family, size, regular weight).
        session_font = card.session_tab.nodes_label.fontInfo()
        for label in (card.jobs_tab.heading, card.info_tab.heading):
            heading_font = label.fontInfo()
            self.assertEqual(heading_font.family(), session_font.family())
            self.assertEqual(heading_font.pointSize(), session_font.pointSize())
            self.assertEqual(heading_font.weight(), QFont.Weight.Normal)
            self.assertEqual(label.font().weight(), QFont.Weight.Normal)

        # Jobs separator sits cleanly between "Background jobs" and "No background jobs.".
        card.set_active_tab("jobs")
        flush(self.app)
        jobs_heading_bottom = card.jobs_tab.heading.mapTo(
            card.jobs_tab, QPoint(0, card.jobs_tab.heading.height())
        ).y()
        jobs_sep_top = card.jobs_tab.heading_separator.mapTo(card.jobs_tab, QPoint(0, 0)).y()
        jobs_sep_bottom = jobs_sep_top + card.jobs_tab.heading_separator.height()
        jobs_empty_top = card.jobs_tab.jobs_section.empty.mapTo(card.jobs_tab, QPoint(0, 0)).y()
        self.assertGreaterEqual(jobs_sep_top, jobs_heading_bottom)
        self.assertLessEqual(jobs_sep_bottom, jobs_empty_top)

        # JobsTab without a jobs source also renders the matching heading + separator.
        no_jobs_card = create_session_card(
            "Session and controls",
            shipped_actions(),
            parent=self.host,
            session=lambda: self.info,
            jobs=None,
            session_controller=ctrl,
        )
        self.addCleanup(no_jobs_card.close)
        no_jobs_card.set_active_tab("jobs")
        no_jobs_card.open()
        flush(self.app)
        self.assertEqual(no_jobs_card.jobs_tab.heading.text(), "Background jobs")
        self.assertEqual(no_jobs_card.jobs_tab.heading.font().weight(), QFont.Weight.Normal)
        self.assertIsNotNone(no_jobs_card.jobs_tab.heading_separator)
        self.assertEqual(no_jobs_card.jobs_tab.heading_separator.objectName(), "controlsSeparator")

    def test_consistent_height_across_all_tabs_ssn_empty_and_populated_jobs(self):
        ctrl = FakeSessionController(mode="ssn")
        jobs = FakeJobsSource([])
        btn = self.make_button(ctrl, jobs=jobs)

        # Opening directly to empty Jobs must already use the consistent height across all 5 tabs.
        card = btn.open_to_tab("jobs")
        flush(self.app)
        empty_heights = {}
        for tab_key in card.tab_keys():
            card.set_active_tab(tab_key)
            flush(self.app)
            empty_heights[tab_key] = card.height()
        self.assertEqual(
            len(set(empty_heights.values())),
            1,
            f"SSN card height differed across tabs with empty Jobs: {empty_heights}",
        )
        baseline_height = empty_heights["session"]

        # Empty Jobs content stays top-aligned without vertical stretching.
        card.set_active_tab("jobs")
        flush(self.app)
        self.assertEqual(card.jobs_tab.jobs_section.y(), 0)
        self.assertLess(
            card.jobs_tab.jobs_section.height(),
            card._tab_scrolls["jobs"].viewport().height() // 2,
        )

        # Populating Jobs (few and many rows) keeps the exact same card height across all 5 tabs.
        for count in (2, 15):
            jobs.current = [
                JobLane(
                    "files",
                    "Files",
                    tuple(JobRow(i, "queued", f"print -> map_{i}.png", f"/out/{i}", i) for i in range(1, count + 1)),
                )
            ]
            btn.refresh_card_jobs()
            flush(self.app)
            pop_heights = {}
            pop_widths = set()
            for tab_key in card.tab_keys():
                card.set_active_tab(tab_key)
                flush(self.app)
                pop_heights[tab_key] = card.height()
                pop_widths.add(card.width())
            self.assertEqual(
                set(pop_heights.values()),
                {baseline_height},
                f"SSN card height changed with {count} jobs: {pop_heights} vs baseline {baseline_height}",
            )
            self.assertEqual(len(pop_widths), 1, f"Card width jumped across tabs with {count} jobs: {pop_widths}")

        # Many jobs scroll smoothly inside the Jobs tab scroll area without growing the card.
        card.set_active_tab("jobs")
        flush(self.app)
        self.assertGreater(card._tab_scrolls["jobs"].verticalScrollBar().maximum(), 0)

        # Clearing Jobs back to empty keeps the same height.
        jobs.current = []
        btn.refresh_card_jobs()
        flush(self.app)
        for tab_key in card.tab_keys():
            card.set_active_tab(tab_key)
            flush(self.app)
            self.assertEqual(card.height(), baseline_height)

    def test_consistent_height_across_all_tabs_manifold_modes(self):
        for mode in ("umap", "pacmap"):
            with self.subTest(mode=mode):
                ctrl = FakeSessionController(mode=mode)
                jobs = FakeJobsSource([])
                btn = self.make_button(ctrl, manifold=True, jobs=jobs)
                card = btn.toggle_card()
                flush(self.app)
                self.assertEqual(len(card.tab_keys()), 4)
                heights = {}
                widths = set()
                for tab_key in card.tab_keys():
                    card.set_active_tab(tab_key)
                    flush(self.app)
                    heights[tab_key] = card.height()
                    widths.add(card.width())
                self.assertEqual(
                    len(set(heights.values())),
                    1,
                    f"{mode} card height differed across tabs (empty Jobs): {heights}",
                )
                self.assertEqual(len(widths), 1, f"{mode} card width differed across tabs: {widths}")

                # Also verify with populated Jobs.
                jobs.current = [
                    JobLane("files", "Files", (JobRow(1, "running", "print -> m.png", "/out/1", 1, 100.0),))
                ]
                btn.refresh_card_jobs()
                flush(self.app)
                for tab_key in card.tab_keys():
                    card.set_active_tab(tab_key)
                    flush(self.app)
                    self.assertEqual(card.height(), heights["session"])
                card.close()
                flush(self.app)

    def test_consistent_height_clamps_cleanly_on_short_canvas(self):
        for mode in ("ssn", "umap"):
            with self.subTest(mode=mode):
                self.host.setGeometry(10, 0, 1020, 380)
                flush(self.app)
                ctrl = FakeSessionController(mode=mode)
                btn = self.make_button(ctrl, manifold=(mode != "ssn"), jobs=FakeJobsSource([]))
                btn.move(20, 330)
                flush(self.app)

                card = btn.toggle_card()
                flush(self.app)
                full_natural_h = card.natural_size().height()
                self.assertLess(card.height(), full_natural_h)
                self.assertGreaterEqual(card.height(), card.MIN_HEIGHT + 2 * card.SHADOW)

                short_heights = {}
                for tab_key in card.tab_keys():
                    card.set_active_tab(tab_key)
                    flush(self.app)
                    short_heights[tab_key] = card.height()
                self.assertEqual(
                    len(set(short_heights.values())),
                    1,
                    f"Short-canvas {mode} card height differed across tabs: {short_heights}",
                )
                # Clamped content tabs scroll smoothly inside their tab scroll area.
                card.set_active_tab("session")
                flush(self.app)
                self.assertGreater(card._tab_scrolls["session"].verticalScrollBar().maximum(), 0)
                card.set_active_tab("visual")
                flush(self.app)
                self.assertGreater(card._tab_scrolls["visual"].verticalScrollBar().maximum(), 0)

                # Resizing back to a tall canvas restores full consistent height across all tabs.
                self.host.setGeometry(10, 0, 1020, 820)
                btn.move(20, 770)
                btn.place_card()
                flush(self.app)
                tall_heights = set()
                for tab_key in card.tab_keys():
                    card.set_active_tab(tab_key)
                    flush(self.app)
                    tall_heights.add(card.height())
                self.assertEqual(tall_heights, {full_natural_h})
                card.close()
                flush(self.app)

    def test_session_card_comfortable_width_and_narrowing_beside_legend(self):
        for mode in ("ssn", "umap"):
            with self.subTest(mode=mode):
                ctrl = FakeSessionController(mode=mode)
                current_area = [QRect(8, 96, 1100, 720)]
                card = create_session_card(
                    "Session and controls",
                    shipped_actions(manifold=(mode != "ssn")),
                    parent=self.host,
                    session=lambda: self.info,
                    area=lambda: current_area[0],
                    jobs=FakeJobsSource([]),
                    session_controller=ctrl,
                )
                self.addCleanup(card.close)
                card.open()
                flush(self.app)

                # On a roomy canvas, the card adopts its comfortable natural width (>= 480 px).
                full_visible_w = round(card.card_rect().width())
                self.assertGreaterEqual(full_visible_w, 480)
                self.assertGreaterEqual(full_visible_w, ViewerSessionCardBase.CARD_WIDTH)

                # When constrained beside an open Legend (e.g. 480 px) or on a narrow canvas (440 px),
                # the card narrows cleanly without exceeding the allocated area or jumping across tabs.
                for tight_w in (480, 440):
                    current_area[0] = QRect(8, 96, tight_w, 720)
                    card.place()
                    flush(self.app)
                    narrow_widths = set()
                    for tab_key in card.tab_keys():
                        card.set_active_tab(tab_key)
                        flush(self.app)
                        narrow_widths.add(round(card.card_rect().width()))
                    self.assertEqual(narrow_widths, {tight_w})

                # Returning to a roomy area restores the comfortable natural width.
                current_area[0] = QRect(8, 96, 1100, 720)
                card.place()
                flush(self.app)
                self.assertEqual(round(card.card_rect().width()), full_visible_w)
                card.close()
                flush(self.app)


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
        self.assertEqual(
            [tab.score_mode_combo.itemText(i) for i in range(tab.score_mode_combo.count())],
            ["Global (Needleman-Wunsch)", "Local (Smith-Waterman)"],
        )
        self.assertEqual(
            [tab.score_mode_combo.itemData(i) for i in range(tab.score_mode_combo.count())],
            ["global", "local"],
        )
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

    def test_alignment_ref_id_label_and_left_column_alignment(self):
        for mode in ("ssn", "umap"):
            with self.subTest(mode=mode):
                ctrl = FakeSessionController(mode=mode, has_alignment=True)
                btn = self.make_button(ctrl, manifold=(mode != "ssn"))
                card = btn.toggle_card()
                flush(self.app)
                tab = card.session_tab

                self.assertEqual(tab.reference_label.text(), "Alignment Ref ID:")
                self.assertEqual(tab.reference_label.width(), tab.offset_label.width())
                ref_left = tab.reference_edit.mapTo(tab, QPoint(0, 0)).x()
                offset_left = tab.offset_spin.mapTo(tab, QPoint(0, 0)).x()
                self.assertEqual(
                    ref_left,
                    offset_left,
                    f"reference_edit x={ref_left} did not match offset_spin x={offset_left}",
                )
                self.assertGreaterEqual(
                    tab.min_occupancy_label.width(),
                    tab.min_occupancy_label.sizeHint().width(),
                )
                self.assertGreaterEqual(
                    tab.min_occupancy_spin.width(),
                    tab.min_occupancy_spin.minimumWidth(),
                )
                card.close()
                flush(self.app)

    def test_session_top_row_badge_flush_left_and_nodes_aligned_to_path_fields(self):
        for mode, expected_badge in (("ssn", "SSN"), ("umap", "UMAP"), ("pacmap", "PaCMAP")):
            with self.subTest(mode=mode):
                ctrl = FakeSessionController(mode=mode)
                btn = self.make_button(ctrl, manifold=(mode != "ssn"))
                card = btn.toggle_card()
                flush(self.app)
                tab = card.session_tab

                self.assertEqual(tab.method_badge.text(), expected_badge)
                badge_pos = tab.method_badge.mapTo(tab, QPoint(0, 0))
                seq_label_pos = tab.file_labels["node_fasta"].mapTo(tab, QPoint(0, 0))
                nodes_pos = tab.nodes_label.mapTo(tab, QPoint(0, 0))
                seq_field_pos = tab.path_fields["node_fasta"].mapTo(tab, QPoint(0, 0))

                self.assertEqual(
                    badge_pos.x(),
                    seq_label_pos.x(),
                    f"Method badge x={badge_pos.x()} did not align flush-left with Sequence Set label x={seq_label_pos.x()}",
                )
                self.assertEqual(
                    nodes_pos.x(),
                    seq_field_pos.x(),
                    f"Nodes: label x={nodes_pos.x()} did not align with Sequence Set PathField x={seq_field_pos.x()}",
                )

                # Solid separator sits cleanly between top counts row and Sequence Set row.
                sep_top = tab.counts_separator.mapTo(tab, QPoint(0, 0)).y()
                sep_bottom = sep_top + tab.counts_separator.height()
                self.assertGreaterEqual(sep_top, badge_pos.y() + tab.method_badge.height())
                self.assertGreaterEqual(sep_top, nodes_pos.y() + tab.nodes_label.height())
                self.assertLessEqual(sep_bottom, seq_field_pos.y())

                # Edges value fits cleanly within the tab width without clipping.
                edges_val = tab.count_labels["edges"]
                edges_right = edges_val.mapTo(tab, QPoint(edges_val.width(), 0)).x()
                self.assertLessEqual(edges_right, tab.width())
                self.assertEqual(card._tab_scrolls["session"].verticalScrollBar().maximum(), 0)

                card.close()
                flush(self.app)

    def test_session_action_footer_pinned_to_bottom_and_clear_when_clamped(self):
        for mode in ("ssn", "umap", "pacmap"):
            with self.subTest(mode=mode):
                self.host.setGeometry(10, 0, 1020, 820)
                flush(self.app)
                ctrl = FakeSessionController(mode=mode)
                btn = self.make_button(ctrl, manifold=(mode != "ssn"))
                card = btn.toggle_card()
                flush(self.app)
                tab = card.session_tab
                action_btn = tab.reload_edges_button if mode == "ssn" else tab.recompute_button
                last_input = (
                    tab._edge_spin_stack
                    if mode == "ssn"
                    else (tab.umap_neighbors_spin if mode == "umap" else tab.pacmap_neighbors_spin)
                )

                # Roomy canvas: SessionTab has extra vertical space, zero scroll, and pins action_btn flush bottom-left.
                self.assertEqual(card._tab_scrolls["session"].verticalScrollBar().maximum(), 0)
                self.assertGreater(tab.height(), tab.sizeHint().height())

                btn_pos = action_btn.mapTo(tab, QPoint(0, 0))
                btn_bottom = btn_pos.y() + action_btn.height()
                last_bottom = last_input.mapTo(tab, QPoint(0, last_input.height())).y()
                status_pos = tab.status_label.mapTo(tab, QPoint(0, 0))

                self.assertEqual(btn_pos.x(), 0)
                self.assertEqual(btn_bottom, tab.height())
                self.assertGreater(btn_pos.y() - last_bottom, tab.layout().spacing())
                self.assertGreater(status_pos.x(), btn_pos.x() + action_btn.width())

                # Matches InfoTab's bottom-pinned footer rhythm (commands_button flush at bottom of InfoTab).
                card.set_active_tab("info")
                flush(self.app)
                info_btn_bottom = card.info_tab.commands_button.mapTo(
                    card.info_tab, QPoint(0, card.info_tab.commands_button.height())
                ).y()
                self.assertEqual(
                    tab.height() - btn_bottom,
                    card.info_tab.height() - info_btn_bottom,
                )

                # Short/clamped canvas: scroll area activates, zero overlap between last input and action button.
                card.set_active_tab("session")
                self.host.setGeometry(10, 0, 1020, 380)
                btn.move(20, 330)
                btn.place_card()
                flush(self.app)

                self.assertGreater(card._tab_scrolls["session"].verticalScrollBar().maximum(), 0)
                clamped_btn_top = action_btn.mapTo(tab, QPoint(0, 0)).y()
                clamped_btn_bottom = clamped_btn_top + action_btn.height()
                clamped_last_bottom = last_input.mapTo(tab, QPoint(0, last_input.height())).y()
                self.assertGreaterEqual(clamped_btn_top - clamped_last_bottom, tab.layout().spacing())
                self.assertEqual(clamped_btn_bottom, tab.height())

                # Restore tall canvas for subsequent subtests.
                self.host.setGeometry(10, 0, 1020, 820)
                card.close()
                flush(self.app)

    def test_session_unified_left_column_alignment_spacing_and_short_labels(self):
        for mode in ("ssn", "umap", "pacmap"):
            with self.subTest(mode=mode):
                ctrl = FakeSessionController(mode=mode, has_alignment=True, similarity_threshold=0.5)
                btn = self.make_button(ctrl, manifold=(mode != "ssn"))
                card = btn.toggle_card()
                flush(self.app)
                tab = card.session_tab

                # Shortened Section 3 labels.
                self.assertEqual(tab.score_mode_label.text(), "Score Mode:")
                self.assertEqual(tab.norm_mode_label.text(), "Norm Mode:")
                if mode == "ssn":
                    self.assertEqual(tab.edge_filter_label.text(), "Score Cutoff:")

                # All 3 grids share generous 14 px horizontal spacing.
                self.assertEqual(tab.LABEL_FIELD_GAP, 14)
                for grid in (tab._files_grid, tab._alignment_grid, tab._scoring_grid):
                    self.assertEqual(grid.horizontalSpacing(), 14)

                def _all_input_xs():
                    xs = {
                        "nodes": tab.nodes_label.mapTo(tab, QPoint(0, 0)).x(),
                        "reference_edit": tab.reference_edit.mapTo(tab, QPoint(0, 0)).x(),
                        "offset_spin": tab.offset_spin.mapTo(tab, QPoint(0, 0)).x(),
                        "score_mode": tab.score_mode_combo.mapTo(tab, QPoint(0, 0)).x(),
                        "norm_mode": tab.norm_mode_combo.mapTo(tab, QPoint(0, 0)).x(),
                    }
                    for key, field in tab.path_fields.items():
                        xs[f"path_{key}"] = field.mapTo(tab, QPoint(0, 0)).x()
                    if mode == "ssn":
                        xs["edge_cutoff"] = tab._edge_spin_stack.mapTo(tab, QPoint(0, 0)).x()
                    elif mode == "umap":
                        xs["umap_neighbors"] = tab.umap_neighbors_spin.mapTo(tab, QPoint(0, 0)).x()
                    else:
                        xs["pacmap_neighbors"] = tab.pacmap_neighbors_spin.mapTo(tab, QPoint(0, 0)).x()
                    return xs

                xs_initial = _all_input_xs()
                self.assertEqual(
                    len(set(xs_initial.values())),
                    1,
                    f"Input start x differed across {mode} SessionTab sections: {xs_initial}",
                )
                shared_x = next(iter(xs_initial.values()))
                self.assertEqual(shared_x - tab._unified_label_width, 14)

                # Toggling Use Top % <-> Use Score in SSN mode never shifts the shared input x by even 1 px.
                if mode == "ssn":
                    QTest.mouseClick(tab.switch_edge_filter_button, Qt.MouseButton.LeftButton)
                    flush(self.app)
                    self.assertEqual(tab.edge_filter_label.text(), "Top Edge %:")
                    xs_top = _all_input_xs()
                    self.assertEqual(set(xs_top.values()), {shared_x})

                    QTest.mouseClick(tab.switch_edge_filter_button, Qt.MouseButton.LeftButton)
                    flush(self.app)
                    self.assertEqual(tab.edge_filter_label.text(), "Score Cutoff:")
                    xs_back = _all_input_xs()
                    self.assertEqual(set(xs_back.values()), {shared_x})

                card.close()
                flush(self.app)

    def test_session_unified_alignment_across_languages_and_long_labels(self):
        # 1. Real Chinese (zh_CN) translation: all 3 sections + Row 0 Nodes: share exact input x with zero clipping.
        translator = _use_zh_translator(self, self.app)
        ctrl_zh = FakeSessionController(mode="ssn", has_alignment=True, top_edge_percent=1.0, similarity_threshold=None)
        btn_zh = self.make_button(ctrl_zh)
        card_zh = btn_zh.toggle_card()
        flush(self.app)
        tab_zh = card_zh.session_tab

        zh_xs = {
            "nodes": tab_zh.nodes_label.mapTo(tab_zh, QPoint(0, 0)).x(),
            "node_fasta": tab_zh.path_fields["node_fasta"].mapTo(tab_zh, QPoint(0, 0)).x(),
            "msa": tab_zh.path_fields["msa"].mapTo(tab_zh, QPoint(0, 0)).x(),
            "ref": tab_zh.reference_edit.mapTo(tab_zh, QPoint(0, 0)).x(),
            "offset": tab_zh.offset_spin.mapTo(tab_zh, QPoint(0, 0)).x(),
            "score_mode": tab_zh.score_mode_combo.mapTo(tab_zh, QPoint(0, 0)).x(),
            "norm_mode": tab_zh.norm_mode_combo.mapTo(tab_zh, QPoint(0, 0)).x(),
            "edge_cutoff": tab_zh._edge_spin_stack.mapTo(tab_zh, QPoint(0, 0)).x(),
        }
        self.assertEqual(len(set(zh_xs.values())), 1, f"zh_CN SessionTab input x mismatch: {zh_xs}")
        zh_x = next(iter(zh_xs.values()))
        self.assertEqual(zh_x - tab_zh._unified_label_width, 14)

        for lbl in (
            *tab_zh.file_labels.values(),
            tab_zh.reference_label,
            tab_zh.offset_label,
            tab_zh.score_mode_label,
            tab_zh.norm_mode_label,
            tab_zh.edge_filter_label,
            tab_zh.min_occupancy_label,
        ):
            self.assertGreaterEqual(lbl.width(), lbl.sizeHint().width(), f"Clipped zh_CN label: {lbl.text()!r}")
        self.assertGreaterEqual(tab_zh.min_occupancy_spin.width(), tab_zh.min_occupancy_spin.minimumWidth())
        switch_right = tab_zh.switch_edge_filter_button.mapTo(
            tab_zh, QPoint(tab_zh.switch_edge_filter_button.width(), 0)
        ).x()
        self.assertLessEqual(switch_right, tab_zh.width())

        # 2. Synthetic longer Section 3 translation: unified column widens dynamically across ALL 3 sections.
        tab_zh.score_mode_label.setText("比对打分归一化计算模式：")
        tab_zh._sync_label_column_width()
        flush(self.app)
        long_xs = {
            "nodes": tab_zh.nodes_label.mapTo(tab_zh, QPoint(0, 0)).x(),
            "node_fasta": tab_zh.path_fields["node_fasta"].mapTo(tab_zh, QPoint(0, 0)).x(),
            "ref": tab_zh.reference_edit.mapTo(tab_zh, QPoint(0, 0)).x(),
            "offset": tab_zh.offset_spin.mapTo(tab_zh, QPoint(0, 0)).x(),
            "score_mode": tab_zh.score_mode_combo.mapTo(tab_zh, QPoint(0, 0)).x(),
            "norm_mode": tab_zh.norm_mode_combo.mapTo(tab_zh, QPoint(0, 0)).x(),
            "edge_cutoff": tab_zh._edge_spin_stack.mapTo(tab_zh, QPoint(0, 0)).x(),
        }
        self.assertEqual(len(set(long_xs.values())), 1, f"Long-label SessionTab input x mismatch: {long_xs}")
        self.assertGreater(next(iter(long_xs.values())), zh_x)
        self.assertGreaterEqual(tab_zh.score_mode_label.width(), tab_zh.score_mode_label.sizeHint().width())

        card_zh.close()
        self.app.removeTranslator(translator)
        flush(self.app)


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

        # RMSD window & packing controls report changes.
        ptab.rmsd_window_row.spinbox.setValue(200)
        self.assertIn(("apply_physics_settings", {"RMSD_WINDOW": 200}), ctrl.calls)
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

    def test_initial_layout_only_controls_removed_and_live_repack_controls_kept(self):
        ctrl = FakeSessionController(mode="ssn")
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        card.set_active_tab("physics")
        flush(self.app)
        ptab = card.physics_tab

        # Initial-layout-only controls must NOT be present in the live Physics tab.
        for omitted_key in (
            "MAX_STEPS",
            "RMSD_THRESHOLD",
            "PERCENTAGE_DROP_THRESHOLD",
            "ENABLE_PROGRESSIVE_SIMULATION",
        ):
            self.assertNotIn(omitted_key, ptab.controls)
        for omitted_attr in (
            "max_steps_spin",
            "rmsd_threshold_spin",
            "pct_drop_spin",
            "progressive_switch",
        ):
            self.assertFalse(hasattr(ptab, omitted_attr), f"Unexpected attribute {omitted_attr} on PhysicsTab")

        # All live simulation & repack controls remain present.
        self.assertIsNotNone(ptab.profile_combo)
        expected_keys = {
            "LAYOUT_DEVICE_SELECTION",
            "SPRING_K",
            "COULOMB_K",
            "COULOMB_CUTOFF",
            "DAMPING",
            "AUTO_DT",
            "DT",
            "RMSD_WINDOW",
            "PACKING_GEOMETRY",
            "PACKING_GRID_SIZE",
        }
        self.assertEqual(set(ptab.controls.keys()), expected_keys)
        # Trimmed Physics tab fits comfortably without scrolling at default window height.
        self.assertEqual(card._tab_scrolls["physics"].verticalScrollBar().maximum(), 0)

        # Icon-only Save button beside Saved Config persists to Config's (custom) profile.
        self.assertEqual(ptab.save_button.text(), "")
        self.assertFalse(ptab.save_button.icon().isNull())
        self.assertEqual(ptab.save_button.width(), ControlsCard.PICK_WIDTH)
        self.assertIn("(custom)", ptab.save_button.toolTip())
        self.assertEqual(ptab.save_button.focusPolicy(), Qt.FocusPolicy.NoFocus)

        QTest.mouseClick(ptab.save_button, Qt.MouseButton.LeftButton)
        self.assertIn(("save_physics_settings_to_config",), ctrl.calls)
        self.assertTrue(ptab.save_feedback_label.isVisible())
        self.assertEqual(ptab.save_feedback_label.text(), "Saved to (custom)")
        self.assertEqual(ptab.save_feedback_label.property("status"), "success")
        self.assertEqual(ptab.profile_combo.currentText(), "(custom)")

    def test_physics_auto_compute_device_displays_resolved_device_for_cpu_and_gpu(self):
        from types import SimpleNamespace
        from utilities.Hardware_Acceleration import DeviceCandidate

        cpu_candidate = DeviceCandidate(spec="cpu", label="CPU", device="cpu", backend="cpu")
        gpu_candidate = DeviceCandidate(
            spec="cuda:0",
            label="NVIDIA GeForce RTX 4090",
            device="cuda:0",
            backend="cuda",
            index=0,
        )

        # 1. CPU-resolved case via Viewer_Live_Sim._select_live_device: never displays "Auto Benchmark".
        with mock.patch("desktop.Viewer_Live_Sim._select_live_device", return_value=cpu_candidate) as select_mock:
            ctrl = FakeSessionController(mode="ssn")
            btn = self.make_button(ctrl)
            card = btn.toggle_card()
            card.set_active_tab("physics")
            flush(self.app)
            ptab = card.physics_tab

            self.assertEqual(ptab.device_combo.currentData(), "auto")
            self.assertEqual(ptab.device_combo.currentText(), "Auto (CPU)")
            self.assertNotIn("Benchmark", ptab.device_combo.currentText())
            self.assertGreaterEqual(select_mock.call_count, 1)
            card.close()
            flush(self.app)

        # 2. GPU-resolved case via controller._viewer + live_sim cached spec & node/edge counts.
        fake_viewer = SimpleNamespace(
            pos=[[0.0, 0.0]] * 1200,
            effective_edges=[(0, 1)] * 5000,
            live_sim=SimpleNamespace(_cached_device_spec="cuda:0", _worker=None),
        )
        with mock.patch("desktop.Viewer_Live_Sim._select_live_device", return_value=gpu_candidate) as select_mock:
            ctrl = FakeSessionController(mode="ssn")
            ctrl._viewer = fake_viewer
            btn = self.make_button(ctrl)
            card = btn.toggle_card()
            card.set_active_tab("physics")
            flush(self.app)
            ptab = card.physics_tab

            self.assertEqual(ptab.device_combo.currentData(), "auto")
            self.assertEqual(ptab.device_combo.currentText(), "Auto (NVIDIA GeForce RTX 4090 [cuda:0])")
            self.assertNotIn("Benchmark", ptab.device_combo.currentText())
            last_call = select_mock.call_args
            self.assertEqual(last_call.args[:3], ("auto", 1200, 5000))
            self.assertEqual(last_call.kwargs.get("cached_spec"), "cuda:0")

            # Live refresh updates the "auto" item label when cached/resolved device changes.
            select_mock.return_value = cpu_candidate
            fake_viewer.live_sim._cached_device_spec = "cpu"
            ptab.sync_from_controller(force=False)
            self.assertEqual(ptab.device_combo.currentData(), "auto")
            self.assertEqual(ptab.device_combo.currentText(), "Auto (CPU)")

            # Controller resolved_auto_device_label() and settings["resolved_auto_device"] take precedence.
            ctrl.resolved_auto_device_label = lambda: "NVIDIA RTX 5000 Ada"
            ptab.sync_from_controller(force=False)
            self.assertEqual(ptab.device_combo.currentText(), "Auto (NVIDIA RTX 5000 Ada)")
            self.assertEqual(ptab.device_combo.currentData(), "auto")

            ctrl.physics_settings["resolved_auto_device"] = "NVIDIA GeForce RTX 4090"
            ptab.set_sim_running(False)
            self.assertEqual(ptab.device_combo.currentText(), "Auto (NVIDIA GeForce RTX 4090)")
            self.assertEqual(ptab.device_combo.currentData(), "auto")
            card.close()
            flush(self.app)

    def test_resolve_auto_device_label_cold_start_does_not_probe_gpu_kernels(self):
        from types import SimpleNamespace
        import Layout_Engine_SSN as ssn_engine
        from desktop.Viewer_Session_Card import _resolve_auto_device_label
        from utilities import Hardware_Acceleration as hw
        from utilities import Layout_GPU_Kernels as gpu_kernels

        cpu_candidate = hw.DeviceCandidate(spec="cpu", label="CPU", device="cpu", backend="cpu")
        gpu_candidate = hw.DeviceCandidate(
            spec="cuda:0",
            label="NVIDIA GeForce RTX 4090 (CUDA)",
            device="cuda:0",
            backend="cuda",
            index=0,
        )
        cold_large_viewer = SimpleNamespace(
            pos=[[0.0, 0.0]] * 1200,
            effective_edges=[(0, 1)] * 5000,
            live_sim=None,
        )
        ctrl = FakeSessionController(mode="ssn")
        ctrl._viewer = cold_large_viewer

        with mock.patch.object(ssn_engine, "HAS_TORCH", True), \
                mock.patch.object(hw, "get_available_devices", return_value=[cpu_candidate, gpu_candidate]), \
                mock.patch.dict(gpu_kernels._KERNELS, {}, clear=True), \
                mock.patch.object(gpu_kernels, "kernels_disabled", return_value=False), \
                mock.patch.object(
                    gpu_kernels,
                    "layout_kernels",
                    side_effect=AssertionError("layout_kernels must not run on the Qt UI thread"),
                ) as probe_mock:
            # Direct label resolution on cold large network picks CUDA without probing kernels.
            self.assertEqual(
                _resolve_auto_device_label(ctrl),
                "NVIDIA GeForce RTX 4090 (CUDA) [cuda:0]",
            )

            # Opening Physics tab on a cold session renders Auto (<GPU>) without calling layout_kernels.
            btn = self.make_button(ctrl)
            card = btn.toggle_card()
            card.set_active_tab("physics")
            flush(self.app)
            self.assertEqual(card.physics_tab.device_combo.currentData(), "auto")
            self.assertEqual(
                card.physics_tab.device_combo.currentText(),
                "Auto (NVIDIA GeForce RTX 4090 (CUDA) [cuda:0])",
            )
            card.close()
            flush(self.app)

            # Small network resolves to CPU without calling layout_kernels.
            ctrl._viewer = SimpleNamespace(
                pos=[[0.0, 0.0]] * 10,
                effective_edges=[(0, 1)] * 20,
                live_sim=None,
            )
            self.assertEqual(_resolve_auto_device_label(ctrl), "CPU")
            probe_mock.assert_not_called()

        # Graceful fallback when a test monkeypatches _select_live_device without probe_kernels kwarg.
        def legacy_select(selection, active_count, edge_count, cached_spec=None, report=print):
            return gpu_candidate

        ctrl._viewer = cold_large_viewer
        with mock.patch("desktop.Viewer_Live_Sim._select_live_device", new=legacy_select):
            self.assertEqual(
                _resolve_auto_device_label(ctrl),
                "NVIDIA GeForce RTX 4090 (CUDA) [cuda:0]",
            )

    def test_resolve_auto_device_label_respects_disabled_or_cached_failed_kernels(self):
        from types import SimpleNamespace
        import Layout_Engine_SSN as ssn_engine
        from desktop.Viewer_Session_Card import _resolve_auto_device_label
        from utilities import Hardware_Acceleration as hw
        from utilities import Layout_GPU_Kernels as gpu_kernels

        cpu_candidate = hw.DeviceCandidate(spec="cpu", label="CPU", device="cpu", backend="cpu")
        gpu_candidate = hw.DeviceCandidate(
            spec="cuda:0",
            label="NVIDIA GeForce RTX 4090 (CUDA)",
            device="cuda:0",
            backend="cuda",
            index=0,
        )
        ctrl = FakeSessionController(mode="ssn")
        ctrl._viewer = SimpleNamespace(
            pos=[[0.0, 0.0]] * 1200,
            effective_edges=[(0, 1)] * 5000,
            live_sim=None,
        )

        with mock.patch.object(ssn_engine, "HAS_TORCH", True), \
                mock.patch.object(hw, "get_available_devices", return_value=[cpu_candidate, gpu_candidate]), \
                mock.patch.object(
                    gpu_kernels,
                    "layout_kernels",
                    side_effect=AssertionError("layout_kernels must not run on the Qt UI thread"),
                ) as probe_mock:
            # 1. kernels_disabled() True -> falls back to CPU without probing.
            with mock.patch.dict(gpu_kernels._KERNELS, {}, clear=True), \
                    mock.patch.object(gpu_kernels, "kernels_disabled", return_value=True):
                self.assertEqual(_resolve_auto_device_label(ctrl), "CPU")

            # 2. Prior probe failed ((0, 2) cached as None) -> falls back to CPU without probing.
            with mock.patch.dict(gpu_kernels._KERNELS, {(0, 2): None}, clear=True), \
                    mock.patch.object(gpu_kernels, "kernels_disabled", return_value=False):
                self.assertEqual(_resolve_auto_device_label(ctrl), "CPU")

            # 3. Prior probe succeeded -> selects CUDA device without re-probing.
            with mock.patch.dict(gpu_kernels._KERNELS, {(0, 2): object()}, clear=True), \
                    mock.patch.object(gpu_kernels, "kernels_disabled", return_value=False):
                self.assertEqual(
                    _resolve_auto_device_label(ctrl),
                    "NVIDIA GeForce RTX 4090 (CUDA) [cuda:0]",
                )

            probe_mock.assert_not_called()

    def test_physics_unified_left_column_alignment_and_spacing(self):
        ctrl = FakeSessionController(mode="ssn")
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        card.set_active_tab("physics")
        flush(self.app)
        ptab = card.physics_tab

        # Matches SessionTab's generous 14 px horizontal gap across all 3 grids.
        self.assertEqual(ptab.LABEL_FIELD_GAP, card.session_tab.LABEL_FIELD_GAP)
        self.assertEqual(ptab.LABEL_FIELD_GAP, 14)
        for grid in (ptab._profile_grid, ptab._force_grid, ptab._integ_grid):
            self.assertEqual(grid.horizontalSpacing(), 14)

        def _all_control_xs(tab):
            return {
                "profile_combo": tab.profile_combo.mapTo(tab, QPoint(0, 0)).x(),
                "device_combo": tab.device_combo.mapTo(tab, QPoint(0, 0)).x(),
                "spring_k": tab.controls["SPRING_K"].slider.mapTo(tab, QPoint(0, 0)).x(),
                "coulomb_k": tab.controls["COULOMB_K"].slider.mapTo(tab, QPoint(0, 0)).x(),
                "coulomb_cutoff": tab.controls["COULOMB_CUTOFF"].slider.mapTo(tab, QPoint(0, 0)).x(),
                "damping": tab.controls["DAMPING"].slider.mapTo(tab, QPoint(0, 0)).x(),
                "step_size_auto": tab.auto_dt_switch.mapTo(tab, QPoint(0, 0)).x(),
                "rmsd_window": tab.rmsd_window_row.slider.mapTo(tab, QPoint(0, 0)).x(),
                "packing_geometry": tab.packing_geometry_combo.mapTo(tab, QPoint(0, 0)).x(),
                "packing_grid_size": tab.packing_grid_row.slider.mapTo(tab, QPoint(0, 0)).x(),
            }

        xs = _all_control_xs(ptab)
        self.assertEqual(
            len(set(xs.values())),
            1,
            f"PhysicsTab control start x differed across sections: {xs}",
        )
        shared_x = next(iter(xs.values()))
        self.assertEqual(shared_x - ptab._unified_label_width, 14)

        # Every label fits without clipping and stays left of the shared control column.
        for lbl in ptab._label_widgets:
            self.assertGreaterEqual(lbl.width(), lbl.sizeHint().width(), f"Clipped label: {lbl.text()!r}")
            lbl_right = lbl.mapTo(ptab, QPoint(lbl.width(), 0)).x()
            self.assertLessEqual(lbl_right, shared_x - 14 + 1)

        # Dynamic long-label widening keeps all 3 sections locked to the same x.
        ptab.packing_grid_label.setText("Packing Grid Resolution (Custom):")
        ptab._sync_label_column_width()
        flush(self.app)
        wide_xs = _all_control_xs(ptab)
        self.assertEqual(len(set(wide_xs.values())), 1, f"Wide-label PhysicsTab x mismatch: {wide_xs}")
        self.assertGreater(next(iter(wide_xs.values())), shared_x)

        card.close()
        flush(self.app)

        # Real Chinese (zh_CN) translation also aligns all 3 sections cleanly.
        translator = _use_zh_translator(self, self.app)
        ctrl_zh = FakeSessionController(mode="ssn")
        btn_zh = self.make_button(ctrl_zh)
        card_zh = btn_zh.toggle_card()
        card_zh.set_active_tab("physics")
        flush(self.app)
        zh_xs = _all_control_xs(card_zh.physics_tab)
        self.assertEqual(len(set(zh_xs.values())), 1, f"zh_CN PhysicsTab x mismatch: {zh_xs}")
        self.assertEqual(next(iter(zh_xs.values())) - card_zh.physics_tab._unified_label_width, 14)
        card_zh.close()
        self.app.removeTranslator(translator)
        flush(self.app)

    def test_physics_cache_loaded_profile_default_switch_restore_and_save(self):
        cache_phys = {
            **deepcopy(PHYSICS_PROFILE_DEFAULTS),
            "SPRING_K": 7.5,
            "COULOMB_K": 14.0,
            "DAMPING": 0.75,
            "PACKING_GEOMETRY": "Circle",
            "PACKING_GRID_SIZE": 22.0,
        }
        custom_phys = {
            **deepcopy(PHYSICS_PROFILE_DEFAULTS),
            "SPRING_K": 9.0,
            "COULOMB_K": 12.0,
            "PACKING_GEOMETRY": "Square",
            "PACKING_GRID_SIZE": 15.0,
        }
        ctrl = FakeSessionController(mode="ssn")
        ctrl.physics_profiles = {
            CACHE_LOADED_PROFILE: deepcopy(cache_phys),
            "(custom)": deepcopy(custom_phys),
            "(default)": deepcopy(PHYSICS_PROFILE_DEFAULTS),
            "Fast": deepcopy(ctrl.physics_profiles["Fast"]),
        }
        ctrl.physics_settings.update(deepcopy(cache_phys))
        ctrl.physics_settings["_active_profile"] = CACHE_LOADED_PROFILE

        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        card.set_active_tab("physics")
        flush(self.app)
        ptab = card.physics_tab

        # Default entry at top is (cache saved) with the cache's original physics values.
        self.assertEqual(ptab.profile_combo.itemData(0), CACHE_LOADED_PROFILE)
        self.assertEqual(ptab.profile_combo.currentData(), CACHE_LOADED_PROFILE)
        self.assertEqual(ptab.profile_combo.currentText(), "(cache saved)")
        self.assertAlmostEqual(ptab.controls["SPRING_K"].value(), 7.5)
        self.assertAlmostEqual(ptab.controls["COULOMB_K"].value(), 14.0)
        self.assertEqual(ptab.packing_geometry_combo.currentData(), "Circle")

        # Switching to (default) and (custom) loads those profiles live.
        ptab.profile_combo.setCurrentIndex(ptab.profile_combo.findData("(default)"))
        self.assertAlmostEqual(ptab.controls["SPRING_K"].value(), PHYSICS_PROFILE_DEFAULTS["SPRING_K"])
        self.assertEqual(ptab.packing_geometry_combo.currentData(), "Square")

        ptab.profile_combo.setCurrentIndex(ptab.profile_combo.findData("(custom)"))
        self.assertAlmostEqual(ptab.controls["SPRING_K"].value(), 9.0)

        # Re-selecting (cache saved) restores the cache's original saved physics values cleanly.
        ctrl.calls.clear()
        ptab.profile_combo.setCurrentIndex(ptab.profile_combo.findData(CACHE_LOADED_PROFILE))
        self.assertEqual(ctrl.calls, [("load_profile", "physics", CACHE_LOADED_PROFILE)])
        self.assertAlmostEqual(ptab.controls["SPRING_K"].value(), 7.5)
        self.assertAlmostEqual(ptab.controls["COULOMB_K"].value(), 14.0)
        self.assertEqual(ptab.packing_geometry_combo.currentData(), "Circle")
        self.assertAlmostEqual(ptab.packing_grid_row.value(), 22.0)

        # Clicking Save persists to (custom) and switches dropdown to (custom) while keeping (cache saved) at top.
        QTest.mouseClick(ptab.save_button, Qt.MouseButton.LeftButton)
        self.assertIn(("save_physics_settings_to_config",), ctrl.calls)
        self.assertEqual(ptab.profile_combo.currentData(), "(custom)")
        self.assertEqual(ptab.profile_combo.currentText(), "(custom)")
        self.assertEqual(ptab.profile_combo.itemData(0), CACHE_LOADED_PROFILE)
        card.close()
        flush(self.app)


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
        # Every color row uses an icon-only Lucide palette pick button (no "Pick" word).
        self.assertEqual(len(vtab.color_rows), 7)
        for key, row in vtab.color_rows.items():
            self.assertEqual(row.pick_button.objectName(), "colorPickButton", key)
            self.assertEqual(row.pick_button.text(), "", key)
            self.assertFalse(row.pick_button.icon().isNull(), key)
            self.assertEqual(row.pick_button.toolTip(), "Pick color", key)
            self.assertEqual(row.pick_button.width(), ControlsCard.PICK_WIDTH, key)
            self.assertEqual(row.pick_button.focusPolicy(), Qt.FocusPolicy.NoFocus, key)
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

        # Icon-only Save button persists to (custom) and displays inline feedback without shifting width.
        self.assertEqual(vtab.save_button.text(), "")
        self.assertFalse(vtab.save_button.icon().isNull())
        self.assertEqual(vtab.save_button.width(), ControlsCard.PICK_WIDTH)
        self.assertIn("(custom)", vtab.save_button.toolTip())
        QTest.mouseClick(vtab.save_button, Qt.MouseButton.LeftButton)
        self.assertIn(("save_visual_to_custom",), ctrl.calls)
        self.assertTrue(vtab.save_feedback_label.isVisible())
        self.assertEqual(vtab.save_feedback_label.text(), "Saved to (custom)")
        self.assertEqual(vtab.save_feedback_label.property("status"), "success")
        self.assertEqual(vtab.save_button.width(), ControlsCard.PICK_WIDTH)

        # Profile dropdown switches profiles cleanly without double-applying.
        ctrl.calls.clear()
        hc_idx = vtab.profile_combo.findText("High Contrast")
        vtab.profile_combo.setCurrentIndex(hc_idx)
        self.assertEqual(ctrl.calls, [("load_profile", "visual", "High Contrast")])
        self.assertEqual(vtab.controls["NODE_SIZE"].value(), 16)
        self.assertEqual(vtab.color_rows["BACKGROUND_COLOR"].value(), "#000000")
        self.assertTrue(vtab.controls["SHOW_FPS"].isChecked())

    def test_visual_unified_left_column_alignment_and_spacing(self):
        def _all_control_xs(tab):
            xs = {
                "profile_combo": tab.profile_combo.mapTo(tab, QPoint(0, 0)).x(),
                "text_size": tab.controls["TEXT_SIZE"].slider.mapTo(tab, QPoint(0, 0)).x(),
                "node_size": tab.controls["NODE_SIZE"].slider.mapTo(tab, QPoint(0, 0)).x(),
                "edge_width": tab.controls["EDGE_WIDTH"].slider.mapTo(tab, QPoint(0, 0)).x(),
                "node_boundary_width": tab.controls["NODE_BOUNDARY_WIDTH"].slider.mapTo(tab, QPoint(0, 0)).x(),
                "edge_opacity_row": tab.controls["EDGE_ALPHA"].mapTo(tab, QPoint(0, 0)).x(),
            }
            if tab.allow_auto_edge_alpha:
                xs["edge_opacity_first"] = tab.controls["EDGE_ALPHA"].auto_switch.mapTo(tab, QPoint(0, 0)).x()
            else:
                xs["edge_opacity_first"] = tab.controls["EDGE_ALPHA"].slider.mapTo(tab, QPoint(0, 0)).x()
            for key, row in tab.color_rows.items():
                xs[f"color_row_{key}"] = row.mapTo(tab, QPoint(0, 0)).x()
                xs[f"color_swatch_{key}"] = row.swatch.mapTo(tab, QPoint(0, 0)).x()
            return xs

        for mode in ("ssn", "umap"):
            with self.subTest(mode=mode):
                ctrl = FakeSessionController(mode=mode)
                btn = self.make_button(ctrl, manifold=(mode != "ssn"))
                card = btn.toggle_card()
                card.set_active_tab("visual")
                flush(self.app)
                vtab = card.visual_tab

                self.assertEqual(vtab.LABEL_FIELD_GAP, card.session_tab.LABEL_FIELD_GAP)
                self.assertEqual(vtab.LABEL_FIELD_GAP, 14)
                for grid in (vtab._profile_grid, vtab._slider_grid, vtab._color_grid):
                    self.assertEqual(grid.horizontalSpacing(), 14)

                xs = _all_control_xs(vtab)
                self.assertEqual(
                    len(set(xs.values())),
                    1,
                    f"{mode} VisualTab control start x differed across sections: {xs}",
                )
                shared_x = next(iter(xs.values()))
                self.assertEqual(shared_x - vtab._unified_label_width, 14)

                for lbl in vtab._label_widgets:
                    self.assertGreaterEqual(lbl.width(), lbl.sizeHint().width(), f"Clipped label: {lbl.text()!r}")
                    lbl_right = lbl.mapTo(vtab, QPoint(lbl.width(), 0)).x()
                    self.assertLessEqual(lbl_right, shared_x - 14 + 1)

                # Dynamic wider label widens all 3 VisualTab sections in lockstep.
                vtab.color_labels["NODE_BOUNDARY_COLOR"].setText("Node Boundary Outline Color:")
                vtab._sync_label_column_width()
                flush(self.app)
                wide_xs = _all_control_xs(vtab)
                self.assertEqual(len(set(wide_xs.values())), 1, f"Wide-label VisualTab x mismatch: {wide_xs}")
                self.assertGreater(next(iter(wide_xs.values())), shared_x)

                card.close()
                flush(self.app)

        # Real Chinese (zh_CN) translation also aligns Saved Config, Sliders, and Colors.
        translator = _use_zh_translator(self, self.app)
        ctrl_zh = FakeSessionController(mode="ssn")
        btn_zh = self.make_button(ctrl_zh)
        card_zh = btn_zh.toggle_card()
        card_zh.set_active_tab("visual")
        flush(self.app)
        zh_xs = _all_control_xs(card_zh.visual_tab)
        self.assertEqual(len(set(zh_xs.values())), 1, f"zh_CN VisualTab x mismatch: {zh_xs}")
        self.assertEqual(next(iter(zh_xs.values())) - card_zh.visual_tab._unified_label_width, 14)
        card_zh.close()
        self.app.removeTranslator(translator)
        flush(self.app)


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


class SettingsTabUndoRedoAndLabelTests(ViewerSessionCardTestCase):
    """Per-tab Physics & Visual Undo/Redo stacks, drag coalescing, isolation, and Default Node Color label."""

    def test_settings_history_bounds_immutability_coalescing_and_reset(self):
        now = [100.0]
        hist = _SettingsHistory(max_entries=50, coalesce_seconds=0.4, clock=lambda: now[0])
        initial = {"SPRING_K": 5.0, "_active_profile": "(default)"}
        hist.reset(initial)
        self.assertFalse(hist.can_undo())
        self.assertFalse(hist.can_redo())

        # Mutating caller dict does not corrupt stored snapshots.
        initial["SPRING_K"] = 999.0
        self.assertEqual(hist.current()["SPRING_K"], 5.0)

        # No-op record returns False and does not populate undo stack.
        self.assertFalse(hist.record({"SPRING_K": 5.0}, {"SPRING_K": 5.0}))
        self.assertFalse(hist.can_undo())

        # Consecutive edits to the same coalesce_key within 400 ms merge into 1 step.
        self.assertTrue(hist.record({"SPRING_K": 5.0}, {"SPRING_K": 6.0}, coalesce_key="spin:SPRING_K"))
        now[0] += 0.15
        self.assertTrue(hist.record({"SPRING_K": 6.0}, {"SPRING_K": 7.0}, coalesce_key="spin:SPRING_K"))
        now[0] += 0.15
        self.assertTrue(hist.record({"SPRING_K": 7.0}, {"SPRING_K": 8.0}, coalesce_key="spin:SPRING_K"))
        self.assertEqual(hist.undo_count(), 1)

        # Past 400 ms, a new edit on the same key starts a fresh step.
        now[0] += 0.5
        self.assertTrue(hist.record({"SPRING_K": 8.0}, {"SPRING_K": 9.0}, coalesce_key="spin:SPRING_K"))
        self.assertEqual(hist.undo_count(), 2)

        # Undo & redo preserve immutability even if caller mutates returned dicts.
        u1 = hist.undo()
        self.assertEqual(u1["SPRING_K"], 8.0)
        u1["SPRING_K"] = -1.0
        self.assertEqual(hist.redo()["SPRING_K"], 9.0)
        self.assertEqual(hist.undo()["SPRING_K"], 8.0)
        self.assertEqual(hist.undo()["SPRING_K"], 5.0)
        self.assertFalse(hist.can_undo())
        self.assertTrue(hist.can_redo())

        # Bounded cap at 50 entries drops oldest entries cleanly.
        hist.reset({"SPRING_K": 0.0})
        for idx in range(60):
            self.assertTrue(hist.record({"SPRING_K": float(idx)}, {"SPRING_K": float(idx + 1)}))
        self.assertEqual(hist.undo_count(), 50)
        popped = []
        while hist.can_undo():
            popped.append(hist.undo()["SPRING_K"])
        self.assertEqual(len(popped), 50)
        self.assertEqual(popped[-1], 10.0)

        # Reset clears both undo and redo stacks.
        self.assertTrue(hist.can_redo())
        hist.reset({"SPRING_K": 5.0})
        self.assertFalse(hist.can_undo())
        self.assertFalse(hist.can_redo())

    def test_default_node_color_label_renamed_preserving_internal_key(self):
        for mode in ("ssn", "umap", "pacmap"):
            with self.subTest(mode=mode):
                ctrl = FakeSessionController(mode=mode)
                btn = self.make_button(ctrl, manifold=(mode != "ssn"))
                card = btn.toggle_card()
                card.set_active_tab("visual")
                flush(self.app)
                vtab = card.visual_tab

                self.assertIn("INITIAL_NODE_COLOR", vtab.color_labels)
                self.assertIn("INITIAL_NODE_COLOR", vtab.color_rows)
                self.assertIn("INITIAL_NODE_COLOR", vtab.controls)
                self.assertEqual(vtab.color_labels["INITIAL_NODE_COLOR"].text(), "Default Node Color:")
                self.assertNotIn("Initial Node Color", vtab.color_labels["INITIAL_NODE_COLOR"].text())

                # Editing the Default Node Color row still updates internal key INITIAL_NODE_COLOR.
                row = vtab.color_rows["INITIAL_NODE_COLOR"]
                row.field.setText("#12ab34")
                self.assertIn(("apply_visual_settings", {"INITIAL_NODE_COLOR": "#12ab34"}), ctrl.calls)
                self.assertEqual(ctrl.visual_settings["INITIAL_NODE_COLOR"], "#12ab34")

                card.close()
                flush(self.app)

    def test_physics_undo_redo_buttons_toggle_slider_drag_coalescing_spinbox_and_profile(self):
        ctrl = FakeSessionController(mode="ssn", sim_running=False)
        ctrl.physics_profiles = {
            "(custom)": deepcopy(PHYSICS_PROFILE_DEFAULTS),
            "(default)": deepcopy(PHYSICS_PROFILE_DEFAULTS),
            "Fast": deepcopy(ctrl.physics_profiles["Fast"]),
        }
        ctrl.physics_settings["_active_profile"] = "(default)"

        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        card.set_active_tab("physics")
        flush(self.app)
        ptab = card.physics_tab

        # Clean Studio Theme icon buttons, object names, tooltips, NoFocus, initially disabled.
        self.assertEqual(ptab.undo_button.objectName(), "physicsUndoButton")
        self.assertEqual(ptab.redo_button.objectName(), "physicsRedoButton")
        self.assertEqual(ptab.undo_button.toolTip(), "Undo physics change")
        self.assertEqual(ptab.redo_button.toolTip(), "Redo physics change")
        self.assertEqual(ptab.undo_button.text(), "")
        self.assertEqual(ptab.redo_button.text(), "")
        self.assertFalse(ptab.undo_button.icon().isNull())
        self.assertFalse(ptab.redo_button.icon().isNull())
        self.assertEqual(ptab.undo_button.width(), ControlsCard.PICK_WIDTH)
        self.assertEqual(ptab.redo_button.width(), ControlsCard.PICK_WIDTH)
        self.assertEqual(ptab.undo_button.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(ptab.redo_button.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertFalse(ptab.undo_button.isEnabled())
        self.assertFalse(ptab.redo_button.isEnabled())
        self.assertFalse(ptab._physics_history.can_undo())
        self.assertFalse(ptab._physics_history.can_redo())

        # 1. Slider drag coalescing: sliderPressed -> 5 intermediate valueChanged -> sliderReleased = 1 undo step!
        spring_slider = ptab.controls["SPRING_K"].slider
        initial_spring = PHYSICS_PROFILE_DEFAULTS["SPRING_K"]  # 5.0
        ctrl.calls.clear()
        spring_slider.sliderPressed.emit()
        for raw_tick in (60, 75, 90, 105, 120):  # 6.0 -> 12.0
            spring_slider.setValue(raw_tick)
        # Live updates streamed during drag, but zero history steps committed before release.
        self.assertEqual(len([c for c in ctrl.calls if c[0] == "apply_physics_settings"]), 5)
        self.assertEqual(ptab._physics_history.undo_count(), 0)
        self.assertFalse(ptab.undo_button.isEnabled())
        spring_slider.sliderReleased.emit()
        self.assertEqual(ptab._physics_history.undo_count(), 1)
        self.assertTrue(ptab.undo_button.isEnabled())
        self.assertFalse(ptab.redo_button.isEnabled())
        self.assertAlmostEqual(ctrl.physics_settings["SPRING_K"], 12.0)

        # Drag that starts and returns to same value before release pushes 0 steps.
        spring_slider.sliderPressed.emit()
        spring_slider.setValue(150)
        spring_slider.setValue(120)
        spring_slider.sliderReleased.emit()
        self.assertEqual(ptab._physics_history.undo_count(), 1)

        # 2. Toggle switch (AUTO_DT) pushes 1 discrete undo step.
        ptab.auto_dt_switch.setChecked(True)
        self.assertEqual(ptab._physics_history.undo_count(), 2)
        self.assertTrue(ctrl.physics_settings["AUTO_DT"])
        self.assertFalse(ptab.dt_spin.isEnabled())

        # 3. Rapid consecutive spinbox edits to the same single key coalesce into 1 step.
        damping_spin = ptab.controls["DAMPING"].spinbox
        damping_spin.setValue(1.0)
        damping_spin.setValue(1.1)
        damping_spin.setValue(1.25)
        self.assertEqual(ptab._physics_history.undo_count(), 3)
        self.assertAlmostEqual(ctrl.physics_settings["DAMPING"], 1.25)

        # 4. Saved Config profile switch pushes 1 clean undo step.
        fast_idx = ptab.profile_combo.findData("Fast")
        ptab.profile_combo.setCurrentIndex(fast_idx)
        self.assertEqual(ptab._physics_history.undo_count(), 4)
        self.assertEqual(ptab.profile_combo.currentData(), "Fast")
        self.assertAlmostEqual(ctrl.physics_settings["COULOMB_K"], 18.0)
        self.assertEqual(ctrl.physics_settings["PACKING_GEOMETRY"], "Circle")

        # Undo 1: reverts "Fast" profile switch back to our custom edited state (with DAMPING=1.25).
        ctrl.calls.clear()
        QTest.mouseClick(ptab.undo_button, Qt.MouseButton.LeftButton)
        apply_calls = [c for c in ctrl.calls if c[0] == "apply_physics_settings"]
        self.assertEqual(len(apply_calls), 1)
        # Payload sent to controller must NOT contain internal '_' metadata keys.
        self.assertFalse(any(k.startswith("_") for k in apply_calls[0][1]))
        self.assertAlmostEqual(ctrl.physics_settings["COULOMB_K"], PHYSICS_PROFILE_DEFAULTS["COULOMB_K"])
        self.assertAlmostEqual(ctrl.physics_settings["DAMPING"], 1.25)
        self.assertAlmostEqual(ptab.controls["DAMPING"].value(), 1.25)
        self.assertEqual(ptab.packing_geometry_combo.currentData(), "Square")
        self.assertEqual(ptab.profile_combo.currentData(), "(custom)")
        self.assertTrue(ptab.redo_button.isEnabled())

        # Undo 2: reverts coalesced DAMPING spinbox edits in 1 click.
        QTest.mouseClick(ptab.undo_button, Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(ctrl.physics_settings["DAMPING"], PHYSICS_PROFILE_DEFAULTS["DAMPING"])
        self.assertAlmostEqual(ptab.controls["DAMPING"].value(), PHYSICS_PROFILE_DEFAULTS["DAMPING"])
        self.assertTrue(ptab.auto_dt_switch.isChecked())

        # Undo 3: reverts AUTO_DT toggle and re-enables dt_spin.
        QTest.mouseClick(ptab.undo_button, Qt.MouseButton.LeftButton)
        self.assertFalse(ctrl.physics_settings["AUTO_DT"])
        self.assertFalse(ptab.auto_dt_switch.isChecked())
        self.assertTrue(ptab.dt_spin.isEnabled())
        self.assertAlmostEqual(ptab.controls["SPRING_K"].value(), 12.0)

        # Undo 4: reverts entire 5-tick SPRING_K slider drag in 1 click back to (default)!
        QTest.mouseClick(ptab.undo_button, Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(ctrl.physics_settings["SPRING_K"], initial_spring)
        self.assertAlmostEqual(ptab.controls["SPRING_K"].value(), initial_spring)
        self.assertEqual(ptab.profile_combo.currentData(), "(default)")
        self.assertFalse(ptab.undo_button.isEnabled())
        self.assertTrue(ptab.redo_button.isEnabled())

        # Redo all 4 steps cleanly forward.
        QTest.mouseClick(ptab.redo_button, Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(ptab.controls["SPRING_K"].value(), 12.0)
        QTest.mouseClick(ptab.redo_button, Qt.MouseButton.LeftButton)
        self.assertTrue(ptab.auto_dt_switch.isChecked())
        QTest.mouseClick(ptab.redo_button, Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(ptab.controls["DAMPING"].value(), 1.25)
        QTest.mouseClick(ptab.redo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(ptab.profile_combo.currentData(), "Fast")
        self.assertAlmostEqual(ptab.controls["COULOMB_K"].value(), 18.0)
        self.assertTrue(ptab.undo_button.isEnabled())
        self.assertFalse(ptab.redo_button.isEnabled())

        # Undo once then make a new edit: redo stack clears cleanly.
        QTest.mouseClick(ptab.undo_button, Qt.MouseButton.LeftButton)
        self.assertTrue(ptab.redo_button.isEnabled())
        ptab.packing_geometry_combo.setCurrentIndex(ptab.packing_geometry_combo.findData("Circle"))
        self.assertFalse(ptab.redo_button.isEnabled())
        self.assertFalse(ptab._physics_history.can_redo())

        card.close()
        flush(self.app)

    def test_visual_undo_redo_slider_drag_colors_picker_auto_edge_alpha_and_profile(self):
        ctrl = FakeSessionController(mode="ssn")
        ctrl.visual_profiles = {
            "(custom)": {**deepcopy(VISUAL_PROFILE_DEFAULTS), **deepcopy(DESKTOP_VISUAL_PROFILE_DEFAULTS)},
            "(default)": {**deepcopy(VISUAL_PROFILE_DEFAULTS), **deepcopy(DESKTOP_VISUAL_PROFILE_DEFAULTS)},
            "High Contrast": deepcopy(ctrl.visual_profiles["High Contrast"]),
        }
        ctrl.visual_settings["_active_profile"] = "(default)"

        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        card.set_active_tab("visual")
        flush(self.app)
        vtab = card.visual_tab

        # Clean Studio Theme icon buttons, object names, tooltips, NoFocus, initially disabled.
        self.assertEqual(vtab.undo_button.objectName(), "visualUndoButton")
        self.assertEqual(vtab.redo_button.objectName(), "visualRedoButton")
        self.assertEqual(vtab.undo_button.toolTip(), "Undo visual change")
        self.assertEqual(vtab.redo_button.toolTip(), "Redo visual change")
        self.assertEqual(vtab.undo_button.text(), "")
        self.assertEqual(vtab.redo_button.text(), "")
        self.assertFalse(vtab.undo_button.icon().isNull())
        self.assertFalse(vtab.redo_button.icon().isNull())
        self.assertEqual(vtab.undo_button.width(), ControlsCard.PICK_WIDTH)
        self.assertEqual(vtab.redo_button.width(), ControlsCard.PICK_WIDTH)
        self.assertEqual(vtab.undo_button.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(vtab.redo_button.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertFalse(vtab.undo_button.isEnabled())
        self.assertFalse(vtab.redo_button.isEnabled())

        # 1. NODE_SIZE slider drag (5 ticks) = 1 undo step.
        node_slider = vtab.controls["NODE_SIZE"].slider
        initial_node_size = VISUAL_PROFILE_DEFAULTS["NODE_SIZE"]
        node_slider.sliderPressed.emit()
        for size in (11, 12, 14, 16, 18):
            node_slider.setValue(size)
        self.assertEqual(vtab._visual_history.undo_count(), 0)
        node_slider.sliderReleased.emit()
        self.assertEqual(vtab._visual_history.undo_count(), 1)
        self.assertEqual(ctrl.visual_settings["NODE_SIZE"], 18)

        # 2. Direct color change on Default Node Color (INITIAL_NODE_COLOR) = 1 step.
        node_color = vtab.color_rows["INITIAL_NODE_COLOR"]
        node_color.field.setText("#336699")
        self.assertEqual(vtab._visual_history.undo_count(), 2)
        self.assertEqual(ctrl.visual_settings["INITIAL_NODE_COLOR"], "#336699")

        # 3. ColorPicker session on BACKGROUND_COLOR: multiple live drag previews + close = 1 step;
        #    cancelled picker (Escape) = 0 steps!
        bg_row = vtab.color_rows["BACKGROUND_COLOR"]
        picker = bg_row.open_picker()
        for hex_col in ("#111111", "#222222", "#333333", "#445566"):
            bg_row.field.setText(hex_col)
        self.assertEqual(vtab._visual_history.undo_count(), 2)  # suppressed while picker open
        picker.close()
        self.assertEqual(vtab._visual_history.undo_count(), 3)
        self.assertEqual(ctrl.visual_settings["BACKGROUND_COLOR"], "#445566")

        picker_cancel = bg_row.open_picker()
        bg_row.field.setText("#abcdef")
        QTest.keyClick(picker_cancel, Qt.Key.Key_Escape)
        self.assertEqual(ctrl.visual_settings["BACKGROUND_COLOR"], "#445566")
        self.assertEqual(vtab._visual_history.undo_count(), 3)  # Escape pushed 0 steps

        # 4. AUTO_EDGE_ALPHA toggle = 1 step.
        vtab.controls["AUTO_EDGE_ALPHA"].setChecked(True)
        self.assertEqual(vtab._visual_history.undo_count(), 4)
        self.assertTrue(ctrl.visual_settings["AUTO_EDGE_ALPHA"])
        self.assertFalse(vtab.controls["EDGE_ALPHA"].slider.isEnabled())

        # 5. Saved Config profile switch ("High Contrast") = 1 step.
        hc_idx = vtab.profile_combo.findData("High Contrast")
        vtab.profile_combo.setCurrentIndex(hc_idx)
        self.assertEqual(vtab._visual_history.undo_count(), 5)
        self.assertEqual(vtab.profile_combo.currentData(), "High Contrast")
        self.assertEqual(ctrl.visual_settings["BACKGROUND_COLOR"], "#000000")
        self.assertTrue(ctrl.visual_settings["SHOW_FPS"])

        # Step backwards through all 5 steps cleanly!
        # Undo 1: leaves High Contrast back to our edited state.
        ctrl.calls.clear()
        QTest.mouseClick(vtab.undo_button, Qt.MouseButton.LeftButton)
        apply_calls = [c for c in ctrl.calls if c[0] == "apply_visual_settings"]
        self.assertEqual(len(apply_calls), 1)
        self.assertFalse(any(k.startswith("_") for k in apply_calls[0][1]))
        self.assertEqual(ctrl.visual_settings["BACKGROUND_COLOR"], "#445566")
        self.assertEqual(vtab.color_rows["BACKGROUND_COLOR"].value(), "#445566")
        self.assertFalse(vtab.controls["SHOW_FPS"].isChecked())
        self.assertTrue(vtab.controls["AUTO_EDGE_ALPHA"].isChecked())
        self.assertEqual(vtab.profile_combo.currentData(), "(custom)")

        # Undo 2: reverts AUTO_EDGE_ALPHA toggle and re-enables EDGE_ALPHA slider/spinbox.
        QTest.mouseClick(vtab.undo_button, Qt.MouseButton.LeftButton)
        self.assertFalse(ctrl.visual_settings["AUTO_EDGE_ALPHA"])
        self.assertFalse(vtab.controls["AUTO_EDGE_ALPHA"].isChecked())
        self.assertTrue(vtab.controls["EDGE_ALPHA"].slider.isEnabled())

        # Undo 3: reverts BACKGROUND_COLOR picker session back to AUTO_COLOR in 1 step.
        QTest.mouseClick(vtab.undo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(ctrl.visual_settings["BACKGROUND_COLOR"], AUTO_COLOR)
        self.assertEqual(vtab.color_rows["BACKGROUND_COLOR"].value(), AUTO_COLOR)
        self.assertEqual(vtab.color_rows["INITIAL_NODE_COLOR"].value(), "#336699")

        # Undo 4: reverts INITIAL_NODE_COLOR back to AUTO_COLOR.
        QTest.mouseClick(vtab.undo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(ctrl.visual_settings["INITIAL_NODE_COLOR"], AUTO_COLOR)
        self.assertEqual(vtab.color_rows["INITIAL_NODE_COLOR"].value(), AUTO_COLOR)
        self.assertEqual(vtab.controls["NODE_SIZE"].value(), 18)

        # Undo 5: reverts entire NODE_SIZE slider drag back to initial (default)!
        QTest.mouseClick(vtab.undo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(ctrl.visual_settings["NODE_SIZE"], initial_node_size)
        self.assertEqual(vtab.controls["NODE_SIZE"].value(), initial_node_size)
        self.assertEqual(vtab.profile_combo.currentData(), "(default)")
        self.assertFalse(vtab.undo_button.isEnabled())
        self.assertTrue(vtab.redo_button.isEnabled())

        # Redo steps forward and verify live canvas + UI restoration.
        QTest.mouseClick(vtab.redo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(vtab.controls["NODE_SIZE"].value(), 18)
        QTest.mouseClick(vtab.redo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(vtab.color_rows["INITIAL_NODE_COLOR"].value(), "#336699")
        QTest.mouseClick(vtab.redo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(vtab.color_rows["BACKGROUND_COLOR"].value(), "#445566")
        QTest.mouseClick(vtab.redo_button, Qt.MouseButton.LeftButton)
        self.assertTrue(vtab.controls["AUTO_EDGE_ALPHA"].isChecked())
        QTest.mouseClick(vtab.redo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(vtab.profile_combo.currentData(), "High Contrast")
        self.assertFalse(vtab.redo_button.isEnabled())

        card.close()
        flush(self.app)

    def test_physics_and_visual_history_are_strictly_independent_and_isolated_from_ssn_undo(self):
        from types import SimpleNamespace

        ctrl = FakeSessionController(mode="ssn")
        mock_viewer = SimpleNamespace(
            position_history=[("initial_positions",)],
            redo_history=[],
            undo_calls=0,
            redo_calls=0,
        )

        def _fail_viewer_undo(*_args, **_kwargs):
            mock_viewer.undo_calls += 1
            raise AssertionError("Viewer SSN undo must never be touched by tab settings undo")

        mock_viewer.undo = _fail_viewer_undo
        mock_viewer.redo = _fail_viewer_undo
        ctrl._viewer = mock_viewer

        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        flush(self.app)
        ptab = card.physics_tab
        vtab = card.visual_tab

        # Edit Physics (2 steps) and Visual (2 steps).
        ptab.controls["SPRING_K"].slider.setValue(90)  # 9.0
        ptab.auto_dt_switch.setChecked(True)
        vtab.controls["NODE_SIZE"].slider.setValue(15)
        vtab.controls["SHOW_FPS"].setChecked(True)

        self.assertEqual(ptab._physics_history.undo_count(), 2)
        self.assertEqual(vtab._visual_history.undo_count(), 2)
        self.assertIsNot(ptab._physics_history, vtab._visual_history)

        # Undo Physics 2x: Visual values & history remain 100% untouched.
        card.set_active_tab("physics")
        flush(self.app)
        QTest.mouseClick(ptab.undo_button, Qt.MouseButton.LeftButton)
        QTest.mouseClick(ptab.undo_button, Qt.MouseButton.LeftButton)
        self.assertFalse(ptab.undo_button.isEnabled())
        self.assertTrue(ptab.redo_button.isEnabled())
        self.assertEqual(vtab._visual_history.undo_count(), 2)
        self.assertEqual(vtab._visual_history.redo_count(), 0)
        self.assertTrue(vtab.undo_button.isEnabled())
        self.assertFalse(vtab.redo_button.isEnabled())
        self.assertEqual(ctrl.visual_settings["NODE_SIZE"], 15)
        self.assertTrue(ctrl.visual_settings["SHOW_FPS"])

        # Undo Visual 1x: Physics stack & redo stack remain untouched.
        card.set_active_tab("visual")
        flush(self.app)
        QTest.mouseClick(vtab.undo_button, Qt.MouseButton.LeftButton)
        self.assertFalse(ctrl.visual_settings["SHOW_FPS"])
        self.assertEqual(ctrl.visual_settings["NODE_SIZE"], 15)
        self.assertEqual(vtab._visual_history.undo_count(), 1)
        self.assertEqual(vtab._visual_history.redo_count(), 1)
        self.assertEqual(ptab._physics_history.undo_count(), 0)
        self.assertEqual(ptab._physics_history.redo_count(), 2)

        # New edit on Visual clears Visual redo stack ONLY (Physics redo stack stays at 2!).
        vtab.color_rows["EDGE_COLOR"].field.setText("#123456")
        self.assertFalse(vtab.redo_button.isEnabled())
        self.assertEqual(vtab._visual_history.redo_count(), 0)
        self.assertEqual(ptab._physics_history.redo_count(), 2)
        self.assertTrue(ptab.redo_button.isEnabled())

        # Viewer's SSN undo/redo stack was NEVER touched at any point.
        self.assertEqual(mock_viewer.position_history, [("initial_positions",)])
        self.assertEqual(mock_viewer.redo_history, [])
        self.assertEqual(mock_viewer.undo_calls, 0)
        self.assertEqual(mock_viewer.redo_calls, 0)

        # SessionTab has NO undo/redo buttons added.
        self.assertFalse(hasattr(card.session_tab, "undo_button"))
        self.assertFalse(hasattr(card.session_tab, "redo_button"))

        card.close()
        flush(self.app)

    def test_manifold_session_card_exposes_working_visual_undo_redo(self):
        for mode in ("umap", "pacmap"):
            with self.subTest(mode=mode):
                ctrl = FakeSessionController(mode=mode)
                btn = self.make_button(ctrl, manifold=True)
                card = btn.toggle_card()
                card.set_active_tab("visual")
                flush(self.app)

                self.assertIsInstance(card, ManifoldSessionCard)
                self.assertIsNone(card.physics_tab)
                vtab = card.visual_tab
                self.assertEqual(vtab.undo_button.objectName(), "visualUndoButton")
                self.assertEqual(vtab.redo_button.objectName(), "visualRedoButton")
                self.assertFalse(vtab.undo_button.isEnabled())
                self.assertFalse(vtab.redo_button.isEnabled())

                # Drag NODE_SIZE slider and change Default Node Color, then undo/redo cleanly.
                slider = vtab.controls["NODE_SIZE"].slider
                slider.sliderPressed.emit()
                for val in (12, 14, 17):
                    slider.setValue(val)
                slider.sliderReleased.emit()
                vtab.color_rows["INITIAL_NODE_COLOR"].field.setText("#cc4400")
                self.assertEqual(vtab._visual_history.undo_count(), 2)

                QTest.mouseClick(vtab.undo_button, Qt.MouseButton.LeftButton)
                self.assertEqual(ctrl.visual_settings["INITIAL_NODE_COLOR"], AUTO_COLOR)
                self.assertEqual(ctrl.visual_settings["NODE_SIZE"], 17)

                QTest.mouseClick(vtab.undo_button, Qt.MouseButton.LeftButton)
                self.assertEqual(ctrl.visual_settings["NODE_SIZE"], VISUAL_PROFILE_DEFAULTS["NODE_SIZE"])
                self.assertFalse(vtab.undo_button.isEnabled())
                self.assertTrue(vtab.redo_button.isEnabled())

                QTest.mouseClick(vtab.redo_button, Qt.MouseButton.LeftButton)
                self.assertEqual(ctrl.visual_settings["NODE_SIZE"], 17)
                QTest.mouseClick(vtab.redo_button, Qt.MouseButton.LeftButton)
                self.assertEqual(ctrl.visual_settings["INITIAL_NODE_COLOR"], "#cc4400")

                card.close()
                flush(self.app)

    def test_programmatic_sync_refresh_and_save_never_push_spurious_history(self):
        ctrl = FakeSessionController(mode="ssn")
        btn = self.make_button(ctrl)
        card = btn.toggle_card()
        flush(self.app)
        ptab = card.physics_tab
        vtab = card.visual_tab

        # Repeated refreshes / programmatic syncs push zero history entries.
        for _ in range(4):
            card.refresh()
            ptab.sync_from_controller(force=False)
            vtab.sync_from_controller(force=False)
        self.assertFalse(ptab._physics_history.can_undo())
        self.assertFalse(vtab._visual_history.can_undo())

        # Make 1 edit on each tab, click Save on each tab, and refresh repeatedly:
        # Save and refresh must NOT push extra entries or wipe existing history!
        ptab.controls["SPRING_K"].slider.setValue(110)  # 11.0
        vtab.controls["NODE_SIZE"].slider.setValue(15)
        self.assertEqual(ptab._physics_history.undo_count(), 1)
        self.assertEqual(vtab._visual_history.undo_count(), 1)

        card.set_active_tab("physics")
        flush(self.app)
        QTest.mouseClick(ptab.save_button, Qt.MouseButton.LeftButton)
        card.set_active_tab("visual")
        flush(self.app)
        QTest.mouseClick(vtab.save_button, Qt.MouseButton.LeftButton)
        card.refresh()
        self.assertEqual(ptab._physics_history.undo_count(), 1)
        self.assertEqual(vtab._visual_history.undo_count(), 1)

        # Undoing restores (default) cleanly and subsequent card.refresh() preserves it
        # even if the controller internally marks _active_profile="(custom)".
        QTest.mouseClick(vtab.undo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(vtab.profile_combo.currentData(), "(default)")
        ctrl.visual_settings["_active_profile"] = "(custom)"
        card.refresh()
        self.assertEqual(vtab.profile_combo.currentData(), "(default)")
        self.assertEqual(vtab._visual_history.undo_count(), 0)
        self.assertEqual(vtab._visual_history.redo_count(), 1)

        card.close()
        flush(self.app)


if __name__ == "__main__":
    unittest.main()
