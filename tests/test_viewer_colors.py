# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Tests for Viewer 'auto' colors (desktop.Viewer_Colors), Viewer_State color defaults/validation,
and ConfigGUI Dark Mode + split-swatch color picker UX."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from desktop import Desktop_App, Studio_Theme  # noqa: E402
from desktop.Desktop_App import (  # noqa: E402
    APPEARANCE_MODE_SETTING,
    AppearanceButton,
    choose_appearance_mode,
)
from desktop.Studio_Theme import (  # noqa: E402
    DEFAULT_THEME_COLOR,
    NEUTRAL_SHADES,
    apply_studio_theme,
    is_dark,
    set_theme_color,
)
from desktop.Viewer_Colors import (  # noqa: E402
    AUTO_COLOR,
    AUTO_COLOR_SETTINGS,
    AUTO_VIEWER_COLORS,
    FIXED_DEFAULT_NODE_BOUNDARY_COLOR,
    VIEWER_COLOR_SETTINGS,
    auto_color_pair,
    is_auto_color,
    is_valid_viewer_color,
    normalize_color_setting,
    resolve_viewer_color,
    supports_auto_color,
)
from desktop.Viewer_State import (  # noqa: E402
    DEFAULTS,
    VISUAL_PROFILE_DEFAULTS,
    ViewerSettingsError,
    decode_document,
    encode_document,
    normalize_viewer_settings,
    optional_keys,
)
from utilities.App_Settings import read_app_settings  # noqa: E402
from tests.config_gui_loader import load_config_namespace, open_config_window  # noqa: E402
from tests.theme_fixture import apply_theme_for_class  # noqa: E402
from tests.tip_panel_fixtures import images, left_press, plain_text, svg_of  # noqa: E402


def flush(app):
    for _ in range(6):
        app.processEvents()


class ViewerColorsUnitTests(unittest.TestCase):
    """Authoritative Light/Dark palette, validation, normalization, and resolution."""

    def tearDown(self):
        set_theme_color(DEFAULT_THEME_COLOR, high_contrast=False, dark=False)

    def test_palette_and_setting_lists_match_specification(self):
        self.assertEqual(AUTO_COLOR, "auto")
        self.assertEqual(FIXED_DEFAULT_NODE_BOUNDARY_COLOR, "#09090b")
        expected_light = {
            "BACKGROUND_COLOR": "#ffffff",
            "TEXT_COLOR": "#52525b",
            "EDGE_COLOR": "#000000",
            "INITIAL_NODE_COLOR": "#4488ff",
            "HOVER_COLOR": "#ffaa00",
            "CONNECTED_NODE_COLOR": "#ff0000",
        }
        expected_dark = {
            "BACKGROUND_COLOR": "#111113",
            "TEXT_COLOR": "#a1a1aa",
            "EDGE_COLOR": "#d4d4d8",
            "INITIAL_NODE_COLOR": "#60a5fa",
            "HOVER_COLOR": "#fbbf24",
            "CONNECTED_NODE_COLOR": "#f87171",
        }
        self.assertEqual(AUTO_VIEWER_COLORS["light"], expected_light)
        self.assertEqual(AUTO_VIEWER_COLORS["dark"], expected_dark)
        self.assertEqual(AUTO_COLOR_SETTINGS, tuple(expected_light))
        self.assertNotIn("NODE_BOUNDARY_COLOR", AUTO_COLOR_SETTINGS)
        self.assertEqual(VIEWER_COLOR_SETTINGS, (*AUTO_COLOR_SETTINGS, "NODE_BOUNDARY_COLOR"))

    def test_supports_auto_color_and_auto_color_pair(self):
        for key in AUTO_COLOR_SETTINGS:
            with self.subTest(key=key):
                self.assertTrue(supports_auto_color(key))
                self.assertEqual(
                    auto_color_pair(key),
                    (AUTO_VIEWER_COLORS["light"][key], AUTO_VIEWER_COLORS["dark"][key]),
                )
        for key in ("NODE_BOUNDARY_COLOR", "UNKNOWN_COLOR", ""):
            with self.subTest(key=key):
                self.assertFalse(supports_auto_color(key))
                self.assertIsNone(auto_color_pair(key))

    def test_is_auto_color_and_normalize_color_setting(self):
        for spelling in ("auto", "Auto", "AUTO", "  aUtO  "):
            self.assertTrue(is_auto_color(spelling), spelling)
            self.assertEqual(normalize_color_setting(spelling), "auto")
            for key in AUTO_COLOR_SETTINGS:
                self.assertEqual(normalize_color_setting(spelling, key=key), "auto")
        # NODE_BOUNDARY_COLOR does not support "auto": never folded to canonical AUTO_COLOR.
        self.assertEqual(normalize_color_setting("  Auto  ", key="NODE_BOUNDARY_COLOR"), "Auto")
        self.assertEqual(normalize_color_setting(" #4488ff ", key="INITIAL_NODE_COLOR"), "#4488ff")
        self.assertEqual(normalize_color_setting("grey", key="TEXT_COLOR"), "grey")
        self.assertEqual(normalize_color_setting(None), "")
        for non_auto in ("", "   ", "#ffffff", "automatic", None, 0, ["auto"], True):
            self.assertFalse(is_auto_color(non_auto), repr(non_auto))

    def test_is_valid_viewer_color_enforces_auto_support_and_string_type(self):
        for key in AUTO_COLOR_SETTINGS:
            for spelling in ("auto", "Auto", " AUTO "):
                self.assertTrue(is_valid_viewer_color(spelling, key=key), (key, spelling))
        self.assertTrue(is_valid_viewer_color("Auto"))
        self.assertFalse(is_valid_viewer_color("auto", key="NODE_BOUNDARY_COLOR"))
        self.assertFalse(is_valid_viewer_color("Auto", key="NODE_BOUNDARY_COLOR"))
        self.assertTrue(is_valid_viewer_color("#09090b", key="NODE_BOUNDARY_COLOR"))
        for valid in ("#ffffff", "#09090b", "#4488ff", "#000000ff", "grey", "red", " #123456 "):
            self.assertTrue(is_valid_viewer_color(valid), repr(valid))
        for invalid in ("", "   ", "not-a-color", None, 123, 0.5, (1.0, 0.0, 0.0), [0, 0, 0], True):
            self.assertFalse(is_valid_viewer_color(invalid), repr(invalid))

    def test_resolve_viewer_color_auto_light_and_dark_and_fixed_overrides(self):
        for key in AUTO_COLOR_SETTINGS:
            for spelling in ("auto", "Auto", " AUTO "):
                with self.subTest(key=key, spelling=spelling):
                    self.assertEqual(
                        resolve_viewer_color(key, spelling, dark=False),
                        AUTO_VIEWER_COLORS["light"][key],
                    )
                    self.assertEqual(
                        resolve_viewer_color(key, spelling, dark=True),
                        AUTO_VIEWER_COLORS["dark"][key],
                    )
            # Fixed user overrides remain identical across Light and Dark modes.
            for fixed in ("#336699", "#000000", "grey"):
                self.assertEqual(resolve_viewer_color(key, fixed, dark=False), fixed)
                self.assertEqual(resolve_viewer_color(key, fixed, dark=True), fixed)

        # NODE_BOUNDARY_COLOR: fixed #09090b across Light and Dark; rejects "auto" cleanly.
        for raw in (None, "", "auto", "Auto", "invalid-color"):
            cfg = SimpleNamespace(NODE_BOUNDARY_COLOR=raw) if raw is not None else SimpleNamespace()
            self.assertEqual(
                resolve_viewer_color("NODE_BOUNDARY_COLOR", raw, cfg_module=cfg, dark=False),
                "#09090b",
            )
            self.assertEqual(
                resolve_viewer_color("NODE_BOUNDARY_COLOR", raw, cfg_module=cfg, dark=True),
                "#09090b",
            )
        self.assertEqual(resolve_viewer_color("NODE_BOUNDARY_COLOR", "#000000", dark=False), "#000000")
        self.assertEqual(resolve_viewer_color("NODE_BOUNDARY_COLOR", "#000000", dark=True), "#000000")

    def test_resolve_viewer_color_reads_cfg_module_and_studio_theme_and_fallback(self):
        cfg = SimpleNamespace(
            BACKGROUND_COLOR="auto",
            EDGE_COLOR="#224466",
            NODE_BOUNDARY_COLOR="#09090b",
        )
        set_theme_color(DEFAULT_THEME_COLOR, dark=False)
        self.assertEqual(resolve_viewer_color("BACKGROUND_COLOR", cfg_module=cfg), "#ffffff")
        self.assertEqual(resolve_viewer_color("EDGE_COLOR", cfg_module=cfg), "#224466")
        self.assertEqual(resolve_viewer_color("NODE_BOUNDARY_COLOR", cfg_module=cfg), "#09090b")

        set_theme_color(DEFAULT_THEME_COLOR, dark=True)
        self.assertEqual(resolve_viewer_color("BACKGROUND_COLOR", cfg_module=cfg), "#111113")
        self.assertEqual(resolve_viewer_color("EDGE_COLOR", cfg_module=cfg), "#224466")
        self.assertEqual(resolve_viewer_color("NODE_BOUNDARY_COLOR", cfg_module=cfg), "#09090b")

        # Explicit fallback applies when raw_value is missing or invalid.
        self.assertEqual(
            resolve_viewer_color("BACKGROUND_COLOR", "not-a-color", dark=True, fallback="#abcdef"),
            "#abcdef",
        )
        self.assertEqual(
            resolve_viewer_color("NODE_BOUNDARY_COLOR", "auto", dark=True, fallback="#112233"),
            "#112233",
        )


class ViewerStateColorDefaultsAndValidationTests(unittest.TestCase):
    """Viewer_State defaults, backwards-compatible decoding, and color validation."""

    FLAT = {
        "TARGET_CACHE_PATH": "",
        "NODE_FASTA_FILE": "set.fasta",
        "INPUT_HDF5": "network.h5",
        "MSA_FILE": "",
        "UMAP_MODE": False,
        "SIMILARITY_THRESHOLD": 0.1,
        "TOP_EDGE_PERCENT": None,
    }

    def test_visual_profile_defaults_use_auto_and_fixed_zinc_boundary(self):
        for key in AUTO_COLOR_SETTINGS:
            self.assertEqual(VISUAL_PROFILE_DEFAULTS[key], "auto", key)
            self.assertEqual(DEFAULTS[key], "auto", key)
        self.assertEqual(VISUAL_PROFILE_DEFAULTS["NODE_BOUNDARY_COLOR"], "#09090b")
        self.assertEqual(DEFAULTS["NODE_BOUNDARY_COLOR"], "#09090b")

    def test_documents_exported_before_background_color_still_decode(self):
        self.assertIn("BACKGROUND_COLOR", optional_keys("viewer"))
        doc = encode_document("viewer", DEFAULTS)
        self.assertEqual(doc["visualization"]["BACKGROUND_COLOR"], "auto")
        del doc["visualization"]["BACKGROUND_COLOR"]
        decoded = decode_document(doc, "viewer")
        self.assertEqual(decoded["BACKGROUND_COLOR"], "auto")

    def test_normalize_viewer_settings_validates_auto_preserves_literals_and_rejects_boundary_auto(self):
        with tempfile.TemporaryDirectory() as folder:
            # Defaults validate cleanly.
            defaults = normalize_viewer_settings(self.FLAT, folder, require_cache=False)
            for key in AUTO_COLOR_SETTINGS:
                self.assertEqual(defaults[key], "auto", key)
            self.assertEqual(defaults["NODE_BOUNDARY_COLOR"], "#09090b")

            # Case-insensitive "Auto" normalizes to "auto" for all 6 auto-capable settings.
            mixed = {**self.FLAT, **{key: " Auto " for key in AUTO_COLOR_SETTINGS}}
            normalized = normalize_viewer_settings(mixed, folder, require_cache=False)
            for key in AUTO_COLOR_SETTINGS:
                self.assertEqual(normalized[key], "auto", key)

            # Existing saved literal colors are preserved untouched (no auto migration).
            legacy_literals = {
                **self.FLAT,
                "BACKGROUND_COLOR": "#ffffff",
                "TEXT_COLOR": "grey",
                "EDGE_COLOR": "#000000",
                "INITIAL_NODE_COLOR": "#4488ff",
                "HOVER_COLOR": "#ffaa00",
                "CONNECTED_NODE_COLOR": "#ff0000",
                "NODE_BOUNDARY_COLOR": "#000000",
            }
            kept = normalize_viewer_settings(legacy_literals, folder, require_cache=False)
            for key in VIEWER_COLOR_SETTINGS:
                self.assertEqual(kept[key], legacy_literals[key], key)

            # NODE_BOUNDARY_COLOR rejects "auto".
            for spelling in ("auto", "Auto", "AUTO"):
                with self.subTest(spelling=spelling):
                    with self.assertRaisesRegex(ViewerSettingsError, "NODE_BOUNDARY_COLOR: invalid color."):
                        normalize_viewer_settings(
                            {**self.FLAT, "NODE_BOUNDARY_COLOR": spelling},
                            folder,
                            require_cache=False,
                        )

            # Invalid color string still fails cleanly.
            with self.assertRaisesRegex(ViewerSettingsError, "BACKGROUND_COLOR: invalid color."):
                normalize_viewer_settings(
                    {**self.FLAT, "BACKGROUND_COLOR": "not-a-color"},
                    folder,
                    require_cache=False,
                )


class ConfigGUIColorAndDarkModeTests(unittest.TestCase):
    """ConfigGUI 'auto' split-swatch UX, BACKGROUND_COLOR field, profile validation, and Dark Mode."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.namespace = load_config_namespace()
        cls.namespace["configure_qt_application_fonts"](cls.app)
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self._tracked = []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = Path(folder.name) / "app_settings.json"
        patcher = mock.patch.dict(os.environ, {"SSN_APP_SETTINGS_PATH": str(self.settings)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(apply_studio_theme, self.app, DEFAULT_THEME_COLOR, high_contrast=False, dark=False)
        self.addCleanup(self._reset_color_scheme_tracking)
        self._reset_color_scheme_tracking()

    def _reset_color_scheme_tracking(self):
        Desktop_App.sync_app_color_scheme(self.app, "system")
        Desktop_App._applied_color_scheme_override = None
        Desktop_App._applied_color_scheme_app = None
        Desktop_App._cached_os_prefers_dark = None

    def tearDown(self):
        for window in reversed(self._tracked):
            try:
                window.close()
                window.deleteLater()
            except RuntimeError:
                pass
        flush(self.app)

    def track(self, window):
        if window not in self._tracked:
            self._tracked.append(window)
        return window

    def open_config(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        window = self.track(open_config_window(self.namespace["ConfigGUI"], folder.name))
        window.show()
        flush(self.app)
        return window

    def test_module_defaults_and_no_forced_mac_light_theme(self):
        source = (SRC / "EMAPSSN_Config.py").read_text(encoding="utf-8")
        self.assertNotIn("QT_MAC_WANTS_LIGHT_THEME", source)
        for key in AUTO_COLOR_SETTINGS:
            self.assertEqual(self.namespace[key], "auto", key)
        self.assertEqual(self.namespace["NODE_BOUNDARY_COLOR"], "#09090b")

    def test_background_color_field_split_swatches_and_auto_picker_wiring(self):
        window = self.open_config()
        window.resize(1750, 900)
        window.main_split.setSizes([1300, 420])
        window.tabs.setCurrentIndex(2)
        flush(self.app)

        # BACKGROUND_COLOR is the first color field in the Visual Effects color grid.
        self.assertIn("BACKGROUND_COLOR", window.inputs)
        self.assertEqual(window.labels["BACKGROUND_COLOR"].text(), "Background Color:")
        bg_y = window.labels["BACKGROUND_COLOR"].mapTo(window, QPoint(0, 0)).y()
        text_y = window.labels["TEXT_COLOR"].mapTo(window, QPoint(0, 0)).y()
        init_y = window.labels["INITIAL_NODE_COLOR"].mapTo(window, QPoint(0, 0)).y()
        self.assertEqual(bg_y, text_y)
        self.assertLess(bg_y, init_y)

        # All 6 auto-capable fields start at "auto" with split swatches and Auto picker buttons.
        for key in AUTO_COLOR_SETTINGS:
            with self.subTest(key=key):
                field = window.inputs[key]
                swatch = window.color_swatches[key]
                light_hex, dark_hex = auto_color_pair(key)
                self.assertEqual(field.text(), "auto")
                self.assertFalse(swatch.pixmap().isNull())
                self.assertEqual(swatch.toolTip(), f"Auto (Light: {light_hex}, Dark: {dark_hex})")

                pick_btn = next(
                    child for child in field.parentWidget().findChildren(QPushButton)
                    if child.objectName() == "colorPickButton"
                )
                self.assertEqual(pick_btn.text(), "")
                self.assertFalse(pick_btn.icon().isNull())
                self.assertEqual(pick_btn.toolTip(), "Pick color")
                pick_btn.click()
                flush(self.app)
                picker = window.color_picker
                self.assertIsNotNone(picker.auto_button)
                self.assertTrue(picker.is_auto())
                picker.close()
                flush(self.app)

                # Typing a fixed color replaces the split swatch with a solid swatch.
                field.setText("#336699")
                flush(self.app)
                self.assertTrue(swatch.pixmap().isNull())
                self.assertIn("background-color: #336699", swatch.styleSheet())
                self.assertEqual(swatch.toolTip(), "#336699")

                # Re-opening picker and clicking Auto restores "auto" and the split swatch.
                pick_btn.click()
                flush(self.app)
                window.color_picker.auto_button.click()
                flush(self.app)
                self.assertEqual(field.text(), "auto")
                self.assertFalse(swatch.pixmap().isNull())

        # NODE_BOUNDARY_COLOR is fixed at #09090b and has NO Auto option in its picker.
        boundary_field = window.inputs["NODE_BOUNDARY_COLOR"]
        boundary_swatch = window.color_swatches["NODE_BOUNDARY_COLOR"]
        self.assertEqual(boundary_field.text(), "#09090b")
        self.assertTrue(boundary_swatch.pixmap().isNull())
        self.assertIn("background-color: #09090b", boundary_swatch.styleSheet())
        boundary_pick = next(
            child for child in boundary_field.parentWidget().findChildren(QPushButton)
            if child.objectName() == "colorPickButton"
        )
        self.assertEqual(boundary_pick.text(), "")
        self.assertFalse(boundary_pick.icon().isNull())
        boundary_pick.click()
        flush(self.app)
        self.assertIsNone(window.color_picker.auto_button)
        window.color_picker.close()

    def test_profile_normalization_and_live_tip_note_for_auto_colors(self):
        window = self.open_config()
        normalized = window._normalize_profile_data(
            "visual_effects",
            {"BACKGROUND_COLOR": " Auto ", "EDGE_COLOR": "AUTO", "TEXT_COLOR": "grey"},
        )
        self.assertEqual(normalized["BACKGROUND_COLOR"], "auto")
        self.assertEqual(normalized["EDGE_COLOR"], "auto")
        self.assertEqual(normalized["TEXT_COLOR"], "grey")
        self.assertEqual(normalized["NODE_BOUNDARY_COLOR"], "#09090b")

        with self.assertRaisesRegex(ValueError, "invalid color value for NODE_BOUNDARY_COLOR: auto"):
            window._normalize_profile_data("visual_effects", {"NODE_BOUNDARY_COLOR": "auto"})

        # Live tip preview note for "auto" shows Light & Dark hex codes + active-mode swatch.
        self.app.sendEvent(window.labels["EDGE_COLOR"], left_press())
        flush(self.app)
        tip_text = plain_text(window.tip_panel.text())
        self.assertIn("Auto — Light: #000000, Dark: #d4d4d8", tip_text)
        self.assertTrue(any('fill="#000000"' in svg_of(name) for name in images(window.tip_panel.text())))

        # NODE_BOUNDARY_COLOR with "auto" produces no live swatch note.
        window.inputs["NODE_BOUNDARY_COLOR"].setText("auto")
        self.app.sendEvent(window.labels["NODE_BOUNDARY_COLOR"], left_press())
        flush(self.app)
        self.assertEqual(images(window.tip_panel.text()), [])

    def test_config_gui_appearance_switch_dark_mode_and_live_os_watcher(self):
        window = self.open_config()
        self.assertIsInstance(window.appearance_switch, AppearanceButton)
        self.assertEqual(window.appearance_switch.mode(), "system")
        self.assertFalse(is_dark())

        # AppearanceButton sits between language_selector and contrast_switch.
        def left(widget):
            return widget.mapTo(window, QPoint(0, 0)).x()

        self.assertGreater(
            left(window.appearance_switch),
            left(window.language_selector) + window.language_selector.width(),
        )
        self.assertGreater(
            left(window.contrast_switch),
            left(window.appearance_switch) + window.appearance_switch.width(),
        )

        # Switch to Dark Mode live in place via choose_appearance_mode; unsaved fields stay intact.
        redrawn_before = list(Desktop_App._redrawn_windows)
        window.tabs.setCurrentIndex(2)
        window.inputs["BACKGROUND_COLOR"].setText("#202024")
        window.inputs["ALIGNMENT_REFERENCE"].setText("REF_DARK")
        dark_window = choose_appearance_mode(window, "dark")
        flush(self.app)
        self.assertIs(dark_window, window)
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(window.isVisible())
        self.assertTrue(is_dark())
        self.assertEqual(read_app_settings()[APPEARANCE_MODE_SETTING], "dark")
        self.assertEqual(dark_window.appearance_switch.mode(), "dark")
        self.assertEqual(dark_window.appearance_switch.icon_name(), "moon")
        self.assertIn(NEUTRAL_SHADES["dark"]["window"], self.app.styleSheet())
        self.assertEqual(dark_window.inputs["BACKGROUND_COLOR"].text(), "#202024")
        self.assertEqual(dark_window.inputs["ALIGNMENT_REFERENCE"].text(), "REF_DARK")
        self.assertIn("background-color: #202024", dark_window.color_swatches["BACKGROUND_COLOR"].styleSheet())
        self.assertIn(
            NEUTRAL_SHADES["dark"]["field_border"],
            dark_window.color_swatches["BACKGROUND_COLOR"].styleSheet(),
        )
        # Live tip note for an "auto" field in Dark Mode uses the dark resolved swatch (#d4d4d8).
        self.app.sendEvent(dark_window.labels["EDGE_COLOR"], left_press())
        flush(self.app)
        self.assertTrue(
            any('fill="#d4d4d8"' in svg_of(name) for name in images(dark_window.tip_panel.text()))
        )

        # Same mode needs no redraw.
        self.assertIs(dark_window.switch_appearance_mode("dark"), dark_window)

        # Switch back to Light Mode in place.
        light_window = choose_appearance_mode(dark_window, "light")
        flush(self.app)
        self.assertIs(light_window, window)
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(window.isVisible())
        self.assertFalse(is_dark())
        self.assertEqual(light_window.appearance_switch.mode(), "light")
        self.assertEqual(light_window.appearance_switch.icon_name(), "sun")
        self.assertEqual(light_window.inputs["BACKGROUND_COLOR"].text(), "#202024")

        # Live OS transition while APPEARANCE_MODE == "system" updates ConfigGUI into Dark Mode in place.
        sys_window = choose_appearance_mode(light_window, "system")
        flush(self.app)
        self.assertIs(sys_window, window)
        self.assertEqual(sys_window.appearance_switch.mode(), "system")
        self.assertFalse(is_dark())
        sys_window._appearance_watcher._handle_scheme_changed(Qt.ColorScheme.Dark)
        flush(self.app)
        self.assertEqual(Desktop_App._redrawn_windows, redrawn_before)
        self.assertTrue(sys_window.isVisible())
        self.assertTrue(is_dark())
        self.assertEqual(sys_window.appearance_switch.mode(), "system")
        self.assertEqual(sys_window.appearance_switch.icon_name(), "moon")

    def test_config_gui_appearance_popup_preserves_os_system_label_under_manual_override(self):
        class Qt68Hints:
            def __init__(self, os_scheme):
                self._os_scheme = os_scheme
                self._override = None

            def colorScheme(self):
                return self._override if self._override is not None else self._os_scheme

            def setColorScheme(self, scheme):
                self._override = None if scheme == Qt.ColorScheme.Unknown else scheme

            def unsetColorScheme(self):
                self._override = None

        # OS = Light: switching ConfigGUI to manual Dark must keep "System (Light)" + sun in the popup.
        light_hints = Qt68Hints(Qt.ColorScheme.Light)
        with mock.patch.object(self.app, "styleHints", return_value=light_hints):
            Desktop_App.sync_app_color_scheme(self.app, "system")
            window = self.open_config()
            self.assertFalse(is_dark())

            choose_appearance_mode(window, "dark")
            flush(self.app)
            self.assertEqual(light_hints.colorScheme(), Qt.ColorScheme.Dark)
            self.assertTrue(is_dark())
            popup = window.appearance_switch.open_menu()
            flush(self.app)
            self.assertEqual(popup._labels[0], "System (Light)")
            self.assertEqual(popup._row_icon_name("system"), "sun")
            popup.close()

            # Returning to "system" unsets the manual override and restores Light mode cleanly.
            choose_appearance_mode(window, "system")
            flush(self.app)
            self.assertFalse(is_dark())
            self.assertEqual(window.appearance_switch.mode(), "system")
            self.assertEqual(window.appearance_switch.icon_name(), "sun")
            self.assertEqual(window.appearance_switch.toolTip(), "Appearance: System (Light)")

        # OS = Dark: switching ConfigGUI to manual Light must keep "System (Dark)" + moon in the popup.
        dark_hints = Qt68Hints(Qt.ColorScheme.Dark)
        with mock.patch.object(self.app, "styleHints", return_value=dark_hints):
            Desktop_App.sync_app_color_scheme(self.app, "system")
            choose_appearance_mode(window, "system")
            flush(self.app)
            self.assertTrue(is_dark())

            choose_appearance_mode(window, "light")
            flush(self.app)
            self.assertEqual(dark_hints.colorScheme(), Qt.ColorScheme.Light)
            self.assertFalse(is_dark())
            popup = window.appearance_switch.open_menu()
            flush(self.app)
            self.assertEqual(popup._labels[0], "System (Dark)")
            self.assertEqual(popup._row_icon_name("system"), "moon")
            popup.close()


if __name__ == "__main__":
    unittest.main()
