# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Viewer's widgets (desktop.Viewer_Widgets): its info card and the
info button that opens it, the Console button beside that, and the Zoom and threshold boxes.

The Viewer lists its mouse and keyboard actions in one translated text for a
physics (SSN) layout, and in another for a manifold (UMAP or PaCMAP) layout, where
nothing moves. The card shows the session (the counts, and each input file as a read-only path;
the sequence set, network and layout cache are fixed, the alignment and
embedding have a pick button that types their command), then reads that text, as shipped in English
and in Chinese, into key caps beside what each action does, on a light tint
of the theme colour. It is a child of the canvas: it closes only by its
cross or the button, takes no mouse event from the canvas and none of its
own to the canvas, and never takes the keyboard. The Zoom box shows the view's
zoom as a percentage, steps it by a factor, as the wheel zooms (a bigger
percentage is closer), and reports only what the user set. The threshold box's step comes from the range of the scores, and
each of its numbers is a position of the threshold slider.
"""

import ast
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ElementTree

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import (  # noqa: E402
    QCoreApplication, QKeyCombination, QPoint, QPointF, QRect, QSize, Qt, QTranslator,
)
from PySide6.QtGui import (  # noqa: E402
    QColor, QContextMenuEvent, QFontMetrics, QGuiApplication, QImage, QKeySequence, QPainter, QRegion, QShortcut,
    QWheelEvent,
)
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QDoubleSpinBox, QLabel, QPushButton, QStyle, QStyleOptionButton, QWidget,
)

from desktop.Desktop_App import clipped_button_text  # noqa: E402
from desktop.Studio_Theme import TOKENS, key_cap_qss, studio_icon  # noqa: E402
from desktop.Viewer_Widgets import (  # noqa: E402
    FIXED_NOTE,
    HIDDEN_COUNT_MIN_WIDTH,
    HIDDEN_ICON_GAP,
    HIDDEN_ICON_SIZE,
    HIDDEN_LABEL_GAP,
    PERCENT_READOUT_SAMPLES,
    PICK_TOOLTIPS,
    SESSION_FILES,
    ConsoleButton,
    ControlsButton,
    ControlsCard,
    CutoffModeButton,
    HiddenNodesOverlay,
    PathField,
    SLIDER_BOX_HEIGHT,
    THRESHOLD_READOUT_GAP,
    THRESHOLD_STEPS,
    ThresholdDragReadout,
    ThresholdSpinBox,
    ZOOM_ICON_GAP,
    ZOOM_ICON_SIZE,
    ZOOM_LABEL_GAP,
    ZOOM_ROOM,
    ZOOM_STEP,
    ZOOM_UNIT_GAP,
    ZoomBox,
    ZoomSpinBox,
    controls_rows,
    display_path,
    format_edge_percent,
    score_readout_samples,
    score_scale_decimals,
    shown_zoom,
    split_hidden_nodes_text,
    zoom_decimals,
)
from desktop.Viewer_State import alias_form  # noqa: E402
from tests.theme_fixture import (  # noqa: E402
    _apply_theme_if_needed,
    apply_theme_for_class,
    destroy_widget,
    flush_qt_widgets,
)
from tests.viewer_fixtures import (  # noqa: E402
    MANIFOLD_NOTE,
    RecordingCanvas,
    chinese_actions,
    flush,
    shipped_actions,
)
from utilities import Help_Pages  # noqa: E402

VIEWER = SRC / "EMAPSSN_Viewer.py"
ZH_CATALOG = SRC / "resources" / "languages" / "zh_CN" / "emapssn_zh_CN.ts"


class ControlsRowsTests(unittest.TestCase):
    def test_the_shipped_actions_read_as_keys_and_what_they_do(self):
        rows = controls_rows(shipped_actions())
        self.assertEqual(rows, [
            (["ENTER"], "Command"),
            (["LeftClick"], "Highlight"),
            (["LeftClick", "Drag"], "Pan"),
            (["LeftClick", "Shift"], "Copy Node Header"),
            (["LeftDoubleClick", "Shift"], "Copy Node Sequence"),
            (["RightClick"], "Select/Clear"),
            (["RightClick", "Shift"], "Add/Remove Nodes"),
            (["RightClick", "Drag"], "GroupSelect/MoveNodes"),
            (["RightClick", "Drag", "Shift"], "Move Straight (45° Steps)"),
            (["RightClick", "Drag", "Scroll"], "Rotate Around Grab Point"),
            (["RightClick", "Drag", "Ctrl"], "Rotate Nodes (Shift: 15° Steps)"),
            (["Scroll"], "Zoom"),
            (["Scroll", "Ctrl"], "Rotate Around Cursor"),
            (["Esc"], "Cancel Drag"),
        ])

    def test_the_chinese_actions_read_the_same_way(self):
        rows = controls_rows(chinese_actions(shipped_actions()))
        self.assertEqual(len(rows), 14)
        self.assertEqual(rows[0], (["回车"], "命令"))
        self.assertEqual(rows[3][0], ["左键", "Shift"])
        self.assertTrue(all(keys and description for keys, description in rows), rows)

    def test_a_manifold_layout_lists_only_what_works_there(self):
        rows = controls_rows(shipped_actions(manifold=True))
        self.assertEqual(rows, [
            (["ENTER"], "Command"),
            (["LeftClick"], "Highlight"),
            (["LeftClick", "Drag"], "Pan"),
            (["LeftClick", "Shift"], "Copy Node Header"),
            (["LeftDoubleClick", "Shift"], "Copy Node Sequence"),
            (["RightClick"], "Select/Clear"),
            (["RightClick", "Shift"], "Add/Remove Nodes"),
            (["RightClick", "Drag"], "GroupSelect"),
            (["Scroll"], "Zoom"),
            (["Esc"], "Cancel Drag"),
            ([], MANIFOLD_NOTE),
        ])

    def test_the_manifold_list_is_the_physics_list_without_what_moves_nodes(self):
        physics = controls_rows(shipped_actions())
        manifold = controls_rows(shipped_actions(manifold=True))
        # The same rows, in the same order, but for the five that move or turn nodes, GroupSelect
        # alone, and the note at the end.
        moving = {"Move Straight (45° Steps)", "Rotate Around Grab Point", "Rotate Nodes (Shift: 15° Steps)",
                  "Rotate Around Cursor"}
        expected = [(keys, "GroupSelect" if description == "GroupSelect/MoveNodes" else description)
                    for keys, description in physics if description not in moving]
        expected.insert(expected.index((["Esc"], "Cancel Drag")) + 1, ([], MANIFOLD_NOTE))
        self.assertEqual(manifold, expected)

    def test_the_chinese_manifold_actions_are_the_chinese_physics_rows_with_group_select_alone(self):
        physics = controls_rows(chinese_actions(shipped_actions()))
        rows = controls_rows(chinese_actions(shipped_actions(manifold=True)))
        self.assertEqual(len(rows), 11)
        # The physics rows 0 to 6 (to "add or remove nodes"), the box alone, zoom, cancel, and the note.
        self.assertEqual(rows[:7], physics[:7])
        self.assertEqual(rows[7], (physics[7][0], "框选"))
        self.assertEqual(rows[8:10], [physics[11], physics[13]])
        self.assertEqual(rows[10], ([], "节点保持其布局位置"))
        self.assertTrue(all(description for _keys, description in rows), rows)
        self.assertTrue(all(keys for keys, _description in rows[:10]), rows)
        # No Chinese text of what moves or turns nodes is left.
        for _keys, description in rows:
            for moving in ("移动", "旋转", "直线"):
                self.assertNotIn(moving, description)

    def test_an_action_without_keys_is_all_description(self):
        self.assertEqual(controls_rows("[A] One |  | Two words | [B + C] Three"),
                         [(["A"], "One"), ([], "Two words"), (["B", "C"], "Three")])
        self.assertEqual(controls_rows(""), [])


CTRL = Qt.KeyboardModifier.ControlModifier
NO_MODIFIER = Qt.KeyboardModifier.NoModifier


def chords(standard_key):
    """Every key chord the platform binds to a standard key, as (key, modifiers).

    For Copy that is Ctrl+C (Qt's Control is the Command key on macOS), the
    Ctrl+Insert of Windows and Linux, and a Copy key where there is one.
    """
    return [(sequence[0].key(), sequence[0].keyboardModifiers())
            for sequence in QKeySequence.keyBindings(standard_key)]


def chord_name(chord):
    """A key chord as text, for a failure's message."""
    return QKeySequence(QKeyCombination(chord[1], chord[0])).toString()


def send_wheel(widget, delta=-120, position=None):
    """A wheel turn over widget, delivered as the application does."""
    point = QPointF(widget.rect().center() if position is None else position)
    event = QWheelEvent(point, QPointF(widget.mapToGlobal(point.toPoint())), QPoint(0, 0), QPoint(0, delta),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


def send_context_menu(widget):
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, widget.rect().center(),
                              widget.mapToGlobal(widget.rect().center()))
    QApplication.sendEvent(widget, event)


class DisplayPathTests(unittest.TestCase):
    def test_an_empty_setting_is_no_path_and_any_other_is_absolute_and_normalised(self):
        for empty in (None, "", "   ", "None", " None "):
            self.assertEqual(display_path(empty), "", repr(empty))
        self.assertEqual(display_path("a/b/../c.h5"), os.path.abspath("a/c.h5"))
        absolute = os.path.join(os.path.abspath(os.sep), "data", "x", "..", "set.fasta")
        self.assertEqual(display_path(absolute), os.path.join(os.path.abspath(os.sep), "data", "set.fasta"))


class ControlsCardTests(unittest.TestCase):
    """The session and controls card, a child of the canvas it sits on."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        # The project's folders, as the Config lays them out.
        self.files = {
            "node_fasta": self.root / "Input_Files" / "Sequence_Sets" / "set.fasta",
            "network_hdf5": self.root / "Input_Files" / "Networks_EValues" / "network.h5",
            "msa": self.root / "Input_Files" / "Multiple_Alignments" / "aln.fasta",
            "embedding": self.root / "Embeddings" / "embed.h5",
            "layout_cache": self.root / "Cache_Files" / "Saved_Layouts" / "cache" / "version_00.h5",
        }
        for path in self.files.values():
            path.parent.mkdir(parents=True)
            path.write_text("x")
        self.cache_folder = self.files["layout_cache"].parent
        self.info = {
            "node_count": 1234, "visible_node_count": 1200,
            "edge_count": 98765432, "shown_edge_count": 345678,
            "inputs": {key: str(path) for key, path in self.files.items()},
            "directories": {"INPUT_FILE_DIR": str(self.root / "Input_Files"),
                            "CACHE_FILE_DIR": str(self.root / "Cache_Files"),
                            "ANALYSIS_RESULT_DIR": str(self.root / "Analysis_Results"),
                            "EMBED_DIR": str(self.root / "Embeddings")},
            "project_root": str(self.root),
        }
        self.aliased = {
            "node_fasta": "$input_file$/Sequence_Sets/set.fasta",
            "network_hdf5": "$input_file$/Networks_EValues/network.h5",
            "msa": "$input_file$/Multiple_Alignments/aln.fasta",
            "embedding": "$embedding$/embed.h5",
            "layout_cache": "$cache_file$/Saved_Layouts/cache/version_00.h5",
        }
        self.session_calls = 0
        self.area = None
        # Whether the Viewer's command line is being typed in, which the card asks when a key comes.
        self.command_line_open = False
        # What the pick buttons type; no test runs a command or opens a dialog.
        self.command = mock.Mock()
        # No click in these tests may open a real browser.
        patcher = mock.patch("desktop.Viewer_Widgets.Desktop_Open")
        self.services = patcher.start()
        self.addCleanup(patcher.stop)
        # Clear of the screen's left edge, and wide enough for the card in the offscreen platform's large
        # font, where the counts line alone is 700 px. Tall enough, too, for the whole card above its button in
        # any font (it is over 700 px high in that one): a card that does not fit is held to its room and scrolls.
        self.host = RecordingCanvas()
        self.addCleanup(destroy_widget, self.host, self.app)
        self.host.setGeometry(10, 0, 1000, 1000)
        self.button = ControlsButton(
            "Session and controls", shipped_actions(), self.host, host=self.host, session=self.read_session,
            controls_title="Mouse and keyboard controls", area=lambda: self.area or self.host.rect().adjusted(8, 8, -8, -8),
            command=self.command, command_line_open=lambda: self.command_line_open)
        self.button.move(20, 940)
        self.host.show()
        flush(self.app)

    def read_session(self):
        self.session_calls += 1
        return self.info

    @staticmethod
    def tip(key, path):
        """A path field's tooltip: the full path, and after it for a fixed file the note that it is."""
        return path if key in PICK_TOOLTIPS else path + "\n" + FIXED_NOTE

    def open_card(self):
        card = self.button.toggle_card()
        flush(self.app)
        self.assertTrue(card.isVisible())
        return card

    def card_rect_in_host(self, card):
        return card.card_rect().translated(card.pos().toPointF())

    def select_in(self, field):
        """Select in a field with the mouse, as a user does: press near its start, drag to its end, release."""
        from PySide6.QtGui import QCursor

        self.addCleanup(QCursor.setPos, QCursor.pos())
        y = field.height() // 2
        QTest.mousePress(field, Qt.MouseButton.LeftButton, pos=QPoint(10, y))
        QTest.mouseMove(field, QPoint(field.width() - 10, y))
        QTest.mouseRelease(field, Qt.MouseButton.LeftButton, pos=QPoint(field.width() - 10, y))
        self.assertTrue(field.hasSelectedText())

    def press(self, key, modifiers=NO_MODIFIER):
        """A key press as the keyboard delivers it, to the canvas that has the keyboard; returns the keys the canvas saw.

        Not to a field: no field has the keyboard, and a key sent straight to
        one is copied by the field itself, however the card is wired.
        """
        self.host.keys.clear()
        QTest.keyClick(self.host, key, modifiers)
        return list(self.host.keys)

    def test_the_button_names_the_card_and_leaves_the_keyboard_with_the_canvas(self):
        self.assertEqual(self.button.toolTip(), "Session and controls")
        self.assertEqual(self.button.accessibleName(), "Session and controls")
        self.assertEqual(self.button.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertFalse(self.button.icon().isNull())
        self.assertEqual(self.button.size(), QSize(ControlsButton.SIZE, ControlsButton.SIZE))

    def test_the_key_caps_take_their_look_from_the_shared_key_cap_definition(self):
        # The tip panel draws its code chips from the same definition: one look for both.
        card = self.open_card()
        self.assertIn(f"QLabel#controlsKey {{ {key_cap_qss(TOKENS)} }}", card.styleSheet())
        self.assertIn("border-radius: 5px; padding: 0px 6px;", key_cap_qss(TOKENS))
        self.assertIn(f"border-bottom: 2px solid {TOKENS['field_border_hover']}", key_cap_qss(TOKENS))

    def test_each_base_folder_writes_its_files_with_its_alias_and_the_rest_by_the_root_or_in_full(self):
        elsewhere = self.root.parent / "other_project" / "version_00.h5"
        inputs = {
            "node_fasta": self.root / "Input_Files" / "a" / "x.fasta",
            "network_hdf5": self.root / "Cache_Files" / "n.h5",
            "msa": self.root / "Analysis_Results" / "m.fasta",
            "embedding": self.root / "Embeddings" / "e" / "e.h5",
            "layout_cache": self.root / "somewhere" / "version_00.h5",
        }
        self.info["inputs"] = {key: str(path) for key, path in inputs.items()}
        card = self.open_card()
        expected = {
            "node_fasta": "$input_file$/a/x.fasta", "network_hdf5": "$cache_file$/n.h5",
            "msa": "$analysis_result$/m.fasta", "embedding": "$embedding$/e/e.h5",
            "layout_cache": "somewhere/version_00.h5",   # under no base: relative to the project root
        }
        for key, text in expected.items():
            self.assertEqual(card.path_fields[key].text(), text, key)
            # The tooltip is the whole path, always.
            self.assertEqual(card.path_fields[key].toolTip(), self.tip(key, str(inputs[key])), key)
        # Not under the project root either: absolute.
        self.info["inputs"]["layout_cache"] = str(elsewhere)
        card.refresh()
        self.assertEqual(card.path_fields["layout_cache"].text(), str(elsewhere))
        self.assertEqual(card.path_fields["layout_cache"].toolTip(), self.tip("layout_cache", str(elsewhere)))
        # An owner that gives no folders (the card then knows no alias and no root) shows the full paths.
        del self.info["directories"], self.info["project_root"]
        card.refresh()
        for key, path in inputs.items():
            shown = elsewhere if key == "layout_cache" else path
            self.assertEqual(card.path_fields[key].text(), str(shown), key)
        # Missing optional inputs show the muted "None" placeholder with no tooltip and keep their pick button.
        self.info["inputs"].update(msa=None, embedding="")
        card.refresh()
        for key in ("msa", "embedding"):
            field = card.path_fields[key]
            self.assertEqual((field.text(), field.placeholderText(), field.toolTip()), ("", "None", ""), key)
            self.assertTrue(card.pick_buttons[key].isEnabled(), key)

    def test_a_card_in_a_window_not_shown_yet_is_open_all_the_same(self):
        self.host.hide()
        card = self.button.toggle_card()
        self.assertTrue(self.button.card_is_open())
        self.assertFalse(card.isVisible())
        self.assertIsNone(self.button.toggle_card())
        self.assertFalse(self.button.card_is_open())

    def test_a_pick_button_types_its_command_with_no_argument_and_leaves_the_keyboard_with_the_canvas(self):
        card = self.open_card()
        self.host.activateWindow()
        self.host.setFocus()
        flush(self.app)
        has_keyboard = self.host.hasFocus()
        for key, command in (("msa", "alignment"), ("embedding", "embedding")):
            self.command.reset_mock()
            QTest.mouseClick(card.pick_buttons[key], Qt.MouseButton.LeftButton)
            # Exactly the command, nothing after it, as when it is typed alone; once.
            self.command.assert_called_once_with(command)
            self.assertEqual(self.host.seen, [], key)
            self.assertTrue(self.button.card_is_open())
            if has_keyboard:
                self.assertIs(QApplication.focusWidget(), self.host, key)
        # Whatever the platform does with focus, the card gives the keyboard to the canvas once the command has run.
        self.command.reset_mock()
        order = []
        self.command.side_effect = lambda text: order.append("command")
        with mock.patch.object(self.host, "setFocus", side_effect=lambda: order.append("focus")) as set_focus:
            QTest.mouseClick(card.pick_buttons["msa"], Qt.MouseButton.LeftButton)
        set_focus.assert_called_once_with()
        self.assertEqual(order, ["command", "focus"])
        self.command.side_effect = None
        # Only the two files that can be changed have such a command; others, and a card with none, run nothing.
        self.command.reset_mock()
        self.assertFalse(card.pick_file("node_fasta"))
        self.assertFalse(card.pick_file("layout_cache"))
        self.command.assert_not_called()
        self.assertTrue(card.pick_file("msa"))
        self.command.assert_called_once_with("alignment")
        bare = ControlsCard("x", shipped_actions(), parent=self.host, session=self.read_session)
        self.addCleanup(bare.close)
        QTest.mouseClick(bare.pick_buttons["embedding"], Qt.MouseButton.LeftButton)
        self.assertFalse(bare.pick_file("embedding"))
        # The click on the bare card's button ran nothing, and neither reached this card's command.
        self.assertEqual(self.command.call_count, 1)

    def test_the_path_fields_are_read_only_selectable_and_never_take_the_keyboard(self):
        from PySide6.QtGui import QCursor

        self.addCleanup(QCursor.setPos, QCursor.pos())
        card = self.open_card()
        field = card.path_fields["node_fasta"]
        self.assertTrue(field.isReadOnly())
        self.assertEqual(field.focusPolicy(), Qt.FocusPolicy.NoFocus)
        # The mouse selects, though the field has no keyboard focus.
        QTest.mousePress(field, Qt.MouseButton.LeftButton, pos=QPoint(10, field.height() // 2))
        QTest.mouseMove(field, QPoint(field.width() - 10, field.height() // 2))
        QTest.mouseRelease(field, Qt.MouseButton.LeftButton, pos=QPoint(field.width() - 10, field.height() // 2))
        self.assertTrue(field.hasSelectedText())
        # The right-click menu copies it, as in any field.
        QGuiApplication.clipboard().clear()
        send_context_menu(field)
        menu = QApplication.activePopupWidget()
        self.addCleanup(lambda: menu.close() if menu is not None else None)
        self.assertIsNotNone(menu)
        actions = {action.text().replace("&", "").split("\t")[0]: action for action in menu.actions()
                   if action.text()}
        copy = next(action for name, action in actions.items() if name.startswith("Copy"))
        self.assertTrue(copy.isEnabled())
        copy.trigger()
        self.assertEqual(QGuiApplication.clipboard().text(), field.selectedText())
        menu.close()
        # No shortcut is taken from the canvas, whose command line copies its own text with Copy: the card
        # answers the Copy key through the key presses the canvas receives (the tests below).
        self.assertEqual(card.findChildren(QShortcut), [])

    def test_the_copy_keys_copy_the_selection_of_whichever_field_has_it(self):
        card = self.open_card()
        clipboard = QGuiApplication.clipboard()
        copy_chords = chords(QKeySequence.StandardKey.Copy)
        self.assertIn((Qt.Key.Key_C, CTRL), copy_chords)
        command_line = mock.Mock()
        self.host.on_copy = command_line
        for key, _label in SESSION_FILES:
            field = card.path_fields[key]
            for chord in copy_chords:
                with self.subTest(field=key, chord=chord_name(chord)):
                    self.select_in(field)
                    clipboard.setText("before")
                    seen = self.press(*chord)
                    # The selected text, as the right-click menu copies it.
                    self.assertEqual(clipboard.text(), field.selectedText())
                    self.assertNotEqual(clipboard.text(), "before")
                    # The card took the Copy key: it never reached the canvas, so nothing there acted on it.
                    self.assertNotIn(chord[0], seen)
                    command_line.assert_not_called()
                    # The selection stays, as after any copy.
                    self.assertTrue(field.hasSelectedText())

    def test_every_other_key_and_a_copy_with_nothing_selected_go_on_to_the_canvas(self):
        card = self.open_card()
        clipboard = QGuiApplication.clipboard()
        field = card.path_fields["node_fasta"]
        shift = Qt.KeyboardModifier.ShiftModifier
        taken = set(chords(QKeySequence.StandardKey.Copy) + chords(QKeySequence.StandardKey.SelectAll))
        others = [chord for chord in (
            (Qt.Key.Key_Z, CTRL), (Qt.Key.Key_Y, CTRL),                   # undo and redo
            (Qt.Key.Key_Return, NO_MODIFIER), (Qt.Key.Key_Enter, NO_MODIFIER), (Qt.Key.Key_Escape, NO_MODIFIER),
            (Qt.Key.Key_Backspace, NO_MODIFIER), (Qt.Key.Key_Left, NO_MODIFIER), (Qt.Key.Key_Up, NO_MODIFIER),
            (Qt.Key.Key_C, CTRL | shift), (Qt.Key.Key_C, NO_MODIFIER),
            (Qt.Key.Key_A, NO_MODIFIER), (Qt.Key.Key_A, CTRL | shift),
            (Qt.Key.Key_X, CTRL), (Qt.Key.Key_V, CTRL), (Qt.Key.Key_Insert, shift),
        ) if chord not in taken]
        self.assertGreaterEqual(len(others), 12)
        self.select_in(field)
        selected = field.selectedText()
        clipboard.setText("before")
        for key, modifiers in others:
            with self.subTest(key=chord_name((key, modifiers))):
                self.assertIn(key, self.press(key, modifiers))
                self.assertEqual(clipboard.text(), "before")
                self.assertEqual(field.selectedText(), selected)
        # A Copy with nothing selected is the canvas's, as it was before the card could copy: its command line copies.
        field.deselect()
        self.assertIsNone(card.selected_field())
        command_line = mock.Mock()
        self.host.on_copy = command_line
        copy_chords = chords(QKeySequence.StandardKey.Copy)
        for chord in copy_chords:
            self.assertIn(chord[0], self.press(*chord))
        self.assertEqual(command_line.call_count, len(copy_chords))
        self.assertEqual(clipboard.text(), "before")

    def test_while_the_command_line_is_open_copy_and_select_all_stay_the_canvas(self):
        card = self.open_card()
        clipboard = QGuiApplication.clipboard()
        command_line = mock.Mock(side_effect=lambda: clipboard.setText("the command"))
        self.host.on_copy = command_line
        field = card.path_fields["msa"]
        self.select_in(field)
        selected = field.selectedText()
        self.command_line_open = True
        clipboard.setText("before")
        # Copy is the command line's own: it copies the command, and the field's selection is left as it is.
        self.assertIn(Qt.Key.Key_C, self.press(Qt.Key.Key_C, CTRL))
        command_line.assert_called_once_with()
        self.assertEqual(clipboard.text(), "the command")
        self.assertEqual(field.selectedText(), selected)
        # Select All is not taken either, even in a field just clicked in.
        QTest.mouseClick(card.path_fields["network_hdf5"], Qt.MouseButton.LeftButton)
        for chord in chords(QKeySequence.StandardKey.SelectAll):
            self.assertIn(chord[0], self.press(*chord))
        self.assertFalse(card.path_fields["network_hdf5"].hasSelectedText())
        # Once the command line is closed, Copy is the card's again.
        self.command_line_open = False
        command_line.reset_mock()
        clipboard.setText("before")
        self.assertNotIn(Qt.Key.Key_C, self.press(Qt.Key.Key_C, CTRL))
        command_line.assert_not_called()
        self.assertEqual(clipboard.text(), selected)

    def test_select_all_selects_the_field_last_clicked_in_and_copy_then_copies_it(self):
        card = self.open_card()
        clipboard = QGuiApplication.clipboard()
        first, second = card.path_fields["network_hdf5"], card.path_fields["msa"]
        select_all_chords = chords(QKeySequence.StandardKey.SelectAll)
        self.assertIn((Qt.Key.Key_A, CTRL), select_all_chords)
        # No field clicked in yet: Select All has nowhere to go, so it is the canvas's.
        for chord in select_all_chords:
            self.assertIn(chord[0], self.press(*chord))
        self.assertIsNone(card.selected_field())
        for chord in select_all_chords:
            for field, other in ((first, second), (second, first)):
                with self.subTest(chord=chord_name(chord), field=field.text()):
                    self.select_in(other)
                    # A plain click makes it the field Select All works on, and the other's selection stays.
                    QTest.mouseClick(field, Qt.MouseButton.LeftButton)
                    self.assertNotIn(chord[0], self.press(*chord))
                    self.assertEqual(field.selectedText(), field.text())
                    self.assertGreater(len(field.text()), 0)
                    # Only one field shows a selection: the other's went when this one took it.
                    self.assertFalse(other.hasSelectedText())
                    # Copy then takes all of it.
                    clipboard.setText("before")
                    self.press(Qt.Key.Key_C, CTRL)
                    self.assertEqual(clipboard.text(), field.text())
                    field.deselect()
        # A field with no text, the embedding not loaded, has nothing to select: the key goes on.
        self.info["inputs"]["embedding"] = None
        card.refresh()
        empty = card.path_fields["embedding"]
        self.assertEqual(empty.text(), "")
        QTest.mouseClick(empty, Qt.MouseButton.LeftButton)
        for chord in select_all_chords:
            self.assertIn(chord[0], self.press(*chord))
        self.assertIsNone(card.selected_field())

    def test_a_path_too_long_for_its_field_starts_at_its_start_and_scrolls_with_the_wheel(self):
        long_name = "x" * 120 + ".fasta"
        full = self.files["node_fasta"].with_name(long_name)
        self.info["inputs"]["node_fasta"] = str(full)
        card = self.open_card()
        field = card.path_fields["node_fasta"]
        self.assertEqual(field.text(), "$input_file$/Sequence_Sets/" + long_name)
        self.assertEqual(field.toolTip(), self.tip("node_fasta", str(full)))
        # It starts at the start of what it shows, as the Config's fields do, not at the file's name.
        end = len(field.text())
        self.assertEqual((field.cursorPosition(), field._scroll), (0, 0))
        for _ in range(10):
            send_wheel(field, -120)
        self.assertEqual(field._scroll, 10 * PathField.WHEEL_STEP)
        for _ in range(60):
            send_wheel(field, -120)
        self.assertEqual(field._scroll, end)
        for _ in range(60):
            send_wheel(field, 120)
        self.assertEqual(field._scroll, 0)
        self.assertEqual(self.host.seen, [])

    def test_the_cross_and_the_button_close_the_card_and_nothing_else_does(self):
        card = self.open_card()
        QTest.keyClick(card, Qt.Key.Key_Escape)
        QTest.mouseClick(self.host, Qt.MouseButton.LeftButton, pos=QPoint(600, 100))
        flush(self.app)
        self.assertTrue(self.button.card_is_open())
        # The card does not keep the Esc key: it goes on to the canvas, as every key does.
        self.assertEqual(self.host.seen[0], "key")
        QTest.mouseClick(card.close_button, Qt.MouseButton.LeftButton)
        flush(self.app)
        self.assertFalse(self.button.card_is_open())
        # The button opens it, and a second click on the button closes it.
        QTest.mouseClick(self.button, Qt.MouseButton.LeftButton)
        flush(self.app)
        self.assertTrue(self.button.card_is_open())
        QTest.mouseClick(self.button, Qt.MouseButton.LeftButton)
        flush(self.app)
        self.assertFalse(self.button.card_is_open())
        # Only the Esc key and the click away from the card reached the canvas.
        self.assertEqual(self.host.seen, ["key", "press", "release"])

    def test_refresh_follows_the_session_and_only_when_it_is_open(self):
        self.button.refresh_card()
        self.assertEqual(self.session_calls, 0)  # closed: not even read
        card = self.open_card()
        calls = self.session_calls
        self.info.update(node_count=5, visible_node_count=3, edge_count=10, shown_edge_count=0)
        # Another embedding, in the embedding folder, replaces the first: its row follows.
        other = self.root / "Embeddings" / "other.h5"
        self.info["inputs"] = dict(self.info["inputs"], msa=None, embedding=str(other))
        self.button.refresh_card()
        self.assertEqual(self.session_calls, calls + 1)
        self.assertEqual((card.count_labels["nodes"].text(), card.count_labels["edges"].text()),
                         ("5 (3 visible)", "10 (0 shown)"))
        self.assertEqual(card.path_fields["msa"].text(), "")
        self.assertTrue(card.pick_buttons["msa"].isEnabled())
        self.assertEqual(card.path_fields["embedding"].text(), "$embedding$/other.h5")
        self.assertEqual(card.path_fields["embedding"].toolTip(), str(other))

    def test_the_command_list_link_opens_the_pages_that_ship(self):
        project = Path(__file__).resolve().parents[1]
        shipped = {
            None: project / "docs" / "list_of_commands.html",
            "en": project / "docs" / "list_of_commands.html",
            "de": project / "docs" / "list_of_commands.html",
            "zh_CN": project / "src" / "resources" / "languages" / "zh_CN" / "docs" / "list_of_commands.html",
        }
        with mock.patch("desktop.Viewer_Widgets.installed_language", return_value=None) as language, \
                mock.patch("desktop.Viewer_Widgets.Desktop_Open") as services:
            card = self.open_card()
            self.assertTrue(card.commands_button.isEnabled())
            for code, expected in shipped.items():
                language.return_value = code
                services.open_path.reset_mock()
                self.assertTrue(card.open_command_list())
                self.assertEqual(Path(services.open_path.call_args.args[0]), expected)
                self.assertTrue(expected.is_file())


class ControlsCardPickerTests(unittest.TestCase):
    """The card's pick buttons type the command that declares the file they pick (PICKS_SESSION_FILE).

    The card keeps which files can be changed and what their buttons say; it names no command. A file no
    command picks, and a file the card cannot change, have no button.
    """

    PICKING = "PICKS_SESSION_FILE = '%s'\ndef run(viewer, args):\n    pass\n"

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.host = RecordingCanvas()
        self.addCleanup(destroy_widget, self.host, self.app)
        self.host.setGeometry(10, 0, 1000, 760)
        self.command = mock.Mock()
        self.info = {"node_count": 3, "edge_count": 2, "directories": {}, "project_root": "",
                     "inputs": {key: os.path.abspath(key + ".dat") for key, _label in SESSION_FILES}}

    def card(self):
        card = ControlsCard("x", shipped_actions(), parent=self.host, session=lambda: self.info, command=self.command)
        self.addCleanup(card.close)
        return card

    def card_with(self, plugins, real=False):
        """A card made while only the plugins (or the real commands too) are in the commands package."""
        import contextlib
        import io

        from tests.command_fixtures import only_commands, scratch_commands

        with (scratch_commands(plugins) if real else only_commands(plugins)), contextlib.redirect_stderr(io.StringIO()):
            return self.card()

    def assert_no_button(self, card, key):
        self.assertNotIn(key, card.pick_buttons)
        self.assertTrue(card.path_fields[key].fixed, key)
        self.assertEqual(card.path_fields[key].toolTip().splitlines()[1:], [FIXED_NOTE], key)
        self.command.reset_mock()
        self.assertFalse(card.pick_file(key), key)
        self.command.assert_not_called()

    def test_the_two_buttons_type_the_commands_the_alignment_and_embedding_commands_declare(self):
        card = self.card()
        self.assertEqual(set(card.pick_buttons), {"msa", "embedding"})
        self.assertEqual(card.pickers, {"msa": "alignment", "embedding": "embedding"})
        for key, command, tip in (("msa", "alignment", "Choose another alignment file…"),
                                  ("embedding", "embedding", "Choose another embedding file…")):
            self.command.reset_mock()
            card.pick_buttons[key].click()
            self.command.assert_called_once_with(command)
            self.assertEqual(card.pick_buttons[key].toolTip(), tip)
            self.assertFalse(card.path_fields[key].fixed)
        for key in ("node_fasta", "network_hdf5", "layout_cache"):
            self.assert_no_button(card, key)

    def test_a_plugin_that_declares_a_file_takes_its_button_over(self):
        # A program with a plugin in place of the alignment command: its button types the plugin, and the
        # embedding, which no command picks, has none.
        card = self.card_with({"zzpick_msa": self.PICKING % "msa"})
        self.assertEqual(set(card.pick_buttons), {"msa"})
        card.pick_buttons["msa"].click()
        self.command.assert_called_once_with("zzpick_msa")
        self.assertEqual(card.pick_buttons["msa"].toolTip(), "Choose another alignment file…")
        self.assert_no_button(card, "embedding")
        self.assertTrue(card.pick_file("msa"))
        # Both files: each button types its own plugin.
        self.command.reset_mock()
        card = self.card_with({"zzpick_msa": self.PICKING % "msa", "zzpick_embedding": self.PICKING % "embedding"})
        self.assertEqual(set(card.pick_buttons), {"msa", "embedding"})
        for key, command in (("msa", "zzpick_msa"), ("embedding", "zzpick_embedding")):
            self.command.reset_mock()
            card.pick_buttons[key].click()
            self.command.assert_called_once_with(command)

    def test_with_no_declaration_there_is_no_button(self):
        card = self.card_with({})
        self.assertEqual(card.pick_buttons, {})
        self.assertEqual(card.body.findChildren(QPushButton), [])
        for key, _label in SESSION_FILES:
            self.assert_no_button(card, key)
        # A command that declares nothing does not give one either.
        card = self.card_with({"zzpick_plain": "def run(viewer, args):\n    pass\n"})
        self.assertEqual(card.pick_buttons, {})

    def test_a_declaration_for_a_file_that_cannot_change_or_is_not_there_gives_no_button(self):
        card = self.card_with({"zzpick_fixed": self.PICKING % "node_fasta", "zzpick_unknown": self.PICKING % "nosuchfile",
                               "zzpick_layout": self.PICKING % "layout_cache"})
        self.assertEqual(card.pick_buttons, {})
        for key, _label in SESSION_FILES:
            self.assert_no_button(card, key)

    def test_two_commands_that_declare_the_same_file_leave_it_with_no_button(self):
        card = self.card_with({"zzpick_one": self.PICKING % "msa", "zzpick_two": self.PICKING % "msa",
                               "zzpick_embedding": self.PICKING % "embedding"})
        self.assertEqual(set(card.pick_buttons), {"embedding"})
        self.assert_no_button(card, "msa")
        # A plugin that claims what the alignment command picks is such a conflict as well.
        card = self.card_with({"zzpick_one": self.PICKING % "msa"}, real=True)
        self.assertEqual(set(card.pick_buttons), {"embedding"})
        self.assert_no_button(card, "msa")

    def test_a_card_without_a_session_has_no_pick_command(self):
        card = ControlsCard("x", shipped_actions(), parent=self.host, command=self.command)
        self.addCleanup(card.close)
        self.assertEqual((card.pickers, card.pick_buttons), ({}, {}))
        self.assertFalse(card.pick_file("msa"))
        self.command.assert_not_called()


class ControlsCardLanguageTests(unittest.TestCase):
    """The info card in Simplified Chinese: the catalog's drafts reach every new text."""

    def test_every_new_text_has_a_draft_in_the_catalog(self):
        drafted = {(context.findtext("name"), message.findtext("source")): message.findtext("translation")
                   for context in ElementTree.parse(ZH_CATALOG).getroot().iter("context")
                   for message in context.iter("message")}
        for context, source in (
                ("Viewer", "Session and controls"), ("ViewerControls", "Session"), ("ViewerControls", "Nodes:"),
                ("ViewerControls", "Edges:"), ("ViewerControls", "Sequence Set:"), ("ViewerControls", "Network:"),
                ("ViewerControls", "Alignment:"), ("ViewerControls", "Embedding:"), ("ViewerControls", "Layout Cache:"),
                ("ViewerControls", "Choose another alignment file…"),
                ("ViewerControls", "Choose another embedding file…"),
                ("ViewerControls", "Fixed for this Viewer session."),
                ("ViewerControls", "None"), ("ViewerControls", "List of commands"),
                ("ViewerControls", "{total} ({visible} visible)"), ("ViewerControls", "{total} ({shown} shown)"),
                ("ViewerControls", "Open the list of commands in your web browser"),
                ("ViewerControls", "The list of commands is not installed: docs/list_of_commands.html is missing."),
                ("Viewer", "Console"),
                ("Viewer", "Show everything this Viewer has printed: progress, warnings and errors"),
                ("Viewer", "Top percentage of all possible node pairs to display (from {top}% down to 0%). "
                           "Type a percentage, or use the arrows or the mouse wheel over the box."),
                ("Viewer", "Minimum edge score to display. "
                           "Type a threshold, or use the arrows or the mouse wheel over the box.")):
            with self.subTest(source=source):
                self.assertTrue(drafted.get((context, source)), (context, source))


class ConsoleButtonTests(unittest.TestCase):
    """The Console button of the slider row: the terminal icon and the word, beside the info button."""

    TIP = "Show everything this Viewer has printed: progress, warnings and errors"

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def make_button(self, text="Console", tip=TIP, opened=None):
        host = QWidget()
        self.addCleanup(destroy_widget, host, self.app)
        host.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        host.setGeometry(10, 0, 400, 100)
        button = ConsoleButton(text, tip, host, opened=opened)
        button.move(20, 30)
        host.show()
        flush(self.app)
        return host, button

    def test_it_is_as_tall_as_the_boxes_and_is_the_info_buttons_height(self):
        _host, button = self.make_button()
        self.assertEqual(button.height(), ControlsButton.SIZE)
        self.assertEqual(button.height(), SLIDER_BOX_HEIGHT)
        box = ThresholdSpinBox()
        self.addCleanup(destroy_widget, box, self.app)
        self.assertEqual(box.height(), button.height())

    def test_it_shows_the_icon_and_the_word_and_names_itself(self):
        _host, button = self.make_button()
        self.assertEqual(button.text(), "Console")
        self.assertFalse(button.icon().isNull())
        self.assertEqual(button.iconSize(), QSize(16, 16))
        self.assertEqual(button.toolTip(), self.TIP)
        self.assertEqual(button.accessibleName(), "Console")
        self.assertEqual(button.accessibleDescription(), self.TIP)
        self.assertEqual(button.cursor().shape(), Qt.CursorShape.PointingHandCursor)
        # The canvas keeps the keyboard, as it does for the info button.
        self.assertEqual(button.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(button.objectName(), "viewerConsoleButton")

    def test_it_takes_the_info_buttons_tint_border_and_hover_from_the_theme(self):
        _host, button = self.make_button()
        info = ControlsButton("Session and controls", shipped_actions())
        self.addCleanup(info.deleteLater)
        t = TOKENS
        for sheet, name in ((button.styleSheet(), "viewerConsoleButton"), (info.styleSheet(), "viewerControlsButton")):
            sheet = " ".join(sheet.split())
            with self.subTest(button=name):
                self.assertIn(f"background: {t['tint']}; border: 1px solid {t['tint']};", sheet)
                self.assertIn(f"border-radius: {t['radius']}px", sheet)
                self.assertIn(f"QPushButton#{name}:hover {{ background: {t['tint_hover']}; "
                              f"border-color: {t['tint_hover']}; }}", sheet)
                self.assertIn(f"QPushButton#{name}:pressed {{ background: {t['separator']}; "
                              f"border-color: {t['separator']}; }}", sheet)

    def background(self, button, state=QStyle.StateFlag.State_None):
        """The fill of the button just inside its left end, clear of the icon, drawn by its style in ``state``.

        The style draws it as for the pointer being over the button (State_MouseOver) or the button being
        down (State_Sunken), which a test cannot count on the event loop and the pointer to set.
        """
        option = QStyleOptionButton()
        button.initStyleOption(option)
        option.state &= ~(QStyle.StateFlag.State_MouseOver | QStyle.StateFlag.State_Sunken)
        option.state |= state
        image = QImage(button.size(), QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            button.style().drawControl(QStyle.ControlElement.CE_PushButton, option, painter, button)
        finally:
            painter.end()
        return QColor(image.pixel(5, button.height() // 2)).name()

    def test_the_button_darkens_under_the_mouse_and_when_pressed(self):
        _host, button = self.make_button()
        self.assertEqual(self.background(button), TOKENS["tint"])
        self.assertEqual(self.background(button, QStyle.StateFlag.State_MouseOver), TOKENS["tint_hover"])
        self.assertEqual(self.background(button, QStyle.StateFlag.State_Sunken | QStyle.StateFlag.State_MouseOver),
                         TOKENS["separator"])
        self.assertEqual(self.background(button), TOKENS["tint"])

    def test_the_width_asks_for_the_icon_and_the_text_and_no_text_is_cut_off(self):
        widths = {}
        for text in ("Console", "Console of this Viewer's output", "控制台", "[Çöññöölé]"):
            with self.subTest(text=text):
                _host, button = self.make_button(text)
                self.assertEqual(clipped_button_text(button), 0)
                room = button.iconSize().width() + 4 + button.fontMetrics().horizontalAdvance(text)
                self.assertGreaterEqual(button.width(), room + 2 * ConsoleButton.PADDING)
                self.assertEqual((button.minimumWidth(), button.maximumWidth()), (button.width(), button.width()))
                widths[text] = button.width()
        # A longer text widens the button; a shorter one narrows it.
        self.assertGreater(widths["Console of this Viewer's output"], widths["Console"])
        self.assertLess(widths["控制台"], widths["Console"])

    def test_a_click_calls_what_it_was_given_and_leaves_the_keyboard_with_the_canvas(self):
        opened = []
        host, button = self.make_button(opened=lambda: opened.append("console"))
        host.activateWindow()
        host.setFocus()
        flush(self.app)
        focus = QApplication.focusWidget()
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.assertEqual(opened, ["console"])
        self.assertIs(QApplication.focusWidget(), focus)

    def test_a_button_given_nothing_to_call_still_works(self):
        _host, button = self.make_button()
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)

    def test_the_viewers_texts_are_in_chinese_too(self):
        translator = QTranslator()
        self.assertTrue(translator.load(str(ZH_CATALOG.with_suffix(".qm"))))
        self.assertTrue(self.app.installTranslator(translator))
        self.addCleanup(self.app.removeTranslator, translator)
        text = QCoreApplication.translate("Viewer", "Console")
        tip = QCoreApplication.translate("Viewer", self.TIP)
        self.assertEqual(text, "控制台")
        self.assertEqual(tip, "显示此查看器打印的全部内容：进度、警告和错误")
        _host, button = self.make_button(text, tip)
        self.assertEqual((button.text(), button.toolTip(), button.accessibleName()), (text, tip, text))
        self.assertEqual(clipped_button_text(button), 0)


class ZoomBoxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def make_spin_box(self, zoom=229.57, lowest=220.0, highest=ZOOM_ROOM):
        spin_box = ZoomSpinBox()
        self.addCleanup(spin_box.deleteLater)
        spin_box.show_zoom(zoom, lowest, highest)
        sets = []
        spin_box.valueChanged.connect(sets.append)
        return spin_box, sets

    def test_the_view_shows_without_a_signal_and_the_user_sets_with_one(self):
        spin_box, sets = self.make_spin_box()
        self.assertEqual(spin_box.text(), "230")
        self.assertEqual((spin_box.minimum(), spin_box.maximum()), (220.0, ZOOM_ROOM))
        spin_box.show_zoom(300.04, 220.0, ZOOM_ROOM)
        self.assertEqual((spin_box.text(), sets), ("300", []))
        spin_box.setValue(500.0)
        self.assertEqual(sets, [500.0])
        # A zoom beyond the limits, as after the nodes were moved together, still shows.
        spin_box.show_zoom(150.0, 220.0, ZOOM_ROOM)
        self.assertEqual(spin_box.value(), 150.0)
        self.assertEqual(spin_box.minimum(), 150.0)
        # With no limit to keep to, a low zoom still shows.
        spin_box.show_zoom(0.4, None, ZOOM_ROOM)
        self.assertEqual(spin_box.value(), 0.4)

    def test_a_limit_a_float_digit_off_is_still_the_limit(self):
        spin_box, sets = self.make_spin_box(zoom=219.99999999999997, lowest=220.0)
        self.assertEqual((spin_box.minimum(), spin_box.value(), spin_box.text()), (220.0, 220.0, "220"))
        spin_box.stepBy(-1)
        self.assertEqual(sets, [])  # Already at the lowest zoom.
        spin_box.show_zoom(ZOOM_ROOM * (1 + 1e-13), 220.0, ZOOM_ROOM)
        self.assertEqual(spin_box.maximum(), ZOOM_ROOM)

    def test_the_precision_reads_from_one_percent_to_the_highest_zoom(self):
        # Three significant figures, and every digit of the whole part.
        for zoom, text in ((0.5, "0.500"), (0.826, "0.826"), (1.0, "1.00"), (1.87, "1.87"),
                           (9.996, "10.0"), (23.26, "23.3"), (99.96, "100"), (123.4, "123"),
                           (1234.5, "1234"), (20000.4, "20000"), (123456.7, "123457"),
                           (200000.0, "200000")):
            with self.subTest(zoom=zoom):
                spin_box, _sets = self.make_spin_box(zoom=zoom, lowest=0.1)
                self.assertEqual(spin_box.text(), text)
        self.assertEqual([zoom_decimals(value) for value in (0.1, 0.99, 1, 9.99, 10, 99.9, 100, 200000)],
                         [3, 3, 2, 2, 1, 1, 0, 0])
        # The number it keeps is the one it shows, so leaving the box as it is changes nothing.
        spin_box, sets = self.make_spin_box(zoom=229.57)
        self.assertEqual((spin_box.value(), shown_zoom(229.57)), (230.0, 230.0))
        self.assertEqual(shown_zoom(23.26), 23.3)
        self.assertEqual(shown_zoom(1.874), 1.87)

    def test_a_typed_number_is_kept_as_typed_with_or_without_the_sign(self):
        spin_box, sets = self.make_spin_box()
        for typed, value in (("250", 250.0), ("300 %", 300.0), ("300%", 300.0), ("1234.5", 1234.5),
                             ("12345", 12345.0), ("0221.4", 221.4)):
            spin_box.lineEdit().selectAll()
            QTest.keyClicks(spin_box, typed)
            QTest.keyClick(spin_box, Qt.Key.Key_Return)
            with self.subTest(typed=typed):
                self.assertEqual(sets[-1], value)
        self.assertEqual(spin_box.text(), "221")

    def test_the_box_holds_only_the_number_and_drops_a_typed_percent_sign(self):
        # The % sign is the text after the box (ZoomBox), so the box has no suffix; a sign typed
        # or pasted after the number is left out of what it holds.
        spin_box, sets = self.make_spin_box()
        self.assertEqual((spin_box.suffix(), spin_box.prefix()), ("", ""))
        spin_box.lineEdit().selectAll()
        QTest.keyClicks(spin_box, "250%")
        self.assertEqual(spin_box.lineEdit().text(), "250")
        QTest.keyClick(spin_box, Qt.Key.Key_Return)
        self.assertEqual((sets, spin_box.text()), ([250.0], "250"))
        spin_box.lineEdit().selectAll()
        spin_box.lineEdit().insert("260 %")  # A paste.
        self.assertEqual(spin_box.lineEdit().text(), "260")
        # A sign with no number, or after text that is no number, gives nothing.
        spin_box.lineEdit().selectAll()
        QTest.keyClicks(spin_box, "%")
        self.assertEqual(spin_box.lineEdit().text(), "")
        spin_box.lineEdit().selectAll()
        QTest.keyClicks(spin_box, "x%")
        self.assertEqual(spin_box.lineEdit().text(), "")

    def test_enter_on_the_number_shown_changes_nothing(self):
        # Clicking in the box and pressing Enter must not nudge a view at 229.57% to 230%.
        spin_box, sets = self.make_spin_box()
        spin_box.lineEdit().selectAll()
        QTest.keyClick(spin_box, Qt.Key.Key_Return)
        spin_box.lineEdit().selectAll()
        QTest.keyClicks(spin_box, "230")
        QTest.keyClick(spin_box, Qt.Key.Key_Return)
        self.assertEqual(sets, [])

    def test_a_number_outside_the_limits_is_not_taken(self):
        spin_box, sets = self.make_spin_box()
        for typed in ("5", "219", "0"):
            spin_box.lineEdit().selectAll()
            QTest.keyClicks(spin_box, typed)
            QTest.keyClick(spin_box, Qt.Key.Key_Return)
        self.assertEqual((sets, spin_box.text()), ([], "230"))

    def test_a_step_zooms_by_a_factor_and_stops_at_the_limits(self):
        spin_box, sets = self.make_spin_box(zoom=400.0)
        # Up and the wheel forward zoom in: a bigger percentage; down zooms out.
        spin_box.stepBy(1)
        spin_box.stepBy(-2)
        self.assertEqual(sets, [400.0 * ZOOM_STEP, 400.0 * ZOOM_STEP / ZOOM_STEP ** 2])
        self.assertGreaterEqual(ZOOM_STEP, 1.1)
        spin_box.stepBy(60)
        self.assertEqual(sets[-1], ZOOM_ROOM)
        spin_box.stepBy(-80)
        self.assertEqual(sets[-1], 220.0)

    def test_the_arrows_the_wheel_and_the_keys_zoom_in_for_up_and_forward(self):
        spin_box, sets = self.make_spin_box(zoom=400.0)
        spin_box.setFocus()
        QTest.keyClick(spin_box, Qt.Key.Key_Up)
        QTest.keyClick(spin_box, Qt.Key.Key_Down)
        QTest.keyClick(spin_box, Qt.Key.Key_Down)
        self.assertEqual(sets, [500.0, 400.0, 320.0])
        # A wheel notch forward (a positive angle) is Up.
        wheel = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        self.app.sendEvent(spin_box, wheel)
        self.assertEqual(sets[-1], 400.0)

    def test_typing_counts_on_enter_and_esc_puts_back_the_view(self):
        spin_box, sets = self.make_spin_box()
        dismissed = []
        spin_box.dismissed.connect(lambda: dismissed.append(True))
        self.assertFalse(spin_box.keyboardTracking())
        spin_box.lineEdit().selectAll()
        QTest.keyClicks(spin_box, "750")
        self.assertEqual(sets, [])
        QTest.keyClick(spin_box, Qt.Key.Key_Escape)
        self.assertEqual((spin_box.text(), sets, dismissed), ("230", [], [True]))
        spin_box.lineEdit().selectAll()
        QTest.keyClicks(spin_box, "750")
        QTest.keyClick(spin_box, Qt.Key.Key_Return)
        self.assertEqual(sets, [750.0])

    def test_the_view_waits_while_the_box_is_typed_in(self):
        spin_box, _sets = self.make_spin_box()
        window = QWidget()
        self.addCleanup(window.deleteLater)
        spin_box.setParent(window)
        window.show()
        spin_box.setFocus()
        self.app.processEvents()
        if not spin_box.hasFocus():
            self.skipTest("this platform gives no window the keyboard")
        spin_box.show_zoom(900.0, 220.0, ZOOM_ROOM)
        self.assertEqual(spin_box.text(), "230")

    def test_it_never_takes_the_keyboard_from_the_network_unasked(self):
        spin_box, _sets = self.make_spin_box()
        self.assertEqual(spin_box.focusPolicy(), Qt.FocusPolicy.ClickFocus)

    def test_its_width_holds_as_the_limits_change(self):
        spin_box, _sets = self.make_spin_box(lowest=0.1)
        narrow = spin_box.sizeHint()
        plain = QDoubleSpinBox.sizeHint(spin_box).width()  # what Qt alone says for this range
        spin_box.show_zoom(242.0, 3000.0, 4000.0)
        # A lower highest limit has Qt's own width fall by a digit's worth or more, which the box makes up for...
        self.assertLess(QDoubleSpinBox.sizeHint(spin_box).width(), plain - 1)
        # ...to the pixel, or to one: it takes the difference between two text widths, each a whole number of pixels
        # (the font's advances are fractions on some systems, Linux's among them), so it can be one off.
        self.assertLessEqual(abs(spin_box.sizeHint().width() - narrow.width()), 1)
        self.assertEqual(spin_box.sizeHint().height(), narrow.height())
        self.assertEqual(narrow.height(), SLIDER_BOX_HEIGHT)
        self.assertGreaterEqual(
            narrow.width(), QFontMetrics(spin_box.font()).horizontalAdvance(spin_box.textFromValue(ZOOM_ROOM)))

    def test_the_text_either_side_of_the_zoom(self):
        for template, before, after in (("Zoom: {zoom}%", "Zoom:", "%"),
                                        ("{zoom} closer", "", "closer"),
                                        ("缩放：{zoom}%", "缩放：", "%"),
                                        ("%{zoom}", "%", ""),
                                        ("Zoom: {zoom}", "Zoom:", "")):
            box = ZoomBox(template)
            self.addCleanup(box.deleteLater)
            with self.subTest(template=template):
                self.assertEqual((box.before.text(), box.after.text()), (before, after))
                self.assertEqual(box.before.isVisibleTo(box), bool(before))
                self.assertEqual(box.after.isVisibleTo(box), bool(after))
                layout = box.layout()
                self.assertEqual([layout.itemAt(index).widget() for index in range(layout.count())],
                                 [box.before, box.spin_box, box.after])
                # The text before the box keeps clear of it, not crowding it.
                self.assertGreaterEqual(box.before.contentsMargins().right(), 10)

    def test_a_percent_sign_after_the_box_sits_close_and_other_text_keeps_clear(self):
        close = ZoomBox("Zoom: {zoom}%")
        full_width = ZoomBox("{zoom}\uff05")
        word = ZoomBox("{zoom} closer")
        for box in (close, full_width, word):
            self.addCleanup(box.deleteLater)
        self.assertEqual(close.after.contentsMargins().left(), ZOOM_UNIT_GAP)
        self.assertEqual(full_width.after.contentsMargins().left(), ZOOM_UNIT_GAP)
        self.assertEqual(word.after.contentsMargins().left(), ZOOM_LABEL_GAP)
        self.assertLess(ZOOM_UNIT_GAP, ZOOM_LABEL_GAP)
        self.assertEqual(close.layout().spacing(), 0)  # The gaps are the labels' own.

    def test_icon_sits_before_label_and_stays_borderless(self):
        box = ZoomBox("Zoom: {zoom}%", icon="search", icon_color="#222222", accessible_name="Zoom")
        self.addCleanup(box.deleteLater)
        self.assertIsNotNone(box.icon_label)
        self.assertEqual(box.icon_label.icon_name, "search")
        self.assertEqual(box.icon_label.icon_color, "#222222")
        self.assertEqual(box.icon_label.size(), QSize(ZOOM_ICON_SIZE, ZOOM_ICON_SIZE))
        self.assertEqual(box.before.text(), "Zoom:")
        self.assertTrue(box.before.isVisibleTo(box))
        self.assertEqual(box.after.text(), "%")
        self.assertEqual(box.accessibleName(), "Zoom")
        self.assertEqual(box.spin_box.accessibleName(), "Zoom")
        self.assertIn("border: none", box.icon_label.styleSheet())
        self.assertIn("background: transparent", box.icon_label.styleSheet())

        # Icon precedes "Zoom:" with ZOOM_ICON_GAP spacing, followed by spin_box.
        box.show()
        box.layout().activate()
        self.app.processEvents()
        self.assertEqual(
            box.before.geometry().left() - (box.icon_label.geometry().right() + 1),
            ZOOM_ICON_GAP,
        )
        self.assertLess(box.before.geometry().right(), box.spin_box.geometry().left())


class HiddenNodesOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def test_eye_off_icon_borderless_alignment_color_and_vispy_interface(self):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.resize(500, 300)
        overlay = HiddenNodesOverlay(host, color="#112233", pos=(490.0, 220.0))
        self.assertEqual(overlay.objectName(), "hiddenNodesOverlay")
        self.assertEqual(overlay.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertTrue(overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertEqual(overlay.icon_label.icon_name, "eye-off")
        self.assertEqual(overlay.icon_label.size(), QSize(HIDDEN_ICON_SIZE, HIDDEN_ICON_SIZE))
        self.assertFalse(overlay.icon_label.isVisibleTo(overlay))
        self.assertFalse(overlay.count_box.isVisibleTo(overlay))

        # Count box is strictly read-only, non-focusable, and mouse-transparent.
        self.assertIsInstance(overlay.count_box, QLabel)
        self.assertEqual(overlay.count_box.objectName(), "hiddenCountBox")
        self.assertEqual(overlay.count_box.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertTrue(overlay.count_box.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertEqual(overlay.count_box.textInteractionFlags(), Qt.TextInteractionFlag.NoTextInteraction)
        self.assertEqual(
            overlay.count_box.alignment(),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        self.assertEqual(overlay.count_box.height(), SLIDER_BOX_HEIGHT)
        self.assertGreaterEqual(overlay.count_box.minimumWidth(), HIDDEN_COUNT_MIN_WIDTH)

        overlay.text = "Hidden Nodes: 0"
        overlay.show()
        self.app.processEvents()
        self.assertTrue(overlay.icon_label.isVisibleTo(overlay))
        self.assertTrue(overlay.text_label.isVisibleTo(overlay))
        self.assertTrue(overlay.count_box.isVisibleTo(overlay))
        self.assertEqual(overlay.text, "Hidden Nodes: 0")
        self.assertEqual(overlay.text_label.text(), "Hidden Nodes:")
        self.assertEqual(overlay.count_box.text(), "0")
        self.assertEqual(overlay.icon_label.icon_color, "#112233")
        # Right edge aligns to pos[0], vertically centered on pos[1].
        self.assertEqual(overlay.geometry().right() + 1, 490)
        self.assertAlmostEqual(
            overlay.geometry().y() + overlay.geometry().height() / 2.0, 220.0, delta=0.5,
        )
        self.assertEqual(overlay.height(), SLIDER_BOX_HEIGHT)
        # Eye-off icon sits left of the text with HIDDEN_ICON_GAP spacing; count box ends at overlay's right edge.
        self.assertEqual(
            overlay.text_label.geometry().left() - (overlay.icon_label.geometry().right() + 1),
            HIDDEN_ICON_GAP,
        )
        self.assertEqual(overlay.text_label.contentsMargins().right(), HIDDEN_LABEL_GAP)
        self.assertEqual(overlay.count_box.geometry().right(), overlay.width() - 1)

        # Updating color updates icon, label, and boxed count together; box keeps Studio field styling.
        overlay.color = "#5b5bd6"
        sheet = " ".join(overlay.styleSheet().split())
        self.assertEqual(overlay.icon_label.icon_color, "#5b5bd6")
        self.assertIn("QLabel#hiddenNodesLabel {", sheet)
        self.assertIn("QLabel#hiddenCountBox {", sheet)
        self.assertEqual(sheet.count("color: #5b5bd6;"), 2)
        self.assertIn(f"background: {TOKENS['field']};", sheet)
        self.assertIn(f"border: 1px solid {TOKENS['field_border']};", sheet)
        self.assertIn(f"border-radius: {TOKENS['radius']}px;", sheet)
        self.assertTrue(overlay.visible)
        overlay.visible = False
        self.assertFalse(overlay.visible)
        overlay.visible = True
        self.assertTrue(overlay.visible)
        overlay.font_size = 14.0
        self.assertEqual(overlay.font_size, 14.0)

    def test_english_and_chinese_split_into_label_and_boxed_count(self):
        self.assertEqual(split_hidden_nodes_text("Hidden Nodes: 0"), ("Hidden Nodes:", "0"))
        self.assertEqual(split_hidden_nodes_text("Hidden Nodes: 42"), ("Hidden Nodes:", "42"))
        self.assertEqual(split_hidden_nodes_text("隐藏节点：42"), ("隐藏节点：", "42"))
        self.assertEqual(split_hidden_nodes_text("隐藏节点：0"), ("隐藏节点：", "0"))
        self.assertEqual(split_hidden_nodes_text(""), ("", ""))
        self.assertEqual(split_hidden_nodes_text("Hidden"), ("Hidden", ""))

        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.resize(500, 300)
        overlay = HiddenNodesOverlay(host, color="#222222", pos=(490.0, 200.0))

        for full_text, expected_label, expected_count in (
            ("Hidden Nodes: 0", "Hidden Nodes:", "0"),
            ("Hidden Nodes: 42", "Hidden Nodes:", "42"),
            ("隐藏节点：42", "隐藏节点：", "42"),
        ):
            with self.subTest(full_text=full_text):
                overlay.text = full_text
                self.assertEqual(overlay.text, full_text)
                self.assertEqual(overlay.text_label.text(), expected_label)
                self.assertEqual(overlay.count_box.text(), expected_count)
                self.assertTrue(overlay.count_box.isVisibleTo(overlay))

        # No-colon fallback hides the box while preserving the text; empty clears all children.
        overlay.text = "Hidden"
        self.assertEqual(overlay.text, "Hidden")
        self.assertEqual(overlay.text_label.text(), "Hidden")
        self.assertFalse(overlay.count_box.isVisibleTo(overlay))

        overlay.text = ""
        self.assertEqual(overlay.text, "")
        self.assertFalse(overlay.icon_label.isVisibleTo(overlay))
        self.assertFalse(overlay.text_label.isVisibleTo(overlay))
        self.assertFalse(overlay.count_box.isVisibleTo(overlay))

    def test_aligns_left_icon_and_right_count_box_with_zoom_box_and_expands_left_on_overflow(self):
        from desktop.Desktop_App import UI_QSS_FONT_STACK

        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.resize(600, 300)
        right_edge = 590

        for zoom_template, hidden_text in (
            ("Zoom: {zoom}%", "Hidden Nodes: 0"),
            ("缩放：{zoom}%", "隐藏节点：42"),
        ):
            with self.subTest(zoom_template=zoom_template, hidden_text=hidden_text):
                zoom_box = ZoomBox(zoom_template, host, icon="search", icon_color="#222222", accessible_name="Zoom")
                self.addCleanup(zoom_box.deleteLater)
                zoom_box.setStyleSheet(f"""
                    QWidget#zoomBox {{ background: transparent; border: none; }}
                    QWidget#zoomBox QLabel {{
                        font-family: {UI_QSS_FONT_STACK}; font-size: 12pt; color: #222222;
                        background: transparent; border: none;
                    }}
                    QWidget#zoomBox QDoubleSpinBox {{ font-family: {UI_QSS_FONT_STACK}; font-size: 12pt; }}
                """)
                zoom_box.ensurePolished()
                z_size = zoom_box.sizeHint()
                zoom_box.setGeometry(right_edge - z_size.width(), 220, z_size.width(), z_size.height())

                overlay = HiddenNodesOverlay(
                    host,
                    text=hidden_text,
                    color="#222222",
                    pos=(float(right_edge), 220.0 + z_size.height() / 2.0 - 36.0),
                    target_width=z_size.width(),
                )
                self.addCleanup(overlay.deleteLater)

                host.show()
                zoom_box.show()
                overlay.show()
                self.app.processEvents()
                zoom_box.layout().activate()
                overlay.layout().activate()

                zoom_icon_left = zoom_box.icon_label.mapTo(host, QPoint(0, 0)).x()
                hidden_icon_left = overlay.icon_label.mapTo(host, QPoint(0, 0)).x()
                zoom_after_right = zoom_box.after.mapTo(host, QPoint(zoom_box.after.width() - 1, 0)).x()
                count_box_right = overlay.count_box.mapTo(host, QPoint(overlay.count_box.width() - 1, 0)).x()

                # Left icon aligns exactly with ZoomBox's icon; count box right edge aligns with '%'.
                self.assertEqual(hidden_icon_left, zoom_icon_left)
                self.assertEqual(count_box_right, zoom_box.geometry().right())
                self.assertEqual(count_box_right, zoom_after_right)
                self.assertEqual(overlay.width(), zoom_box.width())
                self.assertEqual(overlay.height(), zoom_box.height())

                # Very long label/count expands leftward without clipping while keeping right edge pinned.
                overlay.text = "Very Long Translated Hidden Nodes Label: 1234567890"
                self.app.processEvents()
                overlay.layout().activate()
                self.assertGreater(overlay.width(), zoom_box.width())
                self.assertGreaterEqual(overlay.width(), overlay.natural_size().width())
                self.assertLess(overlay.icon_label.mapTo(host, QPoint(0, 0)).x(), zoom_icon_left)
                self.assertEqual(
                    overlay.count_box.mapTo(host, QPoint(overlay.count_box.width() - 1, 0)).x(),
                    zoom_after_right,
                )

    def test_theme_refresh_updates_count_box_tokens_in_dark_and_high_contrast(self):
        from desktop.Studio_Theme import (
            high_contrast,
            is_dark,
            set_theme_color,
            theme_color,
            theme_tokens,
        )

        orig_color, orig_hc, orig_dark = theme_color(), high_contrast(), is_dark()
        self.addCleanup(set_theme_color, orig_color, high_contrast=orig_hc, dark=orig_dark)

        host = QWidget()
        self.addCleanup(host.deleteLater)
        overlay = HiddenNodesOverlay(host, text="Hidden Nodes: 42", color="#423bb4", pos=(400.0, 100.0))

        for color_name, dark, hc in (("purple", True, False), ("teal", True, True), ("black", False, True)):
            with self.subTest(color=color_name, dark=dark, high_contrast=hc):
                set_theme_color(color_name, high_contrast=hc, dark=dark)
                expected = theme_tokens(color_name, high_contrast=hc, dark=dark)
                overlay.color = expected["accent_text"]
                overlay.refresh_theme()
                sheet = " ".join(overlay.styleSheet().split())
                self.assertIn(f"background: {expected['field']};", sheet)
                self.assertIn(f"border: 1px solid {expected['field_border']};", sheet)
                self.assertIn(f"color: {expected['accent_text']};", sheet)
                self.assertEqual(overlay.icon_label.icon_color, expected["accent_text"])



class ThresholdBoxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def make_box(self, lowest, highest):
        box = ThresholdSpinBox()
        self.addCleanup(box.deleteLater)
        box.set_scale(lowest, highest)
        return box

    def test_its_step_comes_from_the_range_of_the_scores(self):
        # The largest power of ten that still gives THRESHOLD_STEPS steps, and
        # no more than 1; the numbers run between multiples of it at or under
        # the lowest and highest scores.
        for lowest, highest, step, decimals, ends, positions in (
                (0.0, 9.6, 0.001, 3, (0.0, 9.6), 9600),
                (0.0, 1.0, 0.001, 3, (0.0, 1.0), 1000),
                (0.0, 0.999, 0.0001, 4, (0.0, 0.999), 9990),
                (0.31274, 0.98, 0.0001, 4, (0.3127, 0.98), 6673),
                (0.3, 0.9, 0.0001, 4, (0.3, 0.9), 6000),
                (0.2, 0.3, 0.0001, 4, (0.2, 0.3), 1000),  # 0.3 - 0.2 is a hair under 0.1.
                # 0.57 * 100 and 16.06 * 100 are each a hair under a whole number.
                (0.57, 16.06, 0.01, 2, (0.57, 16.06), 1549),
                (5.2, 300.0, 0.1, 1, (5.2, 300.0), 2948),
                (12.0, 2400.0, 1.0, 0, (12.0, 2400.0), 2388),
                (0.0, 100000.0, 1.0, 0, (0.0, 100000.0), 100000),
                (-2.55, 7.45, 0.01, 2, (-2.55, 7.45), 1000)):
            with self.subTest(lowest=lowest, highest=highest):
                box = self.make_box(lowest, highest)
                self.assertEqual((box.singleStep(), box.decimals()), (step, decimals))
                self.assertEqual((box.minimum(), box.maximum()), ends)
                self.assertEqual(box.positions, positions)
                self.assertGreaterEqual(box.positions, THRESHOLD_STEPS)
                self.assertEqual(box.value_at(0), box.minimum())
                self.assertEqual(box.value_at(box.positions), box.maximum())

    def test_each_number_is_a_slider_position(self):
        box = self.make_box(0.3, 0.9)
        for position in range(box.positions + 1):
            value = box.value_at(position)
            self.assertEqual(round(value, box.decimals()), value)
            self.assertEqual(box.position_of(value), position)
        # A number between two positions goes to the one under it; one
        # outside the range, to its end.
        self.assertEqual(box.position_of(0.30019), 1)
        self.assertEqual(box.position_of(0.1), 0)
        self.assertEqual(box.position_of(5.0), box.positions)

    def test_its_ends_show_every_edge_and_the_best(self):
        import numpy

        rng = numpy.random.default_rng(42)
        for scale in (1.0, 9.6, 300.0, 2400.0):
            scores = (rng.random(500) * scale).astype(numpy.float32)
            with self.subTest(scale=scale):
                # The Viewer's range: the lowest and highest scores, as floats.
                box = self.make_box(float(scores.min()), float(scores.max()))
                self.assertTrue((scores >= box.minimum()).all())
                self.assertTrue((scores >= box.maximum()).any())

    def test_typing_counts_on_enter_and_esc_puts_back_the_number(self):
        box = self.make_box(0.0, 9.6)
        sets, dismissed = [], []
        box.valueChanged.connect(sets.append)
        box.dismissed.connect(lambda: dismissed.append(True))
        box.show_value(3.74)
        box.set_scale(0.0, 9.6)
        self.assertEqual((box.text(), sets), ("3.740", []))
        self.assertFalse(box.keyboardTracking())
        self.assertEqual(box.focusPolicy(), Qt.FocusPolicy.ClickFocus)
        box.lineEdit().selectAll()
        QTest.keyClicks(box, "5.5")
        self.assertEqual(sets, [])
        QTest.keyClick(box, Qt.Key.Key_Escape)
        self.assertEqual((box.text(), sets, dismissed), ("3.740", [], [True]))
        box.lineEdit().selectAll()
        QTest.keyClicks(box, "5.5")
        QTest.keyClick(box, Qt.Key.Key_Return)
        self.assertEqual(sets, [5.5])
        # A step is the smallest change.
        box.stepBy(1)
        self.assertEqual(sets[-1], 5.501)

    def test_it_is_as_tall_as_the_zoom_box(self):
        box = self.make_box(0.0, 9.6)
        self.assertEqual(box.sizeHint().height(), SLIDER_BOX_HEIGHT)
        self.assertGreaterEqual(box.sizeHint().width(), QFontMetrics(box.font()).horizontalAdvance("9.600"))

    def make_percent_box(self, top_percent):
        box = ThresholdSpinBox()
        self.addCleanup(box.deleteLater)
        box.set_percent_scale(top_percent)
        return box

    def test_percent_scale_steps_decimals_and_descending_linear_mapping(self):
        for top_percent, step, decimals, positions in (
                (100.0, 0.1, 1, 1000),
                (99.95, 0.01, 2, 9995),
                (50.0, 0.01, 2, 5000),
                (12.35, 0.01, 2, 1235),
                (10.0, 0.01, 2, 1000),
                (5.0, 0.001, 3, 5000),
                (1.0, 0.001, 3, 1000),
                (0.5, 0.0001, 4, 5000),
                (0.05, 0.00001, 5, 5000),
                (0.01, 0.00001, 5, 1000),
                (0.001, 0.000001, 6, 1000)):
            with self.subTest(top_percent=top_percent):
                box = self.make_percent_box(top_percent)
                self.assertTrue(box.descending)
                self.assertEqual(box.suffix(), "%")
                self.assertEqual((box.singleStep(), box.decimals()), (step, decimals))
                self.assertEqual((box.minimum(), box.maximum()), (0.0, top_percent))
                self.assertEqual(box.positions, positions)
                self.assertGreaterEqual(box.positions, THRESHOLD_STEPS)
                # Leftmost (0) is top_percent%, rightmost (positions) is 0%.
                self.assertAlmostEqual(box.value_at(0), top_percent, places=decimals + 2)
                self.assertEqual(box.value_at(positions), 0.0)
                self.assertEqual(box.position_of(top_percent), 0)
                self.assertEqual(box.position_of(0.0), positions)
                # Linear interpolation across positions and exact bijection.
                for pos in (0, 1, positions // 4, positions // 2, positions - 1, positions):
                    val = box.value_at(pos)
                    expected = top_percent * (positions - pos) / positions
                    self.assertAlmostEqual(val, expected, places=decimals + 4)
                    self.assertEqual(box.position_of(val), pos)
                # Out-of-range values clamp cleanly.
                self.assertEqual(box.position_of(top_percent * 2.0), 0)
                self.assertEqual(box.position_of(-5.0), positions)

    def test_percent_scale_typing_stepping_esc_and_reset_to_score_mode(self):
        box = self.make_percent_box(5.0)
        sets, dismissed = [], []
        box.valueChanged.connect(sets.append)
        box.dismissed.connect(lambda: dismissed.append(True))
        box.show_value(5.0)
        self.assertEqual((box.text(), sets), ("5.000%", []))
        # Typing a percentage with or without '%' (and with space before '%') commits on Enter.
        for typed, expected_val, expected_text in (
                ("2.5", 2.5, "2.500%"),
                ("1.25%", 1.25, "1.250%"),
                ("3.0 %", 3.0, "3.000%"),
                ("0", 0.0, "0.000%")):
            box.lineEdit().selectAll()
            QTest.keyClicks(box, typed)
            QTest.keyClick(box, Qt.Key.Key_Return)
            with self.subTest(typed=typed):
                self.assertEqual(sets[-1], expected_val)
                self.assertEqual(box.text(), expected_text)
        # Up arrow increases %, Down arrow decreases %.
        box.show_value(2.5)
        sets.clear()
        box.stepBy(1)
        self.assertAlmostEqual(sets[-1], 2.501, places=6)
        box.stepBy(-1)
        self.assertAlmostEqual(sets[-1], 2.5, places=6)
        # Esc reverts to the last committed value.
        box.lineEdit().selectAll()
        QTest.keyClicks(box, "4.2")
        QTest.keyClick(box, Qt.Key.Key_Escape)
        self.assertEqual((box.text(), dismissed), ("2.500%", [True]))
        # Switching back to score scale clears suffix and descending flag.
        box.set_scale(0.0, 9.6)
        self.assertFalse(box.descending)
        self.assertEqual(box.suffix(), "")

    def test_percent_scale_size_hint_fits_suffix_without_clipping(self):
        for top_percent in (100.0, 5.0, 0.05, 0.001):
            with self.subTest(top_percent=top_percent):
                box = self.make_percent_box(top_percent)
                box.show_value(top_percent)
                self.assertEqual(box.sizeHint().height(), SLIDER_BOX_HEIGHT)
                self.assertGreaterEqual(
                    box.sizeHint().width(),
                    QFontMetrics(box.font()).horizontalAdvance(box.text()),
                )


class ThresholdDragReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def test_format_edge_percent_covers_zero_hundred_normal_tiny_and_scientific(self):
        cases = (
            (0.0, "0%"),
            (-0.5, "0%"),
            (float("nan"), "0%"),
            (100.0, "100%"),
            (105.0, "100%"),
            (50.0, "50.00%"),
            (12.345, "12.35%"),
            (1.25, "1.25%"),
            (0.5, "0.500%"),
            (0.045, "0.0450%"),
            (0.0045, "0.00450%"),
            (0.00045, "0.000450%"),
            (5e-5, "5.00e-05%"),
        )
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(format_edge_percent(value), expected)

    def test_drag_readout_styling_focus_mouse_transparency_and_fixed_width(self):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.resize(600, 300)
        readout = ThresholdDragReadout(host)
        self.assertEqual(readout.objectName(), "thresholdDragReadout")
        self.assertTrue(readout.isHidden())
        self.assertTrue(readout.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertEqual(readout.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(readout.alignment(), Qt.AlignmentFlag.AlignCenter)
        self.assertEqual(readout.height(), SLIDER_BOX_HEIGHT)
        sheet = " ".join(readout.styleSheet().split())
        self.assertIn(f"background: {TOKENS['tint']};", sheet)
        self.assertIn(f"color: {TOKENS['text_muted']};", sheet)
        self.assertIn(f"border-radius: {TOKENS['radius']}px;", sheet)

        width = readout.configure_width(PERCENT_READOUT_SAMPLES, min_width=90)
        self.assertGreaterEqual(width, 90)
        anchor = QWidget(host)
        anchor.setGeometry(140, 240, 100, SLIDER_BOX_HEIGHT)
        readout.place_above(anchor, host.width())
        readout.show()
        initial_geometry = QRect(readout.geometry())
        # Text updates across short and wide strings never move or resize the widget.
        for sample in ("0%", "1.25%", "0.000888%", "8.88e-08%", "100%"):
            readout.show_text(sample)
            self.assertEqual(readout.text(), sample)
            self.assertEqual(readout.geometry(), initial_geometry)

    def test_place_above_centers_on_anchor_and_clamps_inside_canvas(self):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.resize(400, 300)
        readout = ThresholdDragReadout(host)
        decimals = score_scale_decimals(0.0, 9.6)
        self.assertEqual(decimals, 3)
        readout.configure_width(score_readout_samples(0.0, 9.6, decimals), min_width=100)

        # Centered anchor: readout centers horizontally and sits THRESHOLD_READOUT_GAP above.
        anchor = QWidget(host)
        anchor.setGeometry(150, 220, 100, SLIDER_BOX_HEIGHT)
        readout.place_above(anchor, host.width())
        rect = readout.geometry()
        self.assertAlmostEqual(rect.x() + rect.width() / 2.0, 200.0, delta=0.5)
        self.assertEqual(anchor.geometry().top() - (rect.bottom() + 1), THRESHOLD_READOUT_GAP)

        # Anchor near left edge: clamped to EDGE_MARGIN.
        anchor.setGeometry(2, 220, 40, SLIDER_BOX_HEIGHT)
        readout.place_above(anchor, host.width())
        self.assertEqual(readout.geometry().x(), ThresholdDragReadout.EDGE_MARGIN)

        # Anchor near right edge: clamped inside canvas width.
        anchor.setGeometry(380, 220, 18, SLIDER_BOX_HEIGHT)
        readout.place_above(anchor, host.width())
        self.assertLessEqual(readout.geometry().right() + 1, host.width() - ThresholdDragReadout.EDGE_MARGIN)


class CutoffModeButtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def test_cutoff_mode_button_is_square_lightning_icon_only_with_no_focus(self):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        toggled = []
        btn = CutoffModeButton(parent=host, toggled=toggled.append)
        self.assertEqual(btn.objectName(), "cutoffModeButton")
        self.assertTrue(btn.isCheckable())
        self.assertFalse(btn.isChecked())
        self.assertEqual(btn.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(btn.size(), QSize(SLIDER_BOX_HEIGHT, SLIDER_BOX_HEIGHT))
        self.assertEqual(btn.text(), "")
        self.assertEqual(btn.accessibleName(), "Apply")
        self.assertIn("slider cutoff", btn.toolTip())
        self.assertFalse(btn.icon().isNull())

        btn.click()
        self.assertTrue(btn.isChecked())
        self.assertEqual(toggled, [True])
        self.assertEqual(btn.size(), QSize(SLIDER_BOX_HEIGHT, SLIDER_BOX_HEIGHT))

        btn.show_active(False)
        self.assertFalse(btn.isChecked())
        self.assertEqual(toggled, [True])  # show_active does not re-emit toggled
        self.assertEqual(btn.size(), QSize(SLIDER_BOX_HEIGHT, SLIDER_BOX_HEIGHT))

    def test_console_button_adds_padding_between_icon_and_text(self):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        btn = ConsoleButton("Console", "Open Console", parent=host, opened=lambda: None)
        self.assertEqual(btn.text(), "Console")
        self.assertFalse(btn.icon().isNull())
        self.assertGreater(ConsoleButton.ICON_GAP, 4)
        text_w = QFontMetrics(btn.font()).horizontalAdvance(btn.text())
        self.assertGreaterEqual(btn.width(), btn.iconSize().width() + ConsoleButton.ICON_GAP + text_w)


class LiveSimOverlayWidgetTests(unittest.TestCase):
    """Widget-level tests for LiveSimOverlay single-line and AUTO_DT two-line modes."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme_for_class(cls, cls.app)

    def setUp(self):
        self.addCleanup(flush_qt_widgets, self.app)

    def test_format_dt_and_overlay_text_across_normal_large_and_small_values(self):
        from desktop.Viewer_Live_Sim import dt_overlay_text, format_dt

        self.assertEqual(format_dt(0.0052), "0.0052")
        self.assertEqual(format_dt(0.05), "0.0500")
        self.assertEqual(format_dt(0.125), "0.1250")
        self.assertEqual(format_dt(5.0e-05), "5.00e-05")
        self.assertEqual(format_dt(1.2e-05), "1.20e-05")
        self.assertEqual(format_dt(8.4e-04), "8.40e-04")
        self.assertEqual(format_dt(0.0), "0.0000")
        self.assertEqual(format_dt(float("nan")), "NaN")
        self.assertEqual(format_dt(float("inf")), "NaN")

        self.assertEqual(dt_overlay_text(None), "dt: ...")
        self.assertEqual(dt_overlay_text(0.0052), "dt: 0.0052")
        self.assertEqual(dt_overlay_text(0.05), "dt: 0.0500")
        self.assertEqual(dt_overlay_text(5.0e-05), "dt: 5.00e-05")

    def test_single_line_and_two_line_modes_stay_anchored_and_hide_cleanly(self):
        from types import SimpleNamespace
        from desktop.Viewer_Live_Sim import (
            LiveSimOverlay,
            RMSD_AUTO_DT_HEIGHT,
            RMSD_HEIGHT,
        )

        host = QWidget()
        self.addCleanup(host.deleteLater)
        host.resize(500, 300)
        canvas = SimpleNamespace(native=host, size=(500, 300))
        overlay = LiveSimOverlay(canvas, target_width=182)
        overlay.place(490, 48)

        # AUTO_DT=False: single-line exact height, no dt line.
        overlay.show_running(True, auto_dt=False, dt=0.0052)
        overlay.show_rmsd(0.01234, dt=0.0052, auto_dt=False)
        self.assertFalse(overlay.isHidden())
        self.assertFalse(overlay.is_dt_visible())
        self.assertEqual(overlay.dt_text(), "")
        self.assertEqual(overlay.height(), RMSD_HEIGHT)
        self.assertEqual(overlay.geometry().right(), 489)
        self.assertEqual(overlay.geometry().top(), 48)

        # AUTO_DT=True with dt=None or non-finite keeps single-line height.
        overlay.show_dt(None, auto_dt=True)
        self.assertFalse(overlay.is_dt_visible())
        self.assertEqual(overlay.height(), RMSD_HEIGHT)
        overlay.show_dt(float("nan"), auto_dt=True)
        self.assertFalse(overlay.is_dt_visible())
        self.assertEqual(overlay.height(), RMSD_HEIGHT)

        # AUTO_DT=True with finite dt expands cleanly to two-line height while staying right-anchored.
        changed = overlay.show_rmsd(0.01234, dt=0.0052, auto_dt=True)
        self.assertTrue(changed)
        self.assertTrue(overlay.is_dt_visible())
        self.assertEqual(overlay.text(), "RMSD: 0.01234")
        self.assertEqual(overlay.dt_text(), "dt: 0.0052")
        self.assertGreaterEqual(overlay.height(), RMSD_AUTO_DT_HEIGHT)
        self.assertEqual(overlay.dt_alignment(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.assertEqual(overlay.geometry().right(), 489)
        self.assertEqual(overlay.geometry().top(), 48)

        # Steady-state dt & RMSD updates never move or resize the overlay.
        two_line_geom = QRect(overlay.geometry())
        with mock.patch.object(overlay, "setGeometry") as set_geom, \
             mock.patch.object(overlay, "move") as move_mock, \
             mock.patch.object(overlay, "resize") as resize_mock:
            for rmsd_v, dt_v, expected_dt in (
                (0.00912, 0.0500, "dt: 0.0500"),
                (0.00042, 5.0e-05, "dt: 5.00e-05"),
                (0.00011, 0.0052, "dt: 0.0052"),
            ):
                self.assertFalse(overlay.show_rmsd(rmsd_v, dt=dt_v, auto_dt=True))
                self.assertEqual(overlay.dt_text(), expected_dt)
            set_geom.assert_not_called()
            move_mock.assert_not_called()
            resize_mock.assert_not_called()
        self.assertEqual(overlay.geometry(), two_line_geom)

        # Stopping simulation resets to single-line height and hides cleanly.
        overlay.show_running(False)
        self.assertTrue(overlay.isHidden())
        self.assertFalse(overlay.is_dt_visible())
        self.assertEqual(overlay.dt_text(), "")
        self.assertEqual(overlay.height(), RMSD_HEIGHT)

    def test_light_dark_and_high_contrast_theme_refresh(self):
        from types import SimpleNamespace
        from desktop.Studio_Theme import apply_studio_theme, high_contrast, is_dark, theme_color
        from desktop.Viewer_Live_Sim import LiveSimOverlay
        from desktop.Viewer_Widgets import refresh_viewer_overlays_theme

        prev_theme = (theme_color(), high_contrast(), is_dark())
        self.addCleanup(
            _apply_theme_if_needed,
            self.app,
            prev_theme[0],
            high_contrast=prev_theme[1],
            dark=prev_theme[2],
        )

        host = QWidget()
        self.addCleanup(destroy_widget, host, self.app)
        overlay = LiveSimOverlay(SimpleNamespace(native=host, size=(400, 200)))
        overlay.show_running(True, auto_dt=True, dt=0.0052)
        fake_viewer = SimpleNamespace(live_sim_overlay=overlay)

        for dark_flag, hc_flag in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(dark=dark_flag, high_contrast=hc_flag):
                apply_studio_theme(self.app, "purple", high_contrast=hc_flag, dark=dark_flag)
                refresh_viewer_overlays_theme(fake_viewer)
                qss = overlay.styleSheet()
                self.assertIn(TOKENS["tint"], qss)
                if hc_flag:
                    self.assertIn(TOKENS["field_border"], qss)
                    self.assertIn(TOKENS["text_soft"], qss)
                    self.assertIn(TOKENS["text_muted"], qss)
                else:
                    self.assertIn(TOKENS["text_muted"], qss)
                    self.assertIn(TOKENS["text_subtle"], qss)


if __name__ == "__main__":
    unittest.main()
