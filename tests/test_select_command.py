"""The select command (commands/select.py): selection modes over visible nodes,
and `select save`, an action on the current selection, never a trailing mode."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from commands import select  # noqa: E402
from commands import select as select_command  # noqa: E402  (the name SelectModeTests use)
from tests.command_fixtures import one_node_viewer  # noqa: E402
from tests.viewer_fixtures import Viewer  # noqa: E402
from utilities.Sequence_Utils import load_sanitized_fasta, read_fasta  # noqa: E402


class SelectSaveTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.header_dir = directory.name
        patcher = mock.patch.object(select.cfg, "HEADER_LIST_DIR", self.header_dir, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_save_after_an_expression_fails_cleanly(self):
        # Used to raise UnboundLocalError: 'save' was mapped to a mode that no
        # branch handled.
        for args in (['"one"', 'save', 'picked.txt'], ['"one"', 'SAVE'],
                     ['add', '"one"', 'save', 'picked.txt']):
            with self.subTest(args=args):
                viewer = Viewer(self.header_dir)
                viewer.selected_indices = [2]
                with mock.patch.object(select.Command_Engine, "command_failed") as failed:
                    select.run(viewer, args)
                failed.assert_called_once()
                self.assertIn("'save' must come first", str(failed.call_args.args[1]))
                self.assertEqual(viewer.selected_indices, [2])
                self.assertEqual(os.listdir(self.header_dir), [])

    def test_leading_save_writes_the_current_selection(self):
        viewer = Viewer(self.header_dir)
        viewer.selected_indices = [0, 2]
        with mock.patch.object(select.Command_Engine, "command_failed") as failed:
            select.run(viewer, ['save', 'picked'])
            # A name that already ends in .txt is used as given.
            select.run(viewer, ['save', 'kept.txt'])
        failed.assert_not_called()
        self.assertEqual(sorted(os.listdir(self.header_dir)), ["kept.txt", "picked.txt"])
        self.assertEqual(
            Path(self.header_dir, "picked.txt").read_text(encoding="utf-8"), "one\nthree\n"
        )

    def test_save_creates_the_folder_only_when_it_writes(self):
        # The folder used to be created before the empty-selection check, and
        # before a FASTA save that then failed for lack of sequences.
        folder = Path(self.header_dir, "Header_Lists")
        missing = str(Path(self.header_dir, "no_such_source.fasta"))
        viewer = Viewer(self.header_dir)
        with mock.patch.object(select.cfg, "HEADER_LIST_DIR", str(folder), create=True), \
                mock.patch.object(select.cfg, "NODE_FASTA_FILE", missing, create=True), \
                mock.patch.object(select.Command_Engine, "command_failed") as failed:
            select.run(viewer, ['save', 'picked.txt'])
            self.assertFalse(folder.exists())

            viewer.selected_indices = [0]
            select.run(viewer, ['save', 'picked.fasta'])
            failed.assert_called_once()
            self.assertFalse(folder.exists())

            select.run(viewer, ['save', 'picked.txt'])
        failed.assert_called_once()
        self.assertEqual(Path(folder, "picked.txt").read_text(encoding="utf-8"), "one\n")

    def test_saved_headers_are_written_in_ascending_node_order(self):
        # The viewer's selection is a set, so its iteration order is not node order.
        viewer = Viewer(self.header_dir)
        viewer.selected_indices = [2, 0]
        select.run(viewer, ['save', 'reversed.txt'])
        self.assertEqual(
            Path(self.header_dir, "reversed.txt").read_text(encoding="utf-8"), "one\nthree\n"
        )

    def test_saved_fasta_records_are_written_in_ascending_node_order(self):
        viewer = Viewer(self.header_dir)
        viewer.selected_indices = [2, 0]
        viewer._selected_fasta_records = [("one", "MKT"), ("two", "MAA"), ("three", "MCC")]
        with mock.patch.object(select.Command_Engine, "command_failed") as failed:
            select.run(viewer, ['save', 'ordered.fasta'])
        failed.assert_not_called()
        self.assertEqual(
            read_fasta(str(Path(self.header_dir, "ordered.fasta"))),
            (["one", "three"], ["MKT", "MCC"]),
        )

    def test_save_refuses_a_path_and_writes_nothing(self):
        # os.path.join(HEADER_LIST_DIR, name) used to drop the directory for an
        # absolute name, and "..\" climbed out of it.
        root = Path(self.header_dir)
        header_dir = root / "Header_Lists"
        outside = root / "outside"
        outside.mkdir()
        names = (str(outside / "escaped.txt"), r"..\escaped.txt", "../escaped.fasta",
                 r"sub\picked.txt", "picked.txt:hidden")
        with mock.patch.object(select.cfg, "HEADER_LIST_DIR", str(header_dir), create=True):
            for name in names:
                with self.subTest(name=name):
                    viewer = Viewer(self.header_dir)
                    viewer.selected_indices = [0]
                    with mock.patch.object(select.Command_Engine, "command_failed") as failed:
                        select.run(viewer, ['save', name])
                    failed.assert_called_once()
                    self.assertRegex(str(failed.call_args.args[1]),
                                     "path separators|unsupported characters")
        self.assertEqual(os.listdir(outside), [])
        self.assertEqual(os.listdir(root), ["outside"])

    def test_fasta_save_writes_the_canonical_records_the_viewer_holds(self):
        # Used to re-read NODE_FASTA_FILE with SeqIO and look nodes up by its
        # raw headers, so every record whose header sanitizing changed was
        # reported missing from the source FASTA.
        source = tempfile.TemporaryDirectory()
        self.addCleanup(source.cleanup)
        fasta = Path(source.name, "source.fasta")
        fasta.write_text(
            ">WP_012345678.1 hypothetical protein [Escherichia coli]\nMKVLAAGLL\n"
            ">sp|P69905|HBA_HUMAN Hemoglobin subunit alpha\nMVLSPADKTN\n"
            ">plain_header\nMKTAYIAKQR\n",
            encoding="utf-8",
        )
        headers, sequences, _ = load_sanitized_fasta(str(fasta), report=False)
        self.assertNotIn(headers[0], fasta.read_text(encoding="utf-8"))
        for holds in ("_selected_fasta_records", "sequences_map"):
            with self.subTest(holds=holds):
                viewer = Viewer(self.header_dir)
                viewer.full_headers = list(headers)
                viewer.selected_indices = [0, 1, 2]
                if holds == "_selected_fasta_records":
                    viewer._selected_fasta_records = list(zip(headers, sequences))
                else:
                    viewer.sequences_map = dict(zip(headers, sequences))
                with mock.patch.object(select.cfg, "NODE_FASTA_FILE", str(fasta), create=True), \
                        mock.patch.object(select.Command_Engine, "command_failed") as failed:
                    select.run(viewer, ['save', 'picked.fasta'])
                failed.assert_not_called()
                self.assertEqual(
                    read_fasta(str(Path(self.header_dir, "picked.fasta"))),
                    (list(headers), list(sequences)),
                )

    def test_fasta_save_without_loaded_sequences_fails_without_writing(self):
        viewer = Viewer(self.header_dir)
        viewer.selected_indices = [0]
        missing = str(Path(self.header_dir).parent / "no_such_source.fasta")
        with mock.patch.object(select.cfg, "NODE_FASTA_FILE", missing, create=True), \
                mock.patch.object(select.Command_Engine, "command_failed") as failed:
            select.run(viewer, ['save', 'picked.fasta'])
        failed.assert_called_once()
        self.assertIn("no in-memory sequence set", str(failed.call_args.args[1]))
        self.assertEqual(os.listdir(self.header_dir), [])

    def test_the_save_name_is_one_word_and_extra_words_are_refused(self):
        # "save my list.txt" used to write my.txt and ignore the rest.
        template = "Error: Unrecognized select save argument '{}'. A file name is one word."
        for args, argument, selected in (
            (['save', 'my', 'list.txt'], 'list.txt', [0]),
            (['save', 'picked.txt', 'extra'], 'extra', [0]),
            (['save', 'a', 'b', 'c'], 'b', [0]),
            (['SAVE', 'my', 'list.fasta'], 'list.fasta', [0]),
            # Refused before the empty selection is noticed.
            (['save', 'my', 'list.txt'], 'list.txt', []),
        ):
            with self.subTest(args=args, selected=selected):
                viewer = Viewer(self.header_dir)
                viewer.selected_indices = list(selected)
                with mock.patch.object(select.Command_Engine, "command_failed") as failed, \
                        mock.patch.object(select.Command_Engine, "command_succeeded") as succeeded:
                    select.run(viewer, args)
                failed.assert_called_once()
                succeeded.assert_not_called()
                self.assertEqual(str(failed.call_args.args[1]), template.format(argument))
                self.assertEqual(viewer.console_text.text, template.format(argument))
                self.assertEqual(os.listdir(self.header_dir), [])

    def test_fasta_endings_save_sequences_in_any_case(self):
        # Only .fasta was FASTA; hits.fa became the header list hits.fa.txt.
        endings = (".fasta", ".fa", ".faa", ".fas", ".FA", ".Faa", ".FASTA", ".fAs")
        viewer = Viewer(self.header_dir)
        viewer.selected_indices = [2, 0]
        viewer._selected_fasta_records = [("one", "MKT"), ("two", "MAA"), ("three", "MCC")]
        with mock.patch.object(select.Command_Engine, "command_failed") as failed:
            for index, ending in enumerate(endings):
                select.run(viewer, ['save', f"hits{index}{ending}"])
        failed.assert_not_called()
        self.assertEqual(
            sorted(os.listdir(self.header_dir)), sorted(f"hits{i}{e}" for i, e in enumerate(endings))
        )
        for index, ending in enumerate(endings):
            with self.subTest(ending=ending):
                self.assertEqual(
                    read_fasta(str(Path(self.header_dir, f"hits{index}{ending}"))),
                    (["one", "three"], ["MKT", "MCC"]),
                )

    def test_a_saved_file_is_read_back_by_an_at_file_selection(self):
        # select save hits.fa used to write the header list hits.fa.txt, which
        # @hits.fa@ read; saving FASTA under .fa must not lose that round trip.
        for index, name in enumerate(("hits.fasta", "hits.fa", "hits.faa", "hits.fas", "HITS.FA", "hits.txt", "hits")):
            name = f"{index}_{name}"
            with self.subTest(name=name):
                viewer = Viewer(self.header_dir)
                viewer.selected_indices = [2, 0]
                viewer._selected_fasta_records = [("one", "MKT"), ("two", "MAA"), ("three", "MCC")]
                with mock.patch.object(select.Command_Engine, "command_failed") as failed:
                    select.run(viewer, ['save', name])
                    viewer.selected_indices = []
                    select.run(viewer, [f'@{name}@'])
                failed.assert_not_called()
                self.assertEqual(sorted(viewer.selected_indices), [0, 2])

    def test_a_list_saved_before_fa_became_fasta_is_still_selected_by_its_name(self):
        # Then `select save hits.fa` wrote the header list hits.fa.txt.
        Path(self.header_dir, "hits.fa.txt").write_text("one\nthree\n", encoding="utf-8")
        viewer = Viewer(self.header_dir)
        with mock.patch.object(select.Command_Engine, "command_failed") as failed:
            select.run(viewer, ['@hits.fa@'])
        failed.assert_not_called()
        self.assertEqual(sorted(viewer.selected_indices), [0, 2])

    def test_other_endings_still_save_headers_with_txt_added(self):
        cases = {
            "hits.fastq": "hits.fastq.txt", "hits.csv": "hits.csv.txt", "alfa": "alfa.txt",
            "fa": "fa.txt", "pfam": "pfam.txt", "hits": "hits.txt", "hits.txt": "hits.txt",
            "other.TXT": "other.TXT", "hits.fa.txt": "hits.fa.txt", "hits.faa.txt": "hits.faa.txt",
        }
        viewer = Viewer(self.header_dir)
        viewer.selected_indices = [0, 2]
        with mock.patch.object(select.Command_Engine, "command_failed") as failed:
            for name in cases:
                select.run(viewer, ['save', name])
        failed.assert_not_called()
        self.assertEqual(sorted(os.listdir(self.header_dir)), sorted(set(cases.values())))
        for written in set(cases.values()):
            with self.subTest(written=written):
                self.assertEqual(
                    Path(self.header_dir, written).read_text(encoding="utf-8"), "one\nthree\n"
                )

    def test_help_describes_the_one_word_name_and_the_fasta_endings(self):
        with mock.patch("builtins.print") as printed:
            select.print_help()
        text = " ".join(printed.call_args.args[0].split())
        self.assertIn("FILENAME is a plain file name of one word", text)
        self.assertIn("or .fasta (also .fa, .faa, .fas) for sequences", text)
        self.assertIn("A command takes one mode; two modes that differ are refused.", text)

    def test_modes_still_work_before_and_after_the_expression(self):
        viewer = Viewer(self.header_dir)
        select.run(viewer, ['"one"'])
        select.run(viewer, ['"three"', 'add'])
        self.assertEqual(sorted(viewer.selected_indices), [0, 2])
        select.run(viewer, ['remove', '"one"'])
        self.assertEqual(viewer.selected_indices, [2])

    def test_help_lists_save_as_a_usage_not_a_mode(self):
        with mock.patch("builtins.print") as printed:
            select.print_help()
        text = printed.call_args.args[0]
        self.assertIn("select save <FILENAME>", text.split("Description:", 1)[0])
        modes = text.split("Modes:", 1)[1].split("Saving:", 1)[0]
        self.assertNotIn("save", modes)


class SelectModeTests(unittest.TestCase):
    def make_viewer(self):
        return one_node_viewer()

    def three_nodes(self, visible=(True, True, False), selected=()):
        """Nodes one, two, three; '"t"' matches two and three."""
        viewer = Viewer(".")
        viewer.visible_mask = np.array(visible)
        viewer.selected_indices = list(selected)
        return viewer

    def test_invalid_select_does_not_replace_current_selection(self):
        viewer = self.make_viewer()
        viewer.selected_indices = [0]
        select_command.run(viewer, ["#cluster_99#"])

        self.assertEqual(viewer.selected_indices, [0])
        viewer.update_selection_visual.assert_not_called()

    def test_invert_selects_only_the_visible_complement(self):
        for selected, expected in (([0], [1]), ([], [0, 1]), ([0, 1], []), ([2], [0, 1])):
            with self.subTest(selected=selected):
                viewer = self.three_nodes(selected=selected)
                select.run(viewer, ["invert"])
                self.assertEqual(sorted(viewer.selected_indices), expected)

    def test_hidden_nodes_are_never_selected(self):
        for args in (['"t"'], ['add', '"t"'], ['"t"', 'add']):
            with self.subTest(args=args):
                viewer = self.three_nodes()
                select.run(viewer, args)
                self.assertEqual(viewer.selected_indices, [1])

    def test_keep_filter_and_intersect_keep_only_selected_matches(self):
        for mode in ("keep", "filter", "intersect"):
            for args in ([mode, '"t"'], ['"t"', mode]):
                with self.subTest(args=args):
                    viewer = self.three_nodes(visible=(True, True, True), selected=[0, 1])
                    select.run(viewer, args)
                    self.assertEqual(viewer.selected_indices, [1])
                    self.assertEqual(
                        viewer.console_text.text,
                        "Filtered selection: Kept 1 node, removed 1 node.",
                    )

    def test_keep_without_a_selection_selects_nothing(self):
        viewer = self.three_nodes(visible=(True, True, True))
        select.run(viewer, ["keep", '"t"'])
        self.assertEqual(viewer.selected_indices, [])
        self.assertEqual(
            viewer.console_text.text, "Nothing to filter: No nodes are currently selected."
        )

    def test_two_different_modes_are_refused_naming_both(self):
        # The last mode used to win silently: "add subtract" subtracted.
        for args, first, second in (
            (['add', 'subtract', '"t"'], 'add', 'subtract'),
            (['"t"', 'add', 'remove'], 'add', 'remove'),
            (['add', '"t"', 'keep'], 'add', 'keep'),
            (['change', '"t"', 'add'], 'change', 'add'),
            (['keep', 'intersect', 'minus', '"t"'], 'keep', 'minus'),
            (['invert', 'add'], 'invert', 'add'),
            (['"t"', 'subtract', 'invert'], 'subtract', 'invert'),
            # The words are named as typed.
            (['ADD', 'Minus', '"t"'], 'ADD', 'Minus'),
            # Two words for one mode agree; the conflict is with the third.
            (['add', 'plus', 'subtract', '"t"'], 'add', 'subtract'),
        ):
            with self.subTest(args=args):
                viewer = self.three_nodes(selected=[1])
                with mock.patch.object(select.Command_Engine, "command_failed") as failed, \
                        mock.patch.object(select.Command_Engine, "command_succeeded") as succeeded:
                    select.run(viewer, args)
                message = f"Error: Select modes '{first}' and '{second}' conflict. Use one mode."
                failed.assert_called_once()
                succeeded.assert_not_called()
                self.assertEqual(str(failed.call_args.args[1]), message)
                self.assertEqual(viewer.console_text.text, message)
                self.assertEqual(viewer.selected_indices, [1])

    def test_the_same_mode_twice_is_accepted(self):
        # Visible nodes are one and two, so "t" matches two; node one is selected.
        for args in (['add', 'add', '"t"'], ['add', '"t"', 'add'], ['ADD', 'add', '"t"'],
                     ['add', 'plus', '"t"'], ['"t"', 'include', 'add']):
            with self.subTest(args=args):
                viewer = self.three_nodes(selected=[0])
                with mock.patch.object(select.Command_Engine, "command_failed") as failed:
                    select.run(viewer, args)
                failed.assert_not_called()
                self.assertEqual(sorted(viewer.selected_indices), [0, 1])
        for args in (['invert', 'invert'], ['change', 'change', '"one"']):
            with self.subTest(args=args):
                viewer = self.three_nodes(selected=[0])
                with mock.patch.object(select.Command_Engine, "command_failed") as failed:
                    select.run(viewer, args)
                failed.assert_not_called()
                # Inverting twice in one command inverts once.
                self.assertEqual(sorted(viewer.selected_indices), [1] if args[0] == 'invert' else [0])

    def test_two_expressions_or_invert_with_an_expression_change_nothing(self):
        for args, message in (
            (['"one"', '"two"'], "exactly one whitespace-free Boolean expression"),
            (['add', '"one"', '"two"'], "exactly one whitespace-free Boolean expression"),
            (['invert', '"one"'], "'invert' does not take expressions"),
            (['"one"', 'invert'], "'invert' does not take expressions"),
        ):
            with self.subTest(args=args):
                viewer = self.three_nodes(selected=[1])
                with mock.patch.object(select.Command_Engine, "command_failed") as failed:
                    select.run(viewer, args)
                failed.assert_called_once()
                self.assertIn(message, str(failed.call_args.args[1]))
                self.assertEqual(viewer.selected_indices, [1])

    def test_select_reset_clears_selection_and_rejects_extra_arguments(self):
        for token in ("reset", "RESET"):
            with self.subTest(token=token):
                viewer = self.three_nodes(visible=(True, True, True), selected=[0, 2])
                viewer.selected_node_idx = 0
                viewer.left_click_highlight_indices = [0, 1]
                viewer.tooltip = mock.Mock(text="node 0")
                with mock.patch.object(select.Command_Engine, "command_succeeded") as succeeded, \
                        mock.patch.object(select.Command_Engine, "command_failed") as failed:
                    select.run(viewer, [token])
                failed.assert_not_called()
                succeeded.assert_called_once_with(viewer, "Reset successful: selection.")
                self.assertEqual(viewer.selected_indices, [])
                self.assertIsNone(viewer.selected_node_idx)
                self.assertIsNone(viewer.left_click_highlight_indices)

        viewer = self.three_nodes(visible=(True, True, True), selected=[1])
        with mock.patch.object(select.Command_Engine, "command_succeeded") as succeeded, \
                mock.patch.object(select.Command_Engine, "command_failed") as failed:
            select.run(viewer, ["reset", "extra"])
        succeeded.assert_not_called()
        failed.assert_called_once()
        self.assertIn("takes no extra arguments", str(failed.call_args.args[1]))
        self.assertEqual(viewer.selected_indices, [1])


if __name__ == "__main__":
    unittest.main()
