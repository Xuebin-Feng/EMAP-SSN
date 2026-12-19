"""Boolean selection expressions (Command_Engine): syntax, context validation and
what each predicate matches."""

import io
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import Command_Engine
import EMAPSSN_Config as cfg


class FakeAlignmentRows:
    def __init__(self, columns):
        self.columns = {
            (int(column), str(residue).upper()): np.asarray(mask, dtype=bool)
            for (column, residue), mask in columns.items()
        }

    def bulk_residue_check(self, column, residue):
        return self.columns.get(
            (int(column), str(residue).upper()),
            np.zeros(3, dtype=bool),
        )


class StrictExpressionTests(unittest.TestCase):
    def setUp(self):
        self.headers = ["node_a", "node_b", "node_c"]
        self.viewer_to_aln = np.array([0, 1, 2], dtype=int)
        self.valid_indices = np.array([0, 1, 2], dtype=int)
        self.alignment = SimpleNamespace(
            aln=FakeAlignmentRows(
                {
                    (0, "A"): [False, False, False],
                    (0, "R"): [True, False, False],
                    (0, "H"): [False, True, False],
                    (0, "K"): [False, False, True],
                    (1, "R"): [True, False, False],
                    (2, "K"): [True, False, True],
                    (3, "K"): [False, True, False],
                    (4, "A"): [True, True, False],
                }
            ),
            label_to_col={"10": 0, "10.1": 1, "-1": 2, "-1.1": 3, "0": 4},
            col_to_label={0: "10", 1: "10.1", 2: "-1", 3: "-1.1", 4: "0"},
        )
        self.metadata = {
            "Length": {
                "type": "number",
                "values": np.array([100.0, 200.0, 300.0]),
            },
            "Organism": {
                "type": "text",
                "values": np.array(["alpha", "beta", "gamma"], dtype=object),
            },
        }

    def evaluate(self, expression, **overrides):
        arguments = {
            "cluster_labels": np.array([1, 2, -1]),
            "group_labels": [{"alpha"}, set(), {"omega"}],
            "alignment": self.alignment,
            "metadata": self.metadata,
        }
        arguments.update(overrides)
        return Command_Engine.parse_advanced_expression(
            expression,
            self.viewer_to_aln,
            self.valid_indices,
            self.headers,
            **arguments,
        )

    def test_existing_cluster_noise_and_group_targets_evaluate(self):
        np.testing.assert_array_equal(self.evaluate("#cluster_1#"), [True, False, False])
        np.testing.assert_array_equal(self.evaluate("#noise#"), [False, False, True])
        np.testing.assert_array_equal(self.evaluate("#ALPHA#"), [True, False, False])

    def test_classifier_distinguishes_valid_plain_and_malformed_arguments(self):
        valid = (
            '"node"',
            "@missing.txt@",
            "#missing#",
            "{Missing>1}",
            "P106",
            "(RHK)71",
            "$sele$",
            "(#alpha#|#omega#)&!A10",
        )
        for text in valid:
            with self.subTest(text=text):
                result = Command_Engine.classify_selection_expression(text)
                self.assertEqual(
                    result.kind,
                    Command_Engine.SelectionClassificationKind.VALID_EXPRESSION,
                )
                self.assertIsNotNone(result.expression)

        for text in ("virids", "target_logo.svg", "active_site"):
            with self.subTest(text=text):
                result = Command_Engine.classify_selection_expression(text)
                self.assertEqual(
                    result.kind,
                    Command_Engine.SelectionClassificationKind.NOT_EXPRESSION,
                )

        for text in ("#missing", "{Length}", "P106&", "K-1", "(RHK)-1"):
            with self.subTest(text=text):
                result = Command_Engine.classify_selection_expression(text)
                self.assertEqual(
                    result.kind,
                    Command_Engine.SelectionClassificationKind.MALFORMED_EXPRESSION,
                )
                self.assertIsInstance(result.error, Command_Engine.SelectionExpressionError)

    def test_native_selection_atom_and_operator_precedence(self):
        np.testing.assert_array_equal(
            self.evaluate("$sele$", selection_mask=np.array([False, True, False])),
            [False, True, False],
        )
        np.testing.assert_array_equal(
            self.evaluate("#alpha#|#omega#&#cluster_2#"),
            [True, False, False],
        )
        np.testing.assert_array_equal(
            self.evaluate("(#alpha#|#omega#)^#cluster_2#"),
            [True, True, True],
        )

    def test_canonical_cluster_spelling_and_ambiguity(self):
        np.testing.assert_array_equal(
            self.evaluate(
                "#cluster_0#",
                cluster_labels=np.array([0, 1, -1]),
                group_labels=[set(), set(), set()],
            ),
            [True, False, False],
        )
        np.testing.assert_array_equal(
            self.evaluate(
                "#cluster_001#",
                cluster_labels=np.array([1, 2, -1]),
                group_labels=[{"cluster_001"}, set(), set()],
            ),
            [True, False, False],
        )
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "ambiguous"):
            self.evaluate(
                "#cluster_0#",
                cluster_labels=np.array([0, 1, -1]),
                group_labels=[{"cluster_0"}, set(), set()],
            )

    def test_missing_cluster_group_and_noise_raise_context_errors(self):
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "cluster_99"):
            self.evaluate("#cluster_99#")
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "Group 'missing'"):
            self.evaluate("#missing#")
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "Noise does not exist"):
            self.evaluate("#noise#", cluster_labels=np.array([1, 2, 2]))

    def test_available_target_suggestions_are_capped_at_ten(self):
        labels = np.arange(1, 13, dtype=int)
        with self.assertRaises(Command_Engine.SelectionContextError) as raised:
            Command_Engine.parse_advanced_expression(
                "#cluster_99#",
                np.full(12, -1, dtype=int),
                np.array([], dtype=int),
                [f"node_{index}" for index in range(12)],
                cluster_labels=labels,
                group_labels=[set() for _ in range(12)],
            )
        self.assertIn("(+2 more)", str(raised.exception))

    def test_alignment_context_and_displayed_position_are_required(self):
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "no alignment"):
            self.evaluate("A10", alignment=None)
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "position '11'"):
            self.evaluate("A11")
        with self.assertRaisesRegex(Command_Engine.SelectionExpressionError, "not a valid"):
            self.evaluate("A10..1")
        np.testing.assert_array_equal(self.evaluate("A10"), [False, False, False])

    def test_negative_positions_require_parentheses_and_support_boolean_logic(self):
        np.testing.assert_array_equal(
            self.evaluate("K(-1)&!A0"),
            [False, False, True],
        )
        np.testing.assert_array_equal(
            self.evaluate("K(-1.1)"),
            [False, True, False],
        )

        for expression, replacement in (("K-1", "K(-1)"), ("K-1.1", "K(-1.1)")):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(
                    Command_Engine.SelectionExpressionError,
                    re.escape(replacement),
                ):
                    self.evaluate(expression)

    def test_grouped_amino_acids_match_explicit_or_expression(self):
        expected = self.evaluate("R10|H10|K10")
        np.testing.assert_array_equal(self.evaluate("(RHK)10"), expected)
        np.testing.assert_array_equal(self.evaluate("(rrhk)10"), expected)
        np.testing.assert_array_equal(
            self.evaluate("(RHK)10&!A0"),
            [False, False, True],
        )

    def test_grouped_amino_acids_support_insertion_and_negative_positions(self):
        np.testing.assert_array_equal(
            self.evaluate("(RHK)10.1"),
            [True, False, False],
        )
        np.testing.assert_array_equal(
            self.evaluate("(RHK)(-1)"),
            [True, False, True],
        )
        np.testing.assert_array_equal(
            self.evaluate("(RHK)(-1.1)"),
            [False, True, False],
        )

    def test_grouped_amino_acids_deduplicate_and_validate_targets(self):
        np.testing.assert_array_equal(
            self.evaluate("(RRHK)10"),
            self.evaluate("(RHK)10"),
        )
        with self.assertRaisesRegex(
            Command_Engine.SelectionExpressionError,
            "at least two one-letter residue symbols",
        ):
            self.evaluate("(R)10")
        with self.assertRaisesRegex(
            Command_Engine.SelectionExpressionError,
            re.escape("(RHK)(-1)"),
        ):
            self.evaluate("(RHK)-1")

    def test_empty_or_malformed_target_does_not_produce_scalar_mask(self):
        with self.assertRaisesRegex(Command_Engine.SelectionExpressionError, "malformed targets"):
            self.evaluate("{}")

    def test_metadata_property_format_type_and_value_are_validated(self):
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "property 'Missing'"):
            self.evaluate("{Missing=1}")
        with self.assertRaisesRegex(Command_Engine.SelectionExpressionError, "missing a comparison value"):
            self.evaluate("{Length>}")
        with self.assertRaisesRegex(Command_Engine.SelectionExpressionError, "not numeric"):
            self.evaluate("{Length=large}")
        with self.assertRaisesRegex(Command_Engine.SelectionExpressionError, "not supported for text"):
            self.evaluate("{Organism>alpha}")

        np.testing.assert_array_equal(
            self.evaluate("{length>999}"),
            [False, False, False],
        )

    def gravy(self, expression):
        metadata = dict(self.metadata)
        metadata["GRAVY"] = {"type": "number", "values": np.array([-1.2, -0.4, 0.3])}
        return self.evaluate(expression, metadata=metadata)

    def test_metadata_ranges_take_parenthesised_negative_bounds(self):
        """GRAVY is usually negative, so its ranges need negative bounds."""
        np.testing.assert_array_equal(self.gravy("{GRAVY=(-1)-0}"), [False, True, False])
        np.testing.assert_array_equal(self.gravy("{GRAVY=(-1.5)-(-0.5)}"), [True, False, False])
        np.testing.assert_array_equal(self.gravy("{GRAVY==(-0.5)-1}"), [False, True, True])
        np.testing.assert_array_equal(self.gravy("{GRAVY=(-1)-0}|#cluster_2#"), [False, True, False])
        np.testing.assert_array_equal(self.gravy("{Length=150-300}"), [False, True, True])
        # Single values never needed parentheses, and may have them.
        np.testing.assert_array_equal(self.gravy("{GRAVY>=-1}"), [False, True, True])
        np.testing.assert_array_equal(self.gravy("{GRAVY>=(-1)}"), [False, True, True])

    def test_an_unparenthesised_negative_bound_is_explained(self):
        for expression in ("{GRAVY=-1-0}", "{GRAVY=-1.5--0.5}", "{GRAVY=0--1}"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(Command_Engine.SelectionExpressionError,
                                            r"must be written in parentheses.*\(-1\)-0"):
                    self.gravy(expression)
        with self.assertRaisesRegex(Command_Engine.SelectionExpressionError, "not numeric"):
            self.gravy("{GRAVY>(-1)-0}")

    def test_property_names_may_contain_periods(self):
        metadata = dict(self.metadata)
        metadata["pI.calc"] = {"type": "number", "values": np.array([6.5, 7.2, 8.0])}
        np.testing.assert_array_equal(self.evaluate("{pI.calc>7}", metadata=metadata), [False, True, True])
        np.testing.assert_array_equal(self.evaluate("{pI.calc>=7.5}", metadata=metadata), [False, False, True])
        # Property names still match case-insensitively.
        np.testing.assert_array_equal(self.evaluate("{PI.CALC<7}", metadata=metadata), [True, False, False])
        np.testing.assert_array_equal(self.evaluate("{Length>1.5}", metadata=metadata), [True, True, True])
        np.testing.assert_array_equal(self.evaluate("{pI.calc=6-7.5}", metadata=metadata), [True, True, False])
        self.assertEqual(
            Command_Engine.classify_selection_expression("{pI.calc>7}").kind,
            Command_Engine.SelectionClassificationKind.VALID_EXPRESSION,
        )
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "property 'pI.missing'"):
            self.evaluate("{pI.missing>7}", metadata=metadata)

    def test_the_metadata_pattern_splits_a_dotted_property_from_its_value(self):
        pattern = Command_Engine._METADATA_QUERY_PATTERN
        for text, groups in (
            ("pI.calc>=7.5", ("pI.calc", ">=", "7.5")),
            ("Length>1.5", ("Length", ">", "1.5")),
            ("GRAVY=(-1)-0", ("GRAVY", "=", "(-1)-0")),
            ("pI.calc!=7", ("pI.calc", "!=", "7")),
        ):
            with self.subTest(text=text):
                self.assertEqual(pattern.fullmatch(text).groups(), groups)

    def test_missing_file_raises_but_existing_empty_file_is_valid(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(cfg, "HEADER_LIST_DIR", temp_dir):
                with self.assertRaisesRegex(Command_Engine.SelectionContextError, "missing.txt"):
                    self.evaluate("@missing.txt@")

                open(os.path.join(temp_dir, "empty.txt"), "w", encoding="utf-8").close()
                np.testing.assert_array_equal(
                    self.evaluate("@empty.txt@"),
                    [False, False, False],
                )

    def test_invalid_branch_aborts_combined_expression(self):
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "cluster_99"):
            self.evaluate('"node"|#cluster_99#')

    def test_error_report_uses_overlay_summary_and_terminal_details(self):
        viewer = SimpleNamespace(console_text=SimpleNamespace(text=""))
        error = Command_Engine.SelectionContextError(
            "Group 'missing' does not exist.\nAvailable groups: alpha"
        )
        output = io.StringIO()
        with redirect_stdout(output):
            Command_Engine.report_selection_error(
                viewer,
                "#missing#",
                error,
                "Selection",
            )

        self.assertEqual(
            viewer.console_text.text,
            "Selection error: Group 'missing' does not exist.",
        )
        terminal_text = output.getvalue()
        self.assertIn("Available groups: alpha", terminal_text)
        self.assertIn("Expression: #missing#", terminal_text)
        self.assertIn("no changes were applied", terminal_text)


class MetadataPredicateTests(unittest.TestCase):
    """Which nodes a {PROPERTY OPERATOR VALUE} predicate matches."""

    def evaluate(self, expression):
        metadata = {
            "Organism": {
                "type": "text",
                "values": np.array(["Escherichia coli", "Bacillus", "coliform"], dtype=object),
            },
            "Length": {"type": "number", "values": np.array([100.0, 200.0, 300.0])},
            # NaN where a sequence has no hydropathy-scored residue.
            "GRAVY": {"type": "number", "values": np.array([-0.5, np.nan, 0.25])},
        }
        return Command_Engine.parse_advanced_expression(
            expression,
            np.full(3, -1, dtype=int),
            np.array([], dtype=int),
            ["node_a", "node_b", "node_c"],
            metadata=metadata,
        )

    def assert_matches(self, cases):
        for expression, expected in cases:
            with self.subTest(expression=expression):
                np.testing.assert_array_equal(self.evaluate(expression), expected)

    def test_text_equality_is_a_case_insensitive_substring_match(self):
        self.assert_matches((
            ("{Organism=coli}", [True, False, True]),
            ("{Organism==coli}", [True, False, True]),
            ("{Organism=COLI}", [True, False, True]),
            ("{organism=Bacil}", [False, True, False]),
        ))

    def test_wildcards_make_text_equality_a_whole_value_pattern(self):
        self.assert_matches((
            ("{Organism=*coli}", [True, False, False]),
            ("{Organism=coli*}", [False, False, True]),
            ("{Organism=*COLI*}", [True, False, True]),
            ("{Organism=?acillus}", [False, True, False]),
            # A substring match would find "bacill" in "bacillus".
            ("{Organism=bacill?}", [False, False, False]),
        ))

    def test_not_equal_negates_the_text_match(self):
        self.assert_matches((
            ("{Organism!=coli}", [False, True, False]),
            ("{Organism!=*coli}", [False, True, True]),
        ))

    def test_quotes_around_a_text_value_are_ignored(self):
        self.assert_matches((
            ('{Organism="coli"}', [True, False, True]),
            ("{Organism='coli'}", [True, False, True]),
            ('{Organism!="coli"}', [False, True, False]),
            # Quotes delimit wildcard patterns too: the quoted pattern matched
            # nothing, and its != form selected every node.
            ('{Organism="*coli"}', [True, False, False]),
            ("{Organism='coli*'}", [False, False, True]),
            ('{Organism!="*coli"}', [False, True, True]),
        ))

    def test_numeric_comparisons(self):
        self.assert_matches((
            ("{Length=200}", [False, True, False]),
            ("{Length==200.0}", [False, True, False]),
            ("{Length!=200}", [True, False, True]),
            ("{Length<=200}", [True, True, False]),
            ("{Length<200}", [True, False, False]),
            ("{Length>=200}", [False, True, True]),
            ("{Length>200}", [False, False, True]),
        ))

    def test_numeric_comparisons_skip_missing_values(self):
        # != skips a missing value like every other comparison (it used to
        # select it); the ! operator still selects the complement.
        self.assert_matches((
            ("{GRAVY!=-0.5}", [False, False, True]),
            ("{GRAVY=-0.5}", [True, False, False]),
            ("{GRAVY>=-0.5}", [True, False, True]),
            ("{GRAVY<1}", [True, False, True]),
            ("{GRAVY=(-1)-1}", [True, False, True]),
            ("!{GRAVY=-0.5}", [False, True, True]),
        ))


class HeaderListFileTests(unittest.TestCase):
    """Which nodes an @file@ header list in cfg.HEADER_LIST_DIR selects."""

    HEADERS = ["Alpha", "Alpha_2", "beta_7", "MKVL"]

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.header_dir = temp_dir.name
        patcher = mock.patch.object(
            cfg, "HEADER_LIST_DIR", self.header_dir
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        # Lists with entries that match no node print a warning.
        self.output = io.StringIO()
        output_patcher = mock.patch.object(sys, "stdout", self.output)
        output_patcher.start()
        self.addCleanup(output_patcher.stop)

    def write_list(self, name, text):
        path = os.path.join(self.header_dir, name)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)

    def write_bytes(self, name, data):
        with open(os.path.join(self.header_dir, name), "wb") as handle:
            handle.write(data)

    def test_plain_list_matches_whole_headers_ignoring_case_and_outer_spaces(self):
        self.write_list("picked.txt", "ALPHA\n  beta_7  \n\nAlp\n")
        # A name without .txt or .fasta reads <name>.txt; "Alp" is no
        # substring match and "Alpha" does not select "Alpha_2".
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(self.HEADERS, "picked"),
            [True, False, True, False],
        )

    def test_fasta_list_reads_only_header_lines(self):
        self.write_list("picked.fasta", ">beta_7\nMKVL\n>alpha\nMKVLAAA\n")
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(self.HEADERS, "picked.fasta"),
            [True, False, True, False],
        )

    def test_ncbi_list_matches_the_accessions_in_headers(self):
        headers = [
            "WP_012345678.1",
            "XP_000111222.3|desc",
            "AAB12345.2|x",
            "WP_999999999.1",
        ]
        self.write_list(
            "accessions.txt",
            "wp_012345678.1\nXP_000111222.3 some description\nAAB12345.2\nnot listed\n",
        )
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(headers, "[NCBI]accessions.txt"),
            [True, True, True, False],
        )

    def test_pdb_list_matches_the_ids_in_headers(self):
        headers = ["1ABC_A", "pdb|2XYZ|B", "3DEF_C", "9QQQ"]
        self.write_list("structures.txt", "1abc\n2XYZ_B\n9QQQ chain\n")
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(headers, "[PDB]structures"),
            [True, True, False, True],
        )

    def test_expression_atoms_read_the_list_with_its_prefix(self):
        self.write_list("structures.txt", "3DEF\n")
        self.write_list("picked.txt", "MKVL\n")
        headers = ["1ABC_A", "3DEF_C", "MKVL"]
        np.testing.assert_array_equal(
            Command_Engine.parse_advanced_expression(
                "@[PDB]structures@|@picked@",
                np.full(3, -1, dtype=int),
                np.array([], dtype=int),
                headers,
            ),
            [False, True, True],
        )

    def test_missing_list_selects_nothing_and_warns(self):
        output = io.StringIO()
        with redirect_stdout(output):
            mask = Command_Engine.evaluate_file_mask(self.HEADERS, "absent")
        np.testing.assert_array_equal(mask, [False, False, False, False])
        self.assertEqual(
            output.getvalue(),
            f"Warning: Could not find file 'absent.txt' in {self.header_dir}\n",
        )

    def test_a_byte_order_mark_does_not_hide_the_first_entry(self):
        # Windows Notepad can save UTF-8 with a byte-order mark, which plain
        # utf-8 decoding left on the first line.
        for name, text in (
            ("marked.txt", "﻿Alpha\nbeta_7\n"),
            ("marked.fasta", "﻿>Alpha\nMKVL\n>beta_7\nMKVL\n"),
        ):
            with self.subTest(name=name):
                self.write_bytes(name, text.encode("utf-8"))
                np.testing.assert_array_equal(
                    Command_Engine.evaluate_file_mask(self.HEADERS, name),
                    [True, False, True, False],
                )

    def test_entries_match_the_sanitized_headers_that_networks_store(self):
        # Networks store headers through sanitize_header: whitespace runs
        # become "_", brackets parentheses, and characters such as / "_".
        # An entry that is already canonical, as `select save` writes it,
        # still matches.
        headers = ["A_first_sequence", "Kinase_(Homo_sapiens)", "PF00069_x_y", "A"]
        for name, text in (
            (
                "source.fasta",
                ">A first sequence\nMKVL\n>Kinase [Homo sapiens]\nMKVL\n"
                ">PF00069 x/y\nMKVL\n",
            ),
            ("source.txt", "a  FIRST sequence\nKinase_(Homo_sapiens)\nPF00069 x/y\n"),
        ):
            with self.subTest(name=name):
                self.write_list(name, text)
                np.testing.assert_array_equal(
                    Command_Engine.evaluate_file_mask(headers, name),
                    [True, True, True, False],
                )
        self.assertEqual(self.output.getvalue(), "")

    def test_ids_followed_by_an_underscore_select_their_nodes(self):
        # Sanitizing turns the spaces around an ID into "_", which \b counted
        # as part of the ID's word. The last header of each case is a near miss.
        cases = (
            (
                "[NCBI]accessions.txt",
                "WP_012345678.1\nXP_000111222.3 desc\nAAB12345.2\n",
                [
                    "WP_012345678.1_hypothetical_protein_(Escherichia_coli)",
                    "Escherichia_coli_XP_000111222.3",
                    "AAB12345.2_x",
                    "WP_012345678.2_hypothetical_protein",
                ],
            ),
            (
                "[PDB]structures.txt",
                "1abc\n2XYZ_B\n5JKL\n",
                ["1ABC_A_Crystal_structure", "2XYZ_B_thing", "Model_5JKL_B", "4GHI_A_other"],
            ),
        )
        for target, text, headers in cases:
            with self.subTest(target=target):
                self.write_list(target.split("]")[1], text)
                np.testing.assert_array_equal(
                    Command_Engine.evaluate_file_mask(headers, target),
                    [True, True, True, False],
                )

    def test_a_list_that_is_not_utf8_is_refused_rather_than_read_lossily(self):
        # Undecodable bytes used to be dropped: a Windows-1252 "é" vanished
        # from its entry, and a UTF-16 list matched nothing, without a word.
        for name, data in (
            ("latin.txt", "Protéine X\nAlpha\n".encode("cp1252")),
            ("wide.txt", "﻿Alpha\r\nbeta_7\r\n".encode("utf-16-le")),
        ):
            with self.subTest(name=name):
                self.write_bytes(name, data)
                with self.assertRaisesRegex(
                    Command_Engine.SelectionContextError,
                    re.escape(f"'{name}' is not UTF-8 text"),
                ):
                    Command_Engine.evaluate_file_mask(self.HEADERS, name)

    def test_entries_that_select_no_node_are_reported(self):
        # "ALPHA" repeats "Alpha"; an [NCBI] entry without an accession cannot
        # match at all.
        self.write_list("picked.txt", "Alpha\ngamma\nALPHA\nAlp\n")
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(self.HEADERS, "picked.txt"),
            [True, False, False, False],
        )
        self.write_list("accessions.txt", "WP_012345678.1 kinase\nhypothetical protein\nXP_1.1\n")
        Command_Engine.evaluate_file_mask(["WP_012345678.1_kinase"], "[NCBI]accessions.txt")
        self.assertEqual(
            self.output.getvalue(),
            "Warning: 2 of 3 entries in 'picked.txt' matched no node:\n"
            "  gamma\n"
            "  Alp\n"
            "Warning: 2 of 3 entries in 'accessions.txt' matched no node:\n"
            "  hypothetical_protein\n"
            "  XP_1.1\n",
        )

    def test_the_report_names_at_most_ten_entries(self):
        self.write_list("many.txt", "".join(f"missing_{n}\n" for n in range(12)))
        Command_Engine.evaluate_file_mask(self.HEADERS, "many.txt")
        self.assertEqual(
            self.output.getvalue().splitlines(),
            ["Warning: 12 of 12 entries in 'many.txt' matched no node:"]
            + [f"  missing_{n}" for n in range(10)]
            + ["  ... (+2 more)"],
        )

    def test_the_report_reaches_a_viewer_pipe_intact(self):
        # A Viewer that an MCP client starts prints to a pipe or a log file,
        # which Python opens in the ANSI code page on Windows; the Viewer's
        # startup switches it to UTF-8 before any command runs.
        from utilities.Output_Streams import configure_output_streams

        self.write_list("enzymes.txt", "Alpha\nα-amylase\n")
        pipe = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        configure_output_streams([pipe])
        with redirect_stdout(pipe):
            mask = Command_Engine.evaluate_file_mask(self.HEADERS, "enzymes.txt")
        pipe.flush()
        np.testing.assert_array_equal(mask, [True, False, False, False])
        self.assertIn("  α-amylase".encode("utf-8"), pipe.buffer.getvalue())

    def test_list_names_that_are_paths_are_refused_before_any_file_access(self):
        # The web agent and MCP clients write expressions too. A path makes
        # os.path.join drop the header-list folder, and on Windows merely
        # checking whether \\host\share\name exists offers the user's
        # credentials to that host.
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        secret = os.path.join(outside.name, "secret.txt")
        with open(secret, "w", encoding="utf-8") as handle:
            handle.write("Alpha\n")
        os.mkdir(os.path.join(self.header_dir, "sub"))
        self.write_list(os.path.join("sub", "nested.txt"), "Alpha\n")
        names = (
            secret,  # absolute
            "C:secret.txt",  # relative to drive C's current folder
            "\\secret.txt",  # the current drive's root
            "\\\\host\\share\\secret.txt",
            "..",
            "..\\secret.txt",
            "../secret.txt",
            "sub\\nested.txt",
            "sub/nested.txt",
            "[NCBI]..\\secret.txt",
        )
        refusal = "must be a plain file name in the header list folder"
        # Stand-ins, so that a regression cannot reach a real share either.
        isfile = mock.Mock(return_value=False)
        opener = mock.Mock(side_effect=AssertionError("a header list was opened"))
        with mock.patch("os.path.isfile", isfile), \
                mock.patch.object(Command_Engine, "open", opener, create=True):
            for name in names:
                with self.subTest(name=name):
                    with self.assertRaisesRegex(Command_Engine.SelectionContextError, refusal):
                        Command_Engine.evaluate_file_mask(self.HEADERS, name)
                    with self.assertRaisesRegex(Command_Engine.SelectionContextError, refusal):
                        Command_Engine.parse_advanced_expression(
                            f"@{name}@",
                            np.full(4, -1, dtype=int),
                            np.array([], dtype=int),
                            self.HEADERS,
                        )
        isfile.assert_not_called()
        opener.assert_not_called()
        self.assertEqual(self.output.getvalue(), "")

        with self.assertRaises(Command_Engine.SelectionContextError) as caught:
            Command_Engine.evaluate_file_mask(self.HEADERS, "\\\\host\\share\\secret.txt")
        self.assertEqual(
            str(caught.exception),
            "Selection file '\\\\host\\share\\secret.txt' must be a plain file name in "
            "the header list folder.\n"
            "Filename must not include a directory or path separators.\n"
            f"Header list folder: {self.header_dir}",
        )

    def test_every_fasta_ending_reads_the_header_lines_in_any_case(self):
        # The endings `select save` writes sequences under: a file with one is
        # read as FASTA and is found under the name as given.
        self.assertEqual(Command_Engine.FASTA_EXTENSIONS, (".fa", ".faa", ".fas", ".fasta"))
        endings = (".fa", ".faa", ".fas", ".fasta", ".FA", ".Faa", ".FAS", ".FASTA")
        for index, ending in enumerate(endings):
            name = f"picked{index}{ending}"
            self.write_list(name, ">beta_7\nMKVL\n>alpha\nMKVLAAA\n")
            with self.subTest(name=name):
                np.testing.assert_array_equal(
                    Command_Engine.evaluate_file_mask(self.HEADERS, name),
                    [True, False, True, False],
                )

    def test_a_fasta_ending_name_is_read_as_given_and_not_given_txt(self):
        self.write_list("hits.fa", ">beta_7\nMKVL\n")
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(self.HEADERS, "hits.fa"),
            [False, False, True, False],
        )
        # A name that only ends like an ending, without the dot, still reads <name>.txt.
        self.write_list("alfa.txt", "Alpha\n")
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(self.HEADERS, "alfa"),
            [True, False, False, False],
        )

    def test_an_older_header_list_saved_as_name_fa_txt_is_still_read(self):
        # Before .fa, .faa and .fas were FASTA endings, `select save hits.fa`
        # wrote the header list hits.fa.txt, and @hits.fa@ read it.
        for index, ending in enumerate((".fa", ".faa", ".fas", ".FA", ".Faa")):
            name = f"older{index}{ending}"
            self.write_list(name + ".txt", "ALPHA\n  beta_7  \n\nAlp\n")
            with self.subTest(name=name):
                Command_Engine._validate_file_target(name)
                np.testing.assert_array_equal(
                    Command_Engine.evaluate_file_mask(self.HEADERS, name),
                    [True, False, True, False],
                )

    def test_the_exact_name_wins_over_name_txt_when_both_exist(self):
        self.write_list("hits.fa", ">beta_7\nMKVL\n")
        self.write_list("hits.fa.txt", "Alpha\n")
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(self.HEADERS, "hits.fa"),
            [False, False, True, False],
        )

    def test_only_the_endings_that_became_fasta_fall_back_to_name_txt(self):
        # .fasta always meant FASTA: hits.fasta.txt was never what @hits.fasta@ read.
        self.write_list("hits.fasta.txt", "Alpha\n")
        with self.assertRaises(Command_Engine.SelectionContextError) as caught:
            Command_Engine._validate_file_target("hits.fasta")
        self.assertIn("Selection file 'hits.fasta' does not exist.", str(caught.exception))
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(self.HEADERS, "hits.fasta"), [False] * 4
        )
        # A directory of that name is no list: the .txt file is read instead.
        os.mkdir(os.path.join(self.header_dir, "dir.fa"))
        self.write_list("dir.fa.txt", "Alpha\n")
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(self.HEADERS, "dir.fa"),
            [True, False, False, False],
        )

    def test_neither_file_existing_names_the_exact_name_as_missing(self):
        with self.assertRaises(Command_Engine.SelectionContextError) as caught:
            Command_Engine._validate_file_target("hits.fa")
        self.assertIn("Selection file 'hits.fa' does not exist.", str(caught.exception))
        np.testing.assert_array_equal(
            Command_Engine.evaluate_file_mask(self.HEADERS, "hits.fa"), [False] * 4
        )
        self.assertIn("Could not find file 'hits.fa'", self.output.getvalue())

    def test_plain_names_still_read_from_the_header_list_folder(self):
        # .txt is appended unless the name ends in .txt or a FASTA ending.
        self.write_list("v1.2_hits.txt", "Alpha\n")
        self.write_list("v1.2_hits.fasta", ">beta_7\nMKVL\n")
        for name, expected in (
            ("v1.2_hits", [True, False, False, False]),
            ("  v1.2_hits.txt ", [True, False, False, False]),
            ("v1.2_hits.fasta", [False, False, True, False]),
        ):
            with self.subTest(name=name):
                np.testing.assert_array_equal(
                    Command_Engine.evaluate_file_mask(self.HEADERS, name), expected
                )


class HeaderTextMatchTests(unittest.TestCase):
    """A header text target matches a header that contains it, case ignored, or
    that fnmatch matches with it: the definition, checked header by header."""

    HEADERS = [
        "WP_0123.1_kinase_[Escherichia_coli]", "wp_0124.1_Kinase", "ΑΣ_x", "Straße", "İstanbul",
        "a/b_c", "A\\B", "x*y", "[ab]", "MiXeD", "", "ǅ_title", "Σ", "a\nb",
    ]
    TARGETS = [
        "", "*", "**", "kinase", "WP_012", "wp_0123.1_kinase_[escherichia_coli]", "*coli*", "?", "????",
        "[ab]", "[!a]*", "*σ*", "ας", "a/b_c", "a\\b_c", "A/B", "*/b*", "x[*]y", "straße", "ǆ_title",
        "i̇stanbul", "*\\*", "a?b",
    ]

    def test_every_header_matches_as_substring_or_fnmatch_say(self):
        import fnmatch
        for target in self.TARGETS:
            expected = [
                target.lower() in header.lower() or fnmatch.fnmatch(header.lower(), target.lower())
                for header in self.HEADERS
            ]
            with self.subTest(target=target):
                mask = Command_Engine.evaluate_string_mask(self.HEADERS, target)
                self.assertEqual(mask.dtype, bool)
                self.assertEqual(mask.tolist(), expected)

    def test_a_star_pattern_matches_every_header_and_no_headers_match_nothing(self):
        self.assertTrue(Command_Engine.evaluate_string_mask(self.HEADERS, "**").all())
        self.assertEqual(Command_Engine.evaluate_string_mask([], "kinase").shape, (0,))


class ResidueGroupTests(unittest.TestCase):
    """(RHK)71 and _71 on a real sparse alignment: one read of the column gives
    what checking each residue on its own gives."""

    def setUp(self):
        from tests.sparse_alignment import load_manager, write_fasta

        rng = np.random.default_rng(8)
        letters = list("ACDEFGHIKLMNPQRSTVWYXBZJ-.")
        self.network = [f"s{i}" for i in range(40)] + ["absent"]
        records = [(f"s{i}", "".join(rng.choice(letters, 12))) for i in range(40)]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = os.path.join(directory.name, "msa.fasta")
        write_fasta(path, records)
        self.manager = load_manager(path, self.network)
        self.mapping, self.valid = Command_Engine.get_alignment_mapping(
            SimpleNamespace(full_headers=self.network, alignment=self.manager)
        )

    def test_the_group_check_is_the_residue_checks_ored(self):
        rows = self.manager.aln
        groups = [[], ["R"], ["R", "H", "K"], ["-"], ["."], ["-", "A"], ["X", "B", "Z", "J"], ["O", "*"], ["k"]]
        for column in (-1, 0, 5, rows.n_cols - 1, rows.n_cols):
            for group in groups:
                expected = np.zeros(rows.n_seqs, dtype=bool)
                for residue in group:
                    expected |= rows.bulk_residue_check(column, residue)
                with self.subTest(column=column, group=group):
                    np.testing.assert_array_equal(rows.bulk_residue_group_check(column, group), expected)

    def test_group_and_gap_predicates_match_residue_by_residue(self):
        labels = list(self.manager.label_to_col)[:6] + ["999"]
        for label in labels:
            for group in (["R", "H", "K"], ["_"], ["a", "_", "G"], ["X"]):
                expected = np.zeros(len(self.network), dtype=bool)
                for residue in group:
                    expected |= Command_Engine.evaluate_aa_mask(
                        self.network, self.manager, residue, label, self.mapping, self.valid
                    )
                with self.subTest(label=label, group=group):
                    np.testing.assert_array_equal(
                        Command_Engine.evaluate_aa_group_mask(
                            self.network, self.manager, group, label, self.mapping, self.valid
                        ),
                        expected,
                    )
        # A gap is '-' or '.', which the loader stores alike.
        label = labels[0]
        gap = Command_Engine.evaluate_aa_mask(self.network, self.manager, "_", label, self.mapping, self.valid)
        column = self.manager.label_to_col[label]
        rows = self.manager.aln
        expected = np.zeros(len(self.network), dtype=bool)
        expected[self.valid] = (rows.bulk_residue_check(column, "-") | rows.bulk_residue_check(column, "."))[
            self.mapping[self.valid]
        ]
        np.testing.assert_array_equal(gap, expected)
        self.assertTrue(gap.any())


class LabelNamespaceTests(unittest.TestCase):
    """A label ``#namespace:value#`` that a provider declares is the provider's; every other label reads as before."""

    HEADERS = ["a", "b", "c", "d", "e"]

    def setUp(self):
        self.clusters = np.array([0, 0, 1, 1, -1])
        self.groups = [[], ["g"], [], [], []]

    def provider(self, value):
        masks = {"1": [True, True, False, False, False], "2": [False, False, True, True, True]}
        if value not in masks:
            raise ValueError(Command_Engine.Message("There is no part {part}.", part=value))
        return np.array(masks[value]), Command_Engine.Message("Part {part} of the fake set.", part=value)

    def evaluate(self, expression, providers="default", groups="default"):
        providers = {"part": self.provider} if providers == "default" else providers
        groups = self.groups if groups == "default" else groups
        with redirect_stdout(io.StringIO()):
            return Command_Engine.parse_advanced_expression(
                expression, None, None, self.HEADERS, self.clusters, groups, label_providers=providers,
            )

    def test_a_declared_namespace_resolves_through_its_provider(self):
        self.assertEqual(self.evaluate("#part:1#").tolist(), [True, True, False, False, False])
        self.assertEqual(self.evaluate("#PART: 2 #").tolist(), [False, False, True, True, True])

    def test_it_combines_with_every_other_kind_of_label_and_the_operators(self):
        self.assertEqual(self.evaluate("#part:2# & #Cluster_1#").tolist(), [False, False, True, True, False])
        self.assertEqual(self.evaluate("#part:1# | #Noise#").tolist(), [True, True, False, False, True])
        self.assertEqual(self.evaluate("!#part:1# ^ #g#").tolist(), [False, True, True, True, True])
        self.assertEqual(self.evaluate("(#part:1# | #part:2#) & !#Cluster_0#").tolist(), [False, False, True, True, True])

    def test_an_unknown_value_fails_with_the_providers_words_and_changes_nothing(self):
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "There is no part 9"):
            self.evaluate("#part:1# & #part:9#")

    def test_a_custom_group_named_like_a_namespace_label_fails_naming_both(self):
        with self.assertRaises(Command_Engine.SelectionContextError) as caught:
            self.evaluate("#part:1#", groups=[[], ["Part:1"], [], [], []])
        self.assertIn("part:1", str(caught.exception))
        self.assertIn("'part' label", str(caught.exception))
        self.assertIn("custom group", str(caught.exception))
        # A group that merely starts like the namespace is no clash.
        self.assertEqual(self.evaluate("#part:1#", groups=[[], ["part:3"], [], [], []]).tolist(), [True, True, False, False, False])

    def test_without_providers_the_label_is_a_group_as_before(self):
        groups = [[], ["part:1"], [], [], []]
        self.assertEqual(self.evaluate("#part:1#", providers=None, groups=groups).tolist(), [False, True, False, False, False])
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "does not exist"):
            self.evaluate("#part:1#", providers=None)
        self.assertEqual(self.evaluate("#Cluster_1#").tolist(), [False, False, True, True, False])
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "does not exist"):
            self.evaluate("#other:1#")

    def test_a_mask_of_the_wrong_size_is_refused(self):
        with self.assertRaisesRegex(Command_Engine.SelectionContextError, "one value per SSN node"):
            self.evaluate("#part:1#", providers={"part": lambda value: np.ones(3, dtype=bool)})

    def test_a_note_is_reported_once_after_the_whole_expression_succeeds(self):
        sent = []
        with mock.patch("Viewer_Command_Portal.report", side_effect=lambda **arguments: sent.append(str(arguments["message"]))):
            self.evaluate("#part:1# | #part:1# | #part:2#")
            self.assertEqual(sent, ["Part 1 of the fake set.", "Part 2 of the fake set."])
            sent.clear()
            with self.assertRaises(Command_Engine.SelectionContextError):
                self.evaluate("#part:1# | #part:9#")
            self.assertEqual(sent, [])

    def test_the_viewers_providers_come_from_its_registry(self):
        registry = SimpleNamespace(label_providers=lambda: {"part": self.provider})
        self.assertEqual(list(Command_Engine.label_providers(SimpleNamespace(web_plugin_registry=registry))), ["part"])
        self.assertEqual(Command_Engine.label_providers(SimpleNamespace()), {})
        self.assertEqual(Command_Engine.label_providers(mock.MagicMock()), {})

    def test_a_viewer_alone_supplies_the_providers_and_an_explicit_argument_wins(self):
        registry = SimpleNamespace(label_providers=lambda: {"part": self.provider})
        viewer = SimpleNamespace(web_plugin_registry=registry)
        with redirect_stdout(io.StringIO()):
            mask = Command_Engine.parse_advanced_expression(
                "#part:1#", None, None, self.HEADERS, self.clusters, self.groups, viewer=viewer)
        self.assertEqual(mask.tolist(), [True, True, False, False, False])
        self.assertEqual(self.evaluate("#part:2#", providers={"part": self.provider}).tolist(),
                         [False, False, True, True, True])
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(Command_Engine.SelectionContextError, "does not exist"):
            Command_Engine.parse_advanced_expression(
                "#part:1#", None, None, self.HEADERS, self.clusters, self.groups,
                label_providers={}, viewer=viewer)

    def test_shared_callers_pass_the_viewer_and_call_no_label_helper(self):
        # The VR viewer's own Command_Engine re-exports parse_advanced_expression but has no label_providers, so the
        # command modules both viewers share may only hand over the viewer.
        import ast
        files = [os.path.join(SRC_DIR, "commands", name + ".py")
                 for name in ("style", "distribution", "group", "logo", "query", "select", "spectrum")]
        files.extend([
            os.path.join(SRC_DIR, "Core_Commands.py"),
            os.path.join(SRC_DIR, "Metadata_Core.py"),
        ])
        for path in files:
            with open(path, encoding="utf-8") as handle:
                tree = ast.parse(handle.read())
            parsed = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "label_providers":
                    self.fail("%s reaches for label_providers" % os.path.basename(path))
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "parse_advanced_expression"):
                    parsed += 1
                    self.assertIn("viewer", [keyword.arg for keyword in node.keywords], os.path.basename(path))
            self.assertGreaterEqual(parsed, 1, os.path.basename(path))


if __name__ == "__main__":
    unittest.main()
