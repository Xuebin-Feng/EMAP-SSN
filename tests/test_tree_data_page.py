# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 Tree View branch and node data tests (tree_data.js, tree_render.js, tree_legend.js, tree_image.js).

Covers tooltips and Details inspection, session support-slot renaming, collision-guarded on-tree branch labels,
multi-slot support dot styles (ramp/size/threshold), opt-in branch colouring with interactive legend and reset,
expanded search (clade names and key:value annotations), rule-based filtering/stepping/folding and two-way SSN
network selection, and SVG/PNG image export of labels, custom legends and support scales.
"""

import json
import pathlib
import sys
import time
import unittest
from unittest import mock

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for folder in (SRC_DIR, PROJECT_ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from tests.tree_fixtures import give_edges, node_colors  # noqa: E402
from tests.tree_page_harness import TreePageMixin  # noqa: E402
from web_ui.tree import tree_backend  # noqa: E402

FORMATS = PROJECT_ROOT / "tests" / "tree_formats"
PRIMATES = ["Homo_sapiens", "Pan_troglodytes", "Mus_musculus", "Rattus_norvegicus", "Bos_taurus"]
GREEK = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
NETWORK = PRIMATES + GREEK + ["Isolate_A", "Isolate_B", "Isolate_C", "A", "B", "C", "D"]

# IQ-TREE style paired SH-aLRT/UFBoot with a missing first slot (-/97) and one weak split (65.0/72).
IQTREE_NEWICK = (
    "(((Homo_sapiens:0.12,Pan_troglodytes:0.14)92.5/99:0.25,"
    "(Mus_musculus:0.18,Rattus_norvegicus:0.20)65.0/72:0.22)-/97:0.15,"
    "Bos_taurus:0.45)100/100;"
)

# BEAST / NHX / clade-name rich tree:
# - Apes clade: clade name 'Apes', posterior=0.98, rate=0.002, height=12.5, height_95%_HPD={10.0,15.0} (width 5.0), D=N
# - Rodents clade: clade name 'Rodents', posterior=0.72, rate=0.008, height=18.0, height_95%_HPD={16.5,19.5} (width 3.0), D=Y
# - Leaf annotations: country=Canada / USA
ANNOTATED_NEWICK = (
    "(((Homo_sapiens[&country=\"Canada\",rate=0.001]:0.15,"
    "Pan_troglodytes[&country=\"Canada\",rate=0.0015]:0.18)"
    "Apes[&posterior=0.98,rate=0.002,height=12.5,height_95%_HPD={10.0,15.0},D=\"N\"]:0.25,"
    "(Mus_musculus[&country=\"USA\",rate=0.009]:0.20,"
    "Rattus_norvegicus[&country=\"USA\",rate=0.0085]:0.21)"
    "Rodents[&posterior=0.72,rate=0.008,height=18.0,height_95%_HPD={16.5,19.5},D=\"Y\"]:0.22)"
    "Mammals[&posterior=0.99,rate=0.004,height=40.0,height_95%_HPD={35.0,45.0},D=\"N\"]:0.15,"
    "Bos_taurus[&country=\"Canada\",rate=0.003]:0.50);"
)


class BranchDataPageCase(TreePageMixin, unittest.TestCase):
    """Shared harness serving NETWORK with selection and optional network colours."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(tree_backend._THRESHOLD_CACHE, {"order": None, "count": 0, "built": None})
        patcher.start()
        self.addCleanup(patcher.stop)

    def start(self, *, colors=True):
        headers = list(NETWORK)
        cols = node_colors(len(headers), {0: "#ff0000", 1: "#ff0000", 2: "#0000ff", 3: "#0000ff"}) if colors else None
        self.serve_headers(headers, colors=cols, tree=None)
        give_edges(self.viewer, [(n, n + 1) for n in range(len(headers) - 1)],
                   np.arange(len(headers) - 1, 0, -1), threshold=3.5)
        self.enable_selection()
        self.open_page()
        if colors:
            self.wait_for("TreeView.state.colors !== null")
        deadline = time.monotonic() + 10
        while not self.server.has_event_client("tree") and time.monotonic() < deadline:
            self.pump(0.05)

    def upload(self, text, name="tree.nwk"):
        self.script(f"TreeView.openText({json.dumps(text)}, {{name: {json.dumps(name)}, size: {len(text)}, pasted: false}}); return 1")
        self.wait_for("TreeView.state.source === 'uploaded' && document.body.dataset.view === 'tree'")
        # Close auto-opened Details card so the stage is unobstructed unless a test opens it explicitly.
        self.script("TreeView.closeCard('details', false); return 1")
        self.pump(0.1)

    def open_data_card(self):
        self.script("document.getElementById('data-btn').click(); return 1")
        self.wait_for("document.getElementById('data-card').classList.contains('shown')")

    def force_rectangular(self):
        self.script("const s = document.getElementById('layout-select'); s.value = 'rectangular'; s.dispatchEvent(new Event('change')); return 1")
        self.wait_for("TreeView.state.kind === 'rectangular'")


class TooltipsAndDetailsTests(BranchDataPageCase):
    """Multi-slot support tooltips, Details panel, inline slot renaming, and rich node annotations."""

    def test_iqtree_dual_support_tooltip_and_session_renaming(self):
        self.start()
        self.upload(IQTREE_NEWICK, "iqtree.treefile")
        # Find the Apes clade (2 leaves: Homo_sapiens & Pan_troglodytes) with 92.5/99 support.
        info = self.script("""
            const m = TreeView.state.model;
            let apes = -1, missingFirst = -1;
            for (let i = 0; i < m.nodeCount; i++) {
                if (m.childCount[i] === 0) continue;
                const s0 = m.supportSets[0].raw[i], s1 = m.supportSets[1].raw[i];
                if (Math.abs(s0 - 92.5) < 0.01 && Math.abs(s1 - 99) < 0.01) apes = i;
                if (Number.isNaN(s0) && Math.abs(s1 - 97) < 0.01) missingFirst = i;
            }
            return {
                apes, missingFirst,
                apesDesc: TreeView.describeNode(apes),
                missingDesc: TreeView.describeNode(missingFirst),
                slotNames: m.supportSets.map(s => TreeView.supportLabelOf(s)),
            };
        """)
        self.assertGreaterEqual(info["apes"], 0)
        self.assertGreaterEqual(info["missingFirst"], 0)
        apes_lines = "\n".join(info["apesDesc"]["lines"])
        self.assertIn("92.5", apes_lines)
        self.assertIn("99", apes_lines)
        missing_lines = "\n".join(info["missingDesc"]["lines"])
        self.assertIn("97", missing_lines)

        # Open Details panel and rename slot 0 -> SH-aLRT, slot 1 -> UFBoot.
        self.script("document.getElementById('details-btn').click(); return 1")
        self.wait_for("document.getElementById('details').classList.contains('shown')")
        renamed = self.script("""
            const inputs = [...document.querySelectorAll('#details .support-rename-row input')];
            inputs[0].value = 'SH-aLRT';
            inputs[0].dispatchEvent(new Event('change'));
            inputs[1].value = 'UFBoot';
            inputs[1].dispatchEvent(new Event('change'));
            document.getElementById('support-btn').click();
            const apes = """ + str(info["apes"]) + """;
            const slotOpts = [...document.querySelectorAll('#support-slot-select option')].map(o => o.textContent);
            return {
                descLines: TreeView.describeNode(apes).lines,
                supportTitle: document.getElementById('support-title').textContent,
                slotOpts,
            };
        """)
        joined = "\n".join(renamed["descLines"])
        self.assertIn("SH-aLRT", joined)
        self.assertIn("UFBoot", joined)
        self.assertEqual(renamed["supportTitle"], "SH-aLRT")
        self.assertEqual(renamed["slotOpts"], ["SH-aLRT", "UFBoot"])

    def test_beast_annotations_clade_name_and_root_distance_in_tooltip_and_details(self):
        self.start()
        self.upload(ANNOTATED_NEWICK, "beast.nwk")
        result = self.script("""
            const m = TreeView.state.model;
            let apes = -1;
            for (const [node, name] of m.cladeNames.entries()) {
                if (name === 'Apes') apes = node;
            }
            document.getElementById('details-btn').click();
            const detailsText = document.getElementById('details').textContent;
            return {
                apes,
                desc: TreeView.describeNode(apes),
                detailsText,
            };
        """)
        self.assertGreaterEqual(result["apes"], 0)
        self.assertEqual(result["desc"]["title"], "Apes")
        lines = "\n".join(result["desc"]["lines"])
        self.assertIn("0.98", lines)
        self.assertIn("Distance from root:", lines)
        self.assertIn("height_95%_HPD: 10 – 15", lines)
        self.assertIn("rate: 0.002", lines)
        self.assertIn("D: N", lines)
        # Details panel lists discovered attributes.
        self.assertIn("height_95%_HPD", result["detailsText"])
        self.assertIn("country", result["detailsText"])


class LabelsAndExportTests(BranchDataPageCase):
    """On-tree branch text labels with collision avoidance, minimum cutoff, and SVG export."""

    def test_on_tree_labels_modes_cutoff_and_svg_export(self):
        self.start()
        self.upload(IQTREE_NEWICK, "iqtree.treefile")
        self.force_rectangular()
        self.open_data_card()

        # Enable "All support" labels.
        all_drawn = self.script("""
            const sel = document.getElementById('data-label-select');
            sel.value = 'support:all';
            sel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            return {
                branchLabels: TreeView.lastStats.branchLabels,
                badge: document.getElementById('data-btn').classList.contains('has-active'),
            };
        """)
        self.assertGreaterEqual(all_drawn["branchLabels"], 2)
        self.assertTrue(all_drawn["badge"])

        # Export SVG and check that the paired support text "92.5/99" is written as vector <text>.
        svg = self.script("""
            const out = await TreeView.buildImage({format: 'svg', size: 100, transparent: true, scale: true, legend: false, support: true});
            return await out.blob.text();
        """)
        self.assertIn("<svg", svg)
        self.assertIn(">92.5/99</text>", svg)

        # Apply a minimum cutoff of 90 -> weak split (65.0/72) is hidden; branchLabels drops.
        filtered = self.script("""
            const minInput = document.getElementById('data-label-min');
            minInput.value = '90';
            minInput.dispatchEvent(new Event('input'));
            TreeView.drawNow();
            const out = await TreeView.buildImage({format: 'svg', size: 100, transparent: true, scale: false, legend: false, support: false});
            return {branchLabels: TreeView.lastStats.branchLabels, svg: await out.blob.text()};
        """)
        self.assertIn(">92.5/99</text>", filtered["svg"])
        self.assertNotIn(">65/72</text>", filtered["svg"])

    def test_clade_name_and_attribute_labels_in_svg_export(self):
        self.start()
        self.upload(ANNOTATED_NEWICK, "beast.nwk")
        self.force_rectangular()
        self.open_data_card()
        svg_clade = self.script("""
            const sel = document.getElementById('data-label-select');
            sel.value = 'clade_name';
            sel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            const out = await TreeView.buildImage({format: 'svg', size: 100, transparent: true, scale: false, legend: false, support: false});
            return {count: TreeView.lastStats.branchLabels, svg: await out.blob.text()};
        """)
        self.assertGreaterEqual(svg_clade["count"], 2)
        self.assertIn(">Apes</text>", svg_clade["svg"])
        self.assertIn(">Rodents</text>", svg_clade["svg"])

        svg_attr = self.script("""
            const sel = document.getElementById('data-label-select');
            sel.value = 'attr:D';
            sel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            const out = await TreeView.buildImage({format: 'svg', size: 100, transparent: true, scale: false, legend: false, support: false});
            return {count: TreeView.lastStats.branchLabels, svg: await out.blob.text()};
        """)
        self.assertGreaterEqual(svg_attr["count"], 2)
        self.assertIn(">Y</text>", svg_attr["svg"])


class SupportDotsTests(BranchDataPageCase):
    """Multi-slot support dot metric selector, size mode, threshold pass/fail mode, and SVG support legend."""

    def test_support_slot_switching_and_threshold_mode_and_svg_legend(self):
        self.start()
        self.upload(IQTREE_NEWICK, "iqtree.treefile")
        self.force_rectangular()
        self.open_data_card()

        # Turn support dots on and switch to threshold mode (default cutoffs 80 / 95).
        res = self.script("""
            const mode = document.getElementById('data-support-mode');
            mode.value = 'threshold';
            mode.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            const ends = [...document.querySelectorAll('#support-ends span')].map(s => s.textContent);
            const out = await TreeView.buildImage({format: 'svg', size: 100, transparent: true, scale: false, legend: false, support: true});
            return {
                showSupport: TreeView.state.showSupport,
                supports: TreeView.lastStats.supports,
                title: document.getElementById('support-title').textContent,
                ends,
                svg: await out.blob.text(),
            };
        """)
        self.assertTrue(res["showSupport"])
        self.assertGreater(res["supports"], 0)
        self.assertEqual(res["title"], "Support threshold")
        self.assertEqual(res["ends"], ["Below", "Meets cutoff"])
        self.assertIn(">Meets cutoff</text>", res["svg"])

        # Switch to scaled dot size mode and verify slot selector reappears and switches slots.
        sized = self.script("""
            const mode = document.getElementById('data-support-mode');
            mode.value = 'size';
            mode.dispatchEvent(new Event('change'));
            const slotSel = document.getElementById('support-slot-select');
            slotSel.value = '1';
            slotSel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            return {
                slotHidden: slotSel.hidden,
                activeSlot: TreeView.state.branchData.supportSlot,
                supports: TreeView.lastStats.supports,
                title: document.getElementById('support-title').textContent,
            };
        """)
        self.assertFalse(sized["slotHidden"])
        self.assertEqual(sized["activeSlot"], 1)
        self.assertGreater(sized["supports"], 0)
        self.assertEqual(sized["title"], "Second value")


class OptInColoringAndLegendTests(BranchDataPageCase):
    """Opt-in branch colouring from categorical/numeric attributes and embedded file colours, with interactive legend."""

    def test_categorical_and_numeric_coloring_interactive_legend_and_reset(self):
        self.start(colors=True)
        self.upload(ANNOTATED_NEWICK, "beast.nwk")
        self.force_rectangular()
        self.open_data_card()

        # Default stays on SSN network colours.
        self.assertEqual(self.state("TreeView.state.branchData.colorSource"), "network")
        self.assertIsNone(self.state("TreeView.state.branchData.customColors"))

        # Switch to leaf-scoped categorical attribute: country (Canada vs USA).
        cat_info = self.script("""
            const sel = document.getElementById('data-color-select');
            sel.value = 'attr:country';
            sel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            const rows = [...document.querySelectorAll('#legend-list .legend-row')].map(b => ({
                name: b.querySelector('.name').textContent,
                count: b.querySelector('.count').textContent,
            }));
            return {
                shown: document.getElementById('legend').classList.contains('shown'),
                hasReset: Boolean(document.getElementById('legend-reset-network')),
                rows,
            };
        """)
        self.assertTrue(cat_info["shown"])
        self.assertTrue(cat_info["hasReset"])
        names = {r["name"] for r in cat_info["rows"]}
        self.assertEqual(names, {"Canada", "USA"})

        # Click the "USA" legend row -> marks Mus_musculus & Rattus_norvegicus -> Select in network updates Viewer!
        self.script("""
            const usa = [...document.querySelectorAll('#legend-list .legend-row')]
                .find(b => b.querySelector('.name').textContent === 'USA');
            usa.click();
            return 1;
        """)
        self.wait_for("!document.getElementById('legend-custom-actions').hidden")
        self.script("document.getElementById('legend-custom-select').click(); return 1")
        self.wait_for("TreeView.state.selection.count === 2")
        selected_names = sorted(NETWORK[i] for i in self.viewer.selected_indices)
        self.assertEqual(selected_names, ["Mus_musculus", "Rattus_norvegicus"])

        # Export SVG with custom branch colour legend enabled -> legend carries 'country:' and 'Canada'/'USA'.
        svg = self.script("""
            const out = await TreeView.buildImage({format: 'svg', size: 100, transparent: true, scale: false, legend: true, support: false});
            return await out.blob.text();
        """)
        self.assertIn(">country:</text>", svg)
        self.assertIn(">Canada</text>", svg)
        self.assertIn(">USA</text>", svg)

        # Switch to numeric gradient attribute: rate, press ArrowRight on gradient bar to mark range.
        grad = self.script("""
            const sel = document.getElementById('data-color-select');
            sel.value = 'attr:rate';
            sel.dispatchEvent(new Event('change'));
            const bar = document.querySelector('#legend-list .legend-bar');
            bar.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true, cancelable: true}));
            return {
                kind: TreeView.state.branchData.customColors.legend.kind,
                rangeMarked: TreeView.state.branchData.customLegendMark === 'custom-range',
                rangeText: document.querySelector('#legend-list .legend-range').textContent,
            };
        """)
        self.assertEqual(grad["kind"], "gradient")
        self.assertTrue(grad["rangeMarked"])
        self.assertIn("to", grad["rangeText"])

        # Reset back to SSN network colours via the legend button.
        self.script("document.getElementById('legend-reset-network').click(); return 1")
        self.assertEqual(self.state("TreeView.state.branchData.colorSource"), "network")
        self.assertIsNone(self.state("TreeView.state.branchData.customColors"))

    def test_file_embedded_colors_from_figtree_nexus(self):
        self.start(colors=False)
        figtree_text = (FORMATS / "figtree.nex").read_text(encoding="utf-8")
        self.upload(figtree_text, "figtree.nex")
        self.open_data_card()
        res = self.script("""
            const sel = document.getElementById('data-color-select');
            sel.value = 'file';
            sel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            const rows = [...document.querySelectorAll('#legend-list .legend-row .name')].map(e => e.textContent);
            return {
                colorSource: TreeView.state.branchData.colorSource,
                hasCustom: Boolean(TreeView.state.branchData.customColors),
                legendShown: document.getElementById('legend').classList.contains('shown'),
                rows,
            };
        """)
        self.assertEqual(res["colorSource"], "file")
        self.assertTrue(res["hasCustom"])
        self.assertTrue(res["legendShown"])
        self.assertTrue(any(r.startswith("#") for r in res["rows"]))


class ExpandedSearchTests(BranchDataPageCase):
    """Searching clade names and key:value annotations finds and steps to nodes."""

    def test_search_clade_name_and_key_value_annotations(self):
        self.start()
        self.upload(ANNOTATED_NEWICK, "beast.nwk")
        self.force_rectangular()

        # Search clade name "Rodents"
        clade_res = self.script("""
            const input = document.getElementById('search-input');
            input.value = 'Rodents';
            input.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true, cancelable: true}));
            return {
                leafMatches: TreeView.state.matches.length,
                cladeMatches: TreeView.state.cladeMatches.length,
                pinned: TreeView.state.pinned,
                pinnedName: TreeView.state.model.cladeNames.get(TreeView.state.pinned),
                countLabel: document.getElementById('search-count').textContent,
            };
        """)
        self.assertEqual(clade_res["leafMatches"], 0)
        self.assertEqual(clade_res["cladeMatches"], 1)
        self.assertEqual(clade_res["pinnedName"], "Rodents")
        self.assertIn("1 of 1", clade_res["countLabel"])

        # Search key:value for leaf attribute "country:USA" -> matches Mus_musculus and Rattus_norvegicus.
        kv_leaf = self.script("""
            const input = document.getElementById('search-input');
            input.value = 'country:USA';
            input.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true, cancelable: true}));
            const m = TreeView.state.model;
            return {
                leaves: Array.from(TreeView.state.matches).map(k => m.labels[k]),
                clades: TreeView.state.cladeMatches.length,
            };
        """)
        self.assertEqual(sorted(kv_leaf["leaves"]), ["Mus_musculus", "Rattus_norvegicus"])
        self.assertEqual(kv_leaf["clades"], 0)

        # Search key:value for internal clade attribute "D:Y" -> matches Rodents clade.
        kv_clade = self.script("""
            const input = document.getElementById('search-input');
            input.value = 'D:Y';
            input.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true, cancelable: true}));
            const m = TreeView.state.model;
            return {
                cladeNames: Array.from(TreeView.state.cladeMatches).map(n => m.cladeNames.get(n)),
                pinnedName: m.cladeNames.get(TreeView.state.pinned),
            };
        """)
        self.assertEqual(kv_clade["cladeNames"], ["Rodents"])
        self.assertEqual(kv_clade["pinnedName"], "Rodents")


class RuleFilterFoldAndSelectTests(BranchDataPageCase):
    """Multi-condition rule filtering, presets, stepping, folding, and SSN network selection."""

    def test_strong_splits_preset_stepping_folding_and_network_selection(self):
        self.start()
        self.upload(IQTREE_NEWICK, "iqtree.treefile")
        self.force_rectangular()
        self.open_data_card()

        # Verify visual breathing room between the "Filter and select" button row and the summary line below it.
        gap = self.script("""
            const head = document.querySelector('#data-card .data-section-head').getBoundingClientRect();
            const summary = document.getElementById('data-rule-summary').getBoundingClientRect();
            return summary.top - head.bottom;
        """)
        self.assertGreaterEqual(gap, 8)

        # Click Strong splits (>=80 / >=95) preset:
        # In IQTREE_NEWICK:
        # - Apes clade (Homo, Pan): 92.5/99 -> PASS
        # - Rodents clade (Mus, Rattus): 65.0/72 -> FAIL
        # - (Apes, Rodents): -/97 -> FAIL (first slot missing)
        # - Root: 100/100 -> PASS
        preset = self.script("""
            document.getElementById('data-preset-strong').click();
            const bd = TreeView.state.branchData;
            return {
                ruleCount: bd.rules.length,
                matchedCount: bd.matchedNodes.length,
                summary: document.getElementById('data-rule-summary').textContent,
            };
        """)
        self.assertEqual(preset["ruleCount"], 2)
        self.assertEqual(preset["matchedCount"], 2)  # Apes + Root
        self.assertIn("2 matched", preset["summary"])

        # Switch clade selection mode to "minimal" (most specific clades): drops Root, keeps only Apes (Homo + Pan)!
        self.script("""
            const cm = document.getElementById('data-clade-select-mode');
            cm.value = 'minimal';
            cm.dispatchEvent(new Event('change'));
            document.getElementById('data-select-btn').click();
            return 1;
        """)
        self.wait_for("TreeView.state.selection.count === 2")
        selected_minimal = sorted(NETWORK[i] for i in self.viewer.selected_indices)
        self.assertEqual(selected_minimal, ["Homo_sapiens", "Pan_troglodytes"])

        # Step Next to the first matched node (Apes) and fold matching clades (excludes root -> folds Apes).
        step_fold = self.script("""
            document.getElementById('data-step-next').click();
            const pinnedAfterStep = TreeView.state.pinned;
            document.getElementById('data-fold-btn').click();
            return {
                pinnedAfterStep,
                collapsedCount: TreeView.state.collapsedCount,
                stepIndex: TreeView.state.branchData.matchedStep,
            };
        """)
        self.assertGreaterEqual(step_fold["pinnedAfterStep"], 0)
        self.assertEqual(step_fold["stepIndex"], 0)
        self.assertEqual(step_fold["collapsedCount"], 1)

    def test_category_range_and_or_rules_with_add_selection_mode(self):
        self.start()
        self.upload(ANNOTATED_NEWICK, "beast.nwk")
        self.force_rectangular()
        self.open_data_card()

        # Rule: height_95%_HPD width <= 4.0 -> matches only Rodents ([16.5, 19.5], width 3.0).
        range_res = self.script("""
            document.getElementById('data-add-rule').click();
            const fSel = document.querySelector('#data-card .rule-field');
            fSel.value = 'attr:height_95%_HPD';
            fSel.dispatchEvent(new Event('change'));
            const valInput = document.querySelector('#data-card .rule-val');
            valInput.value = '4';
            valInput.dispatchEvent(new Event('input'));
            const m = TreeView.state.model;
            return Array.from(TreeView.state.branchData.matchedNodes).map(n => m.cladeNames.get(n));
        """)
        self.assertEqual(range_res, ["Rodents"])

        # Select Rodents in network (Replace -> Mus_musculus, Rattus_norvegicus).
        self.script("document.getElementById('data-select-btn').click(); return 1")
        self.wait_for("TreeView.state.selection.count === 2")
        self.assertEqual(sorted(NETWORK[i] for i in self.viewer.selected_indices), ["Mus_musculus", "Rattus_norvegicus"])

        # Add a second rule (clade_name equals Apes) with OR combination and Add selection mode -> adds Homo & Pan!
        or_res = self.script("""
            document.getElementById('data-add-rule').click();
            const fields = document.querySelectorAll('#data-card .rule-field');
            fields[1].value = 'clade_name';
            fields[1].dispatchEvent(new Event('change'));
            const ops = document.querySelectorAll('#data-card .rule-op');
            ops[1].value = 'equals';
            ops[1].dispatchEvent(new Event('change'));
            const vals = document.querySelectorAll('#data-card .rule-val');
            vals[1].value = 'Apes';
            vals[1].dispatchEvent(new Event('input'));
            const mode = document.getElementById('data-match-mode');
            mode.value = 'any';
            mode.dispatchEvent(new Event('change'));
            const m = TreeView.state.model;
            return Array.from(TreeView.state.branchData.matchedNodes).map(n => m.cladeNames.get(n));
        """)
        self.assertEqual(sorted(or_res), ["Apes", "Rodents"])

        self.script("""
            const nm = document.getElementById('data-network-select-mode');
            nm.value = 'add';
            nm.dispatchEvent(new Event('change'));
            document.getElementById('data-select-btn').click();
            return 1;
        """)
        self.wait_for("TreeView.state.selection.count === 4")
        self.assertEqual(
            sorted(NETWORK[i] for i in self.viewer.selected_indices),
            ["Homo_sapiens", "Mus_musculus", "Pan_troglodytes", "Rattus_norvegicus"],
        )


class SpecializedVisualsTests(BranchDataPageCase):
    """Phase 3 specialized visuals: HPD uncertainty bars, categorical node shapes, branch width and low-support emphasis."""

    def test_hpd_error_bars_rectangular_only_and_exports(self):
        self.start(colors=False)
        # 1. Mixed-unit BEAST-like height_95%_HPD on ANNOTATED_NEWICK.
        self.upload(ANNOTATED_NEWICK, "beast.nwk")
        self.force_rectangular()
        self.open_data_card()

        drawn = self.script("""
            const sel = document.getElementById('data-hpd-select');
            sel.value = 'height_95%_HPD';
            sel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            const svgOut = await TreeView.buildImage({format: 'svg', size: 100, transparent: true, scale: true, legend: true, support: false});
            const pngOut = await TreeView.buildImage({format: 'png', size: 100, transparent: false, scale: true, legend: true, support: false});
            return {
                hpdBars: TreeView.lastStats.hpdBars,
                legendShown: document.getElementById('legend').classList.contains('shown'),
                legendText: document.getElementById('legend-list').textContent,
                badge: document.getElementById('data-btn').classList.contains('has-active'),
                svg: await svgOut.blob.text(),
                pngSize: pngOut.blob.size,
            };
        """)
        self.assertGreaterEqual(drawn["hpdBars"], 2)
        self.assertTrue(drawn["legendShown"])
        self.assertIn("height_95%_HPD", drawn["legendText"])
        self.assertTrue(drawn["badge"])
        self.assertIn('fill-opacity="0.35"', drawn["svg"])
        self.assertIn(">height_95%_HPD</text>", drawn["svg"])
        self.assertGreater(drawn["pngSize"], 500)

        # Switch to Cladogram -> HPD bars stop drawing and the Branch Data card notes Rectangular Phylogram mode.
        clado = self.script("""
            document.getElementById('cladogram-btn').click();
            TreeView.drawNow();
            return {
                hpdBars: TreeView.lastStats.hpdBars,
                cardText: document.getElementById('data-card').textContent,
            };
        """)
        self.assertEqual(clado["hpdBars"], 0)
        self.assertIn("Rectangular Phylogram", clado["cardText"])

        # 2. True BEAST time-tree fixture (beast.tre) and MrBayes branch-length HPD.
        beast_text = (FORMATS / "beast.tre").read_text(encoding="utf-8")
        self.upload(beast_text, "beast.tre")
        self.force_rectangular()
        self.open_data_card()
        beast_res = self.script("""
            const sel = document.getElementById('data-hpd-select');
            sel.value = 'height_95%_HPD';
            sel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            return TreeView.lastStats.hpdBars;
        """)
        self.assertGreaterEqual(beast_res, 1)

        mrbayes_len = "((Homo_sapiens:0.10,Pan_troglodytes:0.12)[&length_95%_HPD={0.08,0.28}]:0.18,Bos_taurus:0.30);"
        self.upload(mrbayes_len, "mrbayes_len.nwk")
        self.force_rectangular()
        self.open_data_card()
        mb_res = self.script("""
            const sel = document.getElementById('data-hpd-select');
            sel.value = 'length_95%_HPD';
            sel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            return TreeView.lastStats.hpdBars;
        """)
        self.assertEqual(mb_res, 1)

    def test_categorical_node_shapes_semantic_legend_selection_and_svg_export(self):
        self.start(colors=True)
        nhx_text = (FORMATS / "nhx.nwk").read_text(encoding="utf-8")
        self.upload(nhx_text, "nhx.nwk")
        self.force_rectangular()
        self.open_data_card()

        res = self.script("""
            const sel = document.getElementById('data-shape-select');
            sel.value = 'D';
            sel.dispatchEvent(new Event('change'));
            TreeView.drawNow();
            const scheme = TreeView.shapeSchemeOf(TreeView.state.model, 'D');
            const byLabel = Object.fromEntries(scheme.entries.map(e => [e.label, {shape: e.shape, css: e.css}]));
            const svgOut = await TreeView.buildImage({format: 'svg', size: 100, transparent: true, scale: false, legend: true, support: false});
            return {
                colorSource: TreeView.state.branchData.colorSource,
                nodeShapes: TreeView.lastStats.nodeShapes,
                byLabel,
                shapeIcons: document.querySelectorAll('#legend-list .shape-icon').length,
                legendText: document.getElementById('legend-list').textContent,
                svg: await svgOut.blob.text(),
            };
        """)
        # Layers over SSN network colours without changing colour source.
        self.assertEqual(res["colorSource"], "network")
        self.assertGreaterEqual(res["nodeShapes"], 2)
        self.assertEqual(res["byLabel"]["Y"]["shape"], "square")
        self.assertEqual(res["byLabel"]["N"]["shape"], "circle")
        self.assertEqual(res["shapeIcons"], 2)
        self.assertIn("Node shapes: D", res["legendText"])
        self.assertIn("#d55e00", res["svg"])
        self.assertIn("#0072b2", res["svg"])
        self.assertIn(">D:</text>", res["svg"])

        # Click the 'Y' (duplication) shape row in legend and select its leaves in the SSN network.
        self.script("""
            const row = [...document.querySelectorAll('#legend-list .legend-row')]
                .find(b => b.dataset.key && b.dataset.key.startsWith('shape:') && b.querySelector('.name').textContent === 'Y');
            row.click();
            return 1;
        """)
        self.wait_for("!document.getElementById('legend-custom-actions').hidden")
        self.script("document.getElementById('legend-custom-select').click(); return 1")
        self.wait_for("TreeView.state.selection.count === 2")
        self.assertEqual(sorted(NETWORK[i] for i in self.viewer.selected_indices), ["Mus_musculus", "Rattus_norvegicus"])

    def test_branch_width_scaling_and_low_support_dim_dash_over_network_colors(self):
        self.start(colors=True)
        self.upload(ANNOTATED_NEWICK, "beast.nwk")
        self.force_rectangular()
        self.open_data_card()

        res = self.script("""
            const wSel = document.getElementById('data-width-select');
            wSel.value = 'attr:rate';
            wSel.dispatchEvent(new Event('change'));
            const lSel = document.getElementById('data-low-support-style');
            lSel.value = 'both';
            lSel.dispatchEvent(new Event('change'));
            const cutInput = document.getElementById('data-low-support-cutoff');
            cutInput.value = '0.9';
            cutInput.dispatchEvent(new Event('input'));
            TreeView.drawNow();
            const svgOut = await TreeView.buildImage({format: 'svg', size: 100, transparent: true, scale: false, legend: true, support: false});
            return {
                colorSource: TreeView.state.branchData.colorSource,
                styledWidths: TreeView.lastStats.styledWidths,
                weakBranches: TreeView.lastStats.weakBranches,
                legendText: document.getElementById('legend-list').textContent,
                svg: await svgOut.blob.text(),
            };
        """)
        self.assertEqual(res["colorSource"], "network")
        self.assertGreater(res["styledWidths"], 0)
        self.assertGreater(res["weakBranches"], 0)
        self.assertIn("Branch width: rate", res["legendText"])
        self.assertIn("Low support", res["legendText"])
        self.assertIn('stroke-width="4.5"', res["svg"])
        self.assertIn('stroke-dasharray="5 4"', res["svg"])
        self.assertIn('stroke-opacity="0.35"', res["svg"])
        self.assertIn(">rate:</text>", res["svg"])
        self.assertIn("Low support (&lt; 0.9)", res["svg"])


class SavedTreesManagerPageTests(BranchDataPageCase):
    """Multiple uploaded trees persisted to layout_cache_dir, dropdown switching, and Manage saved trees card."""

    def test_multiple_saved_trees_switch_rename_persist_and_delete(self):
        import tempfile

        with tempfile.TemporaryDirectory() as cache_dir:
            self.start(colors=False)
            self.viewer.layout_cache_dir = cache_dir
            self.upload(IQTREE_NEWICK, "iqtree.treefile")
            self.upload(ANNOTATED_NEWICK, "beast.nwk")

            # Both uploaded trees appear in #source-select, and #manage-trees-btn is visible.
            initial = self.script("""
                const opts = [...document.getElementById('source-select').options].map(o => [o.value, o.textContent.trim()]);
                return {
                    opts,
                    manageHidden: document.getElementById('manage-trees-btn').hidden,
                    savedCount: TreeView.state.uploadedTrees.length,
                    savedFlags: TreeView.state.uploadedTrees.map(t => t.saved),
                };
            """)
            self.assertFalse(initial["manageHidden"])
            self.assertEqual(initial["savedCount"], 2)
            self.assertEqual(initial["savedFlags"], [True, True])
            self.assertEqual([label for _, label in initial["opts"][-2:]], ["iqtree.treefile", "beast.nwk"])

            # Switch back to iqtree.treefile directly from #source-select.
            iq_value = initial["opts"][-2][0]
            self.script(f"""
                const sel = document.getElementById('source-select');
                sel.value = {json.dumps(iq_value)};
                sel.dispatchEvent(new Event('change'));
                return 1;
            """)
            self.wait_for("TreeView.state.model && TreeView.state.model.uploaded && TreeView.state.model.uploaded.file === 'iqtree.treefile'")

            # Open Manage saved trees card and rename beast.nwk -> BEAST_MCC.
            self.script("document.getElementById('manage-trees-btn').click(); return 1")
            self.wait_for("document.getElementById('manage-trees-card').classList.contains('shown')")
            self.script("""
                const items = [...document.querySelectorAll('#manage-trees-card .manage-tree-item')];
                const beast = items.find(el => el.querySelector('input').value === 'beast.nwk');
                beast.querySelector('input').value = 'BEAST_MCC';
                beast.querySelector('button.btn-sm').click();
                return 1;
            """)
            self.wait_for("TreeView.state.uploadedTrees.some(t => t.name === 'BEAST_MCC')")
            names_after_rename = self.state("[...document.getElementById('source-select').options].map(o => o.textContent.trim())")
            self.assertIn("BEAST_MCC", names_after_rename)

            # Simulate restarting the Viewer (clear in-memory library/upload, keep layout_cache_dir) and reload page!
            for attr in ("_tree_library", "_tree_active_id", "_tree_upload", "_tree_source"):
                if hasattr(self.viewer, attr):
                    delattr(self.viewer, attr)
            self.open_page()
            self.wait_for("TreeView.state.uploadedTrees.length === 2")
            reloaded_names = self.state("TreeView.state.uploadedTrees.map(t => t.name)")
            self.assertEqual(reloaded_names, ["iqtree.treefile", "BEAST_MCC"])

            # Open manager card and delete both trees -> #manage-trees-btn hides and view stays valid on threshold tree.
            self.script("document.getElementById('manage-trees-btn').click(); return 1")
            self.wait_for("document.getElementById('manage-trees-card').classList.contains('shown')")
            self.script("document.querySelector('#manage-trees-card .manage-tree-delete').click(); return 1")
            self.wait_for("TreeView.state.uploadedTrees.length === 1")
            self.script("document.querySelector('#manage-trees-card .manage-tree-delete').click(); return 1")
            self.wait_for("TreeView.state.uploadedTrees.length === 0")
            self.assertTrue(self.state("document.getElementById('manage-trees-btn').hidden"))
            self.assertEqual(self.state("TreeView.state.source"), "threshold")


if __name__ == "__main__":
    unittest.main()
