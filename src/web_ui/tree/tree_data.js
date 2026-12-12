/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tree View's imported branch and node data: formatting multi-slot support values (such as IQ-TREE's SH-aLRT/UFBoot),
 * clade names, and columnar node/branch annotations; building opt-in branch/node colour palettes from imported
 * attributes or embedded file colours; evaluating multi-condition filter rules; and driving the Branch Data card
 * (labels, support dot mode, opt-in colouring, rule-based folding and SSN network selection).
 *
 * Every user-facing text goes through t() (page_text.js); file-supplied keys, values and names are set strictly as
 * plain text (textContent), never as HTML markup.
 */
window.TreeView = window.TreeView || {};

(function (TV) {
    "use strict";

    const state = TV.state;
    const $ = (id) => document.getElementById(id);

    // Colourblind-safe discrete palette (Okabe-Ito + Tableau-inspired) for categorical imported attributes.
    const CATEGORY_PALETTE = [
        [0, 114, 178], [213, 94, 0], [0, 158, 115], [204, 121, 167],
        [230, 159, 0], [86, 180, 233], [148, 103, 189], [140, 86, 75],
        [188, 189, 34], [23, 190, 207], [225, 87, 89], [118, 183, 178],
        [89, 161, 79], [237, 201, 72], [176, 122, 161], [156, 117, 95],
    ];
    // Perceptually ordered sequential stops (Viridis-inspired, legible on both light and dark backgrounds) for numeric gradients.
    const GRADIENT_STOPS = [
        [68, 1, 84], [65, 68, 135], [42, 120, 142], [34, 168, 132], [122, 209, 81], [232, 196, 36],
    ];
    const GRADIENT_STEPS = 24;

    // ---- Formatting helpers ----------------------------------------------------------------------------------------

    function formatFloat(value) {
        return Number.isFinite(value) ? String(Number(value.toPrecision(4))) : "";
    }
    TV.formatDataNumber = formatFloat;

    TV.supportLabelOf = function (set) {
        return (set && (set.displayName || set.name)) || t("Support");
    };

    // Formatted text for all support slots at internal node `node` (e.g. "85.2/97", "-/0.98/97"); "" when none exist.
    TV.formatAllSupports = function (model, node) {
        const sets = model && model.supportSets;
        if (!sets || !sets.length) {
            return model && model.support[node] >= 0 ? String(model.support[node]) : "";
        }
        let any = false;
        const parts = sets.map((set) => {
            const v = set.raw[node];
            if (Number.isNaN(v)) return "-";
            any = true;
            return formatFloat(v);
        });
        return any ? parts.join("/") : "";
    };

    // Structured support entries at `node` for tooltips and status lines.
    TV.nodeSupports = function (model, node) {
        const sets = model && model.supportSets;
        if (sets && sets.length) {
            const out = [];
            for (const set of sets) {
                const v = set.raw[node];
                if (!Number.isNaN(v)) {
                    out.push({ name: TV.supportLabelOf(set), text: formatFloat(v), raw: v, scale: set.scale, percent: set.support[node] });
                }
            }
            return out;
        }
        if (model && model.support[node] >= 0) {
            return [{ name: t("Support"), text: String(model.support[node]) + "%", raw: model.support[node], scale: 1, percent: model.support[node] }];
        }
        return [];
    };

    // Formatted text label drawn on the canvas for node `i` under `branchData`, or "".
    TV.branchLabelText = function (model, bd, i) {
        if (!bd || bd.labelSource === "off") return "";
        const source = bd.labelSource;
        const isLeaf = model.childCount[i] === 0;
        if (source === "support:all") {
            if (isLeaf) return "";
            const text = TV.formatAllSupports(model, i);
            if (!text) return "";
            if (bd.labelMin !== null) {
                const sets = model.supportSets;
                if (sets && sets.length) {
                    const active = sets[bd.supportSlot] || sets[0];
                    const v = active.raw[i];
                    if (Number.isNaN(v) || v < bd.labelMin) return "";
                } else if (model.support[i] < bd.labelMin) {
                    return "";
                }
            }
            return text;
        }
        if (source.startsWith("support:")) {
            if (isLeaf) return "";
            const idx = Number(source.slice(8));
            const set = model.supportSets && model.supportSets[idx];
            if (!set) {
                if (idx === 0 && model.support[i] >= 0) {
                    if (bd.labelMin !== null && model.support[i] < bd.labelMin) return "";
                    return String(model.support[i]);
                }
                return "";
            }
            const v = set.raw[i];
            if (Number.isNaN(v)) return "";
            if (bd.labelMin !== null && v < bd.labelMin) return "";
            return formatFloat(v);
        }
        if (source === "clade_name") {
            if (isLeaf || !model.cladeNames) return "";
            return model.cladeNames.get(i) || "";
        }
        if (source === "branch_length") {
            if (!model.hasLengths || i === model.root) return "";
            const len = model.length[i];
            if (bd.labelMin !== null && len < bd.labelMin) return "";
            return formatFloat(len);
        }
        if (source.startsWith("attr:")) {
            const attr = model.attributeMap && model.attributeMap.get(source.slice(5));
            if (!attr) return "";
            if (attr.kind === "number") {
                const v = attr.valueAt(i);
                if (Number.isNaN(v)) return "";
                if (bd.labelMin !== null && v < bd.labelMin) return "";
                return formatFloat(v);
            }
            return attr.textAt(i);
        }
        return "";
    };

    // ---- State initialisation & reset ------------------------------------------------------------------------------

    function defaultCutoffs(model) {
        const sets = model && model.supportSets;
        if (!sets || !sets.length) return [70];
        if (sets.length >= 2 && sets[0].scale === 1 && sets[1].scale === 1) {
            return sets.map((s, idx) => (idx === 0 ? 80 : idx === 1 ? 95 : s.scale === 100 ? 0.95 : s.scale === 1 ? 80 : null));
        }
        return sets.map((s) => (s.scale === 100 ? 0.95 : s.scale === 1 ? 70 : (s.min !== null && s.max !== null ? Number(((s.min + s.max) / 2).toPrecision(3)) : null)));
    }

    function defaultLowSupportCutoff(model) {
        const sets = model && model.supportSets;
        if (sets && sets.length) {
            const s = sets[0];
            if (s.scale === 100) return 0.95;
            if (s.scale === 1) return 70;
            if (s.min !== null && s.max !== null) return Number(((s.min + s.max) / 2).toPrecision(3));
            return null;
        }
        return 70;
    }

    TV.emptyBranchData = function (model) {
        return {
            labelSource: "off",
            labelMin: null,
            supportSlot: 0,
            supportMode: "ramp",
            supportCutoffs: defaultCutoffs(model),
            colorSource: "network",
            customColors: null,
            customLegendMark: null,
            customLegendRange: null,
            // Phase 3 specialized visual overlays (layer cleanly over SSN network colours).
            hpdAttr: "off",
            shapeAttr: "off",
            widthSource: "off",
            widthMax: 4.5,
            lowSupportStyle: "off",
            lowSupportCutoff: defaultLowSupportCutoff(model),
            matchMode: "all",
            scope: "internal",
            cladeSelectionMode: "all",
            rules: [],
            matchedNodes: new Int32Array(0),
            matchedNodeSet: null,
            matchedLeaves: new Int32Array(0),
            matchedInNetwork: 0,
            matchedStep: -1,
        };
    };

    let nextRuleId = 1;

    TV.resetBranchData = function () {
        state.branchData = TV.emptyBranchData(state.model);
        syncDataButtonBadge();
        renderDataCard();
    };

    // Rename a support set for the current session (e.g. "First value" -> "SH-aLRT").
    TV.renameSupportSet = function (index, name) {
        const model = state.model;
        if (!model || !model.supportSets || !model.supportSets[index]) return;
        const cleaned = String(name || "").trim().slice(0, 60);
        const set = model.supportSets[index];
        set.displayName = cleaned || set.name;
        if (state.branchData && state.branchData.colorSource === "support:" + index) {
            rebuildCustomColors();
        }
        if (TV.refreshSupportUi) TV.refreshSupportUi();
        if (TV.showLegend) TV.showLegend();
        renderDataCard();
        TV.requestDraw();
    };

    // ---- Opt-in branch / node colouring ----------------------------------------------------------------------------

    function gradientRgb(tValue) {
        const clamped = Math.min(1, Math.max(0, tValue));
        const pos = clamped * (GRADIENT_STOPS.length - 1);
        const idx = Math.min(GRADIENT_STOPS.length - 2, Math.floor(pos));
        const frac = pos - idx;
        const a = GRADIENT_STOPS[idx];
        const b = GRADIENT_STOPS[idx + 1];
        return [
            Math.round(a[0] + (b[0] - a[0]) * frac),
            Math.round(a[1] + (b[1] - a[1]) * frac),
            Math.round(a[2] + (b[2] - a[2]) * frac),
        ];
    }

    function rgbCss(rgb) {
        return "rgb(" + rgb[0] + ", " + rgb[1] + ", " + rgb[2] + ")";
    }

    // Build a TV.paintTree-compatible colour table over `model` from an imported attribute, support slot or file colours.
    function buildCustomColors(model, source) {
        if (!model || !source || source === "network") return null;
        const n = model.nodeCount;
        const leafCount = model.leafCount;
        const NO = TV.NO_CLASS;
        // Class 0 is reserved for PLAIN_CLASS in tree_render/tree_color; custom palettes start at class 1.
        const rep = [[120, 120, 128]];
        const css = [rgbCss(rep[0])];
        const nodeClass = new Uint16Array(n).fill(NO);
        const leafClass = new Uint16Array(leafCount).fill(NO);

        let legend = null;

        if (source === "file" && model.nodeColors && model.nodeColors.size) {
            const byKey = new Map();
            const hexRows = new Map();
            const colorOf = (rgb) => {
                const key = (rgb[0] << 16) | (rgb[1] << 8) | rgb[2];
                let cls = byKey.get(key);
                if (cls === undefined) {
                    cls = rep.length;
                    byKey.set(key, cls);
                    rep.push(rgb);
                    css.push(rgbCss(rgb));
                }
                return cls;
            };
            // Top-down inheritance (root is last): a clade's colour flows to descendants unless a descendant has its own.
            for (let i = n - 1; i >= 0; i--) {
                const own = model.nodeColors.get(i);
                if (own) nodeClass[i] = colorOf(own);
                else if (model.parent[i] >= 0 && nodeClass[model.parent[i]] !== NO) nodeClass[i] = nodeClass[model.parent[i]];
                if (model.childCount[i] === 0 && nodeClass[i] !== NO) {
                    const k = model.leafOrdinal[i];
                    leafClass[k] = nodeClass[i];
                    const cls = nodeClass[i];
                    if (!hexRows.has(cls)) hexRows.set(cls, { cls, css: css[cls], label: "#" + rep[cls].map((c) => c.toString(16).padStart(2, "0")).join(""), leaves: [], nodes: [] });
                    hexRows.get(cls).leaves.push(k);
                    hexRows.get(cls).nodes.push(i);
                }
            }
            const rows = Array.from(hexRows.values()).sort((a, b) => b.leaves.length - a.leaves.length).map((row) => ({
                label: row.label, css: row.css, count: row.leaves.length, leaves: Int32Array.from(row.leaves), nodes: Int32Array.from(row.nodes),
            }));
            legend = { kind: "categories", title: t("File colours"), rows };
        } else if (source.startsWith("support:")) {
            const idx = Number(source.slice(8));
            const set = model.supportSets && model.supportSets[idx];
            if (!set || set.count === 0) return null;
            const min = set.min;
            const max = set.max;
            const span = max - min;
            const stops = [];
            for (let step = 0; step < GRADIENT_STEPS; step++) {
                const rgb = gradientRgb(step / (GRADIENT_STEPS - 1));
                rep.push(rgb);
                css.push(rgbCss(rgb));
                stops.push(rgbCss(rgb));
            }
            const barNodes = [];
            const barValues = [];
            for (let i = 0; i < n; i++) {
                const v = set.raw[i];
                if (Number.isNaN(v)) continue;
                const frac = span > 0 ? (v - min) / span : 1;
                const step = Math.min(GRADIENT_STEPS - 1, Math.max(0, Math.round(frac * (GRADIENT_STEPS - 1))));
                nodeClass[i] = 1 + step;
                barNodes.push(i);
                barValues.push(v);
            }
            legend = {
                kind: "gradient", title: TV.supportLabelOf(set), min, max, stops,
                bar: { nodes: Int32Array.from(barNodes), values: Float32Array.from(barValues), count: barNodes.length, leafOnly: false },
            };
        } else if (source.startsWith("attr:")) {
            const attr = model.attributeMap && model.attributeMap.get(source.slice(5));
            if (!attr) return null;
            if (attr.kind === "category") {
                const cats = attr.categories;
                const rowLeaves = cats.map(() => []);
                const rowNodes = cats.map(() => []);
                for (let c = 0; c < cats.length; c++) {
                    const rgb = CATEGORY_PALETTE[c % CATEGORY_PALETTE.length];
                    rep.push(rgb);
                    css.push(rgbCss(rgb));
                }
                for (let i = 0; i < n; i++) {
                    const code = attr.codeAt(i);
                    if (code >= 0) {
                        nodeClass[i] = 1 + code;
                        rowNodes[code].push(i);
                        if (model.childCount[i] === 0) {
                            const k = model.leafOrdinal[i];
                            leafClass[k] = 1 + code;
                            rowLeaves[code].push(k);
                        }
                    }
                }
                // For leaf-only attributes, propagate pure clade colours up (same 90% purity rule as tree_color.js).
                if (attr.scope === "leaf") {
                    propagateLeafPurity(model, leafClass, nodeClass, rep.length);
                }
                const rows = cats.map((label, c) => ({
                    label, css: css[1 + c],
                    count: attr.scope === "leaf" ? rowLeaves[c].length : rowNodes[c].length,
                    leaves: attr.scope === "leaf" ? Int32Array.from(rowLeaves[c]) : leavesUnderNodes(model, rowNodes[c]),
                    nodes: Int32Array.from(rowNodes[c]),
                })).filter((row) => row.count > 0);
                legend = { kind: "categories", title: attr.key, rows, scope: attr.scope };
            } else if (attr.kind === "number") {
                const min = attr.min;
                const max = attr.max;
                const span = max - min;
                const stops = [];
                for (let step = 0; step < GRADIENT_STEPS; step++) {
                    const rgb = gradientRgb(step / (GRADIENT_STEPS - 1));
                    rep.push(rgb);
                    css.push(rgbCss(rgb));
                    stops.push(rgbCss(rgb));
                }
                const barNodes = [];
                const barValues = [];
                for (let i = 0; i < n; i++) {
                    const v = attr.valueAt(i);
                    if (Number.isNaN(v)) continue;
                    const frac = span > 0 ? (v - min) / span : 1;
                    const step = Math.min(GRADIENT_STEPS - 1, Math.max(0, Math.round(frac * (GRADIENT_STEPS - 1))));
                    nodeClass[i] = 1 + step;
                    if (model.childCount[i] === 0) leafClass[model.leafOrdinal[i]] = 1 + step;
                    barNodes.push(i);
                    barValues.push(v);
                }
                if (attr.scope === "leaf") {
                    propagateLeafPurity(model, leafClass, nodeClass, rep.length);
                }
                legend = {
                    kind: "gradient", title: attr.key, min, max, stops, scope: attr.scope,
                    bar: { nodes: Int32Array.from(barNodes), values: Float32Array.from(barValues), count: barNodes.length, leafOnly: attr.scope === "leaf" },
                };
            } else {
                return null;
            }
        } else {
            return null;
        }

        // Build compact arrays expected by paintTree / TV.cladeTop / TV.cladeMix.
        const classCount = rep.length;
        const starts = new Int32Array(classCount + 1);
        for (let k = 0; k < leafCount; k++) if (leafClass[k] !== NO) starts[leafClass[k] + 1]++;
        for (let c = 0; c < classCount; c++) starts[c + 1] += starts[c];
        const positions = new Int32Array(starts[classCount]);
        const fill = starts.slice(0, classCount);
        for (let k = 0; k < leafCount; k++) if (leafClass[k] !== NO) positions[fill[leafClass[k]]++] = k;

        const present = new Int32Array(n);
        const dominant = new Uint16Array(n).fill(NO);
        const purity = new Float32Array(n);
        for (let i = 0; i < n; i++) {
            if (model.childCount[i] === 0) {
                const cls = leafClass[model.leafOrdinal[i]];
                if (cls !== NO) { present[i] = 1; dominant[i] = cls; purity[i] = 1; }
            } else {
                let count = 0;
                for (let k = model.childStart[i]; k < model.childStart[i + 1]; k++) count += present[model.childList[k]];
                present[i] = count;
                if (nodeClass[i] !== NO) { dominant[i] = nodeClass[i]; purity[i] = 1; }
            }
        }
        return {
            source,
            custom: true,
            nodeClass,
            leafClass,
            rep,
            css,
            classCount,
            starts,
            positions,
            present,
            dominant,
            purity,
            top: new Uint16Array(n).fill(0xFFFE),
            classTally: new Int32Array(classCount),
            mixCache: new Map(),
            legend,
        };
    }

    // Majority-vote clade purity for leaf-scoped imported attributes (90% threshold, matching tree_color.js).
    function propagateLeafPurity(model, leafClass, nodeClass, classCount) {
        const NO = TV.NO_CLASS;
        const n = model.nodeCount;
        const leafCount = model.leafCount;
        const starts = new Int32Array(classCount + 1);
        for (let k = 0; k < leafCount; k++) if (leafClass[k] !== NO) starts[leafClass[k] + 1]++;
        for (let c = 0; c < classCount; c++) starts[c + 1] += starts[c];
        const positions = new Int32Array(starts[classCount]);
        const fill = starts.slice(0, classCount);
        for (let k = 0; k < leafCount; k++) if (leafClass[k] !== NO) positions[fill[leafClass[k]]++] = k;

        const lowerBound = (from, to, bound) => {
            let low = from, high = to;
            while (low < high) {
                const mid = (low + high) >> 1;
                if (positions[mid] < bound) low = mid + 1; else high = mid;
            }
            return low;
        };
        const candidate = new Uint16Array(n).fill(NO);
        const weight = new Int32Array(n);
        const present = new Int32Array(n);
        for (let i = 0; i < n; i++) {
            if (model.childCount[i] === 0) {
                const cls = leafClass[model.leafOrdinal[i]];
                if (cls !== NO) { candidate[i] = cls; weight[i] = 1; present[i] = 1; }
                continue;
            }
            let voted = NO, votes = 0, shown = 0;
            for (let k = model.childStart[i]; k < model.childStart[i + 1]; k++) {
                const child = model.childList[k];
                shown += present[child];
                const w = weight[child];
                if (!w) continue;
                const c = candidate[child];
                if (votes === 0) { voted = c; votes = w; }
                else if (voted === c) votes += w;
                else if (votes >= w) votes -= w;
                else { voted = c; votes = w - votes; }
            }
            present[i] = shown;
            candidate[i] = voted;
            weight[i] = votes;
            if (shown > 0 && voted !== NO) {
                const count = lowerBound(starts[voted], starts[voted + 1], model.lastLeaf[i] + 1)
                    - lowerBound(starts[voted], starts[voted + 1], model.firstLeaf[i]);
                if (count / shown >= TV.PURE_SHARE) nodeClass[i] = voted;
            }
        }
    }

    // Union of all leaf ordinals under `nodeIds` in O(leafCount) via difference-array prefix sum.
    function leavesUnderNodes(model, nodeIds) {
        const leafCount = model.leafCount;
        const diff = new Int32Array(leafCount + 1);
        for (let idx = 0; idx < nodeIds.length; idx++) {
            const node = nodeIds[idx];
            diff[model.firstLeaf[node]]++;
            diff[model.lastLeaf[node] + 1]--;
        }
        const out = [];
        let depth = 0;
        for (let k = 0; k < leafCount; k++) {
            depth += diff[k];
            if (depth > 0) out.push(k);
        }
        return Int32Array.from(out);
    }
    TV.leavesUnderNodes = leavesUnderNodes;

    function rebuildCustomColors() {
        const bd = state.branchData;
        if (!bd || !state.model) return;
        bd.customColors = buildCustomColors(state.model, bd.colorSource);
        bd.customLegendMark = null;
        bd.customLegendRange = null;
        syncDataButtonBadge();
        if (TV.showLegend) TV.showLegend();
        TV.minimapChanged();
        TV.requestDraw();
    }

    TV.setColorSource = function (source) {
        if (!state.branchData) return;
        state.branchData.colorSource = source || "network";
        rebuildCustomColors();
        renderDataCard();
    };

    // Nodes covered by a custom gradient legend bar in [low, high].
    TV.customBarNodesInRange = function (bar, low, high) {
        const nodes = [];
        for (let i = 0; i < bar.count; i++) {
            if (bar.values[i] >= low && bar.values[i] <= high) nodes.push(bar.nodes[i]);
        }
        return Int32Array.from(nodes);
    };

    // Mark nodes/leaves from the custom attribute legend (highlights leaves as state.matches and clades as cladeMatches).
    TV.markCustomLegend = function (key, nodes, leaves, range) {
        const bd = state.branchData;
        if (!bd) return;
        state.legendMark = null;
        state.legendRange = null;
        bd.customLegendMark = key;
        bd.customLegendRange = range || null;
        const model = state.model;
        const internal = [];
        if (model && nodes) {
            for (let i = 0; i < nodes.length; i++) {
                if (model.childCount[nodes[i]] > 0) internal.push(nodes[i]);
            }
        }
        state.cladeMatches = Int32Array.from(internal);
        TV.markLeaves(leaves || new Int32Array(0));
        if (TV.refreshLegendMarks) TV.refreshLegendMarks();
    };

    TV.clearCustomLegendMark = function () {
        const bd = state.branchData;
        if (!bd || bd.customLegendMark === null) return;
        bd.customLegendMark = null;
        bd.customLegendRange = null;
        state.cladeMatches = new Int32Array(0);
        TV.markLeaves(new Int32Array(0));
        if (TV.refreshLegendMarks) TV.refreshLegendMarks();
    };

    // ---- Phase 3 specialized visual helpers (HPD bars, categorical event shapes, branch width & low support) ------

    const SHAPE_ORDER = ["circle", "square", "diamond", "triangle", "triangle-down", "hexagon"];

    // Add a closed geometric glyph centred at (cx, cy) with radius `r` to any Path2D or SvgPath.
    TV.drawShapePath = function (path, shape, cx, cy, r) {
        if (shape === "square") {
            const d = r * 0.88;
            path.moveTo(cx - d, cy - d);
            path.lineTo(cx + d, cy - d);
            path.lineTo(cx + d, cy + d);
            path.lineTo(cx - d, cy + d);
            path.closePath();
            return;
        }
        if (shape === "diamond") {
            const d = r * 1.12;
            path.moveTo(cx, cy - d);
            path.lineTo(cx + d, cy);
            path.lineTo(cx, cy + d);
            path.lineTo(cx - d, cy);
            path.closePath();
            return;
        }
        if (shape === "triangle") {
            const h = r * 1.1;
            const w = r * 1.05;
            path.moveTo(cx, cy - h);
            path.lineTo(cx + w, cy + h * 0.78);
            path.lineTo(cx - w, cy + h * 0.78);
            path.closePath();
            return;
        }
        if (shape === "triangle-down") {
            const h = r * 1.1;
            const w = r * 1.05;
            path.moveTo(cx - w, cy - h * 0.78);
            path.lineTo(cx + w, cy - h * 0.78);
            path.lineTo(cx, cy + h);
            path.closePath();
            return;
        }
        if (shape === "hexagon") {
            const d = r * 1.05;
            for (let k = 0; k < 6; k++) {
                const a = (Math.PI / 3) * k - Math.PI / 6;
                const px = cx + d * Math.cos(a);
                const py = cy + d * Math.sin(a);
                if (k === 0) path.moveTo(px, py); else path.lineTo(px, py);
            }
            path.closePath();
            return;
        }
        path.moveTo(cx + r, cy);
        path.arc(cx, cy, r, 0, 2 * Math.PI);
    };

    // Semantic glyph + Okabe-Ito colour scheme for a categorical attribute (NHX D=Y/N, PhyloXML events, etc.).
    const shapeSchemeCache = new WeakMap();
    TV.shapeSchemeOf = function (model, attrKey) {
        if (!model || !attrKey || attrKey === "off") return null;
        const attr = model.attributeMap && model.attributeMap.get(attrKey);
        if (!attr || attr.kind !== "category" || !attr.categories || !attr.categories.length) return null;
        let byKey = shapeSchemeCache.get(model);
        if (!byKey) shapeSchemeCache.set(model, byKey = new Map());
        if (byKey.has(attrKey)) return byKey.get(attrKey);

        const semanticFor = (label, idx) => {
            const low = String(label || "").trim().toLowerCase();
            if (low === "y" || low === "yes" || low === "true" || low === "dup" || low === "duplication") {
                return { shape: "square", css: rgbCss([213, 94, 0]) };
            }
            if (low === "n" || low === "no" || low === "false" || low === "spec" || low === "speciation") {
                return { shape: "circle", css: rgbCss([0, 114, 178]) };
            }
            if (low === "loss" || low === "lost") {
                return { shape: "triangle-down", css: rgbCss([204, 121, 167]) };
            }
            if (low === "transfer" || low === "hgt" || low === "horizontal") {
                return { shape: "diamond", css: rgbCss([0, 158, 115]) };
            }
            return {
                shape: SHAPE_ORDER[idx % SHAPE_ORDER.length],
                css: rgbCss(CATEGORY_PALETTE[idx % CATEGORY_PALETTE.length]),
            };
        };

        const rowNodes = attr.categories.map(() => []);
        for (let i = 0; i < model.nodeCount; i++) {
            const code = attr.codeAt(i);
            if (code >= 0 && code < rowNodes.length) rowNodes[code].push(i);
        }
        const entries = attr.categories.map((label, code) => {
            const visual = semanticFor(label, code);
            const nodes = Int32Array.from(rowNodes[code]);
            return {
                code,
                label,
                shape: visual.shape,
                css: visual.css,
                count: nodes.length,
                nodes,
                leaves: leavesUnderNodes(model, nodes),
            };
        }).filter((entry) => entry.count > 0);
        const byCode = new Map(entries.map((entry) => [entry.code, entry]));
        const scheme = { attr, title: attr.key, scope: attr.scope, entries, byCode };
        byKey.set(attrKey, scheme);
        return scheme;
    };

    // Coordinate mapping for horizontal HPD / confidence interval bars in Rectangular Phylogram mode.
    // Supports branch-length intervals (MrBayes length_95%_HPD), height/age from tips (BEAST height_95%_HPD),
    // and forward time/date intervals (Auspice num_date_confidence), automatically matching tree units or rescaling.
    TV.rangeBarSpec = function (model, layout, attrKey) {
        if (!model || !layout || !attrKey || attrKey === "off") return null;
        if (layout.kind !== "rectangular" || layout.mode !== "lengths" || !model.hasLengths) return null;
        const attr = model.attributeMap && model.attributeMap.get(attrKey);
        if (!attr || attr.kind !== "range") return null;

        const key = attr.key;
        const baseName = key.replace(/(_95%_hpd|_hpd|_confidence|_range|_ci|_interval)$/i, "");
        const paired = baseName && baseName !== key && model.attributeMap ? model.attributeMap.get(baseName) : null;
        const pairedNumeric = paired && paired.kind === "number" ? paired : null;
        const tipMax = layout.width > 0 ? layout.width : 1;

        // Case 1: Incoming branch length range (e.g. MrBayes length_95%_HPD): anchored at parent x0.
        if (/^(length|brlen|branch_length)/i.test(key)) {
            return {
                attr,
                title: key,
                boundsAt(i) {
                    const pair = attr.valueAt(i);
                    if (!pair) return null;
                    const p = model.parent[i];
                    const x0 = p >= 0 ? layout.x[p] : 0;
                    return [x0 + pair[0], x0 + pair[1]];
                },
            };
        }

        // Case 2: Node height or age measured backwards from tips (BEAST height_95%_HPD / age_95%_HPD).
        if (/(height|age)/i.test(key)) {
            // Check whether the height values share the tree's branch-length units (true BEAST time-tree).
            let sameUnit = attr.max !== null && attr.max <= tipMax * 2.5;
            if (sameUnit && pairedNumeric) {
                let checked = 0;
                let close = 0;
                for (let i = 0; i < model.nodeCount; i++) {
                    const h = pairedNumeric.valueAt(i);
                    if (Number.isNaN(h)) continue;
                    checked++;
                    const treeH = tipMax - layout.x[i];
                    if (Math.abs(h - treeH) <= Math.max(0.5 * tipMax, 1e-6)) close++;
                }
                if (checked > 0 && close / checked < 0.5) sameUnit = false;
            }
            if (sameUnit) {
                return {
                    attr,
                    title: key,
                    boundsAt(i) {
                        const pair = attr.valueAt(i);
                        if (!pair) return null;
                        return [tipMax - pair[1], tipMax - pair[0]];
                    },
                };
            }
            // Mixed units (e.g., Ma heights on a substitution-length tree): rescale proportionally around layout.x[i].
            const maxRef = Math.max(pairedNumeric && pairedNumeric.max ? pairedNumeric.max : 0, attr.max || 0, 1e-9);
            const scale = tipMax / maxRef;
            return {
                attr,
                title: key,
                boundsAt(i) {
                    const pair = attr.valueAt(i);
                    if (!pair) return null;
                    const own = pairedNumeric ? pairedNumeric.valueAt(i) : NaN;
                    const anchor = !Number.isNaN(own) ? own : (pair[0] + pair[1]) / 2;
                    return [layout.x[i] - (pair[1] - anchor) * scale, layout.x[i] + (anchor - pair[0]) * scale];
                },
            };
        }

        // Case 3: Forward time/date/divergence intervals (e.g. Auspice num_date_confidence).
        let scale = 1;
        if (pairedNumeric) {
            let minV = Infinity, maxV = -Infinity, minX = 0, maxX = 0;
            for (let i = 0; i < model.nodeCount; i++) {
                const v = pairedNumeric.valueAt(i);
                if (Number.isNaN(v)) continue;
                if (v < minV) { minV = v; minX = layout.x[i]; }
                if (v > maxV) { maxV = v; maxX = layout.x[i]; }
            }
            const dv = maxV - minV;
            const dx = Math.abs(maxX - minX);
            if (dv > 1e-9 && dx > 1e-9) scale = dx / dv;
        } else if (attr.max !== null && attr.min !== null) {
            const span = attr.max - attr.min;
            if (span > tipMax * 2.5 || (span > 0 && span < tipMax * 0.01)) {
                scale = tipMax / span;
            }
        }
        return {
            attr,
            title: key,
            boundsAt(i) {
                const pair = attr.valueAt(i);
                if (!pair) return null;
                const own = pairedNumeric ? pairedNumeric.valueAt(i) : NaN;
                const anchor = !Number.isNaN(own) ? own : (pair[0] + pair[1]) / 2;
                return [layout.x[i] - (anchor - pair[0]) * scale, layout.x[i] + (pair[1] - anchor) * scale];
            },
        };
    };

    // Continuous numeric metric used to scale branch stroke width (layers on top of SSN network colours).
    TV.widthSpecOf = function (model, widthSource) {
        if (!model || !widthSource || widthSource === "off") return null;
        if (widthSource.startsWith("support:")) {
            const idx = Number(widthSource.slice(8));
            const set = model.supportSets && model.supportSets[idx];
            if (set && set.count > 0 && set.min !== null && set.max !== null) {
                return {
                    title: TV.supportLabelOf(set),
                    min: set.min,
                    max: set.max,
                    valueAt: (i) => (model.childCount[i] > 0 ? set.raw[i] : NaN),
                };
            }
            if (idx === 0 && model.support && TV.hasSupport(model)) {
                return {
                    title: t("Support"),
                    min: 0,
                    max: 100,
                    valueAt: (i) => (model.childCount[i] > 0 && model.support[i] >= 0 ? model.support[i] : NaN),
                };
            }
            return null;
        }
        if (widthSource.startsWith("attr:")) {
            const attr = model.attributeMap && model.attributeMap.get(widthSource.slice(5));
            if (!attr || attr.kind !== "number" || attr.min === null || attr.max === null) return null;
            return {
                title: attr.key,
                min: attr.min,
                max: attr.max,
                valueAt: (i) => attr.valueAt(i),
            };
        }
        return null;
    };

    // Whether internal node `i` fails the low-support emphasis threshold.
    TV.isWeakSupportNode = function (model, bd, i) {
        if (!model || !bd || bd.lowSupportStyle === "off") return false;
        if (i === model.root || model.childCount[i] === 0) return false;
        const cutoff = bd.lowSupportCutoff;
        if (cutoff === null || cutoff === undefined || !Number.isFinite(cutoff)) return false;
        const sets = model.source === "uploaded" && model.supportSets && model.supportSets.length ? model.supportSets : null;
        if (sets) {
            const set = sets[bd.supportSlot] || sets[0];
            const v = set.raw[i];
            return !Number.isNaN(v) && v < cutoff;
        }
        return model.support && model.support[i] >= 0 && model.support[i] < cutoff;
    };

    // ---- Rule-based filtering, stepping, folding & SSN selection ---------------------------------------------------

    // Available filterable fields for the current model.
    function filterFields(model) {
        if (!model) return [];
        const fields = [];
        if (model.supportSets && model.supportSets.length) {
            for (const set of model.supportSets) {
                fields.push({ id: "support:" + set.index, label: TV.supportLabelOf(set), kind: "number", scale: set.scale, min: set.min, max: set.max });
            }
        } else if (TV.hasSupport(model)) {
            fields.push({ id: "support:0", label: t("Support"), kind: "number", scale: 1, min: 0, max: 100 });
        }
        if (model.hasLengths) {
            fields.push({ id: "branch_length", label: t("Branch length"), kind: "number" });
        }
        fields.push({ id: "clade_leaves", label: t("Leaves in clade"), kind: "number" });
        if (model.cladeNames && model.cladeNames.size) {
            fields.push({ id: "clade_name", label: t("Clade name"), kind: "text" });
        }
        for (const attr of model.attributes || []) {
            fields.push({ id: "attr:" + attr.key, label: attr.key, kind: attr.kind, attr });
        }
        return fields;
    }

    function defaultRuleFor(field) {
        const base = { id: nextRuleId++, field: field.id };
        if (field.kind === "number") {
            let value = "";
            if (field.id.startsWith("support:")) value = field.scale === 100 ? "0.95" : field.scale === 1 ? "80" : (field.min !== null ? String(field.min) : "0");
            else if (field.id === "clade_leaves") value = "2";
            else value = "0";
            return Object.assign(base, { op: "gte", value, value2: "" });
        }
        if (field.kind === "range") {
            return Object.assign(base, { op: "width_lte", value: "", value2: "" });
        }
        if (field.kind === "category") {
            const first = field.attr && field.attr.categories.length ? [field.attr.categories[0]] : [];
            return Object.assign(base, { op: "in", categories: first });
        }
        return Object.assign(base, { op: "contains", value: "" });
    }

    function evaluateSingleRule(model, rule, node) {
        const field = rule.field;
        const isLeaf = model.childCount[node] === 0;
        const op = rule.op;
        let num = NaN;
        let pair = null;
        let text = null;

        if (field.startsWith("support:")) {
            if (isLeaf) return false;
            const idx = Number(field.slice(8));
            const set = model.supportSets && model.supportSets[idx];
            num = set ? set.raw[node] : (idx === 0 && model.support[node] >= 0 ? model.support[node] : NaN);
        } else if (field === "branch_length") {
            if (!model.hasLengths || node === model.root) return false;
            num = model.length[node];
        } else if (field === "clade_leaves") {
            if (isLeaf) return false;
            num = TV.leavesUnder(model, node);
        } else if (field === "clade_name") {
            if (isLeaf) return false;
            text = (model.cladeNames && model.cladeNames.get(node)) || null;
        } else if (field.startsWith("attr:")) {
            const attr = model.attributeMap && model.attributeMap.get(field.slice(5));
            if (!attr) return false;
            if (attr.kind === "number") num = attr.valueAt(node);
            else if (attr.kind === "range") pair = attr.valueAt(node);
            else text = attr.valueAt(node);
        } else {
            return false;
        }

        if (op === "present") return !Number.isNaN(num) || pair !== null || (text !== null && text !== "");
        if (op === "missing") return Number.isNaN(num) && pair === null && (text === null || text === "");

        // Numeric rules
        if (op === "gte" || op === "lte" || op === "gt" || op === "lt" || op === "between") {
            if (Number.isNaN(num)) return false;
            const v1 = Number(rule.value);
            if (rule.value === "" || !Number.isFinite(v1)) return false;
            if (op === "gte") return num >= v1;
            if (op === "lte") return num <= v1;
            if (op === "gt") return num > v1;
            if (op === "lt") return num < v1;
            const v2 = Number(rule.value2);
            if (rule.value2 === "" || !Number.isFinite(v2)) return false;
            return num >= Math.min(v1, v2) && num <= Math.max(v1, v2);
        }
        // Range rules
        if (op === "width_lte" || op === "width_gte" || op === "low_gte" || op === "high_lte") {
            if (!pair) return false;
            const v1 = Number(rule.value);
            if (rule.value === "" || !Number.isFinite(v1)) return false;
            if (op === "width_lte") return (pair[1] - pair[0]) <= v1;
            if (op === "width_gte") return (pair[1] - pair[0]) >= v1;
            if (op === "low_gte") return pair[0] >= v1;
            return pair[1] <= v1;
        }
        // Category rules
        if (op === "in" || op === "not_in") {
            const chosen = rule.categories || [];
            if (!chosen.length) return false;
            const has = text !== null && chosen.includes(text);
            return op === "in" ? has : (text !== null && !has);
        }
        // Text rules
        if (op === "contains" || op === "equals") {
            if (text === null) return false;
            const needle = String(rule.value || "").trim().toLowerCase();
            if (!needle) return false;
            const hay = text.toLowerCase();
            return op === "equals" ? hay === needle : hay.includes(needle);
        }
        return false;
    }

    // Minimal (deepest / most specific) matching nodes: drop any matched ancestor that already has a matched descendant.
    function minimalNodes(model, matchedNodes, matchedSet) {
        const hasDesc = new Uint8Array(model.nodeCount);
        for (let i = 0; i < model.nodeCount - 1; i++) {
            if (matchedSet[i] || hasDesc[i]) {
                const p = model.parent[i];
                if (p >= 0) hasDesc[p] = 1;
            }
        }
        const out = [];
        for (let idx = 0; idx < matchedNodes.length; idx++) {
            const node = matchedNodes[idx];
            if (!hasDesc[node]) out.push(node);
        }
        return Int32Array.from(out);
    }

    // Recompute matchedNodes and matchedLeaves from state.branchData.rules.
    TV.evaluateBranchRules = function () {
        const model = state.model;
        const bd = state.branchData;
        if (!model || !bd) return 0;
        const rules = bd.rules;
        if (!rules.length) {
            bd.matchedNodes = new Int32Array(0);
            bd.matchedNodeSet = null;
            bd.matchedLeaves = new Int32Array(0);
            bd.matchedInNetwork = 0;
            bd.matchedStep = -1;
            syncDataButtonBadge();
            updateRuleSummaryDom();
            TV.minimapChanged();
            TV.requestDraw();
            return 0;
        }
        const live = state.layout ? state.layout.live : null;
        const through = state.layout ? state.layout.through : null;
        const set = new Uint8Array(model.nodeCount);
        const found = [];
        const allMode = bd.matchMode !== "any";
        for (let i = 0; i < model.nodeCount; i++) {
            if (live && !live[i]) continue;
            if (through && through[i] === 1) continue;
            const isLeaf = model.childCount[i] === 0;
            if (bd.scope === "internal" && isLeaf) continue;
            if (bd.scope === "leaf" && !isLeaf) continue;
            let ok = allMode;
            for (let r = 0; r < rules.length; r++) {
                const hit = evaluateSingleRule(model, rules[r], i);
                if (allMode && !hit) { ok = false; break; }
                if (!allMode && hit) { ok = true; break; }
            }
            if (ok) {
                set[i] = 1;
                found.push(i);
            }
        }
        bd.matchedNodes = Int32Array.from(found);
        bd.matchedNodeSet = found.length ? set : null;
        if (bd.matchedStep >= found.length) bd.matchedStep = found.length ? 0 : -1;
        recomputeMatchedLeaves();
        syncDataButtonBadge();
        updateRuleSummaryDom();
        TV.minimapChanged();
        TV.requestDraw();
        return found.length;
    };

    function recomputeMatchedLeaves() {
        const model = state.model;
        const bd = state.branchData;
        if (!model || !bd || !bd.matchedNodes.length) {
            if (bd) { bd.matchedLeaves = new Int32Array(0); bd.matchedInNetwork = 0; }
            return;
        }
        let targetNodes = bd.matchedNodes;
        if (bd.cladeSelectionMode === "minimal" && bd.matchedNodeSet) {
            targetNodes = minimalNodes(model, bd.matchedNodes, bd.matchedNodeSet);
        } else if (bd.cladeSelectionMode === "current") {
            const idx = bd.matchedStep >= 0 && bd.matchedStep < bd.matchedNodes.length ? bd.matchedStep : 0;
            targetNodes = Int32Array.of(bd.matchedNodes[idx]);
        }
        const rawLeaves = leavesUnderNodes(model, targetNodes);
        const live = state.layout ? state.layout.live : null;
        const colors = state.colors && state.colors.leafClass.length === model.leafCount ? state.colors : null;
        const visibleLeaves = [];
        let inNet = 0;
        for (let idx = 0; idx < rawLeaves.length; idx++) {
            const k = rawLeaves[idx];
            if (live && !live[model.leafNode[k]]) continue;
            visibleLeaves.push(k);
            if (model.viewerNode[k] >= 0 && (!colors || colors.leafClass[k] !== TV.NO_CLASS)) inNet++;
        }
        bd.matchedLeaves = Int32Array.from(visibleLeaves);
        bd.matchedInNetwork = inNet;
    }

    // Select the leaves covered by the active branch rules in the SSN network.
    TV.selectRuleMatchesInNetwork = function (mode) {
        const model = state.model;
        const bd = state.branchData;
        if (!model || !bd || !bd.matchedLeaves.length) return Promise.resolve(false);
        const colors = state.colors && state.colors.leafClass.length === model.leafCount ? state.colors : null;
        const selectable = [];
        for (let i = 0; i < bd.matchedLeaves.length; i++) {
            const k = bd.matchedLeaves[i];
            if (model.viewerNode[k] < 0) continue;
            if (colors && colors.leafClass[k] === TV.NO_CLASS) continue;
            selectable.push(k);
        }
        if (!selectable.length) return Promise.resolve(false);
        return TV.selectLeaves(Int32Array.from(selectable), mode || "replace");
    };

    // Fold every matched internal clade (excluding root).
    TV.foldRuleMatches = function () {
        const model = state.model;
        const bd = state.branchData;
        if (!model || !bd || !bd.matchedNodes.length) return 0;
        const clades = [];
        for (let i = 0; i < bd.matchedNodes.length; i++) {
            const node = bd.matchedNodes[i];
            if (node !== model.root && model.childCount[node] > 0) clades.push(node);
        }
        return TV.foldNodes ? TV.foldNodes(clades) : 0;
    };

    // Step through matched nodes (delta: +1 or -1), expanding ancestors and bringing the node into view.
    TV.stepRuleMatch = function (delta) {
        const bd = state.branchData;
        const model = state.model;
        if (!bd || !model || !bd.matchedNodes.length) return -1;
        const count = bd.matchedNodes.length;
        bd.matchedStep = bd.matchedStep < 0 ? (delta >= 0 ? 0 : count - 1) : (bd.matchedStep + delta + count) % count;
        const node = bd.matchedNodes[bd.matchedStep];
        TV.expandToShow(node);
        if (model.childCount[node] === 0) TV.focusLeaf(model.leafOrdinal[node]);
        else TV.zoomToNode(node);
        state.pinned = node;
        if (TV.onPinNode) TV.onPinNode(node);
        if (bd.cladeSelectionMode === "current") recomputeMatchedLeaves();
        updateRuleSummaryDom();
        TV.requestDraw();
        return node;
    };

    // Does the current branchData have any active visual or filter setting?
    function hasActiveDataSetting() {
        const bd = state.branchData;
        if (!bd) return false;
        return bd.labelSource !== "off"
            || bd.colorSource !== "network"
            || bd.hpdAttr !== "off"
            || bd.shapeAttr !== "off"
            || bd.widthSource !== "off"
            || bd.lowSupportStyle !== "off"
            || bd.rules.length > 0;
    }

    function syncDataButtonBadge() {
        const btn = $("data-btn");
        if (!btn) return;
        btn.classList.toggle("has-active", hasActiveDataSetting());
    }

    // ---- Branch Data Card UI ---------------------------------------------------------------------------------------

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function option(value, label, selected) {
        const opt = document.createElement("option");
        opt.value = value;
        opt.textContent = label;
        if (selected) opt.selected = true;
        return opt;
    }

    function updateRuleSummaryDom() {
        const box = $("data-rule-summary");
        const actions = $("data-rule-actions");
        if (!box) return;
        const bd = state.branchData;
        const model = state.model;
        if (!bd || !model || !bd.rules.length) {
            box.textContent = t("Add a rule to highlight, fold or select clades and leaves by branch data.");
            if (actions) actions.hidden = true;
            return;
        }
        const n = bd.matchedNodes.length;
        const stepPart = bd.matchedStep >= 0 && n > 0
            ? " (" + t("{current} of {count}", { current: (bd.matchedStep + 1).toLocaleString(), count: n.toLocaleString() }) + ")"
            : "";
        box.textContent = n === 0
            ? t("No nodes match the current rules.")
            : t("{nodes} matched{step} · {leaves} leaves ({network} in network)", {
                nodes: n.toLocaleString(),
                step: stepPart,
                leaves: bd.matchedLeaves.length.toLocaleString(),
                network: bd.matchedInNetwork.toLocaleString(),
            });
        if (actions) {
            actions.hidden = false;
            const prev = $("data-step-prev"), next = $("data-step-next");
            const sel = $("data-select-btn"), fold = $("data-fold-btn");
            if (prev) prev.disabled = n < 1;
            if (next) next.disabled = n < 1;
            if (sel) sel.disabled = bd.matchedInNetwork < 1;
            if (fold) fold.disabled = !Array.from(bd.matchedNodes).some((id) => id !== model.root && model.childCount[id] > 0);
        }
    }

    function renderDataCard() {
        const panel = $("data-card");
        if (!panel) return;
        const model = state.model;
        const bd = state.branchData;
        panel.replaceChildren();
        panel.appendChild(TV.cardHead("data-card", t("Branch data"), "data-title"));
        if (!model || !bd) return;

        // 1. Labels on tree
        panel.appendChild(el("div", "group-title", t("Labels on branches")));
        const labelGrid = el("div", "data-rows");
        labelGrid.appendChild(el("label", "k", t("Show")));
        const labelSel = document.createElement("select");
        labelSel.id = "data-label-select";
        labelSel.setAttribute("aria-label", t("Branch label source"));
        labelSel.appendChild(option("off", t("Off"), bd.labelSource === "off"));
        const sets = model.supportSets || [];
        if (sets.length > 1) {
            labelSel.appendChild(option("support:all", t("All support ({names})", { names: sets.map(TV.supportLabelOf).join(" / ") }), bd.labelSource === "support:all"));
        }
        if (sets.length) {
            for (const set of sets) labelSel.appendChild(option("support:" + set.index, TV.supportLabelOf(set), bd.labelSource === "support:" + set.index));
        } else if (TV.hasSupport(model)) {
            labelSel.appendChild(option("support:0", t("Support"), bd.labelSource === "support:0"));
        }
        if (model.cladeNames && model.cladeNames.size) {
            labelSel.appendChild(option("clade_name", t("Clade names"), bd.labelSource === "clade_name"));
        }
        if (model.hasLengths) {
            labelSel.appendChild(option("branch_length", t("Branch lengths"), bd.labelSource === "branch_length"));
        }
        for (const attr of model.attributes || []) {
            labelSel.appendChild(option("attr:" + attr.key, attr.key, bd.labelSource === "attr:" + attr.key));
        }
        labelSel.addEventListener("change", () => {
            bd.labelSource = labelSel.value;
            syncDataButtonBadge();
            renderDataCard();
            TV.requestDraw();
        });
        labelGrid.appendChild(labelSel);

        const isNumericLabel = bd.labelSource === "branch_length" || bd.labelSource.startsWith("support:")
            || (bd.labelSource.startsWith("attr:") && model.attributeMap && (model.attributeMap.get(bd.labelSource.slice(5)) || {}).kind === "number");
        if (isNumericLabel) {
            labelGrid.appendChild(el("label", "k", t("Minimum")));
            const minInput = document.createElement("input");
            minInput.type = "number";
            minInput.step = "any";
            minInput.id = "data-label-min";
            minInput.placeholder = t("Show all");
            minInput.setAttribute("aria-label", t("Minimum value to label"));
            minInput.value = bd.labelMin === null ? "" : String(bd.labelMin);
            minInput.addEventListener("input", () => {
                const raw = minInput.value.trim();
                const parsed = raw === "" ? null : Number(raw);
                bd.labelMin = parsed !== null && Number.isFinite(parsed) ? parsed : null;
                TV.requestDraw();
            });
            labelGrid.appendChild(minInput);
        }
        panel.appendChild(labelGrid);

        // 2. Support dots (when support exists)
        if (TV.hasSupport(model)) {
            panel.appendChild(el("div", "group-title", t("Support dots")));
            const supGrid = el("div", "data-rows");
            supGrid.appendChild(el("label", "k", t("Style")));
            const modeSel = document.createElement("select");
            modeSel.id = "data-support-mode";
            modeSel.setAttribute("aria-label", t("Support dot style"));
            modeSel.appendChild(option("ramp", t("Shaded colour (0–100%)"), bd.supportMode === "ramp"));
            modeSel.appendChild(option("size", t("Scaled dot size"), bd.supportMode === "size"));
            modeSel.appendChild(option("threshold", t("Threshold pass / fail"), bd.supportMode === "threshold"));
            modeSel.addEventListener("change", () => {
                bd.supportMode = modeSel.value;
                if (!state.showSupport) state.showSupport = true;
                if (TV.refreshSupportUi) TV.refreshSupportUi();
                renderDataCard();
                TV.requestDraw();
            });
            supGrid.appendChild(modeSel);

            if (sets.length > 1 && bd.supportMode !== "threshold") {
                supGrid.appendChild(el("label", "k", t("Metric")));
                const slotSel = document.createElement("select");
                slotSel.id = "data-support-slot";
                slotSel.setAttribute("aria-label", t("Support metric"));
                for (const set of sets) slotSel.appendChild(option(String(set.index), TV.supportLabelOf(set), bd.supportSlot === set.index));
                slotSel.addEventListener("change", () => {
                    bd.supportSlot = Number(slotSel.value);
                    if (TV.refreshSupportUi) TV.refreshSupportUi();
                    TV.requestDraw();
                });
                supGrid.appendChild(slotSel);
            }
            if (bd.supportMode === "threshold") {
                const slotList = sets.length ? sets : [{ index: 0, name: t("Support"), displayName: t("Support") }];
                for (let idx = 0; idx < slotList.length; idx++) {
                    supGrid.appendChild(el("label", "k", TV.supportLabelOf(slotList[idx]) + " ≥"));
                    const cutInput = document.createElement("input");
                    cutInput.type = "number";
                    cutInput.step = "any";
                    cutInput.dataset.slot = String(idx);
                    cutInput.setAttribute("aria-label", t("Threshold for {name}", { name: TV.supportLabelOf(slotList[idx]) }));
                    cutInput.value = bd.supportCutoffs[idx] === null || bd.supportCutoffs[idx] === undefined ? "" : String(bd.supportCutoffs[idx]);
                    cutInput.addEventListener("input", () => {
                        const raw = cutInput.value.trim();
                        const parsed = raw === "" ? null : Number(raw);
                        bd.supportCutoffs[idx] = parsed !== null && Number.isFinite(parsed) ? parsed : null;
                        if (TV.refreshSupportUi) TV.refreshSupportUi();
                        TV.requestDraw();
                    });
                    supGrid.appendChild(cutInput);
                }
            }
            panel.appendChild(supGrid);
        }

        // 3. Opt-in branch colour source
        const colorableAttrs = (model.attributes || []).filter((attr) => attr.kind === "category" || attr.kind === "number");
        const hasColorChoices = colorableAttrs.length > 0 || sets.length > 0 || Boolean(model.nodeColors && model.nodeColors.size);
        if (hasColorChoices) {
            panel.appendChild(el("div", "group-title", t("Branch colour source")));
            const colGrid = el("div", "data-rows");
            colGrid.appendChild(el("label", "k", t("Colour by")));
            const colSel = document.createElement("select");
            colSel.id = "data-color-select";
            colSel.setAttribute("aria-label", t("Branch colour source"));
            colSel.appendChild(option("network", t("Network colours (default)"), bd.colorSource === "network"));
            if (model.nodeColors && model.nodeColors.size) {
                colSel.appendChild(option("file", t("File colours"), bd.colorSource === "file"));
            }
            for (const set of sets) {
                colSel.appendChild(option("support:" + set.index, t("Support: {name}", { name: TV.supportLabelOf(set) }), bd.colorSource === "support:" + set.index));
            }
            for (const attr of colorableAttrs) {
                colSel.appendChild(option("attr:" + attr.key, attr.key, bd.colorSource === "attr:" + attr.key));
            }
            colSel.addEventListener("change", () => TV.setColorSource(colSel.value));
            colGrid.appendChild(colSel);
            panel.appendChild(colGrid);
        }

        // 3b. Specialized visual overlays (HPD bars, categorical node shapes, branch width & low-support emphasis)
        const rangeAttrs = (model.attributes || []).filter((attr) => attr.kind === "range");
        const catAttrs = (model.attributes || []).filter((attr) => attr.kind === "category");
        const numAttrs = (model.attributes || []).filter((attr) => attr.kind === "number");
        const hasWidthChoices = numAttrs.length > 0 || sets.length > 0 || TV.hasSupport(model);
        const hasSupport = TV.hasSupport(model);
        if (rangeAttrs.length || catAttrs.length || hasWidthChoices || hasSupport) {
            panel.appendChild(el("div", "group-title", t("Visual overlays")));
            const ovGrid = el("div", "data-rows");

            if (rangeAttrs.length) {
                ovGrid.appendChild(el("label", "k", t("Error bars")));
                const hpdSel = document.createElement("select");
                hpdSel.id = "data-hpd-select";
                hpdSel.setAttribute("aria-label", t("Node uncertainty bars"));
                hpdSel.appendChild(option("off", t("Off"), bd.hpdAttr === "off"));
                for (const attr of rangeAttrs) {
                    hpdSel.appendChild(option(attr.key, attr.key, bd.hpdAttr === attr.key));
                }
                hpdSel.addEventListener("change", () => {
                    bd.hpdAttr = hpdSel.value;
                    syncDataButtonBadge();
                    if (TV.showLegend) TV.showLegend();
                    renderDataCard();
                    TV.requestDraw();
                });
                ovGrid.appendChild(hpdSel);
            }

            if (catAttrs.length) {
                ovGrid.appendChild(el("label", "k", t("Node shapes")));
                const shapeSel = document.createElement("select");
                shapeSel.id = "data-shape-select";
                shapeSel.setAttribute("aria-label", t("Categorical node shapes"));
                shapeSel.appendChild(option("off", t("Off"), bd.shapeAttr === "off"));
                for (const attr of catAttrs) {
                    shapeSel.appendChild(option(attr.key, attr.key, bd.shapeAttr === attr.key));
                }
                shapeSel.addEventListener("change", () => {
                    bd.shapeAttr = shapeSel.value;
                    if (bd.customLegendMark && bd.customLegendMark.startsWith("shape:")) {
                        TV.clearCustomLegendMark();
                    }
                    syncDataButtonBadge();
                    if (TV.showLegend) TV.showLegend();
                    TV.requestDraw();
                });
                ovGrid.appendChild(shapeSel);
            }

            if (hasWidthChoices) {
                ovGrid.appendChild(el("label", "k", t("Branch width")));
                const widthSel = document.createElement("select");
                widthSel.id = "data-width-select";
                widthSel.setAttribute("aria-label", t("Scale branch thickness by"));
                widthSel.appendChild(option("off", t("Uniform (1 px)"), bd.widthSource === "off"));
                if (sets.length) {
                    for (const set of sets) {
                        widthSel.appendChild(option("support:" + set.index, t("Support: {name}", { name: TV.supportLabelOf(set) }), bd.widthSource === "support:" + set.index));
                    }
                } else if (hasSupport) {
                    widthSel.appendChild(option("support:0", t("Support"), bd.widthSource === "support:0"));
                }
                for (const attr of numAttrs) {
                    widthSel.appendChild(option("attr:" + attr.key, attr.key, bd.widthSource === "attr:" + attr.key));
                }
                widthSel.addEventListener("change", () => {
                    bd.widthSource = widthSel.value;
                    syncDataButtonBadge();
                    if (TV.showLegend) TV.showLegend();
                    TV.requestDraw();
                });
                ovGrid.appendChild(widthSel);
            }

            if (hasSupport) {
                ovGrid.appendChild(el("label", "k", t("Low support")));
                const lowSel = document.createElement("select");
                lowSel.id = "data-low-support-style";
                lowSel.setAttribute("aria-label", t("Low-support branch emphasis"));
                lowSel.appendChild(option("off", t("Off"), bd.lowSupportStyle === "off"));
                lowSel.appendChild(option("dim", t("Dim branches"), bd.lowSupportStyle === "dim"));
                lowSel.appendChild(option("dash", t("Dashed branches"), bd.lowSupportStyle === "dash"));
                lowSel.appendChild(option("both", t("Dim and dashed"), bd.lowSupportStyle === "both"));
                lowSel.addEventListener("change", () => {
                    bd.lowSupportStyle = lowSel.value;
                    syncDataButtonBadge();
                    if (TV.showLegend) TV.showLegend();
                    renderDataCard();
                    TV.requestDraw();
                });
                ovGrid.appendChild(lowSel);

                if (bd.lowSupportStyle !== "off") {
                    const activeSet = sets.length ? (sets[bd.supportSlot] || sets[0]) : null;
                    const cutoffLabel = activeSet ? TV.supportLabelOf(activeSet) + " <" : t("Cutoff") + " <";
                    ovGrid.appendChild(el("label", "k", cutoffLabel));
                    const lowInput = document.createElement("input");
                    lowInput.type = "number";
                    lowInput.step = "any";
                    lowInput.id = "data-low-support-cutoff";
                    lowInput.setAttribute("aria-label", t("Low-support cutoff"));
                    lowInput.value = bd.lowSupportCutoff === null || bd.lowSupportCutoff === undefined ? "" : String(bd.lowSupportCutoff);
                    lowInput.addEventListener("input", () => {
                        const raw = lowInput.value.trim();
                        const parsed = raw === "" ? null : Number(raw);
                        bd.lowSupportCutoff = parsed !== null && Number.isFinite(parsed) ? parsed : null;
                        if (TV.showLegend) TV.showLegend();
                        TV.requestDraw();
                    });
                    ovGrid.appendChild(lowInput);
                }
            }
            panel.appendChild(ovGrid);
            if (bd.hpdAttr !== "off" && (!state.layout || state.layout.kind !== "rectangular" || state.layout.mode !== "lengths" || !model.hasLengths)) {
                panel.appendChild(el("p", "note", t("Node uncertainty bars are drawn in Rectangular Phylogram mode.")));
            }
        }

        // 4. Filter & Selection rules
        const fields = filterFields(model);
        if (fields.length) {
            const ruleHead = el("div", "data-section-head");
            ruleHead.appendChild(el("div", "group-title", t("Filter and select")));
            const headBtns = el("div", "data-inline");
            if (sets.length >= 2 && sets[0].scale === 1 && sets[1].scale === 1) {
                const preset = el("button", "btn btn-sm", t("Strong splits (≥80 / ≥95)"));
                preset.type = "button";
                preset.id = "data-preset-strong";
                preset.addEventListener("click", () => {
                    bd.matchMode = "all";
                    bd.scope = "internal";
                    bd.rules = [
                        { id: nextRuleId++, field: "support:0", op: "gte", value: "80", value2: "" },
                        { id: nextRuleId++, field: "support:1", op: "gte", value: "95", value2: "" },
                    ];
                    TV.evaluateBranchRules();
                    renderDataCard();
                });
                headBtns.appendChild(preset);
            }
            const addBtn = el("button", "btn btn-sm", t("Add rule"));
            addBtn.type = "button";
            addBtn.id = "data-add-rule";
            addBtn.addEventListener("click", () => {
                bd.rules.push(defaultRuleFor(fields[0]));
                TV.evaluateBranchRules();
                renderDataCard();
            });
            headBtns.appendChild(addBtn);
            ruleHead.appendChild(headBtns);
            panel.appendChild(ruleHead);

            if (bd.rules.length) {
                const metaRow = el("div", "data-rule-meta");
                const modeSel = document.createElement("select");
                modeSel.id = "data-match-mode";
                modeSel.setAttribute("aria-label", t("Rule combination"));
                modeSel.appendChild(option("all", t("Match all (AND)"), bd.matchMode === "all"));
                modeSel.appendChild(option("any", t("Match any (OR)"), bd.matchMode === "any"));
                modeSel.addEventListener("change", () => { bd.matchMode = modeSel.value; TV.evaluateBranchRules(); });

                const scopeSel = document.createElement("select");
                scopeSel.id = "data-rule-scope";
                scopeSel.setAttribute("aria-label", t("Rule target"));
                scopeSel.appendChild(option("internal", t("Clades only"), bd.scope === "internal"));
                scopeSel.appendChild(option("leaf", t("Leaves only"), bd.scope === "leaf"));
                scopeSel.appendChild(option("both", t("Clades and leaves"), bd.scope === "both"));
                scopeSel.addEventListener("change", () => { bd.scope = scopeSel.value; TV.evaluateBranchRules(); });

                const clearBtn = el("button", "btn btn-sm btn-ghost", t("Clear"));
                clearBtn.type = "button";
                clearBtn.id = "data-clear-rules";
                clearBtn.addEventListener("click", () => {
                    bd.rules = [];
                    TV.evaluateBranchRules();
                    renderDataCard();
                });
                metaRow.append(modeSel, scopeSel, clearBtn);
                panel.appendChild(metaRow);

                const list = el("div", "data-rules");
                const fieldMap = new Map(fields.map((f) => [f.id, f]));
                for (const rule of bd.rules) {
                    const row = el("div", "data-rule-row");
                    const fieldObj = fieldMap.get(rule.field) || fields[0];
                    rule.field = fieldObj.id;

                    const fSel = document.createElement("select");
                    fSel.className = "rule-field";
                    fSel.setAttribute("aria-label", t("Rule field"));
                    for (const f of fields) fSel.appendChild(option(f.id, f.label, f.id === rule.field));
                    fSel.addEventListener("change", () => {
                        const nextField = fieldMap.get(fSel.value);
                        const fresh = defaultRuleFor(nextField);
                        Object.assign(rule, fresh, { id: rule.id });
                        TV.evaluateBranchRules();
                        renderDataCard();
                    });

                    const opSel = document.createElement("select");
                    opSel.className = "rule-op";
                    opSel.setAttribute("aria-label", t("Rule comparison"));
                    const ops = fieldObj.kind === "number"
                        ? [["gte", "≥"], ["lte", "≤"], ["gt", ">"], ["lt", "<"], ["between", t("between")], ["present", t("present")], ["missing", t("missing")]]
                        : fieldObj.kind === "range"
                            ? [["width_lte", t("width ≤")], ["width_gte", t("width ≥")], ["low_gte", t("low ≥")], ["high_lte", t("high ≤")], ["present", t("present")], ["missing", t("missing")]]
                            : fieldObj.kind === "category"
                                ? [["in", t("is")], ["not_in", t("is not")], ["present", t("present")], ["missing", t("missing")]]
                                : [["contains", t("contains")], ["equals", t("equals")], ["present", t("present")], ["missing", t("missing")]];
                    if (!ops.some(([code]) => code === rule.op)) rule.op = ops[0][0];
                    for (const [code, label] of ops) opSel.appendChild(option(code, label, code === rule.op));
                    opSel.addEventListener("change", () => {
                        rule.op = opSel.value;
                        TV.evaluateBranchRules();
                        renderDataCard();
                    });

                    const remove = el("button", "btn btn-icon btn-ghost rule-remove");
                    remove.type = "button";
                    remove.title = t("Remove rule");
                    remove.setAttribute("aria-label", t("Remove rule"));
                    remove.appendChild(TV.icon("x"));
                    remove.addEventListener("click", () => {
                        bd.rules = bd.rules.filter((item) => item.id !== rule.id);
                        TV.evaluateBranchRules();
                        renderDataCard();
                    });

                    const top = el("div", "data-rule-top");
                    top.append(fSel, opSel, remove);
                    row.appendChild(top);

                    if (rule.op !== "present" && rule.op !== "missing") {
                        if (fieldObj.kind === "category" && fieldObj.attr) {
                            const chips = el("div", "data-rule-cats");
                            const chosen = new Set(rule.categories || []);
                            fieldObj.attr.categories.forEach((cat, idx) => {
                                const lbl = el("label", "data-cat-chip");
                                const box = document.createElement("input");
                                box.type = "checkbox";
                                box.checked = chosen.has(cat);
                                box.addEventListener("change", () => {
                                    if (box.checked) chosen.add(cat); else chosen.delete(cat);
                                    rule.categories = Array.from(chosen);
                                    TV.evaluateBranchRules();
                                });
                                const labelSpan = el("span", "", cat + " (" + fieldObj.attr.categoryCounts[idx] + ")");
                                lbl.append(box, labelSpan);
                                chips.appendChild(lbl);
                            });
                            row.appendChild(chips);
                        } else {
                            const vals = el("div", "data-rule-vals");
                            const input1 = document.createElement("input");
                            input1.type = fieldObj.kind === "text" ? "text" : "number";
                            if (fieldObj.kind !== "text") input1.step = "any";
                            input1.className = "rule-val";
                            input1.setAttribute("aria-label", t("Rule value"));
                            input1.value = rule.value === undefined ? "" : String(rule.value);
                            input1.addEventListener("input", () => { rule.value = input1.value; TV.evaluateBranchRules(); });
                            vals.appendChild(input1);
                            if (rule.op === "between") {
                                vals.appendChild(el("span", "k", t("to")));
                                const input2 = document.createElement("input");
                                input2.type = "number";
                                input2.step = "any";
                                input2.className = "rule-val";
                                input2.setAttribute("aria-label", t("Upper bound"));
                                input2.value = rule.value2 === undefined ? "" : String(rule.value2);
                                input2.addEventListener("input", () => { rule.value2 = input2.value; TV.evaluateBranchRules(); });
                                vals.appendChild(input2);
                            }
                            row.appendChild(vals);
                        }
                    }
                    list.appendChild(row);
                }
                panel.appendChild(list);
            }

            const summary = el("p", "note data-summary");
            summary.id = "data-rule-summary";
            panel.appendChild(summary);

            const actions = el("div", "data-actions");
            actions.id = "data-rule-actions";
            actions.hidden = !bd.rules.length;

            const navRow = el("div", "data-inline");
            const prev = el("button", "btn btn-sm", t("Previous"));
            prev.type = "button";
            prev.id = "data-step-prev";
            prev.addEventListener("click", () => TV.stepRuleMatch(-1));
            const next = el("button", "btn btn-sm", t("Next"));
            next.type = "button";
            next.id = "data-step-next";
            next.addEventListener("click", () => TV.stepRuleMatch(1));
            const foldBtn = el("button", "btn btn-sm", t("Fold matching"));
            foldBtn.type = "button";
            foldBtn.id = "data-fold-btn";
            foldBtn.addEventListener("click", () => TV.foldRuleMatches());
            navRow.append(prev, next, foldBtn);

            const selRow = el("div", "data-inline");
            const cladeMode = document.createElement("select");
            cladeMode.id = "data-clade-select-mode";
            cladeMode.setAttribute("aria-label", t("Which matched clades to select"));
            cladeMode.appendChild(option("all", t("All matched clades"), bd.cladeSelectionMode === "all"));
            cladeMode.appendChild(option("minimal", t("Most specific clades"), bd.cladeSelectionMode === "minimal"));
            cladeMode.appendChild(option("current", t("Current clade only"), bd.cladeSelectionMode === "current"));
            cladeMode.addEventListener("change", () => {
                bd.cladeSelectionMode = cladeMode.value;
                recomputeMatchedLeaves();
                updateRuleSummaryDom();
            });

            const netMode = document.createElement("select");
            netMode.id = "data-network-select-mode";
            netMode.setAttribute("aria-label", t("Network selection mode"));
            netMode.appendChild(option("replace", t("Replace"), true));
            netMode.appendChild(option("add", t("Add"), false));
            netMode.appendChild(option("toggle", t("Toggle"), false));

            const selBtn = el("button", "btn btn-sm btn-primary", t("Select in network"));
            selBtn.type = "button";
            selBtn.id = "data-select-btn";
            selBtn.addEventListener("click", () => TV.selectRuleMatchesInNetwork(netMode.value));
            selRow.append(cladeMode, netMode, selBtn);

            actions.append(navRow, selRow);
            panel.appendChild(actions);
            updateRuleSummaryDom();
        }
    }

    TV.renderDataCard = renderDataCard;
})(window.TreeView);
