/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tree View's persistent rooting and evolutionary analysis drawer:
 * - Persistent midpoint, outgroup-at-pinned, and original rooting on uploaded trees (/api/tree/root).
 * - Ancestral state reconstruction (Fitch parsimony or ML LG/WAG/JTT + G4), branch mutation inspection,
 *   mutation burst colouring, and collision-avoided top-branch callout pills.
 * - Co-evolution ("which evolves with which"): same-branch and rooted ordered transition pairs with
 *   geometric canvas/SVG branch markers, pair-state tree painting, and one-click SSN colour sync.
 * - Single alignment site and Meta Data / SSN cluster trait reconstruction with trait-associated site discovery.
 *
 * All DOM construction uses createElement + textContent (zero HTML sinks); all canvas overlays use
 * SvgContext-compatible primitives so PNG and SVG exports match the interactive canvas cleanly.
 */
window.TreeView = window.TreeView || {};

(function (TV) {
    "use strict";

    const state = TV.state;
    const $ = (id) => document.getElementById(id);
    const SVG_NS = "http://www.w3.org/2000/svg";

    // Colourblind-safe geometric marker hues (high contrast on both light and dark Studio Theme surfaces).
    const COLOR_SITE_I = "#0072b2";
    const COLOR_SITE_J = "#d55e00";

    // Sequential 5-stop mutation burst ramp (cool indigo/teal -> amber -> orange -> crimson).
    const BURST_STOPS = [
        [59, 130, 246],
        [20, 184, 166],
        [234, 179, 8],
        [249, 115, 22],
        [239, 68, 68],
    ];
    const BURST_STEPS = 16;

    const evo = {
        open: false,
        treeId: null,
        stateInfo: null,
        userRoot: null,
        isRooted: false,
        hasAlignment: false,
        alignedLeaves: 0,
        rootBusy: false,
        activeJobId: null,
        jobProgress: 0,
        jobMessage: "",
        runId: null,
        method: "parsimony",
        minOcc: 50,
        summary: null,
        branchCounts: null,
        tab: "branches",
        // Branches tab
        colorBurst: false,
        showCallouts: true,
        definingOnly: false,
        branchCache: new Map(),
        currentBranch: null,
        branchLoading: false,
        // Co-Evol tab
        coevMode: "same_branch",
        coevFilter: "",
        selectedPair: null, // { mode, row, detail }
        paintPair: false,
        pairCache: new Map(),
        // Site / Trait tab
        stMode: "site",
        siteData: null,
        traitData: null,
        selectedTraitId: "",
        // Which evolutionary palette currently owns branch ink: "none" | "burst" | "pair" | "site" | "trait"
        colorMode: "none",
        // Request sequence guards so stale responses never overwrite newer state
        stateSeq: 0,
        summarySeq: 0,
        branchSeq: 0,
        pairSeq: 0,
        stSeq: 0,
        finishedJobIds: new Set(),
        // Transient inline feedback timer
        msgTimer: 0,
    };

    // ---- Small DOM & formatting helpers ----------------------------------------------------------------------------

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function addChildren(parent, list) {
        for (let i = 0; i < list.length; i++) parent.appendChild(list[i]);
    }

    function truncateText(text, maxLen) {
        const str = String(text || "");
        return str.length > maxLen ? str.slice(0, Math.max(1, maxLen - 1)) + "…" : str;
    }

    function formatPct(fraction) {
        if (!Number.isFinite(fraction)) return "—";
        return Math.round(fraction * 100) + "%";
    }

    function formatScore(value) {
        if (!Number.isFinite(value)) return "—";
        if (Math.abs(value) >= 100) return String(Math.round(value));
        if (Math.abs(value) >= 10) return value.toFixed(1);
        return value.toFixed(2);
    }

    function formatSupport(value) {
        if (!Number.isFinite(value)) return "—";
        if (value <= 1.0001) return value.toFixed(2);
        return Math.round(value) + "%";
    }

    function nodeDisplayName(node) {
        const model = state.model;
        if (!model || !(node >= 0 && node < model.nodeCount)) return t("Branch {node}", { node: String(node) });
        if (model.childCount[node] === 0) {
            return model.labels[model.leafOrdinal[node]] || t("Leaf {node}", { node: String(node) });
        }
        const named = model.cladeNames && model.cladeNames.get(node);
        if (named) return named;
        return t("Clade {node}", { node: String(node) });
    }

    function setMessage(text, kind, autoClearMs) {
        clearTimeout(evo.msgTimer);
        const box = $("evo-message");
        if (!box) return;
        if (!text) {
            box.hidden = true;
            box.textContent = "";
            box.className = "evo-msg";
            return;
        }
        box.textContent = text;
        box.className = "evo-msg" + (kind ? " is-" + kind : "");
        box.hidden = false;
        if (autoClearMs > 0) {
            evo.msgTimer = setTimeout(() => {
                if (box.textContent === text) {
                    box.hidden = true;
                    box.textContent = "";
                }
            }, autoClearMs);
        }
    }

    // Inline 12x12 SVG marker glyph for drawer legend rows (matches TV.drawEvoMarkerPath).
    function markerSvg(shape, color) {
        const svg = document.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", "0 0 14 14");
        svg.setAttribute("aria-hidden", "true");
        svg.setAttribute("class", "evo-marker-svg");
        let glyph;
        if (shape === "diamond") {
            glyph = document.createElementNS(SVG_NS, "polygon");
            glyph.setAttribute("points", "7,1.4 12.6,7 7,12.6 1.4,7");
        } else if (shape === "star") {
            const pts = [];
            for (let k = 0; k < 10; k++) {
                const r = k % 2 === 0 ? 5.8 : 2.5;
                const a = -Math.PI / 2 + (Math.PI / 5) * k;
                pts.push((7 + r * Math.cos(a)).toFixed(2) + "," + (7 + r * Math.sin(a)).toFixed(2));
            }
            glyph = document.createElementNS(SVG_NS, "polygon");
            glyph.setAttribute("points", pts.join(" "));
        } else if (shape === "triangle") {
            glyph = document.createElementNS(SVG_NS, "polygon");
            glyph.setAttribute("points", "7,1.5 12.6,11.8 1.4,11.8");
        } else {
            glyph = document.createElementNS(SVG_NS, "circle");
            glyph.setAttribute("cx", "7");
            glyph.setAttribute("cy", "7");
            glyph.setAttribute("r", "4.8");
        }
        glyph.setAttribute("fill", color);
        svg.appendChild(glyph);
        return svg;
    }

    // ---- Geometric marker & rounded-pill path helpers (Canvas 2D + SvgPath compatible) -----------------------------

    TV.drawEvoMarkerPath = function (path, shape, cx, cy, r) {
        if (shape === "diamond") {
            const d = r * 1.18;
            path.moveTo(cx, cy - d);
            path.lineTo(cx + d, cy);
            path.lineTo(cx, cy + d);
            path.lineTo(cx - d, cy);
            path.closePath();
            return;
        }
        if (shape === "star") {
            const outer = r * 1.32;
            const inner = r * 0.56;
            for (let k = 0; k < 10; k++) {
                const rad = k % 2 === 0 ? outer : inner;
                const angle = -Math.PI / 2 + (Math.PI / 5) * k;
                const px = cx + rad * Math.cos(angle);
                const py = cy + rad * Math.sin(angle);
                if (k === 0) path.moveTo(px, py); else path.lineTo(px, py);
            }
            path.closePath();
            return;
        }
        if (shape === "triangle") {
            const h = r * 1.15;
            const w = r * 1.1;
            path.moveTo(cx, cy - h);
            path.lineTo(cx + w, cy + h * 0.8);
            path.lineTo(cx - w, cy + h * 0.8);
            path.closePath();
            return;
        }
        if (shape === "square") {
            const d = r * 0.9;
            path.moveTo(cx - d, cy - d);
            path.lineTo(cx + d, cy - d);
            path.lineTo(cx + d, cy + d);
            path.lineTo(cx - d, cy + d);
            path.closePath();
            return;
        }
        path.moveTo(cx + r, cy);
        path.arc(cx, cy, r, 0, 2 * Math.PI);
    };

    // Rounded rectangle using only moveTo/lineTo/arc/closePath so SvgPath writes valid SVG paths.
    function addPillPath(path, x, y, w, h, radius) {
        const r = Math.min(radius, w / 2, h / 2);
        path.moveTo(x + r, y);
        path.lineTo(x + w - r, y);
        path.arc(x + w - r, y + r, r, -Math.PI / 2, 0);
        path.lineTo(x + w, y + h - r);
        path.arc(x + w - r, y + h - r, r, 0, Math.PI / 2);
        path.lineTo(x + r, y + h);
        path.arc(x + r, y + h - r, r, Math.PI / 2, Math.PI);
        path.lineTo(x, y + r);
        path.arc(x + r, y + r, r, Math.PI, Math.PI * 1.5);
        path.closePath();
    }

    // ---- Evolutionary branch colour table builders (compatible with TV.paintTree) ----------------------------------

    function burstRgb(frac) {
        const clamped = Math.min(1, Math.max(0, frac));
        const pos = clamped * (BURST_STOPS.length - 1);
        const idx = Math.min(BURST_STOPS.length - 2, Math.floor(pos));
        const f = pos - idx;
        const a = BURST_STOPS[idx];
        const b = BURST_STOPS[idx + 1];
        return [
            Math.round(a[0] + (b[0] - a[0]) * f),
            Math.round(a[1] + (b[1] - a[1]) * f),
            Math.round(a[2] + (b[2] - a[2]) * f),
        ];
    }

    function rgbCss(rgb) {
        return "rgb(" + rgb[0] + ", " + rgb[1] + ", " + rgb[2] + ")";
    }

    function finalizeEvoColors(model, nodeClass, leafClass, rep, css, legend, sourceTag) {
        const NO = TV.NO_CLASS;
        const n = model.nodeCount;
        const leafCount = model.leafCount;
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
            source: sourceTag,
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

    function buildBurstColors(model, counts, maxCount) {
        if (!model || !counts || counts.length !== model.nodeCount || !(maxCount > 0)) return null;
        const NO = TV.NO_CLASS;
        const n = model.nodeCount;
        const rep = [[120, 120, 128]];
        const css = [rgbCss(rep[0])];
        const stops = [];
        for (let step = 0; step < BURST_STEPS; step++) {
            const rgb = burstRgb(step / (BURST_STEPS - 1));
            rep.push(rgb);
            css.push(rgbCss(rgb));
            stops.push(rgbCss(rgb));
        }
        const nodeClass = new Uint16Array(n).fill(NO);
        const leafClass = new Uint16Array(model.leafCount).fill(NO);
        const span = Math.max(1, maxCount - 1);
        for (let i = 0; i < n; i++) {
            if (i === model.root) continue;
            const c = counts[i];
            if (!(c > 0)) continue;
            const frac = maxCount > 1 ? Math.min(1, Math.max(0, (c - 1) / span)) : 1;
            const step = Math.min(BURST_STEPS - 1, Math.max(0, Math.round(frac * (BURST_STEPS - 1))));
            nodeClass[i] = 1 + step;
            if (model.childCount[i] === 0) leafClass[model.leafOrdinal[i]] = 1 + step;
        }
        const legend = {
            kind: "gradient",
            title: t("Substitutions per branch"),
            min: 1,
            max: maxCount,
            stops,
        };
        return finalizeEvoColors(model, nodeClass, leafClass, rep, css, legend, "evo:burst");
    }

    function buildSiteColors(model, siteData) {
        if (!model || !siteData || typeof siteData.node_states !== "string" || siteData.node_states.length !== model.nodeCount) return null;
        const NO = TV.NO_CLASS;
        const n = model.nodeCount;
        const rep = [[120, 120, 128]];
        const css = [rgbCss(rep[0])];
        const charToCls = new Map();
        const legendEntries = Array.isArray(siteData.legend) ? siteData.legend : [];
        const paletteMap = siteData.state_palette || {};
        const rowLeaves = [];
        const rowsMeta = [];

        for (const entry of legendEntries) {
            const ch = String(entry.state || "");
            if (!ch || charToCls.has(ch)) continue;
            const colCss = entry.color || paletteMap[ch] || "#64748b";
            const rgb = TV.rgbOf ? TV.rgbOf(colCss) : [100, 116, 139];
            const cls = rep.length;
            rep.push(rgb);
            css.push(rgbCss(rgb));
            charToCls.set(ch, cls);
            rowLeaves.push([]);
            rowsMeta.push({
                label: entry.label || ch,
                css: css[cls],
                count: Number.isFinite(entry.leaf_count) ? entry.leaf_count : 0,
            });
        }

        const states = siteData.node_states;
        const nodeClass = new Uint16Array(n).fill(NO);
        const leafClass = new Uint16Array(model.leafCount).fill(NO);
        for (let i = 0; i < n; i++) {
            const ch = states[i];
            let cls = charToCls.get(ch);
            if (cls === undefined && paletteMap[ch]) {
                const rgb = TV.rgbOf ? TV.rgbOf(paletteMap[ch]) : [100, 116, 139];
                cls = rep.length;
                rep.push(rgb);
                css.push(rgbCss(rgb));
                charToCls.set(ch, cls);
                rowLeaves.push([]);
                rowsMeta.push({ label: ch, css: css[cls], count: 0 });
            }
            if (cls !== undefined) {
                nodeClass[i] = cls;
                if (model.childCount[i] === 0) {
                    const k = model.leafOrdinal[i];
                    leafClass[k] = cls;
                    const slot = cls - 1;
                    if (slot >= 0 && slot < rowLeaves.length) rowLeaves[slot].push(k);
                }
            }
        }
        const rows = rowsMeta.map((m, idx) => ({
            label: m.label,
            css: m.css,
            count: rowLeaves[idx].length || m.count,
            leaves: Int32Array.from(rowLeaves[idx]),
        })).filter((r) => r.count > 0);
        const legend = {
            kind: "categories",
            title: t("Site {site}", { site: String(siteData.label || siteData.col) }),
            rows,
        };
        return finalizeEvoColors(model, nodeClass, leafClass, rep, css, legend, "evo:site");
    }

    function buildIndexedColors(model, b64, legendEntries, legendTitle, sourceTag) {
        if (!model || typeof b64 !== "string" || !Array.isArray(legendEntries) || !legendEntries.length) return null;
        let idxArr;
        try {
            idxArr = TV.typedArray(b64, Int8Array, model.nodeCount, "node_state_idx");
        } catch (err) {
            return null;
        }
        const NO = TV.NO_CLASS;
        const n = model.nodeCount;
        const rep = [[120, 120, 128]];
        const css = [rgbCss(rep[0])];
        const idxToCls = new Map();
        const rowLeaves = [];
        const rowsMeta = [];

        for (let k = 0; k < legendEntries.length; k++) {
            const entry = legendEntries[k];
            const idxVal = Number.isInteger(entry.idx) ? entry.idx : k;
            if (idxToCls.has(idxVal)) continue;
            const colCss = entry.color || "#64748b";
            const rgb = TV.rgbOf ? TV.rgbOf(colCss) : [100, 116, 139];
            const cls = rep.length;
            rep.push(rgb);
            css.push(rgbCss(rgb));
            idxToCls.set(idxVal, cls);
            rowLeaves.push([]);
            rowsMeta.push({
                label: entry.label || entry.state || String(idxVal),
                css: css[cls],
                count: Number.isFinite(entry.leaf_count) ? entry.leaf_count : 0,
            });
        }

        const nodeClass = new Uint16Array(n).fill(NO);
        const leafClass = new Uint16Array(model.leafCount).fill(NO);
        for (let i = 0; i < n; i++) {
            const raw = idxArr[i];
            if (raw < 0) continue;
            const cls = idxToCls.get(raw);
            if (cls !== undefined) {
                nodeClass[i] = cls;
                if (model.childCount[i] === 0) {
                    const leaf = model.leafOrdinal[i];
                    leafClass[leaf] = cls;
                    const slot = cls - 1;
                    if (slot >= 0 && slot < rowLeaves.length) rowLeaves[slot].push(leaf);
                }
            }
        }
        const rows = rowsMeta.map((m, slot) => ({
            label: m.label,
            css: m.css,
            count: rowLeaves[slot].length || m.count,
            leaves: Int32Array.from(rowLeaves[slot]),
        })).filter((r) => r.count > 0);
        const legend = { kind: "categories", title: legendTitle, rows };
        return finalizeEvoColors(model, nodeClass, leafClass, rep, css, legend, sourceTag);
    }

    // ---- Visual state synchronisation (branch ink + overlays + toolbar badge + legend) -----------------------------

    // Show the root indicator on uploaded trees whenever the user explicitly rooted the tree (stays visible
    // even when the drawer closes and in PNG/SVG exports), or while the Evolution drawer is open on a rooted tree.
    function shouldShowRootIndicator(model) {
        const m = model || state.model;
        if (!m || m.source !== "uploaded") return false;
        if (Boolean(m.userRoot || evo.userRoot)) return true;
        return Boolean(evo.open && (evo.isRooted || m.isRooted || m.rooted === true));
    }

    function hasActiveOverlayVisual(model) {
        const m = model || state.model;
        if (!m || m.source !== "uploaded") return false;
        if (shouldShowRootIndicator(m)) return true;
        if (state.evoColors) return true;
        if (evo.selectedPair) return true;
        if (evo.siteData || evo.traitData) return true;
        if (evo.summary && evo.showCallouts) return true;
        return false;
    }

    function syncEvoButtonBadge() {
        const btn = $("evo-btn");
        if (!btn) return;
        const active = Boolean(
            state.evoColors
            || evo.selectedPair
            || evo.siteData
            || evo.traitData
            || evo.activeJobId
        );
        btn.classList.toggle("has-active", active);
        btn.setAttribute("aria-expanded", String(evo.open));
    }

    function rebuildVisualState() {
        const model = state.model;
        if (!model || model.source !== "uploaded") {
            state.evoColors = null;
            syncEvoButtonBadge();
            return;
        }
        let nextColors = null;
        if (evo.colorMode === "site" && evo.siteData) {
            nextColors = buildSiteColors(model, evo.siteData);
        } else if (evo.colorMode === "trait" && evo.traitData) {
            nextColors = buildIndexedColors(
                model,
                evo.traitData.node_state_idx_b64,
                evo.traitData.legend,
                evo.traitData.trait_label || t("Trait"),
                "evo:trait",
            );
        } else if (evo.colorMode === "pair" && evo.selectedPair && evo.selectedPair.detail && evo.paintPair) {
            const d = evo.selectedPair.detail;
            const pairTitle = t("Pair {a} and {b}", { a: String(d.label_i || d.col_i), b: String(d.label_j || d.col_j) });
            nextColors = buildIndexedColors(model, d.node_state_idx_b64, d.legend, pairTitle, "evo:pair");
        } else if (evo.colorBurst && evo.branchCounts && evo.summary) {
            nextColors = buildBurstColors(model, evo.branchCounts, evo.summary.max_branch_count);
        }
        state.evoColors = nextColors;
        syncEvoButtonBadge();
        if (TV.showLegend) TV.showLegend();
        if (TV.minimapChanged) TV.minimapChanged();
        TV.requestDraw();
    }

    // ---- Overlay legend specs for tree_legend.js and tree_image.js -------------------------------------------------

    function buildPairMarkerLegend(palette) {
        if (!evo.selectedPair) return null;
        const row = evo.selectedPair.row;
        const accent = (palette && palette.accent) || (state.palette && state.palette.accent) || "#5b5bd6";
        const li = String(row.label_i !== undefined ? row.label_i : row.col_i);
        const lj = String(row.label_j !== undefined ? row.label_j : row.col_j);
        if (evo.selectedPair.mode === "ordered") {
            return {
                title: t("Co-evolution ({a} -> {b})", { a: li, b: lj }),
                markers: [
                    {
                        shape: "triangle",
                        color: accent,
                        label: t("Stem site {site}", { site: li }),
                        count: Array.isArray(row.stem_nodes) ? row.stem_nodes.length : row.ordered_stems,
                    },
                    {
                        shape: "circle",
                        color: COLOR_SITE_J,
                        label: t("Descendant site {site}", { site: lj }),
                        count: Array.isArray(row.follow_nodes) ? row.follow_nodes.length : undefined,
                    },
                ],
            };
        }
        return {
            title: t("Co-evolution ({a}, {b})", { a: li, b: lj }),
            markers: [
                {
                    shape: "star",
                    color: accent,
                    label: t("Both {a} and {b}", { a: li, b: lj }),
                    count: Array.isArray(row.both_nodes) ? row.both_nodes.length : row.shared_branches,
                },
                {
                    shape: "circle",
                    color: COLOR_SITE_I,
                    label: t("Site {site} only", { site: li }),
                    count: Array.isArray(row.i_only_nodes) ? row.i_only_nodes.length : row.i_only_count,
                },
                {
                    shape: "diamond",
                    color: COLOR_SITE_J,
                    label: t("Site {site} only", { site: lj }),
                    count: Array.isArray(row.j_only_nodes) ? row.j_only_nodes.length : row.j_only_count,
                },
            ],
        };
    }

    // ---- Canvas & SVG Overlay Renderer (TV.drawEvolutionOverlay) ---------------------------------------------------

    const overlayScratch = new Float64Array(8);

    function nodeBranchCoords(scene, node) {
        const { model, layout, view, collapsed } = scene;
        if (!(node >= 0 && node < model.nodeCount) || node === model.root) return null;
        if (layout.live && !layout.live[node]) return null;
        if (collapsed) {
            for (let p = model.parent[node]; p >= 0; p = model.parent[p]) {
                if (TV.foldedNow && TV.foldedNow(layout, collapsed, p)) return null;
            }
        }
        layout.stem(node, overlayScratch);
        const x0 = view.ox + overlayScratch[0] * view.sx;
        const y0 = view.oy + overlayScratch[1] * view.sy;
        const x1 = view.ox + overlayScratch[2] * view.sx;
        const y1 = view.oy + overlayScratch[3] * view.sy;
        return {
            x0, y0, x1, y1,
            mx: (x0 + x1) * 0.5,
            my: (y0 + y1) * 0.5,
            len: Math.hypot(x1 - x0, y1 - y0),
        };
    }

    // Spatial collision grid so pill badges never overlap each other.
    function makePillPlacer(width, height) {
        const grid = new Map();
        const CELL_W = 72;
        const CELL_H = 22;
        return {
            tryPlace(left, top, right, bottom) {
                if (right < 0 || left > width || bottom < 0 || top > height) return false;
                const cx0 = Math.floor(left / CELL_W);
                const cx1 = Math.floor(right / CELL_W);
                const cy0 = Math.floor(top / CELL_H);
                const cy1 = Math.floor(bottom / CELL_H);
                for (let cx = cx0; cx <= cx1; cx++) {
                    for (let cy = cy0; cy <= cy1; cy++) {
                        const bucket = grid.get((cx + 16384) * 1048576 + (cy + 16384));
                        if (!bucket) continue;
                        for (let i = 0; i < bucket.length; i++) {
                            const b = bucket[i];
                            if (left < b[2] && right > b[0] && top < b[3] && bottom > b[1]) return false;
                        }
                    }
                }
                const box = [left, top, right, bottom];
                for (let cx = cx0; cx <= cx1; cx++) {
                    for (let cy = cy0; cy <= cy1; cy++) {
                        const key = (cx + 16384) * 1048576 + (cy + 16384);
                        let bucket = grid.get(key);
                        if (!bucket) grid.set(key, bucket = []);
                        bucket.push(box);
                    }
                }
                return true;
            },
        };
    }

    function drawPillBadge(ctx, palette, placer, width, height, mx, my, text, borderColor, offsetY) {
        const clean = truncateText(text, 26);
        const padX = 5.5;
        const pillH = 16;
        const tw = ctx.measureText(clean).width;
        const pillW = tw + padX * 2;
        const maxRight = Math.max(pillW + 4, width - (TV.RULER_WIDTH || 14) - 4);
        const px = Math.min(Math.max(4, mx - pillW / 2), Math.max(4, maxRight - pillW));
        let py = my - offsetY - pillH;
        let below = false;
        if (py < 4 && my + offsetY + pillH <= height - 4) {
            py = my + offsetY;
            below = true;
        }
        if (!placer.tryPlace(px - 2, py - 2, px + pillW + 2, py + pillH + 2)) return false;

        // Subtle leader line connecting pill to branch midpoint.
        const tick = TV.newPath(ctx);
        const anchorX = Math.min(Math.max(px + 4, mx), px + pillW - 4);
        tick.moveTo(anchorX, below ? py : py + pillH);
        tick.lineTo(mx, below ? my + 2 : my - 2);
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 1;
        ctx.globalAlpha = 0.7;
        ctx.stroke(tick);

        const pill = TV.newPath(ctx);
        addPillPath(pill, px, py, pillW, pillH, 4);
        ctx.globalAlpha = 0.94;
        ctx.fillStyle = palette.background;
        ctx.fill(pill);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 1;
        ctx.stroke(pill);

        ctx.fillStyle = palette.label;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(clean, px + pillW / 2, py + pillH / 2);
        return true;
    }

    function drawMarkerBatch(ctx, palette, scene, width, height, nodes, shape, color, radius, highlightStem) {
        if (!Array.isArray(nodes) || !nodes.length) return 0;
        const path = TV.newPath(ctx);
        const stems = highlightStem ? TV.newPath(ctx) : null;
        let drawn = 0;
        for (let idx = 0; idx < nodes.length; idx++) {
            const c = nodeBranchCoords(scene, nodes[idx]);
            if (!c) continue;
            if (c.mx < -16 || c.mx > width + 16 || c.my < -16 || c.my > height + 16) continue;
            if (stems && c.len > 0.5) {
                stems.moveTo(c.x0, c.y0);
                stems.lineTo(c.x1, c.y1);
            }
            TV.drawEvoMarkerPath(path, shape, c.mx, c.my, radius);
            drawn++;
        }
        if (!drawn) return 0;
        ctx.save();
        if (stems) {
            ctx.strokeStyle = color;
            ctx.lineWidth = 2.6;
            ctx.globalAlpha = 0.85;
            ctx.stroke(stems);
            ctx.globalAlpha = 1;
        }
        ctx.fillStyle = color;
        ctx.strokeStyle = palette.background;
        ctx.lineWidth = 1.6;
        ctx.fill(path);
        ctx.stroke(path);
        ctx.restore();
        return drawn;
    }

    function formatTopMutationCallout(muts) {
        if (!muts) return "";
        const list = Array.isArray(muts) ? muts : [String(muts)];
        const clean = list.filter(Boolean);
        if (!clean.length) return "";
        if (clean.length <= 2) return clean.join(", ");
        return clean.slice(0, 2).join(", ") + " +" + (clean.length - 2);
    }

    // Crisp SvgContext-compatible root marker & "Root" badge across rectangular, circular, and unrooted layouts.
    function drawRootIndicator(ctx, scene, width, height, placer) {
        const { model, layout, view, palette } = scene;
        if (!layout || !view || !shouldShowRootIndicator(model)) return 0;
        const r = model.root;
        if (!(r >= 0 && r < model.nodeCount)) return 0;
        if (layout.live && !layout.live[r]) return 0;

        let rx = view.ox + layout.x[r] * view.sx;
        let ry = view.oy + layout.y[r] * view.sy;
        if (!Number.isFinite(rx) || !Number.isFinite(ry)) return 0;
        if (rx < -24 || rx > width + 24 || ry < -24 || ry > height + 24) return 0;

        const accent = palette.accent;
        const kind = layout.kind;
        ctx.save();

        if (kind === "rectangular") {
            const snap = TV.snapFor ? TV.snapFor(layout) : null;
            if (snap) {
                rx = snap(rx);
                ry = snap(ry);
            }
            const stub = TV.newPath(ctx);
            stub.moveTo(rx - 12, ry);
            stub.lineTo(rx, ry);
            ctx.strokeStyle = accent;
            ctx.lineWidth = 2;
            ctx.lineCap = "butt";
            ctx.stroke(stub);

            if (!scene.moving) {
                ctx.font = "600 10px " + palette.font;
                drawPillBadge(ctx, palette, placer, width, height, rx, ry, t("Root"), accent, 10);
            }

            const marker = TV.newPath(ctx);
            TV.drawEvoMarkerPath(marker, "diamond", rx, ry, 4.4);
            ctx.fillStyle = accent;
            ctx.strokeStyle = palette.background;
            ctx.lineWidth = 1.6;
            ctx.fill(marker);
            ctx.stroke(marker);
        } else {
            if (kind === "unrooted") {
                const liveChildren = [];
                for (let k = model.childStart[r]; k < model.childStart[r + 1]; k++) {
                    const ch = model.childList[k];
                    if (!layout.live || layout.live[ch]) liveChildren.push(ch);
                }
                if (liveChildren.length === 2) {
                    const c0 = liveChildren[0];
                    const c1 = liveChildren[1];
                    let dx = (layout.x[c1] - layout.x[c0]) * view.sx;
                    let dy = (layout.y[c1] - layout.y[c0]) * view.sy;
                    let len = Math.hypot(dx, dy);
                    if (!(len > 1e-3) && layout.low && layout.high) {
                        const a = (layout.low[c0] + layout.high[c0]) * 0.5;
                        dx = Math.cos(a);
                        dy = Math.sin(a);
                        len = 1;
                    }
                    if (len > 1e-3) {
                        const nx = -dy / len;
                        const ny = dx / len;
                        const tick = TV.newPath(ctx);
                        tick.moveTo(rx - nx * 7, ry - ny * 7);
                        tick.lineTo(rx + nx * 7, ry + ny * 7);
                        ctx.strokeStyle = accent;
                        ctx.lineWidth = 2;
                        ctx.lineCap = "round";
                        ctx.stroke(tick);
                    }
                }
            }

            const ring = TV.newPath(ctx);
            ring.moveTo(rx + 8, ry);
            ring.arc(rx, ry, 8, 0, 2 * Math.PI);
            ctx.strokeStyle = accent;
            ctx.lineWidth = 1.5;
            ctx.globalAlpha = 0.45;
            ctx.stroke(ring);
            ctx.globalAlpha = 1;

            if (!scene.moving) {
                ctx.font = "600 10px " + palette.font;
                drawPillBadge(ctx, palette, placer, width, height, rx, ry, t("Root"), accent, 12);
            }

            const marker = TV.newPath(ctx);
            TV.drawEvoMarkerPath(marker, "circle", rx, ry, 4.6);
            ctx.fillStyle = accent;
            ctx.strokeStyle = palette.background;
            ctx.lineWidth = 1.8;
            ctx.fill(marker);
            ctx.stroke(marker);
        }

        ctx.restore();
        return 1;
    }

    TV.drawEvolutionOverlay = function (ctx, scene, width, height, fullTree, figure) {
        const model = scene.model;
        if (!model || model.source !== "uploaded") return 0;
        if (!hasActiveOverlayVisual(model)) return 0;

        const palette = scene.palette;
        const accent = palette.accent;
        const placer = makePillPlacer(width, height);
        let drawn = 0;

        // 0. Root indicator is always drawn first so mutation/transition pills never overlap it.
        drawn += drawRootIndicator(ctx, scene, width, height, placer);

        // 1. Co-evolution geometric branch markers (●, ◆, ★ or ▲, ●)
        if (evo.selectedPair) {
            const row = evo.selectedPair.row;
            const detail = evo.selectedPair.detail;
            if (evo.selectedPair.mode === "ordered") {
                drawn += drawMarkerBatch(ctx, palette, scene, width, height, row.follow_nodes, "circle", COLOR_SITE_J, 4.5, false);
                drawn += drawMarkerBatch(ctx, palette, scene, width, height, row.stem_nodes, "triangle", accent, 6.2, true);
            } else {
                const iOnly = (detail && detail.i_only_nodes) || row.i_only_nodes || [];
                const jOnly = (detail && detail.j_only_nodes) || row.j_only_nodes || [];
                const both = (detail && detail.both_nodes) || row.both_nodes || [];
                drawn += drawMarkerBatch(ctx, palette, scene, width, height, iOnly, "circle", COLOR_SITE_I, 4.4, false);
                drawn += drawMarkerBatch(ctx, palette, scene, width, height, jOnly, "diamond", COLOR_SITE_J, 4.6, false);
                drawn += drawMarkerBatch(ctx, palette, scene, width, height, both, "star", accent, 6.4, true);
            }
            // Optional concise transition pills on co-evolving both/stem branches when idle.
            if (!scene.moving && detail && Array.isArray(detail.transitions) && detail.transitions.length) {
                ctx.save();
                ctx.font = "600 10px " + palette.font;
                let filteredTr;
                if (evo.selectedPair.mode === "ordered") {
                    const ordNodes = new Set([...(row.stem_nodes || []), ...(row.follow_nodes || [])]);
                    filteredTr = detail.transitions.filter((tr) => ordNodes.has(tr.node));
                } else {
                    filteredTr = detail.transitions.filter((tr) => tr.kind === "both");
                }
                const sorted = filteredTr
                    .slice()
                    .sort((a, b) => (b.leaf_count || 0) - (a.leaf_count || 0));
                let placed = 0;
                const limit = fullTree ? 30 : 12;
                for (let k = 0; k < sorted.length && placed < limit; k++) {
                    const tr = sorted[k];
                    const c = nodeBranchCoords(scene, tr.node);
                    if (!c) continue;
                    const text = tr.notation || ((tr.from_pair || "") + "→" + (tr.to_pair || ""));
                    if (text && drawPillBadge(ctx, palette, placer, width, height, c.mx, c.my, text, accent, 10)) placed++;
                }
                ctx.restore();
            }
            return drawn;
        }

        // 2. Single Alignment Site transitions (marker dots + K→E pills)
        if (evo.siteData && Array.isArray(evo.siteData.transitions) && evo.siteData.transitions.length) {
            const trs = evo.siteData.transitions;
            const pal = evo.siteData.state_palette || {};
            const dotNodes = trs.map((tr) => tr.node);
            drawn += drawMarkerBatch(ctx, palette, scene, width, height, dotNodes, "diamond", accent, 4.3, false);
            if (!scene.moving) {
                ctx.save();
                ctx.font = "600 10px " + palette.font;
                const sorted = trs.slice().sort((a, b) => (b.leaf_count || 0) - (a.leaf_count || 0));
                let placed = 0;
                const limit = fullTree ? 60 : 24;
                for (let k = 0; k < sorted.length && placed < limit; k++) {
                    const tr = sorted[k];
                    const c = nodeBranchCoords(scene, tr.node);
                    if (!c) continue;
                    const text = tr.notation || ((tr.from_aa || "?") + "→" + (tr.to_aa || "?"));
                    const border = pal[tr.to_aa] || accent;
                    if (drawPillBadge(ctx, palette, placer, width, height, c.mx, c.my, text, border, 8)) placed++;
                }
                ctx.restore();
            }
            return drawn;
        }

        // 3. Meta Data / Cluster Trait switch branches
        if (evo.traitData && Array.isArray(evo.traitData.transitions) && evo.traitData.transitions.length) {
            const trs = evo.traitData.transitions;
            const dotNodes = trs.map((tr) => tr.node);
            drawn += drawMarkerBatch(ctx, palette, scene, width, height, dotNodes, "diamond", accent, 4.8, true);
            if (!scene.moving) {
                ctx.save();
                ctx.font = "600 10px " + palette.font;
                const sorted = trs.slice().sort((a, b) => (b.leaf_count || 0) - (a.leaf_count || 0));
                let placed = 0;
                const limit = fullTree ? 40 : 20;
                for (let k = 0; k < sorted.length && placed < limit; k++) {
                    const tr = sorted[k];
                    const c = nodeBranchCoords(scene, tr.node);
                    if (!c) continue;
                    const fromTxt = truncateText(tr.from_label || "?", 10);
                    const toTxt = truncateText(tr.to_label || "?", 10);
                    if (drawPillBadge(ctx, palette, placer, width, height, c.mx, c.my, fromTxt + "→" + toTxt, accent, 8)) placed++;
                }
                ctx.restore();
            }
            return drawn;
        }

        // 4. Branches tab top-8 divergent branch callouts + pinned branch callout (zero clutter)
        if (evo.summary && evo.showCallouts && !scene.moving) {
            const candidates = [];
            const seenNodes = new Set();
            // Pinned branch gets top priority if it has loaded mutations
            const activePin = figure ? -1 : scene.pinned;
            if (activePin >= 0 && evo.currentBranch && evo.currentBranch.node === activePin && Array.isArray(evo.currentBranch.mutations) && evo.currentBranch.mutations.length) {
                const mutList = evo.definingOnly
                    ? evo.currentBranch.mutations.filter((m) => m.clade_defining)
                    : evo.currentBranch.mutations;
                const text = formatTopMutationCallout(mutList.map((m) => m.notation));
                if (text) {
                    candidates.push({ node: activePin, text, pinned: true });
                    seenNodes.add(activePin);
                }
            }
            const topList = Array.isArray(evo.summary.top_branches) ? evo.summary.top_branches.slice(0, 8) : [];
            for (let k = 0; k < topList.length; k++) {
                const tb = topList[k];
                if (seenNodes.has(tb.node)) continue;
                const text = formatTopMutationCallout(tb.top_mutations);
                if (!text) continue;
                candidates.push({ node: tb.node, text, pinned: false });
                seenNodes.add(tb.node);
            }
            if (candidates.length) {
                ctx.save();
                ctx.font = "600 10.5px " + palette.font;
                for (let k = 0; k < candidates.length; k++) {
                    const item = candidates[k];
                    const c = nodeBranchCoords(scene, item.node);
                    if (!c) continue;
                    const border = item.pinned ? accent : palette.branch;
                    if (drawPillBadge(ctx, palette, placer, width, height, c.mx, c.my, item.text, border, 7)) drawn++;
                }
                ctx.restore();
            }
        }
        return drawn;
    };

    // ---- Navigation helper (pin + smoothly focus a branch on the tree) ---------------------------------------------

    function focusBranchNode(node) {
        const model = state.model;
        if (!model || !(node >= 0 && node < model.nodeCount)) return;
        if (TV.expandToShow) TV.expandToShow(node);
        state.pinned = node;
        if (TV.zoomToNode) TV.zoomToNode(node);
        if (TV.onPinNode) TV.onPinNode(node);
        TV.requestDraw();
    }

    // ---- API calls -------------------------------------------------------------------------------------------------

    async function fetchJson(url, options) {
        const response = await fetch(url, Object.assign({ cache: "no-store" }, options || {}));
        let data = null;
        try { data = await response.json(); } catch (err) { data = null; }
        return { ok: response.ok, status: response.status, data };
    }

    async function refreshEvoState() {
        const model = state.model;
        if (!model || model.source !== "uploaded") return;
        const seq = ++evo.stateSeq;
        const expectedTreeId = evo.treeId;
        try {
            const res = await fetchJson("/api/tree/evo/state");
            if (seq !== evo.stateSeq || evo.treeId !== expectedTreeId) return;
            if (!res.ok || !res.data) {
                renderRunStrip();
                renderActiveTab();
                return;
            }
            const info = res.data;
            evo.stateInfo = info;
            const prevRooted = evo.isRooted;
            const prevHasUserRoot = Boolean(evo.userRoot);
            if (info.user_root !== undefined) evo.userRoot = info.user_root || null;
            if (typeof info.is_rooted === "boolean") evo.isRooted = info.is_rooted;
            if (evo.isRooted !== prevRooted || Boolean(evo.userRoot) !== prevHasUserRoot) {
                TV.requestDraw();
            }
            if (typeof info.has_alignment === "boolean") evo.hasAlignment = info.has_alignment;
            if (Number.isInteger(info.n_aligned_leaves)) evo.alignedLeaves = info.n_aligned_leaves;
            if (info.last_method && !evo.summary) {
                evo.method = info.last_method;
                const sel = $("evo-method");
                if (sel) sel.value = evo.method;
            }
            populateSiteDatalist(info);
            populateTraitSelect(info);
            if (info.active_job && info.active_job.job_id) {
                evo.activeJobId = info.active_job.job_id;
                evo.jobProgress = normalizeProgress(info.active_job.progress);
                evo.jobMessage = info.active_job.message || "";
            } else {
                evo.activeJobId = null;
            }
            renderRootCard();
            renderRunStrip();
            if (info.last_run_id && info.last_run_id !== evo.runId) {
                await loadSummary(info.last_run_id);
            } else {
                renderActiveTab();
            }
        } catch (err) {
            if (seq !== evo.stateSeq) return;
            renderRunStrip();
            renderActiveTab();
        }
    }

    function normalizeProgress(value) {
        if (!Number.isFinite(value)) return 0;
        const pct = value > 1 ? value : value * 100;
        return Math.min(100, Math.max(0, Math.round(pct)));
    }

    async function applyRootAction(body) {
        if (evo.rootBusy || !state.model || state.model.source !== "uploaded") return;
        evo.rootBusy = true;
        renderRootCard();
        setMessage("", "");
        try {
            const res = await fetchJson("/api/tree/root", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });
            if (!res.ok || !res.data || res.data.status !== "ok") {
                const detail = (res.data && (res.data.message || res.data.reason || res.data.error)) || String(res.status);
                setMessage(t("Could not re-root the tree ({reason}).", { reason: detail }), "error");
                return;
            }
            evo.userRoot = res.data.user_root || null;
            clearAnalysisResults();
            if (TV.reloadUploadedTree) {
                await TV.reloadUploadedTree(res.data.tree_id);
            }
            const notice = body.mode === "midpoint"
                ? t("Rooted tree at midpoint.")
                : body.mode === "outgroup"
                    ? t("Rooted tree at the pinned outgroup.")
                    : t("Restored the original tree rooting.");
            TV.say(notice);
            setMessage(notice, "ok", 3500);
        } catch (err) {
            setMessage(t("Could not reach the Viewer to re-root the tree."), "error");
        } finally {
            evo.rootBusy = false;
            renderRootCard();
        }
    }

    async function startAnalysis() {
        if (evo.activeJobId || !state.model || state.model.source !== "uploaded") return;
        const methodSel = $("evo-method");
        const occInput = $("evo-min-occ");
        evo.method = methodSel ? methodSel.value : "parsimony";
        const occRaw = occInput ? Number(occInput.value) : 50;
        evo.minOcc = Number.isFinite(occRaw) ? Math.min(100, Math.max(0, Math.round(occRaw))) : 50;
        if (occInput) occInput.value = String(evo.minOcc);

        setMessage("", "");
        evo.activeJobId = "__pending__";
        evo.jobProgress = 5;
        evo.jobMessage = t("Starting reconstruction...");
        renderRunStrip();
        syncEvoButtonBadge();

        try {
            const res = await fetchJson("/api/tree/evo/run", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    method: evo.method,
                    min_occupancy: evo.minOcc / 100,
                    ignore_gaps: true,
                    min_transitions: 2,
                    max_pairs: 200,
                }),
            });
            if (!res.ok || !res.data) {
                evo.activeJobId = null;
                const detail = (res.data && (res.data.message || res.data.reason || res.data.error)) || String(res.status);
                setMessage(t("Analysis could not start ({reason}).", { reason: detail }), "error");
                renderRunStrip();
                syncEvoButtonBadge();
                return;
            }
            if (res.data.status === "done" && res.data.summary) {
                evo.activeJobId = null;
                applySummary(res.data.run_id || res.data.summary.run_id, res.data.summary);
                return;
            }
            if (res.data.status === "queued" && res.data.job_id) {
                const jid = String(res.data.job_id);
                if (evo.finishedJobIds.has(jid)) {
                    evo.activeJobId = null;
                    renderRunStrip();
                    syncEvoButtonBadge();
                    return;
                }
                evo.activeJobId = res.data.job_id;
                evo.jobProgress = Math.max(10, evo.jobProgress);
                if (!evo.jobMessage) evo.jobMessage = t("Running ancestral reconstruction...");
                renderRunStrip();
                syncEvoButtonBadge();
                return;
            }
            evo.activeJobId = null;
            if (res.data.run_id) {
                await loadSummary(res.data.run_id);
            } else {
                const detail = res.data.message || res.data.reason || res.data.error || "";
                setMessage(detail ? t("Analysis could not finish ({reason}).", { reason: detail }) : t("Analysis could not finish."), "error");
                renderRunStrip();
                syncEvoButtonBadge();
            }
        } catch (err) {
            evo.activeJobId = null;
            setMessage(t("Could not reach the Viewer to run analysis."), "error");
            renderRunStrip();
            syncEvoButtonBadge();
        }
    }

    async function cancelAnalysis() {
        const jobId = evo.activeJobId;
        if (!jobId || jobId === "__pending__") return;
        const cancelBtn = $("evo-cancel-btn");
        if (cancelBtn) cancelBtn.disabled = true;
        try {
            await fetchJson("/api/tree/evo/cancel", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ job_id: jobId }),
            });
            evo.jobMessage = t("Cancelling...");
            renderRunStrip();
        } catch (err) {
            setMessage(t("Could not send cancel request."), "error");
        } finally {
            if (cancelBtn) cancelBtn.disabled = false;
        }
    }

    async function loadSummary(runId) {
        if (!runId) return;
        const seq = ++evo.summarySeq;
        const expectedTreeId = evo.treeId;
        try {
            const res = await fetchJson("/api/tree/evo/summary?run_id=" + encodeURIComponent(runId));
            if (seq !== evo.summarySeq || evo.treeId !== expectedTreeId) return;
            if (!res.ok || !res.data) return;
            applySummary(runId, res.data);
        } catch (err) {
            // Keep existing UI cleanly.
        }
    }

    function applySummary(runId, summary) {
        evo.runId = runId || summary.run_id || null;
        evo.summary = summary;
        evo.branchCache.clear();
        evo.pairCache.clear();
        evo.currentBranch = null;
        evo.selectedPair = null;
        evo.paintPair = false;
        evo.siteData = null;
        if (evo.colorMode !== "trait") evo.colorMode = evo.colorBurst ? "burst" : "none";
        if (typeof summary.is_rooted === "boolean") evo.isRooted = summary.is_rooted;

        evo.branchCounts = null;
        if (summary.branch_counts_b64 && state.model) {
            try {
                evo.branchCounts = TV.typedArray(summary.branch_counts_b64, Uint16Array, state.model.nodeCount, "branch_counts");
            } catch (err) {
                evo.branchCounts = null;
            }
        }
        renderRootCard();
        renderRunStrip();
        renderActiveTab();
        rebuildVisualState();
        if (state.pinned >= 0 && state.model && state.pinned !== state.model.root) {
            loadBranchDetail(state.pinned);
        }
    }

    async function loadBranchDetail(node) {
        const model = state.model;
        if (!evo.runId || !model || !(node >= 0 && node < model.nodeCount) || node === model.root) {
            evo.currentBranch = null;
            evo.branchLoading = false;
            renderBranchesTab();
            return;
        }
        const key = evo.runId + ":" + node;
        if (evo.branchCache.has(key)) {
            evo.currentBranch = evo.branchCache.get(key);
            evo.branchLoading = false;
            renderBranchesTab();
            TV.requestDraw();
            return;
        }
        const seq = ++evo.branchSeq;
        evo.branchLoading = true;
        renderBranchesTab();
        try {
            const url = "/api/tree/evo/branch?run_id=" + encodeURIComponent(evo.runId) + "&node=" + encodeURIComponent(String(node));
            const res = await fetchJson(url);
            if (seq !== evo.branchSeq) return;
            evo.branchLoading = false;
            if (!res.ok || !res.data) {
                evo.currentBranch = null;
                renderBranchesTab();
                return;
            }
            evo.branchCache.set(key, res.data);
            evo.currentBranch = res.data;
            renderBranchesTab();
            TV.requestDraw();
        } catch (err) {
            if (seq !== evo.branchSeq) return;
            evo.branchLoading = false;
            evo.currentBranch = null;
            renderBranchesTab();
        }
    }

    async function loadPairDetail(row, mode, autoPaint) {
        if (!evo.runId || !row) return;
        const key = evo.runId + ":" + row.col_i + ":" + row.col_j;
        if (evo.pairCache.has(key)) {
            if (evo.selectedPair && evo.selectedPair.row.col_i === row.col_i && evo.selectedPair.row.col_j === row.col_j) {
                evo.selectedPair.detail = evo.pairCache.get(key);
                if (autoPaint) {
                    evo.paintPair = true;
                    evo.colorMode = "pair";
                }
                renderCoevTab();
                rebuildVisualState();
            }
            return;
        }
        const seq = ++evo.pairSeq;
        try {
            const url = "/api/tree/evo/pair?run_id=" + encodeURIComponent(evo.runId)
                + "&col_i=" + encodeURIComponent(String(row.col_i))
                + "&col_j=" + encodeURIComponent(String(row.col_j));
            const res = await fetchJson(url);
            if (seq !== evo.pairSeq) return;
            if (!res.ok || !res.data) return;
            evo.pairCache.set(key, res.data);
            if (evo.selectedPair && evo.selectedPair.row.col_i === row.col_i && evo.selectedPair.row.col_j === row.col_j) {
                evo.selectedPair.detail = res.data;
                if (autoPaint) {
                    evo.paintPair = true;
                    evo.colorMode = "pair";
                }
                renderCoevTab();
                rebuildVisualState();
            }
        } catch (err) {
            // Keep instant summary markers on the canvas even if pair detail failed.
        }
    }

    async function inspectSite(col) {
        if (!evo.runId || !Number.isInteger(col) || col < 0) return;
        const seq = ++evo.stSeq;
        setMessage("", "");
        try {
            const url = "/api/tree/evo/site?run_id=" + encodeURIComponent(evo.runId) + "&col=" + encodeURIComponent(String(col));
            const res = await fetchJson(url);
            if (seq !== evo.stSeq) return;
            if (!res.ok || !res.data) {
                setMessage((res.data && res.data.error) || t("Could not load alignment site {site}.", { site: String(col) }), "error");
                return;
            }
            evo.selectedPair = null;
            evo.paintPair = false;
            evo.traitData = null;
            evo.siteData = res.data;
            evo.colorMode = "site";
            const input = $("evo-site-input");
            if (input && res.data.label !== undefined) input.value = String(res.data.label);
            renderSiteTraitTab();
            rebuildVisualState();
        } catch (err) {
            if (seq !== evo.stSeq) return;
            setMessage(t("Could not reach the Viewer for site details."), "error");
        }
    }

    async function inspectTrait(traitId) {
        if (!traitId) return;
        const seq = ++evo.stSeq;
        setMessage("", "");
        try {
            let url = "/api/tree/evo/trait?trait_id=" + encodeURIComponent(traitId);
            if (evo.runId) url += "&run_id=" + encodeURIComponent(evo.runId);
            const res = await fetchJson(url);
            if (seq !== evo.stSeq) return;
            if (!res.ok || !res.data) {
                setMessage((res.data && res.data.error) || t("Could not reconstruct trait states."), "error");
                return;
            }
            evo.selectedPair = null;
            evo.paintPair = false;
            evo.siteData = null;
            evo.traitData = res.data;
            evo.selectedTraitId = traitId;
            evo.colorMode = "trait";
            renderSiteTraitTab();
            rebuildVisualState();
        } catch (err) {
            if (seq !== evo.stSeq) return;
            setMessage(t("Could not reach the Viewer for trait reconstruction."), "error");
        }
    }

    async function syncColorsToSsn(payload) {
        setMessage("", "");
        try {
            const response = await fetch("/api/action", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(Object.assign({ action: "tree_evo_color", top_n: 10 }, payload)),
            });
            if (!response.ok) {
                setMessage(t("Could not sync colours to the network."), "error");
                return;
            }
            const note = t("Sent colours to the SSN network.");
            setMessage(note, "ok", 3000);
            TV.say(note);
        } catch (err) {
            setMessage(t("Could not reach the Viewer to sync colours."), "error");
        }
    }

    async function exportCsv(kind, node) {
        if (!evo.runId) return;
        let url = "/api/tree/evo/export/csv?run_id=" + encodeURIComponent(evo.runId) + "&kind=" + encodeURIComponent(kind);
        if (kind === "branch" && Number.isInteger(node)) url += "&node=" + encodeURIComponent(String(node));
        try {
            const response = await fetch(url, { cache: "no-store" });
            if (!response.ok) {
                setMessage(t("Could not export CSV ({status}).", { status: String(response.status) }), "error");
                return;
            }
            const blob = await response.blob();
            const fallback = kind === "branch"
                ? "tree_branch_" + String(node) + "_mutations.csv"
                : "tree_coevolution_" + kind + ".csv";
            const disp = response.headers.get("Content-Disposition") || "";
            const match = /filename="?([^";]+)"?/i.exec(disp);
            const filename = match && match[1] ? match[1] : fallback;
            if (TV.downloadImage) {
                TV.downloadImage(blob, filename);
            } else {
                const a = document.createElement("a");
                a.href = URL.createObjectURL(blob);
                a.download = filename;
                document.body.appendChild(a);
                a.click();
                a.remove();
                setTimeout(() => URL.revokeObjectURL(a.href), 10000);
            }
            TV.say(t("Saved {file}.", { file: filename }));
        } catch (err) {
            setMessage(t("Could not export CSV."), "error");
        }
    }

    // ---- Rendering the Drawer UI -----------------------------------------------------------------------------------

    function renderRootCard() {
        const pill = $("evo-root-status");
        const savedTag = $("evo-root-saved");
        const midBtn = $("evo-root-midpoint");
        const pinBtn = $("evo-root-pinned");
        const resetBtn = $("evo-root-reset");
        const hint = $("evo-root-hint");
        if (!pill) return;

        const model = state.model;
        const uploaded = Boolean(model && model.source === "uploaded");
        const ur = evo.userRoot;

        if (ur && ur.mode === "midpoint") {
            pill.textContent = t("Midpoint root");
            pill.title = t("Midpoint root");
            pill.className = "evo-pill is-rooted";
        } else if (ur && ur.mode === "outgroup") {
            const rawLabel = ur.label || t("Outgroup");
            const text = t("Outgroup: {name}", { name: truncateText(rawLabel, 20) });
            pill.textContent = text;
            pill.title = ur.leaves_count
                ? t("Outgroup {name} ({count} leaves)", { name: rawLabel, count: Number(ur.leaves_count).toLocaleString() })
                : rawLabel;
            pill.className = "evo-pill is-rooted";
        } else if (evo.isRooted) {
            pill.textContent = t("Rooted (file)");
            pill.title = t("Rooted according to the tree file");
            pill.className = "evo-pill is-rooted";
        } else {
            pill.textContent = t("Unrooted / Original");
            pill.title = t("Unrooted tree; use Midpoint or Root at Pinned to orient branches");
            pill.className = "evo-pill is-unrooted";
        }

        if (savedTag) savedTag.hidden = !(ur && ur.saved_to_disk);

        const pinned = state.pinned;
        const canOutgroup = Boolean(uploaded && !evo.rootBusy && pinned >= 0 && pinned !== model.root);
        if (midBtn) midBtn.disabled = !uploaded || evo.rootBusy;
        if (pinBtn) {
            pinBtn.disabled = !canOutgroup;
            pinBtn.title = canOutgroup
                ? t("Root the tree using the pinned leaf or clade as outgroup")
                : t("Left-click a leaf or clade on the tree to select it as the outgroup");
        }
        if (resetBtn) resetBtn.disabled = !uploaded || evo.rootBusy || !ur;

        if (hint) {
            if (canOutgroup) {
                if (model.childCount[pinned] === 0) {
                    hint.textContent = t("Outgroup target: {name}", { name: truncateText(nodeDisplayName(pinned), 46) });
                } else {
                    const count = TV.leavesUnder ? TV.leavesUnder(model, pinned) : 0;
                    hint.textContent = t("Outgroup target: {name} ({count} leaves)", {
                        name: truncateText(nodeDisplayName(pinned), 32),
                        count: count.toLocaleString(),
                    });
                }
            } else {
                hint.textContent = t("Left-click a leaf or clade on the tree to root there.");
            }
        }
    }

    function renderRunStrip() {
        const runBtn = $("evo-run-btn");
        const cancelBtn = $("evo-cancel-btn");
        const methodSel = $("evo-method");
        const occInput = $("evo-min-occ");
        const meta = $("evo-run-meta");
        const progWrap = $("evo-progress-wrap");
        const progFill = $("evo-progress-fill");
        const progText = $("evo-progress-text");
        if (!runBtn) return;

        const running = Boolean(evo.activeJobId);
        const canRun = Boolean(state.model && state.model.source === "uploaded" && evo.hasAlignment);
        runBtn.hidden = running;
        runBtn.disabled = !canRun;
        if (cancelBtn) {
            cancelBtn.hidden = !running;
            cancelBtn.disabled = !running || evo.activeJobId === "__pending__";
        }
        if (methodSel) methodSel.disabled = running || !canRun;
        if (occInput) occInput.disabled = running || !canRun;

        if (progWrap) {
            progWrap.hidden = !running;
            if (running) {
                if (progFill) progFill.style.width = Math.max(4, evo.jobProgress) + "%";
                if (progText) progText.textContent = evo.jobMessage || t("Reconstructing ({percent}%)...", { percent: String(evo.jobProgress) });
            }
        }
        if (meta) {
            if (!evo.hasAlignment) {
                meta.textContent = t("No MSA loaded");
                meta.title = t("Load a multiple sequence alignment in the Viewer to run ancestral reconstruction.");
            } else if (evo.summary) {
                const s = evo.summary;
                const sec = Number.isFinite(s.elapsed_sec) ? s.elapsed_sec.toFixed(1) : "0.0";
                const text = t("{sites} sites · {subs} subs · {sec}s", {
                    sites: Number(s.n_sites || 0).toLocaleString(),
                    subs: Number(s.total_substitutions || 0).toLocaleString(),
                    sec,
                });
                meta.textContent = text;
                meta.title = text;
            } else if (evo.alignedLeaves > 0) {
                const text = t("{count} aligned leaves", { count: evo.alignedLeaves.toLocaleString() });
                meta.textContent = text;
                meta.title = text;
            } else {
                meta.textContent = "";
                meta.title = "";
            }
        }
    }

    function populateSiteDatalist(info) {
        const dl = $("evo-site-datalist");
        if (!dl) return;
        dl.replaceChildren();
        const labels = info && Array.isArray(info.col_labels) ? info.col_labels : [];
        // Cap datalist options neatly so huge MSAs stay responsive while direct typing works for every label.
        const step = labels.length > 1500 ? Math.ceil(labels.length / 1500) : 1;
        for (let i = 0; i < labels.length; i += step) {
            const opt = document.createElement("option");
            opt.value = String(labels[i]);
            dl.appendChild(opt);
        }
    }

    function populateTraitSelect(info) {
        const sel = $("evo-trait-select");
        if (!sel) return;
        const previous = evo.selectedTraitId || sel.value;
        sel.replaceChildren();
        const traits = info && Array.isArray(info.traits) ? info.traits : [];
        if (!traits.length) {
            const opt = document.createElement("option");
            opt.value = "";
            opt.textContent = t("No discrete traits available");
            sel.appendChild(opt);
            sel.disabled = true;
            return;
        }
        sel.disabled = false;
        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = t("Choose a trait or cluster...");
        sel.appendChild(placeholder);
        for (const tr of traits) {
            const opt = document.createElement("option");
            opt.value = String(tr.id);
            const catCount = Number.isInteger(tr.category_count)
                ? tr.category_count
                : (Array.isArray(tr.categories) ? tr.categories.length : 0);
            opt.textContent = catCount > 0
                ? t("{name} ({count})", { name: tr.label || tr.id, count: catCount.toLocaleString() })
                : String(tr.label || tr.id);
            sel.appendChild(opt);
        }
        if (previous && traits.some((tr) => String(tr.id) === previous)) {
            sel.value = previous;
        }
    }

    function resolveSiteColumn(rawText) {
        const query = String(rawText || "").trim();
        if (!query) return null;
        const info = evo.stateInfo;
        const labels = info && Array.isArray(info.col_labels) ? info.col_labels : [];
        const indices = info && Array.isArray(info.col_indices) ? info.col_indices : [];
        if (labels.length) {
            const exact = labels.indexOf(query);
            if (exact >= 0) return indices.length === labels.length ? indices[exact] : exact;
            const low = query.toLowerCase();
            const ci = labels.findIndex((lbl) => String(lbl).toLowerCase() === low);
            if (ci >= 0) return indices.length === labels.length ? indices[ci] : ci;
        }
        if (/^\d+$/.test(query)) {
            const num = Number(query);
            if (num >= 1) return num - 1;
        }
        return null;
    }

    function renderActiveTab() {
        const tabs = [
            ["branches", "evo-tab-branches", "evo-panel-branches"],
            ["coev", "evo-tab-coev", "evo-panel-coev"],
            ["site", "evo-tab-site", "evo-panel-site"],
        ];
        for (const [id, btnId, panelId] of tabs) {
            const active = evo.tab === id;
            const btn = $(btnId);
            const panel = $(panelId);
            if (btn) {
                btn.setAttribute("aria-pressed", String(active));
                btn.setAttribute("aria-selected", String(active));
            }
            if (panel) panel.hidden = !active;
        }
        if (evo.tab === "branches") renderBranchesTab();
        else if (evo.tab === "coev") renderCoevTab();
        else renderSiteTraitTab();
    }

    function renderBranchesTab() {
        const box = $("evo-branches-content");
        const controls = $("evo-branch-controls");
        const titleEl = $("evo-branch-title");
        const burstToggle = $("evo-burst-toggle");
        const calloutsToggle = $("evo-callouts-toggle");
        const defOnly = $("evo-defining-only");
        if (!box) return;

        if (burstToggle) {
            burstToggle.checked = evo.colorBurst;
            burstToggle.disabled = !evo.summary;
        }
        if (calloutsToggle) {
            calloutsToggle.checked = evo.showCallouts;
            calloutsToggle.disabled = !evo.summary;
        }
        if (defOnly) defOnly.checked = evo.definingOnly;

        box.replaceChildren();
        if (!evo.summary) {
            if (controls) controls.hidden = true;
            const msg = evo.hasAlignment
                ? t("Click Analyze above to reconstruct ancestral substitutions along every branch.")
                : t("Load an alignment (MSA) in the Viewer to run ancestral reconstruction. Tree rooting above works without an alignment.");
            box.appendChild(el("div", "evo-empty", msg));
            return;
        }

        const model = state.model;
        const pinned = state.pinned;
        const hasPinnedBranch = Boolean(model && pinned >= 0 && pinned !== model.root);
        if (hasPinnedBranch) {
            if (controls) controls.hidden = false;
            if (titleEl) {
                const name = nodeDisplayName(pinned);
                const leaves = TV.leavesUnder ? TV.leavesUnder(model, pinned) : 0;
                titleEl.textContent = model.childCount[pinned] === 0
                    ? name
                    : t("{name} ({count} leaves)", { name, count: leaves.toLocaleString() });
                titleEl.title = titleEl.textContent;
            }
            if (evo.branchLoading) {
                box.appendChild(el("div", "evo-empty", t("Loading branch mutations...")));
                return;
            }
            const detail = evo.currentBranch && evo.currentBranch.node === pinned ? evo.currentBranch : null;
            const allMuts = detail && Array.isArray(detail.mutations) ? detail.mutations : [];
            const muts = evo.definingOnly ? allMuts.filter((m) => m.clade_defining) : allMuts;
            if (!muts.length) {
                const emptyText = allMuts.length
                    ? t("No clade-defining mutations on this branch ({total} total).", { total: allMuts.length.toLocaleString() })
                    : t("No amino-acid substitutions reconstructed on this branch.");
                box.appendChild(el("div", "evo-empty", emptyText));
                return;
            }

            const wrap = el("div", "evo-table-wrap");
            const table = el("table", "evo-table");
            const thead = document.createElement("thead");
            const hrow = document.createElement("tr");
            addChildren(hrow, [
                el("th", "", t("Mutation")),
                el("th", "num", t("Support")),
                el("th", "num", t("Fixation")),
            ]);
            thead.appendChild(hrow);
            table.appendChild(thead);

            const tbody = document.createElement("tbody");
            for (let idx = 0; idx < muts.length; idx++) {
                const m = muts[idx];
                const tr = el("tr", "is-clickable");
                tr.title = t("Inspect alignment site {site}", { site: String(m.label || m.col) });

                const tdMut = document.createElement("td");
                const mutSpan = el("span", "evo-mut-cell");
                if (m.from_color) {
                    const d1 = el("span", "evo-aa-dot");
                    d1.style.backgroundColor = m.from_color;
                    mutSpan.appendChild(d1);
                }
                mutSpan.appendChild(el("span", "", m.notation || ((m.from_aa || "?") + String(m.label || m.col) + (m.to_aa || "?"))));
                if (m.to_color) {
                    const d2 = el("span", "evo-aa-dot");
                    d2.style.backgroundColor = m.to_color;
                    mutSpan.appendChild(d2);
                }
                if (m.clade_defining) mutSpan.appendChild(el("span", "evo-badge is-defining", t("Def")));
                tdMut.appendChild(mutSpan);

                const tdSup = el("td", "num");
                if (m.ambiguous) {
                    tdSup.appendChild(el("span", "evo-badge is-conv", t("Ambig")));
                } else {
                    const high = Number.isFinite(m.support) && (m.support >= 0.9 || m.support >= 90);
                    tdSup.appendChild(el("span", "evo-badge" + (high ? " is-high" : ""), formatSupport(m.support)));
                }

                const tdFix = el("td", "num");
                tdFix.appendChild(el("span", "", formatPct(m.clade_fixation)));
                if (Number.isInteger(m.convergence) && m.convergence > 1) {
                    const gap = document.createTextNode(" ");
                    const conv = el("span", "evo-badge is-conv", "×" + String(m.convergence));
                    conv.title = t("Convergent across {count} independent branches", { count: String(m.convergence) });
                    tdFix.append(gap, conv);
                }

                tr.append(tdMut, tdSup, tdFix);
                tr.addEventListener("click", () => {
                    evo.tab = "site";
                    evo.stMode = "site";
                    renderActiveTab();
                    inspectSite(m.col);
                });
                tbody.appendChild(tr);
            }
            table.appendChild(tbody);
            wrap.appendChild(table);
            box.appendChild(wrap);
            return;
        }

        // Nothing pinned -> Top Divergent Branches overview
        if (controls) controls.hidden = true;
        const topBranches = Array.isArray(evo.summary.top_branches) ? evo.summary.top_branches : [];
        if (!topBranches.length) {
            box.appendChild(el("div", "evo-empty", t("No substitutions found at this occupancy threshold.")));
            return;
        }
        box.appendChild(el("div", "evo-group-title", t("Top divergent branches (click to inspect)")));
        const list = el("div", "evo-branch-list");
        for (let k = 0; k < topBranches.length; k++) {
            const tb = topBranches[k];
            const btn = el("button", "evo-branch-item");
            btn.type = "button";
            const topRow = el("div", "evo-branch-item-top");
            const name = nodeDisplayName(tb.node);
            const nameText = tb.leaf_count > 1
                ? t("{name} ({count} leaves)", { name, count: Number(tb.leaf_count).toLocaleString() })
                : name;
            topRow.appendChild(el("span", "evo-branch-item-name", nameText));

            const badges = el("span", "evo-mut-cell");
            badges.appendChild(el("span", "evo-badge", t("{count} subs", { count: Number(tb.sub_count || 0).toLocaleString() })));
            if (tb.defining_count > 0) {
                badges.appendChild(el("span", "evo-badge is-defining", t("{count} def", { count: Number(tb.defining_count).toLocaleString() })));
            }
            topRow.appendChild(badges);
            btn.appendChild(topRow);

            const mutList = Array.isArray(tb.top_mutations) ? tb.top_mutations : (tb.top_mutations ? [String(tb.top_mutations)] : []);
            if (mutList.length) {
                btn.appendChild(el("div", "evo-branch-item-muts", mutList.slice(0, 5).join(", ")));
            }
            btn.addEventListener("click", () => focusBranchNode(tb.node));
            list.appendChild(btn);
        }
        box.appendChild(list);
    }

    function renderCoevTab() {
        const sameBtn = $("evo-coev-same");
        const ordBtn = $("evo-coev-ordered");
        const rootNote = $("evo-coev-root-note");
        const csvBtn = $("evo-coev-csv");
        const pairBar = $("evo-pair-bar");
        const pairHead = $("evo-pair-head");
        const pairKey = $("evo-pair-key");
        const paintBtn = $("evo-pair-paint");
        const box = $("evo-coev-content");
        if (!box) return;

        const ordered = evo.coevMode === "ordered";
        if (sameBtn) sameBtn.setAttribute("aria-pressed", String(!ordered));
        if (ordBtn) ordBtn.setAttribute("aria-pressed", String(ordered));
        if (csvBtn) csvBtn.disabled = !evo.summary;

        const needsRoot = ordered && (!evo.isRooted || Boolean(evo.summary && evo.summary.ordered_requires_root));
        if (rootNote) {
            rootNote.hidden = !needsRoot;
            if (needsRoot) {
                rootNote.textContent = t("Ordered co-evolution requires a rooted tree. Use Midpoint or Root at Pinned above, then click Analyze.");
            }
        }

        // Active pair action bar
        if (pairBar) {
            pairBar.hidden = !evo.selectedPair;
            if (evo.selectedPair) {
                const row = evo.selectedPair.row;
                const li = String(row.label_i !== undefined ? row.label_i : row.col_i);
                const lj = String(row.label_j !== undefined ? row.label_j : row.col_j);
                const arrow = evo.selectedPair.mode === "ordered" ? " → " : " ↔ ";
                if (pairHead) {
                    pairHead.replaceChildren();
                    pairHead.appendChild(el("span", "evo-mono", li + arrow + lj));
                    if (row.main_swap) pairHead.appendChild(el("span", "evo-subtext", String(row.main_swap)));
                }
                if (pairKey) {
                    pairKey.replaceChildren();
                    const spec = buildPairMarkerLegend(state.palette);
                    if (spec && spec.markers) {
                        for (const m of spec.markers) {
                            const item = el("span", "evo-marker-item");
                            const glyph = markerSvg(m.shape, m.color);
                            const textNode = el("span", "", m.count !== undefined ? m.label + " (" + String(m.count) + ")" : m.label);
                            item.append(glyph, textNode);
                            pairKey.appendChild(item);
                        }
                    }
                }
                if (paintBtn) paintBtn.setAttribute("aria-pressed", String(evo.paintPair && evo.colorMode === "pair"));
            }
        }

        box.replaceChildren();
        if (!evo.summary) {
            box.appendChild(el("div", "evo-empty", t("Click Analyze above to detect co-evolving alignment sites.")));
            return;
        }
        if (needsRoot) return;

        const rows = ordered
            ? (Array.isArray(evo.summary.coev_ordered) ? evo.summary.coev_ordered : [])
            : (Array.isArray(evo.summary.coev_same_branch) ? evo.summary.coev_same_branch : []);

        const needle = evo.coevFilter.trim().toLowerCase();
        const filtered = needle
            ? rows.filter((r) => {
                const hay = (String(r.label_i || r.col_i) + " " + String(r.label_j || r.col_j) + " " + String(r.main_swap || "")).toLowerCase();
                return hay.includes(needle);
            })
            : rows;

        if (!filtered.length) {
            box.appendChild(el("div", "evo-empty", needle
                ? t("No co-evolving pairs match that filter.")
                : t("No co-evolving site pairs met the transition threshold.")));
            return;
        }

        const wrap = el("div", "evo-table-wrap");
        const table = el("table", "evo-table");
        const thead = document.createElement("thead");
        const hrow = document.createElement("tr");
        addChildren(hrow, [
            el("th", "", t("Pair")),
            el("th", "num", ordered ? t("Stems") : t("Shared")),
            el("th", "num", t("Score")),
            el("th", "", t("Main Swap")),
        ]);
        thead.appendChild(hrow);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        const arrow = ordered ? "→" : "↔";
        const shown = filtered.slice(0, 100);
        for (let idx = 0; idx < shown.length; idx++) {
            const r = shown[idx];
            const isSelected = Boolean(
                evo.selectedPair
                && evo.selectedPair.mode === evo.coevMode
                && evo.selectedPair.row.col_i === r.col_i
                && evo.selectedPair.row.col_j === r.col_j
            );
            const tr = el("tr", "is-clickable" + (isSelected ? " is-selected" : ""));
            const li = String(r.label_i !== undefined ? r.label_i : r.col_i);
            const lj = String(r.label_j !== undefined ? r.label_j : r.col_j);
            addChildren(tr, [
                el("td", "evo-mono", li + arrow + lj),
                el("td", "num", String(ordered ? (r.ordered_stems || 0) : (r.shared_branches || 0))),
                el("td", "num", formatScore(r.score)),
                el("td", "evo-mono", truncateText(r.main_swap || "—", 16)),
            ]);
            tr.title = r.main_swap ? String(r.main_swap) : (li + arrow + lj);
            tr.addEventListener("click", () => {
                evo.siteData = null;
                evo.traitData = null;
                evo.selectedPair = { mode: evo.coevMode, row: r, detail: null };
                if (evo.colorMode === "site" || evo.colorMode === "trait") {
                    evo.colorMode = evo.paintPair ? "pair" : (evo.colorBurst ? "burst" : "none");
                }
                renderCoevTab();
                rebuildVisualState();
                loadPairDetail(r, evo.coevMode, evo.paintPair);
            });
            tbody.appendChild(tr);
        }
        table.appendChild(tbody);
        wrap.appendChild(table);
        box.appendChild(wrap);
    }

    function appendStateBreakdown(container, legendEntries) {
        if (!Array.isArray(legendEntries) || !legendEntries.length) return;
        container.appendChild(el("div", "evo-group-title", t("State breakdown")));
        const list = el("div", "evo-state-list");
        for (let k = 0; k < legendEntries.length; k++) {
            const item = legendEntries[k];
            const row = el("div", "evo-state-row");
            const sw = el("span", "evo-state-swatch");
            sw.style.backgroundColor = item.color || "#64748b";
            const labelText = item.label || item.state || "—";
            const lbl = el("span", "evo-state-label", labelText);
            lbl.title = labelText;
            const bar = el("div", "evo-state-bar");
            const fill = el("div", "evo-state-bar-fill");
            const pct = Number.isFinite(item.pct) ? Math.min(100, Math.max(0, item.pct)) : 0;
            fill.style.width = pct + "%";
            fill.style.backgroundColor = item.color || "#64748b";
            bar.appendChild(fill);
            const cnt = el("span", "evo-state-count", String(Number(item.leaf_count || 0).toLocaleString()) + " (" + Math.round(pct) + "%)");
            row.append(sw, lbl, bar, cnt);
            list.appendChild(row);
        }
        container.appendChild(list);
    }

    function renderSiteTraitTab() {
        const siteModeBtn = $("evo-mode-site");
        const traitModeBtn = $("evo-mode-trait");
        const sitePicker = $("evo-site-picker");
        const traitPicker = $("evo-trait-picker");
        const stActions = $("evo-st-actions");
        const box = $("evo-site-content");
        if (!box) return;

        const isSite = evo.stMode === "site";
        if (siteModeBtn) siteModeBtn.setAttribute("aria-pressed", String(isSite));
        if (traitModeBtn) traitModeBtn.setAttribute("aria-pressed", String(!isSite));
        if (sitePicker) sitePicker.hidden = !isSite;
        if (traitPicker) traitPicker.hidden = isSite;

        const hasActive = isSite ? Boolean(evo.siteData) : Boolean(evo.traitData);
        if (stActions) stActions.hidden = !hasActive;

        box.replaceChildren();
        if (isSite) {
            if (!evo.summary) {
                box.appendChild(el("div", "evo-empty", t("Click Analyze above to inspect ancestral states at any alignment site.")));
                return;
            }
            if (!evo.siteData) {
                box.appendChild(el("div", "evo-empty", t("Enter an alignment position above (for example 106) and click Inspect to paint the tree by reconstructed amino-acid state.")));
                return;
            }
            const sd = evo.siteData;
            appendStateBreakdown(box, sd.legend);

            const trs = Array.isArray(sd.transitions) ? sd.transitions : [];
            box.appendChild(el("div", "evo-group-title", t("Transition branches ({count})", { count: trs.length.toLocaleString() })));
            if (!trs.length) {
                box.appendChild(el("div", "evo-subtext", t("This site is invariant across the aligned leaves.")));
                return;
            }
            const wrap = el("div", "evo-table-wrap");
            const table = el("table", "evo-table");
            const thead = document.createElement("thead");
            const hrow = document.createElement("tr");
            addChildren(hrow, [
                el("th", "", t("Branch")),
                el("th", "", t("Change")),
                el("th", "num", t("Leaves")),
            ]);
            thead.appendChild(hrow);
            table.appendChild(thead);

            const tbody = document.createElement("tbody");
            const sorted = trs.slice().sort((a, b) => (b.leaf_count || 0) - (a.leaf_count || 0)).slice(0, 60);
            for (let k = 0; k < sorted.length; k++) {
                const tr = sorted[k];
                const row = el("tr", "is-clickable");
                row.title = t("Zoom to this branch");
                row.appendChild(el("td", "", truncateText(nodeDisplayName(tr.node), 18)));
                const tdChange = document.createElement("td");
                tdChange.appendChild(el("span", "evo-mono", tr.notation || ((tr.from_aa || "?") + "→" + (tr.to_aa || "?"))));
                if (tr.convergent) {
                    tdChange.appendChild(document.createTextNode(" "));
                    tdChange.appendChild(el("span", "evo-badge is-conv", t("Conv")));
                }
                row.appendChild(tdChange);
                row.appendChild(el("td", "num", Number(tr.leaf_count || 0).toLocaleString()));
                row.addEventListener("click", () => focusBranchNode(tr.node));
                tbody.appendChild(row);
            }
            table.appendChild(tbody);
            wrap.appendChild(table);
            box.appendChild(wrap);
            return;
        }

        // Trait mode
        if (!evo.traitData) {
            box.appendChild(el("div", "evo-empty", t("Choose a Meta Data column or SSN cluster above to reconstruct discrete trait transitions and find associated MSA sites.")));
            return;
        }
        const td = evo.traitData;
        appendStateBreakdown(box, td.legend);

        // Top co-evolving MSA sites associated with this trait
        const assoc = Array.isArray(td.associated_sites) ? td.associated_sites : [];
        if (assoc.length) {
            box.appendChild(el("div", "evo-group-title", t("Top co-evolving MSA sites (click to inspect)")));
            const wrap = el("div", "evo-table-wrap");
            const table = el("table", "evo-table");
            const thead = document.createElement("thead");
            const hrow = document.createElement("tr");
            addChildren(hrow, [
                el("th", "", t("Site")),
                el("th", "num", t("Shared")),
                el("th", "num", t("Score")),
                el("th", "", t("Top Change")),
            ]);
            thead.appendChild(hrow);
            table.appendChild(thead);

            const tbody = document.createElement("tbody");
            for (let k = 0; k < Math.min(assoc.length, 30); k++) {
                const s = assoc[k];
                const row = el("tr", "is-clickable");
                addChildren(row, [
                    el("td", "evo-mono", String(s.label !== undefined ? s.label : s.col)),
                    el("td", "num", String(s.shared_branches || 0)),
                    el("td", "num", formatScore(s.score)),
                    el("td", "evo-mono", truncateText(s.top_mutation || "—", 12)),
                ]);
                row.addEventListener("click", () => {
                    evo.stMode = "site";
                    renderSiteTraitTab();
                    inspectSite(s.col);
                });
                tbody.appendChild(row);
            }
            table.appendChild(tbody);
            wrap.appendChild(table);
            box.appendChild(wrap);
        } else if (!evo.runId && evo.hasAlignment) {
            box.appendChild(el("div", "evo-subtext", t("Click Analyze above to discover MSA sites co-evolving with this trait.")));
        }

        // Trait transition branches
        const trs = Array.isArray(td.transitions) ? td.transitions : [];
        box.appendChild(el("div", "evo-group-title", t("Trait switch branches ({count})", { count: trs.length.toLocaleString() })));
        if (trs.length) {
            const wrap = el("div", "evo-table-wrap");
            const table = el("table", "evo-table");
            const thead = document.createElement("thead");
            const hrow = document.createElement("tr");
            addChildren(hrow, [
                el("th", "", t("Switch")),
                el("th", "num", t("Leaves")),
            ]);
            thead.appendChild(hrow);
            table.appendChild(thead);

            const tbody = document.createElement("tbody");
            const sorted = trs.slice().sort((a, b) => (b.leaf_count || 0) - (a.leaf_count || 0)).slice(0, 40);
            for (let k = 0; k < sorted.length; k++) {
                const tr = sorted[k];
                const row = el("tr", "is-clickable");
                const swText = truncateText(tr.from_label || "?", 14) + " → " + truncateText(tr.to_label || "?", 14);
                addChildren(row, [
                    el("td", "", swText),
                    el("td", "num", Number(tr.leaf_count || 0).toLocaleString()),
                ]);
                row.title = (tr.from_label || "?") + " → " + (tr.to_label || "?");
                row.addEventListener("click", () => focusBranchNode(tr.node));
                tbody.appendChild(row);
            }
            table.appendChild(tbody);
            wrap.appendChild(table);
            box.appendChild(wrap);
        }
    }

    // ---- Reset & lifecycle helpers ---------------------------------------------------------------------------------

    function clearAnalysisResults() {
        evo.activeJobId = null;
        evo.jobProgress = 0;
        evo.jobMessage = "";
        evo.runId = null;
        evo.summary = null;
        evo.branchCounts = null;
        evo.branchCache.clear();
        evo.pairCache.clear();
        evo.currentBranch = null;
        evo.selectedPair = null;
        evo.paintPair = false;
        evo.siteData = null;
        evo.traitData = null;
        evo.colorBurst = false;
        evo.colorMode = "none";
        state.evoColors = null;
    }

    function clearOverlayVisuals() {
        evo.selectedPair = null;
        evo.paintPair = false;
        evo.siteData = null;
        evo.traitData = null;
        evo.colorMode = evo.colorBurst ? "burst" : "none";
        renderCoevTab();
        renderSiteTraitTab();
        rebuildVisualState();
    }

    function clearColoring() {
        evo.colorBurst = false;
        evo.paintPair = false;
        evo.colorMode = "none";
        if (evo.siteData) evo.siteData = null;
        if (evo.traitData) evo.traitData = null;
        renderBranchesTab();
        renderCoevTab();
        renderSiteTraitTab();
        rebuildVisualState();
    }

    function setDrawerOpen(open) {
        const drawer = $("evo-drawer");
        const btn = $("evo-btn");
        if (!drawer) return;
        const canOpen = Boolean(open && state.model && state.model.source === "uploaded");
        evo.open = canOpen;
        drawer.hidden = !canOpen;
        if (btn) btn.setAttribute("aria-expanded", String(canOpen));
        if (canOpen) {
            renderRootCard();
            renderRunStrip();
            renderActiveTab();
            refreshEvoState();
        }
        TV.requestDraw();
    }

    // ---- Public TV.evo API -----------------------------------------------------------------------------------------

    TV.evo = {
        state: evo,
        isOpen: () => evo.open,
        openDrawer: () => setDrawerOpen(true),
        closeDrawer: () => setDrawerOpen(false),
        toggleDrawer: () => setDrawerOpen(!evo.open),
        clearColoring,
        clearOverlay: clearOverlayVisuals,
        legendOverlaySpec() {
            if (!state.model || state.model.source !== "uploaded") return null;
            return buildPairMarkerLegend(state.palette);
        },
        exportLegendSpec(scene) {
            const model = scene && scene.model;
            if (!model || model.source !== "uploaded") return null;
            return buildPairMarkerLegend(scene.palette);
        },
        onTreeChanged(model, payload) {
            const btn = $("evo-btn");
            const isUploaded = Boolean(model && model.source === "uploaded");
            if (btn) {
                btn.hidden = !isUploaded;
                btn.disabled = !isUploaded;
                if (!isUploaded) btn.removeAttribute("aria-disabled");
            }
            if (!isUploaded) {
                evo.treeId = null;
                evo.stateInfo = null;
                evo.userRoot = null;
                evo.isRooted = false;
                evo.hasAlignment = false;
                evo.alignedLeaves = 0;
                clearAnalysisResults();
                setMessage("", "");
                setDrawerOpen(false);
                syncEvoButtonBadge();
                return;
            }
            const nextTreeId = (model.uploaded && model.uploaded.id) || "__uploaded__";
            evo.treeId = nextTreeId;
            evo.userRoot = (payload && payload.user_root) || model.userRoot || null;
            evo.isRooted = typeof (payload && payload.is_rooted) === "boolean"
                ? payload.is_rooted
                : Boolean(model.isRooted || model.rooted === true);
            evo.hasAlignment = Boolean((payload && payload.evo_has_alignment) || (model.evoMeta && model.evoMeta.hasAlignment));
            evo.alignedLeaves = Number.isInteger(payload && payload.evo_aligned_leaves)
                ? payload.evo_aligned_leaves
                : ((model.evoMeta && model.evoMeta.alignedLeaves) || 0);
            clearAnalysisResults();
            renderRootCard();
            renderRunStrip();
            renderActiveTab();
            syncEvoButtonBadge();
            if (evo.open) refreshEvoState();
        },
        onPinChanged(node) {
            if (!state.model || state.model.source !== "uploaded") return;
            renderRootCard();
            if (evo.runId && node >= 0 && node !== state.model.root) {
                loadBranchDetail(node);
            } else {
                evo.currentBranch = null;
                evo.branchLoading = false;
                if (evo.tab === "branches") renderBranchesTab();
            }
        },
        onThemeChanged() {
            if (!state.model || state.model.source !== "uploaded") return;
            if (evo.selectedPair) {
                if (evo.open && evo.tab === "coev") renderCoevTab();
                if (TV.showLegend) TV.showLegend();
            }
        },
        onSseEvent(eventType, message) {
            if (!message || typeof message !== "object") return;
            if (eventType === "tree_evo_progress") {
                if (evo.activeJobId && message.job_id && evo.activeJobId !== "__pending__" && message.job_id !== evo.activeJobId) return;
                if (message.job_id) evo.activeJobId = message.job_id;
                evo.jobProgress = normalizeProgress(message.progress);
                if (message.message) {
                    evo.jobMessage = String(message.message);
                } else if (Number.isInteger(message.done_sites) && Number.isInteger(message.total_sites) && message.total_sites > 0) {
                    evo.jobMessage = t("Reconstructing site {done} of {total}...", {
                        done: message.done_sites.toLocaleString(),
                        total: message.total_sites.toLocaleString(),
                    });
                }
                renderRunStrip();
                return;
            }
            if (eventType === "tree_evo_done") {
                if (message.job_id) evo.finishedJobIds.add(String(message.job_id));
                if (evo.activeJobId && message.job_id && evo.activeJobId !== "__pending__" && message.job_id !== evo.activeJobId) return;
                evo.activeJobId = null;
                evo.jobProgress = 100;
                if (message.summary) {
                    applySummary(message.run_id || message.summary.run_id, message.summary);
                } else if (message.run_id) {
                    loadSummary(message.run_id);
                } else {
                    refreshEvoState();
                }
                TV.say(t("Evolution analysis finished."));
                return;
            }
            if (eventType === "tree_evo_error") {
                if (message.job_id) evo.finishedJobIds.add(String(message.job_id));
                if (evo.activeJobId && message.job_id && evo.activeJobId !== "__pending__" && message.job_id !== evo.activeJobId) return;
                evo.activeJobId = null;
                const reason = message.error || message.message || "";
                setMessage(reason ? t("Evolution analysis failed ({reason}).", { reason: String(reason) }) : t("Evolution analysis failed."), "error");
                renderRunStrip();
                syncEvoButtonBadge();
                return;
            }
            if (eventType === "tree_evo_cancelled") {
                if (message.job_id) evo.finishedJobIds.add(String(message.job_id));
                if (evo.activeJobId && message.job_id && evo.activeJobId !== "__pending__" && message.job_id !== evo.activeJobId) return;
                evo.activeJobId = null;
                setMessage(t("Analysis cancelled."), "warn", 3000);
                renderRunStrip();
                syncEvoButtonBadge();
                return;
            }
            if (eventType === "tree_evo_feedback") {
                const ok = message.ok !== false && message.status !== "error";
                const text = message.message
                    ? String(message.message)
                    : Number.isInteger(message.colored_count)
                        ? t("Coloured {count} network nodes.", { count: message.colored_count.toLocaleString() })
                        : (ok ? t("Updated network colours.") : t("Could not update network colours."));
                setMessage(text, ok ? "ok" : "error", 3500);
                TV.say(text);
            }
        },
    };

    // ---- Event Wiring ----------------------------------------------------------------------------------------------

    function bindEvents() {
        const evoBtn = $("evo-btn");
        if (evoBtn) evoBtn.addEventListener("click", () => setDrawerOpen(!evo.open));

        const closeBtn = $("evo-close");
        if (closeBtn) closeBtn.addEventListener("click", () => setDrawerOpen(false));

        const midBtn = $("evo-root-midpoint");
        if (midBtn) midBtn.addEventListener("click", () => applyRootAction({ mode: "midpoint" }));

        const pinBtn = $("evo-root-pinned");
        if (pinBtn) {
            pinBtn.addEventListener("click", () => {
                if (!state.model || state.pinned < 0 || state.pinned === state.model.root) return;
                applyRootAction({ mode: "outgroup", node: state.pinned, position: 0.5 });
            });
        }

        const resetBtn = $("evo-root-reset");
        if (resetBtn) resetBtn.addEventListener("click", () => applyRootAction({ mode: "original" }));

        const runBtn = $("evo-run-btn");
        if (runBtn) runBtn.addEventListener("click", startAnalysis);

        const cancelBtn = $("evo-cancel-btn");
        if (cancelBtn) cancelBtn.addEventListener("click", cancelAnalysis);

        const methodSel = $("evo-method");
        if (methodSel) methodSel.addEventListener("change", () => { evo.method = methodSel.value; });

        const occInput = $("evo-min-occ");
        if (occInput) {
            occInput.addEventListener("change", () => {
                const v = Number(occInput.value);
                evo.minOcc = Number.isFinite(v) ? Math.min(100, Math.max(0, Math.round(v))) : 50;
                occInput.value = String(evo.minOcc);
            });
        }

        // Main segmented tabs
        for (const [id, tabName] of [["evo-tab-branches", "branches"], ["evo-tab-coev", "coev"], ["evo-tab-site", "site"]]) {
            const tabBtn = $(id);
            if (tabBtn) {
                tabBtn.addEventListener("click", () => {
                    evo.tab = tabName;
                    renderActiveTab();
                });
            }
        }

        // Branches tab controls
        const burstToggle = $("evo-burst-toggle");
        if (burstToggle) {
            burstToggle.addEventListener("change", () => {
                evo.colorBurst = burstToggle.checked;
                if (evo.colorBurst) {
                    evo.selectedPair = null;
                    evo.paintPair = false;
                    evo.siteData = null;
                    evo.traitData = null;
                    evo.colorMode = "burst";
                } else if (evo.colorMode === "burst") {
                    evo.colorMode = "none";
                }
                rebuildVisualState();
            });
        }

        const calloutsToggle = $("evo-callouts-toggle");
        if (calloutsToggle) {
            calloutsToggle.addEventListener("change", () => {
                evo.showCallouts = calloutsToggle.checked;
                TV.requestDraw();
            });
        }

        const defOnly = $("evo-defining-only");
        if (defOnly) {
            defOnly.addEventListener("change", () => {
                evo.definingOnly = defOnly.checked;
                renderBranchesTab();
                TV.requestDraw();
            });
        }

        const unpinBtn = $("evo-branch-unpin");
        if (unpinBtn) {
            unpinBtn.addEventListener("click", () => {
                state.pinned = -1;
                if (TV.onPinNode) TV.onPinNode(-1);
                TV.requestDraw();
            });
        }

        const branchCsvBtn = $("evo-branch-csv");
        if (branchCsvBtn) {
            branchCsvBtn.addEventListener("click", () => {
                if (state.pinned >= 0) exportCsv("branch", state.pinned);
            });
        }

        // Co-Evol tab controls
        const sameBtn = $("evo-coev-same");
        if (sameBtn) {
            sameBtn.addEventListener("click", () => {
                evo.coevMode = "same_branch";
                renderCoevTab();
            });
        }

        const ordBtn = $("evo-coev-ordered");
        if (ordBtn) {
            ordBtn.addEventListener("click", () => {
                evo.coevMode = "ordered";
                renderCoevTab();
            });
        }

        const coevFilter = $("evo-coev-filter");
        if (coevFilter) {
            coevFilter.addEventListener("input", () => {
                evo.coevFilter = coevFilter.value;
                renderCoevTab();
            });
        }

        const coevCsv = $("evo-coev-csv");
        if (coevCsv) {
            coevCsv.addEventListener("click", () => exportCsv(evo.coevMode === "ordered" ? "ordered" : "same_branch"));
        }

        const pairPaint = $("evo-pair-paint");
        if (pairPaint) {
            pairPaint.addEventListener("click", () => {
                if (!evo.selectedPair) return;
                evo.paintPair = !evo.paintPair;
                if (evo.paintPair) {
                    evo.colorMode = "pair";
                    if (evo.selectedPair.detail) {
                        renderCoevTab();
                        rebuildVisualState();
                    } else {
                        loadPairDetail(evo.selectedPair.row, evo.selectedPair.mode, true);
                    }
                } else {
                    evo.colorMode = evo.colorBurst ? "burst" : "none";
                    renderCoevTab();
                    rebuildVisualState();
                }
            });
        }

        const pairSync = $("evo-pair-sync");
        if (pairSync) {
            pairSync.addEventListener("click", () => {
                if (!evo.selectedPair) return;
                syncColorsToSsn({
                    mode: "pair",
                    col_i: evo.selectedPair.row.col_i,
                    col_j: evo.selectedPair.row.col_j,
                });
            });
        }

        const pairClear = $("evo-pair-clear");
        if (pairClear) pairClear.addEventListener("click", clearOverlayVisuals);

        // Site / Trait tab controls
        const modeSite = $("evo-mode-site");
        if (modeSite) {
            modeSite.addEventListener("click", () => {
                evo.stMode = "site";
                renderSiteTraitTab();
            });
        }

        const modeTrait = $("evo-mode-trait");
        if (modeTrait) {
            modeTrait.addEventListener("click", () => {
                evo.stMode = "trait";
                renderSiteTraitTab();
            });
        }

        const goSite = () => {
            const input = $("evo-site-input");
            if (!input) return;
            const col = resolveSiteColumn(input.value);
            if (col === null) {
                setMessage(t("Alignment position not found."), "warn", 3000);
                return;
            }
            inspectSite(col);
        };
        const siteGo = $("evo-site-go");
        if (siteGo) siteGo.addEventListener("click", goSite);

        const siteInput = $("evo-site-input");
        if (siteInput) {
            siteInput.addEventListener("keydown", (event) => {
                if (event.key === "Enter") {
                    event.preventDefault();
                    goSite();
                }
            });
        }

        const traitSelect = $("evo-trait-select");
        if (traitSelect) {
            traitSelect.addEventListener("change", () => {
                if (traitSelect.value) inspectTrait(traitSelect.value);
            });
        }

        const stSync = $("evo-st-sync");
        if (stSync) {
            stSync.addEventListener("click", () => {
                if (evo.stMode === "site" && evo.siteData) {
                    syncColorsToSsn({ mode: "site", col: evo.siteData.col });
                } else if (evo.stMode === "trait" && evo.traitData) {
                    syncColorsToSsn({ mode: "trait", trait_id: evo.traitData.trait_id });
                }
            });
        }

        const stClear = $("evo-st-clear");
        if (stClear) stClear.addEventListener("click", clearOverlayVisuals);
    }

    bindEvents();
})(window.TreeView);
