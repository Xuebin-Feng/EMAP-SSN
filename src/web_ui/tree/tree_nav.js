/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tree View's navigation: the layout in use, the view (zoom and pan), what is folded up, what is under the pointer,
 * the search and the tooltip.
 *
 * A rectangular tree zooms its rows and its width apart, as a long tree needs far more zoom in its rows than in its
 * width: the wheel zooms the rows about the pointer, Shift and the wheel the width, Ctrl (or a pinch) both. The
 * circular and the unrooted tree have one scale. Double-click a clade to bring it to fill the view. A square at a
 * clade's root folds the clade up into one shape, and a click on the shape opens it again. What is under the pointer
 * is found by going down the tree only into the clades whose box holds the pointer, so a look-up costs what is
 * near the pointer and not the size of the tree. The keys reach what the pointer does: they move and zoom the view,
 * pin a node and walk the pin through the tree, and zoom to, fold and select the pinned node (TV.keyText says which).
 */
window.TreeView = window.TreeView || {};

(function (TV) {
    "use strict";

    const state = TV.state = {
        model: null,
        layout: null,
        kind: "rectangular",
        mode: "lengths",
        view: { sx: 1, sy: 1, ox: 0, oy: 0 },
        fit: { sx: 1, sy: 1, ox: 0, oy: 0 },
        fitted: true,
        hover: -1,
        pinned: -1,
        palette: null,
        matches: new Int32Array(0),
        cladeMatches: new Int32Array(0),
        current: -1,
        query: "",
        // Imported branch/node data display, opt-in colouring and rule-based filtering (tree_data.js).
        branchData: null,
        // Which clades are folded up (1 at the clade's root), how many, and which leaves are inside one.
        collapsed: null,
        collapsedCount: 0,
        // Bumped whenever the folds change, for what is kept about them (TV.cladeBelow).
        foldVersion: 0,
        leafHidden: null,
        // The colours of the network (tree_color.js), or null; and the legend entry whose leaves are marked (a key such
        // as "row:2:0", "colour:5" or "range:1"), or null; and the range a gradient bar marks, { layer, low, high }, or null.
        colors: null,
        legendMark: null,
        legendRange: null,
        // The selection the network has, as the tree sees it (tree_select.js), a layer of its own beside the matches;
        // and whether the stability of each split is drawn.
        selection: { leaves: new Int32Array(0), connected: new Int32Array(0), clade: -1, focus: -1, count: 0 },
        showSupport: false,
        moving: false,
        // The colours the Viewer outlines its selected nodes and their neighbours in, as CSS colours, once it has said
        // ({ selected, connected }); null before.
        marks: null,
        // The leaves (1 for each) the layout leaves out, or null for none: those whose nodes the Viewer has hidden and, while
        // the Unmatched leaves button is off (showUnmatched false), those that are not nodes of the network, which
        // unmatchedOut says are among them.
        removed: null,
        showUnmatched: true,
        unmatchedOut: false,
        // Which tree is shown ("threshold", "guide" or "uploaded"), the trees the chooser offers, and the score the Viewer's threshold
        // slider is at (null for none): the cut line of a tree built from the network's scores is drawn there.
        source: "guide",
        sources: [],
        cut: null,
    };
    TV.canvas = null;
    TV.lastStats = null;

    // How close, in pixels, the pointer must be to a line to be on it.
    const HIT_PX = 5;
    const MAX_ROW_PX = 80;
    // How many leaves, at most, a circular or unrooted tree has in view when one is brought up to be read: few
    // enough for their dots and names to be told apart.
    const READABLE_LEAVES = 60;
    const PAD = { left: 24, right: 24, top: 16, bottom: 16 };
    const TWO_PI = 2 * Math.PI;

    function clamp(value, low, high) {
        return Math.min(high, Math.max(low, value));
    }

    // Scale at 100% zoom: where individual leaves resolve with distinct branches and tip dots (TV.DOT_PX = 4 px/leaf;
    // leaf labels remain hidden at 100% and appear at 300% = TV.LABEL_PX). A rectangular tree has two independent
    // zoom axes: horizontal 100% fits the tree width (fit.sx), and vertical 100% is TV.DOT_PX per leaf row.
    TV.zoomReference = function (layout, fit) {
        const lay = layout || state.layout;
        const fitted = fit || state.fit;
        if (!lay) return { x: 1, y: 1 };
        const leafPx = TV.DOT_PX || 4;
        if (!lay.uniform) {
            return { x: fitted && fitted.sx > 0 ? fitted.sx : 1, y: leafPx };
        }
        const outer = lay.kind === "circular"
            ? lay.reach[lay.reach.length - 1] * lay.slot
            : lay.far[lay.far.length - 1] * lay.slot;
        const scale = outer > 1e-12 ? leafPx / outer : (fitted && fitted.sx > 0 ? fitted.sx : 1);
        return { x: scale, y: scale };
    };

    TV.limits = function () {
        const fit = state.fit;
        if (state.layout && state.layout.uniform) {
            const ref = TV.zoomReference(state.layout, fit).x;
            const lo = Math.min(fit.sx * 0.25, ref * 0.25);
            const hi = Math.max(fit.sx * 8000, ref * 10);
            return { sxMin: lo, sxMax: hi, syMin: lo, syMax: hi };
        }
        const leafPx = TV.DOT_PX || 4;
        return {
            sxMin: fit.sx * 0.1,
            sxMax: fit.sx * 2000,
            syMin: Math.min(fit.sy, MAX_ROW_PX, leafPx) * 0.25,
            syMax: Math.max(MAX_ROW_PX, fit.sy),
        };
    };

    // Current zoom as percentages of TV.zoomReference(): { x, y, uniform }.
    TV.zoomPercent = function () {
        if (!state.layout || !state.view) return { x: 100, y: 100, uniform: true };
        const ref = TV.zoomReference(state.layout, state.fit);
        const x = ref.x > 0 ? (state.view.sx / ref.x) * 100 : 100;
        const y = ref.y > 0 ? (state.view.sy / ref.y) * 100 : 100;
        return { x, y, uniform: !!state.layout.uniform };
    };

    // Set the zoom level in percent (xPct for horizontal or uniform, yPct for rectangular vertical), zooming about
    // the middle of the canvas. Passing null or undefined leaves that axis unchanged.
    TV.setZoomPercent = function (xPct, yPct) {
        if (!state.layout || !TV.canvas) return;
        const ref = TV.zoomReference(state.layout, state.fit);
        const view = state.view;
        const cx = TV.canvas.clientWidth / 2;
        const cy = TV.canvas.clientHeight / 2;
        if (state.layout.uniform) {
            const pct = Number.isFinite(xPct) ? xPct : yPct;
            if (!Number.isFinite(pct) || pct <= 0) return;
            const factor = ((pct / 100) * ref.x) / view.sx;
            if (Number.isFinite(factor) && factor > 0) TV.zoomAbout(cx, cy, factor, factor);
            return;
        }
        const fx = Number.isFinite(xPct) && xPct > 0 ? ((xPct / 100) * ref.x) / view.sx : 1;
        const fy = Number.isFinite(yPct) && yPct > 0 ? ((yPct / 100) * ref.y) / view.sy : 1;
        if (Number.isFinite(fx) && Number.isFinite(fy) && fx > 0 && fy > 0) {
            TV.zoomAbout(cx, cy, fx, fy);
        }
    };

    // Keep some of the tree in view, so that it cannot be dragged out of sight and lost.
    function keepInView() {
        const view = state.view;
        const bounds = state.layout.bounds;
        const width = TV.canvas.clientWidth;
        const height = TV.canvas.clientHeight;
        view.ox = clamp(view.ox, 60 - 300 - bounds.maxX * view.sx, width - 60 - bounds.minX * view.sx);
        view.oy = clamp(view.oy, 60 - bounds.maxY * view.sy, height - 60 - bounds.minY * view.sy);
    }

    // ---- Room for the names the fit will draw ------------------------------------------------------------------

    // The share of the canvas that names may be given at the fit: longer names run on past it, as zoomed in.
    const NAME_SHARE = 0.4;
    // Room kept clear after the longest name, in pixels.
    const NAME_PAD = 8;
    // Widths of the names at a font of this size, in pixels, by model; scaled to the size a view draws them in.
    const NAME_REFERENCE_PX = 13;
    const nameWidths = new WeakMap();

    // The size the page draws leaf names in, and the gap between a tip and its name, for rows `size` pixels tall
    // (a row); paintTree draws with the same rules.
    function nameFont(size) {
        return Math.min(13, Math.max(9, size * 0.8));
    }

    function nameGap(size) {
        return Math.min(3.2, Math.max(1.1, size * 0.25)) + 4;
    }

    // The width of leaf k's name at NAME_REFERENCE_PX; each is measured once per model, its names and the font.
    function referenceWidth(k) {
        const font = state.palette ? state.palette.font : "sans-serif";
        let cache = nameWidths.get(state.model);
        if (!cache || cache.font !== font || cache.labels !== state.model.labels) {
            cache = { font, labels: state.model.labels, widths: new Float32Array(state.model.leafCount).fill(-1) };
            nameWidths.set(state.model, cache);
        }
        if (cache.widths[k] < 0) {
            measure.font = NAME_REFERENCE_PX + "px " + font;
            cache.widths[k] = measure.measureText(TV.shortenedName(state.model.labels[k])).width;
        }
        return cache.widths[k];
    }

    // The leaves a layout draws, as leaf numbers; null when there are more than `limit` (a canvas names far fewer).
    function drawnLeaves(layout, limit) {
        const model = state.model;
        if (model.leafCount > limit && !layout.live) return null;
        const leaves = [];
        for (let k = 0; k < model.leafCount; k++) {
            if (layout.live && !layout.live[model.leafNode[k]]) continue;
            leaves.push(k);
            if (leaves.length > limit) return null;
        }
        return leaves;
    }

    // The width the names of the rows of a rectangular tree at the fit take, in pixels, past a tip: 0 where the rows
    // are too thin to carry names. The longest of the names drawn, kept to NAME_SHARE of the canvas.
    function rectangularNameRoom(layout, sy, width) {
        if (sy < TV.LABEL_PX) return 0;
        // Rows of at least LABEL_PX leave a canvas no more than a few hundred of them.
        const leaves = drawnLeaves(layout, 20000);
        if (!leaves || !leaves.length) return 0;
        let longest = 0;
        for (const k of leaves) longest = Math.max(longest, referenceWidth(k));
        const text = longest * nameFont(sy) / NAME_REFERENCE_PX * 1.02 + 2;
        return Math.min(NAME_SHARE * width, nameGap(sy) + text + NAME_PAD);
    }

    // Full unclipped room past a tip (in CSS pixels) needed to draw the widest visible leaf name at leaf slot `size`.
    // Used by entire-tree image export so labels never clip at the edge of the figure.
    TV.fullLabelRoom = function (layout, size) {
        const model = state.model;
        if (!model || !layout) return 0;
        const live = layout.live;
        let longest = 0;
        if (model.leafCount <= 2000) {
            for (let k = 0; k < model.leafCount; k++) {
                if (live && !live[model.leafNode[k]]) continue;
                longest = Math.max(longest, referenceWidth(k));
            }
        } else {
            // Fast path for huge trees: measure only the 64 longest labels by character length.
            const top = [];
            let minLen = 0;
            for (let k = 0; k < model.leafCount; k++) {
                if (live && !live[model.leafNode[k]]) continue;
                const len = Math.min(model.labels[k].length, TV.MAX_LABEL_CHARACTERS);
                if (top.length < 64) {
                    top.push([len, k]);
                    if (top.length === 64) {
                        top.sort((a, b) => a[0] - b[0]);
                        minLen = top[0][0];
                    }
                } else if (len > minLen) {
                    top[0] = [len, k];
                    top.sort((a, b) => a[0] - b[0]);
                    minLen = top[0][0];
                }
            }
            for (const [, k] of top) longest = Math.max(longest, referenceWidth(k));
        }
        if (!(longest > 0)) return 0;
        const text = longest * nameFont(size) / NAME_REFERENCE_PX * 1.02 + 2;
        return Math.ceil(nameGap(size) + text + NAME_PAD);
    };

    // The view that shows the whole tree: a rectangular tree from the left, centred when it is short; the others
    // centred, in one scale. Where a rectangular tree's rows have room for names, the fit leaves room for them to the right. The legend, which overlays the top right corner and can be folded,
    // is not allowed for.
    TV.fitView = function () {
        if (!state.layout || !TV.canvas) return;
        if (!state.palette) state.palette = TV.readPalette();
        const layout = state.layout;
        const bounds = layout.bounds;
        const width = TV.canvas.clientWidth;
        const height = TV.canvas.clientHeight;
        if (layout.uniform) {
            let scale = Math.min((width - PAD.left - PAD.right) / (bounds.maxX - bounds.minX),
                                 (height - PAD.top - PAD.bottom) / (bounds.maxY - bounds.minY));
            // No more than a leaf in forty pixels of the circle: a short tree is not drawn as a giant one.
            if (layout.kind === "circular") scale = Math.min(scale, 40 / (layout.reach[layout.reach.length - 1] * layout.slot));
            scale = Math.max(scale, 1e-6);
            state.view = {
                sx: scale, sy: scale,
                ox: width / 2 - (bounds.minX + bounds.maxX) / 2 * scale,
                oy: height / 2 - (bounds.minY + bounds.maxY) / 2 * scale,
            };
        } else {
            const span = layout.width > 0 ? layout.width : 1;
            const sy = clamp((height - PAD.top - PAD.bottom) / layout.height, 1e-6, 28);
            const names = rectangularNameRoom(layout, sy, width);
            const sx = Math.max(1e-6, (width - PAD.left - PAD.right - TV.RULER_WIDTH - names) / span);
            state.view = { sx, sy, ox: PAD.left, oy: Math.max(PAD.top, (height - sy * layout.height) / 2) };
        }
        state.fit = { ...state.view };
        state.fitted = true;
        TV.requestDraw();
    };

    // Draw the tree in another layout (a kind of TV.LAYOUT_KINDS, and "lengths" or "cladogram") and show all of it.
    // What is folded up stays folded, and what is selected stays so: the nodes are the same.
    TV.setLayout = function (kind, mode) {
        if (!state.model) return;
        state.layout = TV.layoutTree(state.model, kind, mode, state.removed);
        state.kind = kind;
        state.mode = state.layout.mode;
        state.hover = -1;
        TV.minimapChanged();
        TV.fitView();
    };

    // Whether leaf number k is drawn: a node of the network that the Viewer has hidden is not, once the layout leaves it out.
    TV.leafIsDrawn = function (k) {
        const live = state.layout ? state.layout.live : null;
        return !live || live[state.model.leafNode[k]] === 1;
    };

    function sameLeaves(a, b) {
        if (a === b) return true;
        if (!a || !b || a.length !== b.length) return false;
        for (let k = 0; k < a.length; k++) if (a[k] !== b[k]) return false;
        return true;
    }

    // Leave out of the layout the leaves `removed` (1 for each; null for none), as the Viewer hides and shows nodes. The
    // tree is laid out again without them, and what the view does is this: a view that shows the whole tree shows the
    // whole of what is left; one that has been zoomed or moved keeps its scale and the leaf nearest its middle where
    // it was, so that what is being read stays put while the rest closes up. What was hovered or pinned in a clade
    // that is gone is let go. Returns whether the layout changed.
    TV.applyRemoved = function (removed) {
        if (!state.model || !state.layout || sameLeaves(removed, state.removed)) return false;
        const { model } = state;
        const before = state.layout;
        const view = { ...state.view };
        const wasFitted = state.fitted;
        let anchor = -1;
        let at = null;
        if (!wasFitted && TV.canvas) {
            const cx = TV.canvas.clientWidth / 2;
            const cy = TV.canvas.clientHeight / 2;
            let nearest = Infinity;
            for (let k = 0; k < model.leafCount; k++) {
                const node = model.leafNode[k];
                if ((before.live && !before.live[node]) || (removed && removed[k])) continue;
                const px = view.ox + before.x[node] * view.sx;
                const py = view.oy + before.y[node] * view.sy;
                const distance = Math.hypot(px - cx, py - cy);
                if (distance < nearest) { nearest = distance; anchor = k; at = [px, py]; }
            }
        }
        state.removed = removed;
        state.layout = TV.layoutTree(model, state.kind, state.mode, removed);
        state.mode = state.layout.mode;
        const live = state.layout.live;
        if (live) {
            // A node that is gone, or is left a pass-through point, is no clade to hover or pin.
            const gone = (node) => !live[node] || TV.isThrough(state.layout, state.collapsed, node);
            if (state.hover >= 0 && gone(state.hover)) state.hover = -1;
            if (state.pinned >= 0 && gone(state.pinned)) state.pinned = -1;
        }
        // Which folded clades hide their leaves depends on how many leaves are shown.
        if (state.collapsedCount) foldedLeaves();
        state.current = -1;
        TV.fitView();
        if (anchor >= 0) {
            const node = model.leafNode[anchor];
            const limit = TV.limits();
            const sx = clamp(view.sx, limit.sxMin, limit.sxMax);
            const sy = state.layout.uniform ? sx : clamp(view.sy, limit.syMin, limit.syMax);
            state.view = { sx, sy, ox: at[0] - state.layout.x[node] * sx, oy: at[1] - state.layout.y[node] * sy };
            state.fitted = false;
            keepInView();
        }
        TV.minimapChanged();
        TV.requestDraw();
        return true;
    };

    // Zoom by factors fx and fy about the pixel (px, py). A layout with one scale takes the one factor that is not 1.
    TV.zoomAbout = function (px, py, fx, fy) {
        if (!state.layout) return;
        if (state.layout.uniform) fx = fy = fx !== 1 ? fx : fy;
        const view = state.view;
        const limit = TV.limits();
        const sx = clamp(view.sx * fx, limit.sxMin, limit.sxMax);
        const sy = state.layout.uniform ? sx : clamp(view.sy * fy, limit.syMin, limit.syMax);
        view.ox = px - (px - view.ox) / view.sx * sx;
        view.oy = py - (py - view.oy) / view.sy * sy;
        view.sx = sx;
        view.sy = sy;
        state.fitted = false;
        keepInView();
        TV.requestDraw();
    };

    TV.pan = function (dx, dy) {
        if (!state.layout) return;
        state.view.ox += dx;
        state.view.oy += dy;
        state.fitted = false;
        keepInView();
        TV.requestDraw();
    };

    // Bring node i's clade, with the branch that leads to it, to fill the view.
    TV.zoomToNode = function (i) {
        const { model, layout } = state;
        if (!model || !(i >= 0 && i < model.nodeCount) || (layout.live && !layout.live[i])) return;
        if (model.childCount[i] === 0) {
            TV.focusLeaf(model.leafOrdinal[i]);
            return;
        }
        const width = TV.canvas.clientWidth;
        const height = TV.canvas.clientHeight;
        const limit = TV.limits();
        const boxes = layout.boxes;
        const room = { left: 24, right: TV.RULER_WIDTH + 24, top: 24, bottom: 24 };
        const x0 = boxes.x0[i];
        const y0 = boxes.y0[i];
        if (layout.uniform) {
            const spanX = Math.max(boxes.x1[i] - x0, 1e-9);
            const spanY = Math.max(boxes.y1[i] - y0, 1e-9);
            const labelRoom = Math.min(160, width * 0.12);
            const scale = clamp(Math.min((width - 2 * room.left - 2 * labelRoom) / spanX, (height - room.top - room.bottom) / spanY),
                                limit.sxMin, limit.sxMax);
            state.view = {
                sx: scale, sy: scale,
                ox: width / 2 - (x0 + boxes.x1[i]) / 2 * scale,
                oy: height / 2 - (y0 + boxes.y1[i]) / 2 * scale,
            };
        } else {
            const rows = boxes.y1[i] - y0;
            const sy = clamp((height - room.top - room.bottom) / rows, limit.syMin, limit.syMax);
            const labelRoom = sy >= TV.LABEL_PX ? Math.min(300, width * 0.3) : 0;
            const span = Math.max(layout.reach[i] - x0, layout.width * 1e-3, 1e-9);
            const sx = clamp((width - room.left - room.right - labelRoom) / span, limit.sxMin, limit.sxMax);
            state.view = {
                sx,
                sy,
                ox: room.left - x0 * sx,
                oy: room.top + (height - room.top - room.bottom - rows * sy) / 2 - y0 * sy,
            };
        }
        state.fitted = false;
        keepInView();
        TV.requestDraw();
    };

    // How many leaves have their tips in the view.
    TV.leavesInView = function () {
        const { model, layout, view } = state;
        if (!model || !layout || !TV.canvas) return 0;
        const width = TV.canvas.clientWidth;
        const height = TV.canvas.clientHeight;
        let count = 0;
        for (let k = 0; k < model.leafCount; k++) {
            const node = model.leafNode[k];
            if (layout.live && !layout.live[node]) continue;
            const px = view.ox + layout.x[node] * view.sx;
            const py = view.oy + layout.y[node] * view.sy;
            if (px >= 0 && px <= width && py >= 0 && py <= height) count++;
        }
        return count;
    };

    // Put leaf number k in the middle of the view, where its name can be read: a rectangular tree at a row tall enough,
    // the others in the clade of a few leaves round it, and then in until a few dozen leaves are in view. A leaf
    // inside a folded clade opens the clade.
    TV.focusLeaf = function (k) {
        const { model, layout, view } = state;
        if (!model || !TV.leafIsDrawn(k)) return;
        const node = model.leafNode[k];
        TV.expandToShow(node);
        if (layout.uniform) {
            if (model.nodeCount === 1) {
                TV.fitView();
                return;
            }
            let around = model.parent[node];
            // The leaves that are drawn: a clade with most of its leaves hidden is smaller than it was.
            const drawn = (a) => layout.shown ? layout.shown[a] : TV.leavesUnder(model, a);
            while (around >= 0 && drawn(around) < 16 && model.parent[around] >= 0) around = model.parent[around];
            TV.zoomToNode(around >= 0 ? around : model.root);
            // A clade of sixteen leaves can reach across the whole tree, and its leaves still be specks.
            if (TV.leavesInView() > READABLE_LEAVES) {
                TV.centerOn(layout.x[node], layout.y[node]);
                for (let step = 0; step < 80 && TV.leavesInView() > READABLE_LEAVES; step++) {
                    const before = state.view.sx;
                    TV.zoomAbout(TV.canvas.clientWidth / 2, TV.canvas.clientHeight / 2, 1.4, 1.4);
                    if (state.view.sx === before) break;
                }
            }
            return;
        }
        const limit = TV.limits();
        view.sy = clamp(Math.max(view.sy, 16), limit.syMin, limit.syMax);
        view.oy = TV.canvas.clientHeight / 2 - layout.y[node] * view.sy;
        const tip = view.ox + layout.x[node] * view.sx;
        if (tip < 40 || tip > TV.canvas.clientWidth - 300) {
            view.ox = TV.canvas.clientWidth * 0.5 - layout.x[node] * view.sx;
        }
        state.fitted = false;
        keepInView();
        TV.requestDraw();
    };

    // Move the view so that the rows at the fraction `fraction` (0 to 1) of a rectangular tree are in its middle: the
    // ruler's jump.
    TV.jumpToFraction = function (fraction) {
        if (!state.layout || state.layout.kind !== "rectangular") return;
        const view = state.view;
        view.oy = TV.canvas.clientHeight / 2 - clamp(fraction, 0, 1) * state.layout.height * view.sy;
        state.fitted = false;
        keepInView();
        TV.requestDraw();
    };

    // Move the view so that the point (x, y) of the layout is in the middle of it: the overview's jump.
    TV.centerOn = function (x, y) {
        if (!state.layout) return;
        const view = state.view;
        view.ox = TV.canvas.clientWidth / 2 - x * view.sx;
        view.oy = TV.canvas.clientHeight / 2 - y * view.sy;
        state.fitted = false;
        keepInView();
        TV.requestDraw();
    };

    // Move the view the least that puts node i's point inside it, a margin in from its edges; a node in view leaves the
    // view where it is. A rectangular tree keeps more room at the right, for the names and the clade that grow there,
    // and the ruler: the room focusLeaf keeps.
    TV.bringIntoView = function (i) {
        const { layout, view } = state;
        if (!layout || !TV.canvas || i < 0) return;
        const width = TV.canvas.clientWidth;
        const height = TV.canvas.clientHeight;
        const margin = 40;
        const right = width - (layout.kind === "rectangular" ? TV.RULER_WIDTH + Math.min(300, width * 0.3) : margin);
        const bottom = height - margin;
        const px = view.ox + layout.x[i] * view.sx;
        const py = view.oy + layout.y[i] * view.sy;
        const dx = px < margin ? margin - px : px > right ? right - px : 0;
        const dy = py < margin ? margin - py : py > bottom ? bottom - py : 0;
        if (dx || dy) TV.pan(dx, dy);
    };

    // ---- Folding clades up ----------------------------------------------------------------------------------

    // Which leaves are inside a folded clade, from the clades folded.
    function foldedLeaves() {
        const { model, collapsed, layout } = state;
        const difference = new Int32Array(model.leafCount + 1);
        let count = 0;
        state.foldVersion++;
        for (let i = 0; i < model.nodeCount; i++) {
            if (!collapsed[i]) continue;
            count++;
            // A fold with one leaf left to show is drawn as the leaf: it hides nothing.
            if (layout && layout.shown && layout.shown[i] < 2) continue;
            difference[model.firstLeaf[i]]++;
            difference[model.lastLeaf[i] + 1]--;
        }
        const hidden = new Uint8Array(model.leafCount);
        let inside = 0;
        for (let k = 0; k < model.leafCount; k++) {
            inside += difference[k];
            hidden[k] = inside > 0 ? 1 : 0;
        }
        state.collapsedCount = count;
        state.leafHidden = count ? hidden : null;
    }

    // Forget what is folded: the model is a new one.
    TV.resetFolds = function () {
        state.collapsed = state.model ? new Uint8Array(state.model.nodeCount) : null;
        state.collapsedCount = 0;
        state.leafHidden = null;
        state.foldVersion++;
    };

    // The node that a pass-through point of the layout stands for: the first node below it that is a clade (or a leaf).
    // The stretch of branch through a chain of such points belongs to that node. Any other node is its own. Kept for each
    // layout and set of folds, so that the pointer costs one lookup a node.
    TV.cladeBelow = function (i) {
        const { model, layout, collapsed } = state;
        if (!layout || !layout.through || !TV.isThrough(layout, collapsed, i)) return i;
        let cache = state.belowCache;
        if (!cache || cache.layout !== layout || cache.collapsed !== collapsed || cache.version !== state.foldVersion) {
            cache = state.belowCache = { layout, collapsed, version: state.foldVersion, below: new Int32Array(model.nodeCount).fill(-1) };
        }
        const below = cache.below;
        const chain = [];
        let j = i;
        for (;;) {
            if (below[j] >= 0) { j = below[j]; break; }
            if (!TV.isThrough(layout, collapsed, j)) break;
            chain.push(j);
            j = layout.liveChild[j];
        }
        for (const p of chain) below[p] = j;
        return j;
    };

    // Whether node d is inside the clade of node i (its own subtree is the block of nodes that ends at i).
    TV.isInside = function (d, i) {
        return d < i && d > i - state.model.size[i];
    };

    // ---- The tree as the keys walk it ----------------------------------------------------------------------
    //
    // The keys walk the tree that is drawn: a pass-through point is no node of it (its stretch belongs to the clade or
    // leaf below it), a node the Viewer hides is not there, and a folded clade has no children to go to.

    // The clade drawn above node i: the first of its ancestors that is not a pass-through point; -1 above the top.
    TV.shownParent = function (i) {
        const { model, layout, collapsed } = state;
        for (let a = model.parent[i]; a >= 0; a = model.parent[a]) if (!TV.isThrough(layout, collapsed, a)) return a;
        return -1;
    };

    // The children drawn below node i, in order: none for a leaf or a folded clade.
    TV.shownChildren = function (i) {
        const { model, layout, collapsed } = state;
        if (model.childCount[i] === 0 || TV.foldedNow(layout, collapsed, i)) return [];
        const live = layout.live;
        const children = [];
        for (let k = model.childStart[i]; k < model.childStart[i + 1]; k++) {
            const child = model.childList[k];
            if (!live || live[child]) children.push(TV.cladeBelow(child));
        }
        return children;
    };

    // The node drawn nearest the middle of the view: what is looked at, where a walk with the keys starts. A node inside
    // a folded clade is not drawn, and is not found.
    TV.nodeAtMiddle = function () {
        const { model, layout, view, collapsed } = state;
        if (!model || !layout || !TV.canvas) return -1;
        const cx = TV.canvas.clientWidth / 2;
        const cy = TV.canvas.clientHeight / 2;
        const live = layout.live;
        let best = -1;
        let nearest = Infinity;
        const stack = [model.root];
        while (stack.length) {
            const i = stack.pop();
            if (!TV.isThrough(layout, collapsed, i)) {
                const distance = Math.hypot(view.ox + layout.x[i] * view.sx - cx, view.oy + layout.y[i] * view.sy - cy);
                if (distance < nearest) { nearest = distance; best = i; }
            }
            if (TV.foldedNow(layout, collapsed, i)) continue;
            for (let k = model.childStart[i]; k < model.childStart[i + 1]; k++) if (!live || live[model.childList[k]]) stack.push(model.childList[k]);
        }
        return best;
    };

    // Where a step ("parent", "child", "previous" or "next") from node i goes: the clade above it, its first child, or
    // the child before or after it of the clade above. -1 where there is none, as at the root, a leaf, or the last child.
    TV.walkFrom = function (i, step) {
        if (step === "parent") return TV.shownParent(i);
        if (step === "child") {
            const children = TV.shownChildren(i);
            return children.length ? children[0] : -1;
        }
        const parent = TV.shownParent(i);
        if (parent < 0) return -1;
        const siblings = TV.shownChildren(parent);
        const at = siblings.indexOf(i);
        const to = at < 0 ? -1 : at + (step === "next" ? 1 : -1);
        return to >= 0 && to < siblings.length ? siblings[to] : -1;
    };

    // Fold clade i up into one shape, or open it again. The root has no clade to fold. Returns whether it changed.
    TV.toggleFold = function (i) {
        const { model } = state;
        if (!model || i < 0 || i === model.root || model.childCount[i] === 0) return false;
        if (state.layout && state.layout.through && TV.isThrough(state.layout, state.collapsed, i)) return false;
        state.collapsed[i] = state.collapsed[i] ? 0 : 1;
        foldedLeaves();
        // What was selected or pointed at inside a clade that is now one shape is the shape.
        if (state.collapsed[i]) {
            if (state.pinned >= 0 && TV.isInside(state.pinned, i)) state.pinned = i;
            if (state.hover >= 0 && TV.isInside(state.hover, i)) state.hover = i;
        }
        TV.minimapChanged();
        TV.requestDraw();
        if (TV.onFoldsChanged) TV.onFoldsChanged();
        return true;
    };

    TV.openAll = function () {
        if (!state.model || !state.collapsedCount) return false;
        state.collapsed.fill(0);
        foldedLeaves();
        TV.minimapChanged();
        TV.requestDraw();
        if (TV.onFoldsChanged) TV.onFoldsChanged();
        return true;
    };

    // Fold a batch of internal clades (ignoring root, leaves, already-folded clades and pass-through points).
    TV.foldNodes = function (nodes) {
        const { model } = state;
        if (!model || !state.collapsed || !nodes || !nodes.length) return 0;
        let changed = 0;
        for (let idx = 0; idx < nodes.length; idx++) {
            const i = nodes[idx];
            if (i < 0 || i === model.root || model.childCount[i] === 0 || state.collapsed[i]) continue;
            if (state.layout && state.layout.through && TV.isThrough(state.layout, state.collapsed, i)) continue;
            state.collapsed[i] = 1;
            changed++;
            if (state.pinned >= 0 && TV.isInside(state.pinned, i)) state.pinned = i;
            if (state.hover >= 0 && TV.isInside(state.hover, i)) state.hover = i;
        }
        if (!changed) return 0;
        foldedLeaves();
        TV.minimapChanged();
        TV.requestDraw();
        if (TV.onFoldsChanged) TV.onFoldsChanged();
        return changed;
    };

    // Open every folded clade that holds node d, so that it can be seen. Returns whether any was.
    TV.expandToShow = function (d) {
        const { model } = state;
        if (!model || !state.collapsedCount) return false;
        let opened = false;
        for (let a = model.parent[d]; a >= 0; a = model.parent[a]) {
            // A fold drawn as its one leaf is no shape to open: it is kept for when more is shown.
            if (state.collapsed[a] && TV.foldedNow(state.layout, state.collapsed, a)) {
                state.collapsed[a] = 0;
                opened = true;
            }
        }
        if (opened) {
            foldedLeaves();
            TV.minimapChanged();
            if (TV.onFoldsChanged) TV.onFoldsChanged();
        }
        return opened;
    };

    // ---- Drawing, a frame at a time --------------------------------------------------------------------------

    let drawQueued = false;

    // A person's gesture (the wheel, a drag, the keys) moves the view: names are not drawn until it has rested for
    // TV.IDLE_MS, when a frame with them follows. The page's own jumps (search, focus, fit) are not gestures.
    let movingTimer = 0;
    function markMoving() {
        state.moving = true;
        clearTimeout(movingTimer);
        movingTimer = setTimeout(() => { state.moving = false; TV.requestDraw(); }, TV.IDLE_MS);
    }

    // The box being drawn with the right button, or null: where the press was (px, py: canvas pixels; tx, ty: the same
    // place in the layout, so that the box's first corner stays on that place of the tree while the view moves), the
    // pointer now (x, y), whether Shift is down, and whether the pointer has moved far enough to make it a box.
    let boxDrag = null;
    // How far, in CSS pixels, the pointer must move from the press for a right press to be a box, not a click.
    const BOX_DISTANCE_PX = 5;

    // The box with its first corner on the tree and the other at the pointer, in canvas pixels.
    function boxRect(box) {
        const v = state.view;
        const ax = v.ox + box.tx * v.sx;
        const ay = v.oy + box.ty * v.sy;
        return { left: Math.min(ax, box.x), top: Math.min(ay, box.y), right: Math.max(ax, box.x), bottom: Math.max(ay, box.y) };
    }

    // The leaves in the box now, in tree order (TV.leavesInBox).
    function boxLeaves(box) {
        const rect = boxRect(box);
        return TV.leavesInBox(state, rect.left, rect.top, rect.right, rect.bottom);
    }

    // The scene the drawing is given: the state, whose view and layout are the ones in use. While a box is open, the
    // selection it will make takes the network's place: the leaves in it, or with Shift the network's selection with
    // those toggled; the nodes next to the selection are not marked. Worked out for each frame drawn.
    function sceneNow() {
        if (!boxDrag || !boxDrag.open || !state.layout || !state.model) return state;
        const inside = boxLeaves(boxDrag);
        // The selection the box started from, not the network's now: the network's follows the box (see below).
        const leaves = boxDrag.shift ? TV.toggleLeaves(boxDrag.base, inside) : inside;
        // The network's selection follows the box while the button is down: the Viewer is told when what is in the
        // box changed, at most once for each frame drawn.
        if (!boxDrag.gesture) boxDrag.gesture = TV.newGesture();
        TV.gestureUpdate(boxDrag.gesture, inside, boxDrag.shift);
        const selection = {
            leaves, connected: new Int32Array(0), clade: TV.smallestClade(state.model, leaves),
            focus: state.selection.focus, count: leaves.length,
        };
        return Object.assign({}, state, { selection, box: boxRect(boxDrag) });
    }

    // Where the scale bar begins, in canvas pixels: beside the overview map while the map is shown, and lifted above
    // the zoom control when the zoom HUD is visible. The map's right edge is measured when needed and after resize.
    let mapRight = null;
    TV.placeScaleBar = function () {
        mapRight = null;
    };
    function scaleBarX() {
        const map = document.getElementById("minimap");
        if (!map || map.hidden) return 20;
        if (mapRight === null) mapRight = map.offsetLeft + map.offsetWidth;
        return mapRight + 20;
    }
    function scaleBarY(height) {
        const hud = document.getElementById("zoom-hud");
        if (!hud || hud.hidden) return height - 20;
        const hudH = hud.offsetHeight || 34;
        return height - 12 - hudH - 16;
    }

    TV.drawNow = function () {
        drawQueued = false;
        if (!TV.canvas) return null;
        if (!state.palette) state.palette = TV.readPalette();
        state.scaleBarX = scaleBarX();
        state.scaleBarY = scaleBarY(TV.canvas.clientHeight);
        TV.lastStats = TV.drawTree(TV.canvas, sceneNow());
        if (TV.drawMinimap) TV.drawMinimap();
        if (TV.syncZoomControls) TV.syncZoomControls();
        if (TV.refreshImageCard) TV.refreshImageCard();
        return TV.lastStats;
    };

    // Draw at the next frame, or after a moment where frames do not come (a page behind others).
    TV.requestDraw = function () {
        if (drawQueued) return;
        drawQueued = true;
        requestAnimationFrame(() => { if (drawQueued && !document.hidden) TV.drawNow(); });
        setTimeout(() => { if (drawQueued && !document.hidden) TV.drawNow(); }, 100);
    };

    // Draw now, unless the page is behind others: then what changed is drawn once when it is seen again. For what the
    // Viewer sends (a tree, its colours, the card that says why there is no tree), which can come at any time.
    TV.drawIfSeen = function () {
        if (!document.hidden) return TV.drawNow();
        drawQueued = true;
        return null;
    };

    // A page behind others draws nothing; what changed meanwhile is drawn once when it is seen again.
    document.addEventListener("visibilitychange", () => {
        if (!document.hidden && drawQueued) TV.drawNow();
    });

    // Tell the overview that what it draws of the tree changed (the layout, the folds, the matches, the theme).
    TV.minimapChanged = function () {
        if (TV.invalidateMinimap) TV.invalidateMinimap();
    };

    // The selection the network has (or its click focus) changed: draw it, and let the page say so.
    TV.selectionChanged = function () {
        TV.minimapChanged();
        TV.requestDraw();
        if (TV.onSelectionChanged) TV.onSelectionChanged();
    };

    // ---- What is under the pointer ---------------------------------------------------------------------------

    const measure = document.createElement("canvas").getContext("2d");

    // The width in pixels of a leaf's name at the size the page draws it in.
    function nameWidth(text, size) {
        measure.font = Math.min(13, Math.max(9, size * 0.8)).toFixed(1) + "px " + (state.palette ? state.palette.font : "sans-serif");
        return measure.measureText(text.length > TV.MAX_LABEL_CHARACTERS ? text.slice(0, TV.MAX_LABEL_CHARACTERS) : text).width;
    }

    // Pixels from the point (px, py) to the segment (x0, y0)-(x1, y1).
    function segmentDistance(px, py, x0, y0, x1, y1) {
        const dx = x1 - x0;
        const dy = y1 - y0;
        const squared = dx * dx + dy * dy;
        const t = squared > 0 ? clamp(((px - x0) * dx + (py - y0) * dy) / squared, 0, 1) : 0;
        return Math.hypot(px - (x0 + t * dx), py - (y0 + t * dy));
    }

    // Pixels from the point to the arc about (cx, cy) of radius r, from angle a0 to a1 (a0 <= a1, less than a turn apart).
    function arcDistance(px, py, cx, cy, r, a0, a1) {
        const dx = px - cx;
        const dy = py - cy;
        const turn = (((Math.atan2(dy, dx) - a0) % TWO_PI) + TWO_PI) % TWO_PI;
        if (turn <= a1 - a0) return Math.abs(Math.hypot(dx, dy) - r);
        return Math.min(Math.hypot(px - (cx + r * Math.cos(a0)), py - (cy + r * Math.sin(a0))),
                        Math.hypot(px - (cx + r * Math.cos(a1)), py - (cy + r * Math.sin(a1))));
    }

    // Pixels from the point to a wedge (layout.wedge's out): 0 inside it.
    function wedgeDistance(out, px, py, view) {
        if (out[0] === 0) {
            const ax = view.ox + out[1] * view.sx, ay = view.oy + out[2] * view.sy;
            const bx = view.ox + out[3] * view.sx, by = view.oy + out[4] * view.sy;
            const cx = view.ox + out[5] * view.sx, cy = view.oy + out[6] * view.sy;
            const side = (x0, y0, x1, y1) => (px - x1) * (y0 - y1) - (x0 - x1) * (py - y1);
            const d1 = side(ax, ay, bx, by);
            const d2 = side(bx, by, cx, cy);
            const d3 = side(cx, cy, ax, ay);
            if (!((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0))) return 0;
            return Math.min(segmentDistance(px, py, ax, ay, bx, by), segmentDistance(px, py, bx, by, cx, cy),
                            segmentDistance(px, py, cx, cy, ax, ay));
        }
        // A slice: between the radius of its point and its own radius, and between its two angles, about the centre of its arc.
        const cx = view.ox + out[3] * view.sx;
        const cy = view.oy + out[4] * view.sy;
        const radius = out[5] * view.sx;
        const dx = px - cx;
        const dy = py - cy;
        const r = Math.hypot(dx, dy);
        const apexR = Math.hypot(view.ox + out[1] * view.sx - cx, view.oy + out[2] * view.sy - cy);
        const across = r > radius ? r - radius : r < apexR ? apexR - r : 0;
        const turn = (((Math.atan2(dy, dx) - out[6]) % TWO_PI) + TWO_PI) % TWO_PI;
        const span = out[7] - out[6];
        const along = turn <= span || r < 1 ? 0 : r * Math.min(turn - span, TWO_PI - turn);
        return Math.hypot(across, along);
    }

    // Whether the last frame, or the view, has room to name the leaves.
    function namesShown() {
        const { layout, view } = state;
        if (layout.kind === "rectangular") return view.sy >= TV.LABEL_PX;
        if (layout.kind === "circular") return TV.leafDetail(layout, view, 0).labels;
        return !!(TV.lastStats && TV.lastStats.labels > 0);
    }

    // The node at the pixel (px, py) and which part of it is there, or null: { node, part } with part "leaf" (its
    // branch, dot or name), "branch", "connector" (the line that joins a clade's children), "clade" (a clade drawn as
    // one shape), or "handle" (the square that folds a clade up or opens it). Goes down only into the clades whose box
    // holds the point, and takes the nearest line. A pass-through point (a node left with one child while nodes are hidden)
    // is no clade: the stretch of branch through it belongs to the first clade or leaf below it, which is what is found there.
    TV.hitTest = function (px, py) {
        const { model, layout, view, collapsed } = state;
        if (!model || !layout) return null;
        const boxes = layout.boxes;
        const live = layout.live;
        const throughNodes = layout.through;
        const rectangular = layout.kind === "rectangular";
        const named = namesShown();
        // Whether there is room for dots and names: a row or a slot says it, an unrooted tree has the last frame's word.
        const detail = layout.kind === "unrooted"
            ? { dots: !!(TV.lastStats && TV.lastStats.dots > 0), labels: named, size: 14 }
            : TV.leafDetail(layout, view, 0);
        const pad = named ? 520 : 0;
        const out = new Float64Array(8);
        const stemOut = new Float64Array(8);
        let best = null;
        let bestDistance = HIT_PX + 1e-9;
        const offer = (node, part, distance) => {
            if (distance < bestDistance || (distance === bestDistance && best === null)) {
                best = { node, part };
                bestDistance = distance;
            }
        };

        const stack = [model.root];
        while (stack.length) {
            const i = stack.pop();
            const left = view.ox + boxes.x0[i] * view.sx;
            const right = view.ox + boxes.x1[i] * view.sx;
            const top = view.oy + boxes.y0[i] * view.sy;
            const bottom = view.oy + boxes.y1[i] * view.sy;
            // Names reach out of the box: right of a rectangular one, any side of the others.
            if (px < left - HIT_PX - (rectangular ? 0 : pad) || px > right + HIT_PX + pad
                || py < top - HIT_PX - (rectangular ? 0 : pad) || py > bottom + HIT_PX + (rectangular ? 0 : pad)) continue;
            layout.stem(i, stemOut);
            const x0 = view.ox + stemOut[0] * view.sx;
            const y0 = view.oy + stemOut[1] * view.sy;
            const x = view.ox + stemOut[2] * view.sx;
            const y = view.oy + stemOut[3] * view.sy;

            if (model.childCount[i] === 0) {
                // A leaf: its branch (a rectangular row is as tall as its row), its dot, and its name.
                if (rectangular) {
                    const tolerance = Math.max(HIT_PX, view.sy / 2);
                    if (Math.abs(py - y) <= tolerance && px >= x0 - HIT_PX && px <= x + HIT_PX) offer(i, "leaf", Math.abs(py - y) * HIT_PX / tolerance);
                } else {
                    offer(i, "leaf", segmentDistance(px, py, x0, y0, x, y));
                }
                if (detail.dots && Math.hypot(px - x, py - y) <= HIT_PX) offer(i, "leaf", 0);
                if (named) {
                    const text = model.labels[model.leafOrdinal[i]];
                    const width = nameWidth(text, detail.size);
                    const offset = Math.min(3.2, Math.max(1.1, detail.size * 0.25)) + 4;
                    const half = Math.max(HIT_PX, Math.min(13, Math.max(9, detail.size * 0.8)) / 2 + 2);
                    let hit = false;
                    if (rectangular) {
                        hit = Math.abs(py - y) <= Math.max(HIT_PX, view.sy / 2) && px >= x && px <= x + offset + width;
                    } else {
                        // Along the leaf's own direction in a circular tree, level in an unrooted one.
                        const direction = layout.kind === "circular" ? layout.angle[i] : Math.atan2(y - y0, x - x0);
                        if (layout.kind === "circular") {
                            const along = (px - x) * Math.cos(direction) + (py - y) * Math.sin(direction);
                            const across = -(px - x) * Math.sin(direction) + (py - y) * Math.cos(direction);
                            hit = along >= 0 && along <= offset + width && Math.abs(across) <= half;
                        } else {
                            const toTheLeft = Math.cos(direction) < 0;
                            hit = Math.abs(py - y) <= half && (toTheLeft ? px >= x - offset - width && px <= x : px >= x && px <= x + offset + width);
                        }
                    }
                    if (hit) offer(i, "leaf", 0);
                }
                continue;
            }

            // A pass-through point offers what it has to its owner: the first clade or leaf below it.
            const through = throughNodes && TV.isThrough(layout, collapsed, i);
            const owner = through ? TV.cladeBelow(i) : i;
            const ownerIsLeaf = model.childCount[owner] === 0;

            // The clade drawn as one shape (folded up, or too small to be more): the shape, and a handle to open it.
            const folded = !through && TV.foldedNow(layout, collapsed, i);
            if (folded || layout.tiny(i, view.sx, view.sy, TV.COLLAPSE_PX)) {
                layout.wedge(i, out);
                offer(owner, ownerIsLeaf ? "leaf" : "clade", wedgeDistance(out, px, py, view));
                if (folded && Math.abs(px - x) <= TV.HANDLE_PX / 2 + 1 && Math.abs(py - y) <= TV.HANDLE_PX / 2 + 1) offer(i, "handle", -1);
                offer(owner, ownerIsLeaf ? "leaf" : "branch", segmentDistance(px, py, x0, y0, x, y));
                continue;
            }

            offer(owner, ownerIsLeaf ? "leaf" : "branch", segmentDistance(px, py, x0, y0, x, y));
            layout.join(i, out);
            if (out[0] === 1) {
                offer(i, "connector", segmentDistance(px, py, view.ox + out[1] * view.sx, view.oy + out[2] * view.sy,
                                                      view.ox + out[3] * view.sx, view.oy + out[4] * view.sy));
            } else if (out[0] === 2) {
                offer(i, "connector", arcDistance(px, py, view.ox, view.oy, out[1] * view.sx, out[2], out[3]));
            }
            // The square of a clade shows for the one that is hovered or selected, and is a target only then.
            if (!through && (i === state.hover || i === state.pinned) && i !== model.root && Math.max(right - left, bottom - top) >= TV.HANDLE_CLADE_PX
                && Math.abs(px - x) <= TV.HANDLE_PX / 2 + 1 && Math.abs(py - y) <= TV.HANDLE_PX / 2 + 1) offer(i, "handle", -1);
            for (let k = model.childStart[i]; k < model.childStart[i + 1]; k++) if (!live || live[model.childList[k]]) stack.push(model.childList[k]);
        }
        return best;
    };

    // ---- What to say about a node ----------------------------------------------------------------------------

    function formatLength(value) {
        return String(Number(value.toPrecision(4)));
    }

    // The lines of text that describe node i: { title, lines }. Every header is the file's text, shown as text.
    // What to call a colour of the network: its #rrggbb. What a colour means is the legend's to say, from the Viewer's colour key.
    TV.classLabel = function (cls) {
        return TV.classHex(state.colors, cls);
    };

    TV.describeNode = function (i) {
        const { model } = state;
        const lines = [];
        let title;
        if (model.childCount[i] === 0) {
            const leaf = model.leafOrdinal[i];
            title = model.labels[leaf];
            lines.push(model.viewerNode[leaf] >= 0 ? t("A node of this network") : t("Not a node of this network"));
            if (TV.matchesIn(state.selection.leaves, leaf, leaf) > 0) lines.push(t("Selected in the network"));
            else if (TV.matchesIn(state.selection.connected, leaf, leaf) > 0) lines.push(t("Next to a selected node of the network"));
            const clusters = state.colors && state.colors.cluster;
            if (clusters && model.viewerNode[leaf] >= 0 && clusters[model.viewerNode[leaf]] >= 0) {
                lines.push(t("Cluster: {id}", { id: clusters[model.viewerNode[leaf]] }));
            }
        } else {
            // While leaves are left out, a clade is the leaves that are shown, and those left out are told apart: hidden in
            // the network, or (while the Unmatched leaves button is off) not nodes of it.
            const layout = state.layout;
            const all = TV.leavesUnder(model, i);
            const count = layout && layout.shown ? layout.shown[i] : all;
            const unmatched = state.unmatchedOut ? all - TV.shownUnder(model, i) : 0;
            const hidden = all - count - unmatched;
            const cladeName = model.cladeNames ? model.cladeNames.get(i) : "";
            title = cladeName || (i === model.root ? t("The root of the tree") : t("A clade"));
            // The number is the node's, which a command names: select #clade:N#.
            lines.push(t("Clade {number}", { number: i }));
            lines.push(t("Leaves in this clade: {count}", { count: count.toLocaleString() }));
            lines.push(t("Of them in this network: {count}", { count: (TV.shownUnder(model, i) - hidden).toLocaleString() }));
            if (hidden > 0) lines.push(t("Hidden in the network: {count}", { count: hidden.toLocaleString() }));
            if (unmatched > 0) lines.push(t("Not in this network, left out: {count}", { count: unmatched.toLocaleString() }));
            if (model.source === "uploaded" && TV.nodeSupports) {
                const supports = TV.nodeSupports(model, i);
                if (supports.length === 1) {
                    const s = supports[0];
                    const shown = s.scale === 1 ? s.text + "%" : s.text;
                    lines.push(s.name === "Support"
                        ? t("Support: {value}", { value: shown })
                        : t("Support ({name}): {value}", { name: s.name, value: shown }));
                } else if (supports.length > 1) {
                    lines.push(t("Support: {values}", { values: supports.map((s) => s.name + " " + s.text).join(" · ") }));
                }
            } else if (model.support[i] >= 0) {
                lines.push(model.source === "uploaded"
                    ? t("Support: {percent}%", { percent: model.support[i] })
                    : t("Stable in {percent}% of the replicate trees", { percent: model.support[i] }));
            }
            const selected = TV.matchesIn(state.selection.leaves, model.firstLeaf[i], model.lastLeaf[i]);
            if (selected > 0) lines.push(t("Selected in the network: {count}", { count: selected.toLocaleString() }));
            const next = TV.matchesIn(state.selection.connected, model.firstLeaf[i], model.lastLeaf[i]);
            if (next > 0) lines.push(t("Next to a selected node of the network: {count}", { count: next.toLocaleString() }));
            const said = state.colors ? TV.cladeSays(state.colors, model, i) : null;
            if (said) {
                const percent = Math.round(said.share * 100);
                // A leaf the colour key labels is named by the key; any other colour by its #rrggbb.
                if (said.group && said.group.row) {
                    lines.push(t("Colour of {percent}% of its leaves: {layer}: {label}",
                                 { percent, layer: said.group.layer.title, label: said.group.row.label }));
                } else if (said.group) {
                    lines.push(t("{layer}: {low} to {high} across {percent}% of its leaves",
                                 { layer: said.group.layer.title, low: formatLength(said.low), high: formatLength(said.high), percent }));
                } else {
                    lines.push(t("Colour of {percent}% of its leaves: {colour}", { percent, colour: TV.classLabel(said.cls) }));
                }
            }
            if (TV.foldedNow(state.layout, state.collapsed, i)) lines.push(t("Folded up: click it to open it"));
        }
        if (model.score) {
            // A tree of the network's scores: a branch point is where groups first share an edge, and its height is that
            // edge's score; a branch's length is no more than the scores it spans, so it is not said.
            if (model.childCount[i] > 0) {
                const forest = model.threshold && model.threshold.forest && i === model.root;
                if (forest) lines.push(t("{count} groups share no kept edge", { count: model.threshold.groups.toLocaleString() }));
                else lines.push(t("Groups join at score {score}", { score: formatLength(model.score[i]) }));
            }
        } else if (model.hasLengths && i !== model.root) {
            lines.push(t("Branch length: {length}", { length: formatLength(model.length[i]) }));
            if (model.rootDistance && model.parent[i] !== model.root) {
                lines.push(t("Distance from root: {distance}", { distance: formatLength(model.rootDistance[i]) }));
            }
        }
        // Imported node/branch annotations (capped neatly for the hover tooltip).
        if (model.attributes && model.attributes.length) {
            let shown = 0;
            let extra = 0;
            for (const attr of model.attributes) {
                const value = attr.textAt(i);
                if (!value) continue;
                if (shown < 8) {
                    lines.push(t("{key}: {value}", { key: attr.key, value }));
                    shown++;
                } else {
                    extra++;
                }
            }
            if (extra > 0) lines.push(t("... and {count} more", { count: extra.toLocaleString() }));
        }
        return { title, lines };
    };

    // ---- The tooltip -----------------------------------------------------------------------------------------

    TV.showTooltip = function (tooltip, px, py, node, part) {
        const description = TV.describeNode(node);
        tooltip.replaceChildren();
        const name = document.createElement("div");
        name.className = "name";
        name.textContent = description.title;
        tooltip.appendChild(name);
        const lines = part === "handle"
            ? [TV.foldedNow(state.layout, state.collapsed, node) ? t("Click to open this clade") : t("Click to fold this clade up"), ...description.lines]
            : description.lines;
        for (const text of lines) {
            const line = document.createElement("div");
            line.className = "line";
            line.textContent = text;
            tooltip.appendChild(line);
        }
        tooltip.style.display = "block";
        const stage = tooltip.parentElement;
        const left = px + 16 + tooltip.offsetWidth > stage.clientWidth ? px - 16 - tooltip.offsetWidth : px + 16;
        const top = py + 18 + tooltip.offsetHeight > stage.clientHeight ? py - 18 - tooltip.offsetHeight : py + 18;
        tooltip.style.left = Math.max(4, left) + "px";
        tooltip.style.top = Math.max(4, top) + "px";
    };

    TV.hideTooltip = function (tooltip) {
        tooltip.style.display = "none";
    };

    // ---- Search ----------------------------------------------------------------------------------------------

    // Find the leaves (and internal clade names or key:value annotations) matching `query`, in any case, or equal when
    // in double quotes. Returns total match count; leaves go into state.matches and clades into state.cladeMatches.
    TV.runSearch = function (query) {
        const { model } = state;
        const text = query.trim();
        state.query = text;
        state.current = -1;
        TV.minimapChanged();
        if (!model || !text) {
            state.matches = new Int32Array(0);
            state.cladeMatches = new Int32Array(0);
            return 0;
        }
        const live = state.layout ? state.layout.live : null;
        const here = (k) => !live || live[model.leafNode[k]] === 1;
        const nodeHere = (node) => !live || live[node] === 1;
        const foundLeaves = [];
        const foundClades = [];
        const quoted = text.length >= 2 && text[0] === "\"" && text[text.length - 1] === "\"";

        // Key:value attribute search (e.g. "D:Y" or "country:Canada") when the prefix matches an imported attribute key.
        const colon = !quoted ? text.indexOf(":") : -1;
        let attrMatched = null;
        if (colon > 0 && model.attributes && model.attributes.length) {
            const keyLower = text.slice(0, colon).trim().toLowerCase();
            attrMatched = model.attributes.find((attr) => attr.key.toLowerCase() === keyLower) || null;
        }
        if (attrMatched) {
            const rhs = text.slice(colon + 1).trim();
            const exactRhs = rhs.length >= 2 && rhs[0] === "\"" && rhs[rhs.length - 1] === "\"" ? rhs.slice(1, -1) : null;
            const needle = (exactRhs !== null ? exactRhs : rhs).toLowerCase();
            for (let i = 0; i < model.nodeCount; i++) {
                if (!nodeHere(i)) continue;
                const val = attrMatched.textAt(i);
                if (!val) continue;
                const hit = exactRhs !== null ? val === exactRhs : (needle === "" || val.toLowerCase().includes(needle));
                if (!hit) continue;
                if (model.childCount[i] === 0) foundLeaves.push(model.leafOrdinal[i]);
                else foundClades.push(i);
            }
            foundLeaves.sort((a, b) => a - b);
            state.matches = Int32Array.from(foundLeaves);
            state.cladeMatches = Int32Array.from(foundClades);
            return foundLeaves.length + foundClades.length;
        }

        if (quoted) {
            const exact = text.slice(1, -1);
            for (let k = 0; k < model.leafCount; k++) if (model.labels[k] === exact && here(k)) foundLeaves.push(k);
            if (model.cladeNames) {
                model.cladeNames.forEach((name, node) => { if (name === exact && nodeHere(node)) foundClades.push(node); });
            }
        } else {
            if (!model.lowerLabels) model.lowerLabels = model.labels.map((label) => label.toLowerCase());
            const needle = text.toLowerCase();
            for (let k = 0; k < model.leafCount; k++) if (model.lowerLabels[k].includes(needle) && here(k)) foundLeaves.push(k);
            if (model.cladeNames) {
                model.cladeNames.forEach((name, node) => { if (name.toLowerCase().includes(needle) && nodeHere(node)) foundClades.push(node); });
            }
        }
        foundClades.sort((a, b) => a - b);
        state.matches = Int32Array.from(foundLeaves);
        state.cladeMatches = Int32Array.from(foundClades);
        return foundLeaves.length + foundClades.length;
    };

    // Go to the next (delta 1) or previous (delta -1) match (leaves first, then matching clades), round the ends,
    // and bring it into view. Returns its place among the matches, from 0, or -1 when there are none.
    TV.stepMatch = function (delta) {
        const leafCount = state.matches.length;
        const cladeCount = state.cladeMatches ? state.cladeMatches.length : 0;
        const count = leafCount + cladeCount;
        if (!count) return -1;
        state.current = (state.current + delta + count) % count;
        if (state.current < leafCount) {
            TV.focusLeaf(state.matches[state.current]);
        } else {
            const clade = state.cladeMatches[state.current - leafCount];
            TV.expandToShow(clade);
            TV.zoomToNode(clade);
            state.pinned = clade;
            if (TV.onPinNode) TV.onPinNode(clade);
            TV.requestDraw();
        }
        return state.current;
    };

    // ---- The gestures ----------------------------------------------------------------------------------------

    // The hint at the foot of the page.
    TV.hintText = function () {
        if (state.layout && state.layout.uniform) {
            return t("Wheel: zoom. Drag: move. Double-click a clade: zoom to it. Click its square to fold it up. Right-click or right-drag: select in the network.");
        }
        return t("Wheel: zoom the rows. Shift+wheel: zoom the width. Drag: move. Double-click a clade: zoom to it. Click its square to fold it up. Right-click or right-drag: select in the network.");
    };

    // The arrow keys walk the tree with Ctrl held. macOS keeps Ctrl and the arrows for its own desktops, so there the
    // Option key walks it too; elsewhere Alt and the left and right arrows are the browser's Back and Forward.
    const MAC = /Mac/.test(navigator.platform || "");
    const WALK_KEYS = { ArrowLeft: "parent", ArrowRight: "child", ArrowUp: "previous", ArrowDown: "next" };

    function walkModifier(event) {
        if (event.shiftKey || event.metaKey) return false;
        return (event.ctrlKey && !event.altKey) || (MAC && event.altKey && !event.ctrlKey);
    }

    // What the keys do on the drawing: the canvas's description, which the hint at the foot of the page shows while
    // the drawing has the keyboard.
    TV.keyText = function () {
        const modifier = MAC ? "Option" : "Ctrl";
        if (state.layout && state.layout.uniform) {
            return t("Arrow keys: move. + and -: zoom. Home: show the whole tree. Enter: pin the search match, or the node in the middle. {modifier}+Left and Right: go to the parent and the first child; {modifier}+Up and Down: to the previous and next sibling. Z: zoom to the pinned node. S: select it in the network (with nothing pinned, clear the selection); Shift+S: add or remove it. C: fold it up or open it. Esc: let it go.", { modifier });
        }
        return t("Arrow keys: move. + and -: zoom the rows; [ and ]: the width. Home: show the whole tree. Enter: pin the search match, or the node in the middle. {modifier}+Left and Right: go to the parent and the first child; {modifier}+Up and Down: to the previous and next sibling. Z: zoom to the pinned node. S: select it in the network (with nothing pinned, clear the selection); Shift+S: add or remove it. C: fold it up or open it. Esc: let it go.", { modifier });
    };

    // Attach the page's pointer, wheel and key handling to the canvas. `ui` holds what the page does in answer:
    // tooltip (the element), onPin(node, options) to say what the status line shows (options.click: a click that takes the click focus off;
    // options.key: a key pinned it, and the keys may go on walking).
    TV.attachNavigation = function (canvas, ui) {
        TV.onPinNode = ui.onPin;
        let drag = null;
        let hoverPoint = null;
        let hoverQueued = false;

        const local = (event) => {
            const rect = canvas.getBoundingClientRect();
            return [event.clientX - rect.left, event.clientY - rect.top];
        };
        const inRuler = (px) => state.layout && state.layout.kind === "rectangular" && px >= canvas.clientWidth - TV.RULER_WIDTH;

        // Esc puts the hover tooltip away, and it stays away until the pointer moves again.
        let tooltipDismissed = false;
        document.addEventListener("keydown", (event) => {
            if (event.key !== "Escape") return;
            tooltipDismissed = true;
            TV.hideTooltip(ui.tooltip);
        });

        function updateHover() {
            hoverQueued = false;
            if (!hoverPoint || drag || boxDrag) return;
            const hit = TV.hitTest(hoverPoint[0], hoverPoint[1]);
            const node = hit ? hit.node : -1;
            canvas.classList.toggle("pointing", !!hit);
            if (hit && !tooltipDismissed) TV.showTooltip(ui.tooltip, hoverPoint[0], hoverPoint[1], node, hit.part); else TV.hideTooltip(ui.tooltip);
            if (node !== state.hover) {
                state.hover = node;
                TV.requestDraw();
            }
        }

        canvas.addEventListener("wheel", (event) => {
            event.preventDefault();
            const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 400 : 1;
            const amount = (event.shiftKey ? event.deltaX || event.deltaY : event.deltaY) * unit;
            const factor = Math.exp(-amount * 0.0015);
            const [px, py] = local(event);
            markMoving();
            if (event.ctrlKey || event.metaKey) TV.zoomAbout(px, py, factor, factor);
            else if (event.shiftKey) TV.zoomAbout(px, py, factor, 1);
            else TV.zoomAbout(px, py, 1, factor);
            TV.hideTooltip(ui.tooltip);
        }, { passive: false });

        canvas.addEventListener("pointerdown", (event) => {
            if (!state.layout) return;
            if (event.button === 2) {
                pressBox(event);
                return;
            }
            if (event.button !== 0 || boxDrag) return;
            const [px, py] = local(event);
            // A pointer that is gone already cannot be captured; the drag goes on without it.
            try { canvas.setPointerCapture(event.pointerId); } catch (error) {}
            drag = { x: px, y: py, moved: false, ruler: inRuler(px) };
            TV.hideTooltip(ui.tooltip);
            if (drag.ruler) TV.jumpToFraction(py / canvas.clientHeight);
            canvas.classList.add("dragging");
            canvas.focus({ preventScroll: true });
        });

        canvas.addEventListener("pointermove", (event) => {
            const [px, py] = local(event);
            if (boxDrag) {
                moveBox(event, px, py);
                return;
            }
            if (drag) {
                if (drag.ruler) {
                    TV.jumpToFraction(py / canvas.clientHeight);
                    return;
                }
                if (Math.abs(px - drag.x) + Math.abs(py - drag.y) > 3) drag.moved = true;
                if (drag.moved) {
                    markMoving();
                    TV.pan(px - drag.x, py - drag.y);
                }
                drag.x = px;
                drag.y = py;
                return;
            }
            hoverPoint = [px, py];
            tooltipDismissed = false;
            if (!hoverQueued) {
                hoverQueued = true;
                requestAnimationFrame(updateHover);
                setTimeout(() => { if (hoverQueued && !document.hidden) updateHover(); }, 100);
            }
        });

        function endDrag(event) {
            if (!drag) return;
            const wasClick = !drag.moved && !drag.ruler;
            drag = null;
            canvas.classList.remove("dragging");
            try { canvas.releasePointerCapture(event.pointerId); } catch (error) {}
            if (!wasClick) return;
            const [px, py] = local(event);
            const hit = TV.hitTest(px, py);
            // A square folds its clade up, and a folded clade opens when it is clicked.
            if (hit && (hit.part === "handle" || (hit.part === "clade" && TV.foldedNow(state.layout, state.collapsed, hit.node)))) {
                TV.toggleFold(hit.node);
                hoverPoint = [px, py];
                TV.hideTooltip(ui.tooltip);
                ui.onPin(state.pinned);
                return;
            }
            state.pinned = hit && hit.node !== state.pinned ? hit.node : -1;
            ui.onPin(state.pinned, { click: true });
            TV.requestDraw();
        }
        canvas.addEventListener("pointerup", (event) => {
            if (boxDrag && event.pointerId === boxDrag.id) releaseBox(event); else endDrag(event);
        });
        canvas.addEventListener("pointercancel", (event) => {
            if (boxDrag && event.pointerId === boxDrag.id) cancelBox(); else endDrag(event);
        });
        canvas.addEventListener("lostpointercapture", (event) => {
            if (boxDrag && event.pointerId === boxDrag.id) cancelBox();
        });

        canvas.addEventListener("pointerleave", () => {
            hoverPoint = null;
            TV.hideTooltip(ui.tooltip);
            canvas.classList.remove("pointing");
            if (state.hover !== -1) {
                state.hover = -1;
                TV.requestDraw();
            }
        });

        // The right button selects, as in the network. A right press unpins, as a right press in the network takes the
        // click's focus off: the summary line resets, and the Viewer's focus goes. Then a click (the pointer moves less
        // than a few pixels) selects the clade or leaf under it, with Shift toggles it, and on empty canvas clears the
        // selection (with Shift, changes nothing); and a drag draws a box that selects the leaves whose tips are in it:
        // those leaves replace the network's selection, with Shift they are toggled in it, and Esc takes the box back.
        // While the box is open the tree shows the selection it makes, and the network's follows the box as it changes
        // (TV.gestureUpdate); letting the button go sends the final leaves, Esc has the Viewer put its selection back.
        // The press is the pointer's own, not the contextmenu event, which comes at the press on some systems
        // and at the release on others; the browser's menu stays shut.
        function pressBox(event) {
            if (drag) return;
            if (boxDrag) cancelBox();
            const [px, py] = local(event);
            if (inRuler(px)) return;
            const view = state.view;
            try { canvas.setPointerCapture(event.pointerId); } catch (error) {}
            boxDrag = {
                id: event.pointerId, px, py, x: px, y: py, shift: event.shiftKey, open: false,
                tx: (px - view.ox) / view.sx, ty: (py - view.oy) / view.sy,
            };
            state.pinned = -1;
            ui.onPin(-1, { click: true });
            TV.hideTooltip(ui.tooltip);
            canvas.focus({ preventScroll: true });
            TV.requestDraw();
        }

        function moveBox(event, px, py) {
            if (event.pointerId !== boxDrag.id) return;
            boxDrag.x = px;
            boxDrag.y = py;
            boxDrag.shift = event.shiftKey;
            if (!boxDrag.open && Math.hypot(px - boxDrag.px, py - boxDrag.py) >= BOX_DISTANCE_PX) {
                boxDrag.open = true;
                boxDrag.base = state.selection.leaves;
            }
            if (boxDrag.open) TV.requestDraw();
        }

        function closeBox(event) {
            const box = boxDrag;
            boxDrag = null;
            try { canvas.releasePointerCapture(event ? event.pointerId : box.id); } catch (error) {}
            TV.requestDraw();
            return box;
        }

        // Esc, a cancelled pointer or a lost capture: the box goes, the Viewer puts its selection back if it was
        // following the box, and the unpin stays.
        function cancelBox() {
            const box = closeBox();
            if (box && box.gesture) TV.gestureCancel(box.gesture);
        }

        function releaseBox(event) {
            const [px, py] = local(event);
            boxDrag.x = px;
            boxDrag.y = py;
            boxDrag.shift = event.shiftKey;
            const live = state.layout && state.model;
            const leaves = live && boxDrag.open ? boxLeaves(boxDrag) : null;
            const box = closeBox(event);
            if (!live) return;
            if (leaves) {
                // The Viewer has followed the box: the end closes the gesture with the final leaves.
                if (box.gesture && box.gesture.sent) TV.gestureEnd(box.gesture, leaves, box.shift, box.base);
                else if (!box.shift) TV.selectLeaves(leaves, "replace");
                else if (leaves.length) TV.selectLeaves(leaves, "toggle");
                return;
            }
            const hit = TV.hitTest(box.px, box.py);
            if (hit) TV.selectClade(hit.node, box.shift ? "toggle" : "replace");
            else if (!box.shift) TV.clearNetworkSelection();
        }

        canvas.addEventListener("contextmenu", (event) => event.preventDefault());

        canvas.addEventListener("dblclick", (event) => {
            if (!state.layout) return;
            const [px, py] = local(event);
            if (inRuler(px)) return;
            const hit = TV.hitTest(px, py);
            if (hit && hit.part === "handle") return;
            if (hit) TV.zoomToNode(hit.node); else TV.fitView();
        });

        // ---- The keys that do what the pointer does to a node ------------------------------------------------
        //
        // The keys pin a node as a click does, and say what it is in the status line (ui.onPin with key: true, which
        // the page says a moment after the keys stop): Enter pins the search's match, or else what is pinned stays,
        // or else the node nearest the middle of the view; Ctrl and an arrow walk the pin through the tree; Z zooms to
        // the pinned node as a double-click does; S selects it in the network as a right-click does (Shift toggles it),
        // and with nothing pinned clears the network's selection as a right-click on empty canvas does. The view
        // moves as little as it can to keep the pinned node in it.
        function pinByKey(node) {
            if (node < 0) return false;
            state.pinned = node;
            TV.bringIntoView(node);
            ui.onPin(node, { click: true, key: true });
            TV.requestDraw();
            return true;
        }

        function pinWithEnter() {
            const { model } = state;
            const current = state.current >= 0 && state.current < state.matches.length ? state.matches[state.current] : -1;
            if (current >= 0 && TV.leafIsDrawn(current)) {
                // A clade folded up since the search went to the match is opened again to show it.
                const node = model.leafNode[current];
                TV.expandToShow(node);
                return pinByKey(node);
            }
            return pinByKey(state.pinned >= 0 ? state.pinned : TV.nodeAtMiddle());
        }

        function walk(step) {
            if (state.pinned < 0) return pinByKey(TV.nodeAtMiddle());
            return pinByKey(TV.walkFrom(state.pinned, step));
        }

        function selectByKey(shift) {
            if (state.pinned >= 0) TV.selectClade(state.pinned, shift ? "toggle" : "replace");
            else if (!shift) TV.clearNetworkSelection();
        }

        canvas.addEventListener("keydown", (event) => {
            if (event.key === "Escape" && boxDrag) {
                cancelBox();
                event.preventDefault();
                return;
            }
            if (!state.layout) return;
            if (WALK_KEYS[event.key] && walkModifier(event)) {
                if (!boxDrag) walk(WALK_KEYS[event.key]);
                event.preventDefault();
                return;
            }
            if (event.ctrlKey || event.altKey || event.metaKey) return;
            const width = canvas.clientWidth;
            const height = canvas.clientHeight;
            const step = event.shiftKey ? 400 : 80;
            let handled = true;
            if ("ArrowLeft ArrowRight ArrowUp ArrowDown + = - _ [ ]".split(" ").includes(event.key)) markMoving();
            switch (event.key) {
                case "ArrowLeft": TV.pan(step, 0); break;
                case "ArrowRight": TV.pan(-step, 0); break;
                case "ArrowUp": TV.pan(0, step); break;
                case "ArrowDown": TV.pan(0, -step); break;
                case "+": case "=": TV.zoomAbout(width / 2, height / 2, 1, 1.25); break;
                case "-": case "_": TV.zoomAbout(width / 2, height / 2, 1, 0.8); break;
                case "]": TV.zoomAbout(width / 2, height / 2, 1.25, 1); break;
                case "[": TV.zoomAbout(width / 2, height / 2, 0.8, 1); break;
                case "Home": case "0": TV.fitView(); break;
                case "c": case "C":
                    handled = state.pinned >= 0 && TV.toggleFold(state.pinned);
                    // What the pinned clade says changes with its fold, as after a click on its square.
                    if (handled) ui.onPin(state.pinned);
                    break;
                case "Enter": handled = pinWithEnter(); break;
                case "z": case "Z":
                    handled = state.pinned >= 0;
                    if (handled) TV.zoomToNode(state.pinned);
                    break;
                case "s": case "S": selectByKey(event.shiftKey); break;
                case "Escape":
                    // A card that is open is closed first (the page's own Esc handler, on the document); this Esc is the next one.
                    if (TV.openCardId && TV.openCardId()) {
                        handled = false;
                        break;
                    }
                    state.pinned = -1;
                    ui.onPin(-1);
                    TV.requestDraw();
                    break;
                default: handled = false;
            }
            if (handled) event.preventDefault();
        });
    };
})(window.TreeView);
