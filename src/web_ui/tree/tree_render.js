/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tree View's drawing: a tree (tree_model.js) in a layout (tree_layout.js) on a canvas, in the page's theme.
 *
 * Only what is in view is visited. A clade that comes out smaller than a few pixels, or that a person has
 * collapsed, is drawn as one shape (a wedge) however many leaves it holds, so what a frame costs follows what can
 * be seen, not the size of the tree. Lines are batched into one path per style, and a leaf is marked with a dot,
 * then named, only when there is room for it. One traversal (paintTree) draws every layout, for the page and for
 * the overview map alike: the layout says how a node's lines run (layout.stem, layout.join, layout.wedge).
 *
 * A view maps the layout's units to pixels: screen x = ox + x * sx, screen y = oy + y * sy. A rectangular layout
 * keeps its two scales apart, as a long tree zooms in its rows far more than in its width; the others have one.
 */
window.TreeView = window.TreeView || {};

(function (TV) {
    "use strict";

    // A clade smaller than this many pixels is one shape; a rectangular row or a circular slot this tall gets a dot,
    // and one this tall its name.
    TV.COLLAPSE_PX = 3;
    TV.DOT_PX = 4;
    TV.LABEL_PX = 12;
    // The width of the strip at the right edge that shows where the view is in the whole rectangular tree, and the matches.
    TV.RULER_WIDTH = 14;
    // A name is cut here, whatever its length.
    TV.MAX_LABEL_CHARACTERS = 160;
    // The most leaves an unrooted tree dots, and names, at once: it has no row to say whether there is room.
    TV.UNROOTED_DOTS = 2500;
    TV.UNROOTED_LABELS = 150;
    // How far from a leaf the name of one can reach: a clade that far outside the view can still show names in it.
    const LABEL_REACH_PX = 520;
    // The size, in pixels, of the square that folds a clade up, and of the smallest clade that has one. A square is
    // shown for a clade that is folded, hovered or selected, not for every clade at once.
    TV.HANDLE_PX = 9;
    TV.HANDLE_CLADE_PX = 12;
    // A split's stability is drawn as a dot on a clade this many pixels across or more, and on no more than this
    // many clades in a frame, so that it shows only where there is room.
    TV.SUPPORT_CLADE_PX = 28;
    TV.SUPPORT_MAX = 4000;
    TV.SUPPORT_RADIUS = 3.5;
    // The most branch/node text labels placed in a single frame after screen-space collision avoidance.
    TV.BRANCH_LABEL_MAX = 600;
    // Caps on specialized visual overlays per frame so 44k–250k leaf trees remain fast.
    TV.HPD_MAX = 4000;
    TV.SHAPE_MAX = 4000;
    // The outline of the selected clade is dashed unless the clade is wider than this many pixels.
    TV.DASH_LIMIT_PX = 6000;
    // The least contrast (WCAG's ratio) between the plain colour and the page that the tree draws it in: the colour
    // is the Viewer's to choose, and one that is the page's own background would draw nothing. Graphics need 3.
    TV.MIN_CONTRAST = 3;
    // How long, in milliseconds, the view must rest after a wheel, drag or key gesture before names are drawn again.
    TV.IDLE_MS = 160;
    // The widest stroke, in device pixels, that strokeLines draws as hairlines.
    const HAIR_MAX_DEVICE_PX = 3.5;
    // The scale bar is a round length that comes out at most this many pixels long.
    TV.SCALE_BAR_PX = 120;

    // The frame being drawn: the device pixel ratio its lines are snapped to and made of, and whether it is pixels at
    // all (an SVG has none to snap to, and draws each line once, where it is). TV.drawScene sets both for the frame it
    // draws; between frames they are the window's.
    let frameRatio = null;
    let framePixels = true;
    const ratioNow = () => frameRatio || window.devicePixelRatio || 1;

    // A path to add lines to: a Path2D for a canvas, or the context's own kind where it makes paths of its own (the
    // SVG writer of tree_image.js, which must read them back).
    TV.newPath = (ctx) => (ctx && ctx.newPath ? ctx.newPath() : new Path2D());

    // Stroke `path` in the context's line width. Skia draws a stroke of one device pixel or less on the GPU as an
    // anti-aliased hairline, and a wider one through its general path renderer, which for a big path falls back to the
    // CPU (about 125 ms for a screenful of lines at a device pixel ratio of 2, where 1 CSS pixel is 2 device pixels).
    // A line of 2 or 3 device pixels is made of one-pixel lines instead, moved by half its excess width to the left,
    // right, up and down (and once not moved for the widest), so that its width comes out the same whatever its direction.
    function strokeLines(ctx, path) {
        const width = ctx.lineWidth;
        const ratio = ratioNow();
        const device = width * ratio;
        if (!framePixels || device <= 1.05 || device > HAIR_MAX_DEVICE_PX) {
            ctx.stroke(path);
            return;
        }
        const r = (device - 1) / 2 / ratio;
        const moves = device > 2.5 ? [[-r, 0], [r, 0], [0, -r], [0, r], [0, 0]] : [[-r, 0], [r, 0], [0, -r], [0, r]];
        ctx.lineWidth = 1 / ratio;
        for (const [dx, dy] of moves) {
            ctx.translate(dx, dy);
            ctx.stroke(path);
            ctx.translate(-dx, -dy);
        }
        ctx.lineWidth = width;
    }

    // The red, green and blue (0 to 255) of a CSS colour, as the canvas reads it.
    const reader = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    TV.rgbOf = function (css) {
        reader.clearRect(0, 0, 1, 1);
        reader.fillStyle = "#000000";
        reader.fillStyle = css;
        reader.fillRect(0, 0, 1, 1);
        return Array.from(reader.getImageData(0, 0, 1, 1).data.slice(0, 3));
    };

    // A colour between two CSS colours, as an opaque CSS colour: `share` of the first. Drawing a colour that is mixed
    // already, where a see-through one would be laid on the background, is far cheaper to draw.
    TV.mixColors = function (first, second, share) {
        const a = TV.rgbOf(first);
        const b = TV.rgbOf(second);
        return "rgb(" + a.map((value, k) => Math.round(value * share + b[k] * (1 - share))).join(", ") + ")";
    };

    // The luminance of an sRGB colour (red, green, blue 0 to 255), and the contrast ratio of two CSS colours.
    function luminance(rgb) {
        const [r, g, b] = rgb.map((value) => {
            const c = value / 255;
            return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
        });
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    TV.contrast = function (first, second) {
        const a = luminance(TV.rgbOf(first));
        const b = luminance(TV.rgbOf(second));
        return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    };

    // The colour the plain nodes are drawn in on this page: the network's own, unless that is too near the page's
    // background to be seen, and then moved toward the page's text colour until it can be. Kept for the colours and
    // theme in hand.
    TV.plainInk = function (colors, palette) {
        const key = palette.background + "|" + palette.label;
        if (colors.plainInk && colors.plainInk.key === key) return colors.plainInk.css;
        let css = colors.css[TV.PLAIN_CLASS];
        for (let step = 1; step <= 10 && TV.contrast(css, palette.background) < TV.MIN_CONTRAST; step++) {
            css = TV.mixColors(palette.label, colors.css[TV.PLAIN_CLASS], step / 10);
        }
        colors.plainInk = { key, css };
        return css;
    };

    // The colour of a class on the page: the plain colour as plainInk makes it, the others as they are.
    TV.inkOf = function (colors, palette, cls) {
        return cls === TV.PLAIN_CLASS ? TV.plainInk(colors, palette) : colors.css[cls];
    };

    // The colours the canvas draws in, read from the page's theme (its custom properties) so that light, dark and
    // the Viewer's theme colour all apply.
    TV.readPalette = function () {
        const style = getComputedStyle(document.documentElement);
        const get = (name, fallback) => style.getPropertyValue(name).trim() || fallback;
        const background = get("--bg-card", "#ffffff");
        const branch = get("--text-secondary", "#52525b");
        return {
            // The line a tiny clade is drawn as, and the fill of a folded one: the branch colour, thinned out.
            mark: TV.mixColors(branch, background, 0.55),
            wedge: TV.mixColors(branch, background, 0.3),
            background: get("--bg-card", "#ffffff"),
            branch: get("--text-secondary", "#52525b"),
            faded: get("--text-disabled", "#a1a1aa"),
            label: get("--text-primary", "#09090b"),
            accent: get("--accent", "#5b5bd6"),
            selection: get("--selection", "rgba(91, 91, 214, 0.1)"),
            // What the search and the legend mark is drawn in the theme colour. The nodes the network has selected, and
            // those next to them, are drawn in the Viewer's colours for them (TV.markColors), which it sends.
            match: get("--accent", "#5b5bd6"),
            // How stable a split is, five steps from pale to the accent colour.
            support: [0.2, 0.4, 0.6, 0.8, 1].map((share) => TV.mixColors(get("--accent", "#5b5bd6"), background, share)),
            matchSoft: get("--selection", "rgba(91, 91, 214, 0.1)"),
            ruler: get("--bg-muted", "#f4f4f5"),
            thumb: get("--scroll-hover", "#a1a1aa"),
            font: get("--font-family", "sans-serif"),
        };
    };

    // The colours the selected nodes (selected) and their neighbours (connected) are drawn in: the Viewer's, as it sent
    // them (scene.marks), and until it has, the text colour.
    TV.markColors = function (scene) {
        const marks = scene.marks;
        return {
            selected: marks ? marks.selected : scene.palette.label,
            connected: marks ? marks.connected : scene.palette.label,
        };
    };

    // Give the canvas one pixel per device pixel, and return its size in CSS pixels and the ratio.
    TV.sizeCanvas = function (canvas) {
        const ratio = window.devicePixelRatio || 1;
        const width = Math.max(1, Math.floor(canvas.clientWidth));
        const height = Math.max(1, Math.floor(canvas.clientHeight));
        const wanted = [Math.round(width * ratio), Math.round(height * ratio)];
        if (canvas.width !== wanted[0] || canvas.height !== wanted[1]) {
            canvas.width = wanted[0];
            canvas.height = wanted[1];
        }
        return { width, height, ratio };
    };

    const scratch = new Float64Array(8);

    // The pixel position of node i's own point (x, y), where its branch begins (x0, y0), and the box round its subtree
    // (left, top, right, bottom). For a rectangular layout `reach` is where its farthest leaf is.
    TV.nodePixels = function (scene, i) {
        const { layout, view } = scene;
        const boxes = layout.boxes;
        layout.stem(i, scratch);
        return {
            x: view.ox + scratch[2] * view.sx,
            y: view.oy + scratch[3] * view.sy,
            x0: view.ox + scratch[0] * view.sx,
            y0: view.oy + scratch[1] * view.sy,
            reach: view.ox + (layout.kind === "rectangular" ? layout.reach[i] : boxes.x1[i]) * view.sx,
            left: view.ox + boxes.x0[i] * view.sx,
            right: view.ox + boxes.x1[i] * view.sx,
            top: view.oy + boxes.y0[i] * view.sy,
            bottom: view.oy + boxes.y1[i] * view.sy,
        };
    };

    function shortened(text) {
        return text.length > TV.MAX_LABEL_CHARACTERS ? text.slice(0, TV.MAX_LABEL_CHARACTERS - 1) + "…" : text;
    }

    TV.shortenedName = shortened;

    // The first index of the sorted array `values` whose value is at least `bound`.
    function lowerBound(values, bound) {
        let low = 0;
        let high = values.length;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (values[middle] < bound) low = middle + 1; else high = middle;
        }
        return low;
    }

    // How many of the sorted leaf numbers `matches` are in the range [first, last].
    TV.matchesIn = function (matches, first, last) {
        return matches && matches.length ? lowerBound(matches, last + 1) - lowerBound(matches, first) : 0;
    };

    // Whether there is room to mark each leaf with a dot, and to name it: { dots, labels, size } for a layout in a view
    // with `leafCount` leaves drawn on their own. A rectangular row says it by its height; a circular tree by the arc
    // that a leaf has at its farthest, and an unrooted one the same (its leaves are as far as that, or nearer, and
    // none lie closer to each other than their slice of the circle there), and by how many are to be marked or named.
    // When `fullTree` is true (entire-tree figure export), unrooted dot/label detail follows the zoom threshold alone
    // rather than interactive viewport leaf counts so the export matches what is visible on screen at that zoom.
    TV.leafDetail = function (layout, view, leafCount, fullTree) {
        if (layout.kind === "rectangular") {
            return { dots: view.sy >= TV.DOT_PX, labels: view.sy >= TV.LABEL_PX, size: view.sy };
        }
        if (layout.kind === "circular") {
            const slot = layout.reach[layout.reach.length - 1] * layout.slot * view.sx;
            return { dots: slot >= TV.DOT_PX, labels: slot >= TV.LABEL_PX, size: slot };
        }
        const slot = layout.far[layout.far.length - 1] * layout.slot * view.sx;
        if (fullTree) {
            return { dots: slot >= TV.DOT_PX, labels: slot >= TV.LABEL_PX, size: 14 };
        }
        return { dots: slot >= TV.DOT_PX && leafCount <= TV.UNROOTED_DOTS, labels: slot >= TV.LABEL_PX && leafCount <= TV.UNROOTED_LABELS, size: 14 };
    };

    // A rectangular tree is all horizontal and vertical lines, and a line that falls on the middle of a pixel row
    // draws many times faster than one that is spread over two (60 times, measured, where there is no GPU), so its
    // coordinates are put on the middle of the device pixel they fall in. Every line of the page goes through the
    // same function, so those that meet still meet. The other layouts have lines at every angle, which cannot be.
    TV.snapFor = function (layout) {
        if (layout.kind !== "rectangular" || !framePixels) return null;
        const ratio = ratioNow();
        return (value) => (Math.floor(value * ratio) + 0.5) / ratio;
    };

    // The rectangle that a line must touch to be worth adding to a path: the canvas and a margin round it. A visited
    // clade's own line can lie far outside it (the clade is visited for its box, which is bigger than its line, in a
    // circular or unrooted tree), and a path with thousands of lines nobody sees costs where there is no GPU.
    let drawW = Infinity;
    let drawH = Infinity;
    const DRAW_MARGIN = 8;

    function offScreen(x0, y0, x1, y1) {
        return (x0 < -DRAW_MARGIN && x1 < -DRAW_MARGIN) || (x0 > drawW + DRAW_MARGIN && x1 > drawW + DRAW_MARGIN)
            || (y0 < -DRAW_MARGIN && y1 < -DRAW_MARGIN) || (y0 > drawH + DRAW_MARGIN && y1 > drawH + DRAW_MARGIN);
    }

    function addStem(path, out, view, snap) {
        let x0 = view.ox + out[0] * view.sx, y0 = view.oy + out[1] * view.sy;
        let x1 = view.ox + out[2] * view.sx, y1 = view.oy + out[3] * view.sy;
        if (offScreen(x0, y0, x1, y1)) return;
        if (snap) { x0 = snap(x0); y0 = snap(y0); x1 = snap(x1); y1 = snap(y1); }
        path.moveTo(x0, y0);
        path.lineTo(x1, y1);
    }

    // The join of node i's children, in a path (an arc is about the origin, which the view puts at (ox, oy)).
    function addJoin(path, out, view, snap) {
        if (out[0] === 1) {
            let x0 = view.ox + out[1] * view.sx, y0 = view.oy + out[2] * view.sy;
            let x1 = view.ox + out[3] * view.sx, y1 = view.oy + out[4] * view.sy;
            if (offScreen(x0, y0, x1, y1)) return;
            if (snap) { x0 = snap(x0); y0 = snap(y0); x1 = snap(x1); y1 = snap(y1); }
            path.moveTo(x0, y0);
            path.lineTo(x1, y1);
        } else if (out[0] === 2) {
            // A circle that is all outside the canvas, or all round it, has no arc in view.
            const radius = out[1] * view.sx;
            const near = Math.hypot(Math.max(-view.ox, 0, view.ox - drawW), Math.max(-view.oy, 0, view.oy - drawH));
            const far = Math.hypot(Math.max(view.ox, drawW - view.ox), Math.max(view.oy, drawH - view.oy));
            if (radius + DRAW_MARGIN < near || radius - DRAW_MARGIN > far) return;
            path.moveTo(view.ox + out[1] * Math.cos(out[2]) * view.sx, view.oy + out[1] * Math.sin(out[2]) * view.sy);
            path.arc(view.ox, view.oy, radius, out[2], out[3]);
        }
    }

    // The shape of a collapsed clade, as a closed path.
    function addWedge(path, out, view) {
        if (out[0] === 0) {
            path.moveTo(view.ox + out[1] * view.sx, view.oy + out[2] * view.sy);
            path.lineTo(view.ox + out[3] * view.sx, view.oy + out[4] * view.sy);
            path.lineTo(view.ox + out[5] * view.sx, view.oy + out[6] * view.sy);
        } else {
            const radius = out[5] * view.sx;
            const cx = view.ox + out[3] * view.sx;
            const cy = view.oy + out[4] * view.sy;
            path.moveTo(view.ox + out[1] * view.sx, view.oy + out[2] * view.sy);
            path.lineTo(cx + radius * Math.cos(out[6]), cy + radius * Math.sin(out[6]));
            path.arc(cx, cy, radius, out[6], out[7]);
        }
        path.closePath();
    }
    TV.addWedge = addWedge;

    // The bar that shows what colours a folded clade holds: along the far edge of its wedge, one piece for each of
    // its colours, as long as the share of the clade's leaves that have it. `paths` holds a path for each colour.
    function addMixBar(ctx, paths, out, view, mix) {
        let at = 0;
        for (const [cls, share] of mix.parts) {
            let path = paths.get(cls);
            if (!path) paths.set(cls, path = TV.newPath(ctx));
            const from = at;
            const to = Math.min(1, at + share);
            at = to;
            if (out[0] === 0) {
                // A triangle: its far edge runs from one corner to the other.
                const x0 = view.ox + out[3] * view.sx, y0 = view.oy + out[4] * view.sy;
                const x1 = view.ox + out[5] * view.sx, y1 = view.oy + out[6] * view.sy;
                path.moveTo(x0 + (x1 - x0) * from, y0 + (y1 - y0) * from);
                path.lineTo(x0 + (x1 - x0) * to, y0 + (y1 - y0) * to);
            } else {
                // A slice: its far edge is the arc, a little inside it so that the bar is not half outside the wedge.
                const cx = view.ox + out[3] * view.sx, cy = view.oy + out[4] * view.sy;
                const radius = Math.max(0, out[5] * view.sx - 2);
                const a = out[6] + (out[7] - out[6]) * from, b = out[6] + (out[7] - out[6]) * to;
                path.moveTo(cx + radius * Math.cos(a), cy + radius * Math.sin(a));
                path.arc(cx, cy, radius, a, b);
            }
        }
    }

    // The colour a folded clade is filled with when most of its leaves have one: that colour, washed out into the
    // background, as an opaque colour (cheaper to draw than a see-through one). Kept for the colours and theme in hand.
    function tintOf(colors, palette, cls) {
        const key = palette.background + "|" + cls;
        if (!colors.tints) colors.tints = new Map();
        let tint = colors.tints.get(key);
        if (tint === undefined) colors.tints.set(key, tint = TV.mixColors(colors.css[cls], palette.background, 0.45));
        return tint;
    }

    // Draw the tree of scene on the context, which is `width` x `height` CSS pixels: the lines, the shapes of the
    // collapsed and the tiny, and the dots, handles and names that have room. scene: { model, layout, view, palette,
    // collapsed, matches }. mini is true for the overview map, which draws only the shapes of the tree. fullTree is
    // true for entire-tree image exports so per-frame interactive caps do not clip annotations across a tall figure.
    // allBranches is true when exporting without automatic tiny-clade collapsing (manually folded clades stay folded).
    // Returns what was drawn: { visited, bars, collapsed, labels, dots, handles }, and in `pieces` what callers add.
    TV.paintTree = function (ctx, scene, width, height, mini, fullTree, allBranches) {
        const { model, layout, view, palette, collapsed } = scene;
        const stats = {
            visited: 0, bars: 0, collapsed: 0, labels: 0, dots: 0, handles: 0, supports: 0,
            branchLabels: 0, hpdBars: 0, nodeShapes: 0, styledWidths: 0, weakBranches: 0,
        };
        const { sx, sy, ox, oy } = view;
        const boxes = layout.boxes;
        const { parent, childCount, childStart, childList, firstLeaf, lastLeaf, leafOrdinal, viewerNode } = model;
        const margin = 8;
        const rectangular = layout.kind === "rectangular";
        const supportMax = fullTree ? 200000 : TV.SUPPORT_MAX;
        const hpdMax = fullTree ? 200000 : TV.HPD_MAX;
        const shapeMax = fullTree ? 200000 : TV.SHAPE_MAX;
        const branchLabelMax = fullTree ? 50000 : TV.BRANCH_LABEL_MAX;
        const labelsPossible = !mini && (rectangular ? view.sy >= TV.LABEL_PX : layout.kind === "circular"
            ? TV.leafDetail(layout, view, 0, fullTree).labels : true);
        // Names reach out of a leaf: to the right of a rectangular tree, to any side of the others.
        const padOut = labelsPossible ? LABEL_REACH_PX : 0;
        const padLeft = padOut;
        const padRight = rectangular ? 0 : padOut;
        const limit = mini ? 2 : TV.COLLAPSE_PX;
        const matches = scene.matches;
        // The selection the network has: its leaves, and the leaf with the click focus; a folded clade or a tiny one
        // that holds any is outlined, as for a match.
        const chosen = scene.selection && scene.selection.leaves.length ? scene.selection.leaves : null;
        const neighbours = scene.selection && scene.selection.connected && scene.selection.connected.length ? scene.selection.connected : null;
        const focused = scene.selection && scene.selection.focus >= 0 ? Int32Array.of(scene.selection.focus) : null;
        const chosenPath = TV.newPath(ctx);
        const neighbourPath = TV.newPath(ctx);
        const focusPath = TV.newPath(ctx);
        let chosenUsed = false;
        let neighbourUsed = false;
        let focusUsed = false;
        const markColors = TV.markColors(scene);
        // What the layout leaves out is not drawn, nor visited.
        const live = layout.live;
        // The nodes left with one child (pass-through points) and how many leaves are left under each, while nodes are
        // hidden: such a point is no clade, so it has no square and no dot, and a fold with one leaf left is drawn as the leaf.
        const throughNodes = layout.through;
        const shownBelow = layout.shown;
        const bd = scene.branchData || null;
        // Support dots: ramp (5 shaded steps), scaled dot size, or pass/fail against per-slot cutoffs.
        const supportSets = model.source === "uploaded" && model.supportSets && model.supportSets.length ? model.supportSets : null;
        const supportMode = bd ? bd.supportMode : "ramp";
        const activeSupportSet = supportSets ? (supportSets[bd ? bd.supportSlot : 0] || supportSets[0]) : null;
        const drawSupport = !!(scene.showSupport && !mini && (activeSupportSet || model.support));
        const supportDots = drawSupport && supportMode === "ramp" ? palette.support.map(() => TV.newPath(ctx)) : null;
        const supportSizeDots = drawSupport && supportMode === "size" ? TV.newPath(ctx) : null;
        const supportPassDots = drawSupport && supportMode === "threshold" ? TV.newPath(ctx) : null;
        const supportFailDots = drawSupport && supportMode === "threshold" ? TV.newPath(ctx) : null;
        const activeCutoffs = [];
        if (drawSupport && supportMode === "threshold") {
            const cutoffs = (bd && bd.supportCutoffs) || [];
            if (supportSets) {
                for (let s = 0; s < supportSets.length; s++) {
                    if (cutoffs[s] !== null && cutoffs[s] !== undefined && Number.isFinite(cutoffs[s])) {
                        activeCutoffs.push([s, cutoffs[s]]);
                    }
                }
            }
        }
        const supportFraction = (i) => {
            if (activeSupportSet) {
                const raw = activeSupportSet.raw[i];
                if (Number.isNaN(raw)) return -1;
                if (activeSupportSet.scale !== null) return Math.min(1, Math.max(0, activeSupportSet.support[i] / 100));
                const span = activeSupportSet.max - activeSupportSet.min;
                return span > 0 ? Math.min(1, Math.max(0, (raw - activeSupportSet.min) / span)) : 1;
            }
            if (!model.support || model.support[i] < 0) return -1;
            return Math.min(1, Math.max(0, model.support[i] / 100));
        };
        const recordSupportDot = (i, nodeX, nodeY) => {
            if (supportMode === "threshold") {
                if (supportSets) {
                    if (!activeCutoffs.length) {
                        const frac = supportFraction(i);
                        if (frac < 0) return false;
                        supportPassDots.moveTo(nodeX + 4, nodeY);
                        supportPassDots.arc(nodeX, nodeY, 4, 0, 2 * Math.PI);
                        return true;
                    }
                    let anyPresent = false;
                    let allPass = true;
                    for (let c = 0; c < activeCutoffs.length; c++) {
                        const [slot, cutoff] = activeCutoffs[c];
                        const v = supportSets[slot].raw[i];
                        if (Number.isNaN(v)) allPass = false;
                        else {
                            anyPresent = true;
                            if (v < cutoff) allPass = false;
                        }
                    }
                    if (!anyPresent) return false;
                    const path = allPass ? supportPassDots : supportFailDots;
                    const radius = allPass ? 4 : 2.5;
                    path.moveTo(nodeX + radius, nodeY);
                    path.arc(nodeX, nodeY, radius, 0, 2 * Math.PI);
                    return true;
                }
                if (!model.support || model.support[i] < 0) return false;
                const cutoff = bd && bd.supportCutoffs && Number.isFinite(bd.supportCutoffs[0]) ? bd.supportCutoffs[0] : 70;
                const pass = model.support[i] >= cutoff;
                const path = pass ? supportPassDots : supportFailDots;
                const radius = pass ? 4 : 2.5;
                path.moveTo(nodeX + radius, nodeY);
                path.arc(nodeX, nodeY, radius, 0, 2 * Math.PI);
                return true;
            }
            const frac = supportFraction(i);
            if (frac < 0) return false;
            if (supportMode === "size") {
                const radius = 1.8 + frac * 3.7;
                supportSizeDots.moveTo(nodeX + radius, nodeY);
                supportSizeDots.arc(nodeX, nodeY, radius, 0, 2 * Math.PI);
                return true;
            }
            const dots = supportDots[Math.min(supportDots.length - 1, Math.floor(frac * supportDots.length))];
            dots.moveTo(nodeX + TV.SUPPORT_RADIUS, nodeY);
            dots.arc(nodeX, nodeY, TV.SUPPORT_RADIUS, 0, 2 * Math.PI);
            return true;
        };
        const wantBranchLabels = !mini && !scene.moving && !!(bd && bd.labelSource !== "off" && TV.branchLabelText);
        const branchCandidates = wantBranchLabels ? [] : null;
        // Phase 3 specialized visual overlays (all null/off by default for zero overhead).
        const rangeSpec = !mini && bd && bd.hpdAttr !== "off" && TV.rangeBarSpec ? TV.rangeBarSpec(model, layout, bd.hpdAttr) : null;
        const shapeScheme = !mini && bd && bd.shapeAttr !== "off" && TV.shapeSchemeOf ? TV.shapeSchemeOf(model, bd.shapeAttr) : null;
        const widthSpec = !mini && bd && bd.widthSource !== "off" && TV.widthSpecOf ? TV.widthSpecOf(model, bd.widthSource) : null;
        const lowStyle = !mini && bd && bd.lowSupportStyle !== "off" ? bd.lowSupportStyle : "off";
        const styledBranches = !!(widthSpec || lowStyle !== "off");
        const maxBranchWidth = bd && bd.widthMax ? bd.widthMax : 4.5;
        const hpdBars = rangeSpec ? [] : null;
        const shapePaths = shapeScheme ? new Map() : null;
        const styledInks = styledBranches ? new Map() : null;
        drawW = width;
        drawH = height;
        // Network colours govern which leaves are hidden/shown; evolutionary or opt-in custom branch colours override only the drawn ink.
        const netColors = scene.colors && scene.colors.nodeClass.length === model.nodeCount ? scene.colors : null;
        const evoColors = scene.evoColors && scene.evoColors.nodeClass.length === model.nodeCount ? scene.evoColors : null;
        const customColors = bd && bd.customColors && bd.customColors.nodeClass.length === model.nodeCount ? bd.customColors : null;
        const drawColors = evoColors || customColors || netColors;
        const nodeClass = drawColors ? drawColors.nodeClass : null;
        const NO = TV.NO_CLASS;

        const branches = TV.newPath(ctx);
        const faded = TV.newPath(ctx);
        const wedges = TV.newPath(ctx);
        const matched = TV.newPath(ctx);
        const handles = [];
        const leaves = [];
        const out = new Float64Array(8);
        // What is drawn in a colour goes in the path of its class: one stroke (or fill) for each colour in view.
        const inks = new Map();
        const wedgeFills = new Map();
        const mixBars = new Map();
        const inkOf = (cls) => {
            if (cls === NO) return branches;
            let path = inks.get(cls);
            if (!path) inks.set(cls, path = TV.newPath(ctx));
            return path;
        };
        const ink = (cls) => (drawColors.custom ? drawColors.css[cls] : TV.inkOf(drawColors, palette, cls));
        // Bucketed styled branch path when continuous branch width or low-support emphasis is active.
        const styledEntry = (cls, wBucket, weak) => {
            if (wBucket === 0 && weak === 0) return inkOf(cls);
            const key = cls * 16 + wBucket * 2 + weak;
            let entry = styledInks.get(key);
            if (!entry) {
                const lw = wBucket === 0 ? 1 : 1 + (wBucket / 4) * (maxBranchWidth - 1);
                styledInks.set(key, entry = { path: TV.newPath(ctx), cls, width: lw, weak });
            }
            return entry.path;
        };
        const stemPathOf = (cls, i) => {
            if (!styledBranches) return inkOf(cls);
            let wBucket = 0;
            if (widthSpec) {
                const v = widthSpec.valueAt(i);
                if (!Number.isNaN(v)) {
                    const span = widthSpec.max - widthSpec.min;
                    const frac = span > 0 ? Math.min(1, Math.max(0, (v - widthSpec.min) / span)) : 1;
                    wBucket = Math.min(4, Math.max(0, Math.round(frac * 4)));
                    if (wBucket > 0) stats.styledWidths++;
                }
            }
            const weak = lowStyle !== "off" && TV.isWeakSupportNode && TV.isWeakSupportNode(model, bd, i) ? 1 : 0;
            if (weak) stats.weakBranches++;
            return styledEntry(cls, wBucket, weak);
        };
        const joinPathOf = (cls, i) => {
            if (lowStyle !== "off" && TV.isWeakSupportNode && TV.isWeakSupportNode(model, bd, i)) {
                return styledEntry(cls, 0, 1);
            }
            return inkOf(cls);
        };
        const recordShape = (i, cx, cy, r) => {
            if (!shapePaths || stats.nodeShapes >= shapeMax) return;
            const code = shapeScheme.attr.codeAt(i);
            if (code < 0) return;
            const entry = shapeScheme.byCode.get(code);
            if (!entry) return;
            let path = shapePaths.get(code);
            if (!path) shapePaths.set(code, path = TV.newPath(ctx));
            TV.drawShapePath(path, entry.shape, cx, cy, r);
            stats.nodeShapes++;
        };
        const recordHpd = (i, nodeY) => {
            if (!hpdBars || stats.hpdBars >= hpdMax) return;
            const bounds = rangeSpec.boundsAt(i);
            if (!bounds) return;
            const px0 = ox + Math.min(bounds[0], bounds[1]) * sx;
            const px1 = ox + Math.max(bounds[0], bounds[1]) * sx;
            if (px1 < -16 || px0 > width + 16 || px1 - px0 < 1) return;
            hpdBars.push([Math.max(-16, px0), Math.min(width + 16, px1), nodeY, px0 >= -16, px1 <= width + 16]);
            stats.hpdBars++;
        };
        // A leaf is drawn as part of the network when it is a node of it and, with colours, is not hidden.
        const shownLeaf = (k) => viewerNode[k] >= 0 && (!netColors || netColors.leafClass[k] !== NO);
        // A tiny clade is a line, in the bucket of its thickness (to the half pixel, one to three) and the colour most of
        // its shown leaves have (TV.cladeTop): one stroke for each. It is grey only without colours, or with no leaf shown.
        const marks = new Map();
        const snap = TV.snapFor(layout);

        const wedgeOf = (i) => {
            layout.wedge(i, out);
            addWedge(wedges, out, view);
            const cls = nodeClass ? nodeClass[i] : NO;
            let fill = wedgeFills.get(cls);
            if (!fill) wedgeFills.set(cls, fill = TV.newPath(ctx));
            addWedge(fill, out, view);
            if (matches && matches.length && TV.matchesIn(matches, firstLeaf[i], lastLeaf[i])) addWedge(matched, out, view);
            if (chosen && TV.matchesIn(chosen, firstLeaf[i], lastLeaf[i])) { addWedge(chosenPath, out, view); chosenUsed = true; }
            if (neighbours && TV.matchesIn(neighbours, firstLeaf[i], lastLeaf[i])) { addWedge(neighbourPath, out, view); neighbourUsed = true; }
            if (focused && TV.matchesIn(focused, firstLeaf[i], lastLeaf[i])) { addWedge(focusPath, out, view); focusUsed = true; }
            if (drawColors) addMixBar(ctx, mixBars, out, view, TV.cladeMix(drawColors, model, i));
        };
        const markOf = (i) => {
            const width = Math.min(3, Math.max(1, Math.round(layout.thickness(i, sx, sy) * 2) / 2));
            const cls = drawColors
                ? (drawColors.custom && nodeClass[i] !== NO ? nodeClass[i] : TV.cladeTop(drawColors, model, i))
                : NO;
            const key = width * 2 * 65536 + cls;
            let entry = marks.get(key);
            if (!entry) marks.set(key, entry = { path: TV.newPath(ctx), width, cls });
            layout.mark(i, out);
            addStem(entry.path, out, view, snap);
            if (matches && matches.length && TV.matchesIn(matches, firstLeaf[i], lastLeaf[i])) addStem(matched, out, view, snap);
            if (chosen && TV.matchesIn(chosen, firstLeaf[i], lastLeaf[i])) { addStem(chosenPath, out, view, snap); chosenUsed = true; }
            if (neighbours && TV.matchesIn(neighbours, firstLeaf[i], lastLeaf[i])) { addStem(neighbourPath, out, view, snap); neighbourUsed = true; }
            if (focused && TV.matchesIn(focused, firstLeaf[i], lastLeaf[i])) { addStem(focusPath, out, view, snap); focusUsed = true; }
        };

        const stack = [model.root];
        while (stack.length) {
            const i = stack.pop();
            const left = ox + boxes.x0[i] * sx;
            const right = ox + boxes.x1[i] * sx;
            const top = oy + boxes.y0[i] * sy;
            const bottom = oy + boxes.y1[i] * sy;
            if (bottom + (rectangular ? 0 : padOut) < -margin || top - (rectangular ? 0 : padOut) > height + margin) continue;
            if (right + padLeft < -margin || left - padRight > width + margin) continue;
            stats.visited++;
            layout.stem(i, out);
            // Where node i and its stem start are, kept before the shapes below use the array for their own.
            const stemX0 = ox + out[0] * sx;
            const stemY0 = oy + out[1] * sy;
            const nodeX = ox + out[2] * sx;
            const nodeY = oy + out[3] * sy;
            const span = Math.max(right - left, bottom - top);

            const cls = nodeClass ? nodeClass[i] : NO;
            if (childCount[i] === 0) {
                addStem(shownLeaf(leafOrdinal[i]) ? stemPathOf(cls, i) : faded, out, view, snap);
                leaves.push(i);
            } else if (collapsed && collapsed[i] && !(shownBelow && shownBelow[i] < 2)) {
                addStem(stemPathOf(cls, i), out, view, snap);
                wedgeOf(i);
                stats.collapsed++;
                if (!mini) handles.push([i, nodeX, nodeY, true]);
                if (shapePaths && span >= 14) recordShape(i, nodeX, nodeY, 4.6);
                if (branchCandidates && span >= 16) {
                    const text = TV.branchLabelText(model, bd, i);
                    if (text) branchCandidates.push([text, nodeX, nodeY, stemX0, stemY0, span]);
                }
            } else if (!allBranches && layout.tiny(i, sx, sy, limit)) {
                addStem(stemPathOf(cls, i), out, view, snap);
                markOf(i);
                stats.bars++;
            } else {
                // A clade that is one colour is drawn in it, all its lines.
                addStem(stemPathOf(cls, i), out, view, snap);
                layout.join(i, out);
                addJoin(joinPathOf(cls, i), out, view, snap);
                const pass = throughNodes && throughNodes[i] === 1;
                if (!pass && !mini && (i === scene.hover || i === scene.pinned) && i !== model.root
                    && span >= TV.HANDLE_CLADE_PX) {
                    handles.push([i, nodeX, nodeY, false]);
                }
                // A clade with room round it shows how stable its split is.
                if (drawSupport && !pass && i !== model.root && stats.supports < supportMax
                    && Math.min(right - left, bottom - top) >= TV.SUPPORT_CLADE_PX) {
                    if (recordSupportDot(i, nodeX, nodeY)) stats.supports++;
                }
                if (hpdBars && !pass && (bottom - top) >= 8) {
                    recordHpd(i, nodeY);
                }
                if (shapePaths && !pass && Math.min(right - left, bottom - top) >= 14) {
                    recordShape(i, nodeX, nodeY, 4.8);
                }
                if (branchCandidates && !pass && span >= 16) {
                    const text = TV.branchLabelText(model, bd, i);
                    if (text) branchCandidates.push([text, nodeX, nodeY, stemX0, stemY0, span]);
                }
                for (let k = childStart[i]; k < childStart[i + 1]; k++) if (!live || live[childList[k]]) stack.push(childList[k]);
            }
        }

        // Everything is drawn opaque: a see-through shape costs several times as much where there is no GPU.
        ctx.lineWidth = 1;
        ctx.lineCap = "butt";
        for (const [cls, path] of wedgeFills) {
            ctx.fillStyle = cls === NO ? palette.wedge : tintOf(drawColors, palette, cls);
            ctx.fill(path);
        }
        // Horizontal HPD / confidence bars behind branch strokes so branches stay sharp on top.
        if (hpdBars && hpdBars.length) {
            const barH = Math.min(8, Math.max(4, sy * 0.28));
            const halfH = barH / 2;
            const capH = halfH + 1.5;
            const caps = TV.newPath(ctx);
            ctx.save();
            ctx.fillStyle = palette.accent;
            ctx.globalAlpha = 0.35;
            for (let b = 0; b < hpdBars.length; b++) {
                const [px0, px1, ny, leftCap, rightCap] = hpdBars[b];
                ctx.fillRect(px0, ny - halfH, px1 - px0, barH);
                if (leftCap) { caps.moveTo(px0, ny - capH); caps.lineTo(px0, ny + capH); }
                if (rightCap) { caps.moveTo(px1, ny - capH); caps.lineTo(px1, ny + capH); }
            }
            ctx.globalAlpha = 0.85;
            ctx.strokeStyle = palette.accent;
            ctx.lineWidth = 1;
            ctx.stroke(caps);
            ctx.restore();
        }
        for (const { path, width, cls } of marks.values()) {
            ctx.strokeStyle = cls === NO ? palette.mark : ink(cls);
            ctx.lineWidth = width;
            strokeLines(ctx, path);
        }
        ctx.strokeStyle = palette.mark;
        ctx.lineWidth = 1;
        strokeLines(ctx, wedges);
        // The colours a folded clade holds, along its far edge.
        if (mixBars.size) {
            ctx.lineWidth = mini ? 2 : 4;
            for (const [cls, path] of mixBars) {
                ctx.strokeStyle = ink(cls);
                ctx.stroke(path);
            }
            ctx.lineWidth = 1;
        }
        ctx.strokeStyle = palette.faded;
        strokeLines(ctx, faded);
        ctx.strokeStyle = palette.branch;
        strokeLines(ctx, branches);
        for (const [cls, path] of inks) {
            ctx.strokeStyle = ink(cls);
            strokeLines(ctx, path);
        }
        // Scaled-width and/or low-support emphasized branches layered over SSN or custom colours.
        if (styledInks && styledInks.size) {
            for (const entry of styledInks.values()) {
                ctx.save();
                ctx.strokeStyle = entry.cls === NO ? palette.branch : ink(entry.cls);
                ctx.lineWidth = entry.width;
                if (entry.weak && (lowStyle === "dim" || lowStyle === "both")) ctx.globalAlpha = 0.35;
                const dashed = entry.weak && (lowStyle === "dash" || lowStyle === "both");
                if (dashed) ctx.setLineDash([5, 4]);
                if (dashed || entry.width > 1.75) ctx.stroke(entry.path);
                else strokeLines(ctx, entry.path);
                ctx.restore();
            }
        }
        ctx.lineWidth = mini ? 1.5 : 2;
        ctx.strokeStyle = palette.match;
        strokeLines(ctx, matched);
        if (neighbourUsed) {
            ctx.strokeStyle = markColors.connected;
            strokeLines(ctx, neighbourPath);
        }
        if (chosenUsed) {
            ctx.strokeStyle = markColors.selected;
            strokeLines(ctx, chosenPath);
        }
        if (focusUsed) {
            ctx.strokeStyle = palette.label;
            strokeLines(ctx, focusPath);
        }
        if (mini) return stats;
        if (supportDots) {
            for (let step = 0; step < supportDots.length; step++) {
                ctx.fillStyle = palette.support[step];
                ctx.fill(supportDots[step]);
            }
        } else if (supportSizeDots) {
            ctx.fillStyle = palette.accent;
            ctx.fill(supportSizeDots);
        } else if (supportPassDots) {
            ctx.fillStyle = palette.support[0];
            ctx.fill(supportFailDots);
            ctx.fillStyle = palette.accent;
            ctx.fill(supportPassDots);
        }

        // The leaves drawn on their own: a dot where there is room, a name where there is more.
        const detail = TV.leafDetail(layout, view, leaves.length, fullTree);
        const dotRadius = Math.min(3.2, Math.max(1.1, detail.size * 0.25));
        const dots = TV.newPath(ctx);
        const fadedDots = TV.newPath(ctx);
        const dotsBy = new Map();
        const names = [];
        const wantLeafBranchLabels = branchCandidates && detail.labels
            && (bd.labelSource === "branch_length" || bd.labelSource.startsWith("attr:"));
        for (const i of leaves) {
            layout.stem(i, out);
            const x0 = ox + out[0] * sx;
            const y0 = oy + out[1] * sy;
            const x = ox + out[2] * sx;
            const y = oy + out[3] * sy;
            const inNetwork = shownLeaf(leafOrdinal[i]);
            if (detail.dots) {
                let path = inNetwork ? dots : fadedDots;
                if (inNetwork && nodeClass && nodeClass[i] !== NO) {
                    path = dotsBy.get(nodeClass[i]);
                    if (!path) dotsBy.set(nodeClass[i], path = TV.newPath(ctx));
                }
                path.moveTo(x + dotRadius, y);
                path.arc(x, y, dotRadius, 0, 2 * Math.PI);
                stats.dots++;
            }
            if (detail.labels) {
                // The direction the leaf points in, for a name that runs away from the tree.
                const direction = rectangular ? 0 : layout.kind === "circular" ? layout.angle[i]
                    : Math.atan2(out[3] - out[1], out[2] - out[0]);
                names.push([model.labels[leafOrdinal[i]], x, y, inNetwork, direction]);
            }
            if (wantLeafBranchLabels) {
                const text = TV.branchLabelText(model, bd, i);
                if (text) branchCandidates.push([text, x, y, x0, y0, detail.size]);
            }
            if (shapePaths && shapeScheme.scope !== "internal" && detail.dots) {
                recordShape(i, x, y, Math.min(4.6, Math.max(2.6, detail.size * 0.32)));
            }
        }
        if (detail.dots) {
            ctx.fillStyle = palette.faded;
            ctx.fill(fadedDots);
            ctx.fillStyle = palette.branch;
            ctx.fill(dots);
            for (const [cls, path] of dotsBy) {
                ctx.fillStyle = ink(cls);
                ctx.fill(path);
            }
        }
        // Categorical geometric node glyphs (e.g. NHX D=Y square duplication, D=N circle speciation) with halo.
        if (shapePaths && shapePaths.size) {
            ctx.save();
            ctx.strokeStyle = palette.background;
            ctx.lineWidth = 1.2;
            for (const [code, path] of shapePaths) {
                const entry = shapeScheme.byCode.get(code);
                ctx.fillStyle = entry.css;
                ctx.fill(path);
                ctx.stroke(path);
            }
            ctx.restore();
        }

        // The handles that fold a clade up (a minus) and the ones that open it again (a plus).
        const half = TV.HANDLE_PX / 2;
        for (const [, x, y, isCollapsed] of handles) {
            ctx.fillStyle = palette.background;
            ctx.strokeStyle = palette.branch;
            ctx.lineWidth = 1;
            ctx.fillRect(x - half, y - half, TV.HANDLE_PX, TV.HANDLE_PX);
            ctx.strokeRect(x - half + 0.5, y - half + 0.5, TV.HANDLE_PX - 1, TV.HANDLE_PX - 1);
            ctx.beginPath();
            ctx.moveTo(x - half + 2.5, y);
            ctx.lineTo(x + half - 2.5, y);
            if (isCollapsed) { ctx.moveTo(x, y - half + 2.5); ctx.lineTo(x, y + half - 2.5); }
            ctx.stroke();
            stats.handles++;
        }

        // Hundreds of rotated names cost most of a frame: none while a gesture moves the view.
        if (names.length && !scene.moving) {
            ctx.font = Math.min(13, Math.max(9, detail.size * 0.8)).toFixed(1) + "px " + palette.font;
            ctx.textBaseline = "middle";
            for (const [text, x, y, inNetwork, direction] of names) {
                ctx.fillStyle = inNetwork ? palette.label : palette.faded;
                const offset = dotRadius + 4;
                if (rectangular) {
                    ctx.textAlign = "left";
                    ctx.fillText(shortened(text), x + offset, y);
                } else if (layout.kind === "circular") {
                    // Along the radius, turned over on the left half so that no name is upside down.
                    const flipped = Math.cos(direction) < 0;
                    ctx.save();
                    ctx.translate(x, y);
                    ctx.rotate(flipped ? direction + Math.PI : direction);
                    ctx.textAlign = flipped ? "right" : "left";
                    ctx.fillText(shortened(text), flipped ? -offset : offset, 0);
                    ctx.restore();
                } else {
                    const toTheLeft = Math.cos(direction) < 0;
                    ctx.textAlign = toTheLeft ? "right" : "left";
                    ctx.fillText(shortened(text), toTheLeft ? x - offset : x + offset, y);
                }
            }
            stats.labels = names.length;
        }

        // On-tree branch/node text labels with screen-space collision avoidance (largest clades win first).
        if (branchCandidates && branchCandidates.length) {
            branchCandidates.sort((a, b) => b[5] - a[5]);
            ctx.font = "10.5px " + palette.font;
            ctx.fillStyle = palette.label;
            ctx.textBaseline = "bottom";
            const placedGrid = new Map();
            const CELL_W = 64;
            const CELL_H = 24;
            let placedCount = 0;
            for (let c = 0; c < branchCandidates.length && placedCount < branchLabelMax; c++) {
                const [raw, nx, ny, x0, y0] = branchCandidates[c];
                if (nx < -40 || nx > width + 40 || ny < -20 || ny > height + 20) continue;
                const text = raw.length > 40 ? raw.slice(0, 39) + "…" : raw;
                const tw = ctx.measureText(text).width;
                let lx, ly, align, bLeft, bRight;
                if (rectangular) {
                    ly = ny - 3;
                    if (nx - x0 >= tw + 8) {
                        lx = (x0 + nx) / 2;
                        align = "center";
                        bLeft = lx - tw / 2 - 2;
                        bRight = lx + tw / 2 + 2;
                    } else {
                        lx = nx - 5;
                        align = "right";
                        bLeft = lx - tw - 2;
                        bRight = lx + 2;
                    }
                } else {
                    lx = (x0 + nx) / 2;
                    ly = (y0 + ny) / 2 - 3;
                    align = "center";
                    bLeft = lx - tw / 2 - 2;
                    bRight = lx + tw / 2 + 2;
                }
                const bTop = ly - 12;
                const bBottom = ly + 1;
                if (bRight < 0 || bLeft > width || bBottom < 0 || bTop > height) continue;
                const cx0 = Math.floor(bLeft / CELL_W);
                const cx1 = Math.floor(bRight / CELL_W);
                const cy0 = Math.floor(bTop / CELL_H);
                const cy1 = Math.floor(bBottom / CELL_H);
                let collides = false;
                for (let cx = cx0; cx <= cx1 && !collides; cx++) {
                    for (let cy = cy0; cy <= cy1 && !collides; cy++) {
                        const bucket = placedGrid.get((cx + 16384) * 1048576 + (cy + 16384));
                        if (!bucket) continue;
                        for (let p = 0; p < bucket.length; p++) {
                            const box = bucket[p];
                            if (bLeft < box[2] && bRight > box[0] && bTop < box[3] && bBottom > box[1]) {
                                collides = true;
                                break;
                            }
                        }
                    }
                }
                if (collides) continue;
                const box = [bLeft, bTop, bRight, bBottom];
                for (let cx = cx0; cx <= cx1; cx++) {
                    for (let cy = cy0; cy <= cy1; cy++) {
                        const key = (cx + 16384) * 1048576 + (cy + 16384);
                        let bucket = placedGrid.get(key);
                        if (!bucket) placedGrid.set(key, bucket = []);
                        bucket.push(box);
                    }
                }
                placedCount++;
                ctx.textAlign = align;
                ctx.fillText(text, lx, ly);
            }
            stats.branchLabels = placedCount;
        }
        stats.leafSize = detail.size;
        return stats;
    };

    // The highlight behind the lines for node i: a band across a rectangular tree, the shape of the clade in the others.
    function drawHighlight(ctx, scene, node, fill) {
        const { model, layout, view } = scene;
        ctx.fillStyle = fill;
        if (layout.kind === "rectangular") {
            const box = TV.nodePixels(scene, node);
            const named = view.sy >= TV.LABEL_PX;
            // The band starts where the node's stretch of branch does, through the pass-through points above it.
            let start = node;
            while (model.parent[start] >= 0 && TV.isThrough(layout, scene.collapsed, model.parent[start])) start = model.parent[start];
            const x0 = start === node ? box.x0 : view.ox + layout.boxes.x0[start] * view.sx;
            ctx.fillRect(x0, box.top, Math.max(2, box.reach - x0) + (named ? LABEL_REACH_PX : 6), Math.max(2, box.bottom - box.top));
            return;
        }
        if (model.childCount[node] === 0) {
            const box = TV.nodePixels(scene, node);
            ctx.beginPath();
            ctx.arc(box.x, box.y, 9, 0, 2 * Math.PI);
            ctx.fill();
            return;
        }
        const path = TV.newPath(ctx);
        layout.wedge(node, scratch);
        addWedge(path, scratch, view);
        ctx.fill(path);
    }

    // Draw the scene on the canvas: the background, the highlights, the tree, then the hovered branch, the search's
    // matches, for a rectangular tree the ruler, and the scale bar. Returns what was drawn, for the tests and the status line.
    TV.drawTree = function (canvas, scene) {
        const { width, height, ratio } = TV.sizeCanvas(canvas);
        return TV.drawScene(canvas.getContext("2d"), scene, width, height, ratio, null);
    };

    // Draw the scene on ctx, `width` x `height` CSS pixels at `ratio` device pixels each. figure: a saved image
    // ({ transparent, vector }) rather than the page: no highlight, hovered branch, ruler, box or scale bar (the image
    // puts its own under the tree); the background left out when transparent; and for vector output (an SVG) each line
    // drawn once where it is, not snapped to device pixels or made of hairlines.
    TV.drawScene = function (ctx, scene, width, height, ratio, figure) {
        const before = [frameRatio, framePixels];
        frameRatio = ratio;
        framePixels = !(figure && figure.vector);
        try {
            return drawFrame(ctx, scene, width, height, ratio, figure);
        } finally {
            [frameRatio, framePixels] = before;
        }
    };

    function drawFrame(ctx, scene, width, height, ratio, figure) {
        const palette = scene.palette;
        ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
        if (!(figure && figure.transparent)) {
            ctx.fillStyle = palette.background;
            ctx.fillRect(0, 0, width, height);
        }
        const { model, layout, view } = scene;
        if (!model || !layout) return { visited: 0, bars: 0, collapsed: 0, labels: 0, dots: 0, handles: 0, width, height };

        if (!figure) {
            for (const [node, fill] of [[scene.pinned, palette.selection], [scene.hover, palette.selection]]) {
                if (node !== undefined && node >= 0) drawHighlight(ctx, scene, node, fill);
            }
        }
        const fullTree = !!(figure && figure.fullTree);
        const allBranches = !!(figure && figure.allBranches);
        const stats = TV.paintTree(ctx, scene, width, height, false, fullTree, allBranches);
        stats.width = width;
        stats.height = height;
        stats.breaks = TV.drawForestBreaks(ctx, scene, width, height);
        stats.cut = TV.drawCutLine(ctx, scene, width, height);

        // The hovered branch, and the search's matches, over the lines.
        if (!figure && scene.hover !== undefined && scene.hover >= 0 && !TV.foldedNow(layout, scene.collapsed, scene.hover)) {
            ctx.strokeStyle = palette.accent;
            ctx.lineWidth = 2;
            const path = TV.newPath(ctx);
            const snap = TV.snapFor(layout);
            layout.stem(scene.hover, scratch);
            addStem(path, scratch, view, snap);
            layout.join(scene.hover, scratch);
            addJoin(path, scratch, view, snap);
            // The stretch of branch that runs on through pass-through points above it is the node's too.
            for (let p = model.parent[scene.hover]; p >= 0 && TV.isThrough(layout, scene.collapsed, p); p = model.parent[p]) {
                layout.stem(p, scratch);
                addStem(path, scratch, view, snap);
            }
            ctx.stroke(path);
        }
        TV.drawMatches(ctx, scene, width, height, fullTree);
        TV.drawNodeHighlights(ctx, scene, width, height);
        if (TV.drawEvolutionOverlay) TV.drawEvolutionOverlay(ctx, scene, width, height, fullTree, figure);
        stats.selected = TV.drawSelection(ctx, scene, width, height, fullTree);
        if (figure) return stats;
        if (layout.kind === "rectangular") TV.drawRuler(ctx, scene, width, height);
        // The scale bar at the foot of the drawing, scene.scaleBarX pixels from its left edge (beside the overview map)
        // and above the zoom level control (scene.scaleBarY).
        const bar = TV.scaleBar(scene);
        if (bar) TV.drawScaleBar(ctx, bar, palette, scene.scaleBarX || 20, scene.scaleBarY || (height - 20), true);
        stats.scale = bar;
        if (scene.box) drawBox(ctx, scene.box, palette.accent, ratio);
        return stats;
    }

    // The scale bar for the view: a round length in the tree's own units (1, 2 or 5 times a power of ten) that comes
    // out at most TV.SCALE_BAR_PX pixels long, as { length, px, text }. None where the branches are not drawn as long
    // as they are (a cladogram, or a tree without lengths). A rectangular tree's width is its lengths' scale (view.sx);
    // the other layouts have one scale.
    TV.scaleBar = function (scene) {
        const { model, layout, view } = scene;
        if (!model || !layout || !view || layout.mode !== "lengths" || !model.hasLengths) return null;
        const sx = view.sx;
        if (!(sx > 0) || !Number.isFinite(sx)) return null;
        const most = TV.SCALE_BAR_PX / sx;
        const power = Math.pow(10, Math.floor(Math.log10(most)));
        const lead = most / power;
        const length = Number(((lead >= 5 ? 5 : lead >= 2 ? 2 : 1) * power).toPrecision(1));
        if (!(length > 0) || !Number.isFinite(length)) return null;
        return { length, px: length * sx, text: String(length) };
    };

    // Draw `bar` (TV.scaleBar) with its left end at (x, y), its length above it. plate: on a pale ground first, so that
    // the branches under it on the page do not hide it.
    TV.drawScaleBar = function (ctx, bar, palette, x, y, plate) {
        ctx.save();
        if (plate) {
            ctx.globalAlpha = 0.85;
            ctx.fillStyle = palette.background;
            ctx.fillRect(x - 8, y - 24, bar.px + 16, 32);
            ctx.globalAlpha = 1;
        }
        ctx.strokeStyle = palette.label;
        ctx.lineWidth = 1.5;
        ctx.lineCap = "butt";
        const path = TV.newPath(ctx);
        path.moveTo(x, y);
        path.lineTo(x + bar.px, y);
        path.moveTo(x, y - 4);
        path.lineTo(x, y + 4);
        path.moveTo(x + bar.px, y - 4);
        path.lineTo(x + bar.px, y + 4);
        ctx.stroke(path);
        ctx.fillStyle = palette.label;
        ctx.font = "12px " + palette.font;
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(bar.text, x + bar.px / 2, y - 7);
        ctx.restore();
    };

    // The box being drawn with the right button (scene.box: left, top, right, bottom, in CSS pixels): a one-pixel
    // outline in the accent colour, no fill, with its edges on whole device pixels so that it stays sharp.
    function drawBox(ctx, box, color, ratio) {
        const thickness = Math.max(1, Math.round(ratio));
        const half = (thickness % 2) / 2;
        const snap = (value) => (Math.round(value * ratio - half) + half) / ratio;
        const left = snap(box.left), top = snap(box.top);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = thickness / ratio;
        ctx.strokeRect(left, top, snap(box.right) - left, snap(box.bottom) - top);
        ctx.restore();
    }

    // The cut line of a tree built from the network's scores (model.score): where the Viewer's threshold slider is. A
    // rectangular tree has it as a vertical line, a circular one as a circle about the root, an unrooted one not at all
    // (it has no scale), and a cladogram neither (its distances are steps, not scores). A node's distance from the root
    // is its score less the root's, so the score `cut` is that far from it. Drawn in the theme's accent colour, with the
    // score beside it. Returns where it was drawn, { x } or { radius }, or null for none.
    TV.drawCutLine = function (ctx, scene, width, height) {
        const { model, layout, view, palette } = scene;
        const cut = scene.cut;
        if (!model || !model.score || !model.threshold || !layout || layout.mode !== "lengths") return null;
        if (cut === null || cut === undefined || !Number.isFinite(cut)) return null;
        if (layout.kind !== "rectangular" && layout.kind !== "circular") return null;
        const distance = cut - model.threshold.root_score;
        if (!(distance >= 0)) return null;
        let path = TV.newPath(ctx);
        let result;
        let labelX;
        let labelY;
        if (layout.kind === "rectangular") {
            const x = Math.round((view.ox + distance * view.sx) * 2) / 2;
            if (x < -2 || x > width + 2) return null;
            path.moveTo(x, 0);
            path.lineTo(x, height);
            result = { x };
            labelX = x + 4;
            labelY = 14;
        } else {
            const radius = distance * view.sx;
            if (radius < 1 || radius > 4 * Math.max(width, height)) return null;
            path.arc(view.ox, view.oy, radius, 0, 2 * Math.PI);
            result = { radius };
            labelX = view.ox + 4;
            labelY = view.oy - radius - 4;
        }
        ctx.save();
        ctx.strokeStyle = palette.accent;
        ctx.fillStyle = palette.accent;
        ctx.lineWidth = 1.5;
        strokeLines(ctx, path);
        const text = String(Number(cut.toPrecision(4)));
        ctx.font = "11px " + palette.font;
        ctx.textBaseline = "alphabetic";
        if (labelX > -50 && labelX < width && labelY > 4 && labelY < height) ctx.fillText(text, labelX, labelY);
        ctx.restore();
        return result;
    };

    // The branches of a forest's root (groups that share no kept edge) are drawn broken: a small gap with two slanted
    // ticks across the middle of each branch, wherever it is long enough to carry one. The root is the last node, and its
    // branches are the ones to its children. Only a tree with a forest (model.threshold.forest) has them. Returns how
    // many were drawn.
    TV.drawForestBreaks = function (ctx, scene, width, height) {
        const { model, layout, view, palette } = scene;
        if (!model || !model.threshold || !model.threshold.forest || !layout) return 0;
        const root = model.root;
        const out = new Float64Array(8);
        const live = layout.live;
        const gap = TV.newPath(ctx);
        const ticks = TV.newPath(ctx);
        let drawn = 0;
        for (let k = model.childStart[root]; k < model.childStart[root + 1]; k++) {
            const child = model.childList[k];
            if (live && !live[child]) continue;
            layout.stem(child, out);
            const x0 = view.ox + out[0] * view.sx, y0 = view.oy + out[1] * view.sy;
            const x1 = view.ox + out[2] * view.sx, y1 = view.oy + out[3] * view.sy;
            const length = Math.hypot(x1 - x0, y1 - y0);
            if (length < 18) continue;
            const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
            if (mx < -8 || mx > width + 8 || my < -8 || my > height + 8) continue;
            const ux = (x1 - x0) / length, uy = (y1 - y0) / length;
            const px = -uy, py = ux;
            gap.moveTo(mx - ux * 4.5, my - uy * 4.5);
            gap.lineTo(mx + ux * 4.5, my + uy * 4.5);
            for (const side of [-1, 1]) {
                const cx = mx + ux * 3 * side, cy = my + uy * 3 * side;
                ticks.moveTo(cx - px * 4 - ux * 2, cy - py * 4 - uy * 2);
                ticks.lineTo(cx + px * 4 + ux * 2, cy + py * 4 + uy * 2);
            }
            drawn++;
        }
        if (!drawn) return 0;
        ctx.save();
        ctx.lineCap = "butt";
        ctx.strokeStyle = palette.background;
        ctx.lineWidth = 5;
        ctx.stroke(gap);
        ctx.strokeStyle = palette.branch;
        ctx.lineWidth = 1;
        ctx.stroke(ticks);
        ctx.restore();
        return drawn;
    };

    // The selection the network has, over the tree: the smallest clade that holds it, outlined; a hollow ring (or a short
    // tick where the rows are thin) at the tip of each selected leaf that is in view; a ring round the leaf with the
    // click focus. A leaf inside a folded clade has no tip: the clade's shape is outlined instead (paintTree).
    // Returns how many leaves were marked.
    TV.drawSelection = function (ctx, scene, width, height, fullTree) {
        const selection = scene.selection;
        if (!selection || !scene.layout || !scene.model) return 0;
        const { model, layout, view, palette } = scene;
        const hidden = scene.leafHidden;
        const live = layout.live;
        const outlined = TV.outlineClade(model, layout, selection);
        if (outlined >= 0 && !(live && !live[outlined])) drawCladeMark(ctx, scene, outlined, width, height);

        // The neighbours of the selected nodes first, so that a node that is both is drawn as selected, as the Viewer does.
        const colors = TV.markColors(scene);
        const connected = selection.connected || [];
        TV.drawLeafMarks(ctx, scene, connected, colors.connected, width, height, fullTree);
        const marked = TV.drawLeafMarks(ctx, scene, selection.leaves, colors.selected, width, height, fullTree);

        const focus = selection.focus;
        if (focus >= 0 && !(hidden && hidden[focus]) && !(live && !live[model.leafNode[focus]])) {
            const node = model.leafNode[focus];
            const x = view.ox + layout.x[node] * view.sx;
            const y = view.oy + layout.y[node] * view.sy;
            if (x >= -LABEL_REACH_PX && x <= width + 8 && y >= -8 && y <= height + 8) {
                ctx.strokeStyle = palette.label;
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.arc(x, y, TV.FOCUS_RING_RADIUS, 0, 2 * Math.PI);
                ctx.stroke();
            }
        }
        return marked;
    };

    // The first of the sorted leaf numbers `leaves` that can be in view of a rectangular tree: those above it have rows
    // above the view. A tree with leaves left out has fewer rows than leaves, and a row's leaf is what it says.
    function firstInView(layout, view, leaves) {
        const row = Math.max(0, Math.floor((-4 - view.oy) / view.sy));
        const leaf = layout.leafOfRow ? layout.leafOfRow[Math.min(row, layout.leafOfRow.length - 1)] : row;
        return lowerBound(leaves, leaf);
    }

    // How thick, in CSS pixels, the ring round a selected or connected leaf is: wide enough to read on a light page
    // and on a dark one with no second outline beside it.
    TV.MARK_RING_PX = 2;
    // The radius of the ring round the leaf with the click focus: clear of a selection's ring, whose outer edge is at
    // most 9 (radius 8 and 2 pixels thick).
    TV.FOCUS_RING_RADIUS = 11;

    // A ring at the tip of each of the sorted `leaves` that is in view, in `color`, hollow so that what is under it
    // (a match's soft fill, the branch) shows through; a short tick where the rows are thin or there are very many. A
    // leaf inside a folded clade, or left out, has no tip. Returns how many were marked.
    TV.drawLeafMarks = function (ctx, scene, leaves, color, width, height, fullTree) {
        if (!leaves.length) return 0;
        const { model, layout, view } = scene;
        const rectangular = layout.kind === "rectangular";
        const hidden = scene.leafHidden;
        const live = layout.live;
        const first = rectangular ? firstInView(layout, view, leaves) : 0;
        const size = rectangular ? view.sy : TV.leafDetail(layout, view, 1, fullTree).size;
        const thin = rectangular ? view.sy < 6 : (fullTree ? size < 6 : leaves.length > 1500);
        const radius = Math.min(8, Math.max(3.5, size * 0.45));
        const path = TV.newPath(ctx);
        const centres = [];
        // Thin marks that would land on the same pixel are drawn once: 44,000 selected leaves cost a screenful.
        const seen = new Set();
        let marked = 0;
        for (let m = first; m < leaves.length; m++) {
            const leaf = leaves[m];
            if (hidden && hidden[leaf]) continue;
            const node = model.leafNode[leaf];
            if (live && !live[node]) continue;
            const y = view.oy + layout.y[node] * view.sy;
            if (rectangular && y > height + 8) break;
            const x = view.ox + layout.x[node] * view.sx;
            if (x < -LABEL_REACH_PX || x > width + 8 || y < -8 || y > height + 8) continue;
            if (thin) {
                const key = Math.round(x + 4096) * 1048576 + Math.round(y + 4096);
                if (seen.has(key)) continue;
                seen.add(key);
                if (rectangular) path.rect(x, y - 1, 14, 2); else path.rect(x - 1.5, y - 1.5, 3, 3);
            } else {
                centres.push(x, y);
            }
            marked++;
        }
        if (thin) {
            ctx.fillStyle = color;
            ctx.fill(path);
            return marked;
        }
        if (centres.length) strokeRings(ctx, centres, radius, TV.MARK_RING_PX, color);
        return marked;
    };

    // Rings of `radius` and `thickness` (CSS pixels) round the points in `centres` (x, y pairs). Skia draws a stroke of
    // one device pixel or less on the GPU as a hairline, and a thicker one for many circles through the CPU (about
    // 125 ms for a screenful at a device pixel ratio of 2), so a thick ring is made of one-device-pixel circles side by
    // side across its thickness. One pass for each device pixel of thickness leaves faint stripes where the anti-aliased
    // edges of neighbouring passes meet; one and a half passes for each overlap enough to look like the real stroke
    // (6 passes at a ratio of 2, about 3 ms for 1500 rings more than 4).
    function strokeRings(ctx, centres, radius, thickness, color) {
        if (!framePixels) {
            // Lines, not pixels: one ring of the full thickness each.
            ctx.strokeStyle = color;
            ctx.lineWidth = thickness;
            const path = TV.newPath(ctx);
            for (let i = 0; i < centres.length; i += 2) {
                path.moveTo(centres[i] + radius, centres[i + 1]);
                path.arc(centres[i], centres[i + 1], radius, 0, 2 * Math.PI);
            }
            ctx.stroke(path);
            return;
        }
        const ratio = ratioNow();
        const device = Math.max(1, Math.round(thickness * ratio));
        const passes = device < 2 ? 1 : Math.min(8, Math.ceil(device * 1.5));
        // The passes are spaced evenly so that the outer edges of the first and the last lie `device` pixels apart.
        const step = passes > 1 ? (device - 1) / (passes - 1) / ratio : 0;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1 / ratio;
        for (let k = 0; k < passes; k++) {
            const r = radius + (k - (passes - 1) / 2) * step;
            const path = TV.newPath(ctx);
            for (let i = 0; i < centres.length; i += 2) {
                path.moveTo(centres[i] + r, centres[i + 1]);
                path.arc(centres[i], centres[i + 1], r, 0, 2 * Math.PI);
            }
            ctx.stroke(path);
        }
    }

    // The outline of clade `node` (or of the folded clade that holds it, which is what is drawn of it): dashed, in the
    // selection's colour.
    function drawCladeMark(ctx, scene, node, width, height) {
        const { model, layout, view, collapsed } = scene;
        let shown = node;
        if (collapsed) for (let i = node; i >= 0; i = model.parent[i]) if (TV.foldedNow(layout, collapsed, i)) shown = i;
        ctx.strokeStyle = TV.markColors(scene).selected;
        ctx.lineWidth = 2;
        // A wedge many screens across has an outline thousands of times the view long, and a dash for every few pixels of
        // it is slow to lay out where there is no GPU: it is drawn unbroken then.
        const size = TV.nodePixels(scene, shown);
        if (layout.kind === "rectangular" || Math.max(size.right - size.left, size.bottom - size.top) < TV.DASH_LIMIT_PX) ctx.setLineDash([6, 4]);
        if (layout.kind === "rectangular") {
            const box = TV.nodePixels(scene, shown);
            const named = view.sy >= TV.LABEL_PX;
            // Only the part near the view is drawn, so that a clade a thousand screens tall is no long dash to draw.
            const left = Math.max(-40, box.x0 - 3);
            const right = Math.min(width + 40, box.reach + (named ? LABEL_REACH_PX : 8));
            const top = Math.max(-40, box.top - 2);
            const bottom = Math.min(height + 40, box.bottom + 2);
            if (right > left && bottom > top) ctx.strokeRect(left, top, right - left, bottom - top);
        } else {
            const path = TV.newPath(ctx);
            layout.wedge(shown, scratch);
            addWedge(path, scratch, view);
            ctx.stroke(path);
        }
        ctx.setLineDash([]);
    }

    // A ring at the tip of each leaf the search found that is in view; a short tick where its row is too thin for one.
    // A leaf inside a collapsed clade has no tip: the clade's shape is outlined instead (paintTree).
    TV.drawMatches = function (ctx, scene, width, height, fullTree) {
        const matches = scene.matches;
        if (!matches || !matches.length) return;
        const { model, layout, view, palette } = scene;
        const rectangular = layout.kind === "rectangular";
        const hidden = scene.leafHidden;
        const live = layout.live;
        // A rectangular tree's matches are sorted by row, so those above the view are skipped by a search.
        const first = rectangular ? firstInView(layout, view, matches) : 0;
        // A thin row, or so many matches that rings would be a smear, get a small mark instead of a ring.
        const detailSize = rectangular ? view.sy : TV.leafDetail(layout, view, 1, fullTree).size;
        const thin = rectangular ? view.sy < 6 : (fullTree ? detailSize < 6 : matches.length > 1500);
        ctx.lineWidth = 1.5;
        for (let m = first; m < matches.length; m++) {
            const leaf = matches[m];
            if (hidden && hidden[leaf]) continue;
            const node = model.leafNode[leaf];
            if (live && !live[node]) continue;
            const y = view.oy + layout.y[node] * view.sy;
            if (rectangular && y > height + 8) break;
            const x = view.ox + layout.x[node] * view.sx;
            if (x < -LABEL_REACH_PX || x > width + 8 || y < -8 || y > height + 8) continue;
            // The marks are all in the theme colour; the one the search stands on is solid, and the others see through.
            const current = m === scene.current;
            ctx.strokeStyle = palette.match;
            ctx.fillStyle = current ? palette.match : palette.matchSoft;
            if (thin) {
                ctx.fillStyle = palette.match;
                if (rectangular) ctx.fillRect(x, y - 1, current ? 22 : 14, 2); else ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
            } else {
                const size = rectangular ? view.sy : TV.leafDetail(layout, view, 1).size;
                const radius = Math.min(8, Math.max(3.5, size * 0.45));
                ctx.beginPath();
                ctx.arc(x, y, radius, 0, 2 * Math.PI);
                ctx.fill();
                ctx.stroke();
            }
        }
    };

    // Highlight internal clades matched by clade-name/attribute search or active Branch Data rules.
    TV.drawNodeHighlights = function (ctx, scene, width, height) {
        const cladeMatches = scene.cladeMatches;
        const bd = scene.branchData;
        const ruleMatches = bd && bd.matchedNodes;
        const hasClades = cladeMatches && cladeMatches.length > 0;
        const hasRules = ruleMatches && ruleMatches.length > 0;
        if (!hasClades && !hasRules) return 0;
        const { model, layout, view, palette, collapsed } = scene;
        const live = layout.live;
        const snap = TV.snapFor(layout);
        const stemPath = TV.newPath(ctx);
        const dotPath = TV.newPath(ctx);
        const foldedWedges = TV.newPath(ctx);
        const seenNodes = new Set();
        const seenFolded = new Set();
        let drawn = 0;
        const markNode = (node) => {
            if (seenNodes.has(node) || (live && !live[node])) return;
            seenNodes.add(node);
            if (collapsed) {
                let foldedAncestor = -1;
                for (let p = model.parent[node]; p >= 0; p = model.parent[p]) {
                    if (TV.foldedNow(layout, collapsed, p)) foldedAncestor = p;
                }
                if (foldedAncestor >= 0) {
                    if (!seenFolded.has(foldedAncestor)) {
                        seenFolded.add(foldedAncestor);
                        layout.wedge(foldedAncestor, scratch);
                        addWedge(foldedWedges, scratch, view);
                    }
                    return;
                }
            }
            layout.stem(node, scratch);
            addStem(stemPath, scratch, view, snap);
            const nx = view.ox + scratch[2] * view.sx;
            const ny = view.oy + scratch[3] * view.sy;
            if (nx >= -12 && nx <= width + 12 && ny >= -12 && ny <= height + 12) {
                dotPath.moveTo(nx + 4.5, ny);
                dotPath.arc(nx, ny, 4.5, 0, 2 * Math.PI);
                drawn++;
            }
        };
        if (hasClades) for (let i = 0; i < cladeMatches.length; i++) markNode(cladeMatches[i]);
        if (hasRules) for (let i = 0; i < ruleMatches.length; i++) markNode(ruleMatches[i]);
        ctx.strokeStyle = palette.match;
        ctx.lineWidth = 2.5;
        strokeLines(ctx, stemPath);
        if (seenFolded.size) {
            ctx.lineWidth = 2;
            strokeLines(ctx, foldedWedges);
        }
        ctx.fillStyle = palette.matchSoft;
        ctx.fill(dotPath);
        ctx.strokeStyle = palette.match;
        ctx.lineWidth = 1.5;
        ctx.stroke(dotPath);
        // Active stepped clade or rule match gets a crisp outer ring.
        const focusNodes = [];
        if (hasRules && bd.matchedStep >= 0 && bd.matchedStep < ruleMatches.length) {
            focusNodes.push(ruleMatches[bd.matchedStep]);
        }
        const leafMatchCount = scene.matches ? scene.matches.length : 0;
        if (hasClades && scene.current >= leafMatchCount && scene.current - leafMatchCount < cladeMatches.length) {
            focusNodes.push(cladeMatches[scene.current - leafMatchCount]);
        }
        for (const node of focusNodes) {
            if (live && !live[node]) continue;
            layout.stem(node, scratch);
            const nx = view.ox + scratch[2] * view.sx;
            const ny = view.oy + scratch[3] * view.sy;
            if (nx >= -16 && nx <= width + 16 && ny >= -16 && ny <= height + 16) {
                ctx.strokeStyle = palette.match;
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.arc(nx, ny, 7.5, 0, 2 * Math.PI);
                ctx.stroke();
            }
        }
        return drawn;
    };

    // The strip at the right edge of a rectangular tree: the whole tree top to bottom, the rows in view as a thumb, a
    // tick for each match.
    TV.drawRuler = function (ctx, scene, width, height) {
        const { model, view, palette } = scene;
        const left = width - TV.RULER_WIDTH;
        ctx.globalAlpha = 0.85;
        ctx.fillStyle = palette.ruler;
        ctx.fillRect(left, 0, TV.RULER_WIDTH, height);
        ctx.globalAlpha = 1;
        const rows = scene.layout.height;
        const live = scene.layout.live;
        const rowOf = (leaf) => scene.layout.y[model.leafNode[leaf]];
        const top = Math.max(0, -view.oy / view.sy / rows) * height;
        const bottom = Math.min(1, (height - view.oy) / view.sy / rows) * height;
        ctx.globalAlpha = 0.5;
        ctx.fillStyle = palette.thumb;
        ctx.fillRect(left + 1, top, TV.RULER_WIDTH - 2, Math.max(6, bottom - top));
        ctx.globalAlpha = 1;
        // The leaves the network has selected, under the matches.
        // One tick per pixel row at most: a few thousand leaves cost no more than the ruler is tall.
        const ticks = (leaves, color) => {
            ctx.fillStyle = color;
            let drawn = -1;
            for (let m = 0; m < leaves.length; m++) {
                if (live && !live[model.leafNode[leaves[m]]]) continue;
                const y = Math.round(rowOf(leaves[m]) / rows * height);
                if (y !== drawn) {
                    ctx.fillRect(left + 2, y - 1, TV.RULER_WIDTH - 4, 2);
                    drawn = y;
                }
            }
        };
        const marks = TV.markColors(scene);
        if (scene.selection && scene.selection.connected && scene.selection.connected.length) ticks(scene.selection.connected, marks.connected);
        if (scene.selection && scene.selection.leaves.length) ticks(scene.selection.leaves, marks.selected);
        if (scene.matches && scene.matches.length) ticks(scene.matches, palette.match);
        if (scene.branchData && scene.branchData.matchedLeaves && scene.branchData.matchedLeaves.length) {
            ticks(scene.branchData.matchedLeaves, palette.match);
        }
    };
})(window.TreeView);
