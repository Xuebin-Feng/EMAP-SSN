/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tree View's legend: what the colours of the network mean, as the Viewer's colour key says (tree_color.js decodes it).
 *
 * The key's layers are listed newest first. A layer of categories (clusters, colours chosen by name...) is a titled
 * group of rows, a swatch, a label and the number of leaves; a click marks the leaves of that row, as a search marks
 * what it finds, and the same row again takes the marks off. A layer of a gradient (a spectrum) is a bar of its colours
 * from its minimum to its maximum, with the rows of what the gradient leaves out (no value, say) under it; pressing or
 * dragging on the bar marks the leaves whose value is in the range it covers, and the arrow keys step through the bar
 * in sixteen bands. The leaves the key does not cover are listed last, by colour, under "Unlabelled colours".
 *
 * Every title and label comes from the Viewer, and a layout cache that somebody shared can put anything in them: they are
 * set as text, never as markup.
 */
window.TreeView = window.TreeView || {};

(function (TV) {
    "use strict";

    const state = TV.state;
    const $ = (id) => document.getElementById(id);
    // How many bands the arrow keys step through on a bar, and how much of the bar a press without a drag covers.
    const BANDS = 16;
    const CLICK_SPAN = 1 / 32;
    let legendOpen = true;

    function setIconOf(svg, name) {
        const use = svg.querySelector("use");
        if (use) use.setAttribute("href", "#i-" + name);
    }

    function number(value) {
        return String(Number(value.toPrecision(4)));
    }

    function element(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    // One row: a button that marks (or unmarks) `leaves`, named `key`.
    function rowOf(key, css, label, count, title, leaves) {
        const item = element("li");
        const button = element("button", "legend-row");
        button.type = "button";
        button.dataset.key = key;
        button.setAttribute("aria-pressed", String(state.legendMark === key));
        button.title = title;
        const swatch = element("span", "swatch");
        swatch.style.backgroundColor = css;
        const name = element("span", "name", label);
        // The label is cut short by the row's room: the whole of it is the title (the row's own title says what it does).
        name.title = label;
        const total = element("span", "count", count.toLocaleString());
        button.append(swatch, name, total);
        button.addEventListener("click", () => {
            if (state.legendMark === key) TV.clearLegendMark(); else markWith(key, leaves(), null);
        });
        item.appendChild(button);
        return item;
    }

    function markWith(key, leaves, range) {
        if (state.branchData) {
            state.branchData.customLegendMark = null;
            state.branchData.customLegendRange = null;
        }
        state.cladeMatches = new Int32Array(0);
        state.legendMark = key;
        state.legendRange = range;
        TV.markLeaves(leaves);
        refreshLegendMarks();
    }

    // Take the marks of the legend off (a search that replaces them, a new colour state, or the same entry pressed again).
    TV.clearLegendMark = function () {
        if (state.legendMark === null) return;
        state.legendMark = null;
        state.legendRange = null;
        TV.markLeaves(new Int32Array(0));
        refreshLegendMarks();
    };

    // The marks without a new tree view of the list: pressed rows, the bands and the range lines of the bars.
    function refreshLegendMarks() {
        const bd = state.branchData;
        const customMark = bd ? bd.customLegendMark : null;
        const activeRange = bd && bd.customColors ? bd.customLegendRange : state.legendRange;
        for (const button of $("legend-list").querySelectorAll(".legend-row")) {
            const key = button.dataset.key || "";
            const pressed = key.startsWith("custom-") || key.startsWith("shape:")
                ? customMark === key
                : state.legendMark === key;
            button.setAttribute("aria-pressed", String(pressed));
        }
        for (const wrap of $("legend-list").querySelectorAll(".legend-scale")) {
            if (!wrap.querySelector(".legend-band")) continue;
            const range = activeRange && String(activeRange.layer) === wrap.dataset.layer ? activeRange : null;
            showRange(wrap, range);
        }
        const actions = $("legend-custom-actions");
        if (actions) {
            const hasMark = customMark !== null;
            actions.hidden = !hasMark;
            const sel = $("legend-custom-select");
            if (sel && hasMark && state.model) {
                const netColors = state.colors && state.colors.leafClass.length === state.model.leafCount ? state.colors : null;
                let inNet = 0;
                for (let i = 0; i < state.matches.length; i++) {
                    const k = state.matches[i];
                    if (state.model.viewerNode[k] >= 0 && (!netColors || netColors.leafClass[k] !== TV.NO_CLASS)) inNet++;
                }
                sel.disabled = inNet < 1;
            }
        }
    }

    // The range a bar shows as marked, or none.
    function showRange(wrap, range) {
        const band = wrap.querySelector(".legend-band");
        const line = wrap.querySelector(".legend-range");
        const clear = wrap.querySelector(".legend-clear");
        const slider = wrap.querySelector(".legend-bar");
        const min = Number(wrap.dataset.min);
        const max = Number(wrap.dataset.max);
        band.hidden = !range;
        line.hidden = !range;
        clear.hidden = !range;
        // The slider says the range to a screen reader whether or not the line below the bar is shown: its value is where the
        // range starts, and its text is the range, which is announced as each arrow key moves it.
        slider.setAttribute("aria-valuenow", String(Number((range ? Math.min(max, Math.max(min, range.low)) : min).toPrecision(8))));
        slider.setAttribute("aria-valuetext", range ? t("{low} to {high}", { low: number(range.low), high: number(range.high) }) : t("No range marked"));
        if (!range) return;
        const span = max - min;
        const from = span > 0 ? (range.low - min) / span : 0;
        const to = span > 0 ? (range.high - min) / span : 1;
        band.style.left = (Math.min(1, Math.max(0, from)) * 100) + "%";
        band.style.width = (Math.min(1, Math.max(0, to - from)) * 100) + "%";
        line.textContent = t("{low} to {high}", { low: number(range.low), high: number(range.high) });
    }

    // Mark the leaves of `layer` whose value is from the share `a` to the share `b` of the bar (0 to 1, either way round).
    TV.markBarRange = function (layer, a, b) {
        const lowShare = Math.min(1, Math.max(0, Math.min(a, b)));
        const highShare = Math.min(1, Math.max(0, Math.max(a, b)));
        const span = layer.max - layer.min;
        const range = { layer: layer.index, low: layer.min + span * lowShare, high: layer.min + span * highShare };
        markWith("range:" + layer.index, TV.leavesInRange(layer, range.low, range.high), range);
    };

    function barOf(layer) {
        const wrap = element("div", "legend-scale");
        wrap.dataset.layer = String(layer.index);
        wrap.dataset.min = String(layer.min);
        wrap.dataset.max = String(layer.max);
        const bar = element("div", "legend-bar");
        bar.tabIndex = 0;
        // One marked range that the arrow keys step along the bar, so one slider: its value is where the range starts.
        bar.setAttribute("role", "slider");
        bar.setAttribute("aria-valuemin", String(layer.min));
        bar.setAttribute("aria-valuemax", String(layer.max));
        bar.setAttribute("aria-valuenow", String(layer.min));
        const hint = t("Press or drag to mark the leaves with a value in that range");
        bar.title = hint;
        bar.setAttribute("aria-label", layer.title + ": " + hint);
        bar.style.backgroundImage = layer.stops.length > 1 ? "linear-gradient(to right, " + layer.stops.join(", ") + ")" : "none";
        if (layer.stops.length === 1) bar.style.backgroundColor = layer.stops[0];
        const band = element("div", "legend-band");
        band.hidden = true;
        bar.appendChild(band);
        const ends = element("div", "legend-ends");
        const low = element("span", "", number(layer.min));
        const high = element("span", "", number(layer.max));
        ends.append(low, high);
        const line = element("div", "legend-range");
        line.hidden = true;
        const clear = element("button", "legend-clear", t("Clear"));
        clear.type = "button";
        clear.hidden = true;
        clear.title = t("Take the marks off");
        clear.addEventListener("click", () => TV.clearLegendMark());
        const footer = element("div", "legend-range-line");
        footer.append(line, clear);
        wrap.append(bar, ends, footer);

        const shareAt = (event) => {
            const box = bar.getBoundingClientRect();
            return box.width > 0 ? Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) : 0;
        };
        let start = null;
        let moved = false;
        const cover = (end) => {
            if (!moved) TV.markBarRange(layer, start - CLICK_SPAN, start + CLICK_SPAN);
            else TV.markBarRange(layer, start, end);
        };
        bar.addEventListener("pointerdown", (event) => {
            if (event.button !== undefined && event.button !== 0) return;
            start = shareAt(event);
            moved = false;
            try { bar.setPointerCapture(event.pointerId); } catch (error) { /* a pointer the browser does not know */ }
            cover(start);
            event.preventDefault();
        });
        bar.addEventListener("pointermove", (event) => {
            if (start === null) return;
            const here = shareAt(event);
            if (!moved && Math.abs(here - start) * bar.getBoundingClientRect().width < 3) return;
            moved = true;
            cover(here);
        });
        const finish = () => { start = null; };
        bar.addEventListener("pointerup", finish);
        bar.addEventListener("pointercancel", finish);
        bar.addEventListener("keydown", (event) => {
            const marked = state.legendMark === "range:" + layer.index && state.legendRange;
            let band = marked ? Math.round(((state.legendRange.low - layer.min) / (layer.max - layer.min || 1)) * BANDS) : -1;
            if (event.key === "Escape") {
                TV.clearLegendMark();
            } else if (event.key === "ArrowRight" || event.key === "ArrowUp") {
                band = Math.min(BANDS - 1, band + 1);
            } else if (event.key === "ArrowLeft" || event.key === "ArrowDown") {
                band = Math.max(0, band - 1);
            } else if (event.key === "Home") {
                band = 0;
            } else if (event.key === "End") {
                band = BANDS - 1;
            } else {
                return;
            }
            event.preventDefault();
            if (event.key !== "Escape") TV.markBarRange(layer, band / BANDS, (band + 1) / BANDS);
        });
        return wrap;
    }

    function groupOf(title) {
        const group = element("section", "legend-group");
        const heading = element("h3", "legend-title", title);
        // A title cut short by the legend's width is read whole in its tooltip.
        heading.title = title;
        group.appendChild(heading);
        return group;
    }

    function customRowOf(key, row) {
        const item = element("li");
        const button = element("button", "legend-row");
        button.type = "button";
        button.dataset.key = key;
        const bd = state.branchData;
        button.setAttribute("aria-pressed", String(!!(bd && bd.customLegendMark === key)));
        button.title = t("Mark these nodes");
        const swatch = element("span", "swatch");
        swatch.style.backgroundColor = row.css;
        const name = element("span", "name", row.label);
        name.title = row.label;
        const total = element("span", "count", row.count.toLocaleString());
        button.append(swatch, name, total);
        button.addEventListener("click", () => {
            if (state.branchData && state.branchData.customLegendMark === key) TV.clearCustomLegendMark();
            else TV.markCustomLegend(key, row.nodes, row.leaves, null);
        });
        item.appendChild(button);
        return item;
    }

    function markCustomBarRange(customLegend, a, b) {
        const lowShare = Math.min(1, Math.max(0, Math.min(a, b)));
        const highShare = Math.min(1, Math.max(0, Math.max(a, b)));
        const span = customLegend.max - customLegend.min;
        const range = { layer: "custom", low: customLegend.min + span * lowShare, high: customLegend.min + span * highShare };
        const nodes = TV.customBarNodesInRange(customLegend.bar, range.low, range.high);
        const leaves = state.model ? TV.leavesUnderNodes(state.model, nodes) : new Int32Array(0);
        TV.markCustomLegend("custom-range", nodes, leaves, range);
    }

    function customBarOf(customLegend) {
        const wrap = element("div", "legend-scale");
        wrap.dataset.layer = "custom";
        wrap.dataset.min = String(customLegend.min);
        wrap.dataset.max = String(customLegend.max);
        const bar = element("div", "legend-bar");
        bar.tabIndex = 0;
        bar.setAttribute("role", "slider");
        bar.setAttribute("aria-valuemin", String(customLegend.min));
        bar.setAttribute("aria-valuemax", String(customLegend.max));
        bar.setAttribute("aria-valuenow", String(customLegend.min));
        const hint = t("Press or drag to mark nodes with a value in that range");
        bar.title = hint;
        bar.setAttribute("aria-label", customLegend.title + ": " + hint);
        bar.style.backgroundImage = customLegend.stops.length > 1 ? "linear-gradient(to right, " + customLegend.stops.join(", ") + ")" : "none";
        if (customLegend.stops.length === 1) bar.style.backgroundColor = customLegend.stops[0];
        const band = element("div", "legend-band");
        band.hidden = true;
        bar.appendChild(band);
        const ends = element("div", "legend-ends");
        const low = element("span", "", number(customLegend.min));
        const high = element("span", "", number(customLegend.max));
        ends.append(low, high);
        const line = element("div", "legend-range");
        line.hidden = true;
        const clear = element("button", "legend-clear", t("Clear"));
        clear.type = "button";
        clear.hidden = true;
        clear.title = t("Take the marks off");
        clear.addEventListener("click", () => TV.clearCustomLegendMark());
        const footer = element("div", "legend-range-line");
        footer.append(line, clear);
        wrap.append(bar, ends, footer);

        const shareAt = (event) => {
            const box = bar.getBoundingClientRect();
            return box.width > 0 ? Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) : 0;
        };
        let start = null;
        let moved = false;
        const cover = (end) => {
            if (!moved) markCustomBarRange(customLegend, start - CLICK_SPAN, start + CLICK_SPAN);
            else markCustomBarRange(customLegend, start, end);
        };
        bar.addEventListener("pointerdown", (event) => {
            if (event.button !== undefined && event.button !== 0) return;
            start = shareAt(event);
            moved = false;
            try { bar.setPointerCapture(event.pointerId); } catch (error) {}
            cover(start);
            event.preventDefault();
        });
        bar.addEventListener("pointermove", (event) => {
            if (start === null) return;
            const here = shareAt(event);
            if (!moved && Math.abs(here - start) * bar.getBoundingClientRect().width < 3) return;
            moved = true;
            cover(here);
        });
        const finish = () => { start = null; };
        bar.addEventListener("pointerup", finish);
        bar.addEventListener("pointercancel", finish);
        bar.addEventListener("keydown", (event) => {
            const bd = state.branchData;
            const marked = bd && bd.customLegendMark === "custom-range" && bd.customLegendRange;
            let bandIdx = marked ? Math.round(((bd.customLegendRange.low - customLegend.min) / (customLegend.max - customLegend.min || 1)) * BANDS) : -1;
            if (event.key === "Escape") TV.clearCustomLegendMark();
            else if (event.key === "ArrowRight" || event.key === "ArrowUp") bandIdx = Math.min(BANDS - 1, bandIdx + 1);
            else if (event.key === "ArrowLeft" || event.key === "ArrowDown") bandIdx = Math.max(0, bandIdx - 1);
            else if (event.key === "Home") bandIdx = 0;
            else if (event.key === "End") bandIdx = BANDS - 1;
            else return;
            event.preventDefault();
            if (event.key !== "Escape") markCustomBarRange(customLegend, bandIdx / BANDS, (bandIdx + 1) / BANDS);
        });
        return wrap;
    }

    // Inline 14x14 SVG glyph matching tree_data.js TV.drawShapePath for the categorical node-shape legend.
    function shapeIconOf(shape, css) {
        const NS = "http://www.w3.org/2000/svg";
        const svg = document.createElementNS(NS, "svg");
        svg.setAttribute("viewBox", "0 0 14 14");
        svg.setAttribute("aria-hidden", "true");
        svg.setAttribute("class", "shape-icon");
        let glyph;
        if (shape === "square") {
            glyph = document.createElementNS(NS, "rect");
            glyph.setAttribute("x", "2.5");
            glyph.setAttribute("y", "2.5");
            glyph.setAttribute("width", "9");
            glyph.setAttribute("height", "9");
        } else if (shape === "diamond") {
            glyph = document.createElementNS(NS, "polygon");
            glyph.setAttribute("points", "7,1.5 12.5,7 7,12.5 1.5,7");
        } else if (shape === "triangle") {
            glyph = document.createElementNS(NS, "polygon");
            glyph.setAttribute("points", "7,1.5 12.5,11.5 1.5,11.5");
        } else if (shape === "triangle-down") {
            glyph = document.createElementNS(NS, "polygon");
            glyph.setAttribute("points", "1.5,2.5 12.5,2.5 7,12.5");
        } else if (shape === "hexagon") {
            glyph = document.createElementNS(NS, "polygon");
            glyph.setAttribute("points", "7,1.5 11.8,4.25 11.8,9.75 7,12.5 2.2,9.75 2.2,4.25");
        } else if (shape === "star") {
            const pts = [];
            for (let k = 0; k < 10; k++) {
                const r = k % 2 === 0 ? 5.8 : 2.5;
                const a = -Math.PI / 2 + (Math.PI / 5) * k;
                pts.push((7 + r * Math.cos(a)).toFixed(2) + "," + (7 + r * Math.sin(a)).toFixed(2));
            }
            glyph = document.createElementNS(NS, "polygon");
            glyph.setAttribute("points", pts.join(" "));
        } else {
            glyph = document.createElementNS(NS, "circle");
            glyph.setAttribute("cx", "7");
            glyph.setAttribute("cy", "7");
            glyph.setAttribute("r", "5");
        }
        glyph.setAttribute("fill", css);
        svg.appendChild(glyph);
        return svg;
    }

    function shapeRowOf(entry) {
        const key = "shape:" + entry.code;
        const item = element("li");
        const button = element("button", "legend-row");
        button.type = "button";
        button.dataset.key = key;
        const bd = state.branchData;
        button.setAttribute("aria-pressed", String(!!(bd && bd.customLegendMark === key)));
        button.title = t("Mark these nodes");
        const icon = shapeIconOf(entry.shape, entry.css);
        const name = element("span", "name", entry.label);
        name.title = entry.label;
        const total = element("span", "count", entry.count.toLocaleString());
        button.append(icon, name, total);
        button.addEventListener("click", () => {
            if (state.branchData && state.branchData.customLegendMark === key) TV.clearCustomLegendMark();
            else TV.markCustomLegend(key, entry.nodes, entry.leaves, null);
        });
        item.appendChild(button);
        return item;
    }

    function customActionsBar(bd) {
        const actions = element("div", "legend-custom-actions");
        actions.id = "legend-custom-actions";
        actions.hidden = !bd || bd.customLegendMark === null;
        const selBtn = element("button", "btn btn-sm btn-primary", t("Select in network"));
        selBtn.type = "button";
        selBtn.id = "legend-custom-select";
        selBtn.title = t("Select the marked leaves in the network");
        selBtn.addEventListener("click", () => {
            if (!state.model || !state.matches.length) return;
            const netColors = state.colors && state.colors.leafClass.length === state.model.leafCount ? state.colors : null;
            const selectable = [];
            for (let i = 0; i < state.matches.length; i++) {
                const k = state.matches[i];
                if (state.model.viewerNode[k] >= 0 && (!netColors || netColors.leafClass[k] !== TV.NO_CLASS)) selectable.push(k);
            }
            if (selectable.length) TV.selectLeaves(Int32Array.from(selectable), "replace");
        });
        const clearBtn = element("button", "btn btn-sm", t("Clear"));
        clearBtn.type = "button";
        clearBtn.id = "legend-custom-clear";
        clearBtn.addEventListener("click", () => TV.clearCustomLegendMark());
        actions.append(selBtn, clearBtn);
        return actions;
    }

    // Append active Phase 3 overlay legends (node shapes, HPD error bars, branch width, low-support emphasis).
    function appendOverlayLegends(list) {
        const bd = state.branchData;
        const model = state.model;
        if (!bd || !model) return { any: false, hasInteractive: false };
        let any = false;
        let hasInteractive = false;
        const shapeScheme = bd.shapeAttr !== "off" && TV.shapeSchemeOf ? TV.shapeSchemeOf(model, bd.shapeAttr) : null;
        if (shapeScheme && shapeScheme.entries.length) {
            const group = groupOf(t("Node shapes: {name}", { name: shapeScheme.title }));
            const rows = element("ul", "legend-rows");
            for (const entry of shapeScheme.entries) rows.appendChild(shapeRowOf(entry));
            group.appendChild(rows);
            list.appendChild(group);
            any = true;
            hasInteractive = true;
        }
        const rangeSpec = bd.hpdAttr !== "off" && TV.rangeBarSpec ? TV.rangeBarSpec(model, state.layout, bd.hpdAttr) : null;
        if (rangeSpec) {
            const group = groupOf(t("Error bars"));
            const note = element("div", "legend-note");
            const swatch = element("span", "legend-hpd-swatch");
            const label = element("span", "", rangeSpec.title);
            note.append(swatch, label);
            group.appendChild(note);
            list.appendChild(group);
            any = true;
        }
        const widthSpec = bd.widthSource !== "off" && TV.widthSpecOf ? TV.widthSpecOf(model, bd.widthSource) : null;
        if (widthSpec) {
            const group = groupOf(t("Branch width: {name}", { name: widthSpec.title }));
            group.appendChild(element("div", "legend-note", number(widthSpec.min) + " – " + number(widthSpec.max)));
            list.appendChild(group);
            any = true;
        }
        if (bd.lowSupportStyle !== "off" && bd.lowSupportCutoff !== null && bd.lowSupportCutoff !== undefined) {
            const group = groupOf(t("Low support"));
            const styleText = bd.lowSupportStyle === "dim"
                ? t("Dimmed (< {cutoff})", { cutoff: TV.formatDataNumber(bd.lowSupportCutoff) })
                : bd.lowSupportStyle === "dash"
                    ? t("Dashed (< {cutoff})", { cutoff: TV.formatDataNumber(bd.lowSupportCutoff) })
                    : t("Dimmed and dashed (< {cutoff})", { cutoff: TV.formatDataNumber(bd.lowSupportCutoff) });
            group.appendChild(element("div", "legend-note", styleText));
            list.appendChild(group);
            any = true;
        }
        return { any, hasInteractive };
    }

    // Append active Evolution marker overlay legend (e.g. co-evolution site markers) cleanly without disturbing SSN colours.
    function appendEvoOverlayLegend(list) {
        const spec = TV.evo && TV.evo.legendOverlaySpec ? TV.evo.legendOverlaySpec() : null;
        if (!spec || !spec.markers || !spec.markers.length) return false;
        const group = groupOf(spec.title);
        const rows = element("ul", "legend-rows");
        for (const m of spec.markers) {
            const item = element("li");
            const row = element("div", "legend-row");
            const glyph = shapeIconOf(m.shape, m.color);
            const name = element("span", "name", m.label);
            name.title = m.label;
            row.append(glyph, name);
            if (m.count !== undefined && m.count !== null) {
                row.appendChild(element("span", "count", Number(m.count).toLocaleString()));
            }
            item.appendChild(row);
            rows.appendChild(item);
        }
        group.appendChild(rows);
        list.appendChild(group);
        return true;
    }

    // Build a static gradient bar for evolutionary branch coloring (e.g. Mutation Burst).
    function evoGradientOf(evoLegend) {
        const wrap = element("div", "legend-scale");
        const bar = element("div", "legend-bar");
        bar.style.cursor = "default";
        bar.style.backgroundImage = evoLegend.stops.length > 1
            ? "linear-gradient(to right, " + evoLegend.stops.join(", ") + ")"
            : "none";
        if (evoLegend.stops.length === 1) bar.style.backgroundColor = evoLegend.stops[0];
        const ends = element("div", "legend-ends");
        const low = element("span", "", number(evoLegend.min));
        const high = element("span", "", number(evoLegend.max));
        ends.append(low, high);
        wrap.append(bar, ends);
        return wrap;
    }

    // The legend: when evolutionary branch colouring or opt-in branch colouring is active, show that palette with a reset to network colours;
    // otherwise show the layers of the network colour key, newest first, then unlabelled colours. Active visual
    // overlays (node shapes, HPD bars, branch width, low support, evolution markers) append cleanly underneath.
    TV.showLegend = function () {
        const legend = $("legend");
        const list = $("legend-list");
        list.replaceChildren();
        const bd = state.branchData;
        const evoLegend = state.evoColors && state.evoColors.legend;
        if (evoLegend) {
            legend.classList.toggle("shown", true);
            const topBar = element("div", "legend-custom-bar");
            topBar.appendChild(element("span", "", t("Evolution")));
            const reset = element("button", "btn btn-sm", t("Network colours"));
            reset.type = "button";
            reset.id = "legend-reset-evo";
            reset.addEventListener("click", () => {
                if (TV.evo && TV.evo.clearColoring) TV.evo.clearColoring();
            });
            topBar.appendChild(reset);
            list.appendChild(topBar);

            const group = groupOf(evoLegend.title);
            if (evoLegend.kind === "gradient" && evoLegend.stops && evoLegend.stops.length) {
                group.appendChild(evoGradientOf(evoLegend));
            } else if (evoLegend.rows && evoLegend.rows.length) {
                const rows = element("ul", "legend-rows");
                const markTitle = t("Mark these leaves");
                evoLegend.rows.forEach((row, idx) => {
                    if (row.leaves && row.leaves.length) {
                        rows.appendChild(rowOf("evo-row:" + idx, row.css, row.label, row.count, markTitle, () => row.leaves));
                    } else {
                        const item = element("li");
                        const div = element("div", "legend-row");
                        const swatch = element("span", "swatch");
                        swatch.style.backgroundColor = row.css;
                        const name = element("span", "name", row.label);
                        name.title = row.label;
                        div.append(swatch, name);
                        if (row.count !== undefined) div.appendChild(element("span", "count", Number(row.count).toLocaleString()));
                        item.appendChild(div);
                        rows.appendChild(item);
                    }
                });
                group.appendChild(rows);
            }
            list.appendChild(group);
            appendEvoOverlayLegend(list);
            appendOverlayLegends(list);

            list.hidden = !legendOpen;
            $("legend-toggle").setAttribute("aria-expanded", String(legendOpen));
            setIconOf($("legend-icon"), legendOpen ? "chevron-up" : "chevron-down");
            refreshLegendMarks();
            return;
        }
        const customLegend = bd && bd.customColors && bd.customColors.legend;
        if (customLegend) {
            legend.classList.toggle("shown", true);
            const topBar = element("div", "legend-custom-bar");
            topBar.appendChild(element("span", "", t("Branch colour")));
            const reset = element("button", "btn btn-sm", t("Network colours"));
            reset.type = "button";
            reset.id = "legend-reset-network";
            reset.addEventListener("click", () => {
                if (TV.clearCustomLegendMark) TV.clearCustomLegendMark();
                if (TV.setColorSource) TV.setColorSource("network");
            });
            topBar.appendChild(reset);
            list.appendChild(topBar);

            const group = groupOf(customLegend.title);
            if (customLegend.kind === "gradient" && customLegend.bar && customLegend.bar.count > 0) {
                group.appendChild(customBarOf(customLegend));
            } else if (customLegend.rows && customLegend.rows.length) {
                const rows = element("ul", "legend-rows");
                customLegend.rows.forEach((row, idx) => rows.appendChild(customRowOf("custom-row:" + idx, row)));
                group.appendChild(rows);
            }
            list.appendChild(group);
            appendEvoOverlayLegend(list);
            appendOverlayLegends(list);
            list.appendChild(customActionsBar(bd));

            list.hidden = !legendOpen;
            $("legend-toggle").setAttribute("aria-expanded", String(legendOpen));
            setIconOf($("legend-icon"), legendOpen ? "chevron-up" : "chevron-down");
            refreshLegendMarks();
            return;
        }
        const colors = state.colors;
        const layers = colors ? colors.layers : [];
        const unlabelled = colors ? colors.unlabelled : [];
        if (layers.length > 0 || unlabelled.length > 0) {
            const rowTitle = t("Mark these leaves");
            for (const layer of layers) {
                const group = groupOf(layer.title);
                if (layer.kind === "gradient") {
                    if (layer.scheme) {
                        const scheme = element("div", "legend-scheme", layer.scheme);
                        scheme.title = layer.scheme;
                        group.appendChild(scheme);
                    }
                    if (layer.bar.count > 0 && layer.min !== null && layer.max !== null) group.appendChild(barOf(layer));
                }
                if (layer.rows.length > 0) {
                    const rows = element("ul", "legend-rows");
                    layer.rows.forEach((row, slot) => rows.appendChild(
                        rowOf("row:" + layer.index + ":" + slot, row.css, row.label, row.count, rowTitle, () => row.leaves)));
                    group.appendChild(rows);
                }
                list.appendChild(group);
            }
            if (unlabelled.length > 0) {
                const group = groupOf(t("Unlabelled colours"));
                const rows = element("ul", "legend-rows");
                for (const entry of unlabelled) {
                    rows.appendChild(rowOf("colour:" + entry.cls, entry.css, entry.hex, entry.count,
                        t("Mark the leaves of this colour"), () => TV.unlabelledLeavesOfClass(colors, entry.cls)));
                }
                group.appendChild(rows);
                list.appendChild(group);
            }
        }
        const overlays = appendOverlayLegends(list);
        const hasEvoOverlay = appendEvoOverlayLegend(list);
        if (overlays.hasInteractive) list.appendChild(customActionsBar(bd));
        legend.classList.toggle("shown", layers.length > 0 || unlabelled.length > 0 || overlays.any || hasEvoOverlay);
        list.hidden = !legendOpen;
        $("legend-toggle").setAttribute("aria-expanded", String(legendOpen));
        setIconOf($("legend-icon"), legendOpen ? "chevron-up" : "chevron-down");
        refreshLegendMarks();
    };

    TV.refreshLegendMarks = refreshLegendMarks;

    TV.toggleLegend = function () {
        legendOpen = !legendOpen;
        TV.showLegend();
    };
})(window.TreeView);
