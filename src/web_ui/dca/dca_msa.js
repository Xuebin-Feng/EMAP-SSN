/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Virtualized 60 fps HiDPI Canvas Multiple Sequence Alignment (MSA) viewer for
 * EMAP-SSN's MSA & DCA Studio. Renders sticky sequence gutter, sticky position
 * ruler with conservation/occupancy sparklines and consensus strip, main tiled
 * alignment grid backed by a 2D block LRU cache, and a sticky right Pinned Pair
 * Dock for side-by-side co-variation inspection.
 */
window.DcaStudio = window.DcaStudio || {};

(function (DS) {
    "use strict";

    const ROW_BLOCK = 64;
    const COL_BLOCK = 128;
    const MAX_FETCH_COL_BLOCKS = 16; // Up to 2048 columns per coalesced Full-view slice
    const MAX_SLICE_BLOCKS = 256;
    const MAX_META_BLOCKS = 320;
    const MAX_SCROLL_DIM = 8000000;

    const GUTTER_W = 186;
    const RULER_H = 54;
    const DOCK_W = 132;

    const DEFAULT_ZOOMED_CELL_W = 14;
    const MIN_READABLE_CELL_W = 10;
    const MAX_CELL_W = 28;
    const MIN_FIT_CELL_W = 0.5;
    const ROW_H = 20;
    const LABEL_FONT = 11.5;

    function niceTickStep(minCols) {
        if (minCols <= 1) return 1;
        const steps = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000];
        for (const s of steps) {
            if (s >= minCols) return s;
        }
        return Math.ceil(minCols / 1000) * 1000;
    }

    // Chemistry palette (Light & Dark variants tuned for crisp Studio Theme legibility)
    const CHEM_LIGHT = {
        K: ["#dbeafe", "#1e3a8a"], R: ["#dbeafe", "#1e3a8a"],
        H: ["#cffafe", "#155e75"],
        D: ["#fee2e2", "#991b1b"], E: ["#fee2e2", "#991b1b"],
        S: ["#dcfce7", "#166534"], T: ["#dcfce7", "#166534"],
        N: ["#dcfce7", "#166534"], Q: ["#dcfce7", "#166534"],
        A: ["#fef3c7", "#92400e"], V: ["#fef3c7", "#92400e"],
        I: ["#fef3c7", "#92400e"], L: ["#fef3c7", "#92400e"],
        M: ["#fef3c7", "#92400e"],
        F: ["#ede9fe", "#5b21b6"], W: ["#ede9fe", "#5b21b6"], Y: ["#ede9fe", "#5b21b6"],
        C: ["#fef08a", "#854d0e"],
        G: ["#ffedd5", "#9a3412"],
        P: ["#fce7f3", "#9d174d"],
    };

    const CHEM_DARK = {
        K: ["#1e3a8a", "#dbeafe"], R: ["#1e3a8a", "#dbeafe"],
        H: ["#164e63", "#cffafe"],
        D: ["#7f1d1d", "#fee2e2"], E: ["#7f1d1d", "#fee2e2"],
        S: ["#14532d", "#dcfce7"], T: ["#14532d", "#dcfce7"],
        N: ["#14532d", "#dcfce7"], Q: ["#14532d", "#dcfce7"],
        A: ["#452b0d", "#fde68a"], V: ["#452b0d", "#fde68a"],
        I: ["#452b0d", "#fde68a"], L: ["#452b0d", "#fde68a"],
        M: ["#452b0d", "#fde68a"],
        F: ["#3b1d6a", "#ede9fe"], W: ["#3b1d6a", "#ede9fe"], Y: ["#3b1d6a", "#ede9fe"],
        C: ["#5c4807", "#fef08a"],
        G: ["#5c250b", "#fed7aa"],
        P: ["#5e173a", "#fbcfe8"],
    };

    // Kyte-Doolittle hydropathy values normalized to [-4.5, +4.5]
    const KD_HYDRO = {
        I: 4.5, V: 4.2, L: 3.8, F: 2.8, C: 2.5, M: 1.9, A: 1.8,
        G: -0.4, T: -0.7, S: -0.8, W: -0.9, Y: -1.3, P: -1.6,
        H: -3.2, E: -3.5, Q: -3.5, D: -3.5, N: -3.5, K: -3.9, R: -4.5,
    };

    function hydroColor(aa, dark) {
        const score = KD_HYDRO[aa];
        if (score === undefined) return null;
        const u = Math.max(-1, Math.min(1, score / 4.5));
        if (dark) {
            if (u >= 0) {
                const r = Math.round(39 + u * 115);
                const g = Math.round(39 + u * 52);
                const b = Math.round(42 - u * 24);
                return [`rgb(${r},${g},${b})`, u > 0.35 ? "#fef3c7" : "#e4e4e7"];
            }
            const a = -u;
            const r = Math.round(39 - a * 18);
            const g = Math.round(39 + a * 34);
            const b = Math.round(42 + a * 118);
            return [`rgb(${r},${g},${b})`, a > 0.35 ? "#dbeafe" : "#e4e4e7"];
        }
        if (u >= 0) {
            const r = Math.round(244 + u * 10);
            const g = Math.round(244 - u * 62);
            const b = Math.round(245 - u * 140);
            return [`rgb(${r},${g},${b})`, u > 0.55 ? "#7c2d12" : "#18181b"];
        }
        const a = -u;
        const r = Math.round(244 - a * 92);
        const g = Math.round(244 - a * 40);
        const b = Math.round(245 + a * 9);
        return [`rgb(${r},${g},${b})`, a > 0.55 ? "#1e3a8a" : "#18181b"];
    }

    function lruGet(map, key) {
        if (!map.has(key)) return undefined;
        const val = map.get(key);
        map.delete(key);
        map.set(key, val);
        return val;
    }

    function lruSet(map, key, val, limit) {
        if (map.has(key)) map.delete(key);
        map.set(key, val);
        while (map.size > limit) {
            const first = map.keys().next().value;
            map.delete(first);
        }
    }

    function isGap(ch) {
        return !ch || ch === "-" || ch === "." || ch === " ";
    }

    class MsaViewer {
        constructor(options) {
            this.bodyEl = options.bodyEl;
            this.scrollerEl = options.scrollerEl;
            this.spacerEl = options.spacerEl;
            this.canvas = options.canvas;
            this.ctx = this.canvas.getContext("2d");
            this.tooltipEl = options.tooltipEl;
            this.dockControlsEl = options.dockControlsEl;
            this.emptyInlineEl = options.emptyInlineEl;

            this.onFocusNode = options.onFocusNode || (() => {});
            this.onSelectNodes = options.onSelectNodes || (() => {});
            this.onColorColumn = options.onColorColumn || (() => {});
            this.onZoomChange = options.onZoomChange || (() => {});

            this.index = null;
            this.colorScheme = "chemistry";
            this.cellW = DEFAULT_ZOOMED_CELL_W;
            this.lastZoomedCellW = DEFAULT_ZOOMED_CELL_W;
            this.fitFull = false;
            this.focusPair = null; // [col_i, col_j] actual 0-based MSA column indices
            this.focusPairLabels = null; // [label_i, label_j]
            this.colToDisplay = new Map(); // actual MSA col_idx -> displayed col index

            this.sliceCache = new Map();
            this.rowMetaCache = new Map();
            this.inFlight = new Set();

            this.selectedNodes = new Set();
            this.hasLiveSelection = false;
            this.highlightedNode = null;

            this.scrollScaleY = 1;
            this.viewportW = 0;
            this.viewportH = 0;
            this.dpr = window.devicePixelRatio || 1;
            this.rafId = 0;

            this.hoverInfo = null;
            this.lastClickedRow = -1;
            this.gutterDrag = null; // { startRow, currentRow, additive, moved }
            this.flashCol = -1;
            this.flashUntil = 0;

            this.palette = this._readThemePalette();
            this._bindEvents();
        }

        _readThemePalette() {
            const style = getComputedStyle(document.documentElement);
            const dark = document.documentElement.getAttribute("data-theme") === "dark";
            const get = (prop, fallback) => (style.getPropertyValue(prop) || "").trim() || fallback;
            return {
                dark,
                bgCanvas: get("--canvas-bg", dark ? "#111113" : "#fafafa"),
                bgCard: get("--bg-card", dark ? "#18181b" : "#ffffff"),
                bgMuted: get("--bg-muted", dark ? "#27272a" : "#f4f4f5"),
                bgInset: get("--bg-inset", dark ? "#111113" : "#fafafa"),
                border: get("--border-color", dark ? "#27272a" : "#e4e4e7"),
                textPrimary: get("--text-primary", dark ? "#fafafa" : "#09090b"),
                textSoft: get("--text-soft", dark ? "#d4d4d8" : "#3f3f46"),
                textSecondary: get("--text-secondary", dark ? "#a1a1aa" : "#52525b"),
                textSubtle: get("--text-subtle", dark ? "#8e8e96" : "#71717a"),
                textDisabled: get("--text-disabled", dark ? "#52525b" : "#a1a1aa"),
                accent: get("--accent", dark ? "#8289ff" : "#5b5bd6"),
                accentSoft: get("--accent-soft", dark ? "#24264d" : "#e9ecfc"),
                selection: get("--selection", dark ? "rgba(130, 137, 255, 0.16)" : "rgba(91, 91, 214, 0.1)"),
                warning: get("--warning", dark ? "#fbbf24" : "#b45309"),
                fontSans: get("--font-family", "sans-serif"),
                fontMono: get("--font-mono", "monospace"),
            };
        }

        refreshTheme() {
            this.palette = this._readThemePalette();
            this.requestRender();
        }

        setColorScheme(scheme) {
            this.colorScheme = scheme || "chemistry";
            this.requestRender();
        }

        _fitCellW() {
            const nCols = this.index ? (this.index.n_cols || 0) : 0;
            if (!nCols) return DEFAULT_ZOOMED_CELL_W;
            const availW = this._gridWidth();
            return Math.max(MIN_FIT_CELL_W, Math.min(MAX_CELL_W, availW / nCols));
        }

        _isFullFitActive() {
            if (this.fitFull) return true;
            if (!this.index || !this.index.n_cols) return false;
            const fitW = this._fitCellW();
            return fitW < MAX_CELL_W && Math.abs(this.cellW - fitW) <= Math.max(0.05, fitW * 0.02);
        }

        _emitZoomState() {
            this.onZoomChange(this._isFullFitActive() ? "full" : "zoomed", this.cellW);
        }

        setZoom(mode) {
            if (mode !== "full" && mode !== "zoomed") return;
            this._syncCanvasMetrics();
            const topRow = this._scrollRowFloat();
            if (mode === "full") {
                if (!this.fitFull && this.cellW >= MIN_READABLE_CELL_W) {
                    this.lastZoomedCellW = this.cellW;
                }
                this.fitFull = true;
                this.cellW = this._fitCellW();
                this._updateSpacerSize();
                this.scrollerEl.scrollLeft = 0;
                this._setScrollTopForRow(topRow);
                this._emitZoomState();
                this.requestRender();
                return;
            }
            const wasFit = this.fitFull;
            const oldCellW = this.cellW;
            const centerCol = this.index ? (this.scrollerEl.scrollLeft + (this._gridWidth() * 0.5)) / oldCellW : 0;
            this.fitFull = false;
            this.cellW = Math.max(MIN_READABLE_CELL_W, Math.min(MAX_CELL_W, this.lastZoomedCellW || DEFAULT_ZOOMED_CELL_W));
            this._updateSpacerSize();
            if (wasFit) {
                if (this.focusPair && this.index) {
                    const disp0 = this.colToDisplay.has(this.focusPair[0]) ? this.colToDisplay.get(this.focusPair[0]) : this.focusPair[0];
                    this.scrollerEl.scrollLeft = Math.max(0, Math.round((disp0 + 0.5) * this.cellW - this._gridWidth() * 0.5));
                } else {
                    this.scrollerEl.scrollLeft = 0;
                }
            } else {
                this.scrollerEl.scrollLeft = Math.max(0, Math.round(centerCol * this.cellW - this._gridWidth() * 0.5));
            }
            this._setScrollTopForRow(topRow);
            this._emitZoomState();
            this.requestRender();
        }

        _zoomAtClientX(clientX, deltaY) {
            if (!this.index || !this.index.n_cols) return;
            const clampedDy = Math.max(-400, Math.min(400, deltaY));
            if (!clampedDy) return;

            this._syncCanvasMetrics();
            const rect = this.canvas.getBoundingClientRect();
            const gridW = this._gridWidth();
            const rawLocalX = clientX - rect.left - GUTTER_W;
            const localX = Math.max(0, Math.min(gridW, rawLocalX));

            const oldCellW = this.cellW;
            const fitW = this._fitCellW();
            const minW = Math.min(fitW, MIN_READABLE_CELL_W);
            const factor = Math.exp(-clampedDy * 0.002);
            let nextCellW = Math.max(minW, Math.min(MAX_CELL_W, oldCellW * factor));

            const colUnderCursor = (this.scrollerEl.scrollLeft + localX) / oldCellW;
            const zoomingOut = clampedDy > 0;
            if (zoomingOut && fitW < MAX_CELL_W && nextCellW <= fitW * 1.02) {
                nextCellW = fitW;
                this.fitFull = true;
            } else {
                this.fitFull = false;
            }

            this.cellW = nextCellW;
            if (nextCellW >= MIN_READABLE_CELL_W) {
                this.lastZoomedCellW = nextCellW;
            }
            this._updateSpacerSize();
            if (this.fitFull) {
                this.scrollerEl.scrollLeft = 0;
            } else {
                this.scrollerEl.scrollLeft = Math.max(0, Math.round(colUnderCursor * nextCellW - localX));
            }
            this._emitZoomState();
            this.requestRender();
        }

        setFocusPair(pair, labels) {
            const nextKey = pair ? `${pair[0]},${pair[1]}` : "";
            const prevKey = this.focusPair ? `${this.focusPair[0]},${this.focusPair[1]}` : "";
            this.focusPair = pair ? [Number(pair[0]), Number(pair[1])] : null;
            this.focusPairLabels = labels && labels.length === 2 ? [String(labels[0]), String(labels[1])] : null;
            if (nextKey !== prevKey) {
                this.sliceCache.clear();
                this.rowMetaCache.clear();
                this.inFlight.clear();
            }
            if (this.dockControlsEl) {
                this.dockControlsEl.hidden = !this.focusPair;
            }
            if (this.fitFull && this.index && this.index.n_cols) {
                this.cellW = this._fitCellW();
            }
            this._updateSpacerSize();
            if (this.fitFull) this.scrollerEl.scrollLeft = 0;
            this._emitZoomState();
            this.requestRender();
        }

        setIndex(indexData) {
            this.index = indexData || null;
            this.sliceCache.clear();
            this.rowMetaCache.clear();
            this.inFlight.clear();
            this.colToDisplay.clear();
            this.lastClickedRow = -1;

            if (this.index) {
                const colIndices = this.index.col_indices;
                const nCols = this.index.n_cols || 0;
                for (let c = 0; c < nCols; c++) {
                    const actual = colIndices ? colIndices[c] : c;
                    this.colToDisplay.set(actual, c);
                }
                if (Array.isArray(this.index.focus_pair) && this.index.focus_pair.length === 2) {
                    this.focusPair = [Number(this.index.focus_pair[0]), Number(this.index.focus_pair[1])];
                    this.focusPairLabels = Array.isArray(this.index.focus_pair_labels) && this.index.focus_pair_labels.length === 2
                        ? [String(this.index.focus_pair_labels[0]), String(this.index.focus_pair_labels[1])]
                        : this._labelsForPair(this.focusPair);
                }
                if (this.dockControlsEl) {
                    this.dockControlsEl.hidden = !this.focusPair;
                }
                if (this.emptyInlineEl) {
                    const empty = (this.index.total_rows || 0) === 0;
                    this.emptyInlineEl.textContent = empty ? t("No sequences match the current subset or filter.") : "";
                    this.emptyInlineEl.classList.toggle("show", empty);
                }
            } else if (this.emptyInlineEl) {
                this.emptyInlineEl.textContent = "";
                this.emptyInlineEl.classList.remove("show");
            }

            this.scrollerEl.scrollTop = 0;
            this._syncCanvasMetrics();
            if (this.fitFull && this.index && this.index.n_cols) {
                this.cellW = this._fitCellW();
                this.scrollerEl.scrollLeft = 0;
            }
            this._updateSpacerSize();
            this._emitZoomState();
            this.requestRender();
        }

        invalidateColors() {
            this.sliceCache.clear();
            this.rowMetaCache.clear();
            this.inFlight.clear();
            this.requestRender();
        }

        updateSelection(selectedNodeSet, highlightedNode) {
            this.selectedNodes = selectedNodeSet instanceof Set ? selectedNodeSet : new Set(selectedNodeSet || []);
            this.hasLiveSelection = true;
            this.highlightedNode = highlightedNode === undefined ? this.highlightedNode : highlightedNode;
            for (const block of this.rowMetaCache.values()) {
                for (const row of block.values()) {
                    row.selected = this.selectedNodes.has(row.node);
                    row.highlighted = this.highlightedNode !== null && this.highlightedNode !== undefined && row.node === this.highlightedNode;
                }
            }
            this.requestRender();
        }

        jumpToPosition(query) {
            if (!this.index || !this.index.n_cols) return { found: false };
            const raw = String(query || "").trim();
            if (!raw) return { found: false };
            const lower = raw.toLowerCase();
            const labels = this.index.col_labels || [];
            const colIndices = this.index.col_indices || [];
            let targetCol = -1;

            for (let c = 0; c < this.index.n_cols; c++) {
                const lbl = labels[c] !== undefined ? String(labels[c]) : String(c + 1);
                if (lbl.toLowerCase() === lower) {
                    targetCol = c;
                    break;
                }
            }
            if (targetCol < 0) {
                const asNum = Number(raw);
                if (Number.isInteger(asNum)) {
                    if (this.colToDisplay.has(asNum - 1)) {
                        targetCol = this.colToDisplay.get(asNum - 1);
                    } else if (this.colToDisplay.has(asNum)) {
                        targetCol = this.colToDisplay.get(asNum);
                    } else if (asNum >= 1 && asNum <= this.index.n_cols) {
                        targetCol = asNum - 1;
                    }
                }
            }
            if (targetCol < 0) return { found: false };

            const preset = this._preset();
            const gridW = this._gridWidth();
            const targetX = Math.max(0, Math.round((targetCol + 0.5) * preset.cellW - gridW * 0.5));
            this.scrollerEl.scrollLeft = targetX;
            this.flashCol = targetCol;
            this.flashUntil = performance.now() + 1200;
            this.requestRender();

            const actualCol = colIndices[targetCol] !== undefined ? colIndices[targetCol] : targetCol;
            const label = labels[targetCol] !== undefined ? String(labels[targetCol]) : String(actualCol + 1);
            return { found: true, col: targetCol, actualCol, label };
        }

        scrollToColumnActual(actualCol) {
            if (!this.index) return;
            const disp = this.colToDisplay.has(actualCol) ? this.colToDisplay.get(actualCol) : actualCol;
            if (disp < 0 || disp >= (this.index.n_cols || 0)) return;
            const preset = this._preset();
            const gridW = this._gridWidth();
            this.scrollerEl.scrollLeft = Math.max(0, Math.round((disp + 0.5) * preset.cellW - gridW * 0.5));
            this.flashCol = disp;
            this.flashUntil = performance.now() + 1000;
            this.requestRender();
        }

        _labelsForPair(pair) {
            if (!pair || !this.index) return pair ? [String(pair[0] + 1), String(pair[1] + 1)] : null;
            const labels = this.index.col_labels || [];
            const d0 = this.colToDisplay.has(pair[0]) ? this.colToDisplay.get(pair[0]) : pair[0];
            const d1 = this.colToDisplay.has(pair[1]) ? this.colToDisplay.get(pair[1]) : pair[1];
            return [
                labels[d0] !== undefined ? String(labels[d0]) : String(pair[0] + 1),
                labels[d1] !== undefined ? String(labels[d1]) : String(pair[1] + 1),
            ];
        }

        _fontSizeForCellW(w) {
            if (w >= 20) return 13;
            if (w >= 14) return 11.5;
            if (w >= 12) return 10.5;
            return 9.5;
        }

        _preset() {
            return {
                cellW: this.cellW,
                rowH: ROW_H,
                fontSize: this._fontSizeForCellW(this.cellW),
                labelFont: LABEL_FONT,
            };
        }

        _dockWidth() {
            return this.focusPair ? DOCK_W : 0;
        }

        _gridWidth() {
            return Math.max(40, this.viewportW - GUTTER_W - this._dockWidth());
        }

        _gridHeight() {
            return Math.max(40, this.viewportH - RULER_H);
        }

        _pinParam() {
            return this.focusPair ? `${this.focusPair[0]},${this.focusPair[1]}` : "";
        }

        _scrollRowFloat() {
            const preset = this._preset();
            const virtualY = this.scrollerEl.scrollTop * this.scrollScaleY;
            return virtualY / preset.rowH;
        }

        _setScrollTopForRow(rowFloat) {
            const preset = this._preset();
            const virtualY = Math.max(0, rowFloat * preset.rowH);
            this.scrollerEl.scrollTop = Math.round(virtualY / this.scrollScaleY);
        }

        _updateSpacerSize() {
            if (!this.index) {
                this.spacerEl.style.width = "1px";
                this.spacerEl.style.height = "1px";
                this.scrollScaleY = 1;
                return;
            }
            const preset = this._preset();
            const nCols = this.index.n_cols || 0;
            const totalRows = this.index.total_rows || 0;
            const rawTotalW = GUTTER_W + nCols * preset.cellW + this._dockWidth();
            const totalW = this.fitFull ? Math.floor(rawTotalW) : Math.ceil(rawTotalW);
            const virtualH = RULER_H + totalRows * preset.rowH;
            if (virtualH > MAX_SCROLL_DIM) {
                this.scrollScaleY = virtualH / MAX_SCROLL_DIM;
                this.spacerEl.style.height = MAX_SCROLL_DIM + "px";
            } else {
                this.scrollScaleY = 1;
                this.spacerEl.style.height = Math.max(1, virtualH) + "px";
            }
            this.spacerEl.style.width = Math.max(1, totalW) + "px";
            this._syncCanvasMetrics();
        }

        _syncCanvasMetrics() {
            const w = Math.max(1, this.scrollerEl.clientWidth);
            const h = Math.max(1, this.scrollerEl.clientHeight);
            const dpr = window.devicePixelRatio || 1;
            const widthChanged = w !== this.viewportW;
            if (!widthChanged && h === this.viewportH && dpr === this.dpr) return;
            this.viewportW = w;
            this.viewportH = h;
            this.dpr = dpr;
            this.canvas.style.width = w + "px";
            this.canvas.style.height = h + "px";
            this.canvas.width = Math.round(w * dpr);
            this.canvas.height = Math.round(h * dpr);
            if (this.dockControlsEl) {
                const rightPad = Math.max(4, this.bodyEl.clientWidth - w + 6);
                this.dockControlsEl.style.right = rightPad + "px";
            }
            if (widthChanged && this.fitFull && this.index && this.index.n_cols) {
                const nextW = this._fitCellW();
                if (Math.abs(nextW - this.cellW) > 1e-4) {
                    this.cellW = nextW;
                    const totalW = Math.floor(GUTTER_W + this.index.n_cols * this.cellW + this._dockWidth());
                    this.spacerEl.style.width = Math.max(1, totalW) + "px";
                    this.scrollerEl.scrollLeft = 0;
                }
            }
        }

        resize() {
            this._syncCanvasMetrics();
            this.requestRender();
        }

        requestRender() {
            if (this.rafId) return;
            this.rafId = window.requestAnimationFrame(() => {
                this.rafId = 0;
                this._render();
            });
        }

        _sliceKey(token, rowBlock, colBlock, pin) {
            return `${token}|r${rowBlock}|c${colBlock}|p${pin}`;
        }

        _metaKey(token, rowBlock, pin) {
            return `${token}|r${rowBlock}|p${pin}`;
        }

        _ensureBlocks(rowStart, rowEnd, colStart, colEnd) {
            if (!this.index || !this.index.token || !this.index.total_rows || !this.index.n_cols) return;
            const token = this.index.token;
            const pin = this._pinParam();
            const rB0 = Math.floor(Math.max(0, rowStart) / ROW_BLOCK);
            const rB1 = Math.floor(Math.min(this.index.total_rows - 1, rowEnd) / ROW_BLOCK);
            const cB0 = Math.floor(Math.max(0, colStart) / COL_BLOCK);
            const cB1 = Math.floor(Math.min(this.index.n_cols - 1, colEnd) / COL_BLOCK);

            for (let rb = rB0; rb <= rB1; rb++) {
                this._fetchMissingColSpan(token, rb, cB0, cB1, pin);
            }
            // Prefetch one row block ahead when scroll pipeline is calm
            const nextRb = rB1 + 1;
            if (nextRb * ROW_BLOCK < this.index.total_rows && this.inFlight.size < 8) {
                this._fetchMissingColSpan(token, nextRb, cB0, cB1, pin);
            }
        }

        _fetchMissingColSpan(token, rowBlock, cB0, cB1, pin) {
            let cb = cB0;
            while (cb <= cB1) {
                const key = this._sliceKey(token, rowBlock, cb, pin);
                if (this.sliceCache.has(key) || this.inFlight.has(key)) {
                    cb++;
                    continue;
                }
                const runStart = cb;
                let runEnd = cb;
                while (runEnd + 1 <= cB1 && (runEnd - runStart + 1) < MAX_FETCH_COL_BLOCKS) {
                    const nextKey = this._sliceKey(token, rowBlock, runEnd + 1, pin);
                    if (this.sliceCache.has(nextKey) || this.inFlight.has(nextKey)) break;
                    runEnd++;
                }
                this._fetchColRun(token, rowBlock, runStart, runEnd, pin);
                cb = runEnd + 1;
            }
        }

        _fetchColRun(token, rowBlock, cbStart, cbEnd, pin) {
            const keys = [];
            for (let cb = cbStart; cb <= cbEnd; cb++) {
                const key = this._sliceKey(token, rowBlock, cb, pin);
                this.inFlight.add(key);
                keys.push([cb, key]);
            }

            const rStart = rowBlock * ROW_BLOCK;
            const rCount = Math.min(ROW_BLOCK, (this.index ? this.index.total_rows : 0) - rStart);
            const cStart = cbStart * COL_BLOCK;
            const requestedCols = (cbEnd - cbStart + 1) * COL_BLOCK;
            const cCount = Math.min(requestedCols, (this.index ? this.index.n_cols : 0) - cStart);
            if (rCount <= 0 || cCount <= 0) {
                for (const [, k] of keys) this.inFlight.delete(k);
                return;
            }

            const params = new URLSearchParams({
                token,
                row_start: String(rStart),
                row_count: String(rCount),
                col_start: String(cStart),
                col_count: String(cCount),
            });
            if (pin) params.set("pin", pin);

            fetch("/api/dca/msa/slice?" + params.toString(), { cache: "no-store" })
                .then((res) => {
                    if (!res.ok) throw new Error(String(res.status));
                    return res.json();
                })
                .then((payload) => {
                    if (!this.index || this.index.token !== token || this._pinParam() !== pin) return;
                    const rows = Array.isArray(payload.rows) ? payload.rows : [];
                    const metaByRow = new Map();
                    for (const item of rows) {
                        const selected = this.hasLiveSelection
                            ? this.selectedNodes.has(item.node)
                            : Boolean(item.selected);
                        const highlighted = this.highlightedNode !== null && this.highlightedNode !== undefined
                            ? item.node === this.highlightedNode
                            : Boolean(item.highlighted);
                        metaByRow.set(item.row, {
                            row: item.row,
                            node: item.node,
                            label: item.label || String(item.node),
                            cluster: item.cluster === null || item.cluster === undefined ? null : item.cluster,
                            color: item.color || "",
                            selected,
                            highlighted,
                            pinned: Array.isArray(item.pinned) ? item.pinned : null,
                        });
                    }
                    const mKey = this._metaKey(token, rowBlock, pin);
                    lruSet(this.rowMetaCache, mKey, metaByRow, MAX_META_BLOCKS);

                    for (const [cb, key] of keys) {
                        const relStart = (cb - cbStart) * COL_BLOCK;
                        const relEnd = relStart + COL_BLOCK;
                        const seqMap = new Map();
                        for (const item of rows) {
                            const fullSeq = item.seq || "";
                            seqMap.set(item.row, fullSeq.slice(relStart, relEnd));
                        }
                        lruSet(this.sliceCache, key, { colStart: cb * COL_BLOCK, seqMap }, MAX_SLICE_BLOCKS);
                    }
                    this.requestRender();
                })
                .catch(() => {})
                .finally(() => {
                    for (const [, k] of keys) this.inFlight.delete(k);
                });
        }

        _getRowMeta(rowIdx) {
            if (!this.index || !this.index.token) return null;
            const rb = Math.floor(rowIdx / ROW_BLOCK);
            const mKey = this._metaKey(this.index.token, rb, this._pinParam());
            const map = lruGet(this.rowMetaCache, mKey);
            return map ? map.get(rowIdx) || null : null;
        }

        _getCharAt(rowIdx, colIdx) {
            if (!this.index || !this.index.token) return "";
            const rb = Math.floor(rowIdx / ROW_BLOCK);
            const cb = Math.floor(colIdx / COL_BLOCK);
            const key = this._sliceKey(this.index.token, rb, cb, this._pinParam());
            const block = lruGet(this.sliceCache, key);
            if (!block) return null;
            const seq = block.seqMap.get(rowIdx);
            if (seq === undefined) return "";
            const offset = colIdx - block.colStart;
            return offset >= 0 && offset < seq.length ? seq[offset] : "";
        }

        _aaColors(aa, consensusAa) {
            const p = this.palette;
            if (isGap(aa)) return [null, p.textDisabled];
            const up = aa.toUpperCase();
            if (this.colorScheme === "none") {
                return [null, p.textPrimary];
            }
            if (this.colorScheme === "identity") {
                const cons = consensusAa ? String(consensusAa).toUpperCase() : "";
                if (cons && up === cons) {
                    return [p.accentSoft, p.accent];
                }
                return [p.dark ? "rgba(255,255,255,0.04)" : "rgba(9,9,11,0.03)", p.textPrimary];
            }
            if (this.colorScheme === "hydrophobicity") {
                const hc = hydroColor(up, p.dark);
                return hc || [null, p.textSecondary];
            }
            const table = p.dark ? CHEM_DARK : CHEM_LIGHT;
            return table[up] || [p.bgMuted, p.textPrimary];
        }

        _render() {
            this._syncCanvasMetrics();
            const ctx = this.ctx;
            const p = this.palette;
            const w = this.viewportW;
            const h = this.viewportH;
            ctx.save();
            ctx.scale(this.dpr, this.dpr);

            ctx.fillStyle = p.bgCanvas;
            ctx.fillRect(0, 0, w, h);

            if (!this.index || !this.index.total_rows || !this.index.n_cols) {
                ctx.restore();
                return;
            }

            const preset = this._preset();
            const dockW = this._dockWidth();
            const gridX = GUTTER_W;
            const gridY = RULER_H;
            const gridW = Math.max(1, w - GUTTER_W - dockW);
            const gridH = Math.max(1, h - RULER_H);

            const scrollLeft = this.scrollerEl.scrollLeft;
            const virtualTop = this.scrollerEl.scrollTop * this.scrollScaleY;

            const rowStart = Math.max(0, Math.floor(virtualTop / preset.rowH));
            const rowEnd = Math.min(this.index.total_rows - 1, Math.ceil((virtualTop + gridH) / preset.rowH));
            const colStart = Math.max(0, Math.floor(scrollLeft / preset.cellW));
            const colEnd = Math.min(this.index.n_cols - 1, Math.ceil((scrollLeft + gridW) / preset.cellW));

            this._ensureBlocks(rowStart, rowEnd, colStart, colEnd);

            const pinnedDisp0 = this.focusPair ? (this.colToDisplay.has(this.focusPair[0]) ? this.colToDisplay.get(this.focusPair[0]) : -1) : -1;
            const pinnedDisp1 = this.focusPair ? (this.colToDisplay.has(this.focusPair[1]) ? this.colToDisplay.get(this.focusPair[1]) : -1) : -1;

            const now = performance.now();
            const flashActive = this.flashCol >= 0 && now < this.flashUntil;
            const flashAlpha = flashActive ? Math.max(0, (this.flashUntil - now) / 1200) : 0;
            if (flashActive) this.requestRender();

            // 1. Main Alignment Cells Grid
            ctx.save();
            ctx.beginPath();
            ctx.rect(gridX, gridY, gridW, gridH);
            ctx.clip();

            const consensus = this.index.col_consensus || "";
            const cellW = preset.cellW;
            const showLetters = cellW >= MIN_READABLE_CELL_W;
            const neutralBlock = p.dark ? "#52525b" : "#a1a1aa";
            const placeholderFill = p.dark ? "rgba(255,255,255,0.035)" : "rgba(9,9,11,0.04)";
            const blockPadY = showLetters ? 0 : 1;
            const blockH = Math.max(1, preset.rowH - blockPadY * 2);

            if (showLetters) {
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.font = `600 ${preset.fontSize}px ${p.fontMono}`;
            }

            for (let r = rowStart; r <= rowEnd; r++) {
                const y = Math.floor(gridY + r * preset.rowH - virtualTop);
                const meta = this._getRowMeta(r);
                const isSelected = meta ? meta.selected : false;
                const isHighlighted = meta ? meta.highlighted : false;
                const inDrag = this._isRowInDrag(r);

                if (r % 2 === 1) {
                    ctx.fillStyle = p.dark ? "rgba(255,255,255,0.015)" : "rgba(9,9,11,0.015)";
                    ctx.fillRect(gridX, y, gridW, preset.rowH);
                }
                if (isSelected || inDrag) {
                    ctx.fillStyle = p.selection;
                    ctx.fillRect(gridX, y, gridW, preset.rowH);
                }

                if (showLetters) {
                    for (let c = colStart; c <= colEnd; c++) {
                        const x0 = Math.floor(gridX + c * cellW - scrollLeft);
                        const x1 = Math.floor(gridX + (c + 1) * cellW - scrollLeft);
                        const wPx = Math.max(1, x1 - x0);
                        const ch = this._getCharAt(r, c);
                        if (ch === null) {
                            ctx.fillStyle = placeholderFill;
                            ctx.fillRect(x0 + 2, y + preset.rowH * 0.42, Math.max(2, wPx - 4), 3);
                            continue;
                        }
                        const consCh = consensus[c] || "";
                        const [bg, fg] = this._aaColors(ch, consCh);
                        if (bg) {
                            ctx.fillStyle = bg;
                            ctx.fillRect(x0, y, wPx, preset.rowH);
                        }
                        ctx.fillStyle = fg;
                        ctx.fillText(ch || "-", x0 + wPx * 0.5, y + preset.rowH * 0.53);
                    }
                } else if (cellW >= 1) {
                    // Geneious-style overview: crisp solid colored residue blocks, gaps left clean
                    let lastFill = "";
                    for (let c = colStart; c <= colEnd; c++) {
                        const x0 = Math.floor(gridX + c * cellW - scrollLeft);
                        const x1 = Math.floor(gridX + (c + 1) * cellW - scrollLeft);
                        const wPx = Math.max(1, x1 - x0);
                        const ch = this._getCharAt(r, c);
                        if (ch === null) {
                            if (cellW >= 3) {
                                if (lastFill !== placeholderFill) {
                                    ctx.fillStyle = placeholderFill;
                                    lastFill = placeholderFill;
                                }
                                ctx.fillRect(x0, y + preset.rowH * 0.42, wPx, 3);
                            }
                            continue;
                        }
                        if (isGap(ch)) continue;
                        const consCh = consensus[c] || "";
                        const [bg] = this._aaColors(ch, consCh);
                        const fill = bg || neutralBlock;
                        if (fill !== lastFill) {
                            ctx.fillStyle = fill;
                            lastFill = fill;
                        }
                        ctx.fillRect(x0, y + blockPadY, wPx, blockH);
                    }
                } else {
                    // Sub-pixel overview (< 1px per col): sample once per screen pixel for 60fps
                    const maxPx = Math.min(gridW, Math.ceil(this.index.n_cols * cellW - scrollLeft));
                    let lastFill = "";
                    for (let px = 0; px < maxPx; px++) {
                        const c = Math.floor((scrollLeft + px) / cellW);
                        if (c < colStart || c > colEnd) continue;
                        const ch = this._getCharAt(r, c);
                        if (ch === null || isGap(ch)) continue;
                        const consCh = consensus[c] || "";
                        const [bg] = this._aaColors(ch, consCh);
                        const fill = bg || neutralBlock;
                        if (fill !== lastFill) {
                            ctx.fillStyle = fill;
                            lastFill = fill;
                        }
                        ctx.fillRect(gridX + px, y + blockPadY, 1, blockH);
                    }
                }

                if (isHighlighted) {
                    ctx.strokeStyle = p.accent;
                    ctx.lineWidth = 1.5;
                    ctx.strokeRect(gridX + 0.75, y + 0.75, gridW - 1.5, preset.rowH - 1.5);
                }
            }

            // Vertical column highlights for pinned pair & flash-jump column
            for (const pc of [pinnedDisp0, pinnedDisp1]) {
                if (pc >= colStart && pc <= colEnd) {
                    const x = Math.floor(gridX + pc * cellW - scrollLeft);
                    const hlW = Math.max(2, Math.ceil(cellW));
                    ctx.fillStyle = p.dark ? "rgba(130,137,255,0.18)" : "rgba(91,91,214,0.15)";
                    ctx.fillRect(x, gridY, hlW, gridH);
                    ctx.strokeStyle = p.accent;
                    ctx.lineWidth = 1.5;
                    ctx.strokeRect(x + 0.75, gridY, Math.max(1, hlW - 1.5), gridH);
                }
            }
            if (flashActive && this.flashCol >= colStart && this.flashCol <= colEnd) {
                const x = Math.floor(gridX + this.flashCol * cellW - scrollLeft);
                const hlW = Math.max(3, Math.ceil(cellW));
                ctx.fillStyle = p.dark
                    ? `rgba(251,191,36,${(0.32 * flashAlpha).toFixed(3)})`
                    : `rgba(180,83,9,${(0.24 * flashAlpha).toFixed(3)})`;
                ctx.fillRect(x, gridY, hlW, gridH);
            }
            ctx.restore();

            // 2. Top Sticky Ruler (Positions + Sparkline + Consensus)
            this._renderRuler(ctx, gridX, gridW, scrollLeft, colStart, colEnd, pinnedDisp0, pinnedDisp1);

            // 3. Left Sticky Sequence Gutter
            this._renderGutter(ctx, gridY, gridH, virtualTop, rowStart, rowEnd);

            // 4. Right Sticky Pinned Pair Dock (if pair pinned)
            if (dockW > 0) {
                this._renderDock(ctx, w - dockW, dockW, gridY, gridH, virtualTop, rowStart, rowEnd);
            }

            // 5. Top-Left Corner Header
            ctx.fillStyle = p.bgCard;
            ctx.fillRect(0, 0, GUTTER_W, RULER_H);
            ctx.strokeStyle = p.border;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(0, RULER_H - 0.5);
            ctx.lineTo(w, RULER_H - 0.5);
            ctx.moveTo(GUTTER_W - 0.5, 0);
            ctx.lineTo(GUTTER_W - 0.5, h);
            ctx.stroke();

            ctx.fillStyle = p.textSubtle;
            ctx.font = `600 11px ${p.fontSans}`;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(t("Sequence"), 12, 17);
            ctx.fillStyle = p.textSubtle;
            ctx.font = `400 10.5px ${p.fontSans}`;
            ctx.fillText(t("Consensus / Cons."), 12, 41);

            ctx.restore();
        }

        _renderRuler(ctx, gridX, gridW, scrollLeft, colStart, colEnd, pinned0, pinned1) {
            const p = this.palette;
            const preset = this._preset();
            const labels = this.index.col_labels || [];
            const occ = this.index.col_occupancy || [];
            const cons = this.index.col_conservation || [];
            const consensus = this.index.col_consensus || "";

            ctx.save();
            ctx.beginPath();
            ctx.rect(gridX, 0, gridW, RULER_H);
            ctx.clip();

            ctx.fillStyle = p.bgCard;
            ctx.fillRect(gridX, 0, gridW, RULER_H);

            // Adaptive tick interval so labels never collide
            const cellW = preset.cellW;
            const showLetters = cellW >= MIN_READABLE_CELL_W;
            const minLabelPx = 46;
            const step = niceTickStep(Math.ceil(minLabelPx / cellW));

            const hoverCol = this.hoverInfo && this.hoverInfo.zone === "ruler" ? this.hoverInfo.col : -1;
            const barBase = 34;
            const barMax = 13;

            // Column hover / pinned highlights
            for (const c of [hoverCol, pinned0, pinned1]) {
                if (c < colStart || c > colEnd) continue;
                const x = Math.floor(gridX + c * cellW - scrollLeft);
                const hlW = Math.max(2, Math.ceil(cellW));
                const isPinned = c === pinned0 || c === pinned1;
                ctx.fillStyle = isPinned ? p.accentSoft : p.bgMuted;
                ctx.fillRect(x, 0, hlW, RULER_H);
            }

            // Auto-strided position ticks & labels (pinned labels take priority so ticks never overlap)
            const pinnedXs = [];
            const drawTick = (c, isPinned) => {
                const xCenter = gridX + (c + 0.5) * cellW - scrollLeft;
                const lbl = labels[c] !== undefined ? String(labels[c]) : String(c + 1);
                ctx.fillStyle = isPinned ? p.accent : p.textSubtle;
                ctx.font = `${isPinned ? 600 : 400} 10px ${p.fontMono}`;
                ctx.textBaseline = "middle";
                if (xCenter - gridX < 14) {
                    ctx.textAlign = "left";
                    ctx.fillText(lbl, gridX + 2, 10);
                } else if (gridX + gridW - xCenter < 14) {
                    ctx.textAlign = "right";
                    ctx.fillText(lbl, gridX + gridW - 2, 10);
                } else {
                    ctx.textAlign = "center";
                    ctx.fillText(lbl, xCenter, 10);
                }
                ctx.fillStyle = isPinned ? p.accent : p.border;
                ctx.fillRect(Math.floor(xCenter), 16, 1, 3);
                return xCenter;
            };
            for (const pc of [pinned0, pinned1]) {
                if (pc >= colStart && pc <= colEnd) {
                    const xCenter = gridX + (pc + 0.5) * cellW - scrollLeft;
                    if (!pinnedXs.some((px) => Math.abs(xCenter - px) < 22)) {
                        pinnedXs.push(drawTick(pc, true));
                    }
                }
            }
            for (let c = colStart; c <= colEnd; c++) {
                if (c === pinned0 || c === pinned1 || c % step !== 0) continue;
                const xCenter = gridX + (c + 0.5) * cellW - scrollLeft;
                if (pinnedXs.some((px) => Math.abs(xCenter - px) < 28)) continue;
                drawTick(c, false);
            }

            // Occupancy (muted backdrop) + Conservation (accent) sparkline in y=[20..34]
            if (showLetters) {
                const barW = Math.max(2, Math.floor(cellW) - 2);
                for (let c = colStart; c <= colEnd; c++) {
                    const x = Math.floor(gridX + c * cellW - scrollLeft);
                    const isPinned = c === pinned0 || c === pinned1;
                    const occVal = Math.max(0, Math.min(1, Number(occ[c] || 0)));
                    const consVal = Math.max(0, Math.min(1, Number(cons[c] || 0)));
                    const occH = Math.round(occVal * barMax);
                    const consH = Math.round(consVal * barMax);

                    if (occH > 0) {
                        ctx.fillStyle = p.dark ? "rgba(255,255,255,0.10)" : "rgba(9,9,11,0.09)";
                        ctx.fillRect(x + 1, barBase - occH, barW, occH);
                    }
                    if (consH > 0) {
                        ctx.fillStyle = isPinned ? p.accent : (p.dark ? "rgba(130,137,255,0.75)" : "rgba(91,91,214,0.72)");
                        ctx.fillRect(x + 1, barBase - consH, barW, consH);
                    }
                }
            } else if (colEnd >= colStart) {
                // Continuous filled sparklines when zoomed out (Geneious overview)
                const colStep = cellW < 1 ? Math.max(1, Math.floor(1 / cellW)) : 1;
                const drawArea = (arr, fillStyle, strokeStyle) => {
                    const firstX = gridX + (colStart + 0.5) * cellW - scrollLeft;
                    let lastX = firstX;
                    ctx.beginPath();
                    ctx.moveTo(firstX, barBase);
                    for (let c = colStart; c <= colEnd; c += colStep) {
                        const cx = gridX + (c + 0.5) * cellW - scrollLeft;
                        const val = Math.max(0, Math.min(1, Number(arr[c] || 0)));
                        ctx.lineTo(cx, barBase - val * barMax);
                        lastX = cx;
                    }
                    if ((colEnd - colStart) % colStep !== 0) {
                        const cx = gridX + (colEnd + 0.5) * cellW - scrollLeft;
                        const val = Math.max(0, Math.min(1, Number(arr[colEnd] || 0)));
                        ctx.lineTo(cx, barBase - val * barMax);
                        lastX = cx;
                    }
                    ctx.lineTo(lastX, barBase);
                    ctx.closePath();
                    ctx.fillStyle = fillStyle;
                    ctx.fill();
                    if (strokeStyle) {
                        ctx.beginPath();
                        for (let c = colStart; c <= colEnd; c += colStep) {
                            const cx = gridX + (c + 0.5) * cellW - scrollLeft;
                            const val = Math.max(0, Math.min(1, Number(arr[c] || 0)));
                            if (c === colStart) ctx.moveTo(cx, barBase - val * barMax);
                            else ctx.lineTo(cx, barBase - val * barMax);
                        }
                        ctx.strokeStyle = strokeStyle;
                        ctx.lineWidth = 1;
                        ctx.stroke();
                    }
                };
                drawArea(occ, p.dark ? "rgba(255,255,255,0.12)" : "rgba(9,9,11,0.10)", null);
                drawArea(
                    cons,
                    p.dark ? "rgba(130,137,255,0.34)" : "rgba(91,91,214,0.28)",
                    p.dark ? "rgba(130,137,255,0.9)" : "rgba(91,91,214,0.88)"
                );
            }

            // Consensus row in y=[35..53]
            if (showLetters) {
                ctx.font = `600 ${Math.min(11.5, preset.fontSize)}px ${p.fontMono}`;
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                for (let c = colStart; c <= colEnd; c++) {
                    const x0 = Math.floor(gridX + c * cellW - scrollLeft);
                    const x1 = Math.floor(gridX + (c + 1) * cellW - scrollLeft);
                    const isPinned = c === pinned0 || c === pinned1;
                    const ch = consensus[c] || "-";
                    ctx.fillStyle = isPinned ? p.accent : (isGap(ch) ? p.textDisabled : p.textPrimary);
                    ctx.fillText(ch, (x0 + x1) * 0.5, 44);
                }
            } else {
                // Compact colored consensus ribbon when zoomed out
                const neutralBlock = p.dark ? "#52525b" : "#a1a1aa";
                const colStep = cellW < 1 ? Math.max(1, Math.floor(1 / cellW)) : 1;
                let lastFill = "";
                for (let c = colStart; c <= colEnd; c += colStep) {
                    const ch = consensus[c] || "-";
                    if (isGap(ch)) continue;
                    const x0 = Math.floor(gridX + c * cellW - scrollLeft);
                    const x1 = Math.floor(gridX + (c + colStep) * cellW - scrollLeft);
                    const [bg] = this._aaColors(ch, ch);
                    const fill = bg || neutralBlock;
                    if (fill !== lastFill) {
                        ctx.fillStyle = fill;
                        lastFill = fill;
                    }
                    ctx.fillRect(x0, 39, Math.max(1, x1 - x0), 10);
                }
            }

            // Divider line between sparkline and consensus
            ctx.strokeStyle = p.border;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(gridX, 35.5);
            ctx.lineTo(gridX + gridW, 35.5);
            ctx.stroke();

            ctx.restore();
        }

        _renderGutter(ctx, gridY, gridH, virtualTop, rowStart, rowEnd) {
            const p = this.palette;
            const preset = this._preset();
            const bands = Array.isArray(this.index.cluster_bands) ? this.index.cluster_bands : [];

            ctx.save();
            ctx.beginPath();
            ctx.rect(0, gridY, GUTTER_W, gridH);
            ctx.clip();

            ctx.fillStyle = p.bgCard;
            ctx.fillRect(0, gridY, GUTTER_W, gridH);

            // Subtle cluster band stripe on the far left (3px)
            for (const band of bands) {
                const bStart = band.start || 0;
                const bEnd = bStart + (band.count || 0) - 1;
                if (bEnd < rowStart || bStart > rowEnd) continue;
                const y0 = Math.floor(gridY + bStart * preset.rowH - virtualTop);
                const y1 = Math.floor(gridY + (bEnd + 1) * preset.rowH - virtualTop);
                ctx.fillStyle = band.color || p.accent;
                ctx.fillRect(0, y0, 3, Math.max(1, y1 - y0));
            }

            ctx.textBaseline = "middle";

            for (let r = rowStart; r <= rowEnd; r++) {
                const y = Math.floor(gridY + r * preset.rowH - virtualTop);
                const meta = this._getRowMeta(r);
                const inDrag = this._isRowInDrag(r);
                const isHovered = this.hoverInfo && this.hoverInfo.row === r;

                if (meta && meta.selected) {
                    ctx.fillStyle = p.selection;
                    ctx.fillRect(3, y, GUTTER_W - 4, preset.rowH);
                    ctx.fillStyle = p.accent;
                    ctx.fillRect(3, y, 2, preset.rowH);
                } else if (inDrag) {
                    ctx.fillStyle = p.selection;
                    ctx.fillRect(3, y, GUTTER_W - 4, preset.rowH);
                } else if (isHovered) {
                    ctx.fillStyle = p.bgMuted;
                    ctx.fillRect(3, y, GUTTER_W - 4, preset.rowH);
                }

                if (meta && meta.highlighted) {
                    ctx.strokeStyle = p.accent;
                    ctx.lineWidth = 1.5;
                    ctx.strokeRect(3.75, y + 0.75, GUTTER_W - 5.5, preset.rowH - 1.5);
                }

                if (!meta) {
                    ctx.fillStyle = p.bgMuted;
                    ctx.fillRect(24, y + preset.rowH * 0.36, 90, 5);
                    continue;
                }

                // SSN node color swatch dot
                const swSize = Math.min(9, preset.rowH - 6);
                ctx.fillStyle = meta.color || p.textSubtle;
                ctx.beginPath();
                ctx.roundRect(9, Math.round(y + (preset.rowH - swSize) * 0.5), swSize, swSize, 2);
                ctx.fill();

                // Optional compact cluster pill on right side of gutter
                let maxLabelW = GUTTER_W - 28;
                const clText = this._formatClusterPill(meta.cluster);
                if (clText && preset.rowH >= 16) {
                    ctx.font = `400 10px ${p.fontSans}`;
                    const clW = Math.min(44, Math.ceil(ctx.measureText(clText).width) + 10);
                    const pillX = GUTTER_W - clW - 6;
                    const pillY = Math.round(y + (preset.rowH - 14) * 0.5);
                    ctx.fillStyle = p.bgMuted;
                    ctx.beginPath();
                    ctx.roundRect(pillX, pillY, clW, 14, 7);
                    ctx.fill();
                    ctx.fillStyle = p.textSubtle;
                    ctx.textAlign = "center";
                    ctx.fillText(clText, pillX + clW * 0.5, y + preset.rowH * 0.52);
                    maxLabelW = pillX - 28;
                }

                // Sequence label truncated cleanly
                ctx.font = `${meta.selected || meta.highlighted ? 600 : 400} ${preset.labelFont}px ${p.fontSans}`;
                ctx.fillStyle = meta.selected || meta.highlighted ? p.textPrimary : p.textSoft;
                ctx.textAlign = "left";
                const text = this._fitText(ctx, meta.label, Math.max(24, maxLabelW));
                ctx.fillText(text, 23, y + preset.rowH * 0.52);
            }

            ctx.restore();
        }

        _renderDock(ctx, dockX, dockW, gridY, gridH, virtualTop, rowStart, rowEnd) {
            const p = this.palette;
            const preset = this._preset();
            const labels = this.focusPairLabels || this._labelsForPair(this.focusPair) || ["i", "j"];

            ctx.save();
            // Subtle shadow separating sticky right dock from scrolling grid
            ctx.fillStyle = p.dark ? "rgba(0,0,0,0.32)" : "rgba(9,9,11,0.06)";
            ctx.fillRect(dockX - 4, 0, 4, gridY + gridH);

            // Dock Header (top half reserved for HTML dock controls; bottom half shows col_i & col_j labels)
            ctx.fillStyle = p.bgCard;
            ctx.fillRect(dockX, 0, dockW, RULER_H);
            ctx.fillStyle = p.accentSoft;
            ctx.fillRect(dockX + 8, 30, 32, 18);
            ctx.fillRect(dockX + 44, 30, 32, 18);
            ctx.font = `600 10.5px ${p.fontMono}`;
            ctx.fillStyle = p.accent;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(labels[0], dockX + 24, 39);
            ctx.fillText(labels[1], dockX + 60, 39);
            ctx.fillStyle = p.textSubtle;
            ctx.font = `600 10px ${p.fontSans}`;
            ctx.fillText(t("State"), dockX + 104, 39);

            // Dock Body
            ctx.beginPath();
            ctx.rect(dockX, gridY, dockW, gridH);
            ctx.clip();

            ctx.fillStyle = p.bgCard;
            ctx.fillRect(dockX, gridY, dockW, gridH);

            for (let r = rowStart; r <= rowEnd; r++) {
                const y = Math.floor(gridY + r * preset.rowH - virtualTop);
                const meta = this._getRowMeta(r);
                if (meta && meta.selected) {
                    ctx.fillStyle = p.selection;
                    ctx.fillRect(dockX, y, dockW, preset.rowH);
                } else if (r % 2 === 1) {
                    ctx.fillStyle = p.dark ? "rgba(255,255,255,0.015)" : "rgba(9,9,11,0.015)";
                    ctx.fillRect(dockX, y, dockW, preset.rowH);
                }

                if (!meta || !meta.pinned) continue;
                const aa0 = meta.pinned[0] || "-";
                const aa1 = meta.pinned[1] || "-";
                const [bg0, fg0] = this._aaColors(aa0, "");
                const [bg1, fg1] = this._aaColors(aa1, "");

                const boxY = y + 1;
                const boxH = Math.max(8, preset.rowH - 2);
                if (bg0) {
                    ctx.fillStyle = bg0;
                    ctx.fillRect(dockX + 10, boxY, 28, boxH);
                }
                if (bg1) {
                    ctx.fillStyle = bg1;
                    ctx.fillRect(dockX + 46, boxY, 28, boxH);
                }

                ctx.font = `600 ${preset.fontSize}px ${p.fontMono}`;
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillStyle = fg0;
                ctx.fillText(aa0, dockX + 24, y + preset.rowH * 0.53);
                ctx.fillStyle = fg1;
                ctx.fillText(aa1, dockX + 60, y + preset.rowH * 0.53);

                ctx.fillStyle = p.textSecondary;
                ctx.font = `600 10.5px ${p.fontMono}`;
                ctx.fillText(`${aa0}-${aa1}`, dockX + 104, y + preset.rowH * 0.53);
            }

            // Left hairline border of dock
            ctx.strokeStyle = p.border;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(dockX + 0.5, 0);
            ctx.lineTo(dockX + 0.5, gridY + gridH);
            ctx.stroke();

            ctx.restore();
        }

        _fitText(ctx, text, maxW) {
            if (!text) return "";
            if (ctx.measureText(text).width <= maxW) return text;
            let lo = 0;
            let hi = text.length;
            while (lo < hi) {
                const mid = Math.ceil((lo + hi) / 2);
                if (ctx.measureText(text.slice(0, mid) + "\u2026").width <= maxW) lo = mid;
                else hi = mid - 1;
            }
            return text.slice(0, Math.max(1, lo)) + "\u2026";
        }

        _isRowInDrag(r) {
            if (!this.gutterDrag) return false;
            const lo = Math.min(this.gutterDrag.startRow, this.gutterDrag.currentRow);
            const hi = Math.max(this.gutterDrag.startRow, this.gutterDrag.currentRow);
            return r >= lo && r <= hi;
        }

        _hitTest(clientX, clientY) {
            if (!this.index || !this.index.total_rows || !this.index.n_cols) return null;
            const rect = this.canvas.getBoundingClientRect();
            const x = clientX - rect.left;
            const y = clientY - rect.top;
            if (x < 0 || y < 0 || x > this.viewportW || y > this.viewportH) return null;

            const preset = this._preset();
            const dockW = this._dockWidth();
            const dockX = this.viewportW - dockW;
            const virtualTop = this.scrollerEl.scrollTop * this.scrollScaleY;
            const scrollLeft = this.scrollerEl.scrollLeft;

            if (y < RULER_H) {
                if (x >= GUTTER_W && x < dockX) {
                    const col = Math.floor((x - GUTTER_W + scrollLeft) / preset.cellW);
                    if (col >= 0 && col < this.index.n_cols) {
                        return { zone: "ruler", col, x, y };
                    }
                }
                return null;
            }

            const row = Math.floor((y - RULER_H + virtualTop) / preset.rowH);
            if (row < 0 || row >= this.index.total_rows) return null;

            if (x < GUTTER_W) {
                return { zone: "gutter", row, x, y };
            }
            if (dockW > 0 && x >= dockX) {
                return { zone: "dock", row, x, y };
            }
            const col = Math.floor((x - GUTTER_W + scrollLeft) / preset.cellW);
            if (col >= 0 && col < this.index.n_cols) {
                return { zone: "grid", row, col, x, y };
            }
            return null;
        }

        _showTooltip(hit) {
            if (!this.tooltipEl || !hit || !this.index) {
                this._hideTooltip();
                return;
            }
            const labels = this.index.col_labels || [];
            const colIndices = this.index.col_indices || [];
            const occ = this.index.col_occupancy || [];
            const cons = this.index.col_conservation || [];
            const consensus = this.index.col_consensus || "";

            let html = "";
            if (hit.zone === "ruler") {
                const lbl = labels[hit.col] !== undefined ? String(labels[hit.col]) : String(hit.col + 1);
                const actual = colIndices[hit.col] !== undefined ? colIndices[hit.col] : hit.col;
                const occPct = ((occ[hit.col] || 0) * 100).toFixed(1);
                const consPct = ((cons[hit.col] || 0) * 100).toFixed(1);
                const consCh = consensus[hit.col] || "-";
                html =
                    `<div class="tip-head">${this._esc(t("Position {pos} (col {col})", { pos: lbl, col: actual + 1 }))}</div>` +
                    `<div class="tip-row"><span class="tip-k">${this._esc(t("Consensus"))}</span><span>${this._esc(consCh)}</span></div>` +
                    `<div class="tip-row"><span class="tip-k">${this._esc(t("Occupancy"))}</span><span>${occPct}%</span></div>` +
                    `<div class="tip-row"><span class="tip-k">${this._esc(t("Conservation"))}</span><span>${consPct}%</span></div>` +
                    `<div class="tip-hint">${this._esc(t("Click column to color 2D SSN"))}</div>`;
            } else if (hit.zone === "gutter") {
                const meta = this._getRowMeta(hit.row);
                if (!meta) {
                    this._hideTooltip();
                    return;
                }
                const clTip = this._formatClusterTooltip(meta.cluster);
                html =
                    `<div class="tip-head">${this._esc(meta.label)}</div>` +
                    (clTip ? `<div class="tip-row"><span class="tip-k">${this._esc(t("Cluster"))}</span><span>${this._esc(clTip)}</span></div>` : "") +
                    `<div class="tip-hint">${this._esc(t("Click to focus; drag or Shift+click to select"))}</div>`;
            } else if (hit.zone === "dock") {
                const meta = this._getRowMeta(hit.row);
                if (!meta || !meta.pinned) {
                    this._hideTooltip();
                    return;
                }
                const pairLabels = this.focusPairLabels || this._labelsForPair(this.focusPair) || ["i", "j"];
                html =
                    `<div class="tip-head">${this._esc(meta.label)}</div>` +
                    `<div class="tip-row"><span class="tip-k">${this._esc(pairLabels[0] + " \u2194 " + pairLabels[1])}</span><span>${this._esc(meta.pinned[0] + "-" + meta.pinned[1])}</span></div>`;
            } else if (hit.zone === "grid") {
                const meta = this._getRowMeta(hit.row);
                const ch = this._getCharAt(hit.row, hit.col);
                if (!meta || ch === null) {
                    this._hideTooltip();
                    return;
                }
                const lbl = labels[hit.col] !== undefined ? String(labels[hit.col]) : String(hit.col + 1);
                html =
                    `<div class="tip-head">${this._esc(meta.label)}</div>` +
                    `<div class="tip-row"><span class="tip-k">${this._esc(t("Position {pos}", { pos: lbl }))}</span><span>${this._esc(ch || "-")}</span></div>`;
            }

            if (!html) {
                this._hideTooltip();
                return;
            }
            this.tooltipEl.innerHTML = html;
            this.tooltipEl.classList.add("show");
            const tipW = this.tooltipEl.offsetWidth || 180;
            const tipH = this.tooltipEl.offsetHeight || 60;
            let left = hit.x + 14;
            let top = hit.y + 14;
            if (left + tipW > this.viewportW - 8) left = Math.max(8, hit.x - tipW - 14);
            if (top + tipH > this.viewportH - 8) top = Math.max(8, hit.y - tipH - 14);
            this.tooltipEl.style.left = left + "px";
            this.tooltipEl.style.top = top + "px";
        }

        _hideTooltip() {
            if (this.tooltipEl) this.tooltipEl.classList.remove("show");
        }

        _formatClusterPill(cluster) {
            if (cluster === null || cluster === undefined || cluster === "") return "";
            if (typeof cluster === "number") {
                return cluster < 0 ? t("Noise") : "C" + cluster;
            }
            return String(cluster).slice(0, 7);
        }

        _formatClusterTooltip(cluster) {
            if (cluster === null || cluster === undefined || cluster === "") return "";
            if (typeof cluster === "number") {
                return cluster < 0 ? t("Noise") : String(cluster);
            }
            return String(cluster);
        }

        _esc(str) {
            return String(str)
                .replace(/&/g, "&amp;")
                .replace(/</g, "&lt;")
                .replace(/>/g, "&gt;")
                .replace(/"/g, "&quot;");
        }

        async _collectNodesInRange(r0, r1) {
            if (!this.index || !this.index.token) return [];
            const lo = Math.max(0, Math.min(r0, r1));
            const hi = Math.min(this.index.total_rows - 1, Math.max(r0, r1));
            const nodes = [];
            const missingBlocks = new Set();
            for (let r = lo; r <= hi; r++) {
                const meta = this._getRowMeta(r);
                if (!meta) missingBlocks.add(Math.floor(r / ROW_BLOCK));
            }
            if (missingBlocks.size > 0 && missingBlocks.size <= 16) {
                const token = this.index.token;
                const pin = this._pinParam();
                await Promise.all(Array.from(missingBlocks).map(async (rb) => {
                    const rStart = rb * ROW_BLOCK;
                    const rCount = Math.min(ROW_BLOCK, this.index.total_rows - rStart);
                    const params = new URLSearchParams({
                        token,
                        row_start: String(rStart),
                        row_count: String(rCount),
                        col_start: "0",
                        col_count: "1",
                    });
                    if (pin) params.set("pin", pin);
                    try {
                        const res = await fetch("/api/dca/msa/slice?" + params.toString(), { cache: "no-store" });
                        if (!res.ok) return;
                        const payload = await res.json();
                        const mKey = this._metaKey(token, rb, pin);
                        const map = new Map();
                        for (const item of payload.rows || []) {
                            map.set(item.row, {
                                row: item.row,
                                node: item.node,
                                label: item.label || String(item.node),
                                cluster: item.cluster === null || item.cluster === undefined ? null : item.cluster,
                                color: item.color || "",
                                selected: this.hasLiveSelection
                                    ? this.selectedNodes.has(item.node)
                                    : Boolean(item.selected),
                                highlighted: this.highlightedNode !== null && this.highlightedNode !== undefined
                                    ? this.highlightedNode === item.node
                                    : Boolean(item.highlighted),
                                pinned: Array.isArray(item.pinned) ? item.pinned : null,
                            });
                        }
                        lruSet(this.rowMetaCache, mKey, map, MAX_META_BLOCKS);
                    } catch (err) {}
                }));
            }
            for (let r = lo; r <= hi; r++) {
                const meta = this._getRowMeta(r);
                if (meta && meta.node !== undefined && meta.node !== null) {
                    nodes.push(meta.node);
                }
            }
            return nodes;
        }

        _bindEvents() {
            this.scrollerEl.addEventListener("scroll", () => {
                this._hideTooltip();
                this.requestRender();
            }, { passive: true });

            const handleWheel = (event) => {
                if (!this.index) return;
                if (event.ctrlKey || event.metaKey) {
                    event.preventDefault();
                    let dy = event.deltaY;
                    if (event.deltaMode === 1) dy *= 24;
                    else if (event.deltaMode === 2) dy *= 240;
                    this._zoomAtClientX(event.clientX, dy);
                    return;
                }
                if (event.currentTarget !== this.canvas) return;
                event.preventDefault();
                let dx = event.deltaX;
                let dy = event.deltaY;
                if (event.deltaMode === 1) {
                    dx *= 20;
                    dy *= 20;
                }
                if (event.shiftKey && Math.abs(dy) > Math.abs(dx)) {
                    dx = dy;
                    dy = 0;
                }
                this.scrollerEl.scrollLeft += dx;
                this.scrollerEl.scrollTop += dy;
            };
            this.canvas.addEventListener("wheel", handleWheel, { passive: false });
            this.bodyEl.addEventListener("wheel", (event) => {
                if (!this.index) return;
                if (event.target === this.canvas) return;
                if (event.ctrlKey || event.metaKey) {
                    handleWheel(event);
                }
            }, { passive: false });

            this.canvas.addEventListener("pointermove", (event) => {
                if (this.gutterDrag) {
                    const hit = this._hitTest(event.clientX, event.clientY);
                    if (hit && hit.row !== undefined) {
                        if (hit.row !== this.gutterDrag.currentRow) {
                            this.gutterDrag.currentRow = hit.row;
                            this.gutterDrag.moved = true;
                            this.requestRender();
                        }
                    }
                    return;
                }
                const hit = this._hitTest(event.clientX, event.clientY);
                const prevZone = this.hoverInfo ? this.hoverInfo.zone : "";
                const prevRow = this.hoverInfo ? this.hoverInfo.row : -1;
                const prevCol = this.hoverInfo ? this.hoverInfo.col : -1;
                this.hoverInfo = hit;
                this.canvas.style.cursor = hit && (hit.zone === "ruler" || hit.zone === "gutter") ? "pointer" : "default";
                if (!hit) {
                    this._hideTooltip();
                } else {
                    this._showTooltip(hit);
                }
                if ((hit ? hit.zone : "") !== prevZone || (hit ? hit.row : -1) !== prevRow || (hit ? hit.col : -1) !== prevCol) {
                    this.requestRender();
                }
            });

            this.canvas.addEventListener("pointerleave", () => {
                if (!this.gutterDrag) {
                    this.hoverInfo = null;
                    this._hideTooltip();
                    this.requestRender();
                }
            });

            this.canvas.addEventListener("pointerdown", (event) => {
                if (event.button !== 0 || !this.index) return;
                const hit = this._hitTest(event.clientX, event.clientY);
                if (!hit) return;

                if (hit.zone === "ruler") {
                    const colIndices = this.index.col_indices || [];
                    const labels = this.index.col_labels || [];
                    const actualCol = colIndices[hit.col] !== undefined ? colIndices[hit.col] : hit.col;
                    const lbl = labels[hit.col] !== undefined ? String(labels[hit.col]) : String(actualCol + 1);
                    this.onColorColumn(actualCol, lbl);
                    return;
                }

                if (hit.zone === "gutter") {
                    this.canvas.setPointerCapture(event.pointerId);
                    this.gutterDrag = {
                        pointerId: event.pointerId,
                        startRow: hit.row,
                        currentRow: hit.row,
                        shiftKey: event.shiftKey,
                        ctrlKey: event.ctrlKey || event.metaKey,
                        moved: false,
                    };
                    this.requestRender();
                    return;
                }

                if (hit.zone === "grid" || hit.zone === "dock") {
                    const meta = this._getRowMeta(hit.row);
                    if (meta && meta.node !== undefined && meta.node !== null) {
                        if (event.ctrlKey || event.metaKey) {
                            this.onSelectNodes([meta.node], "toggle");
                        } else {
                            this.onFocusNode(meta.node);
                        }
                        this.lastClickedRow = hit.row;
                    }
                }
            });

            const finishDrag = async (event) => {
                if (!this.gutterDrag) return;
                const drag = this.gutterDrag;
                this.gutterDrag = null;
                try {
                    if (this.canvas.hasPointerCapture(drag.pointerId)) {
                        this.canvas.releasePointerCapture(drag.pointerId);
                    }
                } catch (err) {}

                if (drag.moved) {
                    const nodes = await this._collectNodesInRange(drag.startRow, drag.currentRow);
                    if (nodes.length) {
                        this.onSelectNodes(nodes, drag.ctrlKey ? "add" : "replace");
                    }
                    this.lastClickedRow = drag.currentRow;
                } else if (drag.shiftKey && this.lastClickedRow >= 0) {
                    const nodes = await this._collectNodesInRange(this.lastClickedRow, drag.startRow);
                    if (nodes.length) {
                        this.onSelectNodes(nodes, drag.ctrlKey ? "add" : "replace");
                    }
                } else if (drag.ctrlKey) {
                    const meta = this._getRowMeta(drag.startRow);
                    if (meta && meta.node !== undefined && meta.node !== null) {
                        this.onSelectNodes([meta.node], "toggle");
                    }
                    this.lastClickedRow = drag.startRow;
                } else {
                    const meta = this._getRowMeta(drag.startRow);
                    if (meta && meta.node !== undefined && meta.node !== null) {
                        this.onFocusNode(meta.node);
                    }
                    this.lastClickedRow = drag.startRow;
                }
                this.requestRender();
            };

            this.canvas.addEventListener("pointerup", finishDrag);
            this.canvas.addEventListener("pointercancel", () => {
                this.gutterDrag = null;
                this.requestRender();
            });

            this.canvas.addEventListener("keydown", (event) => {
                if (!this.index) return;
                const preset = this._preset();
                if (event.key === "ArrowDown") {
                    event.preventDefault();
                    this.scrollerEl.scrollTop += preset.rowH * 3;
                } else if (event.key === "ArrowUp") {
                    event.preventDefault();
                    this.scrollerEl.scrollTop -= preset.rowH * 3;
                } else if (event.key === "ArrowRight") {
                    event.preventDefault();
                    this.scrollerEl.scrollLeft += preset.cellW * 6;
                } else if (event.key === "ArrowLeft") {
                    event.preventDefault();
                    this.scrollerEl.scrollLeft -= preset.cellW * 6;
                } else if (event.key === "PageDown") {
                    event.preventDefault();
                    this.scrollerEl.scrollTop += this._gridHeight() * 0.85;
                } else if (event.key === "PageUp") {
                    event.preventDefault();
                    this.scrollerEl.scrollTop -= this._gridHeight() * 0.85;
                } else if (event.key === "Home") {
                    event.preventDefault();
                    this.scrollerEl.scrollLeft = 0;
                    if (event.ctrlKey) this.scrollerEl.scrollTop = 0;
                }
            });

            new ResizeObserver(() => this.resize()).observe(this.bodyEl);
        }
    }

    DS.MsaViewer = MsaViewer;
})(window.DcaStudio);
