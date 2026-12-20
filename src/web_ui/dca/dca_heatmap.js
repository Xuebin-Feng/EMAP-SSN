/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Interactive HiDPI Canvas L x L Coupling Map for EMAP-SSN's MSA & DCA Studio.
 * Supports Single, Split A/B, Diff A-B, A Only, and B Only modes, smooth
 * cursor-centered zoom and drag pan, perceptually uniform sequential and
 * diverging palettes, top-pair rings, hover crosshairs, and publication PNG/SVG export.
 */
window.DcaStudio = window.DcaStudio || {};

(function (DS) {
    "use strict";

    function decodeFloat32Base64(b64) {
        if (!b64 || typeof b64 !== "string") return null;
        const bin = atob(b64);
        const len = bin.length;
        const bytes = new Uint8Array(len);
        for (let i = 0; i < len; i++) {
            bytes[i] = bin.charCodeAt(i);
        }
        return new Float32Array(bytes.buffer, bytes.byteOffset, Math.floor(len / 4));
    }

    DS.decodeFloat32Base64 = decodeFloat32Base64;

    function buildLut(stops) {
        const lut = new Uint8ClampedArray(256 * 3);
        for (let idx = 0; idx < 256; idx++) {
            const u = idx / 255;
            let s0 = stops[0];
            let s1 = stops[stops.length - 1];
            for (let k = 0; k < stops.length - 1; k++) {
                if (u >= stops[k][0] && u <= stops[k + 1][0]) {
                    s0 = stops[k];
                    s1 = stops[k + 1];
                    break;
                }
            }
            const span = Math.max(1e-6, s1[0] - s0[0]);
            const f = Math.max(0, Math.min(1, (u - s0[0]) / span));
            lut[idx * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
            lut[idx * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
            lut[idx * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
        }
        return lut;
    }

    // Publication sequential scale for light backgrounds (quiet off-white -> amber -> crimson -> indigo)
    const STOPS_SEQ_LIGHT = [
        [0.00, 250, 250, 252],
        [0.18, 254, 232, 184],
        [0.42, 252, 146, 72],
        [0.66, 217, 45, 58],
        [0.85, 126, 29, 126],
        [1.00, 30, 17, 74],
    ];

    // High-contrast sequential scale for dark backgrounds (zinc-950 -> indigo -> magenta -> amber -> ivory)
    const STOPS_SEQ_DARK = [
        [0.00, 17, 17, 19],
        [0.20, 48, 22, 92],
        [0.44, 124, 34, 128],
        [0.68, 209, 68, 98],
        [0.86, 249, 148, 72],
        [1.00, 254, 249, 195],
    ];

    // Diverging Diff (A - B) scales: Cobalt Blue (B > A) -> Neutral -> Crimson Orange (A > B)
    const STOPS_DIFF_LIGHT = [
        [0.00, 29, 78, 216],
        [0.25, 96, 165, 250],
        [0.50, 244, 244, 245],
        [0.75, 251, 146, 60],
        [1.00, 220, 38, 38],
    ];

    const STOPS_DIFF_DARK = [
        [0.00, 59, 130, 246],
        [0.25, 37, 99, 235],
        [0.50, 28, 28, 33],
        [0.75, 234, 88, 12],
        [1.00, 248, 113, 113],
    ];

    const LUT_SEQ_LIGHT = buildLut(STOPS_SEQ_LIGHT);
    const LUT_SEQ_DARK = buildLut(STOPS_SEQ_DARK);
    const LUT_DIFF_LIGHT = buildLut(STOPS_DIFF_LIGHT);
    const LUT_DIFF_DARK = buildLut(STOPS_DIFF_DARK);

    function cssStopList(stops) {
        return stops.map((s) => ({
            offset: (s[0] * 100).toFixed(1) + "%",
            color: `rgb(${s[1]},${s[2]},${s[3]})`,
        }));
    }

    function niceTickStep(span, maxTicks) {
        if (span <= 0) return 1;
        const raw = span / Math.max(2, maxTicks);
        const mag = Math.pow(10, Math.floor(Math.log10(raw)));
        const norm = raw / mag;
        if (norm <= 1.5) return mag;
        if (norm <= 3) return 2 * mag;
        if (norm <= 7) return 5 * mag;
        return 10 * mag;
    }

    function fmtScore(val) {
        if (val === null || val === undefined || !Number.isFinite(val)) return "\u2014";
        if (Math.abs(val) >= 10) return val.toFixed(2);
        return val.toFixed(3);
    }

    function fmtTick(val, scaleMax) {
        if (val === null || val === undefined || !Number.isFinite(val)) return "\u2014";
        const decimals = Math.abs(scaleMax) >= 10 ? 2 : 3;
        return val.toFixed(decimals);
    }

    function escHtml(str) {
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function escXml(str) {
        return escHtml(str).replace(/'/g, "&apos;");
    }

    class HeatmapView {
        constructor(options) {
            this.stageEl = options.stageEl;
            this.canvas = options.canvas;
            this.ctx = this.canvas.getContext("2d");
            this.tooltipEl = options.tooltipEl;
            this.onSelectPair = options.onSelectPair || (() => {});

            this.result = null;
            this.matrixA = null;
            this.matrixB = null;
            this.L = 0;
            this.displayMode = "a"; // "split" | "diff" | "a" | "b"
            this.minSep = 6;

            this.selectedPair = null; // { col_i, col_j, idx_i, idx_j }
            this.hoverCell = null; // { i, j, x, y }

            this.zoom = 1;
            this.panX = 0; // matrix column coordinate at left edge of plot
            this.panY = 0; // matrix row coordinate at top edge of plot

            this.viewportW = 0;
            this.viewportH = 0;
            this.dpr = window.devicePixelRatio || 1;
            this.plotRect = { x: 48, y: 18, size: 100 };

            this.offscreen = document.createElement("canvas");
            this.offscreenCtx = this.offscreen.getContext("2d");
            this.offscreenDirty = true;

            this.dragState = null;
            this.rafId = 0;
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
                border: get("--border-color", dark ? "#27272a" : "#e4e4e7"),
                textPrimary: get("--text-primary", dark ? "#fafafa" : "#09090b"),
                textSecondary: get("--text-secondary", dark ? "#a1a1aa" : "#52525b"),
                textSubtle: get("--text-subtle", dark ? "#8e8e96" : "#71717a"),
                accent: get("--accent", dark ? "#8289ff" : "#5b5bd6"),
                fontSans: get("--font-family", "sans-serif"),
                fontMono: get("--font-mono", "monospace"),
            };
        }

        refreshTheme() {
            this.palette = this._readThemePalette();
            this.offscreenDirty = true;
            this.requestRender();
        }

        setResult(result, minSep) {
            this.result = result || null;
            if (typeof minSep === "number" && Number.isFinite(minSep)) {
                this.minSep = Math.max(1, Math.round(minSep));
            }
            if (!this.result) {
                this.matrixA = null;
                this.matrixB = null;
                this.L = 0;
                this.selectedPair = null;
                this.hoverCell = null;
                this._hideTooltip();
                this.requestRender();
                return;
            }
            this.L = Number(this.result.l_kept) || (Array.isArray(this.result.col_indices) ? this.result.col_indices.length : 0);
            this.matrixA = decodeFloat32Base64(this.result.matrix_a_b64);
            this.matrixB = this.result.has_compare ? decodeFloat32Base64(this.result.matrix_b_b64) : null;
            if (this.result.has_compare && this.matrixB) {
                if (this.displayMode !== "split" && this.displayMode !== "diff" && this.displayMode !== "a" && this.displayMode !== "b") {
                    this.displayMode = "split";
                }
            } else {
                this.displayMode = "a";
            }
            this.resetZoom(false);
            this.offscreenDirty = true;
            this.requestRender();
        }

        setDisplayMode(mode) {
            if (!this.result) return;
            if (!this.result.has_compare && mode !== "a") mode = "a";
            this.displayMode = mode;
            this.offscreenDirty = true;
            this.requestRender();
        }

        setMinSep(minSep) {
            const next = Math.max(1, Math.round(Number(minSep) || 6));
            if (next === this.minSep) return;
            this.minSep = next;
            this.offscreenDirty = true;
            this.requestRender();
        }

        setSelectedPair(colI, colJ) {
            if (colI === null || colI === undefined || colJ === null || colJ === undefined || !this.result) {
                this.selectedPair = null;
                this.requestRender();
                return;
            }
            const colIndices = this.result.col_indices || [];
            const idxI = colIndices.indexOf(Number(colI));
            const idxJ = colIndices.indexOf(Number(colJ));
            this.selectedPair = { col_i: Number(colI), col_j: Number(colJ), idx_i: idxI, idx_j: idxJ };
            this.requestRender();
        }

        resetZoom(redraw = true) {
            this.zoom = 1;
            this.panX = 0;
            this.panY = 0;
            if (redraw) this.requestRender();
        }

        resize() {
            const w = Math.max(1, this.stageEl.clientWidth);
            const h = Math.max(1, this.stageEl.clientHeight);
            const dpr = window.devicePixelRatio || 1;
            if (w === this.viewportW && h === this.viewportH && dpr === this.dpr) return;
            this.viewportW = w;
            this.viewportH = h;
            this.dpr = dpr;
            this.canvas.width = Math.round(w * dpr);
            this.canvas.height = Math.round(h * dpr);
            this._computePlotRect();
            this.requestRender();
        }

        requestRender() {
            if (this.rafId) return;
            this.rafId = window.requestAnimationFrame(() => {
                this.rafId = 0;
                this._render();
            });
        }

        _computePlotRect() {
            const padLeft = 50;
            const padTop = 18;
            const padRight = 76;
            const padBottom = 42;
            const availW = Math.max(60, this.viewportW - padLeft - padRight);
            const availH = Math.max(60, this.viewportH - padTop - padBottom);
            const size = Math.floor(Math.min(availW, availH));
            const x = Math.floor(padLeft + (availW - size) * 0.5);
            const y = Math.floor(padTop + (availH - size) * 0.5);
            this.plotRect = { x, y, size };
        }

        _effectiveMode() {
            if (!this.result || !this.result.has_compare || !this.matrixB) return "a";
            return this.displayMode;
        }

        _scaleMax() {
            if (!this.result) return 1;
            const mode = this._effectiveMode();
            const va = Math.max(1e-6, Number(this.result.vmax_a) || 1);
            const vb = Math.max(1e-6, Number(this.result.vmax_b) || 1);
            const vd = Math.max(1e-6, Number(this.result.vmax_diff) || Math.max(va, vb));
            if (mode === "split") return Math.max(va, vb);
            if (mode === "diff") return vd;
            if (mode === "b") return vb;
            return va;
        }

        _pairSep(i, j) {
            const cols = this.result && this.result.col_indices;
            if (cols && cols[i] !== undefined && cols[j] !== undefined) {
                return Math.abs(cols[i] - cols[j]);
            }
            return Math.abs(i - j);
        }

        _bakeMatrixCanvas(targetCanvas, dark) {
            const L = this.L;
            targetCanvas.width = Math.max(1, L);
            targetCanvas.height = Math.max(1, L);
            const ctx = targetCanvas.getContext("2d");
            if (!L || !this.matrixA) return;

            const img = ctx.createImageData(L, L);
            const data = img.data;
            const mode = this._effectiveMode();
            const vmax = this._scaleMax();
            const invMax = 1 / Math.max(1e-6, vmax);
            const lut = mode === "diff"
                ? (dark ? LUT_DIFF_DARK : LUT_DIFF_LIGHT)
                : (dark ? LUT_SEQ_DARK : LUT_SEQ_LIGHT);

            const diagR = dark ? 26 : 238;
            const diagG = dark ? 26 : 238;
            const diagB = dark ? 31 : 242;

            const matA = this.matrixA;
            const matB = this.matrixB;
            const cols = this.result.col_indices || null;

            for (let row = 0; row < L; row++) {
                const colRow = cols ? cols[row] : row;
                const rowOff = row * L;
                for (let col = 0; col < L; col++) {
                    const pIdx = (rowOff + col) * 4;
                    const colCol = cols ? cols[col] : col;
                    if (Math.abs(colRow - colCol) < this.minSep) {
                        data[pIdx] = diagR;
                        data[pIdx + 1] = diagG;
                        data[pIdx + 2] = diagB;
                        data[pIdx + 3] = 255;
                        continue;
                    }

                    let lutIdx = 0;
                    const idx = rowOff + col;
                    if (mode === "diff" && matB) {
                        const diff = (matA[idx] || 0) - (matB[idx] || 0);
                        const norm = Math.max(-1, Math.min(1, diff * invMax));
                        lutIdx = Math.round((norm * 0.5 + 0.5) * 255);
                    } else if (mode === "split" && matB) {
                        const val = col > row ? (matA[idx] || 0) : (matB[idx] || 0);
                        const norm = Math.max(0, Math.min(1, val * invMax));
                        lutIdx = Math.round(norm * 255);
                    } else if (mode === "b" && matB) {
                        const val = matB[idx] || 0;
                        const norm = Math.max(0, Math.min(1, val * invMax));
                        lutIdx = Math.round(norm * 255);
                    } else {
                        const val = matA[idx] || 0;
                        const norm = Math.max(0, Math.min(1, val * invMax));
                        lutIdx = Math.round(norm * 255);
                    }
                    const lOff = lutIdx * 3;
                    data[pIdx] = lut[lOff];
                    data[pIdx + 1] = lut[lOff + 1];
                    data[pIdx + 2] = lut[lOff + 2];
                    data[pIdx + 3] = 255;
                }
            }
            ctx.putImageData(img, 0, 0);
        }

        _clampPan() {
            if (!this.L) {
                this.panX = 0;
                this.panY = 0;
                return;
            }
            const visSpan = this.L / this.zoom;
            const maxPan = Math.max(0, this.L - visSpan);
            this.panX = Math.max(0, Math.min(maxPan, this.panX));
            this.panY = Math.max(0, Math.min(maxPan, this.panY));
        }

        _cellToScreen(row, col) {
            const { x, y, size } = this.plotRect;
            const visSpan = this.L / this.zoom;
            const px = x + ((col + 0.5 - this.panX) / visSpan) * size;
            const py = y + ((row + 0.5 - this.panY) / visSpan) * size;
            return { x: px, y: py, cellPx: size / visSpan };
        }

        _screenToCell(sx, sy) {
            const { x, y, size } = this.plotRect;
            if (!this.L || sx < x || sy < y || sx >= x + size || sy >= y + size) return null;
            const visSpan = this.L / this.zoom;
            const col = Math.floor(this.panX + ((sx - x) / size) * visSpan);
            const row = Math.floor(this.panY + ((sy - y) / size) * visSpan);
            if (row < 0 || row >= this.L || col < 0 || col >= this.L) return null;
            return { row, col };
        }

        _render() {
            this.resize();
            const ctx = this.ctx;
            const p = this.palette;
            const w = this.viewportW;
            const h = this.viewportH;

            ctx.save();
            ctx.scale(this.dpr, this.dpr);
            ctx.fillStyle = p.bgCanvas;
            ctx.fillRect(0, 0, w, h);

            if (!this.result || !this.L || !this.matrixA) {
                ctx.restore();
                return;
            }

            if (this.offscreenDirty) {
                this._bakeMatrixCanvas(this.offscreen, p.dark);
                this.offscreenDirty = false;
            }

            this._clampPan();
            const { x, y, size } = this.plotRect;
            const visSpan = this.L / this.zoom;
            const mode = this._effectiveMode();

            // Draw pixel-sharp matrix slice
            ctx.save();
            ctx.beginPath();
            ctx.rect(x, y, size, size);
            ctx.clip();
            ctx.imageSmoothingEnabled = false;
            ctx.drawImage(
                this.offscreen,
                this.panX, this.panY, visSpan, visSpan,
                x, y, size, size
            );

            // Crisp diagonal separator
            const diagStart = this._cellToScreen(-0.5, -0.5);
            const diagEnd = this._cellToScreen(this.L - 0.5, this.L - 0.5);
            ctx.strokeStyle = p.dark ? "rgba(255,255,255,0.22)" : "rgba(9,9,11,0.18)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(diagStart.x, diagStart.y);
            ctx.lineTo(diagEnd.x, diagEnd.y);
            ctx.stroke();

            // Subtle rings around top coupled pairs (top 15)
            const topPairs = Array.isArray(this.result.top_pairs) ? this.result.top_pairs.slice(0, 15) : [];
            const cols = this.result.col_indices || [];
            const ringR = Math.max(3.5, Math.min(8, (size / visSpan) * 0.65));
            ctx.strokeStyle = p.dark ? "rgba(250,250,250,0.48)" : "rgba(9,9,11,0.42)";
            ctx.lineWidth = 1.1;
            for (const pair of topPairs) {
                const ii = pair.idx_i !== undefined ? pair.idx_i : cols.indexOf(pair.col_i);
                const jj = pair.idx_j !== undefined ? pair.idx_j : cols.indexOf(pair.col_j);
                if (ii < 0 || jj < 0) continue;
                const a = Math.min(ii, jj);
                const b = Math.max(ii, jj);
                // Upper triangle
                const pt1 = this._cellToScreen(a, b);
                ctx.beginPath();
                ctx.arc(pt1.x, pt1.y, ringR, 0, Math.PI * 2);
                ctx.stroke();
                // Lower triangle (except when split mode focuses A in upper)
                if (mode !== "split") {
                    const pt2 = this._cellToScreen(b, a);
                    ctx.beginPath();
                    ctx.arc(pt2.x, pt2.y, ringR, 0, Math.PI * 2);
                    ctx.stroke();
                }
            }

            // Prominent highlight ring + crosshairs on selected pair
            if (this.selectedPair && this.selectedPair.idx_i >= 0 && this.selectedPair.idx_j >= 0) {
                const si = this.selectedPair.idx_i;
                const sj = this.selectedPair.idx_j;
                const a = Math.min(si, sj);
                const b = Math.max(si, sj);
                const coords = [[a, b], [b, a]];
                for (const [rr, cc] of coords) {
                    const pt = this._cellToScreen(rr, cc);
                    ctx.strokeStyle = p.accent;
                    ctx.lineWidth = 2;
                    ctx.beginPath();
                    ctx.arc(pt.x, pt.y, Math.max(5.5, ringR + 2), 0, Math.PI * 2);
                    ctx.stroke();
                    ctx.strokeStyle = p.dark ? "#18181b" : "#ffffff";
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.arc(pt.x, pt.y, Math.max(3.5, ringR), 0, Math.PI * 2);
                    ctx.stroke();
                }
            }

            // Hover crosshairs
            if (this.hoverCell) {
                const pt = this._cellToScreen(this.hoverCell.row, this.hoverCell.col);
                ctx.strokeStyle = p.dark ? "rgba(250,250,250,0.45)" : "rgba(9,9,11,0.35)";
                ctx.lineWidth = 1;
                ctx.setLineDash([3, 3]);
                ctx.beginPath();
                ctx.moveTo(x, pt.y);
                ctx.lineTo(x + size, pt.y);
                ctx.moveTo(pt.x, y);
                ctx.lineTo(pt.x, y + size);
                ctx.stroke();
                ctx.setLineDash([]);
            }

            // Corner triangle badges in Split A/B mode
            if (mode === "split") {
                this._drawCornerBadge(ctx, x + size - 8, y + 8, t("Subset A"), "right", "top");
                this._drawCornerBadge(ctx, x + 8, y + size - 8, t("Subset B"), "left", "bottom");
            }

            ctx.restore();

            // Plot border
            ctx.strokeStyle = p.border;
            ctx.lineWidth = 1;
            ctx.strokeRect(x + 0.5, y + 0.5, size - 1, size - 1);

            // Axes & ticks
            this._drawAxes(ctx, x, y, size, visSpan, p);

            // Vertical colorbar legend
            this._drawColorbar(ctx, x + size + 16, y, 12, size, mode, p);

            ctx.restore();
        }

        _drawCornerBadge(ctx, bx, by, text, align, baseline) {
            const p = this.palette;
            ctx.save();
            ctx.font = `600 10.5px ${p.fontSans}`;
            const tw = ctx.measureText(text).width;
            const pw = tw + 12;
            const ph = 18;
            const rx = align === "right" ? bx - pw : bx;
            const ry = baseline === "bottom" ? by - ph : by;
            ctx.fillStyle = p.dark ? "rgba(24,24,27,0.82)" : "rgba(255,255,255,0.88)";
            ctx.strokeStyle = p.border;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.roundRect(rx, ry, pw, ph, 9);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = p.textPrimary;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(text, rx + pw * 0.5, ry + ph * 0.52);
            ctx.restore();
        }

        _drawAxes(ctx, x, y, size, visSpan, p) {
            const labels = this.result.col_labels || [];
            const maxTicks = Math.max(3, Math.floor(size / 54));
            const step = niceTickStep(visSpan, maxTicks);
            const firstTick = Math.ceil(this.panX / step) * step;
            const firstTickY = Math.ceil(this.panY / step) * step;

            ctx.fillStyle = p.textSubtle;
            ctx.strokeStyle = p.border;
            ctx.lineWidth = 1;
            ctx.font = `400 10.5px ${p.fontMono}`;

            // Bottom X ticks
            ctx.textAlign = "center";
            ctx.textBaseline = "top";
            for (let idx = firstTick; idx < this.panX + visSpan; idx += step) {
                const i = Math.round(idx);
                if (i < 0 || i >= this.L) continue;
                const px = x + ((i + 0.5 - this.panX) / visSpan) * size;
                if (px < x + 4 || px > x + size - 4) continue;
                const lbl = labels[i] !== undefined ? String(labels[i]) : String(i + 1);
                ctx.beginPath();
                ctx.moveTo(px, y + size);
                ctx.lineTo(px, y + size + 4);
                ctx.stroke();
                ctx.fillText(lbl, px, y + size + 6);
            }

            // Left Y ticks
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            for (let idx = firstTickY; idx < this.panY + visSpan; idx += step) {
                const i = Math.round(idx);
                if (i < 0 || i >= this.L) continue;
                const py = y + ((i + 0.5 - this.panY) / visSpan) * size;
                if (py < y + 4 || py > y + size - 4) continue;
                const lbl = labels[i] !== undefined ? String(labels[i]) : String(i + 1);
                ctx.beginPath();
                ctx.moveTo(x - 4, py);
                ctx.lineTo(x, py);
                ctx.stroke();
                ctx.fillText(lbl, x - 7, py);
            }

            // Axis title
            ctx.font = `600 11px ${p.fontSans}`;
            ctx.fillStyle = p.textSecondary;
            ctx.textAlign = "center";
            ctx.textBaseline = "bottom";
            ctx.fillText(t("Residue Position"), x + size * 0.5, y + size + 36);
        }

        _drawColorbar(ctx, bx, by, bw, bh, mode, p) {
            const stops = mode === "diff"
                ? (p.dark ? STOPS_DIFF_DARK : STOPS_DIFF_LIGHT)
                : (p.dark ? STOPS_SEQ_DARK : STOPS_SEQ_LIGHT);
            const grad = ctx.createLinearGradient(0, by + bh, 0, by);
            for (const s of stops) {
                grad.addColorStop(s[0], `rgb(${s[1]},${s[2]},${s[3]})`);
            }
            ctx.fillStyle = grad;
            ctx.fillRect(bx, by, bw, bh);
            ctx.strokeStyle = p.border;
            ctx.lineWidth = 1;
            ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, bh - 1);

            const vmax = this._scaleMax();
            ctx.fillStyle = p.textSubtle;
            ctx.font = `400 10px ${p.fontMono}`;
            ctx.textAlign = "left";
            if (mode === "diff") {
                ctx.textBaseline = "top";
                ctx.fillText("+" + fmtTick(vmax, vmax), bx + bw + 5, by);
                ctx.textBaseline = "middle";
                ctx.fillText(fmtTick(0, vmax), bx + bw + 5, by + bh * 0.5);
                ctx.textBaseline = "bottom";
                ctx.fillText("-" + fmtTick(vmax, vmax), bx + bw + 5, by + bh);
            } else {
                ctx.textBaseline = "top";
                ctx.fillText(fmtTick(vmax, vmax), bx + bw + 5, by);
                ctx.textBaseline = "middle";
                ctx.fillText(fmtTick(vmax * 0.5, vmax), bx + bw + 5, by + bh * 0.5);
                ctx.textBaseline = "bottom";
                ctx.fillText(fmtTick(0, vmax), bx + bw + 5, by + bh);
            }
        }

        _showTooltip(cell, clientX, clientY) {
            if (!this.tooltipEl || !cell || !this.result) {
                this._hideTooltip();
                return;
            }
            const i = cell.row;
            const j = cell.col;
            const labels = this.result.col_labels || [];
            const lblI = labels[i] !== undefined ? String(labels[i]) : String(i + 1);
            const lblJ = labels[j] !== undefined ? String(labels[j]) : String(j + 1);
            const sep = this._pairSep(i, j);
            const idx = i * this.L + j;
            const scoreA = this.matrixA ? this.matrixA[idx] : null;
            const scoreB = this.matrixB ? this.matrixB[idx] : null;
            const mode = this._effectiveMode();

            let html = `<div class="tip-head">${escHtml(lblI)} \u2194 ${escHtml(lblJ)}</div>`;
            html += `<div class="tip-row"><span class="tip-k">${escHtml(t("Separation"))}</span><span>${sep}</span></div>`;
            if (this.result.has_compare && this.matrixB) {
                const diff = (scoreA || 0) - (scoreB || 0);
                const triNote = mode === "split"
                    ? (j > i ? t("Upper triangle (A)") : i > j ? t("Lower triangle (B)") : "")
                    : "";
                html += `<div class="tip-row"><span class="tip-k">${escHtml(t("Score A"))}</span><span>${fmtScore(scoreA)}</span></div>`;
                html += `<div class="tip-row"><span class="tip-k">${escHtml(t("Score B"))}</span><span>${fmtScore(scoreB)}</span></div>`;
                html += `<div class="tip-row"><span class="tip-k">\u0394 (A\u2212B)</span><span>${(diff >= 0 ? "+" : "") + fmtScore(diff)}</span></div>`;
                if (triNote) {
                    html += `<div class="tip-hint">${escHtml(triNote)}</div>`;
                }
            } else {
                html += `<div class="tip-row"><span class="tip-k">${escHtml(t("Score"))}</span><span>${fmtScore(scoreA)}</span></div>`;
            }
            if (i !== j) {
                html += `<div class="tip-hint">${escHtml(t("Click to inspect pair and pin in MSA"))}</div>`;
            }

            this.tooltipEl.innerHTML = html;
            this.tooltipEl.classList.add("show");
            const rect = this.stageEl.getBoundingClientRect();
            const relX = clientX - rect.left;
            const relY = clientY - rect.top;
            const tipW = this.tooltipEl.offsetWidth || 170;
            const tipH = this.tooltipEl.offsetHeight || 70;
            let left = relX + 14;
            let top = relY + 14;
            if (left + tipW > this.viewportW - 8) left = Math.max(8, relX - tipW - 14);
            if (top + tipH > this.viewportH - 8) top = Math.max(8, relY - tipH - 14);
            this.tooltipEl.style.left = left + "px";
            this.tooltipEl.style.top = top + "px";
        }

        _hideTooltip() {
            if (this.tooltipEl) this.tooltipEl.classList.remove("show");
        }

        _bindEvents() {
            this.canvas.addEventListener("wheel", (event) => {
                if (!this.result || !this.L) return;
                event.preventDefault();
                const rect = this.canvas.getBoundingClientRect();
                const sx = event.clientX - rect.left;
                const sy = event.clientY - rect.top;
                const { x, y, size } = this.plotRect;
                const u = Math.max(0, Math.min(1, (sx - x) / size));
                const v = Math.max(0, Math.min(1, (sy - y) / size));

                const oldSpan = this.L / this.zoom;
                const anchorX = this.panX + u * oldSpan;
                const anchorY = this.panY + v * oldSpan;

                const factor = event.deltaY < 0 ? 1.25 : 0.8;
                this.zoom = Math.max(1, Math.min(24, this.zoom * factor));
                const newSpan = this.L / this.zoom;
                this.panX = anchorX - u * newSpan;
                this.panY = anchorY - v * newSpan;
                this._clampPan();
                this.requestRender();
            }, { passive: false });

            this.canvas.addEventListener("pointerdown", (event) => {
                if (event.button !== 0 || !this.result || !this.L) return;
                this.canvas.setPointerCapture(event.pointerId);
                this.dragState = {
                    pointerId: event.pointerId,
                    startX: event.clientX,
                    startY: event.clientY,
                    startPanX: this.panX,
                    startPanY: this.panY,
                    moved: false,
                };
            });

            this.canvas.addEventListener("pointermove", (event) => {
                if (!this.result || !this.L) return;
                const rect = this.canvas.getBoundingClientRect();
                const sx = event.clientX - rect.left;
                const sy = event.clientY - rect.top;

                if (this.dragState) {
                    const dx = event.clientX - this.dragState.startX;
                    const dy = event.clientY - this.dragState.startY;
                    if (Math.hypot(dx, dy) > 4) this.dragState.moved = true;
                    if (this.dragState.moved && this.zoom > 1.001) {
                        const visSpan = this.L / this.zoom;
                        const scale = visSpan / Math.max(1, this.plotRect.size);
                        this.panX = this.dragState.startPanX - dx * scale;
                        this.panY = this.dragState.startPanY - dy * scale;
                        this._clampPan();
                        this._hideTooltip();
                        this.requestRender();
                    }
                    return;
                }

                const cell = this._screenToCell(sx, sy);
                const changed = (cell ? cell.row : -1) !== (this.hoverCell ? this.hoverCell.row : -1)
                    || (cell ? cell.col : -1) !== (this.hoverCell ? this.hoverCell.col : -1);
                this.hoverCell = cell;
                if (cell) {
                    this._showTooltip(cell, event.clientX, event.clientY);
                } else {
                    this._hideTooltip();
                }
                if (changed) this.requestRender();
            });

            const finishPointer = (event) => {
                if (!this.dragState) return;
                const drag = this.dragState;
                this.dragState = null;
                try {
                    if (this.canvas.hasPointerCapture(drag.pointerId)) {
                        this.canvas.releasePointerCapture(drag.pointerId);
                    }
                } catch (err) {}

                if (!drag.moved) {
                    const rect = this.canvas.getBoundingClientRect();
                    const cell = this._screenToCell(event.clientX - rect.left, event.clientY - rect.top);
                    if (cell && cell.row !== cell.col) {
                        const a = Math.min(cell.row, cell.col);
                        const b = Math.max(cell.row, cell.col);
                        const cols = this.result.col_indices || [];
                        const colI = cols[a] !== undefined ? cols[a] : a;
                        const colJ = cols[b] !== undefined ? cols[b] : b;
                        this.setSelectedPair(colI, colJ);
                        this.onSelectPair(colI, colJ, a, b);
                    }
                }
            };

            this.canvas.addEventListener("pointerup", finishPointer);
            this.canvas.addEventListener("pointercancel", () => { this.dragState = null; });
            this.canvas.addEventListener("pointerleave", () => {
                if (!this.dragState) {
                    this.hoverCell = null;
                    this._hideTooltip();
                    this.requestRender();
                }
            });

            new ResizeObserver(() => this.resize()).observe(this.stageEl);
        }

        // ---- Publication-Grade Exports (Always Light Paper Palette) ----

        _figureTitle() {
            if (!this.result) return t("Direct Coupling Map");
            const method = (this.result.method || "mfdca").toUpperCase() === "MI" ? "MI (APC)" : "mfDCA (APC)";
            const mode = this._effectiveMode();
            const modeLabel = mode === "split" ? t("Split A/B")
                : mode === "diff" ? t("Diff A−B")
                : mode === "b" ? t("Subset B")
                : t("Subset A");
            return `${method} · ${modeLabel}`;
        }

        _figureSubtitle() {
            if (!this.result || !this.result.subset_a) return "";
            const sa = this.result.subset_a;
            const meffL = Number(sa.meff_over_l || 0).toFixed(2);
            let sub = `L = ${this.L}, M_eff/L = ${meffL}, min |i\u2212j| = ${this.minSep}`;
            if (this.result.has_compare && this.result.subset_b) {
                const sb = this.result.subset_b;
                sub += ` | B: M_eff/L = ${Number(sb.meff_over_l || 0).toFixed(2)}`;
            }
            return sub;
        }

        exportPNG() {
            if (!this.result || !this.L || !this.matrixA) return false;
            const W = 1040;
            const H = 960;
            const out = document.createElement("canvas");
            out.width = W;
            out.height = H;
            const ctx = out.getContext("2d");

            const lightPal = {
                dark: false,
                bgCanvas: "#ffffff",
                bgCard: "#ffffff",
                border: "#d4d4d8",
                textPrimary: "#09090b",
                textSecondary: "#3f3f46",
                textSubtle: "#52525b",
                accent: "#5b5bd6",
                fontSans: "'Noto Sans', 'Segoe UI', sans-serif",
                fontMono: "'Noto Sans Mono', Consolas, monospace",
            };

            ctx.fillStyle = "#ffffff";
            ctx.fillRect(0, 0, W, H);

            // Title & metadata
            ctx.fillStyle = lightPal.textPrimary;
            ctx.font = `600 20px ${lightPal.fontSans}`;
            ctx.textAlign = "left";
            ctx.textBaseline = "top";
            ctx.fillText(this._figureTitle(), 86, 26);

            ctx.fillStyle = lightPal.textSubtle;
            ctx.font = `400 13px ${lightPal.fontMono}`;
            ctx.fillText(this._figureSubtitle(), 86, 54);

            // Bake light-mode matrix
            const tmp = document.createElement("canvas");
            this._bakeMatrixCanvas(tmp, false);

            const plotX = 86;
            const plotY = 86;
            const plotSize = 780;
            const mode = this._effectiveMode();

            ctx.imageSmoothingEnabled = false;
            ctx.drawImage(tmp, 0, 0, this.L, this.L, plotX, plotY, plotSize, plotSize);

            // Diagonal line
            ctx.strokeStyle = "rgba(9,9,11,0.25)";
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(plotX, plotY);
            ctx.lineTo(plotX + plotSize, plotY + plotSize);
            ctx.stroke();

            // Plot border
            ctx.strokeStyle = "#52525b";
            ctx.lineWidth = 1.25;
            ctx.strokeRect(plotX + 0.5, plotY + 0.5, plotSize - 1, plotSize - 1);

            // Ticks
            const labels = this.result.col_labels || [];
            const step = niceTickStep(this.L, 10);
            ctx.fillStyle = lightPal.textSecondary;
            ctx.strokeStyle = "#52525b";
            ctx.font = `400 12px ${lightPal.fontMono}`;
            for (let i = 0; i < this.L; i += step) {
                const pos = ((i + 0.5) / this.L) * plotSize;
                const lbl = labels[i] !== undefined ? String(labels[i]) : String(i + 1);
                ctx.beginPath();
                ctx.moveTo(plotX + pos, plotY + plotSize);
                ctx.lineTo(plotX + pos, plotY + plotSize + 6);
                ctx.moveTo(plotX - 6, plotY + pos);
                ctx.lineTo(plotX, plotY + pos);
                ctx.stroke();
                ctx.textAlign = "center";
                ctx.textBaseline = "top";
                ctx.fillText(lbl, plotX + pos, plotY + plotSize + 10);
                ctx.textAlign = "right";
                ctx.textBaseline = "middle";
                ctx.fillText(lbl, plotX - 10, plotY + pos);
            }

            ctx.font = `600 14px ${lightPal.fontSans}`;
            ctx.fillStyle = lightPal.textPrimary;
            ctx.textAlign = "center";
            ctx.textBaseline = "bottom";
            ctx.fillText(t("Residue Position"), plotX + plotSize * 0.5, H - 22);

            // Colorbar
            const cbX = plotX + plotSize + 28;
            const cbW = 20;
            const stops = mode === "diff" ? STOPS_DIFF_LIGHT : STOPS_SEQ_LIGHT;
            const grad = ctx.createLinearGradient(0, plotY + plotSize, 0, plotY);
            for (const s of stops) grad.addColorStop(s[0], `rgb(${s[1]},${s[2]},${s[3]})`);
            ctx.fillStyle = grad;
            ctx.fillRect(cbX, plotY, cbW, plotSize);
            ctx.strokeStyle = "#52525b";
            ctx.strokeRect(cbX + 0.5, plotY + 0.5, cbW - 1, plotSize - 1);

            const vmax = this._scaleMax();
            ctx.fillStyle = lightPal.textSecondary;
            ctx.font = `400 12px ${lightPal.fontMono}`;
            ctx.textAlign = "left";
            ctx.textBaseline = "top";
            ctx.fillText((mode === "diff" ? "+" : "") + fmtTick(vmax, vmax), cbX + cbW + 8, plotY);
            ctx.textBaseline = "middle";
            ctx.fillText(mode === "diff" ? fmtTick(0, vmax) : fmtTick(vmax * 0.5, vmax), cbX + cbW + 8, plotY + plotSize * 0.5);
            ctx.textBaseline = "bottom";
            ctx.fillText(mode === "diff" ? "-" + fmtTick(vmax, vmax) : fmtTick(0, vmax), cbX + cbW + 8, plotY + plotSize);

            if (mode === "split") {
                ctx.fillStyle = "rgba(255,255,255,0.9)";
                ctx.fillRect(plotX + plotSize - 92, plotY + 12, 80, 24);
                ctx.fillRect(plotX + 12, plotY + plotSize - 36, 80, 24);
                ctx.fillStyle = "#09090b";
                ctx.font = `600 12px ${lightPal.fontSans}`;
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(t("Subset A"), plotX + plotSize - 52, plotY + 24);
                ctx.fillText(t("Subset B"), plotX + 52, plotY + plotSize - 24);
            }

            out.toBlob((blob) => {
                if (!blob) return;
                const url = URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url;
                a.download = "dca-coupling-map.png";
                document.body.appendChild(a);
                a.click();
                a.remove();
                setTimeout(() => URL.revokeObjectURL(url), 1000);
            }, "image/png");
            return true;
        }

        exportSVG() {
            if (!this.result || !this.L || !this.matrixA) return false;
            const tmp = document.createElement("canvas");
            this._bakeMatrixCanvas(tmp, false);
            const matrixDataUrl = tmp.toDataURL("image/png");

            const W = 920;
            const H = 840;
            const plotX = 76;
            const plotY = 78;
            const plotSize = 680;
            const cbX = plotX + plotSize + 26;
            const cbW = 18;
            const mode = this._effectiveMode();
            const vmax = this._scaleMax();
            const stops = cssStopList(mode === "diff" ? STOPS_DIFF_LIGHT : STOPS_SEQ_LIGHT);
            const labels = this.result.col_labels || [];
            const step = niceTickStep(this.L, 10);

            const parts = [];
            parts.push(`<?xml version="1.0" encoding="UTF-8"?>`);
            parts.push(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`);
            parts.push(`<defs><linearGradient id="dcaGrad" x1="0" y1="1" x2="0" y2="0">`);
            for (const s of stops) {
                parts.push(`<stop offset="${s.offset}" stop-color="${s.color}"/>`);
            }
            parts.push(`</linearGradient></defs>`);
            parts.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);
            parts.push(`<text x="${plotX}" y="36" font-family="Noto Sans, Segoe UI, sans-serif" font-size="18" font-weight="600" fill="#09090b">${escXml(this._figureTitle())}</text>`);
            parts.push(`<text x="${plotX}" y="58" font-family="Noto Sans Mono, monospace" font-size="12" fill="#52525b">${escXml(this._figureSubtitle())}</text>`);
            parts.push(`<image x="${plotX}" y="${plotY}" width="${plotSize}" height="${plotSize}" href="${matrixDataUrl}" preserveAspectRatio="none" style="image-rendering:pixelated"/>`);
            parts.push(`<line x1="${plotX}" y1="${plotY}" x2="${plotX + plotSize}" y2="${plotY + plotSize}" stroke="#09090b" stroke-opacity="0.25" stroke-width="1.2"/>`);
            parts.push(`<rect x="${plotX}" y="${plotY}" width="${plotSize}" height="${plotSize}" fill="none" stroke="#52525b" stroke-width="1.2"/>`);

            for (let i = 0; i < this.L; i += step) {
                const pos = (((i + 0.5) / this.L) * plotSize).toFixed(1);
                const lbl = escXml(labels[i] !== undefined ? String(labels[i]) : String(i + 1));
                const px = (plotX + Number(pos)).toFixed(1);
                const py = (plotY + Number(pos)).toFixed(1);
                parts.push(`<line x1="${px}" y1="${plotY + plotSize}" x2="${px}" y2="${plotY + plotSize + 5}" stroke="#52525b"/>`);
                parts.push(`<text x="${px}" y="${plotY + plotSize + 19}" text-anchor="middle" font-family="Noto Sans Mono, monospace" font-size="11" fill="#3f3f46">${lbl}</text>`);
                parts.push(`<line x1="${plotX - 5}" y1="${py}" x2="${plotX}" y2="${py}" stroke="#52525b"/>`);
                parts.push(`<text x="${plotX - 9}" y="${(Number(py) + 4).toFixed(1)}" text-anchor="end" font-family="Noto Sans Mono, monospace" font-size="11" fill="#3f3f46">${lbl}</text>`);
            }

            parts.push(`<text x="${plotX + plotSize * 0.5}" y="${H - 18}" text-anchor="middle" font-family="Noto Sans, Segoe UI, sans-serif" font-size="13" font-weight="600" fill="#09090b">${escXml(t("Residue Position"))}</text>`);
            parts.push(`<rect x="${cbX}" y="${plotY}" width="${cbW}" height="${plotSize}" fill="url(#dcaGrad)" stroke="#52525b" stroke-width="1"/>`);
            parts.push(`<text x="${cbX + cbW + 8}" y="${plotY + 11}" font-family="Noto Sans Mono, monospace" font-size="11" fill="#3f3f46">${escXml((mode === "diff" ? "+" : "") + fmtTick(vmax, vmax))}</text>`);
            parts.push(`<text x="${cbX + cbW + 8}" y="${plotY + plotSize * 0.5 + 4}" font-family="Noto Sans Mono, monospace" font-size="11" fill="#3f3f46">${escXml(mode === "diff" ? fmtTick(0, vmax) : fmtTick(vmax * 0.5, vmax))}</text>`);
            parts.push(`<text x="${cbX + cbW + 8}" y="${plotY + plotSize}" font-family="Noto Sans Mono, monospace" font-size="11" fill="#3f3f46">${escXml(mode === "diff" ? "-" + fmtTick(vmax, vmax) : fmtTick(0, vmax))}</text>`);

            if (mode === "split") {
                parts.push(`<rect x="${plotX + plotSize - 84}" y="${plotY + 10}" width="74" height="22" rx="11" fill="#ffffff" fill-opacity="0.9" stroke="#d4d4d8"/>`);
                parts.push(`<text x="${plotX + plotSize - 47}" y="${plotY + 25}" text-anchor="middle" font-family="Noto Sans, sans-serif" font-size="11" font-weight="600" fill="#09090b">${escXml(t("Subset A"))}</text>`);
                parts.push(`<rect x="${plotX + 10}" y="${plotY + plotSize - 32}" width="74" height="22" rx="11" fill="#ffffff" fill-opacity="0.9" stroke="#d4d4d8"/>`);
                parts.push(`<text x="${plotX + 47}" y="${plotY + plotSize - 17}" text-anchor="middle" font-family="Noto Sans, sans-serif" font-size="11" font-weight="600" fill="#09090b">${escXml(t("Subset B"))}</text>`);
            }

            if (this.selectedPair && this.selectedPair.idx_i >= 0 && this.selectedPair.idx_j >= 0) {
                const a = Math.min(this.selectedPair.idx_i, this.selectedPair.idx_j);
                const b = Math.max(this.selectedPair.idx_i, this.selectedPair.idx_j);
                const cx = (plotX + ((b + 0.5) / this.L) * plotSize).toFixed(1);
                const cy = (plotY + ((a + 0.5) / this.L) * plotSize).toFixed(1);
                parts.push(`<circle cx="${cx}" cy="${cy}" r="6" fill="none" stroke="#5b5bd6" stroke-width="2"/>`);
            }

            parts.push(`</svg>`);
            const blob = new Blob([parts.join("\n")], { type: "image/svg+xml;charset=utf-8" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = "dca-coupling-map.svg";
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
            return true;
        }
    }

    DS.HeatmapView = HeatmapView;
})(window.DcaStudio);
