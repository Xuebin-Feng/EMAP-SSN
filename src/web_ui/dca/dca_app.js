/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Main controller for EMAP-SSN's MSA & DCA Studio: coordinates alignment state,
 * subset expressions, background DCA/MI computation jobs, SSE live updates from
 * the Viewer, virtualized MSA viewer, interactive coupling heatmap, ranked pairs
 * table, Pair Co-Variation Inspector, exports, split panes, and Studio Theme sync.
 */
window.DcaStudio = window.DcaStudio || {};

(function (DS) {
    "use strict";

    const $ = (id) => document.getElementById(id);

    const CUSTOM_VALUE = "__custom__";
    const NONE_VALUE = "__none__";
    const FALLBACK_STATE_COLORS = [
        "#5b5bd6", "#e11d48", "#0d9488", "#d97706", "#7c3aed",
        "#2563eb", "#16a34a", "#db2777", "#ea580c", "#0284c7",
    ];

    const appState = {
        serverState: null,
        lastMsaIndex: null,
        subsets: [],
        selectedNodes: new Set(),
        highlightedNode: null,

        msaSort: "cluster",
        msaSearch: "",
        msaSelectedOnly: false,
        msaCollapsed: false,
        focusPair: null,       // [col_i, col_j] actual 0-based MSA column indices
        focusPairLabels: null, // [label_i, label_j]
        msaIndexReqId: 0,

        method: "mfdca",
        displayMode: "split",
        minSep: 6,
        activeJobId: null,
        finishedJobIds: new Set(),

        currentResult: null,
        currentResultId: null,
        selectedPair: null, // { col_i, col_j, label_i, label_j }
        pairReqId: 0,
        pairsSort: "score_a",
        pairsFilter: "",

        eventSource: null,
        reconnecting: false,
        toastTimer: null,
        searchTimer: null,
        minSepTimer: null,
    };

    let msaViewer = null;
    let heatmap = null;
    let drawnTheme = null;

    // ---- Utilities -----------------------------------------------------------

    function setIcon(svg, name) {
        if (!svg) return;
        const use = svg.querySelector("use");
        if (use) use.setAttribute("href", "#i-" + name);
    }

    function icon(name) {
        const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.setAttribute("class", "icon");
        svg.setAttribute("aria-hidden", "true");
        const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
        use.setAttribute("href", "#i-" + name);
        svg.appendChild(use);
        return svg;
    }

    function announce(text) {
        const el = $("announcer");
        if (el) el.textContent = text || "";
    }

    function showToast(text, kind) {
        const toast = $("toast");
        const iconEl = $("toast-icon");
        const labelEl = $("toast-text");
        if (!toast || !labelEl) return;
        labelEl.textContent = text;
        toast.classList.toggle("error", kind === "error");
        setIcon(iconEl, kind === "error" ? "triangle-alert" : kind === "ok" ? "check" : "info");
        toast.classList.add("show");
        announce(text);
        clearTimeout(appState.toastTimer);
        appState.toastTimer = setTimeout(() => {
            toast.classList.remove("show");
        }, kind === "error" ? 5000 : 3200);
    }

    function fmtNum(val, digits = 3) {
        if (val === null || val === undefined || !Number.isFinite(Number(val))) return "\u2014";
        const n = Number(val);
        return Math.abs(n) >= 100 ? n.toFixed(1) : n.toFixed(digits);
    }

    function normalizePct(pct, count, total) {
        const p = Number(pct);
        if (!Number.isFinite(p)) {
            return total > 0 ? (Number(count || 0) / total) * 100 : 0;
        }
        if (total > 0 && count > 0) {
            const expected = (count / total) * 100;
            if (Math.abs(p * 100 - expected) < Math.abs(p - expected)) {
                return p * 100;
            }
        }
        return p;
    }

    function formatTopStates(ts) {
        if (!ts) return "\u2014";
        if (typeof ts === "string") return ts;
        if (Array.isArray(ts)) {
            return ts.map((item) => {
                if (typeof item === "string") return item;
                if (item && typeof item === "object") {
                    const pair = item.pair || ((item.aa_i || "?") + "-" + (item.aa_j || "?"));
                    if (item.pct_a !== undefined) return `${pair} (${Number(item.pct_a).toFixed(0)}%)`;
                    if (item.pct !== undefined) return `${pair} (${Number(item.pct).toFixed(0)}%)`;
                    return pair;
                }
                return "";
            }).filter(Boolean).join(", ");
        }
        return String(ts);
    }

    function clampNum(val, min, max, fallback) {
        const n = Number(val);
        if (!Number.isFinite(n)) return fallback;
        return Math.max(min, Math.min(max, n));
    }

    async function postAction(payload) {
        try {
            const res = await fetch("/api/action", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            if (!res.ok) {
                throw new Error(String(res.status));
            }
            return true;
        } catch (err) {
            showToast(t("Could not send action to the Viewer."), "error");
            return false;
        }
    }

    // ---- Theme Management ----------------------------------------------------

    function syncThemeUI() {
        const dark = document.documentElement.getAttribute("data-theme") === "dark";
        if (dark === drawnTheme) return;
        drawnTheme = dark;
        const label = $("theme-toggle-label");
        const iconEl = $("theme-toggle-icon");
        if (label) label.textContent = dark ? t("Light Mode") : t("Dark Mode");
        if (iconEl) setIcon(iconEl, dark ? "sun" : "moon");
        if (msaViewer) msaViewer.refreshTheme();
        if (heatmap) heatmap.refreshTheme();
    }

    function toggleTheme() {
        const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", next);
        try { localStorage.setItem("ssn_theme", next); } catch (err) {}
    }

    // ---- Subsets -------------------------------------------------------------

    function getSubsetExpr(which) {
        const sel = $(which === "b" ? "subset-b-select" : "subset-a-select");
        const input = $(which === "b" ? "subset-b-expr" : "subset-a-expr");
        if (!sel) return which === "b" ? null : "";
        if (sel.value === CUSTOM_VALUE) {
            const custom = input ? input.value.trim() : "";
            return which === "b" ? (custom || null) : custom;
        }
        if (which === "b") {
            return sel.value === NONE_VALUE || !sel.value ? null : sel.value;
        }
        return sel.value;
    }

    function populateSubsetSelects(subsets) {
        appState.subsets = Array.isArray(subsets) ? subsets : [];
        const selA = $("subset-a-select");
        const selB = $("subset-b-select");
        const hadOptionsA = selA.options.length > 0;
        const prevA = selA.value;
        const prevB = selB.value;

        selA.replaceChildren();
        selB.replaceChildren();

        const noneOpt = document.createElement("option");
        noneOpt.value = NONE_VALUE;
        noneOpt.textContent = t("None");
        selB.appendChild(noneOpt);

        const list = appState.subsets.length
            ? appState.subsets
            : [{ id: "all", label: t("Visible aligned"), expr: "", count: null }];

        for (const sub of list) {
            const expr = sub.expr !== undefined && sub.expr !== null ? String(sub.expr) : "";
            const countStr = sub.count !== undefined && sub.count !== null ? ` (${Number(sub.count).toLocaleString()})` : "";
            const text = (sub.label || expr || t("Visible aligned")) + countStr;

            const optA = document.createElement("option");
            optA.value = expr;
            optA.textContent = text;
            selA.appendChild(optA);

            const optB = document.createElement("option");
            optB.value = expr === "" ? '"*"' : expr;
            optB.textContent = text;
            selB.appendChild(optB);
        }

        const customA = document.createElement("option");
        customA.value = CUSTOM_VALUE;
        customA.textContent = t("Custom expression...");
        selA.appendChild(customA);

        const customB = document.createElement("option");
        customB.value = CUSTOM_VALUE;
        customB.textContent = t("Custom expression...");
        selB.appendChild(customB);

        const hasVal = (select, val) => Array.from(select.options).some((o) => o.value === val);
        if (hadOptionsA && hasVal(selA, prevA)) selA.value = prevA;
        if (prevB && hasVal(selB, prevB)) selB.value = prevB;
        else selB.value = NONE_VALUE;

        $("subset-a-expr").hidden = selA.value !== CUSTOM_VALUE;
        $("subset-b-expr").hidden = selB.value !== CUSTOM_VALUE;
    }

    // ---- Empty / Alignment State ---------------------------------------------

    function showEmptyOverlay(title, body, warnIcon) {
        $("workspace").hidden = true;
        $("empty-overlay").hidden = false;
        $("empty-title").textContent = title;
        $("empty-body").textContent = body;
        setIcon($("empty-icon").querySelector("svg"), warnIcon ? "triangle-alert" : "layout-grid");
        setMsaInfoOpen(false);
        $("msa-info-btn").disabled = true;
        $("subset-a-select").disabled = true;
        $("subset-b-select").disabled = true;
        $("compute-btn").disabled = true;
    }

    function showWorkspace() {
        $("empty-overlay").hidden = true;
        $("workspace").hidden = false;
        $("msa-info-btn").disabled = false;
        $("subset-a-select").disabled = false;
        $("subset-b-select").disabled = false;
        $("compute-btn").disabled = Boolean(appState.activeJobId);
        if (msaViewer) msaViewer.resize();
        if (heatmap) heatmap.resize();
    }

    function arrayMean(arr) {
        if (!Array.isArray(arr) || !arr.length) return null;
        let sum = 0;
        let count = 0;
        for (const v of arr) {
            const n = Number(v);
            if (Number.isFinite(n)) {
                sum += n;
                count++;
            }
        }
        return count > 0 ? sum / count : null;
    }

    function describeSubset(which) {
        const sel = $(which === "b" ? "subset-b-select" : "subset-a-select");
        const input = $(which === "b" ? "subset-b-expr" : "subset-a-expr");
        if (!sel) return null;
        if (which === "b" && (sel.value === NONE_VALUE || !sel.value)) return null;
        if (sel.value === CUSTOM_VALUE) {
            const raw = input ? input.value.trim() : "";
            return raw ? { label: raw, count: null } : null;
        }
        const matchVal = which === "b" && sel.value === '"*"' ? "" : sel.value;
        const sub = appState.subsets.find((item) => String(item.expr ?? "") === matchVal);
        if (sub) {
            return {
                label: sub.label || matchVal || t("Visible aligned"),
                count: sub.count !== undefined && sub.count !== null ? Number(sub.count) : null,
            };
        }
        const opt = sel.options[sel.selectedIndex];
        return opt ? { label: opt.textContent, count: null } : null;
    }

    function copyTextToClipboard(text) {
        if (!text) return;
        const onOk = () => showToast(t("Copied alignment path."), "ok");
        const onFail = () => showToast(t("Could not copy path."), "error");
        if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
            navigator.clipboard.writeText(text).then(onOk, onFail);
            return;
        }
        try {
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            const ok = document.execCommand("copy");
            ta.remove();
            if (ok) onOk();
            else onFail();
        } catch (err) {
            onFail();
        }
    }

    function renderMsaInfoCard() {
        const body = $("msa-info-body");
        if (!body) return;
        body.replaceChildren();
        const st = appState.serverState;
        if (!st || !st.has_alignment) return;

        const addDl = (rows) => {
            const dl = document.createElement("dl");
            dl.className = "details-dl";
            for (const [label, value] of rows) {
                if (value === null || value === undefined || value === "") continue;
                const dt = document.createElement("dt");
                dt.textContent = label;
                const dd = document.createElement("dd");
                if (value instanceof Node) dd.appendChild(value);
                else dd.textContent = String(value);
                dl.append(dt, dd);
            }
            body.appendChild(dl);
        };

        let fileVal;
        if (st.msa_file) {
            const fullPath = String(st.msa_file);
            const baseName = fullPath.split(/[\\/]/).pop() || fullPath;
            const wrap = document.createElement("span");
            wrap.className = "details-file-row";
            const nameEl = document.createElement("span");
            nameEl.className = "details-file-name";
            nameEl.textContent = baseName;
            nameEl.title = fullPath;
            const copyBtn = document.createElement("button");
            copyBtn.type = "button";
            copyBtn.className = "btn btn-ghost btn-icon details-copy-btn";
            copyBtn.title = t("Copy full path");
            copyBtn.setAttribute("aria-label", t("Copy full path"));
            copyBtn.appendChild(icon("copy"));
            copyBtn.addEventListener("click", () => copyTextToClipboard(fullPath));
            wrap.append(nameEl, copyBtn);
            fileVal = wrap;
        } else {
            fileVal = t("In-memory alignment");
        }

        const nAligned = Number(st.n_aligned || 0).toLocaleString();
        const nNodes = Number(st.n_nodes || 0).toLocaleString();
        const nVisible = Number(st.n_visible_aligned || 0).toLocaleString();
        const seqSummary = t("{aligned} aligned of {total} nodes ({visible} visible)", {
            aligned: nAligned,
            total: nNodes,
            visible: nVisible,
        });

        const nCols = Number(st.n_cols || 0).toLocaleString();
        const colSummary = t("{count} columns", { count: nCols });

        const offsetVal = Number(st.offset || 0);
        const offsetText = (offsetVal > 0 ? "+" : "") + String(offsetVal);
        let numbering;
        if (st.has_reference && st.reference_name) {
            numbering = offsetVal !== 0
                ? t("Reference {name} (offset {offset})", { name: st.reference_name, offset: offsetText })
                : t("Reference {name}", { name: st.reference_name });
        } else {
            numbering = offsetVal !== 0
                ? t("Occupancy (offset {offset})", { offset: offsetText })
                : t("Occupancy (1-based)");
        }

        addDl([
            [t("Alignment file"), fileVal],
            [t("Sequences"), seqSummary],
            [t("Columns"), colSummary],
            [t("Numbering"), numbering],
        ]);

        const sectionTitle = document.createElement("div");
        sectionTitle.className = "details-group-title";
        sectionTitle.textContent = t("Active view");
        body.appendChild(sectionTitle);

        const idx = appState.lastMsaIndex;
        const subA = describeSubset("a");
        const labelA = subA ? subA.label : t("Visible aligned");
        let subsetAText = labelA;
        if (idx && idx.total_rows !== undefined && idx.total_rows !== null) {
            const rowsStr = Number(idx.total_rows).toLocaleString();
            subsetAText = (appState.msaSearch || appState.msaSelectedOnly)
                ? t("{label} ({rows} filtered rows)", { label: labelA, rows: rowsStr })
                : t("{label} ({rows} rows)", { label: labelA, rows: rowsStr });
        } else if (subA && subA.count !== null) {
            subsetAText = t("{label} ({rows} rows)", { label: labelA, rows: subA.count.toLocaleString() });
        }

        const meanOcc = idx
            ? (Number.isFinite(Number(idx.mean_occupancy)) ? Number(idx.mean_occupancy) : arrayMean(idx.col_occupancy))
            : null;
        const meanCons = idx
            ? (Number.isFinite(Number(idx.mean_conservation)) ? Number(idx.mean_conservation) : arrayMean(idx.col_conservation))
            : null;

        const viewRows = [
            [t("Active subset A"), subsetAText],
            [t("Mean occupancy"), meanOcc !== null ? (meanOcc * 100).toFixed(1) + "%" : "\u2014"],
            [t("Mean conservation"), meanCons !== null ? (meanCons * 100).toFixed(1) + "%" : "\u2014"],
        ];

        const subB = describeSubset("b");
        if (subB) {
            const subsetBText = subB.count !== null
                ? t("{label} ({rows} rows)", { label: subB.label, rows: subB.count.toLocaleString() })
                : subB.label;
            viewRows.push([t("Compare subset B"), subsetBText]);
        }

        addDl(viewRows);
    }

    function setMsaInfoOpen(open, restoreFocus = false, focusCard = false) {
        const card = $("msa-info-card");
        const btn = $("msa-info-btn");
        if (!card || !btn) return;
        const wasOpen = card.classList.contains("open");
        if (open) {
            setParamsPopoverOpen(false);
            renderMsaInfoCard();
        }
        card.classList.toggle("open", open);
        btn.setAttribute("aria-expanded", String(open));
        if (open && focusCard) {
            card.focus({ preventScroll: true });
        } else if (!open && wasOpen && restoreFocus) {
            btn.focus({ preventScroll: true });
        }
    }

    async function loadServerState(reloadResultIfChanged = true) {
        try {
            const res = await fetch("/api/dca/state", { cache: "no-store" });
            if (!res.ok) throw new Error(res.status + " " + res.statusText);
            const data = await res.json();
            appState.serverState = data;

            if (!data.has_alignment) {
                setJobRunning(null);
                showEmptyOverlay(
                    t("No alignment is loaded"),
                    t("Load a Multiple Sequence Alignment in the EMAP-SSN Viewer to explore sequences and compute direct coupling analysis here."),
                    false
                );
                return;
            }

            showWorkspace();
            populateSubsetSelects(data.subsets);
            renderMsaInfoCard();

            appState.selectedNodes = new Set(Array.isArray(data.selected_nodes) ? data.selected_nodes : []);
            appState.highlightedNode = data.highlighted_node !== undefined ? data.highlighted_node : null;
            if (msaViewer) {
                msaViewer.updateSelection(appState.selectedNodes, appState.highlightedNode);
            }

            if (data.active_job && (data.active_job.job_id !== undefined && data.active_job.job_id !== null || data.active_job.stage)) {
                const hasPct = data.active_job.pct !== undefined && data.active_job.pct !== null;
                const jobPct = hasPct
                    ? data.active_job.pct
                    : (data.active_job.fraction !== undefined && data.active_job.fraction !== null
                        ? data.active_job.fraction
                        : data.active_job.progress);
                const activeId = data.active_job.job_id !== undefined && data.active_job.job_id !== null
                    ? data.active_job.job_id
                    : "active";
                setJobRunning(
                    activeId,
                    jobPct,
                    data.active_job.message || data.active_job.stage,
                    hasPct
                );
            } else {
                setJobRunning(null);
            }

            await loadMsaIndex();

            if (reloadResultIfChanged && data.last_result_id && data.last_result_id !== appState.currentResultId) {
                await loadDcaResult(data.last_result_id);
            }
        } catch (err) {
            showEmptyOverlay(
                t("Could not reach the Viewer"),
                t("Make sure EMAP-SSN Viewer is running and press Check again."),
                true
            );
        }
    }

    // ---- MSA Indexing --------------------------------------------------------

    async function loadMsaIndex() {
        if (!appState.serverState || !appState.serverState.has_alignment) return;
        const reqId = ++appState.msaIndexReqId;
        const body = {
            subset_expr: getSubsetExpr("a"),
            sort_mode: appState.msaSort,
            focus_pair: appState.focusPair,
            search: appState.msaSearch,
            selected_only: appState.msaSelectedOnly,
        };
        try {
            const res = await fetch("/api/dca/msa/index", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });
            if (!res.ok) throw new Error(String(res.status));
            const idx = await res.json();
            if (reqId !== appState.msaIndexReqId) return;
            appState.lastMsaIndex = idx;
            msaViewer.setIndex(idx);
            renderMsaInfoCard();
            const chip = $("msa-rows-chip");
            if (chip) {
                const rows = Number(idx.total_rows || 0).toLocaleString();
                const cols = Number(idx.n_cols || 0).toLocaleString();
                chip.textContent = t("{rows} × {cols}", { rows, cols });
                chip.title = t("{rows} sequences by {cols} columns", { rows, cols });
            }
        } catch (err) {
            if (reqId === appState.msaIndexReqId) {
                showToast(t("Failed to load alignment index."), "error");
            }
        }
    }

    // ---- DCA Job Lifecycle ---------------------------------------------------

    function setJobRunning(jobId, progress, stageText, isPercent = true) {
        const hasId = jobId !== null && jobId !== undefined && jobId !== "";
        appState.activeJobId = hasId ? jobId : null;
        const running = hasId;
        $("compute-btn").hidden = running;
        $("compute-btn").disabled = running || !(appState.serverState && appState.serverState.has_alignment);
        $("cancel-btn").hidden = !running;
        $("job-progress-pill").hidden = !running;
        $("heatmap-compute-shortcut").disabled = running;

        if (running) {
            updateJobProgress(progress, stageText, isPercent);
        }
    }

    function updateJobProgress(progress, stageText, isPercent = true) {
        let pct = 8;
        if (typeof progress === "number" && Number.isFinite(progress)) {
            if (isPercent) {
                pct = Math.round(progress);
            } else {
                pct = progress > 0 && progress <= 1 ? Math.round(progress * 100) : Math.round(progress);
            }
            pct = Math.max(0, Math.min(100, pct));
        }
        $("job-progress-fill").style.width = Math.max(4, pct) + "%";
        $("job-progressbar").setAttribute("aria-valuenow", String(pct));
        $("job-progress-text").textContent = stageText ? `${stageText} (${pct}%)` : `${pct}%`;
    }

    async function startCompute() {
        if (!appState.serverState || !appState.serverState.has_alignment || appState.activeJobId) return;
        const subsetA = getSubsetExpr("a");
        const subsetB = getSubsetExpr("b");
        const identity = clampNum($("param-identity").value, 0.2, 1.0, 0.8);
        const pseudocount = clampNum($("param-pseudocount").value, 0.01, 0.99, 0.5);
        const minOcc = clampNum($("param-occupancy").value, 0.05, 1.0, 0.5);
        const minSep = Math.round(clampNum($("min-sep-input").value, 1, 500, 6));
        const posRange = ($("param-range").value || "").trim() || null;

        appState.minSep = minSep;
        setJobRunning("pending", 5, t("Starting..."), true);

        try {
            const res = await fetch("/api/dca/compute", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    subset_a_expr: subsetA,
                    subset_b_expr: subsetB,
                    method: appState.method,
                    identity_threshold: identity,
                    pseudocount: pseudocount,
                    min_occupancy: minOcc,
                    min_separation: minSep,
                    position_range: posRange,
                }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                setJobRunning(null);
                showToast(data.error || t("Coupling calculation failed to start."), "error");
                return;
            }
            if (data.result_id) {
                setJobRunning(null);
                await loadDcaResult(data.result_id);
                return;
            }
            if (data.job_id !== undefined && data.job_id !== null) {
                const jobKey = String(data.job_id);
                if (appState.finishedJobIds.has(jobKey)) {
                    setJobRunning(null);
                } else if (appState.activeJobId === "pending") {
                    setJobRunning(data.job_id, 8, t("Queued"), true);
                }
            } else {
                setJobRunning(null);
            }
        } catch (err) {
            setJobRunning(null);
            showToast(t("Could not start coupling calculation."), "error");
        }
    }

    async function cancelCompute() {
        if (!appState.activeJobId) return;
        const jobId = appState.activeJobId;
        try {
            await fetch("/api/dca/cancel", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ job_id: jobId }),
            });
        } catch (err) {
            showToast(t("Could not send cancellation request."), "error");
        }
    }

    // ---- DCA Result, Guardrails & Top Pairs ----------------------------------

    function confidenceClass(level) {
        const key = String(level || "").toLowerCase();
        if (key.includes("strong") || key.includes("good") || key.includes("high")) return "ok";
        if (key.includes("mod") || key.includes("fair")) return "warn";
        return "danger";
    }

    function confidenceLabel(level) {
        const key = String(level || "").toLowerCase();
        if (key.includes("strong")) return t("Strong");
        if (key.includes("good") || key.includes("high")) return t("Good");
        if (key.includes("mod") || key.includes("fair")) return t("Moderate");
        if (key.includes("low") || key.includes("weak") || key.includes("poor")) return t("Low");
        return String(level || t("Unknown"));
    }

    function buildGuardrailGroup(label, info, lKept) {
        const group = document.createElement("div");
        group.className = "guardrail-group";
        if (label) {
            const lb = document.createElement("span");
            lb.className = "guardrail-label";
            lb.textContent = label;
            group.appendChild(lb);
        }
        const addMetric = (k, v) => {
            const m = document.createElement("span");
            m.className = "guardrail-metric";
            const ks = document.createElement("span");
            ks.className = "k";
            ks.textContent = k;
            const vs = document.createElement("span");
            vs.className = "v";
            vs.textContent = v;
            m.appendChild(ks);
            m.appendChild(vs);
            group.appendChild(m);
        };
        addMetric("M_raw", Number(info.m_raw || 0).toLocaleString());
        addMetric("M_eff", Number(info.m_eff || 0).toFixed(1));
        if (lKept !== null) addMetric("L", String(lKept));
        addMetric("M_eff/L", Number(info.meff_over_l || 0).toFixed(2));

        const chip = document.createElement("span");
        chip.className = "chip " + confidenceClass(info.confidence);
        chip.textContent = confidenceLabel(info.confidence);
        chip.title = t("Effective depth ratio M_eff/L gauges statistical power for direct coupling inference");
        group.appendChild(chip);
        return group;
    }

    function renderGuardrails(result) {
        const strip = $("guardrail-strip");
        strip.replaceChildren();
        if (!result || !result.subset_a) {
            strip.hidden = true;
            return;
        }
        strip.hidden = false;
        const hasCompare = Boolean(result.has_compare && result.subset_b);
        strip.appendChild(buildGuardrailGroup(hasCompare ? t("A") : "", result.subset_a, result.l_kept));

        if (hasCompare) {
            const sep = document.createElement("span");
            sep.className = "guardrail-sep";
            strip.appendChild(sep);
            strip.appendChild(buildGuardrailGroup(t("B"), result.subset_b, null));
        }

        if (result.elapsed_sec !== undefined && result.elapsed_sec !== null) {
            const sep2 = document.createElement("span");
            sep2.className = "guardrail-sep";
            strip.appendChild(sep2);
            const meta = document.createElement("span");
            meta.className = "chip";
            const methodStr = String(result.method || "mfdca").toLowerCase() === "mi" ? "MI" : "mfDCA";
            meta.textContent = t("{method} · {seconds} s", { method: methodStr, seconds: Number(result.elapsed_sec).toFixed(2) });
            strip.appendChild(meta);
        }
    }

    function syncCompareControls(hasCompare) {
        $("heatmap-mode-seg").hidden = !hasCompare;
        $("pairs-diff-th").hidden = !hasCompare;
        $("pairs-score-th").textContent = hasCompare ? t("Score A") : t("Score");

        const sortSel = $("pairs-sort");
        const prev = sortSel.value;
        sortSel.replaceChildren();
        const opts = hasCompare
            ? [
                ["score_a", t("Score A")],
                ["score_diff", "Δ (A−B)"],
                ["abs_diff", "|Δ|"],
                ["score_b", t("Score B")],
                ["sep", t("Separation")],
            ]
            : [
                ["score_a", t("Score")],
                ["sep", t("Separation")],
            ];
        for (const [val, txt] of opts) {
            const o = document.createElement("option");
            o.value = val;
            o.textContent = txt;
            sortSel.appendChild(o);
        }
        if (opts.some((o) => o[0] === prev)) {
            sortSel.value = prev;
        } else {
            sortSel.value = "score_a";
            appState.pairsSort = "score_a";
        }
    }

    function syncMethodButtons(method) {
        const m = String(method || "mfdca").toLowerCase() === "mi" ? "mi" : "mfdca";
        appState.method = m;
        $("method-mfdca").setAttribute("aria-pressed", String(m === "mfdca"));
        $("method-mi").setAttribute("aria-pressed", String(m === "mi"));
        const computeSpan = $("compute-btn").querySelector("span");
        if (computeSpan) computeSpan.textContent = m === "mi" ? t("Compute MI") : t("Compute DCA");
    }

    function syncDisplayModeButtons(mode) {
        appState.displayMode = mode;
        for (const id of ["mode-split", "mode-diff", "mode-a", "mode-b"]) {
            const btn = $(id);
            if (btn) btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode));
        }
    }

    async function loadDcaResult(resultId) {
        if (!resultId) return;
        const minSep = Math.round(clampNum($("min-sep-input").value, 1, 500, appState.minSep || 6));
        appState.minSep = minSep;
        const params = new URLSearchParams({
            id: String(resultId),
            min_sep: String(minSep),
            top_k: "200",
        });
        try {
            const res = await fetch("/api/dca/result?" + params.toString(), { cache: "no-store" });
            if (!res.ok) throw new Error(String(res.status));
            const data = await res.json();
            appState.currentResult = data;
            appState.currentResultId = data.result_id || resultId;

            syncMethodButtons(data.method);
            const hasCompare = Boolean(data.has_compare);
            syncCompareControls(hasCompare);
            const nextMode = hasCompare
                ? (appState.displayMode === "split" || appState.displayMode === "diff" || appState.displayMode === "a" || appState.displayMode === "b" ? appState.displayMode : "split")
                : "a";
            syncDisplayModeButtons(nextMode);

            $("heatmap-empty").hidden = true;
            $("heatmap-reset-btn").disabled = false;
            $("export-png-btn").disabled = false;
            $("export-svg-btn").disabled = false;
            $("export-csv-btn").disabled = false;

            renderGuardrails(data);
            heatmap.displayMode = nextMode;
            heatmap.setResult(data, minSep);
            renderPairsTable();

            if (appState.selectedPair) {
                const sp = appState.selectedPair;
                const cols = data.col_indices || [];
                if (cols.includes(sp.col_i) && cols.includes(sp.col_j)) {
                    heatmap.setSelectedPair(sp.col_i, sp.col_j);
                    loadPairDetails(sp.col_i, sp.col_j, sp.label_i, sp.label_j);
                } else {
                    clearSelectedPair(false);
                }
            }
        } catch (err) {
            showToast(t("Could not load coupling result."), "error");
        }
    }

    function filteredAndSortedPairs() {
        if (!appState.currentResult || !Array.isArray(appState.currentResult.top_pairs)) return [];
        const filter = appState.pairsFilter.trim().toLowerCase();
        let list = appState.currentResult.top_pairs.slice();

        if (filter) {
            list = list.filter((p) => {
                const li = String(p.label_i || "");
                const lj = String(p.label_j || "");
                const states = formatTopStates(p.top_states).toLowerCase();
                return li.toLowerCase().includes(filter)
                    || lj.toLowerCase().includes(filter)
                    || `${li}-${lj}`.toLowerCase().includes(filter)
                    || `${li} ${lj}`.toLowerCase().includes(filter)
                    || states.includes(filter);
            });
        }

        const key = appState.pairsSort;
        list.sort((a, b) => {
            if (key === "score_b") return (b.score_b || 0) - (a.score_b || 0);
            if (key === "score_diff") return (b.score_diff || 0) - (a.score_diff || 0);
            if (key === "abs_diff") return Math.abs(b.score_diff || 0) - Math.abs(a.score_diff || 0);
            if (key === "sep") return (b.sep || 0) - (a.sep || 0);
            return (b.score_a || 0) - (a.score_a || 0);
        });
        return list;
    }

    function renderPairsTable() {
        const tbody = $("pairs-tbody");
        const emptyEl = $("pairs-empty");
        const chip = $("pairs-count-chip");
        tbody.replaceChildren();

        if (!appState.currentResult) {
            emptyEl.hidden = false;
            emptyEl.textContent = t("No coupling results yet.");
            chip.hidden = true;
            return;
        }

        const hasCompare = Boolean(appState.currentResult.has_compare);
        const rows = filteredAndSortedPairs();
        chip.hidden = false;
        chip.textContent = String(rows.length);

        if (!rows.length) {
            emptyEl.hidden = false;
            emptyEl.textContent = appState.pairsFilter.trim()
                ? t("No pairs match the current filter.")
                : t("No coupled pairs meet the minimum separation threshold.");
            return;
        }
        emptyEl.hidden = true;

        const frag = document.createDocumentFragment();
        const selI = appState.selectedPair ? appState.selectedPair.col_i : -1;
        const selJ = appState.selectedPair ? appState.selectedPair.col_j : -1;

        rows.forEach((pair, idx) => {
            const tr = document.createElement("tr");
            tr.tabIndex = 0;
            tr.dataset.colI = String(pair.col_i);
            tr.dataset.colJ = String(pair.col_j);
            tr.dataset.labelI = String(pair.label_i !== undefined ? pair.label_i : pair.col_i + 1);
            tr.dataset.labelJ = String(pair.label_j !== undefined ? pair.label_j : pair.col_j + 1);
            if ((pair.col_i === selI && pair.col_j === selJ) || (pair.col_i === selJ && pair.col_j === selI)) {
                tr.classList.add("selected");
            }

            const tdRank = document.createElement("td");
            tdRank.className = "rank-col";
            tdRank.textContent = String(idx + 1);
            tr.appendChild(tdRank);

            const tdPair = document.createElement("td");
            tdPair.className = "pair-col";
            tdPair.textContent = t("{a} ↔ {b}", { a: tr.dataset.labelI, b: tr.dataset.labelJ });
            tr.appendChild(tdPair);

            const tdSep = document.createElement("td");
            tdSep.className = "num";
            tdSep.textContent = String(pair.sep !== undefined ? pair.sep : Math.abs(pair.col_i - pair.col_j));
            tr.appendChild(tdSep);

            const tdScore = document.createElement("td");
            tdScore.className = "num";
            tdScore.textContent = fmtNum(pair.score_a, 3);
            tr.appendChild(tdScore);

            if (hasCompare) {
                const tdDiff = document.createElement("td");
                const d = Number(pair.score_diff || 0);
                tdDiff.className = "num col-compare " + (d > 0.0005 ? "diff-pos" : d < -0.0005 ? "diff-neg" : "");
                tdDiff.textContent = (d >= 0 ? "+" : "") + fmtNum(d, 3);
                tr.appendChild(tdDiff);
            }

            const tdStates = document.createElement("td");
            tdStates.className = "states-col";
            const statesStr = formatTopStates(pair.top_states);
            tdStates.textContent = statesStr;
            tdStates.title = statesStr;
            tr.appendChild(tdStates);

            frag.appendChild(tr);
        });
        tbody.appendChild(frag);
    }

    // ---- Pair Selection & Co-Variation Inspector -----------------------------

    function selectPair(colI, colJ, labelI, labelJ, pinInMsa = true) {
        const cI = Number(colI);
        const cJ = Number(colJ);
        let lI = labelI;
        let lJ = labelJ;
        if ((lI === undefined || lJ === undefined) && appState.currentResult) {
            const cols = appState.currentResult.col_indices || [];
            const labels = appState.currentResult.col_labels || [];
            const i0 = cols.indexOf(cI);
            const j0 = cols.indexOf(cJ);
            if (lI === undefined) lI = i0 >= 0 && labels[i0] !== undefined ? String(labels[i0]) : String(cI + 1);
            if (lJ === undefined) lJ = j0 >= 0 && labels[j0] !== undefined ? String(labels[j0]) : String(cJ + 1);
        }

        appState.selectedPair = { col_i: cI, col_j: cJ, label_i: String(lI), label_j: String(lJ) };
        if (heatmap) heatmap.setSelectedPair(cI, cJ);

        // Highlight active row in pairs table
        const tbody = $("pairs-tbody");
        if (tbody) {
            for (const tr of tbody.querySelectorAll("tr")) {
                const ti = Number(tr.dataset.colI);
                const tj = Number(tr.dataset.colJ);
                const match = (ti === cI && tj === cJ) || (ti === cJ && tj === cI);
                tr.classList.toggle("selected", match);
            }
        }

        if (pinInMsa) {
            appState.focusPair = [cI, cJ];
            appState.focusPairLabels = [String(lI), String(lJ)];
            if (msaViewer) msaViewer.setFocusPair(appState.focusPair, appState.focusPairLabels);
            if (appState.msaSort === "pair") {
                loadMsaIndex();
            }
        }

        loadPairDetails(cI, cJ, String(lI), String(lJ));
    }

    function clearSelectedPair(alsoUnpinMsa = true) {
        appState.selectedPair = null;
        if (heatmap) heatmap.setSelectedPair(null, null);
        $("pair-title").textContent = t("Pair Inspector");
        $("pair-score-chip").hidden = true;
        $("pin-sort-msa-btn").disabled = true;
        $("color-ssn-pair-btn").disabled = true;
        const body = $("pair-body");
        body.replaceChildren();
        const empty = document.createElement("div");
        empty.className = "pair-empty";
        empty.textContent = t("Select a coupled pair from the heatmap or ranked table to inspect residue co-variation and color the 2D SSN.");
        body.appendChild(empty);

        if (alsoUnpinMsa && appState.focusPair) {
            appState.focusPair = null;
            appState.focusPairLabels = null;
            if (msaViewer) msaViewer.setFocusPair(null, null);
            if (appState.msaSort === "pair") {
                appState.msaSort = "cluster";
                $("msa-sort").value = "cluster";
                loadMsaIndex();
            }
        }
    }

    async function loadPairDetails(colI, colJ, labelI, labelJ) {
        if (!appState.currentResultId) return;
        const reqId = ++appState.pairReqId;

        $("pair-title").textContent = t("Pair {a} ↔ {b}", { a: labelI, b: labelJ });
        $("pin-sort-msa-btn").disabled = false;
        $("color-ssn-pair-btn").disabled = false;

        const body = $("pair-body");
        body.replaceChildren();
        const loadingEl = document.createElement("div");
        loadingEl.className = "pair-empty";
        loadingEl.textContent = t("Loading residue state breakdown...");
        body.appendChild(loadingEl);

        const params = new URLSearchParams({
            result_id: String(appState.currentResultId),
            col_i: String(colI),
            col_j: String(colJ),
        });
        try {
            const res = await fetch("/api/dca/pair?" + params.toString(), { cache: "no-store" });
            if (!res.ok) throw new Error(String(res.status));
            const data = await res.json();
            if (reqId !== appState.pairReqId) return;
            renderPairInspector(data);
        } catch (err) {
            if (reqId !== appState.pairReqId) return;
            body.replaceChildren();
            const errEl = document.createElement("div");
            errEl.className = "pair-empty";
            errEl.textContent = t("Could not load co-variation states for this pair.");
            body.appendChild(errEl);
        }
    }

    function renderPairInspector(data) {
        const lI = data.label_i !== undefined ? String(data.label_i) : String((data.col_i || 0) + 1);
        const lJ = data.label_j !== undefined ? String(data.label_j) : String((data.col_j || 0) + 1);
        const hasCompare = Boolean(appState.currentResult && appState.currentResult.has_compare && data.n_b !== null && data.n_b !== undefined);

        $("pair-title").textContent = t("Pair {a} ↔ {b}", { a: lI, b: lJ });
        const scoreChip = $("pair-score-chip");
        scoreChip.hidden = false;
        if (hasCompare && data.score_diff !== undefined && data.score_diff !== null) {
            const d = Number(data.score_diff);
            scoreChip.textContent = t("{score} (Δ {delta})", { score: fmtNum(data.score_a, 3), delta: (d >= 0 ? "+" : "") + fmtNum(d, 3) });
        } else {
            scoreChip.textContent = fmtNum(data.score_a, 3);
        }

        const body = $("pair-body");
        body.replaceChildren();

        const summary = document.createElement("div");
        summary.className = "pair-summary";
        const addSum = (label, value) => {
            const sp = document.createElement("span");
            sp.textContent = label + " ";
            const b = document.createElement("span");
            b.className = "metric-v";
            b.textContent = value;
            sp.appendChild(b);
            summary.appendChild(sp);
        };
        addSum(t("Subset A"), `${Number(data.n_a || 0).toLocaleString()} (${fmtNum(data.score_a, 3)})`);
        if (hasCompare) {
            addSum(t("Subset B"), `${Number(data.n_b || 0).toLocaleString()} (${fmtNum(data.score_b, 3)})`);
        }
        body.appendChild(summary);

        const states = Array.isArray(data.states) ? data.states : [];
        if (!states.length) {
            const empty = document.createElement("div");
            empty.className = "pair-empty";
            empty.textContent = t("No residue pair states observed.");
            body.appendChild(empty);
            return;
        }

        const list = document.createElement("div");
        list.className = "state-list";

        states.forEach((st, idx) => {
            const aaI = st.aa_i || (st.pair ? st.pair[0] : "-");
            const aaJ = st.aa_j || (st.pair ? st.pair[st.pair.length - 1] : "-");
            const pairCode = st.pair || `${aaI}-${aaJ}`;
            const color = st.color || FALLBACK_STATE_COLORS[idx % FALLBACK_STATE_COLORS.length];
            const pctA = Math.max(0, Math.min(100, normalizePct(st.pct_a, st.count_a, data.n_a)));
            const pctB = hasCompare ? Math.max(0, Math.min(100, normalizePct(st.pct_b, st.count_b, data.n_b))) : 0;

            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "state-row";
            btn.title = t("Click to select sequences carrying {pair} in the 2D SSN (Shift+click to add)", { pair: pairCode });

            const sw = document.createElement("span");
            sw.className = "state-swatch";
            sw.style.backgroundColor = color;
            btn.appendChild(sw);

            const code = document.createElement("span");
            code.className = "state-code";
            code.textContent = pairCode;
            btn.appendChild(code);

            const bars = document.createElement("div");
            bars.className = "state-bars";
            const trackA = document.createElement("div");
            trackA.className = "state-bar-track";
            const fillA = document.createElement("div");
            fillA.className = "state-bar-fill";
            fillA.style.width = pctA.toFixed(1) + "%";
            fillA.style.minWidth = pctA > 0 ? "2px" : "0";
            fillA.style.backgroundColor = color;
            trackA.appendChild(fillA);
            bars.appendChild(trackA);

            if (hasCompare) {
                const trackB = document.createElement("div");
                trackB.className = "state-bar-track";
                const fillB = document.createElement("div");
                fillB.className = "state-bar-fill subset-b";
                fillB.style.width = pctB.toFixed(1) + "%";
                fillB.style.minWidth = pctB > 0 ? "2px" : "0";
                trackB.appendChild(fillB);
                bars.appendChild(trackB);
            }
            btn.appendChild(bars);

            const stats = document.createElement("div");
            stats.className = "state-stats";
            stats.textContent = `${pctA.toFixed(1)}% (${Number(st.count_a || 0).toLocaleString()})`;
            if (hasCompare) {
                const subB = document.createElement("span");
                subB.className = "sub-b";
                subB.textContent = t("B {pct}% ({count})", { pct: pctB.toFixed(1), count: Number(st.count_b || 0).toLocaleString() });
                stats.appendChild(subB);
            }
            btn.appendChild(stats);

            btn.addEventListener("click", (event) => {
                const mode = event.shiftKey || event.ctrlKey || event.metaKey ? "add" : "replace";
                postAction({
                    action: "dca_select_pair_state",
                    col_i: data.col_i,
                    col_j: data.col_j,
                    aa_i: aaI,
                    aa_j: aaJ,
                    subset_expr: getSubsetExpr("a"),
                    mode,
                });
            });

            list.appendChild(btn);
        });

        body.appendChild(list);

        const hint = document.createElement("div");
        hint.className = "pair-hint";
        hint.textContent = t("Click any state row to select those sequences in the 2D SSN (Shift+click adds to selection).");
        body.appendChild(hint);
    }

    // ---- Exports -------------------------------------------------------------

    async function exportCsv() {
        if (!appState.currentResultId) return;
        const params = new URLSearchParams({
            result_id: String(appState.currentResultId),
            min_sep: String(appState.minSep || 6),
            top_k: "1000",
        });
        try {
            const res = await fetch("/api/dca/export/csv?" + params.toString(), { cache: "no-store" });
            if (!res.ok) throw new Error(String(res.status));
            const blob = await res.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = "dca-coupled-pairs.csv";
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
            showToast(t("Exported coupled pairs CSV."), "ok");
        } catch (err) {
            showToast(t("Could not export CSV."), "error");
        }
    }

    // ---- SSE Event Stream ----------------------------------------------------

    function connectEventStream() {
        const badge = $("connection-status");
        const es = new EventSource("/api/events?client=dca");
        appState.eventSource = es;

        es.onopen = () => {
            badge.textContent = t("Connected");
            badge.dataset.state = "connected";
        };
        es.onerror = () => {
            badge.textContent = t("Reconnecting...");
            badge.dataset.state = "reconnecting";
            appState.reconnecting = true;
        };
        es.onmessage = (event) => {
            const raw = event.data;
            if (!raw) return;

            if (appState.reconnecting && /^\{"type":\s*"init"/.test(raw)) {
                appState.reconnecting = false;
                loadServerState(true);
                return;
            }

            // Fast prefix regex filter before JSON.parse so large unrelated Viewer events cost zero work
            const match = /^\{"type":\s*"(dca_[a-z_]+|alignment_changed|selection_changed|highlight_row)"/.exec(raw);
            if (!match) return;

            let msg = null;
            try { msg = JSON.parse(raw); } catch (err) { return; }
            const type = msg.type;

            if (type === "alignment_changed") {
                appState.currentResult = null;
                appState.currentResultId = null;
                appState.focusPair = null;
                appState.focusPairLabels = null;
                clearSelectedPair(false);
                if (heatmap) heatmap.setResult(null);
                $("heatmap-empty").hidden = false;
                $("guardrail-strip").hidden = true;
                renderPairsTable();
                loadServerState(true);
                return;
            }

            if (type === "selection_changed") {
                if (Array.isArray(msg.indices)) {
                    appState.selectedNodes = new Set(msg.indices);
                    if (msaViewer) msaViewer.updateSelection(appState.selectedNodes, appState.highlightedNode);
                    if (appState.msaSelectedOnly || appState.msaSort === "selection") {
                        loadMsaIndex();
                    }
                }
                return;
            }

            if (type === "highlight_row") {
                appState.highlightedNode = msg.index !== undefined ? msg.index : null;
                if (msaViewer) msaViewer.updateSelection(appState.selectedNodes, appState.highlightedNode);
                return;
            }

            if (type === "dca_colors_changed") {
                if (msaViewer) msaViewer.invalidateColors();
                return;
            }

            if (type === "dca_job_progress") {
                const hasMsgId = msg.job_id !== undefined && msg.job_id !== null;
                const activeId = appState.activeJobId;
                const hasActiveId = activeId !== null && activeId !== undefined;
                if (!hasActiveId || activeId === "pending" || !hasMsgId || String(msg.job_id) === String(activeId)) {
                    const hasPct = msg.pct !== undefined && msg.pct !== null;
                    const prog = hasPct
                        ? msg.pct
                        : (msg.fraction !== undefined && msg.fraction !== null ? msg.fraction : msg.progress);
                    const nextId = hasMsgId ? msg.job_id : (hasActiveId ? activeId : "active");
                    setJobRunning(nextId, prog, msg.message || msg.stage, hasPct);
                }
                return;
            }

            if (type === "dca_job_done") {
                if (msg.job_id !== undefined && msg.job_id !== null) {
                    appState.finishedJobIds.add(String(msg.job_id));
                }
                setJobRunning(null);
                if (msg.result_id) {
                    loadDcaResult(msg.result_id).then(() => {
                        showToast(t("Coupling analysis complete."), "ok");
                    });
                }
                return;
            }

            if (type === "dca_job_error") {
                if (msg.job_id !== undefined && msg.job_id !== null) {
                    appState.finishedJobIds.add(String(msg.job_id));
                }
                setJobRunning(null);
                showToast(msg.error || msg.message || t("Coupling calculation encountered an error."), "error");
                return;
            }

            if (type === "dca_job_cancelled") {
                if (msg.job_id !== undefined && msg.job_id !== null) {
                    appState.finishedJobIds.add(String(msg.job_id));
                }
                setJobRunning(null);
                showToast(t("Coupling calculation cancelled."), "info");
                return;
            }

            if (type === "dca_action_feedback") {
                const isErr = Boolean(msg.error || msg.ok === false || msg.level === "error");
                const text = msg.message || msg.error || t("Updated 2D SSN view.");
                showToast(text, isErr ? "error" : "ok");
            }
        };
    }

    // ---- Split Pane Resizer --------------------------------------------------

    function attachSplitResizer() {
        const handle = $("split-handle");
        const msaCard = $("msa-card");
        const workspace = $("workspace");
        if (!handle || !msaCard || !workspace) return;

        let currentPct = 38;
        const applyPct = (pct) => {
            currentPct = Math.max(15, Math.min(75, Math.round(pct)));
            msaCard.style.setProperty("--msa-height", currentPct + "%");
            handle.setAttribute("aria-valuenow", String(currentPct));
            if (msaViewer) msaViewer.resize();
            if (heatmap) heatmap.resize();
        };

        let dragging = false;
        let pointerId = null;

        handle.addEventListener("pointerdown", (event) => {
            if (event.button !== 0) return;
            if (appState.msaCollapsed) {
                setMsaCollapsed(false);
            }
            dragging = true;
            pointerId = event.pointerId;
            handle.setPointerCapture(pointerId);
            document.body.setAttribute("data-resizing", "1");
        });

        handle.addEventListener("pointermove", (event) => {
            if (!dragging) return;
            const rect = workspace.getBoundingClientRect();
            if (rect.height <= 0) return;
            const relY = event.clientY - rect.top - 12;
            applyPct((relY / rect.height) * 100);
        });

        const stopDrag = () => {
            if (!dragging) return;
            dragging = false;
            document.body.removeAttribute("data-resizing");
            try {
                if (pointerId !== null && handle.hasPointerCapture(pointerId)) {
                    handle.releasePointerCapture(pointerId);
                }
            } catch (err) {}
            pointerId = null;
        };

        handle.addEventListener("pointerup", stopDrag);
        handle.addEventListener("pointercancel", stopDrag);
        handle.addEventListener("dblclick", () => {
            if (appState.msaCollapsed) setMsaCollapsed(false);
            applyPct(38);
        });
        handle.addEventListener("keydown", (event) => {
            if (event.key === "ArrowUp") {
                event.preventDefault();
                applyPct(currentPct - 4);
            } else if (event.key === "ArrowDown") {
                event.preventDefault();
                applyPct(currentPct + 4);
            } else if (event.key === "Home") {
                event.preventDefault();
                applyPct(38);
            }
        });
    }

    function setMsaCollapsed(collapsed) {
        appState.msaCollapsed = Boolean(collapsed);
        $("msa-card").classList.toggle("collapsed", appState.msaCollapsed);
        $("msa-collapse-btn").setAttribute("aria-expanded", String(!appState.msaCollapsed));
        setIcon($("msa-collapse-icon"), appState.msaCollapsed ? "chevron-down" : "chevron-up");
        if (msaViewer && !appState.msaCollapsed) msaViewer.resize();
        if (heatmap) heatmap.resize();
    }

    // ---- Popover & Event Wiring ----------------------------------------------

    function setParamsPopoverOpen(open) {
        const pop = $("params-popover");
        const btn = $("params-btn");
        if (!pop || !btn) return;
        if (open) {
            const infoCard = $("msa-info-card");
            if (infoCard && infoCard.classList.contains("open")) {
                setMsaInfoOpen(false);
            }
        }
        pop.classList.toggle("open", open);
        btn.setAttribute("aria-expanded", String(open));
    }

    function syncZoomButtons(mode) {
        const fullBtn = $("msa-zoom-full");
        const inBtn = $("msa-zoom-in");
        if (fullBtn) fullBtn.setAttribute("aria-pressed", String(mode === "full"));
        if (inBtn) inBtn.setAttribute("aria-pressed", String(mode !== "full"));
    }

    function wireUI() {
        // Header controls
        $("msa-info-btn").addEventListener("click", (event) => {
            event.stopPropagation();
            const isOpen = $("msa-info-card").classList.contains("open");
            setMsaInfoOpen(!isOpen, isOpen, event.detail === 0);
        });
        $("msa-info-close").addEventListener("click", () => setMsaInfoOpen(false, true));

        $("subset-a-select").addEventListener("change", (event) => {
            const custom = event.target.value === CUSTOM_VALUE;
            const input = $("subset-a-expr");
            input.hidden = !custom;
            if (custom) input.focus();
            else loadMsaIndex();
            renderMsaInfoCard();
        });
        $("subset-a-expr").addEventListener("keydown", (event) => {
            if (event.key === "Enter") {
                event.preventDefault();
                loadMsaIndex();
            }
        });
        $("subset-a-expr").addEventListener("blur", () => {
            if ($("subset-a-select").value === CUSTOM_VALUE) loadMsaIndex();
        });

        $("subset-b-select").addEventListener("change", (event) => {
            const custom = event.target.value === CUSTOM_VALUE;
            const input = $("subset-b-expr");
            input.hidden = !custom;
            if (custom) input.focus();
            renderMsaInfoCard();
        });
        $("subset-b-expr").addEventListener("input", () => {
            if ($("msa-info-card").classList.contains("open")) renderMsaInfoCard();
        });

        $("compute-btn").addEventListener("click", startCompute);
        $("heatmap-compute-shortcut").addEventListener("click", startCompute);
        $("cancel-btn").addEventListener("click", cancelCompute);
        $("retry-state-btn").addEventListener("click", () => loadServerState(true));

        // MSA toolbar controls
        $("msa-collapse-btn").addEventListener("click", () => setMsaCollapsed(!appState.msaCollapsed));

        $("msa-sort").addEventListener("change", (event) => {
            const next = event.target.value;
            if (next === "pair" && !appState.focusPair) {
                showToast(t("Select a coupled pair first to sort by pair state."), "info");
                event.target.value = appState.msaSort;
                return;
            }
            appState.msaSort = next;
            loadMsaIndex();
        });

        $("msa-color").addEventListener("change", (event) => {
            msaViewer.setColorScheme(event.target.value);
        });

        for (const id of ["msa-zoom-full", "msa-zoom-in"]) {
            $(id).addEventListener("click", (event) => {
                const mode = event.currentTarget.dataset.zoom;
                msaViewer.setZoom(mode);
            });
        }

        const msaSearchInput = $("msa-search");
        const msaSearchBox = $("msa-search-box");
        const triggerMsaSearch = (val) => {
            appState.msaSearch = val.trim();
            loadMsaIndex();
        };
        msaSearchInput.addEventListener("input", (event) => {
            const v = event.target.value;
            msaSearchBox.classList.toggle("has-text", v.length > 0);
            clearTimeout(appState.searchTimer);
            appState.searchTimer = setTimeout(() => triggerMsaSearch(v), 180);
        });
        msaSearchInput.addEventListener("keydown", (event) => {
            if (event.key === "Enter") {
                event.preventDefault();
                clearTimeout(appState.searchTimer);
                triggerMsaSearch(event.target.value);
            } else if (event.key === "Escape") {
                event.target.value = "";
                msaSearchBox.classList.remove("has-text");
                triggerMsaSearch("");
            }
        });
        $("msa-search-clear").addEventListener("click", () => {
            msaSearchInput.value = "";
            msaSearchBox.classList.remove("has-text");
            triggerMsaSearch("");
            msaSearchInput.focus();
        });

        $("msa-selected-only").addEventListener("click", (event) => {
            appState.msaSelectedOnly = !appState.msaSelectedOnly;
            event.currentTarget.setAttribute("aria-pressed", String(appState.msaSelectedOnly));
            loadMsaIndex();
        });

        $("msa-jump-pos").addEventListener("keydown", (event) => {
            if (event.key !== "Enter") return;
            event.preventDefault();
            const query = event.target.value.trim();
            if (!query) return;
            const res = msaViewer.jumpToPosition(query);
            if (!res.found) {
                showToast(t("Position {pos} not found in alignment.", { pos: query }), "info");
            }
        });

        $("msa-dock-sort").addEventListener("click", () => {
            if (!appState.focusPair) return;
            appState.msaSort = "pair";
            $("msa-sort").value = "pair";
            loadMsaIndex();
        });

        $("msa-dock-unpin").addEventListener("click", () => {
            clearSelectedPair(true);
        });

        // Coupling Map toolbar
        for (const id of ["method-mfdca", "method-mi"]) {
            $(id).addEventListener("click", (event) => {
                syncMethodButtons(event.currentTarget.dataset.method);
            });
        }

        for (const id of ["mode-split", "mode-diff", "mode-a", "mode-b"]) {
            $(id).addEventListener("click", (event) => {
                const mode = event.currentTarget.dataset.mode;
                syncDisplayModeButtons(mode);
                if (heatmap) heatmap.setDisplayMode(mode);
            });
        }

        $("min-sep-input").addEventListener("change", (event) => {
            const val = Math.round(clampNum(event.target.value, 1, 500, 6));
            event.target.value = String(val);
            appState.minSep = val;
            if (heatmap) heatmap.setMinSep(val);
            if (appState.currentResultId) {
                clearTimeout(appState.minSepTimer);
                appState.minSepTimer = setTimeout(() => loadDcaResult(appState.currentResultId), 120);
            }
        });

        $("params-btn").addEventListener("click", (event) => {
            event.stopPropagation();
            const isOpen = $("params-popover").classList.contains("open");
            setParamsPopoverOpen(!isOpen);
        });
        $("params-close").addEventListener("click", () => setParamsPopoverOpen(false));
        $("params-reset").addEventListener("click", () => {
            $("param-identity").value = "0.80";
            $("param-pseudocount").value = "0.50";
            $("param-occupancy").value = "0.50";
            $("param-range").value = "";
        });
        $("params-apply").addEventListener("click", () => {
            setParamsPopoverOpen(false);
            startCompute();
        });
        document.addEventListener("click", (event) => {
            const pop = $("params-popover");
            if (pop.classList.contains("open") && !pop.contains(event.target) && event.target !== $("params-btn")) {
                setParamsPopoverOpen(false);
            }
            const infoCard = $("msa-info-card");
            if (infoCard.classList.contains("open") && !infoCard.contains(event.target) && event.target !== $("msa-info-btn")) {
                setMsaInfoOpen(false);
            }
        });
        document.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                if ($("params-popover").classList.contains("open")) {
                    setParamsPopoverOpen(false);
                    $("params-btn").focus();
                } else if ($("msa-info-card").classList.contains("open")) {
                    setMsaInfoOpen(false, true);
                }
            }
        });

        $("heatmap-reset-btn").addEventListener("click", () => {
            if (heatmap) heatmap.resetZoom(true);
        });
        $("export-png-btn").addEventListener("click", () => {
            if (heatmap && heatmap.exportPNG()) {
                showToast(t("Exported coupling map PNG."), "ok");
            }
        });
        $("export-svg-btn").addEventListener("click", () => {
            if (heatmap && heatmap.exportSVG()) {
                showToast(t("Exported coupling map SVG."), "ok");
            }
        });

        // Top Coupled Pairs table
        $("pairs-sort").addEventListener("change", (event) => {
            appState.pairsSort = event.target.value;
            renderPairsTable();
        });

        const pairsFilterInput = $("pairs-filter");
        const pairsFilterBox = $("pairs-filter-box");
        pairsFilterInput.addEventListener("input", (event) => {
            appState.pairsFilter = event.target.value;
            pairsFilterBox.classList.toggle("has-text", event.target.value.length > 0);
            renderPairsTable();
        });
        $("pairs-filter-clear").addEventListener("click", () => {
            pairsFilterInput.value = "";
            appState.pairsFilter = "";
            pairsFilterBox.classList.remove("has-text");
            renderPairsTable();
            pairsFilterInput.focus();
        });
        $("export-csv-btn").addEventListener("click", exportCsv);

        const activatePairRow = (tr) => {
            if (!tr || tr.dataset.colI === undefined) return;
            selectPair(Number(tr.dataset.colI), Number(tr.dataset.colJ), tr.dataset.labelI, tr.dataset.labelJ, true);
        };
        $("pairs-tbody").addEventListener("click", (event) => {
            const tr = event.target.closest("tr");
            if (tr) activatePairRow(tr);
        });
        $("pairs-tbody").addEventListener("keydown", (event) => {
            const tr = event.target.closest("tr");
            if (!tr) return;
            if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                activatePairRow(tr);
            } else if (event.key === "ArrowDown" && tr.nextElementSibling) {
                event.preventDefault();
                tr.nextElementSibling.focus();
                activatePairRow(tr.nextElementSibling);
            } else if (event.key === "ArrowUp" && tr.previousElementSibling) {
                event.preventDefault();
                tr.previousElementSibling.focus();
                activatePairRow(tr.previousElementSibling);
            }
        });

        // Pair Inspector buttons
        $("pin-sort-msa-btn").addEventListener("click", () => {
            if (!appState.selectedPair) return;
            const sp = appState.selectedPair;
            if (appState.msaCollapsed) setMsaCollapsed(false);
            appState.focusPair = [sp.col_i, sp.col_j];
            appState.focusPairLabels = [sp.label_i, sp.label_j];
            appState.msaSort = "pair";
            $("msa-sort").value = "pair";
            msaViewer.setFocusPair(appState.focusPair, appState.focusPairLabels);
            loadMsaIndex().then(() => {
                msaViewer.scrollToColumnActual(sp.col_i);
            });
        });

        $("color-ssn-pair-btn").addEventListener("click", () => {
            if (!appState.selectedPair) return;
            const sp = appState.selectedPair;
            postAction({
                action: "dca_color_pair",
                col_i: sp.col_i,
                col_j: sp.col_j,
                subset_expr: getSubsetExpr("a"),
                top_n: 10,
            });
        });

        // Theme toggle & cross-tab sync
        $("theme-toggle-btn").addEventListener("click", toggleTheme);
        new MutationObserver(syncThemeUI).observe(document.documentElement, {
            attributes: true,
            attributeFilter: ["data-theme", "data-contrast"],
        });
        window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (event) => {
            let chosen = null;
            try { chosen = localStorage.getItem("ssn_theme"); } catch (err) {}
            if (chosen === "dark" || chosen === "light") return;
            const seed = document.querySelector('meta[name="ssn-default-theme"]');
            const seeded = seed ? seed.getAttribute("content") : null;
            if (seeded === "dark" || seeded === "light") return;
            document.documentElement.setAttribute("data-theme", event.matches ? "dark" : "light");
        });
        window.addEventListener("storage", (event) => {
            if (event.key === "ssn_theme" && (event.newValue === "dark" || event.newValue === "light")) {
                document.documentElement.setAttribute("data-theme", event.newValue);
            }
        });
    }

    // ---- Bootstrap -----------------------------------------------------------

    document.addEventListener("DOMContentLoaded", () => {
        msaViewer = new DS.MsaViewer({
            bodyEl: $("msa-body"),
            scrollerEl: $("msa-scroller"),
            spacerEl: $("msa-spacer"),
            canvas: $("msa-canvas"),
            tooltipEl: $("msa-tooltip"),
            dockControlsEl: $("msa-dock-controls"),
            emptyInlineEl: $("msa-empty-inline"),
            onFocusNode: (nodeIdx) => {
                appState.highlightedNode = nodeIdx;
                msaViewer.updateSelection(appState.selectedNodes, nodeIdx);
                postAction({ action: "dca_focus_node", index: nodeIdx });
            },
            onSelectNodes: (indices, mode) => {
                if (!Array.isArray(indices) || !indices.length) return;
                postAction({ action: "dca_select_nodes", indices, mode: mode || "replace" });
            },
            onColorColumn: (actualCol, label) => {
                postAction({
                    action: "dca_color_column",
                    col: actualCol,
                    subset_expr: getSubsetExpr("a"),
                }).then((ok) => {
                    if (ok) showToast(t("Coloring 2D SSN by position {pos}.", { pos: label }), "info");
                });
            },
            onZoomChange: (mode) => {
                syncZoomButtons(mode);
            },
        });

        heatmap = new DS.HeatmapView({
            stageEl: $("heatmap-stage"),
            canvas: $("heatmap-canvas"),
            tooltipEl: $("heatmap-tooltip"),
            onSelectPair: (colI, colJ) => {
                selectPair(colI, colJ, undefined, undefined, true);
            },
        });

        syncThemeUI();
        attachSplitResizer();
        wireUI();
        connectEventStream();
        loadServerState(true);
    });
})(window.DcaStudio);
