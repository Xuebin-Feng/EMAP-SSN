/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tree View's page: it asks the Viewer for the tree it shows (the guide tree of the loaded alignment, the tree of the
 * network's own edges, or a tree the user opened: tree_open.js), says why when there is none to draw, says how the tree
 * fits the alignment and the network, and wires the search, the buttons and the theme.
 *
 * The Viewer sends facts, never sentences: a status, counts and warning codes. Every word the page shows is
 * written here, through t(), in the Viewer's language. A header, a path or a note of the file is shown as it is,
 * as text, never as markup.
 */
window.TreeView = window.TreeView || {};

(function (TV) {
    "use strict";

    const state = TV.state;
    const $ = (id) => document.getElementById(id);
    let eventSource = null;
    let loading = false;
    let reconnecting = false;
    let searchTimer = null;
    // Whether the overview map is wanted (it is shown only with a tree).
    let overviewOn = true;
    // The node of the network this page last asked the Viewer to focus on (-1 for none), so that it asks again only
    // when the pinned leaf changes; and how many selection events came, so that a selection asked for before the
    // events it has not heard of is not taken over them.
    let postedFocus = -1;
    let selectionEvents = 0;
    // Whether the banner's note on the rooting was dismissed with its x. It lasts as long as this page does and is
    // kept nowhere: opening the page again shows the note again.
    let rootingNoteDismissed = false;
    // Whether the exploratory-tree caveat note (for built-in guide/threshold trees) was dismissed for this page session.
    let treeNoteDismissed = false;
    // Whether the card of the leaves and nodes the warnings count was open when a tree was being loaded, which takes
    // every card away: it opens again for the tree that comes, if that one has such warnings too.
    let reopenMismatch = false;
    // How many times the network's selection changed, and whether the nodes next to it are being asked for: they are
    // asked for after each change, one request at a time, and an answer to an older selection is not used.
    let selectionChanges = 0;
    let connectedBusy = false;
    let connectedAgain = false;

    // ---- Icons -----------------------------------------------------------------------------------------------

    // An icon from the page's sprite (its <symbol id="i-NAME">), drawn in the text colour.
    const SVG_NS = "http://www.w3.org/2000/svg";
    function icon(name) {
        const svg = document.createElementNS(SVG_NS, "svg");
        svg.setAttribute("class", "icon");
        svg.setAttribute("aria-hidden", "true");
        const use = document.createElementNS(SVG_NS, "use");
        use.setAttribute("href", "#i-" + name);
        svg.appendChild(use);
        return svg;
    }

    function setIcon(svg, name) {
        svg.querySelector("use").setAttribute("href", "#i-" + name);
    }
    TV.icon = icon;

    // ---- Saying things to a screen reader, and controls that go off ----------------------------------------------

    // One polite status line for what happens outside the focus: the warnings that changed, the result of a copy. The
    // same words twice in a row get a trailing no-break space, or the second would not be announced.
    let lastSaid = "";
    TV.say = function (text) {
        const line = $("announcer");
        if (!line) return;
        line.textContent = text === lastSaid ? text + "\u00a0" : text;
        lastSaid = line.textContent;
    };

    // A control that has the focus must not lose it when the page switches the control off (the Viewer pushes a new tree
    // while the user is on one): it stays focusable and says aria-disabled, and what would activate it is ignored below.
    function setDisabled(id, off) {
        const control = typeof id === "string" ? $(id) : id;
        const keep = off && control === document.activeElement;
        control.disabled = off && !keep;
        if (keep) control.setAttribute("aria-disabled", "true"); else control.removeAttribute("aria-disabled");
        if (control.tagName === "INPUT") control.readOnly = keep;
    }
    function isOff(control) {
        return control.disabled || control.getAttribute("aria-disabled") === "true";
    }
    for (const type of ["click", "mousedown", "keydown", "beforeinput"]) {
        document.addEventListener(type, (event) => {
            const target = event.target;
            if (!target || !target.closest || !target.closest('[aria-disabled="true"]')) return;
            if (type === "keydown" && (event.key === "Tab" || event.key === "Shift" || event.key === "Escape" || event.ctrlKey || event.metaKey || event.altKey)) return;
            event.preventDefault();
            event.stopImmediatePropagation();
        }, true);
    }

    // ---- What the page shows ---------------------------------------------------------------------------------

    // Show one of the page's three states: "loading", "empty" (the card that says why there is no tree) or
    // "tree" (the canvas). The controls that need a tree are on only with one.
    function show(which) {
        $("loading").classList.toggle("shown", which === "loading");
        $("empty").classList.toggle("shown", which === "empty");
        const hasTree = which === "tree";
        for (const id of ["search-input", "data-btn", "fit-btn", "image-btn", "details-btn", "layout-select", "overview-btn"]) setDisabled(id, !hasTree);
        showSupportControl(hasTree);
        $("minimap").hidden = !hasTree || !overviewOn;
        const zoomHud = $("zoom-hud");
        if (zoomHud) zoomHud.hidden = !hasTree;
        if (TV.placeScaleBar) TV.placeScaleBar();
        if (!hasTree) {
            for (const id of ["search-prev", "search-next", "phylogram-btn", "cladogram-btn", "unfold-btn"]) setDisabled(id, true);
            $("unmatched-btn").hidden = true;
            setDisabled("unmatched-btn", true);
            $("search-count").textContent = "";
            $("details").classList.remove("shown");
            $("image-card").classList.remove("shown");
            $("data-card").classList.remove("shown");
            if (which === "loading") $("manage-trees-card").classList.remove("shown");
            if ($("mismatch-card").classList.contains("shown")) reopenMismatch = true;
            TV.showMismatch(false);
            $("tree-note-banner").classList.remove("shown");
            $("banner").classList.remove("shown");
            measureBanner();
            $("summary").textContent = "";
            TV.hideTooltip($("tooltip"));
            const evoBtn = $("evo-btn");
            if (evoBtn) {
                if (which === "empty") evoBtn.hidden = true;
                setDisabled(evoBtn, true);
            }
            if (which === "empty" && TV.evo && TV.evo.onTreeChanged) TV.evo.onTreeChanged(null, null);
        }
        document.body.dataset.view = which;
    }
    TV.show = show;

    // The card that says why there is no tree. spec: { title, body, path, more }, path shown as a path to copy. A card can also
    // hold a list to choose from (choices: the labels, selected: the one to start on), more to read (build(container) fills a
    // box), a main button (open: its label) and its own label for the button that asks the Viewer again (retry).
    let retryLabel = "";
    function showEmpty(spec) {
        state.model = null;
        state.layout = null;
        state.hover = state.pinned = -1;
        state.matches = new Int32Array(0);
        state.selection = TV.emptySelection();
        postedFocus = -1;
        $("empty-title").textContent = spec.title;
        $("empty-body").textContent = spec.body;
        const path = $("empty-path");
        path.hidden = !spec.path;
        path.textContent = spec.path || "";
        const more = $("empty-more");
        more.hidden = !spec.more;
        more.textContent = spec.more || "";
        $("empty-copy").hidden = !spec.path;
        const choice = $("empty-choice");
        choice.hidden = !spec.choices;
        choice.replaceChildren();
        if (spec.choices) {
            spec.choices.forEach((label, index) => {
                const option = document.createElement("option");
                option.value = String(index);
                option.textContent = label;
                choice.appendChild(option);
            });
            choice.selectedIndex = Math.min(spec.selected || 0, spec.choices.length - 1);
        }
        const report = $("empty-report");
        report.replaceChildren();
        report.hidden = !spec.build;
        if (spec.build) spec.build(report);
        $("empty-open").hidden = !spec.open;
        $("empty-open-label").textContent = spec.open || "";
        $("empty-retry").querySelector("span").textContent = spec.retry || retryLabel;
        show("empty");
        TV.drawIfSeen();
        if (spec.choices) choice.focus();
    }
    TV.showCard = showEmpty;

    // What to say for each status the Viewer gives when there is nothing to draw. payload: the Viewer's answer, with
    // reason added when this page could not use the tree it was sent.
    function emptyCard(payload) {
        const alignment = payload.alignment || "";
        switch (payload.status) {
            case "no_alignment":
                return {
                    title: t("No alignment is loaded"),
                    body: t("Tree View shows the guide tree of the alignment that is loaded in the Viewer. Load an alignment, and its tree appears here."),
                };
            case "unnamed_alignment":
                return {
                    title: t("This alignment has no guide tree"),
                    body: t("{alignment} was not named by the Embedding MSA tool, which saves a guide tree for each alignment it makes, beside it, in a file named after the alignment: a name like Set_[model]_alignment.fasta. A renamed or external alignment has none.", { alignment }),
                };
            case "no_tree":
                return {
                    title: t("No guide tree was found for this alignment"),
                    body: t("The guide tree of {alignment} should be the file below, which the Embedding MSA tool saves in the Guide_Trees folder beside the alignment. It is not there.", { alignment }),
                    path: payload.tree_path,
                    more: t("Run the Embedding MSA tool again to make it, and press Check again."),
                };
            case "unreadable":
                return {
                    title: t("The guide tree could not be read"),
                    body: t("The file is there, but this page cannot read it as a guide tree: {reason}", { reason: payload.reason || "" }),
                    path: payload.tree_path,
                };
            case "no_upload":
                return {
                    title: t("No tree has been opened"),
                    body: t("Open a tree file from the Tree list, drop one on this page, or paste the tree's text with Ctrl+V. Newick, NEXUS, PhyloXML, NeXML and JSON trees are read, and their leaves are matched to the nodes of the network by full sequence name."),
                    open: t("Open a tree file"),
                };
            case "no_overlap":
                if (payload.source === "uploaded") return TV.noMatchCard(payload);
                return {
                    title: t("The tree does not match this network"),
                    body: t("None of the {leaves} leaves of this tree is a node of the network, so there is nothing to show beside it. The tree and the network may come from different sequence sets.", { leaves: ((payload.counts || {}).leaves || 0).toLocaleString() }),
                    path: payload.tree_path,
                };
            case "no_network":
                return {
                    title: t("No network is loaded"),
                    body: t("The network threshold tree is built from the edges of the network the Viewer has loaded, and none is loaded."),
                };
            case "no_edges":
                return {
                    title: t("This network has no edges"),
                    body: t("The network threshold tree is built from the edges of the network the Viewer has loaded, and this network has none, so there is nothing to join."),
                };
            case "unreachable":
                return {
                    title: t("Tree View could not reach the Viewer"),
                    body: t("The Viewer did not answer: {reason}", { reason: payload.reason || "" }),
                    more: t("Check that the Viewer is still running, and press Check again."),
                };
            default:
                return {
                    title: t("Tree View could not read the Viewer's answer"),
                    body: t("The Viewer answered with a status this page does not know: {status}", { status: String(payload.status) }),
                };
        }
    }

    // ---- Which tree is shown -----------------------------------------------------------------------------------

    // Fill in the chooser from the trees the Viewer offers (payload.sources) plus every saved uploaded tree
    // (payload.uploaded_trees): the active uploaded tree keeps value "uploaded" and additional saved trees take
    // "uploaded:<id>" so every tree is directly selectable in the dropdown and persists across restarts.
    function showSources(payload) {
        const select = $("source-select");
        if (Array.isArray(payload.sources)) state.sources = payload.sources;
        if (payload.source) state.source = payload.source;
        if (Array.isArray(payload.uploaded_trees)) state.uploadedTrees = payload.uploaded_trees;
        else if (!state.uploadedTrees) state.uploadedTrees = [];
        if (typeof payload.storage_available === "boolean") state.storageAvailable = payload.storage_available;
        // Rebuild uploaded tree options cleanly while preserving the built-in threshold and guide options.
        for (const existing of [...select.querySelectorAll('option[data-uploaded="1"], option[value="uploaded"]')]) {
            existing.remove();
        }
        const uploadedList = state.uploadedTrees;
        if (uploadedList.length) {
            for (const item of uploadedList) {
                const opt = document.createElement("option");
                opt.value = item.active ? "uploaded" : ("uploaded:" + item.id);
                opt.dataset.uploaded = "1";
                opt.dataset.treeId = item.id;
                opt.textContent = item.name || t("The opened tree");
                opt.title = item.name || "";
                opt.dataset.label = opt.textContent;
                select.appendChild(opt);
            }
        } else {
            const opened = state.sources.find((item) => item.id === "uploaded");
            if (opened) {
                const opt = document.createElement("option");
                opt.value = "uploaded";
                opt.dataset.uploaded = "1";
                opt.textContent = opened.name || t("The opened tree");
                opt.title = opened.name || "";
                opt.dataset.label = opt.textContent;
                select.appendChild(opt);
            }
        }
        for (const option of select.options) {
            if (option.dataset.uploaded === "1") {
                option.disabled = false;
                continue;
            }
            const entry = state.sources.find((item) => item.id === option.value);
            option.disabled = !!entry && !entry.available;
            // Keep both the full displayed label (with caveat qualifier) and the short base label (used when appending an unavailability reason).
            if (option.dataset.label === undefined) option.dataset.label = option.textContent;
            const baseLabel = option.value === "guide"
                ? t("MSA Guide Tree")
                : option.value === "threshold"
                    ? t("Network threshold tree")
                    : option.dataset.label;
            const why = entry && !entry.available && entry.reason ? emptyCard({ status: entry.reason, alignment: payload.alignment }).title : "";
            // The reason is in the text too, not only the tooltip, which a keyboard or a screen reader never gets.
            option.title = why;
            option.textContent = why ? t("{name} ({reason})", { name: baseLabel, reason: why }) : option.dataset.label;
        }
        select.value = state.source;
        setDisabled(select, !state.sources.length);
        const manageBtn = $("manage-trees-btn");
        if (manageBtn) {
            manageBtn.hidden = uploadedList.length === 0;
            setDisabled(manageBtn, uploadedList.length === 0);
        }
        if ($("manage-trees-card") && $("manage-trees-card").classList.contains("shown")) {
            renderManageTreesCard();
        }
    }

    // Choose another tree: the Viewer keeps the choice for the session. What is folded and where the view is start over,
    // as they do for any new tree; the colours, the selection and the nodes the network hides come through the nodes the
    // leaves stand for, so they carry over to it.
    function chooseSource(value) {
        if (value.startsWith("uploaded:")) {
            const treeId = value.slice(9);
            TV.loadTree("uploaded", treeId).then((ok) => { $("source-select").value = state.source; return ok; });
            return;
        }
        if (value === state.source && state.model) return;
        TV.loadTree(value).then((ok) => { $("source-select").value = state.source; return ok; });
    }

    // ---- The colours of the network ----------------------------------------------------------------------------

    let colorsLoading = false;
    let colorsAgain = false;

    // Mark leaves as a search marks what it finds (the legend's rows and bars do); no leaves takes the marks off.
    TV.markLeaves = function (leaves) {
        state.matches = leaves;
        state.current = -1;
        state.query = "";
        $("search-input").value = "";
        $("search-box").classList.remove("has-text");
        showSearch(0);
        TV.minimapChanged();
        TV.requestDraw();
    };

    // The colours the Viewer outlines its selected nodes and their neighbours in, as the page draws them, and whether it
    // outlines the neighbours at all.
    function marksOf(raw) {
        const css = (rgba) => "rgb(" + rgba.slice(0, 3).join(", ") + ")";
        return { selected: css(raw.selected), connected: css(raw.connected), connectedOn: !!raw.connected_on };
    }

    // The colours the Viewer has now, drawn; none (the tree in its own colours) when the Viewer has none to give. The
    // nodes it has hidden are left out of the tree, which is laid out again without them.
    function applyColors(payload) {
        let colors = null;
        if (payload && payload.status === "ok" && state.model) {
            try {
                colors = TV.decodeColors(payload, state.model);
            } catch (error) {
                colors = null;
            }
        }
        const marksBefore = JSON.stringify(state.marks);
        if (payload && payload.marks && payload.marks.selected && payload.marks.connected) state.marks = marksOf(payload.marks);
        // A colour the legend marked that is no longer there marks nothing.
        const marked = state.legendMark;
        state.colors = colors;
        if (marked !== null) {
            state.legendMark = null;
            state.legendRange = null;
            state.matches = new Int32Array(0);
            state.current = -1;
        }
        // What the search found is found again among the leaves that are left.
        const unmatchedBefore = state.unmatchedOut;
        if (TV.applyRemoved(leftOutLeaves())) {
            if (state.query) showSearch(TV.runSearch(state.query));
            if (state.branchData && state.branchData.rules.length) TV.evaluateBranchRules();
            showLayoutControls();
        }
        if (state.unmatchedOut !== unmatchedBefore) showBanner();
        TV.showLegend();
        if (state.pinned < 0) showPinned(-1);
        TV.minimapChanged();
        TV.drawIfSeen();
        // The neighbours of the selection depend on what the Viewer outlines, which a change of its colours can alter.
        if (marksBefore !== "null" && marksBefore !== JSON.stringify(state.marks)) TV.loadSelection();
    }

    // How many leaves of a tree are not nodes of the network.
    function unmatchedIn(model) {
        return model.leafCount - model.shownBefore[model.leafCount];
    }

    // The leaves the layout leaves out (1 for each), or null for none: those whose nodes the Viewer has hidden and, while
    // the Unmatched leaves button is off, those that are not nodes of the network. Were no leaf left, only the hidden ones
    // are left out, as TV.removedLeaves has them. Sets state.unmatchedOut to whether the leaves that are not nodes of the
    // network are left out.
    function leftOutLeaves() {
        const model = state.model;
        const hidden = TV.removedLeaves(state.colors);
        state.unmatchedOut = false;
        if (!model || state.showUnmatched || !unmatchedIn(model)) return hidden;
        const removed = hidden ? hidden.slice() : new Uint8Array(model.leafCount);
        let left = 0;
        for (let k = 0; k < model.leafCount; k++) {
            if (model.viewerNode[k] < 0) removed[k] = 1;
            else if (!removed[k]) left++;
        }
        if (!left) return hidden;
        state.unmatchedOut = true;
        return removed;
    }

    // The button that shows the leaves that are not nodes of the network, faded, or leaves them out (pressed while they
    // are shown, as Overview is while the map is): only for a tree that has some, and leaves of the network besides.
    function showUnmatchedControl() {
        const model = state.model;
        const count = model ? unmatchedIn(model) : 0;
        const button = $("unmatched-btn");
        button.hidden = !(count > 0 && count < model.leafCount);
        button.setAttribute("aria-pressed", String(state.showUnmatched));
        setDisabled(button, button.hidden);
    }

    // Lay the tree out again without the leaves that are left out now, and say so where the page counts them.
    function applyLeftOut() {
        if (TV.applyRemoved(leftOutLeaves())) {
            if (state.query) showSearch(TV.runSearch(state.query));
            if (state.branchData && state.branchData.rules.length) TV.evaluateBranchRules();
            showLayoutControls();
        }
        showBanner();
        if (state.pinned < 0) showPinned(-1);
        TV.minimapChanged();
        TV.drawNow();
    }

    // Ask the Viewer for the colours of the network. A change that comes while one is asked for is asked for after.
    TV.loadColors = async function () {
        if (!state.model) return false;
        if (colorsLoading) {
            colorsAgain = true;
            return false;
        }
        colorsLoading = true;
        try {
            const response = await fetch("/api/tree/colors", { cache: "no-store" });
            if (!response.ok) throw new Error(response.status + " " + response.statusText);
            applyColors(await response.json());
            return true;
        } catch (error) {
            applyColors(null);
            return false;
        } finally {
            colorsLoading = false;
            if (colorsAgain) {
                colorsAgain = false;
                TV.loadColors();
            }
        }
    };

    // ---- The layout ------------------------------------------------------------------------------------------

    // Show in the controls the layout in use, and which forms of it there are: a tree with no branch lengths has no
    // phylogram.
    function showLayoutControls() {
        const model = state.model;
        $("layout-select").value = state.kind;
        const lengths = state.mode === "lengths";
        $("phylogram-btn").setAttribute("aria-pressed", String(lengths));
        $("cladogram-btn").setAttribute("aria-pressed", String(!lengths));
        setDisabled("phylogram-btn", !model.hasLengths);
        setDisabled("cladogram-btn", !model.hasLengths && !lengths);
        setDisabled("unfold-btn", !state.collapsedCount);
        showHints();
    }

    // What the page does when something is folded up or opened.
    TV.onFoldsChanged = function () {
        setDisabled("unfold-btn", !state.collapsedCount);
    };

    function chooseLayout(kind, mode) {
        TV.setLayout(kind, mode);
        showLayoutControls();
        showBanner();
        // The note can change the room the drawing has: fit it to what is left, not to what there was.
        if (state.fitted) TV.fitView();
        if (TV.showLegend) TV.showLegend();
        if (TV.renderDataCard && $("data-card").classList.contains("shown")) TV.renderDataCard();
        TV.drawNow();
    }

    // ---- How the tree fits the alignment and the network -----------------------------------------------------

    // One sentence for each warning the Viewer found. A mismatch is shown, never an error: the tree is drawn all the same.
    function warningText(warning) {
        switch (warning.code) {
            case "alignment_differs":
                return t("This tree was made for the alignment {tree}, but the loaded alignment is {loaded}.", { tree: warning.tree, loaded: warning.loaded });
            case "name_differs":
                return t("This tree was made for {tree}, but the loaded alignment is for {loaded}.", { tree: warning.tree, loaded: warning.loaded });
            case "alignment_older":
                return t("The loaded alignment is older than this tree, so the alignment step of the run that made the tree may not have finished.");
            case "leaves_not_in_network":
                return state.unmatchedOut
                    ? t("Leaves that are not nodes of this network: {count}. They are left out.", { count: Number(warning.count).toLocaleString() })
                    : t("Leaves that are not nodes of this network: {count}. They are drawn faded.", { count: Number(warning.count).toLocaleString() });
            case "network_nodes_not_in_tree":
                return t("Nodes of this network that are not leaves of the tree: {count}.", { count: Number(warning.count).toLocaleString() });
            case "leaves_not_in_alignment":
                return t("Leaves whose sequence is not in the loaded alignment: {count}.", { count: Number(warning.count).toLocaleString() });
            case "ambiguous_names":
                return t("Leaves whose name reaches a node that another leaf has too, left unmatched: {count}.", { count: Number(warning.count).toLocaleString() });
            case "negative_lengths":
                return t("Branches with a negative length, drawn with length 0: {count}.", { count: Number(warning.count).toLocaleString() });
            case "no_semicolon":
                return t("The tree does not end with a ; as a Newick tree should.");
            case "unnamed_leaves":
                return t("Leaves with no name, which were called unnamed_1, unnamed_2, ...: {count}.", { count: Number(warning.count).toLocaleString() });
            case "support_out_of_range":
                return t("Support values above 100, which are no percentage, were ignored: {count}.", { count: Number(warning.count).toLocaleString() });
            case "duplicate_names":
                return t("Leaf names that repeat an earlier one: {count}.", { count: Number(warning.count).toLocaleString() });
            default:
                return t("The tree and the Viewer differ in a way this page has no words for: {code}", { code: String(warning.code) });
        }
    }

    // Scientific caveat for the two built-in exploratory trees (guide / threshold); null for user-opened trees.
    function treeCaveatText(model) {
        if (!model) return null;
        if (model.source === "threshold") {
            return t("Single-linkage clustering of network edges, not a phylogenetic tree. For phylogenetic analysis, infer a tree with a dedicated tool (e.g. IQ-TREE, FastTree, RAxML) and open it here.");
        }
        if (model.source === "guide") {
            return t("Exploratory embedding-distance guide tree, not a formal phylogeny. For phylogenetic analysis, infer a tree with a dedicated tool (e.g. IQ-TREE, FastTree, RAxML) and open it here.");
        }
        return null;
    }

    function showTreeNote() {
        const bar = $("tree-note-banner");
        const label = $("tree-note-text");
        if (!bar || !label) return;
        const text = !treeNoteDismissed ? treeCaveatText(state.model) : null;
        label.textContent = text || "";
        bar.classList.toggle("shown", Boolean(text));
    }

    function dismissTreeNote() {
        treeNoteDismissed = true;
        showTreeNote();
        if (state.fitted) TV.fitView();
        TV.drawNow();
    }

    // The note on an unrooted tree drawn from a root, or null. A rectangular tree and a circular one grow from a root,
    // and an unrooted tree has none but the one its file was saved with, so the picture would say what the tree does
    // not. A rooted tree in any layout, and an unrooted one in the unrooted layout, say nothing untrue: no note.
    function rootingNote() {
        const model = state.model;
        if (!model || model.rooted === true || state.kind === "unrooted") return null;
        // A tree opened from a file is drawn from the root its file writes; the guide tree's is its midpoint.
        if (model.source === "uploaded") return t("Drawn from the root the file writes; the tree itself is unrooted.");
        return t("Drawn from the midpoint root; the tree itself is unrooted.");
    }

    // The warnings that name particular leaves or nodes, which the button at the right end of the banner lists.
    const LISTED_WARNINGS = ["leaves_not_in_network", "network_nodes_not_in_tree", "leaves_not_in_alignment", "ambiguous_names"];

    // Said when the set of warnings changes, not each time the banner is laid out again: the warning's own words, or the
    // count with all of them. Nothing is said when the warnings are gone.
    let warningsSaid = "";
    function announceWarnings(texts) {
        const key = JSON.stringify(texts);
        if (key === warningsSaid) return;
        warningsSaid = key;
        if (!texts.length) return;
        TV.say(texts.length === 1 ? texts[0] : t("{count} warnings: {warnings}", { count: texts.length, warnings: texts.join(" ") }));
    }

    // The banner under the controls: a sentence for each warning the Viewer found, and the note on the rooting when
    // the layout in use calls for it, which the Details panel repeats. They stand in one line, so that the banner is
    // as tall with one sentence as with five; a line longer than its room rolls while the pointer is over it.
    function showBanner() {
        if (!state.model) return;
        showTreeNote();
        const list = $("warning-list");
        list.replaceChildren();
        bannerRoll.overClose = bannerRoll.parked = false;
        // The sentences are new: measured as a line again (a wrapped line keeps its old measure).
        $("banner-line").classList.remove("wrapped");
        const add = (symbol, text, className) => {
            const item = document.createElement("li");
            if (className) item.className = className;
            item.appendChild(symbol);
            const words = document.createElement("span");
            words.textContent = text;
            item.appendChild(words);
            list.appendChild(item);
        };
        for (const warning of state.model.warnings) add(icon("triangle-alert"), warningText(warning));
        const note = rootingNote();
        if (note && !rootingNoteDismissed) {
            add(icon("info"), note, "rooting-note");
            const close = document.createElement("button");
            close.type = "button";
            close.className = "note-close";
            close.title = t("Hide this note");
            close.setAttribute("aria-label", t("Hide this note"));
            close.appendChild(icon("x"));
            close.addEventListener("click", dismissRootingNote);
            // The roll waits while the pointer is on the x, so that it can be pressed; a key that reaches it shows it.
            close.addEventListener("pointerenter", () => { bannerRoll.overClose = true; rollBanner(); });
            close.addEventListener("pointerleave", () => { bannerRoll.overClose = false; rollBanner(); });
            close.addEventListener("focus", () => { bannerRoll.parked = true; rollBanner(); });
            close.addEventListener("blur", () => { bannerRoll.parked = false; rollBanner(); });
            list.lastChild.appendChild(close);
        }
        $("banner").classList.toggle("shown", list.children.length > 0);
        announceWarnings(state.model.warnings.map(warningText));
        $("banner-line").title = [...list.children].map((item) => item.firstElementChild.nextElementSibling.textContent).join("  \u00b7  ");
        const listed = $("mismatch-btn");
        listed.hidden = !state.model.warnings.some((warning) => LISTED_WARNINGS.includes(warning.code));
        if (listed.hidden) TV.showMismatch(false);
        measureBanner();
        const detail = $("details-rooting");
        if (detail) {
            detail.textContent = note || "";
            detail.hidden = !note;
        }
    }

    // ---- The rolling line --------------------------------------------------------------------------------------

    // How fast a line that is too long rolls (pixels a second), how long it holds when its end is in view, and the
    // width of the fade at its right edge, which the last sentence rolls clear of.
    const ROLL_SPEED = 50;
    const ROLL_HOLD_MS = 1500;
    const ROLL_FADE = 28;
    // The line's state: whether the pointer or the keyboard is on it, whether the pointer is on the x of the note
    // (the roll waits) or a key put the focus on it (the line shows its end), the roll that is running, and how far
    // it goes.
    const bannerRoll = { hovered: false, focused: false, overClose: false, parked: false, animation: null, distance: 0 };

    function reducedMotion() {
        return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    }

    // The width the sentences take side by side, without the fade's room.
    function bannerTextWidth() {
        const items = $("warning-list").children;
        if (!items.length) return 0;
        const first = items[0], last = items[items.length - 1];
        return last.offsetLeft + last.offsetWidth - first.offsetLeft;
    }

    // Whether the sentences are longer than the line's room: if so the line is clipped with a fade and can roll.
    // Measured again whenever the window or the sentences change size (the language's words are longer or shorter).
    function measureBanner() {
        const line = $("banner-line");
        // A wrapped line is taller and its sentences stand in rows: it keeps what was measured until it is a line again.
        if (line.classList.contains("wrapped")) return;
        const shown = $("banner").classList.contains("shown");
        const room = line.clientWidth;
        const rolls = shown && room > 0 && bannerTextWidth() > room;
        line.classList.toggle("rolls", rolls);
        bannerRoll.distance = rolls ? bannerTextWidth() + ROLL_FADE - room : 0;
        rollBanner();
    }

    // Start, keep or stop the roll to match the state: it rolls only while a line that overflows is hovered or has the
    // keyboard, and not under reduced motion, and waits while the pointer is on the x. The roll slides to the end at a
    // steady speed, holds there, slides back, and goes on; it ends with the hover, and the line is at its start again.
    function rollBanner() {
        const line = $("banner-line"), track = $("warning-list");
        const overflowing = line.classList.contains("rolls");
        // Where the line does not roll (reduced motion) a long one wraps instead while it is hovered or has the keyboard.
        const wrap = overflowing && reducedMotion() && (bannerRoll.hovered || bannerRoll.focused || bannerRoll.parked);
        if (line.classList.contains("wrapped") !== wrap) {
            line.classList.toggle("wrapped", wrap);
            track.style.transform = "";
            if (!wrap) measureBanner();
            return;
        }
        const parked = overflowing && bannerRoll.parked && !wrap;
        track.style.transform = parked ? "translateX(" + (-bannerRoll.distance) + "px)" : "";
        const wanted = overflowing && !parked && (bannerRoll.hovered || bannerRoll.focused) && !reducedMotion();
        if (!wanted) {
            if (bannerRoll.animation) bannerRoll.animation.cancel();
            bannerRoll.animation = null;
            return;
        }
        const animation = bannerRoll.animation;
        if (!animation || animation.rolledDistance !== bannerRoll.distance) {
            if (animation) animation.cancel();
            const slide = bannerRoll.distance / ROLL_SPEED * 1000;
            const total = 2 * slide + ROLL_HOLD_MS;
            const end = "translateX(" + (-bannerRoll.distance) + "px)";
            bannerRoll.animation = track.animate([
                { transform: "translateX(0)", offset: 0 },
                { transform: end, offset: slide / total },
                { transform: end, offset: (slide + ROLL_HOLD_MS) / total },
                { transform: "translateX(0)", offset: 1 },
            ], { duration: total, iterations: Infinity, easing: "linear" });
            bannerRoll.animation.rolledDistance = bannerRoll.distance;
        }
        if (bannerRoll.overClose) bannerRoll.animation.pause(); else bannerRoll.animation.play();
    }

    function attachBanner() {
        const line = $("banner-line");
        line.addEventListener("pointerenter", () => { bannerRoll.hovered = true; rollBanner(); });
        line.addEventListener("pointerleave", () => { bannerRoll.hovered = false; rollBanner(); });
        line.addEventListener("focusin", () => { bannerRoll.focused = true; rollBanner(); });
        line.addEventListener("focusout", (event) => {
            if (event.relatedTarget && line.contains(event.relatedTarget)) return;
            bannerRoll.focused = false;
            rollBanner();
        });
        // A focused control that is scrolled into view must not move the line by itself: the roll and the parking do that.
        line.addEventListener("scroll", () => { line.scrollLeft = 0; });
        new ResizeObserver(measureBanner).observe(line);
        new ResizeObserver(measureBanner).observe($("warning-list"));
    }

    // The x of the note: take it out of the banner for the rest of this page's life, and give the drawing the room.
    function dismissRootingNote() {
        rootingNoteDismissed = true;
        showBanner();
        if (state.fitted) TV.fitView();
        TV.drawNow();
    }

    // The counts, as the status line says them, and how many nodes the network has selected.
    function summaryText(model) {
        const counts = t("{leaves} leaves, {shown} of them nodes of this network", {
            leaves: model.leafCount.toLocaleString(),
            shown: model.counts.leaves_in_network.toLocaleString(),
        });
        const hidden = state.colors ? state.colors.removedCount : 0;
        const unmatched = state.unmatchedOut ? unmatchedIn(model) : 0;
        let shown = hidden ? counts + " · " + t("{count} hidden in the network, left out", { count: hidden.toLocaleString() }) : counts;
        if (unmatched) shown += " · " + t("{count} not in this network, left out", { count: unmatched.toLocaleString() });
        const selection = state.selection;
        if (!selection.count) return shown;
        const chosen = selection.leaves.length;
        const selected = chosen === selection.count
            ? t("{count} selected in the network", { count: chosen.toLocaleString() })
            : t("{count} selected in the network, {leaves} of them in this tree", {
                count: selection.count.toLocaleString(), leaves: chosen.toLocaleString(),
            });
        return shown + " · " + selected;
    }

    // The status line: what is pinned, else the counts. It is a live region, so it is written only when what it says
    // changes, and a screen reader says each change once.
    function showPinned(node) {
        if (!state.model) return;
        let text;
        if (node < 0) {
            text = summaryText(state.model);
        } else {
            const description = TV.describeNode(node);
            text = [description.title, ...description.lines].join(" · ");
        }
        if ($("summary").textContent !== text) $("summary").textContent = text;
        // The line is cut short by its room: the whole of it is the title.
        $("summary").title = text;
    }

    // A key that pins a node is answered a moment after the keys stop (KEY_PIN_MS), so that walking the tree says the
    // node it stops at, not every node on the way, and asks the network to focus on that one only. A click is answered
    // at once, and takes the place of a key's answer that is waiting.
    const KEY_PIN_MS = 200;
    let keyPinTimer = 0;
    function pinChanged(node, options) {
        clearTimeout(keyPinTimer);
        if (options && options.key) {
            keyPinTimer = setTimeout(() => {
                showPinned(state.pinned);
                syncFocus(state.pinned, true);
                if (TV.evo && TV.evo.onPinChanged) TV.evo.onPinChanged(state.pinned);
            }, KEY_PIN_MS);
            return;
        }
        showPinned(node);
        syncFocus(node, options && options.click);
        if (TV.evo && TV.evo.onPinChanged) TV.evo.onPinChanged(node);
    }

    // The hint at the foot of the page: what the keys do while the drawing has the keyboard's focus, else what the
    // pointer does. The keys are the canvas's description too, which a screen reader reads when it comes to it.
    function showHints() {
        const keys = TV.keyText();
        const canvas = TV.canvas;
        const keyboard = !!canvas && document.activeElement === canvas && canvas.matches(":focus-visible");
        const hint = keyboard ? keys : TV.hintText();
        if ($("tree-keys").textContent !== keys) $("tree-keys").textContent = keys;
        if ($("hints").textContent !== hint) $("hints").textContent = hint;
        $("hints").title = hint;
    }

    // ---- The network's selection and focus, and the stability of the splits ------------------------------------

    // The network's click focus follows the leaf that is pinned: pinning a leaf focuses on its node in the network,
    // and unpinning it, or pinning anything else, takes the focus off it. It is asked only when the leaf changes.
    function syncFocus(node, clearsFocus) {
        const model = state.model;
        if (!model) return;
        const leaf = node >= 0 && model.childCount[node] === 0 ? model.leafOrdinal[node] : -1;
        const target = leaf >= 0 ? model.viewerNode[leaf] : -1;
        // A ring that the network's own click put on a leaf (selection.focus) is not what this page posted last: a click
        // that leaves no leaf pinned clears it too; a fold or Esc does not.
        const ringOn = clearsFocus && state.selection && state.selection.focus >= 0;
        if (target === postedFocus && !(target < 0 && ringOn)) return;
        postedFocus = target;
        TV.focusNode(target >= 0 ? target : null);
    }

    // The selection changed in the network: the status line says how many nodes, unless it shows a pinned node.
    TV.onSelectionChanged = function () {
        if (state.model && state.pinned < 0) showPinned(-1);
    };

    // Ask the Viewer which nodes are selected and which one has the focus, as a page opened later than the selection
    // must. A selection event that came meanwhile is newer than the answer, and is kept.
    TV.loadSelection = async function () {
        if (!state.model) return false;
        const before = selectionEvents;
        try {
            const response = await fetch("/api/tree/selection", { cache: "no-store" });
            if (!response.ok) throw new Error(response.status + " " + response.statusText);
            const payload = await response.json();
            if (before !== selectionEvents || !state.model || payload.status !== "ok") return false;
            const connected = payload.connected_on ? TV.typedArray(payload.connected, Int32Array, payload.connected_count, "connected") : [];
            TV.applySelection(TV.typedArray(payload.indices, Int32Array, payload.count, "indices"), payload.focus, connected);
            return true;
        } catch (error) {
            return false;
        }
    };

    // Ask the Viewer which nodes are next to the selected ones, which it names while it identifies connected nodes. One
    // request at a time; a change of the selection while one is out asks again, and the answer to the old one is dropped.
    async function loadConnected() {
        if (!state.model) return;
        if (connectedBusy) {
            connectedAgain = true;
            return;
        }
        if (!state.selection.count || (state.marks && !state.marks.connectedOn)) {
            if (state.selection.connected.length) TV.applyConnected([]);
            return;
        }
        connectedBusy = true;
        const stamp = selectionChanges;
        try {
            const response = await fetch("/api/tree/selection", { cache: "no-store" });
            if (!response.ok) throw new Error(response.status + " " + response.statusText);
            const payload = await response.json();
            if (stamp === selectionChanges && state.model && payload.status === "ok") {
                TV.applyConnected(payload.connected_on ? TV.typedArray(payload.connected, Int32Array, payload.connected_count, "connected") : []);
            }
        } catch (error) {
            // The neighbours are left as they were.
        } finally {
            connectedBusy = false;
            if (connectedAgain) {
                connectedAgain = false;
                loadConnected();
            }
        }
    }

    // The switch that shows how stable each split is, with the legend that goes with it once it is on: both only for a
    // tree that says how stable its splits are.
    function showSupportControl(hasTree) {
        const model = state.model;
        const usable = !!(hasTree && model && TV.hasSupport(model));
        $("support-legend").hidden = !usable;
        $("support-btn").setAttribute("aria-pressed", String(usable && state.showSupport));
        $("support-body").hidden = !(usable && state.showSupport);
        // The guide tree's dots say how stable a split is under noise; a tree from a file gives support of its own.
        const own = !!(model && model.source === "uploaded");
        const bd = state.branchData;
        const sets = own && model.supportSets ? model.supportSets : [];
        const activeSet = sets.length ? (sets[bd ? bd.supportSlot : 0] || sets[0]) : null;
        const slotSelect = $("support-slot-select");
        if (slotSelect) {
            slotSelect.hidden = !(own && sets.length > 1 && (!bd || bd.supportMode !== "threshold"));
            if (!slotSelect.hidden) {
                slotSelect.replaceChildren();
                for (const set of sets) {
                    const opt = document.createElement("option");
                    opt.value = String(set.index);
                    opt.textContent = TV.supportLabelOf(set);
                    if (activeSet && set.index === activeSet.index) opt.selected = true;
                    slotSelect.appendChild(opt);
                }
            }
        }
        const title = own
            ? (bd && bd.supportMode === "threshold"
                ? t("Support threshold")
                : (activeSet ? TV.supportLabelOf(activeSet) : t("Support")))
            : supportWords.heading;
        $("support-title").textContent = title;
        const ends = $("support-ends");
        if (ends) {
            if (own && bd && bd.supportMode === "threshold") {
                ends.firstElementChild.textContent = t("Below");
                ends.lastElementChild.textContent = t("Meets cutoff");
            } else if (own && activeSet && activeSet.scale === 100) {
                ends.firstElementChild.textContent = "0";
                ends.lastElementChild.textContent = "1";
            } else if (own && activeSet && activeSet.scale === null && activeSet.min !== null && activeSet.max !== null) {
                ends.firstElementChild.textContent = TV.formatDataNumber(activeSet.min);
                ends.lastElementChild.textContent = TV.formatDataNumber(activeSet.max);
            } else {
                ends.firstElementChild.textContent = "0%";
                ends.lastElementChild.textContent = "100%";
            }
        }
        $("support-note").textContent = own
            ? (bd && bd.supportMode === "threshold"
                ? t("Solid dots meet every support cutoff set in Branch data; pale dots fall below.")
                : t("The support the file gives each split, as a percentage. The dots show where the tree is zoomed in."))
            : supportWords.note;
        $("support-btn").title = own ? t("Show the support the file gives each split, as dots on the clades, where the tree is zoomed in") : supportWords.tip;
    }
    TV.refreshSupportUi = () => showSupportControl(Boolean(state.model));
    // What the legend says for the guide tree, as the page was served.
    const supportWords = { heading: "", note: "", tip: "" };

    // The legend's ramp, in the palette's five steps.
    function showSupportRamp() {
        const ramp = $("support-ramp");
        ramp.replaceChildren();
        for (const color of state.palette.support) {
            const step = document.createElement("span");
            step.style.backgroundColor = color;
            ramp.appendChild(step);
        }
    }

    // ---- The cards ---------------------------------------------------------------------------------------------

    // The cards over the drawing (Details, the leaves and nodes the warnings count, and Save an image), each opened by a
    // button of the page; at most one is open. A card opened by its button takes the focus (the card itself,
    // which says its name: the lists inside are filled in again as the Viewer answers), and closing it with its Close button,
    // its button or Esc gives the focus back to what opened it, else to the drawing. A card the page opens or closes of
    // itself (a tree that was loaded, another card taking its place) moves no focus.
    const CARDS = ["details", "data-card", "manage-trees-card", "mismatch-card", "image-card"];
    const CARD_BUTTONS = {
        "details": "details-btn",
        "data-card": "data-btn",
        "manage-trees-card": "manage-trees-btn",
        "mismatch-card": "mismatch-btn",
        "image-card": "image-btn",
    };
    const openers = {};

    // Each button says whether its card is open, whoever opened or closed the card.
    function syncCardButtons() {
        for (const id of CARDS) $(CARD_BUTTONS[id]).setAttribute("aria-expanded", String($(id).classList.contains("shown")));
    }

    // The card that is open, or null.
    TV.openCardId = () => CARDS.find((id) => $(id).classList.contains("shown")) || null;

    // Show the card `id`. opener: the control that asked for it, which takes the focus into the card.
    TV.openCard = function (id, opener) {
        const panel = $(id);
        if (opener || !panel.classList.contains("shown")) openers[id] = opener || null;
        panel.classList.add("shown");
        syncCardButtons();
        if (opener) panel.focus({ preventScroll: true });
    };

    // Open the Details panel in place of the other cards. opener: the button that asked, which takes the focus into it; none
    // when the page opens it of itself, after a tree is opened from a file (it says how the leaves matched).
    TV.openDetails = function (opener) {
        TV.closeCard("data-card");
        TV.closeCard("manage-trees-card");
        TV.closeCard("mismatch-card");
        TV.closeCard("image-card");
        TV.openCard("details", opener);
    };

    // Open the Branch Data card in place of the others.
    TV.openDataCard = function (opener) {
        TV.closeCard("details");
        TV.closeCard("manage-trees-card");
        TV.closeCard("mismatch-card");
        TV.closeCard("image-card");
        if (TV.renderDataCard) TV.renderDataCard();
        TV.openCard("data-card", opener);
    };

    // Open the Saved trees management card (rename, switch or delete persisted uploaded trees).
    TV.openManageTrees = function (opener) {
        TV.closeCard("details");
        TV.closeCard("data-card");
        TV.closeCard("mismatch-card");
        TV.closeCard("image-card");
        renderManageTreesCard();
        TV.openCard("manage-trees-card", opener);
    };

    // Open the Save an image card in place of the others, its choices fitted to the tree and the view in hand
    // (tree_image.js). opener: the button that asked, which takes the focus into it.
    TV.openImageCard = function (opener) {
        TV.closeCard("details");
        TV.closeCard("data-card");
        TV.closeCard("manage-trees-card");
        TV.closeCard("mismatch-card");
        TV.prepareImageCard();
        TV.openCard("image-card", opener);
    };

    async function manageUploadedTree(payload, errorEl) {
        if (errorEl) errorEl.textContent = "";
        let result;
        try {
            const response = await fetch("/api/tree/manage", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            if (!response.ok) throw new Error(response.status + " " + response.statusText);
            result = await response.json();
        } catch (error) {
            if (errorEl) errorEl.textContent = t("The Viewer did not answer: {reason}", { reason: String(error.message || error) });
            return null;
        }
        if (!result.ok) {
            if (errorEl) {
                errorEl.textContent = result.note === "empty_name"
                    ? t("Enter a tree name before saving.")
                    : t("That tree could not be updated.");
            }
            return null;
        }
        return result;
    }

    function renderManageTreesCard() {
        const panel = $("manage-trees-card");
        if (!panel) return;
        panel.replaceChildren();
        panel.appendChild(TV.cardHead("manage-trees-card", t("Saved trees"), "manage-trees-title"));
        const note = document.createElement("p");
        note.className = "note";
        note.textContent = state.storageAvailable
            ? t("Uploaded trees are copied to this layout's cache folder and stay available next time EMAP-SSN starts.")
            : t("Uploaded trees are kept for this session only (no layout cache folder is active).");
        panel.appendChild(note);

        const errorBox = document.createElement("p");
        errorBox.className = "manage-trees-error";
        errorBox.id = "manage-trees-error";
        errorBox.setAttribute("role", "alert");
        panel.appendChild(errorBox);

        const list = state.uploadedTrees || [];
        if (!list.length) {
            const empty = document.createElement("p");
            empty.className = "note";
            empty.textContent = t("No uploaded trees are saved yet.");
            panel.appendChild(empty);
            return;
        }
        const wrap = document.createElement("div");
        wrap.className = "manage-trees-list";
        for (const item of list) {
            const isShown = state.source === "uploaded" && item.active;
            const card = document.createElement("div");
            card.className = "manage-tree-item" + (isShown ? " active" : "");
            card.dataset.treeId = item.id;

            const row = document.createElement("div");
            row.className = "manage-tree-row";
            const input = document.createElement("input");
            input.type = "text";
            input.maxLength = 260;
            input.value = item.name;
            input.setAttribute("aria-label", t("Name for {name}", { name: item.name }));

            const saveBtn = document.createElement("button");
            saveBtn.type = "button";
            saveBtn.className = "btn btn-sm";
            saveBtn.textContent = t("Rename");
            const doRename = async () => {
                const nextName = input.value.trim();
                if (!nextName) {
                    errorBox.textContent = t("Enter a tree name before saving.");
                    input.focus();
                    return;
                }
                saveBtn.disabled = true;
                const result = await manageUploadedTree({ action: "rename", id: item.id, name: nextName }, errorBox);
                saveBtn.disabled = false;
                if (!result) return;
                if (state.model && state.model.uploaded && state.model.uploaded.id === item.id) {
                    state.model.uploaded.file = result.name;
                }
                showSources(result.state);
                TV.say(t("Renamed tree to {name}.", { name: result.name }));
            };
            saveBtn.addEventListener("click", doRename);
            input.addEventListener("keydown", (event) => {
                if (event.key === "Enter") {
                    event.preventDefault();
                    doRename();
                }
            });

            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "btn btn-icon btn-ghost manage-tree-delete";
            delBtn.title = t("Delete tree");
            delBtn.setAttribute("aria-label", t("Delete {name}", { name: item.name }));
            delBtn.appendChild(icon("trash-2"));
            delBtn.addEventListener("click", async () => {
                delBtn.disabled = true;
                const deletedActive = state.source === "uploaded" && item.active;
                const result = await manageUploadedTree({ action: "delete", id: item.id }, errorBox);
                if (!result) {
                    delBtn.disabled = false;
                    return;
                }
                TV.say(t("Deleted {name}.", { name: item.name }));
                if (deletedActive || !state.model) {
                    TV.applyPayload(result.state);
                } else {
                    showSources(result.state);
                }
                if (!(state.uploadedTrees && state.uploadedTrees.length)) {
                    TV.closeCard("manage-trees-card", true);
                } else if ($("manage-trees-card").classList.contains("shown")) {
                    renderManageTreesCard();
                }
            });

            row.append(input, saveBtn, delBtn);
            card.appendChild(row);

            const meta = document.createElement("div");
            meta.className = "manage-tree-meta";
            const desc = document.createElement("span");
            const parts = [];
            if (item.format) parts.push(item.format);
            if (item.leaves) parts.push(t("{count} leaves", { count: item.leaves.toLocaleString() }));
            if (item.saved) parts.push(t("Saved"));
            desc.textContent = parts.join(" · ");
            meta.appendChild(desc);

            if (isShown) {
                const badge = document.createElement("span");
                badge.className = "manage-tree-active";
                badge.textContent = t("Shown");
                meta.appendChild(badge);
            } else {
                const openBtn = document.createElement("button");
                openBtn.type = "button";
                openBtn.className = "btn btn-sm";
                openBtn.textContent = t("Open");
                openBtn.addEventListener("click", () => {
                    TV.loadTree("uploaded", item.id).then(() => {
                        if ($("manage-trees-card").classList.contains("shown")) renderManageTreesCard();
                    });
                });
                meta.appendChild(openBtn);
            }
            card.appendChild(meta);
            wrap.appendChild(card);
        }
        panel.appendChild(wrap);
    }

    // Take the card `id` away. restoreFocus: the user closed it, so the focus goes back (unless it is already elsewhere on
    // the page, as when Esc is pressed on the drawing).
    TV.closeCard = function (id, restoreFocus) {
        const panel = $(id);
        if (!panel.classList.contains("shown")) return;
        const active = document.activeElement;
        const held = !active || active === document.body || panel.contains(active);
        if (id === "mismatch-card") TV.showMismatch(false);
        else panel.classList.remove("shown");
        syncCardButtons();
        const opener = openers[id];
        openers[id] = null;
        if (!restoreFocus || !held) return;
        const back = opener && opener.isConnected && !isOff(opener) && opener.offsetParent !== null ? opener : TV.canvas;
        if (back) back.focus({ preventScroll: true });
    };

    // The top of a card: its heading and its Close button.
    TV.cardHead = function (id, text, headingId) {
        const head = document.createElement("div");
        head.className = "head";
        const title = document.createElement("h2");
        if (headingId) title.id = headingId;
        title.textContent = text;
        const close = document.createElement("button");
        close.type = "button";
        close.className = "btn btn-icon btn-ghost";
        close.title = t("Close");
        close.setAttribute("aria-label", t("Close"));
        close.appendChild(icon("x"));
        close.addEventListener("click", () => TV.closeCard(id, true));
        head.append(title, close);
        return head;
    };

    // The Details panel: the file, how the run made the tree, and the counts.
    function showDetails(payload, model) {
        const panel = $("details");
        panel.replaceChildren();
        panel.appendChild(TV.cardHead("details", t("This tree"), "details-title"));

        const addRows = (rows) => {
            const list = document.createElement("dl");
            for (const [name, value] of rows) {
                if (value === undefined || value === null || value === "") continue;
                const term = document.createElement("dt");
                term.textContent = name;
                const definition = document.createElement("dd");
                definition.textContent = String(value);
                list.append(term, definition);
            }
            panel.appendChild(list);
        };
        const addTitle = (text) => {
            const title = document.createElement("div");
            title.className = "group-title";
            title.textContent = text;
            panel.appendChild(title);
        };

        if (model.score && model.threshold) {
            showThresholdDetails(panel, model, addRows, addTitle);
            return;
        }
        if (model.source === "uploaded" && model.uploaded) {
            showUploadedDetails(panel, model, addRows, addTitle);
            return;
        }
        const notes = model.notes;
        const kind = model.rooted === true ? t("Rooted") : model.rooted === false ? t("Unrooted (rooted at its midpoint in the file)") : t("Rooting not stated");
        addRows([
            [t("File"), payload.tree_path],
            [t("Alignment"), payload.alignment],
            [t("Saved"), notes.WRITTEN],
            [t("Program"), notes.PROGRAM],
            [t("Sequence set"), notes.SEQUENCE_SET],
            [t("Model"), notes.MODEL],
            [t("Tree method"), notes.TREE_METHOD],
            [t("Kind"), kind],
        ]);
        // The note on drawing an unrooted tree from a root, which showBanner fills in and clears with the layout.
        const rooting = document.createElement("p");
        rooting.className = "note";
        rooting.id = "details-rooting";
        rooting.hidden = true;
        panel.appendChild(rooting);

        addTitle(t("How it fits"));
        const counts = model.counts;
        addRows([
            [t("Leaves"), counts.leaves.toLocaleString()],
            [t("Leaves in this network"), counts.leaves_in_network.toLocaleString()],
            [t("Leaves not in this network"), counts.leaves_not_in_network.toLocaleString()],
            [t("Network nodes not in the tree"), counts.network_nodes_not_in_tree.toLocaleString()],
            [t("Leaves not in the alignment"), counts.leaves_not_in_alignment === undefined ? undefined : counts.leaves_not_in_alignment.toLocaleString()],
        ]);

        const words = [treeCaveatText(model), notes.ROOT, notes.BRANCH_LENGTHS, notes.INTERNAL_LABELS].filter(Boolean);
        if (words.length) {
            addTitle(t("About this tree"));
            for (const sentence of words) {
                const paragraph = document.createElement("p");
                paragraph.className = "note";
                paragraph.textContent = sentence;
                panel.appendChild(paragraph);
            }
        }
    }

    // The Details of a tree the user opened: its file and what the file says of it, and how its leaves matched the network.
    function showUploadedDetails(panel, model, addRows, addTitle) {
        const info = model.uploaded;
        const match = model.match;
        const stated = !!info.root_stated;
        const kind = model.rooted === true
            ? (stated ? t("Rooted (the file says so)") : t("Rooted (its root has fewer than three branches)"))
            : model.rooted === false
                ? (stated ? t("Unrooted (the file says so)") : t("Unrooted (its root has three or more branches)"))
                : t("Rooting not stated");
        addRows([
            [t("File"), info.file],
            [t("Format"), info.format],
            [t("Notation"), (info.dialects || []).join(", ")],
            [t("Tree name"), info.tree_name || t("(none)")],
            [t("Leaves"), model.leafCount.toLocaleString()],
            [t("Rooting"), kind],
            [t("Branch lengths"), model.hasLengths ? t("Yes") : t("No (drawn as a cladogram)")],
            [t("Support"), TV.hasSupport(model) ? ((model.supportSets && model.supportSets.length) ? model.supportSets.map(TV.supportLabelOf).join(" / ") : (info.support_name || t("Yes"))) : t("No")],
            [t("Clade names"), info.clade_names ? Number(info.clade_names).toLocaleString() : t("None")],
        ]);
        const rooting = document.createElement("p");
        rooting.className = "note";
        rooting.id = "details-rooting";
        rooting.hidden = true;
        panel.appendChild(rooting);
        // Imported support slots (with inline session renaming) and discovered node/branch annotations.
        const sets = model.supportSets || [];
        const attrs = model.attributes || [];
        if (sets.length || attrs.length || (model.nodeColors && model.nodeColors.size)) {
            addTitle(t("Branch and node data"));
            if (sets.length) {
                for (const set of sets) {
                    const row = document.createElement("div");
                    row.className = "support-rename-row";
                    const input = document.createElement("input");
                    input.type = "text";
                    input.maxLength = 60;
                    input.value = TV.supportLabelOf(set);
                    input.setAttribute("aria-label", t("Name for support slot {number}", { number: set.index + 1 }));
                    input.title = t("Rename this support metric for labels, tooltips and legends");
                    input.addEventListener("change", () => TV.renameSupportSet(set.index, input.value));
                    const meta = document.createElement("span");
                    meta.className = "meta";
                    const rangeText = set.min !== null && set.max !== null
                        ? TV.formatDataNumber(set.min) + "–" + TV.formatDataNumber(set.max)
                        : "";
                    meta.textContent = rangeText
                        ? t("{count} clades ({range})", { count: set.count.toLocaleString(), range: rangeText })
                        : t("{count} clades", { count: set.count.toLocaleString() });
                    row.append(input, meta);
                    panel.appendChild(row);
                }
            }
            if (attrs.length) {
                const kindLabel = (kind) => ({
                    number: t("Number"), range: t("Range"), category: t("Category"), text: t("Text"),
                }[kind] || kind);
                addRows(attrs.map((attr) => {
                    let detail = kindLabel(attr.kind) + " · " + t("{count} nodes", { count: attr.count.toLocaleString() });
                    if ((attr.kind === "number" || attr.kind === "range") && attr.min !== null && attr.max !== null) {
                        detail += " (" + TV.formatDataNumber(attr.min) + "–" + TV.formatDataNumber(attr.max) + ")";
                    } else if (attr.kind === "category" && attr.categories) {
                        detail += " (" + attr.categories.slice(0, 4).join(", ") + (attr.categories.length > 4 ? ", …" : "") + ")";
                    }
                    return [attr.key, detail];
                }));
            }
            if (model.nodeColors && model.nodeColors.size) {
                addRows([[t("File colours"), t("{count} nodes", { count: model.nodeColors.size.toLocaleString() })]]);
            }
        }
        addTitle(t("How it fits"));
        addRows([
            [t("Leaves in this network"), match.matched.toLocaleString()],
            [t("Matched by the exact name"), match.exact.toLocaleString()],
            [t("Matched by the name after the Viewer's header rules"), match.sanitized.toLocaleString()],
            [t("Leaves not in this network"), match.unmatched.toLocaleString()],
            [t("Left unmatched because another leaf reaches the same node"), match.ambiguous ? match.ambiguous.toLocaleString() : undefined],
            [t("Network nodes not in the tree"), match.network_nodes_not_in_tree.toLocaleString()],
        ]);
        TV.addUnmatchedList(panel, model);
        addTitle(t("About this tree"));
        const paragraph = document.createElement("p");
        paragraph.className = "note";
        paragraph.textContent = info.saved
            ? t("The leaves are matched to the nodes of the network by full sequence name. A copy of this tree is saved in this layout's cache folder.")
            : t("The leaves are matched to the nodes of the network by full sequence name. This tree is kept in the Viewer until it is closed, and is written nowhere.");
        panel.appendChild(paragraph);
        // What the reader noted of the file, which the banner says too.
        const noted = model.warnings.filter((warning) => !["leaves_not_in_network", "network_nodes_not_in_tree", "ambiguous_names"].includes(warning.code));
        if (noted.length) {
            addTitle(t("What the reader noted"));
            for (const warning of noted) {
                const line = document.createElement("p");
                line.className = "note";
                line.textContent = warningText(warning);
                panel.appendChild(line);
            }
        }
        if (TV.hasSupport(model)) {
            const support = document.createElement("p");
            support.className = "note";
            support.textContent = t("The support is what the file gives each split, not how stable the split is under noise.");
            panel.appendChild(support);
        }
    }

    // The Details of the tree built from the network's edges: what it is, which score and which edges, and how it falls
    // into groups; the words are the page's, the numbers the Viewer's.
    function showThresholdDetails(panel, model, addRows, addTitle) {
        const info = model.threshold;
        const score = (value) => (value === null || value === undefined ? undefined : String(Number(value.toPrecision(5))));
        const kept = info.kept === "top_k"
            ? t("The best {k} edges of each node, from the kept edges", { k: Number(info.k).toLocaleString() })
            : info.cutoff === null || info.cutoff === undefined
                ? t("All the edges of the network")
                : t("Edges scoring at least {cutoff}", { cutoff: score(info.cutoff) });
        addRows([
            [t("Source"), t("This network's edges (single linkage)")],
            [t("Score"), info.score_kind === "blast" ? t("BLAST score") : t("Similarity")],
            [t("Kept edges"), kept],
            [t("Edges"), info.edges.toLocaleString()],
            [t("Highest score"), score(info.top)],
            [t("Lowest score where groups join"), score(info.bottom)],
            [t("Separate groups"), info.forest ? t("{count} groups share no kept edge", { count: info.groups.toLocaleString() }) : t("One: every node is joined")],
            [t("Built in"), t("{seconds} s", { seconds: String(info.build_seconds) })],
            [t("Kind"), t("Rooted")],
        ]);
        addTitle(t("How it fits"));
        addRows([[t("Leaves"), model.counts.leaves.toLocaleString()]]);
        addTitle(t("About this tree"));
        const words = [
            treeCaveatText(model),
            t("Each branch point is where two groups of nodes first share an edge, at that edge's score. Cutting the tree at the threshold gives the groups of nodes the Viewer shows joined."),
        ].filter(Boolean);
        if (info.forest) words.push(t("Groups that share no kept edge hang from one root below the lowest score; the broken branches show that their lengths are no score."));
        for (const sentence of words) {
            const paragraph = document.createElement("p");
            paragraph.className = "note";
            paragraph.textContent = sentence;
            panel.appendChild(paragraph);
        }
    }

    // ---- Loading ---------------------------------------------------------------------------------------------

    // Draw the tree of a payload, or say why there is none.
    TV.applyPayload = function (payload, options) {
        showSources(payload);
        if (payload.status !== "ok") {
            reopenMismatch = false;
            showEmpty(emptyCard(payload));
            return false;
        }
        let model;
        try {
            model = TV.decodeTree(payload);
        } catch (error) {
            showEmpty(emptyCard({ status: "unreadable", tree_path: payload.tree_path, reason: String(error.message || error) }));
            return false;
        }
        state.model = model;
        model.source = payload.source || "guide";
        model.userRoot = payload.user_root || null;
        model.isRooted = typeof payload.is_rooted === "boolean" ? payload.is_rooted : (model.rooted === true);
        model.canEvolve = Boolean(payload.can_evolve);
        model.evoMeta = {
            hasAlignment: Boolean(payload.evo_has_alignment),
            alignedLeaves: Number.isInteger(payload.evo_aligned_leaves) ? payload.evo_aligned_leaves : 0,
            storageAvailable: Boolean(payload.evo_storage_available),
        };
        // Where the threshold slider is, for the cut line of a tree built from the network's scores.
        state.cut = model.threshold && Number.isFinite(model.threshold.current) ? model.threshold.current : null;
        state.colors = null;
        state.evoColors = null;
        state.removed = null;
        state.legendMark = null;
        state.legendRange = null;
        if (TV.resetBranchData) TV.resetBranchData();
        TV.resetFolds();
        // A rooted tree opens rectangular; an unrooted tree, or one that does not say, opens unrooted, unless the
        // caller asked to preserve the active layout and branch-length mode (for example after re-rooting in place).
        // The leaves that are not nodes of the network are left out from the start while the Unmatched leaves button is off.
        const preserve = Boolean(options && options.preserveLayout);
        const wantedKind = preserve ? (options.kind || state.kind) : null;
        const wantedMode = preserve ? (options.mode || state.mode) : "lengths";
        state.kind = wantedKind && TV.LAYOUT_KINDS && TV.LAYOUT_KINDS.includes(wantedKind)
            ? wantedKind
            : TV.defaultLayoutKind(model);
        const requestedMode = wantedMode === "cladogram" ? "cladogram" : "lengths";
        state.removed = leftOutLeaves();
        state.layout = TV.layoutTree(model, state.kind, requestedMode, state.removed);
        state.mode = state.layout.mode;
        TV.minimapChanged();
        state.hover = state.pinned = -1;
        state.matches = new Int32Array(0);
        state.cladeMatches = new Int32Array(0);
        state.current = -1;
        state.selection = TV.emptySelection();
        postedFocus = -1;
        $("search-input").value = "";
        $("search-box").classList.remove("has-text");
        show("tree");
        showUnmatchedControl();
        TV.fitView();
        showLayoutControls();
        showDetails(payload, model);
        showBanner();
        showPinned(-1);
        TV.showLegend();
        // A card of the leaves and nodes the warnings count that is open follows the tree and the source now shown.
        if (reopenMismatch || $("mismatch-card").classList.contains("shown")) TV.showMismatch(true);
        reopenMismatch = false;
        if (TV.evo && TV.evo.onTreeChanged) TV.evo.onTreeChanged(model, payload);
        TV.drawIfSeen();
        TV.loadColors();
        TV.loadSelection();
        return true;
    };

    // Reload the active uploaded tree (for example after persistent rooting changes its topology),
    // preserving the user's current layout kind and phylogram/cladogram branch mode.
    TV.reloadUploadedTree = function (treeId) {
        const id = typeof treeId === "string" && treeId && treeId !== "current"
            ? treeId
            : (state.model && state.model.uploaded && state.model.uploaded.id ? state.model.uploaded.id : undefined);
        const opts = state.model
            ? { preserveLayout: true, kind: state.kind, mode: state.mode }
            : undefined;
        return TV.loadTree("uploaded", id, opts);
    };

    // Ask the Viewer for a tree, and show it: the one named (it keeps the choice), else the one it has kept, else its default
    // (the guide tree when the loaded alignment has one, else the tree of the network's edges).
    TV.loadTree = async function (source, treeId, options) {
        if (loading) return false;
        loading = true;
        show("loading");
        try {
            const params = new URLSearchParams();
            if (typeof source === "string") params.set("source", source);
            if (typeof treeId === "string" && treeId) params.set("tree_id", treeId);
            const query = params.toString() ? "?" + params.toString() : "";
            const response = await fetch("/api/tree/data" + query, { cache: "no-store" });
            if (!response.ok) throw new Error(response.status + " " + response.statusText);
            return TV.applyPayload(await response.json(), options);
        } catch (error) {
            showEmpty(emptyCard({ status: "unreachable", reason: String(error.message || error) }));
            return false;
        } finally {
            loading = false;
        }
    };

    // ---- Search ----------------------------------------------------------------------------------------------

    function showSearch(count) {
        const input = $("search-input");
        $("search-box").classList.toggle("has-text", input.value.length > 0);
        for (const id of ["search-prev", "search-next"]) setDisabled(id, count < 1);
        const label = $("search-count");
        if (!input.value.trim()) label.textContent = "";
        else if (!count) label.textContent = t("No match");
        else if (state.current < 0) label.textContent = t("{count} found", { count: count.toLocaleString() });
        else label.textContent = t("{current} of {count}", { current: (state.current + 1).toLocaleString(), count: count.toLocaleString() });
    }

    function search(value) {
        // What a search finds replaces what the legend marked.
        if (state.legendMark !== null || (state.branchData && state.branchData.customLegendMark !== null)) {
            state.legendMark = null;
            state.legendRange = null;
            if (state.branchData) {
                state.branchData.customLegendMark = null;
                state.branchData.customLegendRange = null;
            }
            TV.refreshLegendMarks();
        }
        const count = TV.runSearch(value);
        if (count) TV.stepMatch(1); else TV.requestDraw();
        showSearch(count);
    }

    function step(delta) {
        const total = state.matches.length + (state.cladeMatches ? state.cladeMatches.length : 0);
        if (TV.stepMatch(delta) >= 0) showSearch(total);
    }

    // ---- Theme -----------------------------------------------------------------------------------------------

    // The head script set the starting theme. The choice is kept as ssn_theme, which the other pages keep too, so
    // that they match.
    function toggleTheme() {
        const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", next);
        try { localStorage.setItem("ssn_theme", next); } catch (error) {}
    }

    // The theme the page was last drawn in: Save an image reads the light theme's colours by switching the theme for an
    // instant and back (tree_image.js), which changes nothing to draw again.
    let drawnTheme = null;
    function showThemeButton() {
        const dark = document.documentElement.getAttribute("data-theme") === "dark";
        if (dark === drawnTheme) return;
        drawnTheme = dark;
        $("theme-toggle-label").textContent = dark ? t("Light Mode") : t("Dark Mode");
        const themeIcon = $("theme-toggle-icon");
        setIcon(themeIcon, dark ? "sun" : "moon");
        // The canvas draws in the theme's colours, read again whenever it changes.
        state.palette = TV.readPalette();
        if ($("support-ramp")) showSupportRamp();
        if (TV.evo && TV.evo.onThemeChanged) TV.evo.onThemeChanged();
        TV.minimapChanged();
        TV.requestDraw();
    }

    // ---- The Viewer's event stream ---------------------------------------------------------------------------

    // Connecting tells the Viewer this page is open (it opens no second one). The first message of a connection is
    // an init message that carries no state (the manifest declares initial_state false), which is how a reconnect is noticed.
    function connectEventStream() {
        const badge = $("connection-status");
        eventSource = new EventSource("/api/events?client=tree");
        eventSource.onopen = () => {
            badge.textContent = t("Connected");
            badge.dataset.state = "connected";
        };
        eventSource.onerror = () => {
            badge.textContent = t("Reconnecting...");
            badge.dataset.state = "reconnecting";
            reconnecting = true;
        };
        eventSource.onmessage = (event) => {
            // A Viewer that came back may hold another alignment: ask again.
            if (reconnecting && /^\{"type":\s*"init"/.test(event.data)) {
                reconnecting = false;
                TV.loadTree();
                return;
            }
            // Only the events that matter here are read: the first message of a connection is the Viewer's whole state,
            // and most of what follows is for other pages.
            const kind = /^\{"type":\s*"(tree_colors_changed|alignment_changed|selection_changed|highlight_row|threshold_changed|tree_evo_progress|tree_evo_done|tree_evo_error|tree_evo_cancelled|tree_evo_feedback)"/.exec(event.data);
            if (!kind) return;
            if (kind[1].startsWith("tree_evo_")) {
                let message = null;
                try { message = JSON.parse(event.data); } catch (error) { return; }
                if (TV.evo && TV.evo.onSseEvent) TV.evo.onSseEvent(kind[1], message);
                return;
            }
            if (kind[1] === "threshold_changed") {
                // The Viewer's threshold slider moved: the cut line goes with it, and nothing else is drawn again.
                let value = null;
                try { value = JSON.parse(event.data).value; } catch (error) { return; }
                if (typeof value === "number" && Number.isFinite(value)) {
                    state.cut = value;
                    if (state.model && state.model.score) TV.requestDraw();
                }
                return;
            }
            if (kind[1] === "alignment_changed") {
                TV.loadTree();
                return;
            }
            if (kind[1] === "selection_changed" || kind[1] === "highlight_row") {
                // What the Viewer makes of this page's own open box is not news: the box draws its selection itself.
                if (kind[1] === "selection_changed" && TV.isOwnGestureEcho(event.data)) return;
                let message = null;
                try { message = JSON.parse(event.data); } catch (error) { return; }
                if (kind[1] === "selection_changed") {
                    selectionEvents++;
                    selectionChanges++;
                    if (Array.isArray(message.indices)) {
                        TV.applySelection(message.indices);
                        loadConnected();
                    }
                } else {
                    selectionEvents++;
                    TV.applyFocus(message.index);
                }
                return;
            }
            let version = null;
            try { version = JSON.parse(event.data).version; } catch (error) {}
            if (!state.colors || state.colors.version !== version) TV.loadColors();
        };
    }

    // ---- Zoom level HUD --------------------------------------------------------------------------------------

    function formatZoom(value) {
        if (!Number.isFinite(value) || value <= 0) return "100";
        if (value >= 10) return String(Math.round(value));
        if (value >= 1) return String(Math.round(value * 10) / 10);
        return String(Math.max(0.01, Math.round(value * 100) / 100));
    }

    function zoomStep(value) {
        if (value >= 10) return "10";
        if (value >= 1) return "1";
        return "0.1";
    }

    // Keep the bottom-left zoom spinbox(es) aligned below the scale bar and synced with the current view:
    // rectangular shows two axes (X horizontal fit %, Y vertical leaf-resolution % where 100% = 4 px/leaf);
    // circular and unrooted show a single uniform zoom %.
    TV.syncZoomControls = function () {
        const hud = $("zoom-hud");
        if (!hud) return;
        if (!state.model || !state.layout || !state.view) {
            hud.hidden = true;
            return;
        }
        hud.hidden = false;
        hud.style.left = Math.max(12, (state.scaleBarX || 20) - 8) + "px";
        const z = TV.zoomPercent();
        const lim = TV.limits();
        const ref = TV.zoomReference();
        const uniform = z.uniform;
        const xAxis = $("zoom-x-axis");
        const yField = $("zoom-y-field");
        const xInput = $("zoom-x");
        const yInput = $("zoom-y");
        xAxis.hidden = uniform;
        yField.hidden = uniform;
        if (uniform) {
            xInput.title = t("Zoom level (100% resolves every leaf; labels appear at 300%)");
            xInput.setAttribute("aria-label", t("Zoom level"));
        } else {
            xInput.title = t("Horizontal zoom (100% fits the tree width)");
            xInput.setAttribute("aria-label", t("Horizontal zoom"));
        }
        const xMin = Math.max(0.01, (lim.sxMin / ref.x) * 100);
        const xMax = Math.max(xMin, (lim.sxMax / ref.x) * 100);
        xInput.min = formatZoom(xMin);
        xInput.max = formatZoom(xMax);
        if (document.activeElement !== xInput) {
            xInput.step = zoomStep(z.x);
            xInput.value = formatZoom(z.x);
        }
        if (!uniform) {
            const yMin = Math.max(0.01, (lim.syMin / ref.y) * 100);
            const yMax = Math.max(yMin, (lim.syMax / ref.y) * 100);
            yInput.min = formatZoom(yMin);
            yInput.max = formatZoom(yMax);
            if (document.activeElement !== yInput) {
                yInput.step = zoomStep(z.y);
                yInput.value = formatZoom(z.y);
            }
        }
    };

    function applyZoomInput(axis, commit) {
        if (!state.layout || !state.view) return;
        const input = axis === "y" ? $("zoom-y") : $("zoom-x");
        const raw = Number(input.value);
        if (Number.isFinite(raw) && raw > 0) {
            if (state.layout.uniform) TV.setZoomPercent(raw, raw);
            else if (axis === "y") TV.setZoomPercent(null, raw);
            else TV.setZoomPercent(raw, null);
        }
        if (commit) {
            const z = TV.zoomPercent();
            const actual = axis === "y" && !z.uniform ? z.y : z.x;
            input.step = zoomStep(actual);
            input.value = formatZoom(actual);
        }
    }

    function attachZoomControls() {
        for (const [id, axis] of [["zoom-x", "x"], ["zoom-y", "y"]]) {
            const input = $(id);
            if (!input) continue;
            // Stepper clicks and arrow keys (empty or replacement inputType) update live; typed digits commit on Enter/blur.
            input.addEventListener("input", (event) => {
                if (!event.inputType || event.inputType === "insertReplacementText") applyZoomInput(axis, false);
            });
            input.addEventListener("change", () => applyZoomInput(axis, true));
            input.addEventListener("keydown", (event) => {
                if (event.key === "Enter") {
                    event.preventDefault();
                    applyZoomInput(axis, true);
                } else if (event.key === "Escape") {
                    event.preventDefault();
                    input.blur();
                    TV.syncZoomControls();
                    TV.canvas.focus();
                }
            });
        }
    }

    // ---- Start -----------------------------------------------------------------------------------------------

    // Copy text to the clipboard from a button whose label is a span: the result is said through the status line and shown in
    // the label for a moment, which then goes back to the words it had (kept in data-label; each button has its own timer).
    const copyTimers = new WeakMap();
    TV.copyText = function (text, button) {
        const label = button.querySelector("span");
        if (label.dataset.label === undefined) label.dataset.label = label.textContent;
        const show = (words) => {
            label.textContent = words;
            TV.say(words);
            clearTimeout(copyTimers.get(button));
            copyTimers.set(button, setTimeout(() => { label.textContent = label.dataset.label; }, 1500));
        };
        const failed = () => show(t("Could not copy"));
        if (!navigator.clipboard || !navigator.clipboard.writeText) {
            failed();
            return;
        }
        // writeText can also throw at once (a page without the permission).
        try { navigator.clipboard.writeText(text).then(() => show(t("Copied")), failed); } catch (error) { failed(); }
    };

    function copyPath() {
        TV.copyText($("empty-path").textContent, $("empty-copy"));
    }

    document.addEventListener("DOMContentLoaded", () => {
        // What the page was served with, in the Viewer's language, which a tree that has other words puts back.
        retryLabel = $("empty-retry").querySelector("span").textContent;
        supportWords.heading = $("support-title").textContent;
        supportWords.note = $("support-note").textContent;
        supportWords.tip = $("support-btn").title;
        TV.canvas = $("tree-canvas");
        state.palette = TV.readPalette();
        TV.attachNavigation(TV.canvas, { tooltip: $("tooltip"), onPin: pinChanged });
        showSupportRamp();
        showHints();
        // A key pressed on a drawing that a click focused shows its focus ring from then on, and the keys' hint with it.
        for (const type of ["focus", "blur", "keydown"]) TV.canvas.addEventListener(type, showHints);
        show("loading");

        TV.attachMinimap($("minimap"));
        $("fit-btn").addEventListener("click", () => TV.fitView());
        $("source-select").addEventListener("change", (event) => chooseSource(event.target.value));
        $("layout-select").addEventListener("change", (event) => chooseLayout(event.target.value, state.mode));
        $("phylogram-btn").addEventListener("click", () => chooseLayout(state.kind, "lengths"));
        $("cladogram-btn").addEventListener("click", () => chooseLayout(state.kind, "cladogram"));
        $("unfold-btn").addEventListener("click", () => TV.openAll());
        $("support-btn").addEventListener("click", () => {
            state.showSupport = !state.showSupport;
            showSupportControl(true);
            TV.requestDraw();
        });
        if ($("support-slot-select")) {
            $("support-slot-select").addEventListener("change", (event) => {
                if (!state.branchData) return;
                state.branchData.supportSlot = Number(event.target.value);
                showSupportControl(true);
                if (TV.renderDataCard) TV.renderDataCard();
                TV.requestDraw();
            });
        }
        $("data-btn").addEventListener("click", () => {
            if ($("data-card").classList.contains("shown")) {
                TV.closeCard("data-card", true);
                return;
            }
            TV.openDataCard($("data-btn"));
        });
        $("manage-trees-btn").addEventListener("click", () => {
            if ($("manage-trees-card").classList.contains("shown")) {
                TV.closeCard("manage-trees-card", true);
                return;
            }
            TV.openManageTrees($("manage-trees-btn"));
        });
        $("overview-btn").addEventListener("click", () => {
            overviewOn = !overviewOn;
            $("overview-btn").setAttribute("aria-pressed", String(overviewOn));
            $("minimap").hidden = !overviewOn;
            TV.placeScaleBar();
            TV.requestDraw();
        });
        attachZoomControls();
        // The choice holds for every tree the page shows until it closes.
        $("unmatched-btn").addEventListener("click", () => {
            state.showUnmatched = !state.showUnmatched;
            $("unmatched-btn").setAttribute("aria-pressed", String(state.showUnmatched));
            applyLeftOut();
        });
        $("details-btn").addEventListener("click", () => {
            if ($("details").classList.contains("shown")) {
                TV.closeCard("details", true);
                return;
            }
            TV.openDetails($("details-btn"));
        });
        $("image-btn").addEventListener("click", () => {
            if ($("image-card").classList.contains("shown")) {
                TV.closeCard("image-card", true);
                return;
            }
            TV.openImageCard($("image-btn"));
        });
        for (const id of CARDS) new MutationObserver(syncCardButtons).observe($(id), { attributes: true, attributeFilter: ["class"] });
        attachBanner();
        const treeNoteClose = $("tree-note-close");
        if (treeNoteClose) treeNoteClose.addEventListener("click", dismissTreeNote);
        $("mismatch-btn").addEventListener("click", () => TV.showMismatch(!$("mismatch-card").classList.contains("shown"), $("mismatch-btn")));
        $("open-tree-btn").addEventListener("click", () => TV.chooseFile());
        $("legend-toggle").addEventListener("click", () => TV.toggleLegend());
        $("empty-retry").addEventListener("click", () => TV.loadTree());
        $("empty-copy").addEventListener("click", copyPath);
        $("search-prev").addEventListener("click", () => step(-1));
        $("search-next").addEventListener("click", () => step(1));
        $("search-clear").addEventListener("click", () => {
            $("search-input").value = "";
            search("");
            $("search-input").focus();
        });
        // Typing searches a moment after the last key. While an input method composes a word (pinyin, kana), what is in
        // the box is not the word yet: the search waits for the composition to end, and the keys that confirm or cancel
        // the composition (Enter, Esc) are the input method's, not the search's.
        const searchSoon = (value) => {
            clearTimeout(searchTimer);
            searchTimer = setTimeout(() => search(value), 150);
        };
        $("search-input").addEventListener("input", (event) => {
            const value = event.target.value;
            $("search-box").classList.toggle("has-text", value.length > 0);
            if (event.isComposing) {
                clearTimeout(searchTimer);
                return;
            }
            searchSoon(value);
        });
        $("search-input").addEventListener("compositionend", (event) => searchSoon(event.target.value));
        $("search-input").addEventListener("keydown", (event) => {
            if (event.isComposing || event.keyCode === 229) return;
            if (event.key === "Enter") {
                event.preventDefault();
                clearTimeout(searchTimer);
                if (state.query !== event.target.value.trim()) search(event.target.value); else step(event.shiftKey ? -1 : 1);
            } else if (event.key === "Escape") {
                event.preventDefault();
                event.target.value = "";
                search("");
                TV.canvas.focus();
            }
        });
        // Esc closes the card that is open. A card is the newer thing on the page, so it goes before what Esc does on the
        // drawing (let the pinned node go), which waits for the next Esc; a drag or a box in progress, the search box and the
        // legend's bars keep their own Esc (they mark the event handled).
        document.addEventListener("keydown", (event) => {
            if (event.key !== "Escape" || event.isComposing || event.defaultPrevented) return;
            const id = TV.openCardId();
            if (!id) return;
            event.preventDefault();
            TV.closeCard(id, true);
        });
        document.addEventListener("keydown", (event) => {
            if (event.key === "/" && !event.ctrlKey && !event.metaKey && !event.altKey && !isOff($("search-input"))
                && !["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) {
                event.preventDefault();
                $("search-input").focus();
            }
        });

        showThemeButton();
        $("theme-toggle-btn").addEventListener("click", toggleTheme);
        new MutationObserver(showThemeButton).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
        // Until a theme is chosen the system's is the page's (unless seeded by desktop APPEARANCE_MODE), and follows the system as it changes.
        window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (event) => {
            let chosen = null;
            try { chosen = localStorage.getItem("ssn_theme"); } catch (error) {}
            if (chosen === "dark" || chosen === "light") return;
            const seed = document.querySelector('meta[name="ssn-default-theme"]');
            const seeded = seed ? seed.getAttribute("content") : null;
            if (seeded === "dark" || seeded === "light") return;
            document.documentElement.setAttribute("data-theme", event.matches ? "dark" : "light");
        });
        // A choice made on another page while this one is open applies here at once.
        window.addEventListener("storage", (event) => {
            if (event.key === "ssn_theme" && (event.newValue === "dark" || event.newValue === "light")) {
                document.documentElement.setAttribute("data-theme", event.newValue);
            }
        });

        new ResizeObserver(() => {
            TV.placeScaleBar();
            if (!state.layout) return;
            if (state.fitted) TV.fitView(); else TV.requestDraw();
        }).observe($("stage"));

        connectEventStream();
        TV.loadTree();
    });
})(window.TreeView);
