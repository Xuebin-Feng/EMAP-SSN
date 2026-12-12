/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Opening a tree in Tree View: a file chosen in the Tree list, dropped on the page, or pasted with Ctrl+V when no field
 * has the focus. The page reads the text with the reader copied from Cladewise (tree_read.js and its two companions: Newick,
 * NEXUS, PhyloXML, NeXML and JSON), asks which tree when a file holds several, and sends the tree to the Viewer
 * (/api/tree/upload, the tree_upload action), which checks everything, matches the leaves to the network's nodes by full
 * sequence name, and keeps the tree for the session. What it answers is drawn as any other tree, and the Details panel,
 * which says how the leaves matched, is shown. A tree none of whose leaves is a node of the network is not drawn: a card
 * shows a few names of the tree beside a few headers of the network instead.
 *
 * The Viewer sends facts, never sentences: a note on a refusal, counts on a match. Every word shown is written here, through
 * t(). A name, a header or the file's own words are shown as text, never as markup.
 */
window.TreeView = window.TreeView || {};

(function (TV) {
    "use strict";

    const state = TV.state;
    const $ = (id) => document.getElementById(id);
    // A file of several trees that is waiting for a choice: { reader, source }.
    let pending = null;
    // How many openings were begun, so that a slow one an newer one has overtaken is dropped.
    let openings = 0;
    // The most names the box of unmatched leaves lists (the copy has them all).
    const LISTED = 5000;
    // How long the last opening took, in milliseconds: reading the text, the Viewer's answer, and the first frame.
    TV.lastOpening = null;

    // ---- What a refusal says -----------------------------------------------------------------------------------

    // One sentence for the note the Viewer gives when it does not take a tree.
    function refusalText(note, detail) {
        detail = detail || {};
        switch (note) {
            case "bad_request": return t("The Viewer could not read the request.");
            case "too_large": return t("The tree is too large for the Viewer to take in one request.");
            case "no_leaves": return t("The tree has no leaves.");
            case "too_few_leaves": return t("The tree has fewer than two leaves, so there is nothing to draw.");
            case "too_many_leaves": return t("The tree has more than {limit} leaves, which is more than Tree View takes.", { limit: Number(detail.limit).toLocaleString() });
            case "bad_labels": return t("The names of the leaves are not text.");
            case "empty_label": return t("A leaf has no name.");
            case "label_too_long": return t("A name is longer than {limit} characters.", { limit: Number(detail.limit).toLocaleString() });
            case "duplicate_label": return t("Two leaves are called {label}. A name must name one leaf, so that it can be matched to one node of the network.", { label: String(detail.label) });
            case "bad_arrays": return t("The tree's numbers are not in a form the Viewer accepts.");
            case "size_mismatch": return t("The tree's lists do not have one entry for each node.");
            case "too_many_nodes": return t("The tree has more nodes than Tree View takes.");
            case "not_post_order": return t("The tree's nodes do not form one tree: a node's parent must come after it, and the last node must be the root.");
            case "leaf_count_mismatch": return t("The number of names does not match the number of leaves of the tree.");
            case "bad_length": return t("A branch length is not a finite number of 0 or more.");
            case "bad_support": return t("A support value is not a percentage from 0 to 100.");
            case "bad_rooted": return t("What the tree says of its rooting is not in a form the Viewer accepts.");
            case "bad_text": return t("A name or a note of the file is not text the Viewer accepts.");
            case "bad_warnings": return t("The notes the reader made are not in a form the Viewer accepts.");
            case "bad_clade_names": return t("The names of the clades are not in a form the Viewer accepts.");
            case "bad_support_sets": return t("The support values of the tree are not in a form the Viewer accepts.");
            case "bad_attributes": return t("The node annotations of the tree are not in a form the Viewer accepts.");
            case "bad_node_colors": return t("The node colours of the tree are not in a form the Viewer accepts.");
            case "too_many_trees": return t("At most {limit} uploaded trees can be saved for one layout cache. Delete an older tree in Saved trees first.", { limit: Number(detail.limit || 100).toLocaleString() });
            default: return t("The Viewer did not take the tree: {note}", { note: String(note) });
        }
    }
    TV.refusalText = refusalText;

    // The card for a text that is no tree the reader takes (reason: the reader's own words, with the line and column).
    function errorCard(source, reason) {
        pending = null;
        TV.showCard({
            title: t("This is not a tree Tree View can read"),
            body: t("{name} could not be opened.", { name: source.name }),
            more: reason,
            open: t("Open another file"),
            retry: t("Back to the tree"),
        });
    }

    function refusalCard(source, result) {
        pending = null;
        TV.showCard({
            title: t("The Viewer did not take this tree"),
            body: t("{name} was read, but: {reason}", { name: source.name, reason: refusalText(result.note, result.detail) }),
            open: t("Open another file"),
            retry: t("Back to the tree"),
        });
    }

    // ---- The leaves that matched no node ----------------------------------------------------------------------

    // The names of the leaves that are no node of the network, in the tree's order.
    function unmatchedNames(model) {
        const names = [];
        for (let leaf = 0; leaf < model.leafCount; leaf++) if (model.viewerNode[leaf] < 0) names.push(model.labels[leaf]);
        return names;
    }

    // A list of short texts (a name each) in a column, in the page's monospace.
    function listOf(items) {
        const list = document.createElement("ul");
        for (const item of items) {
            const entry = document.createElement("li");
            entry.textContent = item;
            list.appendChild(entry);
        }
        return list;
    }

    // The leaves of an opened tree that matched no node of the network, as a list to copy, at the end of what the Details
    // panel says of how the tree fits (nothing when every leaf matched).
    TV.addUnmatchedList = function (panel, model) {
        const names = unmatchedNames(model);
        if (names.length) mismatchList(panel, t("Leaves that are not in the network"), names);
    };

    // ---- The leaves and nodes the banner's warnings count ----------------------------------------------------------

    // How many answers were asked of the Viewer, so that an answer to an older question (another source, or a card closed
    // and opened again) is not used.
    let mismatchAsks = 0;

    // One list of the card: a heading with the count, the names in a box (the first LISTED, then how many more) and a
    // button that copies every name.
    function mismatchList(panel, heading, names) {
        const subtitle = document.createElement("div");
        subtitle.className = "group-title";
        subtitle.textContent = heading;
        const box = document.createElement("textarea");
        box.readOnly = true;
        box.setAttribute("aria-label", heading);
        box.value = names.slice(0, LISTED).join("\n") + (names.length > LISTED ? "\n" + t("... and {count} more", { count: (names.length - LISTED).toLocaleString() }) : "");
        const copy = document.createElement("button");
        copy.type = "button";
        copy.className = "btn mismatch-copy";
        copy.appendChild(TV.icon("copy"));
        const label = document.createElement("span");
        label.textContent = t("Copy the list");
        copy.appendChild(label);
        copy.addEventListener("click", () => TV.copyText(names.join("\n"), copy));
        panel.append(subtitle, box, copy);
    }

    // The heading of each list the Viewer answers, with its count.
    function mismatchHeading(code, count) {
        const values = { count: count.toLocaleString() };
        switch (code) {
            case "leaves_not_in_network": return t("Leaves that are not in the network: {count}", values);
            case "network_nodes_not_in_tree": return t("Nodes of the network that are not in the tree: {count}", values);
            case "leaves_not_in_alignment": return t("Leaves whose sequence is not in the loaded alignment: {count}", values);
            default: return t("Leaves whose name reaches a node that another leaf has too, left unmatched: {count}", values);
        }
    }

    // Fill the card: its heading and close button, then a list for each warning the banner has that names leaves or
    // nodes. answer is what the Viewer sent, or null when it could not be asked.
    function fillMismatch(panel, answer) {
        panel.replaceChildren();
        panel.appendChild(TV.cardHead("mismatch-card", t("The leaves and nodes the warnings count")));
        if (!answer) {
            const note = document.createElement("p");
            note.className = "note";
            note.textContent = t("The Viewer could not list them.");
            panel.appendChild(note);
            return;
        }
        const warned = new Set(state.model.warnings.map((warning) => warning.code));
        for (const code of ["leaves_not_in_network", "network_nodes_not_in_tree", "leaves_not_in_alignment", "ambiguous_names"]) {
            const found = answer[code];
            if (warned.has(code) && found && found.count) mismatchList(panel, mismatchHeading(code, found.count), found.names);
        }
    }

    // Ask the Viewer which leaves and nodes the warnings of the tree now shown count, and show them in the card.
    async function loadMismatch() {
        const panel = $("mismatch-card");
        const ask = ++mismatchAsks;
        const source = state.model.source;
        fillMismatch(panel, { });
        let answer = null;
        try {
            const response = await fetch("/api/tree/mismatch?source=" + encodeURIComponent(source), { cache: "no-store" });
            if (response.ok) answer = await response.json();
        } catch (error) {
            answer = null;
        }
        if (ask !== mismatchAsks || !panel.classList.contains("shown")) return;
        fillMismatch(panel, answer);
    }

    // Show the card of the leaves and nodes the banner's warnings count, or take it away. Showing it (again, after the tree
    // or the source changed) asks the Viewer; the card closes the other cards, and the button says whether it is open.
    TV.showMismatch = function (on, opener) {
        const panel = $("mismatch-card"), button = $("mismatch-btn");
        const open = on && state.model && !button.hidden;
        button.setAttribute("aria-expanded", String(Boolean(open)));
        if (!open) {
            mismatchAsks++;
            panel.classList.remove("shown");
            return;
        }
        $("details").classList.remove("shown");
        $("image-card").classList.remove("shown");
        if ($("data-card")) $("data-card").classList.remove("shown");
        if ($("manage-trees-card")) $("manage-trees-card").classList.remove("shown");
        TV.openCard("mismatch-card", opener);
        loadMismatch();
    };

    // The card for a tree none of whose leaves is a node of the network: it is not drawn, and a few names of the tree stand
    // beside a few headers of the network, so that what a program did to the names (IQ-TREE writes a space as _, for one) shows.
    TV.noMatchCard = function (payload) {
        const match = payload.match || {};
        const info = payload.uploaded || {};
        return {
            title: t("No leaf of this tree is a node of the network"),
            body: t("None of the {leaves} leaves of {file} has the full name of a node of this network, so there is nothing to show beside it. A leaf matches when its name is the node's whole header, or becomes it under the rules the Viewer writes headers by.", {
                leaves: Number(match.leaves || 0).toLocaleString(), file: info.file || "",
            }),
            build(container) {
                const lists = document.createElement("div");
                lists.className = "report-lists";
                const left = document.createElement("div");
                const leftTitle = document.createElement("h3");
                leftTitle.textContent = t("Names in the tree");
                left.append(leftTitle, listOf(match.tree_examples || []));
                const right = document.createElement("div");
                const rightTitle = document.createElement("h3");
                rightTitle.textContent = t("Headers in the network");
                right.append(rightTitle, listOf(match.network_examples || []));
                lists.append(left, right);
                container.appendChild(lists);
            },
            more: t("Open a tree whose leaves carry the network's full headers, or compare the two lists: a tree program may have changed the names."),
            open: t("Open another tree file"),
        };
    };

    // ---- Opening -----------------------------------------------------------------------------------------------

    const NUMBER_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
    const RANGE_RE = /^[{\[]\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*[}\]]$/;
    const FLOAT32_MAX = 3.4028234663852886e+38;
    const MAX_ATTRIBUTES = 64;
    const MAX_ATTR_KEY = 64;
    const MAX_ATTR_VALUE = 300;
    const MAX_ATTR_CATEGORIES = 256;

    function base64Of(typed) {
        const bytes = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
        let text = "";
        const piece = 0x8000;
        for (let at = 0; at < bytes.length; at += piece) text += String.fromCharCode.apply(null, bytes.subarray(at, at + piece));
        return btoa(text);
    }

    function cleanLine(text, limit) {
        return String(text).replace(/[\x00-\x1f\s]+/g, " ").trim().slice(0, limit);
    }

    // Pack tree.supportSets into columnar binary records: every slot keeps its exact Float32Array (NaN for missing),
    // its scale (100 for 0..1, 1 for 0..100, null for non-percentage) and its rounded Int8Array percentage.
    function packSupportSets(tree) {
        if (!tree.supportSets || !tree.supportSets.length) return [];
        return tree.supportSets.map((set) => ({
            name: cleanLine(set.name || "", 60),
            scale: set.scale === 1 || set.scale === 100 ? set.scale : null,
            raw: base64Of(set.raw),
            support: base64Of(set.support),
        }));
    }

    // Infer the column type of each annotation key across all nodes (number, range, category or text) and pack it as
    // dense or sparse binary arrays so large trees (up to 250,000 leaves) stay compact and fast.
    function packAttributes(tree) {
        if (!tree.annotations || !tree.annotations.size) return [];
        const nodeCount = tree.nodeCount;
        const columns = new Map();
        const orderedNodes = Array.from(tree.annotations.keys()).sort((a, b) => a - b);
        for (const node of orderedNodes) {
            const list = tree.annotations.get(node);
            const seenOnNode = new Set();
            for (let i = 0; i + 1 < list.length; i += 2) {
                const key = cleanLine(list[i], MAX_ATTR_KEY);
                const value = cleanLine(list[i + 1], MAX_ATTR_VALUE);
                if (!key || !value || seenOnNode.has(key)) continue;
                seenOnNode.add(key);
                let column = columns.get(key);
                if (!column) columns.set(key, column = { key, order: columns.size, nodes: [], values: [] });
                column.nodes.push(node);
                column.values.push(value);
            }
        }
        let entries = Array.from(columns.values());
        if (entries.length > MAX_ATTRIBUTES) {
            entries.sort((a, b) => b.nodes.length - a.nodes.length || a.order - b.order);
            entries = entries.slice(0, MAX_ATTRIBUTES).sort((a, b) => a.order - b.order);
        }
        const packed = [];
        for (const entry of entries) {
            const count = entry.nodes.length;
            const dense = count * 4 >= nodeCount;
            // 1. Continuous numeric?
            let allNumbers = true;
            for (let i = 0; i < count; i++) {
                const text = entry.values[i];
                if (!NUMBER_RE.test(text)) { allNumbers = false; break; }
                const n = Number(text);
                if (!Number.isFinite(n) || Math.abs(n) > FLOAT32_MAX) { allNumbers = false; break; }
            }
            if (allNumbers) {
                if (dense) {
                    const values = new Float32Array(nodeCount).fill(NaN);
                    for (let i = 0; i < count; i++) values[entry.nodes[i]] = Number(entry.values[i]);
                    packed.push({ key: entry.key, kind: "number", encoding: "dense", values: base64Of(values) });
                } else {
                    const nodes = Int32Array.from(entry.nodes);
                    const values = Float32Array.from(entry.values, Number);
                    packed.push({ key: entry.key, kind: "number", encoding: "sparse", nodes: base64Of(nodes), values: base64Of(values) });
                }
                continue;
            }
            // 2. Numeric interval {low,high} or [low,high]?
            let allRanges = true;
            const lows = new Array(count);
            const highs = new Array(count);
            for (let i = 0; i < count; i++) {
                const match = RANGE_RE.exec(entry.values[i]);
                if (!match) { allRanges = false; break; }
                const a = Number(match[1]);
                const b = Number(match[2]);
                if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > FLOAT32_MAX || Math.abs(b) > FLOAT32_MAX) {
                    allRanges = false;
                    break;
                }
                lows[i] = Math.min(a, b);
                highs[i] = Math.max(a, b);
            }
            if (allRanges) {
                if (dense) {
                    const low = new Float32Array(nodeCount).fill(NaN);
                    const high = new Float32Array(nodeCount).fill(NaN);
                    for (let i = 0; i < count; i++) {
                        low[entry.nodes[i]] = lows[i];
                        high[entry.nodes[i]] = highs[i];
                    }
                    packed.push({ key: entry.key, kind: "range", encoding: "dense", low: base64Of(low), high: base64Of(high) });
                } else {
                    const nodes = Int32Array.from(entry.nodes);
                    packed.push({
                        key: entry.key, kind: "range", encoding: "sparse",
                        nodes: base64Of(nodes), low: base64Of(Float32Array.from(lows)), high: base64Of(Float32Array.from(highs)),
                    });
                }
                continue;
            }
            // 3. Low-cardinality categorical?
            const distinct = new Set();
            let tooMany = false;
            for (let i = 0; i < count; i++) {
                distinct.add(entry.values[i]);
                if (distinct.size > MAX_ATTR_CATEGORIES) { tooMany = true; break; }
            }
            if (!tooMany && (distinct.size <= 16 || distinct.size <= count * 0.5)) {
                const categories = Array.from(distinct).sort();
                const codeOf = new Map(categories.map((cat, idx) => [cat, idx]));
                if (dense) {
                    const codes = new Int16Array(nodeCount).fill(-1);
                    for (let i = 0; i < count; i++) codes[entry.nodes[i]] = codeOf.get(entry.values[i]);
                    packed.push({ key: entry.key, kind: "category", encoding: "dense", categories, codes: base64Of(codes) });
                } else {
                    const nodes = Int32Array.from(entry.nodes);
                    const codes = new Int16Array(count);
                    for (let i = 0; i < count; i++) codes[i] = codeOf.get(entry.values[i]);
                    packed.push({ key: entry.key, kind: "category", encoding: "sparse", categories, nodes: base64Of(nodes), codes: base64Of(codes) });
                }
                continue;
            }
            // 4. Free-form text (sparse).
            packed.push({
                key: entry.key, kind: "text", encoding: "sparse",
                nodes: base64Of(Int32Array.from(entry.nodes)), values: entry.values,
            });
        }
        return packed;
    }

    // Pack embedded FigTree / PhyloXML node colours as sparse node indices + 3 RGB bytes per node.
    function packNodeColors(tree) {
        if (!tree.nodeColors || !tree.nodeColors.size) return null;
        const sorted = Array.from(tree.nodeColors.keys()).sort((a, b) => a - b);
        const nodes = Int32Array.from(sorted);
        const rgb = new Uint8Array(sorted.length * 3);
        for (let i = 0; i < sorted.length; i++) {
            const [r, g, b] = tree.nodeColors.get(sorted[i]);
            rgb[i * 3] = Math.min(255, Math.max(0, Math.round(r)));
            rgb[i * 3 + 1] = Math.min(255, Math.max(0, Math.round(g)));
            rgb[i * 3 + 2] = Math.min(255, Math.max(0, Math.round(b)));
        }
        return { nodes: base64Of(nodes), rgb: base64Of(rgb) };
    }

    // What the Viewer is sent for a tree the reader made: the arrays of the nodes in post-order (as the base64 of their
    // bytes), the leaves' names, and all branch/node data the file carried. A branch with a negative length is drawn with 0.
    function bodyOf(tree, reader, source) {
        const length = new Float32Array(tree.length);
        for (let i = 0; i < length.length; i++) if (length[i] < 0) length[i] = 0;
        const names = {};
        if (tree.cladeNames) tree.cladeNames.forEach((name, node) => { names[node] = name; });
        const supportSets = packSupportSets(tree);
        const primarySet = (tree.supportSets || []).find((set) => set.scale !== null) || (tree.supportSets && tree.supportSets[0]) || null;
        return {
            name: source.name,
            format: reader.format,
            tree_name: tree.name || "",
            labels: tree.labels,
            parent: base64Of(tree.parent),
            length: base64Of(length),
            support: base64Of(tree.support),
            support_sets: supportSets,
            rooted: tree.rooted === true ? true : tree.rooted === false ? false : null,
            root_stated: !!tree.rootStated,
            has_lengths: !!tree.hasLengths,
            support_name: primarySet ? primarySet.name || "" : "",
            dialects: tree.dialects || [],
            clade_names: names,
            attributes: packAttributes(tree),
            node_colors: packNodeColors(tree),
            warnings: (tree.warnings || []).map((warning) => (warning.count === undefined ? { code: warning.code } : { code: warning.code, count: warning.count })),
        };
    }
    TV.bodyOf = bodyOf;

    // Send tree `index` of `reader` (read from `source`: { name, size, pasted }) to the Viewer, and draw what it answers: the
    // tree, with the card of the match; or the card that says why not. Resolves to whether a tree is drawn.
    TV.sendTree = async function (reader, source, index) {
        const opening = ++openings;
        const started = performance.now();
        pending = null;
        TV.show("loading");
        // Let the page say it is working before it does.
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (opening !== openings) return false;
        let body;
        try {
            body = bodyOf(reader.tree(index), reader, source);
        } catch (error) {
            errorCard(source, String(error.message || error));
            return false;
        }
        const read = performance.now();
        let result;
        try {
            const response = await fetch("/api/tree/upload", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });
            if (!response.ok) throw new Error(response.status + " " + response.statusText);
            result = await response.json();
        } catch (error) {
            if (opening !== openings) return false;
            TV.showCard({
                title: t("Tree View could not reach the Viewer"),
                body: t("The Viewer did not answer: {reason}", { reason: String(error.message || error) }),
                more: t("Check that the Viewer is still running, and press Back to the tree."),
                retry: t("Back to the tree"),
            });
            return false;
        }
        if (opening !== openings) return false;
        const answered = performance.now();
        if (!result.ok) {
            refusalCard(source, result);
            return false;
        }
        const shown = TV.applyPayload(result.state);
        // The Details panel says how the leaves matched: it opens after an opening, not at every load.
        if (shown) TV.openDetails();
        TV.lastOpening = { read: read - started, answered: answered - read, drawn: performance.now() - answered };
        return shown;
    };

    // The trees of a file of several, for a list to choose from.
    function choiceLabels(reader) {
        return reader.entries.map((entry, index) => (index + 1).toLocaleString() + ". " + (entry.name || t("Tree {number}", { number: index + 1 })));
    }

    // Open the tree text of `source` ({ name, size, pasted }): read what trees it holds, and send the tree, or ask which of
    // several. Resolves to whether a tree is drawn.
    TV.openText = async function (text, source) {
        const opening = ++openings;
        TV.show("loading");
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (opening !== openings) return false;
        let reader;
        try {
            if (text.length > TV.MAX_FILE_BYTES) throw new Error(t("The tree text is larger than {size} MB.", { size: TV.MAX_FILE_BYTES / (1024 * 1024) }));
            reader = TV.readTreeText(text);
        } catch (error) {
            errorCard(source, String(error.message || error));
            return false;
        }
        if (reader.entries.length > 1) {
            pending = { reader, source };
            TV.showCard({
                title: t("Choose a tree"),
                body: t("{name} holds {count} trees.", { name: source.name, count: reader.entries.length.toLocaleString() }),
                choices: choiceLabels(reader),
                open: t("Open this tree"),
                more: t("Double-click a tree, or press Enter, to open it."),
                retry: t("Back to the tree"),
            });
            return false;
        }
        return TV.sendTree(reader, source, 0);
    };

    // Open a file (a File of the page's file chooser or of a drop).
    TV.openFile = async function (file) {
        const source = { name: file.name, size: file.size, pasted: false };
        if (file.size > TV.MAX_FILE_BYTES) {
            ++openings;
            errorCard(source, t("The file is larger than {size} MB.", { size: TV.MAX_FILE_BYTES / (1024 * 1024) }));
            return false;
        }
        let text;
        try {
            text = await file.text();
        } catch (error) {
            ++openings;
            errorCard(source, t("The file could not be read: {reason}", { reason: String(error.message || error) }));
            return false;
        }
        return TV.openText(text, source);
    };

    TV.chooseFile = function () {
        $("file-input").click();
    };

    // The tree the card's list has chosen.
    function openChosen() {
        if (!pending) return;
        const index = Number($("empty-choice").value);
        if (Number.isInteger(index) && index >= 0) TV.sendTree(pending.reader, pending.source, index);
    }

    // Whether an element takes typed text, so that a paste into it is the field's and not a tree.
    function takesText(element) {
        if (!element || element.nodeType !== 1) return false;
        if (element.isContentEditable || element.tagName === "TEXTAREA" || element.tagName === "SELECT") return true;
        if (element.tagName !== "INPUT") return false;
        return !["checkbox", "radio", "color", "range", "button", "submit", "reset", "file", "image"].includes(element.type);
    }
    TV.takesText = takesText;

    document.addEventListener("DOMContentLoaded", () => {
        $("empty-open").addEventListener("click", () => {
            if (!$("empty-choice").hidden && pending) openChosen(); else TV.chooseFile();
        });
        $("empty-choice").addEventListener("dblclick", openChosen);
        $("empty-choice").addEventListener("keydown", (event) => {
            if (event.key === "Enter") {
                event.preventDefault();
                openChosen();
            }
        });
        $("file-input").addEventListener("change", (event) => {
            const file = event.target.files[0];
            event.target.value = "";
            if (file) TV.openFile(file);
        });

        // A file dropped anywhere on the page.
        let dragging = 0;
        const hasFiles = (event) => !!event.dataTransfer && Array.from(event.dataTransfer.types || []).includes("Files");
        document.addEventListener("dragenter", (event) => {
            if (!hasFiles(event)) return;
            event.preventDefault();
            dragging++;
            document.body.classList.add("dropping");
        });
        document.addEventListener("dragover", (event) => {
            if (!hasFiles(event)) return;
            event.preventDefault();
            event.dataTransfer.dropEffect = "copy";
        });
        document.addEventListener("dragleave", (event) => {
            if (!hasFiles(event)) return;
            dragging = Math.max(0, dragging - 1);
            if (!dragging) document.body.classList.remove("dropping");
        });
        document.addEventListener("drop", (event) => {
            if (!hasFiles(event)) return;
            event.preventDefault();
            dragging = 0;
            document.body.classList.remove("dropping");
            const file = event.dataTransfer.files[0];
            if (file) TV.openFile(file);
        });

        // Tree text pasted when no field has the focus.
        document.addEventListener("paste", (event) => {
            if (takesText(event.target)) return;
            const text = event.clipboardData ? event.clipboardData.getData("text/plain") : "";
            if (!text.trim()) return;
            event.preventDefault();
            TV.openText(text, { name: t("Pasted text"), size: text.length, pasted: true });
        });
    });
})(window.TreeView);
