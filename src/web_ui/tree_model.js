/* Copyright 2026 Xuebin Feng
 * Author affiliation: University of Toronto
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tree View's model: the tree the Viewer sends (/api/tree/data), as typed arrays over its nodes, with the
 * arrays that make drawing and looking things up cheap.
 *
 * The Viewer numbers the nodes in post-order: every child comes before its parent, the root is the last
 * node, a node's subtree is the block of nodes that ends at it, and the leaves, in node order, run top to
 * bottom as the file has them. Nothing here recurses, so a tree as deep as it is long is no trouble.
 */
window.TreeView = window.TreeView || {};

(function (TV) {
    "use strict";

    // The bytes a base64 string stands for.
    function bytesOf(text) {
        const binary = atob(text);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
        return bytes;
    }

    // A typed array of Type with `count` elements, read from the base64 text of its little-endian bytes.
    function typedArray(text, Type, count, name) {
        if (typeof text !== "string") throw new Error(name + " is missing");
        const bytes = bytesOf(text);
        if (bytes.length !== count * Type.BYTES_PER_ELEMENT) throw new Error(name + " has the wrong size");
        return new Type(bytes.buffer);
    }

    TV.typedArray = typedArray;

    // Binary search for `target` in sorted Int32Array `nodes`; returns its position or -1.
    function findNode(nodes, target) {
        let low = 0;
        let high = nodes.length - 1;
        while (low <= high) {
            const middle = (low + high) >> 1;
            const value = nodes[middle];
            if (value === target) return middle;
            if (value < target) low = middle + 1; else high = middle - 1;
        }
        return -1;
    }

    function formatNumber(value) {
        return Number.isFinite(value) ? String(Number(value.toPrecision(4))) : "";
    }

    // Decode payload.support_sets into typed arrays with mutable displayName for session renaming.
    function decodeSupportSets(rawSets, nodeCount) {
        if (!Array.isArray(rawSets) || !rawSets.length) return [];
        const sets = [];
        for (let index = 0; index < rawSets.length; index++) {
            const item = rawSets[index];
            if (!item || typeof item !== "object") continue;
            const raw = typedArray(item.raw, Float32Array, nodeCount, "support_sets.raw");
            const support = typedArray(item.support, Int8Array, nodeCount, "support_sets.support");
            const name = typeof item.name === "string" && item.name ? item.name : "Support " + (index + 1);
            sets.push({
                index: sets.length,
                name,
                displayName: name,
                scale: item.scale === 1 || item.scale === 100 ? item.scale : null,
                count: Number.isInteger(item.count) ? item.count : 0,
                min: typeof item.min === "number" && Number.isFinite(item.min) ? item.min : null,
                max: typeof item.max === "number" && Number.isFinite(item.max) ? item.max : null,
                raw,
                support,
            });
        }
        return sets;
    }

    // Decode payload.clade_names ({ nodeId: name }) into a Map<number, string>, or null.
    function decodeCladeNames(rawNames, nodeCount) {
        if (!rawNames || typeof rawNames !== "object") return null;
        const map = new Map();
        for (const key of Object.keys(rawNames)) {
            const node = Number(key);
            const value = rawNames[key];
            if (Number.isInteger(node) && node >= 0 && node < nodeCount && typeof value === "string" && value) {
                map.set(node, value);
            }
        }
        return map.size ? map : null;
    }

    // Decode payload.attributes into columnar objects with uniform O(1) / O(log k) lookup helpers.
    function decodeAttributes(rawAttrs, nodeCount) {
        if (!Array.isArray(rawAttrs) || !rawAttrs.length) return [];
        const list = [];
        for (const item of rawAttrs) {
            if (!item || typeof item !== "object" || typeof item.key !== "string" || !item.key) continue;
            const kind = item.kind;
            const encoding = item.encoding;
            const dense = encoding === "dense";
            const count = Number.isInteger(item.count) ? item.count : 0;
            const nodes = !dense && item.nodes ? typedArray(item.nodes, Int32Array, count, "attr.nodes") : null;
            const entry = {
                key: item.key,
                kind,
                encoding,
                scope: item.scope || "both",
                count,
                nodes,
                min: typeof item.min === "number" && Number.isFinite(item.min) ? item.min : null,
                max: typeof item.max === "number" && Number.isFinite(item.max) ? item.max : null,
                categories: null,
                categoryCounts: null,
                values: null,
                low: null,
                high: null,
                codes: null,
            };
            if (kind === "number") {
                const values = typedArray(item.values, Float32Array, dense ? nodeCount : count, "attr.values");
                entry.values = values;
                entry.valueAt = dense
                    ? (node) => values[node]
                    : (node) => { const pos = findNode(nodes, node); return pos >= 0 ? values[pos] : NaN; };
                entry.has = (node) => !Number.isNaN(entry.valueAt(node));
                entry.textAt = (node) => { const v = entry.valueAt(node); return Number.isNaN(v) ? "" : formatNumber(v); };
            } else if (kind === "range") {
                const low = typedArray(item.low, Float32Array, dense ? nodeCount : count, "attr.low");
                const high = typedArray(item.high, Float32Array, dense ? nodeCount : count, "attr.high");
                entry.low = low;
                entry.high = high;
                entry.valueAt = dense
                    ? (node) => (Number.isNaN(low[node]) ? null : [low[node], high[node]])
                    : (node) => { const pos = findNode(nodes, node); return pos >= 0 ? [low[pos], high[pos]] : null; };
                entry.has = (node) => entry.valueAt(node) !== null;
                entry.textAt = (node) => {
                    const pair = entry.valueAt(node);
                    return pair ? formatNumber(pair[0]) + " – " + formatNumber(pair[1]) : "";
                };
            } else if (kind === "category") {
                const categories = Array.isArray(item.categories) ? item.categories.slice() : [];
                const codes = typedArray(item.codes, Int16Array, dense ? nodeCount : count, "attr.codes");
                entry.categories = categories;
                entry.categoryCounts = Array.isArray(item.category_counts) ? item.category_counts.slice() : categories.map(() => 0);
                entry.codes = codes;
                entry.codeAt = dense
                    ? (node) => codes[node]
                    : (node) => { const pos = findNode(nodes, node); return pos >= 0 ? codes[pos] : -1; };
                entry.valueAt = (node) => { const c = entry.codeAt(node); return c >= 0 && c < categories.length ? categories[c] : null; };
                entry.has = (node) => entry.codeAt(node) >= 0;
                entry.textAt = (node) => entry.valueAt(node) || "";
            } else if (kind === "text" && nodes && Array.isArray(item.values)) {
                const values = item.values;
                entry.values = values;
                entry.valueAt = (node) => { const pos = findNode(nodes, node); return pos >= 0 ? values[pos] : null; };
                entry.has = (node) => findNode(nodes, node) >= 0;
                entry.textAt = (node) => entry.valueAt(node) || "";
            } else {
                continue;
            }
            list.push(entry);
        }
        return list;
    }

    // Decode payload.node_colors ({ nodes, rgb }) into a Map<number, [r, g, b]>, or null.
    function decodeNodeColors(rawColors, nodeCount) {
        if (!rawColors || typeof rawColors !== "object" || typeof rawColors.nodes !== "string" || typeof rawColors.rgb !== "string") return null;
        const nodeBytes = bytesOf(rawColors.nodes);
        if (nodeBytes.length % 4) return null;
        const nodes = new Int32Array(nodeBytes.buffer);
        const rgb = typedArray(rawColors.rgb, Uint8Array, nodes.length * 3, "node_colors.rgb");
        const map = new Map();
        for (let i = 0; i < nodes.length; i++) {
            const node = nodes[i];
            if (node >= 0 && node < nodeCount) map.set(node, [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]]);
        }
        return map.size ? map : null;
    }

    // The model of a payload whose status is "ok". Throws an Error with a plain reason when the payload cannot be
    // a tree the page can draw.
    TV.decodeTree = function (payload) {
        const nodeCount = payload.counts.nodes;
        const leafCount = payload.counts.leaves;
        if (!Number.isInteger(nodeCount) || !Number.isInteger(leafCount) || leafCount < 1 || nodeCount < leafCount) {
            throw new Error("the counts do not describe a tree");
        }
        const parent = typedArray(payload.parent, Int32Array, nodeCount, "parent");
        const length = typedArray(payload.length, Float32Array, nodeCount, "length");
        const support = typedArray(payload.support, Int8Array, nodeCount, "support");
        const viewerNode = typedArray(payload.viewer_node, Int32Array, leafCount, "viewer_node");
        // A tree built from the network's scores says the score of each node (its height); a guide tree has none.
        const score = payload.score ? typedArray(payload.score, Float32Array, nodeCount, "score") : null;
        const labels = payload.labels;
        if (!Array.isArray(labels) || labels.length !== leafCount) throw new Error("the leaf names do not match the leaves");

        const root = nodeCount - 1;
        if (parent[root] !== -1) throw new Error("the last node is not the root");
        const childCount = new Int32Array(nodeCount);
        for (let i = 0; i < root; i++) {
            if (parent[i] <= i || parent[i] >= nodeCount) throw new Error("the nodes are not in post-order");
            childCount[parent[i]]++;
        }

        // The children of each node, side by side in node order, which is left to right.
        const childStart = new Int32Array(nodeCount + 1);
        for (let i = 0; i < nodeCount; i++) childStart[i + 1] = childStart[i] + childCount[i];
        const childList = new Int32Array(childStart[nodeCount]);
        const fill = childStart.slice(0, nodeCount);
        for (let i = 0; i < root; i++) childList[fill[parent[i]]++] = i;

        // What a bottom-up pass finds: the size of each subtree, the leaves it holds (a range of leaf
        // numbers, as the leaves are in order) and the leaves' numbering.
        const size = new Int32Array(nodeCount).fill(1);
        const firstLeaf = new Int32Array(nodeCount);
        const lastLeaf = new Int32Array(nodeCount);
        const leafOrdinal = new Int32Array(nodeCount).fill(-1);
        const leafNode = new Int32Array(leafCount);
        let leaves = 0;
        for (let i = 0; i < nodeCount; i++) {
            if (childCount[i] === 0) {
                if (leaves >= leafCount) throw new Error("the tree has more leaves than it says");
                leafOrdinal[i] = leaves;
                leafNode[leaves] = i;
                firstLeaf[i] = leaves;
                lastLeaf[i] = leaves;
                leaves++;
            } else {
                firstLeaf[i] = firstLeaf[childList[childStart[i]]];
                lastLeaf[i] = lastLeaf[childList[childStart[i + 1] - 1]];
            }
            if (i < root) size[parent[i]] += size[i];
        }
        if (leaves !== leafCount) throw new Error("the tree has fewer leaves than it says");

        // shownBefore[k]: how many of the leaves before leaf k are nodes of the network, so that the number below
        // any clade is a subtraction.
        const shownBefore = new Int32Array(leafCount + 1);
        for (let k = 0; k < leafCount; k++) shownBefore[k + 1] = shownBefore[k] + (viewerNode[k] >= 0 ? 1 : 0);

        const hasLengths = !!payload.has_lengths;
        let rootDistance = null;
        if (hasLengths) {
            rootDistance = new Float64Array(nodeCount);
            for (let i = root - 1; i >= 0; i--) {
                rootDistance[i] = rootDistance[parent[i]] + Math.max(0, length[i]);
            }
        }
        const supportSets = decodeSupportSets(payload.support_sets, nodeCount);
        const cladeNames = decodeCladeNames(payload.clade_names, nodeCount);
        const attributes = decodeAttributes(payload.attributes, nodeCount);
        const attributeMap = new Map(attributes.map((attr) => [attr.key, attr]));
        const nodeColors = decodeNodeColors(payload.node_colors, nodeCount);

        return {
            nodeCount, leafCount, root, parent, length, support, supportSets, cladeNames, attributes, attributeMap,
            nodeColors, rootDistance, viewerNode, labels, score,
            source: payload.source || "guide",
            threshold: payload.threshold || null,
            // What the Viewer says of a tree the user opened (its file, format, notation) and how its leaves matched the
            // network's nodes; null for the other trees.
            uploaded: payload.uploaded || null,
            match: payload.match || null,
            childCount, childStart, childList, size, firstLeaf, lastLeaf, leafOrdinal, leafNode, shownBefore,
            hasLengths,
            rooted: payload.rooted === true ? true : payload.rooted === false ? false : null,
            counts: payload.counts,
            notes: payload.notes || {},
            warnings: payload.warnings || [],
        };
    };

    // How many leaves are below node i (1 for a leaf), and how many of them are nodes of the network.
    TV.leavesUnder = function (model, i) {
        return model.lastLeaf[i] - model.firstLeaf[i] + 1;
    };
    TV.shownUnder = function (model, i) {
        return model.shownBefore[model.lastLeaf[i] + 1] - model.shownBefore[model.firstLeaf[i]];
    };

    // The child of node i whose leaves hold leaf number k (i is internal and holds k); a binary search, as a node
    // may have thousands of children.
    TV.childHolding = function (model, i, k) {
        let low = model.childStart[i];
        let high = model.childStart[i + 1] - 1;
        while (low < high) {
            const middle = (low + high + 1) >> 1;
            if (model.firstLeaf[model.childList[middle]] <= k) low = middle; else high = middle - 1;
        }
        return model.childList[low];
    };

    // The nodes from node `node` up to the root, as an array of node numbers beginning with it.
    TV.pathToRoot = function (model, node) {
        const path = [];
        for (let i = node; i >= 0; i = model.parent[i]) path.push(i);
        return path;
    };
})(window.TreeView);
