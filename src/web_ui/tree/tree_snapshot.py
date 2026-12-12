# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A tree held in an inspection snapshot, and the reads that answer from it (query_clades, query_tree_names).

tree_backend freezes one tree into a snapshot (the arrays Tree View is sent, plus the facts about it). Here is what is
worked out from those arrays and what the two reads do with them. Everything is NumPy over leaf ranges: the nodes are in
post-order, so a clade's leaves are a block of the leaf numbers (first_leaf to last_leaf), and the leaves of a clade, the
clades below it and the smallest clade holding some leaves are all arithmetic on those two arrays. A clade's number is its
node's number in the arrays, the same one Tree View's model uses for it.

The reads take (frozen, snapshot, indices, args), which is what a snapshot part's query is given
(web_ui.Plugin_Manager.SnapshotPart): the frozen part, the snapshot's data (headers, metadata, visibility, clusters, its
subsets), the nodes asked for and the arguments of the request.
"""

import numpy as np

from desktop.Viewer_Inspection import SnapshotStore, ViewerInspectionError

# Numbers in a row are rounded to this many significant digits.
SIGNIFICANT_DIGITS = 4
# The longest text a row holds of a leaf's name or a category; a longer one is cut and says so.
MAX_ROW_TEXT = 500
MAX_CATEGORY_TEXT = 80
TOP_CLUSTERS = 3
CLADE_ORDERS = ("size", "tree")
NAME_LISTS = ("leaves_not_in_network", "network_nodes_not_in_tree", "leaves_not_in_alignment", "ambiguous_names")
ATTR_FILTER_OPS = ("eq", "ne", "gte", "lte", "gt", "lt", "in", "contains", "present", "missing", "width_lte", "width_gte")


def _ancestor_sums(parent, weight):
    """For each node, the sum of ``weight`` over the node and its ancestors, by doubling the jump along the parents."""
    total = np.asarray(weight, dtype=np.float64).copy()
    ahead = np.asarray(parent, dtype=np.int64).copy()
    while True:
        live = np.flatnonzero(ahead >= 0)
        if not live.size:
            return total
        target = ahead[live]
        total[live] += total[target]
        ahead[live] = ahead[target]


def tree_index(parent, length):
    """What a clade's reads need of the tree, from its post-order ``parent`` (the root last, -1) and branch ``length``.

    Returns a dict of arrays over the nodes: ``is_leaf``; ``leaf_node`` (the node of each leaf, in leaf order);
    ``first_leaf`` and ``last_leaf`` (the leaf numbers a node's leaves run from and to, for a leaf its own);
    ``start`` (the first node of a node's block, so the node's subtree is the nodes ``start`` to the node); ``depth``
    (edges from the root) and ``distance`` (the branch lengths from the root, float64).
    """
    parent = np.asarray(parent, dtype=np.int64)
    count = len(parent)
    nodes = np.arange(count)
    has_child = np.zeros(count, dtype=bool)
    if count > 1:
        has_child[parent[:-1]] = True
    is_leaf = ~has_child
    leaf_node = np.flatnonzero(is_leaf).astype(np.int32)
    seen = np.cumsum(is_leaf)  # leaves up to and including each node
    # The first node of a block is the leftmost leaf below the node: follow first children, doubling the jump.
    first_child = nodes.copy()
    if count > 1:
        order = np.argsort(parent[:-1], kind="stable")
        above = parent[:-1][order]
        firsts = np.flatnonzero(np.r_[True, above[1:] != above[:-1]])
        first_child[above[firsts]] = order[firsts]
    start = first_child
    while True:
        jumped = start[start]
        if np.array_equal(jumped, start):
            break
        start = jumped
    weight = np.zeros(count)
    if count > 1:
        weight[:-1] = 1
    depth = _ancestor_sums(parent, weight)
    lengths = np.asarray(length, dtype=np.float64).copy()
    lengths[parent < 0] = 0.0
    return {
        "is_leaf": is_leaf,
        "leaf_node": leaf_node,
        "first_leaf": (seen[start] - 1).astype(np.int32),
        "last_leaf": (seen - 1).astype(np.int32),
        "start": start.astype(np.int32),
        "depth": depth.astype(np.int32),
        "distance": _ancestor_sums(parent, lengths),
    }


def smallest_clade(index, leaves):
    """The clade (an internal node) with the fewest leaves that holds every one of ``leaves``, which are leaf numbers.

    Among clades with the same leaves (a chain of one-child nodes) it is the deepest. None when no leaf is given.
    """
    leaves = np.asarray(leaves)
    if not leaves.size:
        return None
    low, high = int(leaves.min()), int(leaves.max())
    first, last = index["first_leaf"], index["last_leaf"]
    holds = (~index["is_leaf"]) & (first <= low) & (last >= high)
    nodes = np.flatnonzero(holds)
    if not nodes.size:
        return None
    # Ordered by leaves held, then by the node's number: a deeper node has the smaller number.
    size = (last[nodes] - first[nodes]).astype(np.int64)
    return int(nodes[np.argmin(size * (len(first) + 1) + nodes)])


def significant(value, digits=SIGNIFICANT_DIGITS):
    """``value`` as a float of at most ``digits`` significant digits, or None for a missing or non-finite number."""
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return float(f"{value:.{digits}g}")


def _text(value, limit):
    value = str(value)
    return value if len(value) <= limit else value[:limit]


class Rows:
    """The rows of one read: ``count`` of them, each made when it is reached, so a page costs what it holds.

    A snapshot's pager starts at ``rows_from(offset)`` and does not make the rows before it.
    ``about``, when given, is a small fixed dict the pager puts on every page of the read.
    """

    def __init__(self, count, make, about=None):
        self.count, self.make, self.about = count, make, about

    def rows_from(self, offset):
        for position in range(offset, self.count):
            yield self.make(position)

    def __iter__(self):
        return self.rows_from(0)

    def __len__(self):
        return self.count


class _Leaves:
    """The leaves of a frozen tree seen through one snapshot: which are nodes of the network, hidden, in which cluster."""

    def __init__(self, frozen, snapshot):
        self.viewer_node = frozen["viewer_node"]
        self.shown = self.viewer_node >= 0
        nodes = np.where(self.shown, self.viewer_node, 0)
        self.shown_before = np.concatenate(([0], np.cumsum(self.shown)))
        visible = np.asarray(snapshot["visible"], dtype=bool)
        hidden = self.shown & ~visible[nodes]
        self.hidden_before = np.concatenate(([0], np.cumsum(hidden)))
        clusters = snapshot.get("clusters")
        # A leaf that is no node of the network is -2, below every cluster label (noise is -1).
        self.cluster = None if clusters is None else np.where(self.shown, np.asarray(clusters, dtype=np.int64)[nodes], -2)
        self.nodes = nodes


def _column_reader(snapshot, name, leaves):
    """``read(first, last)`` for a metadata column: the top category with its count, or the median, over a clade's network leaves."""
    entry = snapshot["metadata"][name]
    values = entry["values"]
    classify = SnapshotStore._classify
    numeric = entry["type"] == "number"
    nodes = leaves.nodes
    if numeric:
        valid = np.array([classify(value, True) == "valid" for value in values], dtype=bool)
        numbers = np.array([float(value) if ok else np.nan for value, ok in zip(values, valid)], dtype=np.float64)
        leaf_values = np.where(leaves.shown, numbers[nodes], np.nan)

        def read_number(first, last):
            part = leaf_values[first:last + 1]
            part = part[~np.isnan(part)]
            return {"median": significant(np.median(part)) if part.size else None}

        return read_number
    texts = [str(value) if classify(value, False) == "valid" else None for value in values]
    present = np.array([text is not None for text in texts], dtype=bool)
    categories, codes = np.unique(np.array([text for text in texts if text is not None], dtype=object), return_inverse=True)
    node_code = np.full(len(texts), -1, dtype=np.int64)
    node_code[present] = codes
    leaf_codes = np.where(leaves.shown, node_code[nodes], -1)

    def read_text(first, last):
        part = leaf_codes[first:last + 1]
        part = part[part >= 0]
        if not part.size:
            return {"top": None}
        counts = np.bincount(part)
        best = int(np.argmax(counts))  # the first of equal counts is the smallest text
        return {"top": [_text(categories[best], MAX_CATEGORY_TEXT), int(counts[best])]}

    return read_text


def _count(value, name, minimum=0):
    if value is None:
        return None
    if type(value) is not int or value < minimum:
        raise ViewerInspectionError(f"{name} must be an integer of at least {minimum}")
    return value


def _finite_number(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(float(value)):
        raise ViewerInspectionError(f"{name} must be a finite number")
    return float(value)


def _support_slot_keys(support_sets):
    """Unique display keys for frozen support_sets."""
    counts = {}
    raw_names = [item["name"] or f"slot_{item['index'] + 1}" for item in support_sets]
    for name in raw_names:
        counts[name] = counts.get(name, 0) + 1
    seen = {}
    keys = []
    for name in raw_names:
        if counts[name] == 1:
            keys.append(name)
        else:
            seen[name] = seen.get(name, 0) + 1
            keys.append(f"{name}_{seen[name]}")
    return keys


def _needs_support_values(frozen, support_sets):
    """True when support_sets carry multi-slot, non-percentage or fractional precision beyond integer ``support``."""
    if not support_sets:
        return False
    if len(support_sets) > 1:
        return True
    slot = support_sets[0]
    if slot["scale"] != 1:
        return True
    raw = slot["raw"]
    finite = ~np.isnan(raw)
    if not finite.any():
        return False
    sup = frozen["support"]
    return bool(np.any(sup[finite] < 0) or not np.allclose(raw[finite], sup[finite].astype(np.float32), atol=1e-4))


def _resolve_support_slot_values(frozen, support_sets, slot_arg):
    """Resolve ``support_slot`` (index or slot name) into a float64 array over all nodes (NaN = missing)."""
    if support_sets:
        if slot_arg is None:
            return support_sets[0]["raw"].astype(np.float64, copy=False)
        if isinstance(slot_arg, int) and not isinstance(slot_arg, bool):
            if 0 <= slot_arg < len(support_sets):
                return support_sets[slot_arg]["raw"].astype(np.float64, copy=False)
            raise ViewerInspectionError(f"Unknown support slot: {slot_arg}")
        if isinstance(slot_arg, str):
            for item in support_sets:
                if item["name"] == slot_arg:
                    return item["raw"].astype(np.float64, copy=False)
            lowered = slot_arg.lower()
            ci = [item for item in support_sets if item["name"].lower() == lowered]
            if len(ci) == 1:
                return ci[0]["raw"].astype(np.float64, copy=False)
            keys = _support_slot_keys(support_sets)
            for key, item in zip(keys, support_sets):
                if key == slot_arg:
                    return item["raw"].astype(np.float64, copy=False)
            raise ViewerInspectionError(f"Unknown support slot: {slot_arg}")
        raise ViewerInspectionError("support_slot must be a slot name or non-negative integer index")
    if slot_arg is not None and not (isinstance(slot_arg, int) and not isinstance(slot_arg, bool) and slot_arg == 0):
        raise ViewerInspectionError(f"Unknown support slot: {slot_arg}")
    sup = frozen["support"]
    return np.where(sup >= 0, sup.astype(np.float64), np.nan)


def _sparse_lookup(nodes, target):
    """Return index in sorted ``nodes`` array for scalar ``target``, or -1 if absent."""
    pos = int(np.searchsorted(nodes, target))
    if pos < len(nodes) and int(nodes[pos]) == target:
        return pos
    return -1


def _attribute_reader(attr, index):
    """Return ``read(clade, low, high)`` for one frozen columnar tree attribute."""
    kind = attr["kind"]
    nodes = attr["nodes"]
    leaf_node = index["leaf_node"]

    # Leaf-scoped numeric and categorical attributes summarise over the clade's tree leaves (like metadata columns).
    if attr["scope"] == "leaf" and kind == "number":
        if nodes is None:
            leaf_vals = attr["values"][leaf_node].astype(np.float64, copy=False)
        else:
            full = np.full(len(index["is_leaf"]), np.nan, dtype=np.float64)
            full[nodes] = attr["values"]
            leaf_vals = full[leaf_node]

        def read_leaf_number(_clade, low, high):
            part = leaf_vals[low:high + 1]
            part = part[~np.isnan(part)]
            return {"median": significant(np.median(part)) if part.size else None}

        return read_leaf_number

    if attr["scope"] == "leaf" and kind == "category":
        cats = attr["categories"]
        if nodes is None:
            leaf_codes = attr["codes"][leaf_node].astype(np.int64, copy=False)
        else:
            full = np.full(len(index["is_leaf"]), -1, dtype=np.int64)
            full[nodes] = attr["codes"]
            leaf_codes = full[leaf_node]

        def read_leaf_category(_clade, low, high):
            part = leaf_codes[low:high + 1]
            part = part[part >= 0]
            if not part.size:
                return {"top": None}
            counts = np.bincount(part)
            best = int(np.argmax(counts))
            return {"top": [_text(cats[best], MAX_CATEGORY_TEXT), int(counts[best])]}

        return read_leaf_category

    # Clade's own annotation value.
    if kind == "number":
        vals = attr["values"]
        if nodes is None:
            return lambda clade, _l, _h: significant(vals[clade])
        return lambda clade, _l, _h: (
            None if (pos := _sparse_lookup(nodes, clade)) < 0 else significant(vals[pos])
        )
    if kind == "range":
        lows, highs = attr["low"], attr["high"]
        if nodes is None:
            return lambda clade, _l, _h: (
                None if np.isnan(lows[clade]) or np.isnan(highs[clade])
                else [significant(lows[clade]), significant(highs[clade])]
            )
        return lambda clade, _l, _h: (
            None if (pos := _sparse_lookup(nodes, clade)) < 0
            else [significant(lows[pos]), significant(highs[pos])]
        )
    if kind == "category":
        cats, codes = attr["categories"], attr["codes"]
        if nodes is None:
            return lambda clade, _l, _h: None if codes[clade] < 0 else _text(cats[int(codes[clade])], MAX_CATEGORY_TEXT)
        return lambda clade, _l, _h: (
            None if (pos := _sparse_lookup(nodes, clade)) < 0 or codes[pos] < 0
            else _text(cats[int(codes[pos])], MAX_CATEGORY_TEXT)
        )
    # text (always sparse)
    vals = attr["values"]
    return lambda clade, _l, _h: (
        None if (pos := _sparse_lookup(nodes, clade)) < 0 else _text(vals[pos], MAX_ROW_TEXT)
    )


def _attribute_filter_mask(frozen_attrs, filt, chosen, total_nodes):
    """Evaluate a validated ``attribute_filter`` dict over clade indices ``chosen`` -> boolean mask."""
    if not isinstance(filt, dict):
        raise ViewerInspectionError("attribute_filter must be an object with key, op and optional value")
    extra = sorted(set(filt) - {"key", "op", "value"})
    if extra:
        raise ViewerInspectionError(f"Unknown attribute_filter field: {', '.join(extra)}")
    key = filt.get("key")
    op = filt.get("op")
    value = filt.get("value")
    if not isinstance(key, str) or key not in frozen_attrs:
        raise ViewerInspectionError(f"Unknown tree attribute: {key}")
    if op not in ATTR_FILTER_OPS:
        raise ViewerInspectionError("attribute_filter op must be one of " + ", ".join(ATTR_FILTER_OPS))
    attr = frozen_attrs[key]
    kind = attr["kind"]
    nodes = attr["nodes"]

    # Map sparse positions onto `chosen` once.
    if nodes is not None:
        pos = np.searchsorted(nodes, chosen)
        in_bounds = pos < len(nodes)
        safe_pos = np.where(in_bounds, pos, 0)
        present = in_bounds & (nodes[safe_pos] == chosen)
    else:
        safe_pos = chosen
        if kind == "number":
            present = ~np.isnan(attr["values"][chosen])
        elif kind == "range":
            present = (~np.isnan(attr["low"][chosen])) & (~np.isnan(attr["high"][chosen]))
        elif kind == "category":
            present = attr["codes"][chosen] >= 0
        else:
            present = np.zeros(len(chosen), dtype=bool)

    if op == "present":
        return present
    if op == "missing":
        return ~present

    if op in ("gte", "lte", "gt", "lt"):
        if kind != "number":
            raise ViewerInspectionError(f"attribute_filter op {op} requires a number attribute")
        bound = _finite_number(value, "attribute_filter.value")
        if bound is None:
            raise ViewerInspectionError(f"attribute_filter op {op} requires a numeric value")
        arr = np.where(present, attr["values"][safe_pos].astype(np.float64, copy=False), np.nan)
        if op == "gte":
            return present & (arr >= bound)
        if op == "lte":
            return present & (arr <= bound)
        if op == "gt":
            return present & (arr > bound)
        return present & (arr < bound)

    if op in ("width_lte", "width_gte"):
        if kind != "range":
            raise ViewerInspectionError(f"attribute_filter op {op} requires a range attribute")
        bound = _finite_number(value, "attribute_filter.value")
        if bound is None:
            raise ViewerInspectionError(f"attribute_filter op {op} requires a numeric value")
        lo = np.where(present, attr["low"][safe_pos].astype(np.float64, copy=False), np.nan)
        hi = np.where(present, attr["high"][safe_pos].astype(np.float64, copy=False), np.nan)
        width = hi - lo
        return present & (width <= bound if op == "width_lte" else width >= bound)

    if op in ("eq", "ne") and kind == "number":
        bound = _finite_number(value, "attribute_filter.value")
        if bound is None:
            raise ViewerInspectionError(f"attribute_filter op {op} requires a numeric value")
        arr = np.where(present, attr["values"][safe_pos].astype(np.float64, copy=False), np.nan)
        same = present & np.isclose(arr, bound, rtol=1e-5, atol=1e-7)
        return same if op == "eq" else (present & ~same)

    if kind not in ("category", "text"):
        raise ViewerInspectionError(f"attribute_filter op {op} is not supported for {kind} attributes")

    if op == "in":
        if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
            raise ViewerInspectionError("attribute_filter op in requires a non-empty list of strings")
        targets = set(value)
        if kind == "category":
            matched_codes = {idx for idx, cat in enumerate(attr["categories"]) if cat in targets}
            if not matched_codes:
                return np.zeros(len(chosen), dtype=bool)
            codes = np.where(present, attr["codes"][safe_pos], -1)
            return present & np.isin(codes, list(matched_codes))
        vals = attr["values"]
        return np.array([bool(p and vals[int(idx)] in targets) for p, idx in zip(present, safe_pos)], dtype=bool)

    if not isinstance(value, str):
        raise ViewerInspectionError(f"attribute_filter op {op} requires a string value")
    if op in ("eq", "ne"):
        if kind == "category":
            matched = [idx for idx, cat in enumerate(attr["categories"]) if cat == value]
            codes = np.where(present, attr["codes"][safe_pos], -1)
            same = present & (codes == matched[0]) if matched else np.zeros(len(chosen), dtype=bool)
            return same if op == "eq" else (present & ~same)
        vals = attr["values"]
        same = np.array([bool(p and vals[int(idx)] == value) for p, idx in zip(present, safe_pos)], dtype=bool)
        return same if op == "eq" else (present & ~same)

    # contains (case-insensitive substring)
    needle = value.lower()
    if kind == "category":
        matched_codes = [idx for idx, cat in enumerate(attr["categories"]) if needle in cat.lower()]
        if not matched_codes:
            return np.zeros(len(chosen), dtype=bool)
        codes = np.where(present, attr["codes"][safe_pos], -1)
        return present & np.isin(codes, matched_codes)
    vals = attr["values"]
    return np.array([bool(p and needle in vals[int(idx)].lower()) for p, idx in zip(present, safe_pos)], dtype=bool)


def clade_rows(frozen, snapshot, indices, args):
    """The rows of query_clades: one for each clade (internal node) asked for, as the tree is drawn from its root.

    ``args`` may hold ``min_leaves`` and ``max_leaves`` (the leaves a clade holds in the tree), ``within`` (a clade:
    only the clades below it), ``contains`` (a subset id of the snapshot: only the smallest clade that holds every
    node of the subset that is a leaf, with how the subset sits in it; it takes no other filter), ``columns``
    (metadata columns, summarised for each clade's network leaves), ``attributes`` (imported tree attributes to project
    on each clade), ``min_support`` and optional ``support_slot`` (filter clades by support value), ``attribute_filter``
    (filter clades by an imported tree attribute), and ``order`` ("size", the default: most leaves first, then by clade
    number, or "tree": from the root, each clade before the clades below it, left to right).
    """
    index = frozen["index"]
    allowed = {"min_leaves", "max_leaves", "within", "contains", "columns", "order",
               "attributes", "min_support", "support_slot", "attribute_filter"}
    unknown = sorted(set(args) - allowed)
    if unknown:
        raise ViewerInspectionError(f"Unknown query_clades argument: {', '.join(unknown)}")
    min_leaves, max_leaves = _count(args.get("min_leaves"), "min_leaves", 1), _count(args.get("max_leaves"), "max_leaves", 1)
    within, contains = args.get("within"), args.get("contains")
    order = args.get("order") or "size"
    if order not in CLADE_ORDERS:
        raise ViewerInspectionError("order must be size or tree")
    columns = args.get("columns") or []
    if any(name not in snapshot["metadata"] for name in columns):
        raise ViewerInspectionError("Unknown metadata column")
    frozen_attrs = frozen.get("attributes") or {}
    attr_keys = args.get("attributes") or []
    if not isinstance(attr_keys, list) or not all(isinstance(k, str) for k in attr_keys):
        raise ViewerInspectionError("attributes must be a list of attribute names")
    for key in attr_keys:
        if key not in frozen_attrs:
            raise ViewerInspectionError(f"Unknown tree attribute: {key}")
    min_support = _finite_number(args.get("min_support"), "min_support")
    support_slot = args.get("support_slot")
    if support_slot is not None and min_support is None:
        raise ViewerInspectionError("support_slot requires min_support")
    attr_filter = args.get("attribute_filter")
    if contains is not None and any(args.get(k) is not None for k in (
        "within", "min_leaves", "max_leaves", "order", "min_support", "support_slot", "attribute_filter",
    )):
        raise ViewerInspectionError(
            "contains answers one clade; it takes no within, min_leaves, max_leaves, order, min_support, support_slot or attribute_filter"
        )
    leaves = _Leaves(frozen, snapshot)
    readers = {name: _column_reader(snapshot, name, leaves) for name in columns}
    attr_readers = {key: _attribute_reader(frozen_attrs[key], index) for key in attr_keys}
    support_sets = frozen.get("support_sets") or []
    emit_support_values = _needs_support_values(frozen, support_sets)
    slot_arrays = list(zip(_support_slot_keys(support_sets), [s["raw"] for s in support_sets])) if emit_support_values else []
    first, last, parent = index["first_leaf"], index["last_leaf"], frozen["parent"]
    names, artificial = frozen["clade_names"], frozen["artificial"]
    clusters = leaves.cluster
    has_lengths = frozen["has_lengths"]
    total_nodes = len(parent)
    # Clades depend on the root the tree is drawn from: every page says which one.
    summary = frozen.get("summary") or {}
    about = {"root": summary.get("root"), "rooted": summary.get("rooted")}

    def row(clade):
        low, high = int(first[clade]), int(last[clade])
        in_network = int(leaves.shown_before[high + 1] - leaves.shown_before[low])
        result = {
            "clade": clade,
            "parent": None if parent[clade] < 0 else int(parent[clade]),
            "depth": int(index["depth"][clade]),
            "height": significant(index["distance"][clade]) if has_lengths else None,
            "branch_length": significant(frozen["length"][clade]) if has_lengths and parent[clade] >= 0 else None,
            "support": None if frozen["support"][clade] < 0 else int(frozen["support"][clade]),
        }
        if slot_arrays:
            vals = {slot_key: significant(arr[clade]) for slot_key, arr in slot_arrays}
            if any(v is not None for v in vals.values()):
                result["support_values"] = vals
        if clade in names:
            result["name"] = _text(names[clade], MAX_ROW_TEXT)
        result["leaves"] = {"total": high - low + 1, "in_network": in_network, "not_in_network": high - low + 1 - in_network,
                            "hidden": int(leaves.hidden_before[high + 1] - leaves.hidden_before[low])}
        top = []
        if clusters is not None:
            part = clusters[low:high + 1]
            counts = np.bincount(part[part >= -1] + 1)
            for label in np.argsort(-counts, kind="stable")[:TOP_CLUSTERS]:
                if counts[label]:
                    top.append([int(label) - 1, int(counts[label])])
        result["top_clusters"] = top
        if artificial[clade]:
            result["artificial"] = True
        if readers:
            result["columns"] = {name: read(low, high) for name, read in readers.items()}
        if attr_readers:
            result["attributes"] = {key: read(clade, low, high) for key, read in attr_readers.items()}
        return result

    if contains is not None:
        members = snapshot["subsets"].get(contains)
        if members is None:
            raise ViewerInspectionError("Unknown subset for this snapshot")
        in_subset = np.zeros(len(snapshot["headers"]), dtype=bool)
        in_subset[np.asarray(members, dtype=np.int64)] = True
        held = leaves.shown & in_subset[leaves.nodes]
        subset_leaves = np.flatnonzero(held)
        clade = smallest_clade(index, subset_leaves)
        if clade is None:
            raise ViewerInspectionError("No node of the subset is a leaf of this tree")
        found = row(clade)
        inside = int(held[first[clade]:last[clade] + 1].sum())
        found["in_subset"] = inside
        found["outside_subset"] = found["leaves"]["in_network"] - inside
        found["subset_not_in_tree"] = int(len(members) - len(np.unique(leaves.viewer_node[held])))
        return Rows(1, lambda position: found, about)

    chosen = np.flatnonzero(~index["is_leaf"])
    if within is not None:
        if type(within) is not int or not 0 <= within < total_nodes or index["is_leaf"][within]:
            raise ViewerInspectionError("within must be the number of a clade of this tree")
        chosen = chosen[(chosen >= index["start"][within]) & (chosen < within)]
    size = last[chosen] - first[chosen] + 1
    keep = np.ones(len(chosen), dtype=bool)
    if min_leaves is not None:
        keep &= size >= min_leaves
    if max_leaves is not None:
        keep &= size <= max_leaves
    if min_support is not None:
        slot_vals = _resolve_support_slot_values(frozen, support_sets, support_slot)
        vals = slot_vals[chosen]
        keep &= (~np.isnan(vals)) & (vals >= min_support)
    if attr_filter is not None:
        keep &= _attribute_filter_mask(frozen_attrs, attr_filter, chosen, total_nodes)
    chosen, size = chosen[keep], size[keep]
    if order == "size":
        chosen = chosen[np.lexsort((chosen, -size))]
    else:
        chosen = chosen[np.lexsort((-chosen, index["start"][chosen]))]
    return Rows(len(chosen), lambda position: row(int(chosen[position])), about)


def name_rows(frozen, snapshot, indices, args):
    """The rows of query_tree_names: the names one of the fit lists counts (tree_backend.mismatch_state), by ``list``.

    The leaves are rows of ``name`` (the leaf's label), ``leaf`` (its node number in the tree) and, when it names
    a node of the network, ``index``; the network nodes no leaf names are rows of ``name`` (the full header) and ``index``.
    """
    unknown = sorted(set(args) - {"list"})
    if unknown:
        raise ViewerInspectionError(f"Unknown query_tree_names argument: {', '.join(unknown)}")
    which = args.get("list")
    if which not in NAME_LISTS:
        raise ViewerInspectionError("list must be one of " + ", ".join(NAME_LISTS))
    labels, viewer_node, leaf_node = frozen["labels"], frozen["viewer_node"], frozen["index"]["leaf_node"]

    def cut(text):
        text = str(text)
        return (text, False) if len(text) <= MAX_ROW_TEXT else (text[:MAX_ROW_TEXT], True)

    def leaf_row(leaf):
        name, cut_short = cut(labels[leaf])
        result = {"name": name, "leaf": int(leaf_node[leaf])}
        if viewer_node[leaf] >= 0:
            result["index"] = int(viewer_node[leaf])
        if cut_short:
            result["truncated"] = True
        return result

    if which == "network_nodes_not_in_tree":
        named = np.zeros(len(snapshot["headers"]), dtype=bool)
        named[viewer_node[viewer_node >= 0]] = True
        missing = np.flatnonzero(~named)

        def node_row(position):
            node = int(missing[position])
            name, cut_short = cut(snapshot["headers"][node])
            return {"name": name, "index": node, **({"truncated": True} if cut_short else {})}

        return Rows(len(missing), node_row)
    if which == "leaves_not_in_network":
        leaves = np.flatnonzero(viewer_node < 0)
    elif which == "leaves_not_in_alignment":
        leaves = np.flatnonzero(frozen["not_aligned"])
    else:
        leaves = np.asarray(frozen["ambiguous"], dtype=np.int64)
    return Rows(len(leaves), lambda position: leaf_row(int(leaves[position])))
