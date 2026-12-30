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

"""Tree View's side of the Viewer: the guide tree of the alignment that is loaded, and the colours of the network.

The page names no file. The tree is the one the Embedding MSA tool saved for the
alignment the Viewer has loaded (utilities/Guide_Tree_File.py maps an alignment's
path to its tree's), so the tree follows the alignment, and an alignment that did
not come from the tool has none. /api/tree/data answers with the tree as compact
arrays, how it matches the Viewer's network and the alignment, and, when there is
nothing to draw, why. The page puts every word of it in its own language.

The leaves are drawn in the colours of the nodes they stand for. /api/tree/colors
answers with the colour of every node of the network, which nodes are hidden, and
the clusters; the page works out for itself what a clade looks like. Whatever
changes a colour, in whatever command, ends by drawing the nodes again, so one
generic listener on that (viewer.node_update_listeners) is all that follows them:
it tells a connected page, once per burst of changes, that the colours changed,
and the page asks for them again. No colour travels in the event stream, which
every open page receives.

The selection goes both ways. The Viewer already tells every page which nodes are
selected (selection_changed) and which has the click focus (highlight_row), and
/api/tree/selection gives a page that opens later what it missed. The other way,
the page asks the Viewer to select the nodes of a clade (the tree_select action)
or to focus on a leaf's node (tree_focus), and the Viewer does what a box
selection or a click does; the page learns what came of it from the same two events.
A box that is still open in the page is sent as it changes, so that the network's
selection follows it while the button is down (handle_tree_gesture).
"""

import base64
from collections import OrderedDict
from dataclasses import dataclass
import datetime
import gzip
import json
import math
import os
import re
import threading
import time
import uuid
import weakref
import zlib
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs

import numpy as np
from scipy import sparse

from utilities.Localization import ui_translate as translate
from desktop.Node_Colors import NOISE_COLOR, declare_categories, key_state
from desktop.Viewer_Selection_Gesture import PHASES as GESTURE_PHASES, selection_gesture_of
from utilities import Alignment_Profiles, Phylo_Evolution
from utilities.Direct_Coupling import (
    PAIR_STATE_PALETTE,
    RESIDUE_COLORS,
    STANDARD_AAS,
    extract_csr_uint8_block,
    hex_to_rgba,
)
from utilities.Job_Cancellation import JobCancelled, JobHandle, bound_to, raise_if_cancelled
from utilities.Localization import Message, display_text
from utilities.Guide_Tree_File import (
    MAX_LABEL_CHARACTERS, MAX_LEAVES, GuideTreeError, guide_tree_path_for_alignment, read_guide_tree,
)
from web_ui.Plugin_Manager import ensure_registry

DATA_ROUTE = "/api/tree/data"
COLORS_ROUTE = "/api/tree/colors"
SELECTION_ROUTE = "/api/tree/selection"
UPLOAD_ROUTE = "/api/tree/upload"
MANAGE_ROUTE = "/api/tree/manage"
MISMATCH_ROUTE = "/api/tree/mismatch"
ROOT_ROUTE = "/api/tree/root"
EVO_STATE_ROUTE = "/api/tree/evo/state"
EVO_RUN_ROUTE = "/api/tree/evo/run"
EVO_CANCEL_ROUTE = "/api/tree/evo/cancel"
EVO_SUMMARY_ROUTE = "/api/tree/evo/summary"
EVO_BRANCH_ROUTE = "/api/tree/evo/branch"
EVO_SITE_ROUTE = "/api/tree/evo/site"
EVO_PAIR_ROUTE = "/api/tree/evo/pair"
EVO_TRAIT_ROUTE = "/api/tree/evo/trait"
EVO_EXPORT_CSV_ROUTE = "/api/tree/evo/export/csv"

EVO_LANE = "tree_evo"
EVO_FAST_PATH_CELLS = 1_500_000
EVO_MAX_RUN_CACHE = 4
EVO_PROGRESS_COALESCE_SECONDS = 0.15
EVO_MAX_DISCRETE_CARDINALITY = 24
EVO_METHOD_LABELS = {
    "parsimony": "Fitch Parsimony",
    "ml_lg": "ML (LG + G4)",
    "ml_wag": "ML (WAG + G4)",
    "ml_jtt": "ML (JTT + G4)",
}
_EVO_SESSION_INIT_LOCK = threading.Lock()
_EVO_RESIDUE_RGBA = {aa: hex_to_rgba(color, 1.0) for aa, color in RESIDUE_COLORS.items()}
_EVO_PAIR_PALETTE_RGBA = tuple(hex_to_rgba(color, 1.0) for color in PAIR_STATE_PALETTE)
_EVO_NOISE_RGBA = tuple(float(c) for c in NOISE_COLOR)
# The ways a tree_select request combines its nodes with the selection the network has.
SELECT_MODES = ("replace", "add", "toggle")
# What a gesture's id may be made of: letters, digits, "_" and "-" (the page's events quote it, so no escapes).
GESTURE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
# The event that says the colours (or which nodes are hidden, or the clusters) are not what the page was sent.
COLORS_EVENT = "tree_colors_changed"
# A colour change is announced this long after the last one seen, so that a command that draws in a burst sends one event.
COLOR_COALESCE_SECONDS = 0.15

# The trees Tree View can show, and the one it shows when it is not asked for another: the guide tree when the loaded
# alignment has one, else the one built from the network's edges.
SOURCE_THRESHOLD = "threshold"
SOURCE_GUIDE = "guide"
SOURCE_UPLOADED = "uploaded"
SOURCES = (SOURCE_THRESHOLD, SOURCE_GUIDE, SOURCE_UPLOADED)

# A tree is saved before the alignment is merged, so a finished alignment is as new as its tree, or newer. This
# many seconds of difference are the file system's and the clocks', not a sign that the alignment is older.
STALE_TOLERANCE_SECONDS = 2.0
# What of the tree's notes the page is sent: a handful of short lines about the run.
MAX_NOTES, MAX_NOTE_NAME, MAX_NOTE_VALUE = 40, 64, 600

# The tree last read, by the file's place, size and modification time, so that a page opened again, or the
# same page asking twice, does not parse the file again.
_TREE_CACHE = {"key": None, "tree": None}
_TREE_CACHE_LOCK = threading.Lock()


def loaded_alignment(viewer):
    """The Viewer's alignment manager and the path of its alignment file, or (None, None) when none loaded.

    An alignment that failed to load is not one: the tree follows the alignment the Viewer holds, and a
    failed one holds nothing.
    """
    alignment = getattr(viewer, "alignment", None)
    if alignment is None or getattr(alignment, "aln", None) is None:
        return None, None
    path = getattr(alignment, "msa_file", None)
    if not path or not str(path).strip():
        return None, None
    return alignment, os.fspath(path)


def _read_cached(path):
    """The guide tree in the file ``path``, parsed once per version of the file."""
    status = os.stat(path)
    key = (os.path.abspath(path), status.st_size, status.st_mtime_ns)
    with _TREE_CACHE_LOCK:
        if _TREE_CACHE["key"] == key:
            return _TREE_CACHE["tree"]
    tree = read_guide_tree(path)
    with _TREE_CACHE_LOCK:
        _TREE_CACHE["key"], _TREE_CACHE["tree"] = key, tree
    return tree


def alignment_as_fasta_name(name):
    """The FASTA name an alignment file stands for: the sparse form ``..._sparse.h5`` or ``.h5`` is of the ``.fasta``."""
    lowered = name.lower()
    if lowered.endswith("_sparse.h5"):
        return name[: -len("_sparse.h5")] + ".fasta"
    if lowered.endswith(".h5"):
        return name[: -len(".h5")] + ".fasta"
    return name


def _set_name_of_tree(tree_path):
    """The ``<set>_[<model>]`` part of a tree's file name, which the alignment it follows shares."""
    return os.path.basename(tree_path)[: -len("_guide_tree.nex")]


def written_time(text):
    """The seconds since the epoch of a tree's WRITTEN note (``2026-11-05 14:03:22 -0500``), or None."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    for candidate, pattern in ((text, "%Y-%m-%d %H:%M:%S %z"), (text[:19], "%Y-%m-%d %H:%M:%S")):
        try:
            return datetime.datetime.strptime(candidate, pattern).timestamp()
        except ValueError:
            continue
    return None


def _packed(array, dtype):
    """Base64 of the array's little-endian bytes: what the page reads as a typed array."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def consistency(tree, alignment, msa_path, tree_path, viewer_node, network_size):
    """How the tree fits the loaded alignment and the network: (counts, warnings).

    counts are plain numbers for the page to say. Each warning is a dict with a ``code`` and the values its
    sentence needs; a mismatch is shown as a warning and never stops the tree from being drawn.
    """
    warnings = []
    name = os.path.basename(msa_path)

    note = tree.notes.get("ALIGNMENT")
    if note is not None:
        if note.casefold() != alignment_as_fasta_name(name).casefold():
            warnings.append({"code": "alignment_differs", "tree": note, "loaded": name})
    else:
        # A tree saved before the tool recorded its alignment: its set and model, against the alignment's name.
        sequence_set, model = tree.notes.get("SEQUENCE_SET"), tree.notes.get("MODEL")
        if sequence_set is not None and model is not None:
            written, loaded = f"{sequence_set}_[{model}]", _set_name_of_tree(tree_path)
            if written.casefold() != loaded.casefold():
                warnings.append({"code": "name_differs", "tree": written, "loaded": loaded})

    tree_time = written_time(tree.notes.get("WRITTEN"))
    try:
        alignment_time = os.path.getmtime(msa_path)
    except OSError:
        alignment_time = None
    if tree_time is not None and alignment_time is not None and alignment_time < tree_time - STALE_TOLERANCE_SECONDS:
        warnings.append({"code": "alignment_older"})

    shown = viewer_node >= 0
    in_network = int(np.count_nonzero(shown))
    leaves = tree.leaf_count
    not_in_tree = int(network_size - len(np.unique(viewer_node[shown])))
    counts = {
        "leaves": leaves,
        "nodes": tree.node_count,
        "leaves_in_network": in_network,
        "leaves_not_in_network": leaves - in_network,
        "network_nodes": int(network_size),
        "network_nodes_not_in_tree": not_in_tree,
    }
    if counts["leaves_not_in_network"]:
        warnings.append({"code": "leaves_not_in_network", "count": counts["leaves_not_in_network"]})
    if not_in_tree:
        warnings.append({"code": "network_nodes_not_in_tree", "count": not_in_tree})
    aligned = getattr(alignment, "aligned_node_mask", None)
    if aligned is not None and len(aligned) == network_size and in_network:
        outside = int(in_network - np.count_nonzero(np.asarray(aligned, dtype=bool)[viewer_node[shown]]))
        counts["leaves_not_in_alignment"] = outside
        if outside:
            warnings.append({"code": "leaves_not_in_alignment", "count": outside})
    return counts, warnings


def locate_tree(viewer):
    """Where the tree of the loaded alignment should be, said without reading it.

    ``status`` is "no_alignment" (none loaded), "unnamed_alignment" (the alignment's name is not the tool's, so
    it has no tree; ``alignment`` names it), "no_tree" (the file the name leads to is not there) or "present"
    (something is there; whether it is a tree is for tree_state to find out). The last two come with
    ``alignment`` and ``tree_path``, the absolute path of the expected file.
    """
    alignment, msa_path = loaded_alignment(viewer)
    if alignment is None:
        return {"status": "no_alignment"}
    name = os.path.basename(msa_path)
    tree_path = guide_tree_path_for_alignment(msa_path)
    if tree_path is None:
        return {"status": "unnamed_alignment", "alignment": name}
    base = {"alignment": name, "tree_path": os.path.abspath(tree_path)}
    return {"status": "present" if os.path.exists(tree_path) else "no_tree", **base}


def guide_viewer_node(tree, headers):
    """The node of the network each leaf of the guide tree names, by exact full header, or -1 (an int32 array)."""
    node_of = {}
    for node, header in enumerate(headers):
        node_of.setdefault(str(header), node)
    return np.fromiter((node_of.get(label, -1) for label in tree.labels), dtype=np.int32, count=tree.leaf_count)


def guide_state(viewer):
    """What the Tree View page is sent for the guide tree: the tree of the loaded alignment, or why there is none to draw.

    ``status`` is "ok" (everything below is there), "no_alignment" (none loaded), "unnamed_alignment" (the
    alignment's name is not the tool's, so it has no tree), "no_tree" (the file the name leads to is not
    there), "unreadable" (it is there, but is not a tree this reader takes: ``reason``) or "no_overlap" (none
    of its leaves is a node of the network). The path of the expected file comes with every status that has one.
    """
    found = locate_tree(viewer)
    if found["status"] != "present":
        return found
    alignment, msa_path = loaded_alignment(viewer)
    tree_path = guide_tree_path_for_alignment(msa_path)
    base = {"alignment": found["alignment"], "tree_path": found["tree_path"]}
    try:
        tree = _read_cached(tree_path)
    except FileNotFoundError:
        return {"status": "no_tree", **base}
    except GuideTreeError as error:
        return {"status": "unreadable", "reason": str(error), **base}
    except OSError as error:
        return {"status": "unreadable", "reason": error.strerror or str(error), **base}

    headers = list(getattr(viewer, "full_headers", ()) or ())
    viewer_node = guide_viewer_node(tree, headers)
    counts, warnings = consistency(tree, alignment, msa_path, tree_path, viewer_node, len(headers))
    if not counts["leaves_in_network"]:
        return {"status": "no_overlap", "counts": counts, **base}
    return {
        "status": "ok",
        **base,
        "name": tree.name,
        "rooted": tree.rooted,
        "has_lengths": tree.has_lengths,
        "notes": {
            str(key)[:MAX_NOTE_NAME]: str(value)[:MAX_NOTE_VALUE] for key, value in list(tree.notes.items())[:MAX_NOTES]
        },
        "counts": counts,
        "warnings": warnings,
        "parent": _packed(tree.parent, "<i4"),
        "length": _packed(tree.length, "<f4"),
        "support": _packed(tree.support, "i1"),
        "viewer_node": _packed(viewer_node, "<i4"),
        "labels": tree.labels,
    }


# ---- The threshold tree: single linkage over the network's edges --------------------------------------------------

# The threshold tree last built, kept for as long as the network's edge order is: it is the same object until the
# network is drawn again, so a new network (or a new score) builds a new tree. A weak reference, so that the tree
# does not keep a replaced network's edges alive.
_THRESHOLD_CACHE = {"order": None, "count": 0, "built": None}
_THRESHOLD_LOCK = threading.Lock()


def edge_order_of(viewer):
    """The Viewer's edges by descending score (desktop.Viewer_Edges.EdgeOrder), or None when it has no edges."""
    layer = getattr(viewer, "edge_layer", None)
    return getattr(layer, "order", None) if layer is not None else None


def threshold_unavailable(viewer):
    """Why the threshold tree cannot be built, as a status ("no_network", "no_edges"), or None when it can."""
    if not getattr(viewer, "full_headers", None):
        return "no_network"
    order = edge_order_of(viewer)
    if order is None or not len(order):
        return "no_edges"
    return None


def _kept_edges(viewer):
    """How the edges the network keeps were chosen: ``{"kept": "threshold", "cutoff"}`` for a layout that keeps the
    edges at or above a cutoff, or ``{"kept": "top_k", "k"}`` for one that keeps each node's best k (UMAP, PaCMAP)."""
    from desktop.Viewer_State import knn_topology_layout, strongest_edge_limit

    import EMAPSSN_Config as cfg

    if knn_topology_layout(cfg):
        return {"kept": "top_k", "k": int(strongest_edge_limit(cfg))}
    cutoff = getattr(viewer, "min_threshold", None)
    return {"kept": "threshold", "cutoff": None if cutoff is None else float(cutoff)}


def _build_threshold(order, headers):
    """The page's payload for the threshold tree of ``order`` and the facts about it, built once (threshold_state)."""
    from utilities.Threshold_Tree import threshold_tree

    started = time.perf_counter()
    count = len(headers)
    tree = threshold_tree(order.edges, order.scores, count, check=False)
    labels = [str(headers[node]) for node in tree.leaf_order]
    payload = {
        "status": "ok",
        "source": SOURCE_THRESHOLD,
        "name": None,
        "rooted": True,
        "has_lengths": True,
        "notes": {},
        "counts": {
            "leaves": count, "nodes": tree.node_count, "leaves_in_network": count, "leaves_not_in_network": 0,
            "network_nodes": count, "network_nodes_not_in_tree": 0,
        },
        "warnings": [],
        "parent": _packed(tree.parent, "<i4"),
        "length": _packed(tree.length, "<f4"),
        "support": _packed(np.full(tree.node_count, -1), "i1"),
        "viewer_node": _packed(tree.leaf_order, "<i4"),
        "score": _packed(tree.height, "<f4"),
        "labels": labels,
    }
    details = {
        "edges": int(len(order)),
        "groups": tree.groups,
        "top": tree.top,
        "bottom": tree.bottom,
        "root_score": tree.root_score,
        "forest": tree.groups > 1,
        "build_seconds": round(time.perf_counter() - started, 3),
    }
    return payload, details


def threshold_state(viewer):
    """What the Tree View page is sent for the tree of the network's own edges: single linkage over them, strongest first.

    ``status`` is "ok", or "no_network" / "no_edges" when there is nothing to build it from. Built the first time it
    is asked for and kept for as long as the Viewer keeps that network's edge order. The leaves are the network's
    nodes, in the tree's leaf order (``viewer_node`` says which), and ``score`` is each tree node's height, the score
    at which its groups first share an edge, in the same post-order as ``parent``. ``threshold`` holds what the page
    says about the tree: the score the Viewer's slider is at now (``current``), the highest score of the edges
    (``top``, where the leaves stand) and the lowest join (``bottom``), whether the network falls into separate
    groups (``forest``, ``groups``; the forest's root is at ``root_score``), how the kept edges were chosen
    (``kept``, with ``cutoff`` or ``k``), the kind of score, and the seconds the build took.
    """
    reason = threshold_unavailable(viewer)
    if reason is not None:
        return {"status": reason, "source": SOURCE_THRESHOLD}
    order = edge_order_of(viewer)
    headers = list(viewer.full_headers)
    with _THRESHOLD_LOCK:
        cache = _THRESHOLD_CACHE
        reference = cache["order"]
        if reference is None or reference() is not order or cache["count"] != len(headers):
            cache["built"] = _build_threshold(order, headers)
            cache["order"], cache["count"] = weakref.ref(order), len(headers)
        payload, details = cache["built"]
    current = getattr(viewer, "current_slider_threshold", None)
    info = {
        **details,
        **_kept_edges(viewer),
        "score_kind": "blast" if getattr(viewer, "is_evalue", False) else "similarity",
        "current": None if current is None else float(current),
    }
    return {**payload, "threshold": info}


# ---- An uploaded tree: a tree the user opened in the page, matched to the network by full sequence name ----------------

# The most of the report's lists the page is sent: the labels that could not be matched uniquely, and the examples shown
# beside each other when nothing matched. The page has every label itself, so it lists the unmatched ones in full.
MAX_REPORTED_LABELS = 1000
MAX_EXAMPLES = 5
# What of a file's own words the Viewer keeps: its name, its format, a tree's name, and the notations it used.
MAX_TEXT, MAX_WARNINGS, MAX_DIALECTS = 260, 20, 20
# Bounds on imported branch/node data: multi-slot support sets and columnar typed annotations.
MAX_SUPPORT_SLOTS, MAX_SUPPORT_NAME = 8, 60
MAX_ATTRIBUTES, MAX_ATTR_KEY, MAX_ATTR_VALUE, MAX_ATTR_CATEGORIES = 64, 64, 300, 256
MAX_TEXT_ATTR_CHARS = 16 * 1024 * 1024
ATTR_KINDS = ("number", "range", "category", "text")
# The notes of a refused upload; the page says each in its own words.
UPLOAD_REFUSALS = (
    "bad_request", "too_large", "no_leaves", "too_few_leaves", "too_many_leaves", "bad_labels", "empty_label", "label_too_long",
    "duplicate_label", "bad_arrays", "size_mismatch", "too_many_nodes", "not_post_order", "leaf_count_mismatch", "bad_length",
    "bad_support", "bad_rooted", "bad_text", "bad_warnings", "bad_clade_names",
    "bad_support_sets", "bad_attributes", "bad_node_colors", "too_many_trees",
)

_UPLOAD_LOCK = threading.Lock()


class UploadRefused(ValueError):
    """An upload that is not a tree the Viewer takes: ``note`` is one of UPLOAD_REFUSALS, ``detail`` the facts a sentence needs."""

    def __init__(self, note, **detail):
        super().__init__(note)
        self.note = note
        self.detail = detail


def _action_limit():
    """The largest request body the web server reads: an upload is no larger."""
    from web_ui import Web_Server

    return int(Web_Server.MAX_ACTION_BYTES)


def _text_of(value, *, limit=MAX_TEXT):
    """A file's own word (a name, a format) as one line of at most ``limit`` characters; a value that is no text refuses the upload."""
    if not isinstance(value, str):
        raise UploadRefused("bad_text")
    return "".join(" " if character.isspace() or ord(character) < 32 else character for character in value).strip()[:limit]


def _array_of(value, name, kinds, element_size):
    """The array a payload names ``name``: a list of numbers, or the base64 of their little-endian bytes (``element_size``
    bytes each). Returns a NumPy array; anything else, or a list holding anything but numbers of ``kinds``, refuses."""
    if isinstance(value, str):
        try:
            raw = base64.b64decode(value.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError):
            raise UploadRefused("bad_arrays", array=name) from None
        if len(raw) % element_size:
            raise UploadRefused("size_mismatch", array=name)
        dtype = {"parent": "<i4", "length": "<f4", "support": "i1"}[name]
        return np.frombuffer(raw, dtype=dtype)
    if not isinstance(value, list):
        raise UploadRefused("bad_arrays", array=name)
    try:
        array = np.asarray(value)
    except (ValueError, OverflowError):
        raise UploadRefused("bad_arrays", array=name) from None
    if array.ndim != 1 or array.dtype.kind not in kinds:
        # An empty list is a list of nothing, whatever dtype NumPy gives it.
        if not (array.ndim == 1 and array.size == 0):
            raise UploadRefused("bad_arrays", array=name)
    return array


def _clade_names_of(value, parent, internal):
    """The names of internal nodes: {node: name} from a dict (keys are node numbers, in text) or a list of [node, name]."""
    if value is None:
        return {}
    pairs = value.items() if isinstance(value, dict) else value
    if not isinstance(value, (dict, list)):
        raise UploadRefused("bad_clade_names")
    names = {}
    for pair in pairs:
        try:
            node, name = pair
            node = int(node) if isinstance(node, str) and node.lstrip("-").isdigit() else node
        except (TypeError, ValueError):
            raise UploadRefused("bad_clade_names") from None
        if not _is_node_number(node) or not 0 <= int(node) < len(parent) or not internal[int(node)] or not isinstance(name, str):
            raise UploadRefused("bad_clade_names")
        if len(name) > MAX_LABEL_CHARACTERS:
            raise UploadRefused("label_too_long", limit=MAX_LABEL_CHARACTERS)
        names[int(node)] = name
    return names


def _typed_bytes_or_list(value, dtype, element_size, kinds, refusal, *, allow_none_as_nan=False):
    """Decode a base64 packed buffer or a flat JSON list into a 1D NumPy array, or raise ``UploadRefused(refusal)``."""
    if isinstance(value, str):
        try:
            raw = base64.b64decode(value.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError):
            raise UploadRefused(refusal) from None
        if len(raw) % element_size:
            raise UploadRefused(refusal)
        return np.frombuffer(raw, dtype=dtype).copy()
    if not isinstance(value, list):
        raise UploadRefused(refusal)
    if allow_none_as_nan:
        cleaned = []
        for entry in value:
            if entry is None:
                cleaned.append(np.nan)
            elif isinstance(entry, bool) or not isinstance(entry, (int, float, np.integer, np.floating)):
                raise UploadRefused(refusal)
            else:
                cleaned.append(float(entry))
        return np.asarray(cleaned, dtype=dtype)
    for entry in value:
        if isinstance(entry, bool):
            raise UploadRefused(refusal)
    try:
        array = np.asarray(value)
    except (ValueError, OverflowError):
        raise UploadRefused(refusal) from None
    if array.ndim != 1 or (array.size and array.dtype.kind not in kinds):
        raise UploadRefused(refusal)
    if kinds == "iu":
        # Reject floats sneaking into an integer list and out-of-range integer values.
        info = np.iinfo(np.dtype(dtype))
        if array.size and (int(array.min()) < info.min or int(array.max()) > info.max):
            raise UploadRefused(refusal)
    return array.astype(dtype, copy=True)


def _sparse_nodes_of(value, node_count, refusal):
    """Strictly ascending unique node indices in ``0..node_count - 1`` as ``<i4``."""
    nodes = _typed_bytes_or_list(value, "<i4", 4, "iu", refusal)
    if nodes.size < 1 or nodes.size > node_count:
        raise UploadRefused(refusal)
    if int(nodes[0]) < 0 or int(nodes[-1]) >= node_count:
        raise UploadRefused(refusal)
    if nodes.size > 1 and not bool(np.all(nodes[1:] > nodes[:-1])):
        raise UploadRefused(refusal)
    return nodes


def _scope_of(mask, internal):
    """Whether populated nodes are ``"internal"``, ``"leaf"``, or ``"both"``."""
    has_internal = bool(np.any(mask & internal))
    has_leaf = bool(np.any(mask & ~internal))
    if has_internal and has_leaf:
        return "both"
    return "internal" if has_internal else "leaf"


def _support_sets_of(value, support8, support_name, internal):
    """Validate imported multi-slot support sets (or synthesize one from ``support8`` when omitted)."""
    count = len(internal)
    if value is None:
        present = support8 >= 0
        if not bool(np.any(present)):
            return []
        raw = np.where(present, support8.astype("<f4"), np.float32(np.nan)).astype("<f4")
        valid = raw[present]
        return [SimpleNamespace(
            name=support_name or "Support", scale=1, raw=raw, support=support8.copy(),
            count=int(valid.size), min=float(valid.min()), max=float(valid.max()),
        )]
    if not isinstance(value, list) or len(value) > MAX_SUPPORT_SLOTS:
        raise UploadRefused("bad_support_sets")
    f32_max = float(np.finfo(np.float32).max)
    sets = []
    for item in value:
        if not isinstance(item, dict):
            raise UploadRefused("bad_support_sets")
        raw_name = item.get("name", "")
        if not isinstance(raw_name, str):
            raise UploadRefused("bad_support_sets")
        name = _text_of(raw_name, limit=MAX_SUPPORT_NAME) or f"Support {len(sets) + 1}"
        scale = item.get("scale")
        if scale is not None and (isinstance(scale, bool) or scale not in (1, 100)):
            raise UploadRefused("bad_support_sets")
        raw64 = _typed_bytes_or_list(item.get("raw"), "<f8", 8, "iuf", "bad_support_sets", allow_none_as_nan=True) if isinstance(item.get("raw"), list) else None
        if raw64 is not None:
            if len(raw64) != count:
                raise UploadRefused("bad_support_sets")
            present = ~np.isnan(raw64)
            if np.any(np.isinf(raw64)) or (present.any() and float(np.abs(raw64[present]).max()) > f32_max):
                raise UploadRefused("bad_support_sets")
            raw = raw64.astype("<f4")
        else:
            raw = _typed_bytes_or_list(item.get("raw"), "<f4", 4, "iuf", "bad_support_sets")
            if len(raw) != count:
                raise UploadRefused("bad_support_sets")
            if np.any(np.isinf(raw)):
                raise UploadRefused("bad_support_sets")
            present = ~np.isnan(raw)
        if np.any(present & ~internal):
            raise UploadRefused("bad_support_sets")
        raw = np.where(present, raw, np.float32(np.nan)).astype("<f4", copy=False)
        sup = _typed_bytes_or_list(item.get("support"), "i1", 1, "iu", "bad_support_sets")
        if len(sup) != count or np.any(sup < -1) or np.any(sup > 100) or np.any((sup >= 0) & ~internal):
            raise UploadRefused("bad_support_sets")
        valid = raw[present]
        valid_count = int(valid.size)
        sets.append(SimpleNamespace(
            name=name, scale=scale, raw=raw, support=sup,
            count=valid_count,
            min=float(valid.min()) if valid_count else None,
            max=float(valid.max()) if valid_count else None,
        ))
    return sets


def _float32_checked(value, expected_len, refusal, *, allow_nan=False):
    """Decode a float32 array (from base64 `<f4` or JSON list) and verify finiteness and length."""
    f32_max = float(np.finfo(np.float32).max)
    if isinstance(value, list):
        arr64 = _typed_bytes_or_list(value, "<f8", 8, "iuf", refusal, allow_none_as_nan=allow_nan)
        if len(arr64) != expected_len or np.any(np.isinf(arr64)):
            raise UploadRefused(refusal)
        present = ~np.isnan(arr64)
        if not allow_nan and not bool(np.all(present)):
            raise UploadRefused(refusal)
        if present.any() and float(np.abs(arr64[present]).max()) > f32_max:
            raise UploadRefused(refusal)
        return arr64.astype("<f4")
    arr = _typed_bytes_or_list(value, "<f4", 4, "iuf", refusal)
    if len(arr) != expected_len or np.any(np.isinf(arr)):
        raise UploadRefused(refusal)
    if not allow_nan and bool(np.any(np.isnan(arr))):
        raise UploadRefused(refusal)
    if allow_nan:
        arr = np.where(np.isnan(arr), np.float32(np.nan), arr).astype("<f4", copy=False)
    return arr


def _attributes_of(value, internal):
    """Validate columnar node/branch annotations (number, range, category, text)."""
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_ATTRIBUTES:
        raise UploadRefused("bad_attributes")
    node_count = len(internal)
    seen_keys = set()
    total_text_chars = 0
    attributes = []
    for item in value:
        if not isinstance(item, dict):
            raise UploadRefused("bad_attributes")
        raw_key = item.get("key")
        if not isinstance(raw_key, str):
            raise UploadRefused("bad_attributes")
        key = _text_of(raw_key, limit=MAX_ATTR_KEY)
        if not key or key in seen_keys:
            raise UploadRefused("bad_attributes")
        seen_keys.add(key)
        kind = item.get("kind")
        encoding = item.get("encoding")
        if kind not in ATTR_KINDS or encoding not in ("dense", "sparse"):
            raise UploadRefused("bad_attributes")
        if kind == "text" and encoding != "sparse":
            raise UploadRefused("bad_attributes")
        if kind == "number":
            if encoding == "dense":
                values = _float32_checked(item.get("values"), node_count, "bad_attributes", allow_nan=True)
                present = ~np.isnan(values)
                if not bool(np.any(present)):
                    raise UploadRefused("bad_attributes")
                valid = values[present]
                attributes.append(SimpleNamespace(
                    key=key, kind=kind, encoding=encoding, scope=_scope_of(present, internal),
                    count=int(valid.size), min=float(valid.min()), max=float(valid.max()),
                    nodes=None, values=values,
                ))
            else:
                nodes = _sparse_nodes_of(item.get("nodes"), node_count, "bad_attributes")
                values = _float32_checked(item.get("values"), len(nodes), "bad_attributes", allow_nan=False)
                present = np.zeros(node_count, dtype=bool)
                present[nodes] = True
                attributes.append(SimpleNamespace(
                    key=key, kind=kind, encoding=encoding, scope=_scope_of(present, internal),
                    count=int(len(nodes)), min=float(values.min()), max=float(values.max()),
                    nodes=nodes, values=values,
                ))
        elif kind == "range":
            if encoding == "dense":
                low = _float32_checked(item.get("low"), node_count, "bad_attributes", allow_nan=True)
                high = _float32_checked(item.get("high"), node_count, "bad_attributes", allow_nan=True)
                present = ~np.isnan(low)
                if not bool(np.array_equal(present, ~np.isnan(high))) or not bool(np.any(present)):
                    raise UploadRefused("bad_attributes")
                if bool(np.any(low[present] > high[present])):
                    raise UploadRefused("bad_attributes")
                attributes.append(SimpleNamespace(
                    key=key, kind=kind, encoding=encoding, scope=_scope_of(present, internal),
                    count=int(np.count_nonzero(present)), min=float(low[present].min()), max=float(high[present].max()),
                    nodes=None, low=low, high=high,
                ))
            else:
                nodes = _sparse_nodes_of(item.get("nodes"), node_count, "bad_attributes")
                low = _float32_checked(item.get("low"), len(nodes), "bad_attributes", allow_nan=False)
                high = _float32_checked(item.get("high"), len(nodes), "bad_attributes", allow_nan=False)
                if bool(np.any(low > high)):
                    raise UploadRefused("bad_attributes")
                present = np.zeros(node_count, dtype=bool)
                present[nodes] = True
                attributes.append(SimpleNamespace(
                    key=key, kind=kind, encoding=encoding, scope=_scope_of(present, internal),
                    count=int(len(nodes)), min=float(low.min()), max=float(high.max()),
                    nodes=nodes, low=low, high=high,
                ))
        elif kind == "category":
            raw_cats = item.get("categories")
            if not isinstance(raw_cats, list) or not 1 <= len(raw_cats) <= MAX_ATTR_CATEGORIES:
                raise UploadRefused("bad_attributes")
            categories = []
            seen_cats = set()
            for entry in raw_cats:
                if not isinstance(entry, str):
                    raise UploadRefused("bad_attributes")
                cleaned = _text_of(entry, limit=MAX_ATTR_VALUE)
                if not cleaned or cleaned in seen_cats:
                    raise UploadRefused("bad_attributes")
                seen_cats.add(cleaned)
                categories.append(cleaned)
            cat_count = len(categories)
            if encoding == "dense":
                codes = _typed_bytes_or_list(item.get("codes"), "<i2", 2, "iu", "bad_attributes")
                if len(codes) != node_count or bool(np.any(codes < -1)) or bool(np.any(codes >= cat_count)):
                    raise UploadRefused("bad_attributes")
                present = codes >= 0
                if not bool(np.any(present)):
                    raise UploadRefused("bad_attributes")
                valid_codes = codes[present]
                attributes.append(SimpleNamespace(
                    key=key, kind=kind, encoding=encoding, scope=_scope_of(present, internal),
                    count=int(valid_codes.size), categories=categories,
                    category_counts=np.bincount(valid_codes, minlength=cat_count).tolist(),
                    nodes=None, codes=codes,
                ))
            else:
                nodes = _sparse_nodes_of(item.get("nodes"), node_count, "bad_attributes")
                codes = _typed_bytes_or_list(item.get("codes"), "<i2", 2, "iu", "bad_attributes")
                if len(codes) != len(nodes) or bool(np.any(codes < 0)) or bool(np.any(codes >= cat_count)):
                    raise UploadRefused("bad_attributes")
                present = np.zeros(node_count, dtype=bool)
                present[nodes] = True
                attributes.append(SimpleNamespace(
                    key=key, kind=kind, encoding=encoding, scope=_scope_of(present, internal),
                    count=int(len(nodes)), categories=categories,
                    category_counts=np.bincount(codes, minlength=cat_count).tolist(),
                    nodes=nodes, codes=codes,
                ))
        else:  # text (sparse)
            nodes = _sparse_nodes_of(item.get("nodes"), node_count, "bad_attributes")
            raw_values = item.get("values")
            if not isinstance(raw_values, list) or len(raw_values) != len(nodes):
                raise UploadRefused("bad_attributes")
            values = []
            for entry in raw_values:
                if not isinstance(entry, str):
                    raise UploadRefused("bad_attributes")
                cleaned = _text_of(entry, limit=MAX_ATTR_VALUE)
                total_text_chars += len(cleaned)
                if total_text_chars > MAX_TEXT_ATTR_CHARS:
                    raise UploadRefused("bad_attributes")
                values.append(cleaned)
            present = np.zeros(node_count, dtype=bool)
            present[nodes] = True
            attributes.append(SimpleNamespace(
                key=key, kind=kind, encoding=encoding, scope=_scope_of(present, internal),
                count=int(len(nodes)), nodes=nodes, values=values,
            ))
    return attributes


def _node_colors_of(value, node_count):
    """Validate optional sparse RGB colours per node (FigTree !color / PhyloXML color)."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise UploadRefused("bad_node_colors")
    nodes = _sparse_nodes_of(value.get("nodes"), node_count, "bad_node_colors")
    rgb = _typed_bytes_or_list(value.get("rgb"), "u1", 1, "iu", "bad_node_colors")
    if len(rgb) != len(nodes) * 3:
        raise UploadRefused("bad_node_colors")
    return SimpleNamespace(nodes=nodes, rgb=rgb)


def _upload_extra_weight(data):
    """Approximate serialized byte weight of optional ``support_sets``, ``attributes``, ``clade_names`` and ``node_colors``."""
    weight = 0
    support_sets = data.get("support_sets")
    if isinstance(support_sets, list):
        for item in support_sets:
            if isinstance(item, dict):
                for key in ("raw", "support"):
                    val = item.get(key)
                    weight += len(val) if isinstance(val, str) else 12 * len(val) if isinstance(val, list) else 0
    attributes = data.get("attributes")
    if isinstance(attributes, list):
        for item in attributes:
            if isinstance(item, dict):
                for key in ("nodes", "values", "low", "high", "codes"):
                    val = item.get(key)
                    if isinstance(val, str):
                        weight += len(val)
                    elif isinstance(val, list):
                        weight += sum(len(s) + 4 if isinstance(s, str) else 12 for s in val)
    node_colors = data.get("node_colors")
    if isinstance(node_colors, dict):
        for key in ("nodes", "rgb"):
            val = node_colors.get(key)
            weight += len(val) if isinstance(val, str) else 6 * len(val) if isinstance(val, list) else 0
    clade_names = data.get("clade_names")
    if isinstance(clade_names, dict):
        weight += sum(len(v) + 12 for v in clade_names.values() if isinstance(v, str))
    return weight


def _serialize_attribute(attr):
    """Pack one validated columnar attribute into the JSON payload sent to Tree View."""
    base = {"key": attr.key, "kind": attr.kind, "encoding": attr.encoding, "scope": attr.scope, "count": attr.count}
    if attr.kind == "number":
        base.update(min=attr.min, max=attr.max, values=_packed(attr.values, "<f4"))
        if attr.nodes is not None:
            base["nodes"] = _packed(attr.nodes, "<i4")
    elif attr.kind == "range":
        base.update(min=attr.min, max=attr.max, low=_packed(attr.low, "<f4"), high=_packed(attr.high, "<f4"))
        if attr.nodes is not None:
            base["nodes"] = _packed(attr.nodes, "<i4")
    elif attr.kind == "category":
        base.update(categories=list(attr.categories), category_counts=list(attr.category_counts), codes=_packed(attr.codes, "<i2"))
        if attr.nodes is not None:
            base["nodes"] = _packed(attr.nodes, "<i4")
    else:
        base.update(nodes=_packed(attr.nodes, "<i4"), values=list(attr.values))
    return base


def validate_upload(data):
    """The tree a ``tree_upload`` request holds, checked from nothing (the page is never trusted), or UploadRefused.

    ``data`` is {"name", "labels", "parent", "length", "support", "rooted"} and, optionally, "format", "tree_name",
    "clade_names", "dialects", "support_name", "root_stated", "has_lengths" and "warnings" (each of the reader's {"code", "count"}).
    ``root_stated`` says whether the file said it (else the root's branches decided ``rooted``). ``parent``, ``length`` and ``support`` are lists of numbers or the base64 of their bytes ("<i4", "<f4", "i1"), one
    entry for each node of the tree. A tree is accepted when:
    its size is within the web server's limit for a request, and it has 2 to MAX_LEAVES leaves and at most twice as many
    nodes; every label is a text of 1 to MAX_LABEL_CHARACTERS characters and no two are the same; the three arrays have one
    entry for each node; the nodes are in post-order, every parent after its child and the last node the one root, so
    that the nodes form one tree and no cycle; the number of leaves (nodes with no child) is the number of labels; every
    length is finite, not negative and fits 4 bytes; every support is -1 or 0 to 100; and ``rooted`` is true, false or null.
    Returns a SimpleNamespace of what is kept: the texts, ``labels``, ``parent`` (int32), ``length`` (float32), ``support``
    (int8), ``rooted``, ``has_lengths``, ``clade_names``, ``warnings`` and ``fingerprint``.
    """
    leaf_limit, label_limit = MAX_LEAVES, MAX_LABEL_CHARACTERS
    if not isinstance(data, dict):
        raise UploadRefused("bad_request")
    labels = data.get("labels")
    if not isinstance(labels, list):
        raise UploadRefused("bad_labels")
    if len(labels) > leaf_limit:
        raise UploadRefused("too_many_leaves", limit=leaf_limit)
    # What the request weighs, as near as can be told without writing it out again: the largest the server reads.
    weight = sum(len(label) + 4 for label in labels if isinstance(label, str))
    for key in ("parent", "length", "support"):
        value = data.get(key)
        weight += len(value) if isinstance(value, str) else 12 * len(value) if isinstance(value, list) else 0
    weight += _upload_extra_weight(data)
    if weight > _action_limit():
        raise UploadRefused("too_large", limit=_action_limit())

    name = _text_of(data.get("name", ""))
    file_format = _text_of(data.get("format", ""), limit=40)
    tree_name = _text_of(data.get("tree_name", ""))
    support_name = _text_of(data.get("support_name", ""), limit=60)
    rooted = data.get("rooted")
    if rooted is not None and not isinstance(rooted, bool):
        raise UploadRefused("bad_rooted")
    root_stated = data.get("root_stated", False)
    if not isinstance(root_stated, bool):
        raise UploadRefused("bad_rooted")

    if len(labels) < 1:
        raise UploadRefused("no_leaves")
    if len(labels) < 2:
        raise UploadRefused("too_few_leaves")
    seen = {}
    for index, label in enumerate(labels):
        if not isinstance(label, str):
            raise UploadRefused("bad_labels")
        if not label:
            raise UploadRefused("empty_label", leaf=index)
        if len(label) > label_limit:
            raise UploadRefused("label_too_long", leaf=index, limit=label_limit)
        if label in seen:
            raise UploadRefused("duplicate_label", label=label[:120], first=seen[label], second=index)
        seen[label] = index

    parent = _array_of(data.get("parent"), "parent", "iu", 4)
    length = _array_of(data.get("length"), "length", "iuf", 4)
    support = _array_of(data.get("support"), "support", "iu", 1)
    count = len(parent)
    if len(length) != count or len(support) != count:
        raise UploadRefused("size_mismatch", nodes=count, lengths=len(length), supports=len(support))
    if count > 2 * leaf_limit:
        raise UploadRefused("too_many_nodes", limit=2 * leaf_limit)
    if count < len(labels):
        raise UploadRefused("leaf_count_mismatch", leaves=len(labels), found=0)

    parent = parent.astype(np.int64, copy=False)
    # Post-order: every node but the last has a parent that comes after it, and the last has none. So following parents
    # only ever goes up the numbers, ends at the last node, and there is one root and no cycle.
    if parent[-1] != -1:
        raise UploadRefused("not_post_order", node=count - 1)
    if count > 1:
        above = parent[:-1]
        bad = np.flatnonzero((above <= np.arange(count - 1)) | (above >= count))
        if bad.size:
            raise UploadRefused("not_post_order", node=int(bad[0]))
    child_counts = np.bincount(parent[:-1], minlength=count) if count > 1 else np.zeros(count, dtype=np.int64)
    leaves = int(np.count_nonzero(child_counts == 0))
    if leaves != len(labels):
        raise UploadRefused("leaf_count_mismatch", leaves=len(labels), found=leaves)

    length = length.astype(np.float64, copy=False)
    if not np.all(np.isfinite(length)) or np.any(length < 0) or np.any(length > np.finfo(np.float32).max):
        raise UploadRefused("bad_length")
    support = support.astype(np.int64, copy=False)
    if np.any(support < -1) or np.any(support > 100):
        raise UploadRefused("bad_support")

    dialects = data.get("dialects", [])
    if not isinstance(dialects, list) or len(dialects) > MAX_DIALECTS:
        raise UploadRefused("bad_text")
    dialects = [_text_of(item, limit=40) for item in dialects]
    warnings = data.get("warnings", [])
    if not isinstance(warnings, list) or len(warnings) > MAX_WARNINGS:
        raise UploadRefused("bad_warnings")
    kept = []
    for warning in warnings:
        if not isinstance(warning, dict) or not isinstance(warning.get("code"), str) or len(warning["code"]) > 40:
            raise UploadRefused("bad_warnings")
        number = warning.get("count")
        if number is not None and not (_is_node_number(number) and 0 <= number <= 2**31):
            raise UploadRefused("bad_warnings")
        kept.append({"code": warning["code"]} if number is None else {"code": warning["code"], "count": int(number)})
    has_lengths = data.get("has_lengths")
    if has_lengths is None:
        has_lengths = bool(np.any(length > 0))
    elif not isinstance(has_lengths, bool):
        raise UploadRefused("bad_text")
    internal = child_counts > 0
    clade_names = _clade_names_of(data.get("clade_names"), parent, internal)
    parent32, length32, support8 = parent.astype("<i4"), length.astype("<f4"), support.astype("i1")
    support_sets = _support_sets_of(data.get("support_sets"), support8, support_name, internal)
    attributes = _attributes_of(data.get("attributes"), internal)
    node_colors = _node_colors_of(data.get("node_colors"), count)

    fingerprint = zlib.crc32(parent32.tobytes())
    fingerprint = zlib.crc32(length32.tobytes(), fingerprint)
    fingerprint = zlib.crc32(support8.tobytes(), fingerprint)
    fingerprint = zlib.crc32("\n".join(labels).encode("utf-8", "surrogatepass"), fingerprint)
    fingerprint = zlib.crc32(repr((name, file_format, tree_name, rooted, root_stated, has_lengths)).encode("utf-8", "surrogatepass"), fingerprint)
    if clade_names:
        fingerprint = zlib.crc32(repr(sorted(clade_names.items())).encode("utf-8", "surrogatepass"), fingerprint)
    for item in support_sets:
        fingerprint = zlib.crc32(repr((item.name, item.scale)).encode("utf-8", "surrogatepass"), fingerprint)
        fingerprint = zlib.crc32(item.raw.tobytes(), fingerprint)
        fingerprint = zlib.crc32(item.support.tobytes(), fingerprint)
    for attr in attributes:
        fingerprint = zlib.crc32(repr((attr.key, attr.kind, attr.encoding)).encode("utf-8", "surrogatepass"), fingerprint)
        if attr.nodes is not None:
            fingerprint = zlib.crc32(attr.nodes.tobytes(), fingerprint)
        if attr.kind == "number":
            fingerprint = zlib.crc32(attr.values.tobytes(), fingerprint)
        elif attr.kind == "range":
            fingerprint = zlib.crc32(attr.low.tobytes(), fingerprint)
            fingerprint = zlib.crc32(attr.high.tobytes(), fingerprint)
        elif attr.kind == "category":
            fingerprint = zlib.crc32(repr(attr.categories).encode("utf-8", "surrogatepass"), fingerprint)
            fingerprint = zlib.crc32(attr.codes.tobytes(), fingerprint)
        else:
            fingerprint = zlib.crc32("\n".join(attr.values).encode("utf-8", "surrogatepass"), fingerprint)
    if node_colors is not None:
        fingerprint = zlib.crc32(node_colors.nodes.tobytes(), fingerprint)
        fingerprint = zlib.crc32(node_colors.rgb.tobytes(), fingerprint)
    return SimpleNamespace(
        name=name, format=file_format, tree_name=tree_name, support_name=support_name, dialects=dialects, warnings=kept,
        labels=labels, parent=parent32, length=length32, support=support8, support_sets=support_sets,
        rooted=rooted, root_stated=root_stated, has_lengths=has_lengths, clade_names=clade_names,
        attributes=attributes, node_colors=node_colors, fingerprint=fingerprint,
    )


def match_labels(labels, headers):
    """Which node of the network each leaf label names, by full sequence name: (viewer_node, report). See ``_match``."""
    viewer_node, report, _ = _match(labels, headers)
    return viewer_node, report


def _match(labels, headers):
    """Which node of the network each leaf label names, by full sequence name: (viewer_node, report).

    A label names a node when (1) it equals the node's header exactly, else (2) the label after the Viewer's own
    sanitize_header (the rules the headers were written by) equals the header. Nothing else: no accession, no case
    folding, no underscore for space. A node can be one leaf's: when two labels reach the same header by step 2, or one
    reaches by step 2 a header a label already has exactly, none of them is matched and they are listed (``ambiguous``).
    ``viewer_node`` holds the node number for each label or -1. ``report`` counts what happened: ``matched``, ``exact``,
    ``sanitized``, ``unmatched`` (leaves of no node, ambiguous ones among them) and ``ambiguous`` with ``ambiguous_labels``
    (at most MAX_REPORTED_LABELS), and ``network_nodes`` with ``network_nodes_not_in_tree``. The third value is the
    ambiguous leaves' numbers, all of them and ascending.
    """
    from utilities.Sequence_Utils import sanitize_header

    node_of = {}
    for node, header in enumerate(headers):
        node_of.setdefault(str(header), node)
    count = len(labels)
    viewer_node = np.full(count, -1, dtype=np.int32)
    exact = 0
    pending = []
    for leaf, label in enumerate(labels):
        node = node_of.get(label)
        if node is None:
            pending.append(leaf)
        else:
            viewer_node[leaf] = node
            exact += 1
    taken = set(viewer_node[viewer_node >= 0].tolist())
    reached = {}
    for leaf in pending:
        node = node_of.get(sanitize_header(labels[leaf])[0])
        if node is not None:
            reached.setdefault(node, []).append(leaf)
    sanitized, ambiguous = 0, []
    for node, leaves in reached.items():
        if len(leaves) > 1 or node in taken:
            ambiguous.extend(leaves)
        else:
            viewer_node[leaves[0]] = node
            sanitized += 1
    ambiguous.sort()
    matched = exact + sanitized
    report = {
        "leaves": count,
        "matched": matched,
        "exact": exact,
        "sanitized": sanitized,
        "unmatched": count - matched,
        "ambiguous": len(ambiguous),
        "ambiguous_labels": [labels[leaf][:MAX_LABEL_CHARACTERS] for leaf in ambiguous[:MAX_REPORTED_LABELS]],
        "network_nodes": len(headers),
        "network_nodes_not_in_tree": len(headers) - len(set(viewer_node[viewer_node >= 0].tolist())),
    }
    return viewer_node, report, ambiguous


# Maximum number of uploaded trees kept per layout cache folder (or session library).
MAX_SAVED_TREES = 100
_TREE_ID_RE = re.compile(r"^[a-z0-9_]{4,32}$")
_TREE_STORE_VERSION = 1


def _tree_storage_dir(viewer):
    """Directory ``<layout_cache_dir>/trees`` when the Viewer has an active layout cache folder, else None.

    Unit tests with bare mock viewers have neither ``_tree_storage_dir`` nor ``layout_cache_dir``, so nothing is
    written to disk unless a real layout cache folder is bound.
    """
    explicit = getattr(viewer, "_tree_storage_dir", None)
    if explicit:
        return Path(explicit)
    cache_dir = getattr(viewer, "layout_cache_dir", None)
    if cache_dir:
        return Path(cache_dir) / "trees"
    return None


def _clamp_root_position(raw_pos) -> float:
    """Validate and clamp an outgroup root split fraction to [0.05, 0.95]."""
    if raw_pos is None or raw_pos == "":
        return 0.5
    if isinstance(raw_pos, bool):
        raise ValueError(Message("Root split position must be a number."))
    try:
        pos = float(raw_pos)
    except (TypeError, ValueError) as error:
        raise ValueError(Message("Root split position must be a number.")) from error
    if not math.isfinite(pos):
        raise ValueError(Message("Root split position must be finite."))
    return min(max(pos, 0.05), 0.95)


def _normalize_user_root(raw_root):
    """Normalize a stored ``user_root`` dict from disk or memory; returns None if absent or invalid."""
    if not isinstance(raw_root, dict):
        return None
    mode = str(raw_root.get("mode") or "").strip().lower()
    if mode == "midpoint":
        return {"mode": "midpoint", "label": "Midpoint root", "leaves_count": 0}
    if mode == "outgroup":
        raw_leaves = raw_root.get("leaves")
        if not isinstance(raw_leaves, list) or not raw_leaves:
            return None
        cleaned = sorted({str(item) for item in raw_leaves if isinstance(item, str) and item})
        if not cleaned:
            return None
        try:
            pos = _clamp_root_position(raw_root.get("position", 0.5))
        except ValueError:
            pos = 0.5
        raw_label = raw_root.get("label")
        label = _text_of(raw_label) if isinstance(raw_label, str) else ""
        if not label:
            label = cleaned[0] if len(cleaned) == 1 else f"{len(cleaned)} leaves"
        return {
            "mode": "outgroup",
            "leaves": cleaned,
            "position": pos,
            "label": label,
            "leaves_count": len(cleaned),
        }
    return None


def _archive_user_root(user_root):
    """Compact JSON representation of ``user_root`` stored inside ``<id>.tree.json.gz``."""
    if user_root is None:
        return None
    if user_root.get("mode") == "midpoint":
        return {"mode": "midpoint"}
    if user_root.get("mode") == "outgroup":
        return {
            "mode": "outgroup",
            "leaves": list(user_root["leaves"]),
            "position": float(user_root.get("position", 0.5)),
            "label": str(user_root.get("label", "")),
        }
    return None


def _public_user_root(user_root, *, saved_to_disk: bool):
    """Compact summary of ``user_root`` sent to the Tree View page."""
    if user_root is None:
        return None
    return {
        "mode": str(user_root["mode"]),
        "label": str(user_root.get("label") or ("Midpoint root" if user_root["mode"] == "midpoint" else "Outgroup")),
        "leaves_count": int(user_root.get("leaves_count", 0)),
        "saved_to_disk": bool(saved_to_disk),
    }


def _apply_user_root_to_upload(original_upload, user_root):
    """Apply ``user_root`` losslessly to ``original_upload``, preserving identity metadata and fingerprint."""
    if user_root is None:
        return original_upload
    mode = user_root["mode"]
    if mode == "midpoint":
        rerooted_dict = Phylo_Evolution.reroot_tree_dict(
            original_upload,
            mode="midpoint",
            pack_arrays=True,
        )
    elif mode == "outgroup":
        rerooted_dict = Phylo_Evolution.reroot_tree_dict(
            original_upload,
            mode="outgroup",
            outgroup_leaves=user_root["leaves"],
            position=float(user_root.get("position", 0.5)),
            pack_arrays=True,
        )
    else:
        raise ValueError(Message("Unsupported rooting mode."))
    effective = validate_upload(rerooted_dict)
    effective.name = original_upload.name
    effective.fingerprint = original_upload.fingerprint
    return effective


def _serialize_upload_archive(upload, user_root=None):
    """Canonical JSON-safe dict for persisting a validated original upload to ``<id>.tree.json.gz``."""
    payload = {
        "name": upload.name,
        "format": upload.format,
        "tree_name": upload.tree_name,
        "support_name": upload.support_name,
        "dialects": list(upload.dialects),
        "warnings": [dict(w) for w in upload.warnings],
        "labels": list(upload.labels),
        "parent": _packed(upload.parent, "<i4"),
        "length": _packed(upload.length, "<f4"),
        "support": _packed(upload.support, "i1"),
        "support_sets": [
            {
                "name": item.name,
                "scale": item.scale,
                "raw": _packed(item.raw, "<f4"),
                "support": _packed(item.support, "i1"),
            }
            for item in upload.support_sets
        ],
        "rooted": upload.rooted,
        "root_stated": upload.root_stated,
        "has_lengths": upload.has_lengths,
        "clade_names": {str(node): name for node, name in upload.clade_names.items()},
        "attributes": [_serialize_attribute(attr) for attr in upload.attributes],
        "node_colors": None if upload.node_colors is None else {
            "nodes": _packed(upload.node_colors.nodes, "<i4"),
            "rgb": _packed(upload.node_colors.rgb, "u1"),
        },
    }
    archived_root = _archive_user_root(user_root)
    if archived_root is not None:
        payload["user_root"] = archived_root
    return payload


def _atomic_write_bytes(path, raw_bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _write_library_index(storage_dir, entries, active_id):
    if storage_dir is None:
        return
    manifest = {
        "version": _TREE_STORE_VERSION,
        "active_id": active_id,
        "trees": [
            {
                "id": entry["id"],
                "name": entry["name"],
                "file": entry["file"],
                "format": entry["format"],
                "tree_name": entry["tree_name"],
                "leaves": entry["leaves"],
                "fingerprint": entry["fingerprint"],
                "added_at": entry["added_at"],
            }
            for entry in entries
            if entry.get("saved")
        ],
    }
    _atomic_write_bytes(storage_dir / "index.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))


def _save_entry_archive(storage_dir, entry_id, upload, user_root=None):
    if storage_dir is None:
        return False
    archive = json.dumps(
        _serialize_upload_archive(upload, user_root=user_root),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    _atomic_write_bytes(storage_dir / f"{entry_id}.tree.json.gz", gzip.compress(archive, compresslevel=5))
    return True


def _load_entry_upload(viewer, entry):
    """Hydrate ``entry["upload"]`` (and original upload + ``user_root``) from disk; returns effective upload or None."""
    if entry.get("upload") is not None:
        entry.setdefault("original_upload", entry["upload"])
        entry.setdefault("user_root", None)
        return entry["upload"]
    storage_dir = _tree_storage_dir(viewer)
    if storage_dir is None or not _TREE_ID_RE.fullmatch(entry["id"]):
        return None
    archive_path = storage_dir / f"{entry['id']}.tree.json.gz"
    if not archive_path.is_file():
        return None
    try:
        raw = gzip.decompress(archive_path.read_bytes())
        data = json.loads(raw.decode("utf-8"))
        original = validate_upload(data)
    except (OSError, UnicodeDecodeError, ValueError, UploadRefused):
        return None
    # Keep the manifest's display name (which rename updates in index.json).
    original.name = entry["name"]
    entry["original_upload"] = original
    user_root = _normalize_user_root(data.get("user_root"))
    if user_root is not None:
        try:
            effective = _apply_user_root_to_upload(original, user_root)
        except (ValueError, UploadRefused, TypeError, KeyError):
            user_root = None
            effective = original
    else:
        effective = original
    entry["user_root"] = user_root
    entry["upload"] = effective
    return effective


def _ensure_library(viewer):
    """Return ``(entries, active_id)`` for ``viewer``, loading ``<layout_cache_dir>/trees/index.json`` once on startup."""
    entries = getattr(viewer, "_tree_library", None)
    if entries is None:
        entries = []
        active_id = None
        storage_dir = _tree_storage_dir(viewer)
        if storage_dir is not None:
            index_path = storage_dir / "index.json"
            if index_path.is_file():
                try:
                    manifest = json.loads(index_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, ValueError):
                    manifest = {}
                raw_trees = manifest.get("trees") if isinstance(manifest, dict) else None
                if isinstance(raw_trees, list):
                    seen_ids = set()
                    for item in raw_trees[:MAX_SAVED_TREES]:
                        if not isinstance(item, dict):
                            continue
                        tid = item.get("id")
                        if not isinstance(tid, str) or not _TREE_ID_RE.fullmatch(tid) or tid in seen_ids:
                            continue
                        if not (storage_dir / f"{tid}.tree.json.gz").is_file():
                            continue
                        seen_ids.add(tid)
                        name = _text_of(item.get("name", "")) or tid
                        entries.append({
                            "id": tid,
                            "name": name,
                            "file": _text_of(item.get("file", "")) or name,
                            "format": _text_of(item.get("format", ""), limit=40),
                            "tree_name": _text_of(item.get("tree_name", "")),
                            "leaves": int(item["leaves"]) if isinstance(item.get("leaves"), int) and item["leaves"] > 0 else 0,
                            "fingerprint": item.get("fingerprint"),
                            "added_at": item.get("added_at") or "",
                            "saved": True,
                            "upload": None,
                            "original_upload": None,
                            "user_root": None,
                        })
                saved_active = manifest.get("active_id") if isinstance(manifest, dict) else None
                if isinstance(saved_active, str) and any(e["id"] == saved_active for e in entries):
                    active_id = saved_active
                elif entries:
                    active_id = entries[-1]["id"]
        viewer._tree_library = entries
        viewer._tree_active_id = active_id
        # Sync viewer._tree_upload if a saved tree was hydrated on startup.
        if active_id is not None and getattr(viewer, "_tree_upload", None) is None:
            active_entry = next((e for e in entries if e["id"] == active_id), None)
            if active_entry is not None:
                loaded = _load_entry_upload(viewer, active_entry)
                if loaded is not None:
                    viewer._tree_upload = loaded
    else:
        active_id = getattr(viewer, "_tree_active_id", None)
    return entries, active_id


def _unique_tree_name(name, existing_names):
    """Keep ``name`` if unused, else append `` (2)``, `` (3)``... preserving any file extension."""
    cleaned = _text_of(name)
    taken = {item.lower() for item in existing_names}
    if cleaned.lower() not in taken:
        return cleaned
    if not cleaned:
        cleaned = "tree"
    stem, dot, ext = cleaned.rpartition(".")
    has_ext = bool(dot and stem and len(ext) <= 12 and " " not in ext)
    base = stem if has_ext else cleaned
    suffix = f".{ext}" if has_ext else ""
    counter = 2
    while True:
        tag = f" ({counter})"
        candidate = base[: max(1, MAX_TEXT - len(tag) - len(suffix))] + tag + suffix
        if candidate.lower() not in taken:
            return candidate
        counter += 1


def _find_entry(entries, tree_id):
    return next((entry for entry in entries if entry["id"] == tree_id), None)


def _uploaded_tree_list(viewer):
    """Metadata summary list of all uploaded trees in ``viewer``'s library (for the UI chooser and manager)."""
    with _UPLOAD_LOCK:
        entries, active_id = _ensure_library(viewer)
        if not entries:
            direct = getattr(viewer, "_tree_upload", None)
            if direct is None:
                return []
            return [{
                "id": "current",
                "name": getattr(direct, "name", "") or "tree",
                "file": getattr(direct, "name", "") or "tree",
                "format": getattr(direct, "format", ""),
                "leaves": len(getattr(direct, "labels", ()) or ()),
                "saved": False,
                "active": True,
            }]
        return [
            {
                "id": entry["id"],
                "name": entry["name"],
                "file": entry["file"],
                "format": entry["format"],
                "leaves": entry["leaves"],
                "saved": bool(entry.get("saved")),
                "active": entry["id"] == active_id,
            }
            for entry in entries
        ]


def stored_upload(viewer, tree_id=None):
    """The active (or requested ``tree_id``) uploaded tree, as validate_upload kept it, or None."""
    with _UPLOAD_LOCK:
        entries, active_id = _ensure_library(viewer)
        if tree_id is not None:
            entry = _find_entry(entries, tree_id)
            if entry is None:
                return None
            return _load_entry_upload(viewer, entry)
        if entries:
            entry = _find_entry(entries, active_id) if active_id else entries[-1]
            if entry is not None:
                loaded = _load_entry_upload(viewer, entry)
                if loaded is not None:
                    viewer._tree_upload = loaded
                    viewer._tree_active_id = entry["id"]
                    return loaded
        return getattr(viewer, "_tree_upload", None)


def activate_uploaded_tree(viewer, tree_id):
    """Make saved tree ``tree_id`` the active uploaded tree. Raises ValueError if not found or unreadable."""
    with _UPLOAD_LOCK:
        entries, _ = _ensure_library(viewer)
        entry = _find_entry(entries, tree_id)
        if entry is None:
            raise ValueError(translate("Viewer", "Tree View does not know a saved tree called {name}.").format(name=str(tree_id)[:60]))
        loaded = _load_entry_upload(viewer, entry)
        if loaded is None:
            raise ValueError(translate("Viewer", "The saved tree {name} could not be read.").format(name=entry["name"][:60]))
        viewer._tree_active_id = entry["id"]
        viewer._tree_upload = loaded
        viewer._tree_source = SOURCE_UPLOADED
        storage_dir = _tree_storage_dir(viewer)
        if storage_dir is not None:
            try:
                _write_library_index(storage_dir, entries, entry["id"])
            except OSError:
                pass
        return loaded


def uploaded_state(viewer, tree_id=None):
    """What the Tree View page is sent for the tree the user opened: the tree and how it matches the network, or why not.

    ``status`` is "ok", "no_upload" (none was opened) or "no_overlap" (none of its leaves is a node of the network: the
    answer has the report and a few labels beside a few headers, so that a renamed export is easy to see). The match is
    made against the network the Viewer holds when it is asked, by match_labels. ``uploaded`` holds what the page says
    of the tree: its file, format, tree name, notations, the support's name, and the number of names of clades; ``match``
    the report; ``warnings`` the reader's, then those of the match.
    """
    upload = stored_upload(viewer, tree_id=tree_id)
    if upload is None:
        return {"status": "no_upload", "source": SOURCE_UPLOADED, "can_evolve": False}
    with _UPLOAD_LOCK:
        entries, active_id = _ensure_library(viewer)
        target_id = tree_id if tree_id is not None else active_id
        entry = _find_entry(entries, target_id) if target_id else None
        raw_user_root = entry.get("user_root") if entry is not None else getattr(viewer, "_tree_user_root", None)
        storage_available = _tree_storage_dir(viewer) is not None
        saved_to_disk = bool(storage_available and (entry is not None and entry.get("saved")))
    headers = list(getattr(viewer, "full_headers", ()) or ())
    viewer_node, report = match_labels(upload.labels, headers)
    leaves = len(upload.labels)
    counts = {
        "leaves": leaves,
        "nodes": int(len(upload.parent)),
        "leaves_in_network": report["matched"],
        "leaves_not_in_network": report["unmatched"],
        "network_nodes": len(headers),
        "network_nodes_not_in_tree": report["network_nodes_not_in_tree"],
    }
    info = {
        "id": entry["id"] if entry is not None else None,
        "file": entry["name"] if entry is not None else upload.name,
        "original_file": entry["file"] if entry is not None else upload.name,
        "saved": bool(entry.get("saved")) if entry is not None else False,
        "format": upload.format,
        "tree_name": upload.tree_name,
        "dialects": list(upload.dialects),
        "root_stated": upload.root_stated,
        "support_name": upload.support_name,
        "clade_names": len(upload.clade_names),
        "support_sets": len(upload.support_sets),
        "attributes": len(upload.attributes),
        "has_node_colors": upload.node_colors is not None,
    }
    user_root_pub = _public_user_root(raw_user_root, saved_to_disk=saved_to_disk)
    is_rooted = bool(raw_user_root is not None or upload.rooted is True)
    base = {"source": SOURCE_UPLOADED, "counts": counts, "match": report, "uploaded": info}
    if not report["matched"]:
        report = {**report, "tree_examples": list(upload.labels[:MAX_EXAMPLES]), "network_examples": [str(h) for h in headers[:MAX_EXAMPLES]]}
        return {
            "status": "no_overlap",
            **base,
            "match": report,
            "user_root": user_root_pub,
            "is_rooted": is_rooted,
            "can_evolve": False,
            "evo_has_alignment": False,
            "evo_aligned_leaves": 0,
            "evo_storage_available": storage_available,
        }
    evo_meta = _evo_data_meta(viewer, viewer_node)
    warnings = [dict(item) for item in upload.warnings]
    if report["unmatched"]:
        warnings.append({"code": "leaves_not_in_network", "count": report["unmatched"]})
    if report["ambiguous"]:
        warnings.append({"code": "ambiguous_names", "count": report["ambiguous"]})
    if report["network_nodes_not_in_tree"]:
        warnings.append({"code": "network_nodes_not_in_tree", "count": report["network_nodes_not_in_tree"]})
    return {
        "status": "ok",
        **base,
        "name": upload.tree_name or None,
        "rooted": upload.rooted,
        "is_rooted": is_rooted,
        "user_root": user_root_pub,
        "can_evolve": evo_meta["can_evolve"],
        "evo_has_alignment": evo_meta["evo_has_alignment"],
        "evo_aligned_leaves": evo_meta["evo_aligned_leaves"],
        "evo_storage_available": storage_available,
        "has_lengths": upload.has_lengths,
        "notes": {},
        "warnings": warnings,
        "parent": _packed(upload.parent, "<i4"),
        "length": _packed(upload.length, "<f4"),
        "support": _packed(upload.support, "i1"),
        "support_sets": [
            {
                "name": item.name,
                "scale": item.scale,
                "count": item.count,
                "min": item.min,
                "max": item.max,
                "raw": _packed(item.raw, "<f4"),
                "support": _packed(item.support, "i1"),
            }
            for item in upload.support_sets
        ],
        "clade_names": {str(node): name for node, name in upload.clade_names.items()},
        "attributes": [_serialize_attribute(attr) for attr in upload.attributes],
        "node_colors": None if upload.node_colors is None else {
            "nodes": _packed(upload.node_colors.nodes, "<i4"),
            "rgb": _packed(upload.node_colors.rgb, "u1"),
        },
        "viewer_node": _packed(viewer_node, "<i4"),
        "labels": upload.labels,
    }


def handle_tree_upload(viewer, data):
    """The ``tree_upload`` action: validate, add to the Viewer's uploaded tree library (persisting to the active layout
    cache folder when one exists), and make it the tree Tree View shows.

    Refusals answer {"ok": False, "changed": False, "note": <one of UPLOAD_REFUSALS>, "detail": {...}} and leave the
    library and active choice untouched. Re-uploading the exact same tree with the same name activates the existing
    entry with ``changed=False, note="unchanged"``. Uploading another tree adds it alongside earlier saved trees.
    """
    try:
        upload = validate_upload(data)
    except UploadRefused as refusal:
        return {"ok": False, "changed": False, "note": refusal.note, "detail": refusal.detail}
    with _UPLOAD_LOCK:
        entries, _ = _ensure_library(viewer)
        existing = next(
            (e for e in entries if e["fingerprint"] == upload.fingerprint and e["name"] == upload.name),
            None,
        )
        storage_dir = _tree_storage_dir(viewer)
        if existing is not None:
            loaded = _load_entry_upload(viewer, existing) or upload
            existing["upload"] = loaded
            existing.setdefault("original_upload", upload)
            existing.setdefault("user_root", None)
            viewer._tree_upload = loaded
            viewer._tree_active_id = existing["id"]
            viewer._tree_source = SOURCE_UPLOADED
            if storage_dir is not None and existing.get("saved"):
                try:
                    _write_library_index(storage_dir, entries, existing["id"])
                except OSError:
                    pass
            changed = False
            entry_id = existing["id"]
            saved = bool(existing.get("saved"))
        else:
            if len(entries) >= MAX_SAVED_TREES:
                return {"ok": False, "changed": False, "note": "too_many_trees", "detail": {"limit": MAX_SAVED_TREES}}
            display_name = _unique_tree_name(upload.name, [e["name"] for e in entries])
            original_file = upload.name
            upload.name = display_name
            entry_id = f"t_{uuid.uuid4().hex[:12]}"
            saved = False
            if storage_dir is not None:
                try:
                    saved = _save_entry_archive(storage_dir, entry_id, upload, user_root=None)
                except OSError:
                    saved = False
            entry = {
                "id": entry_id,
                "name": display_name,
                "file": original_file,
                "format": upload.format,
                "tree_name": upload.tree_name,
                "leaves": len(upload.labels),
                "fingerprint": upload.fingerprint,
                "added_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "saved": saved,
                "upload": upload,
                "original_upload": upload,
                "user_root": None,
            }
            entries.append(entry)
            viewer._tree_upload = upload
            viewer._tree_active_id = entry_id
            viewer._tree_source = SOURCE_UPLOADED
            if storage_dir is not None and saved:
                try:
                    _write_library_index(storage_dir, entries, entry_id)
                except OSError:
                    pass
            changed = True
    state = uploaded_state(viewer)
    return {
        "ok": True,
        "changed": changed,
        "note": None if changed else "unchanged",
        "tree_id": entry_id,
        "saved": saved,
        "status": state["status"],
        "counts": state["counts"],
        "match": state["match"],
    }


def handle_tree_manage(viewer, data):
    """Rename or delete a saved uploaded tree: ``{"action": "rename", "id", "name"}`` or ``{"action": "delete", "id"}``."""
    if not isinstance(data, dict):
        return {"ok": False, "note": "bad_request"}
    action = data.get("action")
    tree_id = data.get("id")
    if not isinstance(tree_id, str) or not tree_id:
        return {"ok": False, "note": "bad_request"}
    with _UPLOAD_LOCK:
        entries, active_id = _ensure_library(viewer)
        entry = _find_entry(entries, tree_id)
        if entry is None:
            return {"ok": False, "note": "not_found"}
        storage_dir = _tree_storage_dir(viewer)
        if action == "rename":
            raw_name = data.get("name")
            if not isinstance(raw_name, str):
                return {"ok": False, "note": "bad_request"}
            cleaned = _text_of(raw_name)
            if not cleaned:
                return {"ok": False, "note": "empty_name"}
            other_names = [e["name"] for e in entries if e["id"] != tree_id]
            final_name = _unique_tree_name(cleaned, other_names)
            entry["name"] = final_name
            if entry.get("upload") is not None:
                entry["upload"].name = final_name
            if entry.get("original_upload") is not None:
                entry["original_upload"].name = final_name
            if storage_dir is not None and entry.get("saved"):
                try:
                    _write_library_index(storage_dir, entries, active_id)
                except OSError:
                    pass
            return {"ok": True, "id": tree_id, "name": final_name}
        if action == "delete":
            entries[:] = [e for e in entries if e["id"] != tree_id]
            if storage_dir is not None and _TREE_ID_RE.fullmatch(tree_id):
                archive_path = storage_dir / f"{tree_id}.tree.json.gz"
                if archive_path.is_file():
                    try:
                        archive_path.unlink()
                    except OSError:
                        pass
            if active_id == tree_id:
                if entries:
                    next_entry = entries[-1]
                    viewer._tree_active_id = next_entry["id"]
                    loaded = _load_entry_upload(viewer, next_entry)
                    if loaded is not None:
                        viewer._tree_upload = loaded
                    elif hasattr(viewer, "_tree_upload"):
                        delattr(viewer, "_tree_upload")
                else:
                    viewer._tree_active_id = None
                    if hasattr(viewer, "_tree_upload"):
                        delattr(viewer, "_tree_upload")
                    if getattr(viewer, "_tree_source", None) == SOURCE_UPLOADED:
                        viewer._tree_source = None
            new_active = getattr(viewer, "_tree_active_id", None)
            if storage_dir is not None:
                try:
                    _write_library_index(storage_dir, entries, new_active)
                except OSError:
                    pass
            _invalidate_evo_for_tree(viewer, tree_id)
            return {"ok": True, "id": tree_id}
    return {"ok": False, "note": "bad_request"}


def handle_tree_manage_request(viewer, request):
    """POST /api/tree/manage: rename or delete an uploaded tree and answer with the refreshed tree_state."""
    try:
        data = json.loads(request.body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return 200, {"ok": False, "note": "bad_request"}
    result = handle_tree_manage(viewer, data)
    if result.get("ok"):
        result["state"] = tree_state(viewer)
    return 200, result


def handle_tree_upload_request(viewer, request):
    """POST /api/tree/upload: the ``tree_upload`` action answered at once, with the tree it made the page's (``state``).

    An action is answered with nothing but its acceptance; the page that sends a tree needs to know what came of it.
    The web server has checked the request's origin, its size and its Content-Type.
    """
    try:
        data = json.loads(request.body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return 200, {"ok": False, "changed": False, "note": "bad_request", "detail": {}}
    result = handle_tree_upload(viewer, data)
    if result["ok"]:
        result["state"] = tree_state(viewer, SOURCE_UPLOADED)
    return 200, result


# ---- Which tree is shown ----------------------------------------------------------------------------------------


def source_choices(viewer, guide):
    """The trees the page's chooser offers, each ``{"id", "available", "reason"}``: ``reason`` is the status the
    tree cannot be shown for (the same words an empty card says), None when it can. ``guide`` is guide_state(viewer).
    The tree the user opened in the page, once there is one, is a third entry, with the name of its file (``name``)."""
    threshold_reason = threshold_unavailable(viewer)
    guide_reason = None if guide.get("status") == "ok" else guide.get("status")
    choices = [
        {"id": SOURCE_THRESHOLD, "available": threshold_reason is None, "reason": threshold_reason},
        {"id": SOURCE_GUIDE, "available": guide_reason is None, "reason": guide_reason},
    ]
    upload = stored_upload(viewer)
    if upload is not None:
        choices.append({"id": SOURCE_UPLOADED, "available": True, "reason": None, "name": upload.name})
    return choices


def default_source(kept, available):
    """The tree the page opens on when it asks for none: the source the Viewer kept for the session while it can be
    shown, else the guide tree when it can, else the threshold tree, else a saved uploaded tree; with none to show,
    the guide tree (whose card says why). ``available`` is the set of sources that can be shown."""
    if kept in available:
        return kept
    if SOURCE_GUIDE in available:
        return SOURCE_GUIDE
    if SOURCE_THRESHOLD in available:
        return SOURCE_THRESHOLD
    if SOURCE_UPLOADED in available:
        return SOURCE_UPLOADED
    return SOURCE_GUIDE


def opening_source(viewer):
    """Which tree the page opens on now, said without reading any tree file: ``(source, guide, threshold_reason)``.

    ``source`` is what default_source chooses. ``guide`` is locate_tree(viewer): the guide tree counts as available
    when its file is there, whether it can be read is for the page to say. ``threshold_reason`` is
    threshold_unavailable(viewer) ("no_network", "no_edges" or None).
    """
    guide = locate_tree(viewer)
    threshold_reason = threshold_unavailable(viewer)
    available = set()
    if guide["status"] == "present":
        available.add(SOURCE_GUIDE)
    if threshold_reason is None:
        available.add(SOURCE_THRESHOLD)
    if stored_upload(viewer) is not None:
        available.add(SOURCE_UPLOADED)
    return default_source(getattr(viewer, "_tree_source", None), available), guide, threshold_reason


def tree_state(viewer, source=None, tree_id=None):
    """What the Tree View page is sent: one tree, or why there is none to draw, and the trees it can choose from.

    ``source`` is "threshold" (the tree of the network's own edges), "guide" (the guide tree of the loaded
    alignment), "uploaded" (an uploaded tree, optionally picking a saved ``tree_id``) or None. A source that is asked
    for is the one the Viewer keeps for the session, when it can be shown; without one, the kept source is used while
    it can be shown, else the guide tree when the loaded alignment has one, else the threshold tree. The answer says
    which it is (``source``), lists them (``sources``), and includes ``uploaded_trees`` and ``storage_available``.
    """
    if source is not None and source not in SOURCES:
        raise ValueError(translate("Viewer", "Tree View does not know a tree called {name}.").format(name=str(source)[:60]))
    if tree_id is not None:
        if source not in (None, SOURCE_UPLOADED):
            raise ValueError(translate("Viewer", "Tree View does not know a tree called {name}.").format(name=str(source)[:60]))
        activate_uploaded_tree(viewer, tree_id)
        source = SOURCE_UPLOADED
    guide = guide_state(viewer)
    sources = source_choices(viewer, guide)
    available = {entry["id"] for entry in sources if entry["available"]}
    if source is not None:
        chosen = source
        if source in available:
            viewer._tree_source = source
    else:
        chosen = default_source(getattr(viewer, "_tree_source", None), available)
    if chosen == SOURCE_THRESHOLD:
        answer = {**threshold_state(viewer), "can_evolve": False}
    elif chosen == SOURCE_UPLOADED:
        answer = uploaded_state(viewer)
    else:
        answer = {**guide, "source": SOURCE_GUIDE, "can_evolve": False}
    return {
        **answer,
        "sources": sources,
        "uploaded_trees": _uploaded_tree_list(viewer),
        "storage_available": _tree_storage_dir(viewer) is not None,
    }


def handle_tree_data(viewer, request):
    """GET /api/tree/data[?source=threshold|guide|uploaded[&tree_id=<id>]]: the page's whole picture of the tree."""
    params = parse_qs(request.query or "", keep_blank_values=True)
    sources = params.get("source", [])
    tree_ids = params.get("tree_id", [])
    return 200, tree_state(viewer, sources[0] if sources else None, tree_id=tree_ids[0] if tree_ids else None)


# ---- Which leaves and nodes the warnings count -----------------------------------------------------------------------

# The lists of mismatch_state, in the order the page shows them; each is what the warning of the same name counts.
MISMATCH_LISTS = ("leaves_not_in_network", "network_nodes_not_in_tree", "leaves_not_in_alignment", "ambiguous_names")


def _names_of(names):
    """One list of the mismatch answer: how many, and the names themselves."""
    names = list(names)
    return {"count": len(names), "names": names}


def _nodes_not_named(headers, viewer_node):
    """The network's full headers of the nodes no leaf is matched to, in node order."""
    named = np.zeros(len(headers), dtype=bool)
    named[viewer_node[viewer_node >= 0]] = True
    return [headers[node] for node in np.flatnonzero(~named).tolist()]


def mismatch_state(viewer, source):
    """The leaves and nodes the tree's warnings count, by their full names, from the data tree_state reads.

    ``source`` is "threshold", "guide" or "uploaded" (anything else raises ValueError, which the web server answers as a
    bad request). The answer holds ``source``, ``status`` ("ok", or the status the tree cannot be shown for, with empty
    lists) and four lists, each ``{"count", "names"}`` and none longer than the tree or the network:
    ``leaves_not_in_network`` (the tree's labels that name no node), ``network_nodes_not_in_tree`` (the full headers of
    the nodes no leaf names), ``leaves_not_in_alignment`` (labels of leaves whose node has no sequence in the loaded
    alignment: the guide tree only) and ``ambiguous_names`` (labels whose name reaches a node another leaf has too: an
    opened tree only). The threshold tree has every node as a leaf, so all its lists are empty.
    """
    if source not in SOURCES:
        raise ValueError(translate("Viewer", "Tree View does not know a tree called {name}.").format(name=str(source)[:60]))
    lists = {key: [] for key in MISMATCH_LISTS}
    status = "ok"
    headers = [str(header) for header in (getattr(viewer, "full_headers", ()) or ())]
    if source == SOURCE_UPLOADED:
        upload = stored_upload(viewer)
        if upload is None:
            status = "no_upload"
        else:
            viewer_node, _, ambiguous = _match(upload.labels, headers)
            labels = upload.labels
            lists["leaves_not_in_network"] = [labels[leaf] for leaf in np.flatnonzero(viewer_node < 0).tolist()]
            lists["ambiguous_names"] = [labels[leaf] for leaf in ambiguous]
            lists["network_nodes_not_in_tree"] = _nodes_not_named(headers, viewer_node)
    elif source == SOURCE_GUIDE:
        status = locate_tree(viewer)["status"]
        if status == "present":
            alignment, msa_path = loaded_alignment(viewer)
            try:
                tree = _read_cached(guide_tree_path_for_alignment(msa_path))
            except FileNotFoundError:
                status = "no_tree"
            except (GuideTreeError, OSError):
                status = "unreadable"
            else:
                status = "ok"
                labels = tree.labels
                viewer_node = guide_viewer_node(tree, headers)
                lists["leaves_not_in_network"] = [labels[leaf] for leaf in np.flatnonzero(viewer_node < 0).tolist()]
                lists["network_nodes_not_in_tree"] = _nodes_not_named(headers, viewer_node)
                aligned = getattr(alignment, "aligned_node_mask", None)
                shown = viewer_node >= 0
                if aligned is not None and len(aligned) == len(headers) and shown.any():
                    unaligned = np.zeros(len(labels), dtype=bool)
                    unaligned[shown] = ~np.asarray(aligned, dtype=bool)[viewer_node[shown]]
                    lists["leaves_not_in_alignment"] = [labels[leaf] for leaf in np.flatnonzero(unaligned).tolist()]
    else:
        status = threshold_unavailable(viewer) or "ok"
    return {"source": source, "status": status, **{key: _names_of(lists[key]) for key in MISMATCH_LISTS}}


def handle_tree_mismatch(viewer, request):
    """GET /api/tree/mismatch?source=threshold|guide|uploaded: the names the tree's warnings count (mismatch_state).

    ``source`` must be given once; a missing, repeated or unknown one raises ValueError, which the web server answers as a
    bad request. The web server has checked the request's origin.
    """
    values = parse_qs(request.query or "", keep_blank_values=True).get("source", [])
    if len(values) != 1:
        raise ValueError(translate("Viewer", "Tree View needs the name of one tree."))
    return 200, mismatch_state(viewer, values[0])


# ---- The colours of the network ---------------------------------------------------------------------------------


def _resolved_viewer_color(name, viewer=None):
    """Resolve Viewer color setting ``name`` via ``viewer._viewer_color`` or ``resolve_viewer_color``."""
    import EMAPSSN_Config as cfg
    from desktop.Viewer_Colors import resolve_viewer_color

    if viewer is not None and callable(getattr(viewer, "_viewer_color", None)):
        return viewer._viewer_color(name)
    return resolve_viewer_color(name, cfg_module=cfg)


def _plain_color_bytes(viewer=None):
    """The red, green, blue and alpha (0 to 255) a node has until something colours it: the Viewer's default node colour."""
    from matplotlib import colors as mcolors

    return [int(round(value * 255)) for value in mcolors.to_rgba(_resolved_viewer_color("INITIAL_NODE_COLOR", viewer))]


def _color_bytes(name, viewer=None):
    """The red, green, blue and alpha (0 to 255) of the Viewer's colour setting ``name``, read when asked."""
    from matplotlib import colors as mcolors

    return [int(round(value * 255)) for value in mcolors.to_rgba(_resolved_viewer_color(name, viewer))]


def connected_identification_on(viewer):
    """Whether the Viewer outlines the neighbours of the selected nodes: its own rule, asked of it.

    The Viewer does so while the node boundary colour differs from the connected node colour, and that is
    all this says; a Viewer that cannot say is taken not to.
    """
    rule = getattr(viewer, "_connected_node_identification_enabled", None)
    if not callable(rule):
        return False
    try:
        return bool(rule())
    except Exception:
        return False


def marks_state(viewer):
    """The colours the Viewer outlines the nodes it has selected in (``selected``), and their neighbours in
    (``connected``), each as red, green, blue and alpha (0 to 255), read from its settings when asked; and
    ``connected_on``, whether it outlines the neighbours at all (connected_identification_on).
    """
    return {
        "selected": _color_bytes("HOVER_COLOR", viewer),
        "connected": _color_bytes("CONNECTED_NODE_COLOR", viewer),
        "connected_on": connected_identification_on(viewer),
    }


def colors_snapshot(viewer):
    """What the page is told of the nodes' colours, as arrays, and the version that names it; None when the Viewer has none.

    A copy of what the Viewer holds, taken at once: the Viewer changes its arrays on its own thread. The version is a
    checksum of everything that is sent, so two states that look alike have one version, whoever asks, and a page
    that holds a version asks for nothing when it hears of the same one again. Colours are as the nodes are drawn,
    without the hover colour (the Viewer paints that on a copy).
    """
    colors = getattr(viewer, "current_colors", None)
    count = int(getattr(viewer, "n_nodes", 0) or 0)
    if colors is None or count < 1:
        return None
    colors = np.array(colors, dtype=np.float64, copy=True)
    if colors.shape != (count, 4):
        return None
    rgba = np.clip(np.rint(colors * 255.0), 0, 255).astype(np.uint8)
    mask = getattr(viewer, "visible_mask", None)
    shown = np.ones(count, dtype=bool) if mask is None or len(mask) != count else np.array(mask, dtype=bool, copy=True)
    hidden = np.packbits(~shown, bitorder="little")
    labels = getattr(viewer, "cluster_labels", None)
    cluster = None
    if labels is not None and len(labels) == count:
        cluster = np.array(labels, dtype=np.int64, copy=True)
        cluster = np.clip(cluster, -(2**31), 2**31 - 1).astype(np.int32)
    marks = marks_state(viewer)
    key = _key_payload(viewer, count)
    version = zlib.crc32(rgba.tobytes())
    version = zlib.crc32(hidden.tobytes(), version)
    version = zlib.crc32(repr(sorted(marks.items())).encode("ascii"), version)
    if cluster is not None:
        version = zlib.crc32(cluster.tobytes(), version)
    # What the colours mean is part of the version: an undo can bring back the same colours with another meaning.
    if key is not None:
        version = zlib.crc32(json.dumps(key["layers"], sort_keys=True).encode("utf-8"), version)
        for name in ("owner", "category", "labelled", "values"):
            if key[name] is not None:
                version = zlib.crc32(key[name].tobytes(), version)
    return {
        "count": count, "rgba": rgba, "hidden": hidden, "cluster": cluster, "marks": marks, "key": key,
        "version": version & 0xFFFFFFFF,
    }


# The longest title or label of the colour key the page is sent. They can come from a cache file somebody shared.
KEY_TEXT_LIMIT = 300


def _key_text(value):
    return str(value)[:KEY_TEXT_LIMIT]


def _byte(channel):
    """A color channel of the key (0 to 1) as 0 to 255."""
    return int(min(255, max(0, round(float(channel) * 255.0))))


def _key_payload(viewer, count):
    """What the colours of the nodes mean (desktop.Node_Colors.key_state) as the page is sent it; None for no key.

    ``layers`` are the key's layers, oldest first, as JSON-ready dicts; ``owner`` is the position in ``layers`` of the
    layer each node belongs to (-1 for none), ``category`` its category or extra (-1 for a plain gradient value),
    ``labelled`` whether the node still has the colour its layer expects, and ``values`` the nodes' gradient values
    (None when no layer is a gradient; NaN for a node without one).
    """
    try:
        found = key_state(viewer)
    except Exception:
        return None
    if found is None or not found["layers"] or len(found["owner"]) != count:
        return None
    layers = []
    position = {}
    for layer in found["layers"]:
        position[layer["id"]] = len(layers)
        entry = {"kind": layer["kind"], "title": _key_text(layer["title"])}
        slots = layer["categories"] if layer["kind"] == "categories" else layer["extras"]
        slots = [{"label": _key_text(slot["label"]), "rgba": [_byte(c) for c in slot["rgba"]]}
                 for slot in slots]
        if layer["kind"] == "categories":
            entry["categories"] = slots
        else:
            entry.update(scheme=_key_text(layer["scheme"]), min=layer["min"], max=layer["max"], extras=slots,
                         stops=[[_byte(c) for c in stop] for stop in layer["stops"]])
        layers.append(entry)
    lookup = np.vectorize(lambda value: position.get(int(value), -1), otypes=[np.int32])
    owner = lookup(found["owner"]) if count else np.zeros(0, dtype=np.int32)
    has_gradient = any(layer["kind"] == "gradient" for layer in layers)
    return {
        "layers": layers, "owner": owner.astype(np.int32), "category": np.asarray(found["category"], dtype=np.int32),
        "labelled": np.packbits(np.asarray(found["labelled"], dtype=bool), bitorder="little"),
        "values": np.asarray(found["values"], dtype="<f4") if has_gradient else None,
    }


def colors_state(viewer):
    """What /api/tree/colors answers: ``status`` "ok" with the colours of every node of the network, or "no_colors".

    ``rgba`` holds 4 bytes a node, ``hidden`` one bit a node (set when the node is hidden, least significant bit
    first), ``cluster`` the cluster number of each node (-1 for none) when the Viewer has clusters, in 2 bytes each
    (``cluster_type`` "i2") unless one of them needs 4 ("i4"), ``plain`` the colour of a node nothing has coloured, and
    ``marks`` the colours the selection and its neighbours are outlined in (marks_state), which the answer for no
    colours has too.
    The nodes are the Viewer's, in its numbering; the tree's leaves find theirs in the viewer_node array of
    /api/tree/data.
    """
    found = colors_snapshot(viewer)
    if found is None:
        return {"status": "no_colors", "version": 0, "marks": marks_state(viewer)}
    cluster = found["cluster"]
    small = cluster is not None and (int(cluster.min()) >= -(2**15) and int(cluster.max()) < 2**15)
    return {
        "status": "ok",
        "version": found["version"],
        "count": found["count"],
        "plain": _plain_color_bytes(viewer),
        "marks": found["marks"],
        "rgba": _packed(found["rgba"], "u1"),
        "hidden": _packed(found["hidden"], "u1"),
        "cluster": None if cluster is None else _packed(cluster, "<i2" if small else "<i4"),
        "cluster_type": None if cluster is None else ("i2" if small else "i4"),
        "key": _key_state_fields(found["key"]),
    }


def _key_state_fields(key):
    """The colour key as /api/tree/colors sends it, or None. Owner and category take 2 bytes each when every value fits."""
    if key is None:
        return None
    sizes = {}
    packed = {}
    for name in ("owner", "category"):
        array = key[name]
        small = int(array.min()) >= -(2**15) and int(array.max()) < 2**15
        sizes[name] = "i2" if small else "i4"
        packed[name] = _packed(array, "<i2" if small else "<i4")
    return {
        "layers": key["layers"],
        "owner": packed["owner"], "owner_type": sizes["owner"],
        "category": packed["category"], "category_type": sizes["category"],
        "labelled": _packed(key["labelled"], "u1"),
        "values": None if key["values"] is None else _packed(key["values"], "<f4"),
    }


class ColorWatch:
    """Tells a connected Tree View page that the colours changed: the viewer's node update listener.

    It runs each time the nodes are drawn, so it costs nothing while no Tree View page is connected, and else only
    the checksum of the colours. A change is announced once, a short while after the last of a burst; the event
    carries the new version, and the page asks /api/tree/colors for what it is. The hover colour is not part of
    the colours, so a pointer moving over the nodes announces nothing.
    """

    def __init__(self, viewer, *, delay=COLOR_COALESCE_SECONDS, timer_factory=threading.Timer):
        self.viewer = viewer
        self.delay = delay
        self.timer_factory = timer_factory
        self.latest = None
        self.announced = None
        self._timer = None
        self._lock = threading.Lock()

    def __call__(self):
        server = getattr(self.viewer, "web_server", None)
        has_client = getattr(server, "has_event_client", None)
        if not callable(has_client) or not has_client("tree"):
            return
        found = colors_snapshot(self.viewer)
        version = 0 if found is None else found["version"]
        with self._lock:
            if version == self.latest:
                return
            self.latest = version
            if self._timer is not None:
                return
            self._timer = self.timer_factory(self.delay, self._announce)
            self._timer.daemon = True
            self._timer.start()

    def served(self, version):
        """The page was sent this version: nothing is owed to it until the colours are something else."""
        with self._lock:
            self.latest = self.announced = version

    def _announce(self):
        with self._lock:
            self._timer = None
            version = self.latest
            if version == self.announced:
                return
            self.announced = version
        self.viewer.broadcast_event({"type": COLORS_EVENT, "version": version})


def handle_tree_colors(viewer, request):
    """GET /api/tree/colors: the colours of the network's nodes (colors_state). The web server has checked the request's origin."""
    state = colors_state(viewer)
    watch = getattr(viewer, "_tree_color_watch", None)
    if watch is not None:
        watch.served(state["version"])
    return 200, state


# ---- The selection, both ways -----------------------------------------------------------------------------------


def _is_node_number(value):
    """Whether value is a whole number a JSON request can carry: an int, never a boolean."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


# The most neighbour entries gathered at once: a selection of every node of a dense network is read in pieces.
NEIGHBOUR_CHUNK = 4_000_000


def neighbours_of_nodes(viewer, nodes):
    """The nodes next to ``nodes`` in the Viewer's whole network (not ``nodes`` themselves), ascending, as 4-byte integers.

    The Viewer's own answer (_connected_to_selected_indices) is kept up to date by the Viewer's thread as the
    selection changes, and this runs on the web server's, so it counts afresh from the Viewer's adjacency index
    instead of sharing what that thread changes: the cost of the summed degree of ``nodes``, read in pieces. A Viewer
    that has no adjacency index has no neighbours to name.
    """
    nodes = np.unique(np.asarray(nodes, dtype=np.int64))
    index = getattr(viewer, "_adjacency_index", None)
    if not nodes.size or not callable(index):
        return np.empty(0, dtype=np.int32)
    ranks = None
    active_limit = None
    if getattr(viewer, "slider_cutoff_active", False):
        ranked_index = getattr(viewer, "_ranked_adjacency_index", None)
        limit_fn = getattr(viewer, "_effective_edge_rank_limit", None)
        if callable(ranked_index) and callable(limit_fn):
            indptr, indices, ranks, _scores = ranked_index()
            active_limit = limit_fn()
        else:
            indptr, indices = index()
    else:
        indptr, indices = index()
    count = len(indptr) - 1
    nodes = nodes[(nodes >= 0) & (nodes < count)]
    if not nodes.size:
        return np.empty(0, dtype=np.int32)
    starts = indptr[nodes]
    if active_limit is not None and ranks is not None:
        limit_i = int(active_limit)
        if limit_i <= 0:
            return np.empty(0, dtype=np.int32)
        raw_ends = indptr[nodes + 1]
        degrees = np.empty(len(nodes), dtype=np.int64)
        for idx in range(len(nodes)):
            s = int(starts[idx])
            e = int(raw_ends[idx])
            if s == e or ranks[s] >= limit_i:
                degrees[idx] = 0
            elif ranks[e - 1] < limit_i:
                degrees[idx] = e - s
            else:
                degrees[idx] = int(np.searchsorted(ranks[s:e], limit_i, side="left"))
    else:
        degrees = indptr[nodes + 1] - starts
    ends = np.cumsum(degrees)
    reached = np.zeros(count, dtype=bool)
    first = 0
    while first < nodes.size:
        before = int(ends[first - 1]) if first else 0
        last = max(first + 1, int(np.searchsorted(ends, before + NEIGHBOUR_CHUNK, side="right")))
        piece = degrees[first:last]
        total = int(piece.sum())
        if total:
            # Entry j of node g reads indices[starts[g] + j]: every node's slice, side by side.
            offsets = np.cumsum(piece) - piece
            gather = np.arange(total, dtype=np.int64) + np.repeat(starts[first:last] - offsets, piece)
            reached[indices[gather]] = True
        first = last
    reached[nodes] = False
    return np.flatnonzero(reached).astype(np.int32)


def selection_state(viewer):
    """What /api/tree/selection answers: the nodes selected in the network, the ones next to them, and the click focus.

    ``indices`` are the Viewer's node numbers, sorted and without repeats, as 4-byte integers (``count`` of them);
    ``focus`` is the node the network's click focus is on, or None. ``connected_on`` is whether the Viewer outlines the
    neighbours of the selected nodes (connected_identification_on); only then, and with a selection, ``connected``
    holds those neighbours as ``indices`` does (``connected_count`` of them, the selected nodes not among them): the
    answer is the nodes, never the edges between them. A page asks for this when it opens and when the selection
    changes, as it hears of the selection through selection_changed and highlight_row.
    """
    count = int(getattr(viewer, "n_nodes", 0) or 0)
    selected = getattr(viewer, "selected_indices", None)
    found = np.zeros(0, dtype=np.int64)
    if selected is not None and len(selected) and count > 0:
        found = np.unique(np.asarray(list(selected), dtype=np.int64))
        found = found[(found >= 0) & (found < count)]
    focus = getattr(viewer, "selected_node_idx", None)
    if not _is_node_number(focus) or not 0 <= int(focus) < count:
        focus = None
    connected_on = connected_identification_on(viewer)
    connected = neighbours_of_nodes(viewer, found) if connected_on and found.size else np.empty(0, dtype=np.int32)
    return {
        "status": "ok",
        "count": int(found.size),
        "indices": _packed(found, "<i4"),
        "focus": None if focus is None else int(focus),
        "connected_on": connected_on,
        "connected_count": int(connected.size),
        "connected": _packed(connected, "<i4"),
    }


def handle_tree_selection(viewer, request):
    """GET /api/tree/selection: the network's selection and focus (selection_state). The web server has checked the request's origin."""
    return 200, selection_state(viewer)


def handle_tree_select(viewer, data):
    """The ``tree_select`` action: select nodes of the network from the tree, as a box selection does.

    ``indices`` is a list of the Viewer's node numbers, and ``mode`` says what is done with the selection the
    network has: "replace" (the nodes become the selection, an empty list clearing it), "add" (they join it) or
    "toggle" (those selected leave it, the others join it). A request that is not well formed changes nothing:
    ``indices`` not a list, longer than the network, or holding anything but whole numbers (a boolean is not one) in
    0..n-1, or another ``mode``. Nodes that are hidden cannot be selected and are left out, as are repeats; when that
    leaves nothing of a request that named some, or the selection comes out as it was, nothing is changed and the
    request succeeds with a note. Returns {"ok", "changed", "selected", "note"}; the page learns the new selection
    from the Viewer's selection_changed event, not from this.
    """
    def refuse(note):
        return {"ok": False, "changed": False, "selected": None, "note": note}

    if isinstance(data, dict) and "gesture" in data:
        return handle_tree_gesture(viewer, data)
    indices = data.get("indices") if isinstance(data, dict) else None
    mode = data.get("mode", "replace") if isinstance(data, dict) else None
    if mode not in SELECT_MODES:
        return refuse("bad_mode")
    count = int(getattr(viewer, "n_nodes", 0) or 0)
    if not isinstance(indices, list):
        return refuse("bad_indices")
    if len(indices) > count:
        return refuse("too_many")
    for value in indices:
        if not _is_node_number(value) or not 0 <= int(value) < count:
            return refuse("bad_indices")
    visible = getattr(viewer, "visible_mask", None)
    if visible is None or len(visible) != count:
        return refuse("no_network")
    requested = np.unique(np.asarray(indices, dtype=np.int64))
    wanted = requested[np.asarray(visible, dtype=bool)[requested]] if requested.size else requested

    current = np.unique(np.asarray(list(getattr(viewer, "selected_indices", None) or []), dtype=np.int64))
    if requested.size and not wanted.size:
        return {"ok": True, "changed": False, "selected": int(current.size), "note": "nothing_selectable"}
    if mode == "replace":
        result = wanted
    elif mode == "add":
        result = np.union1d(current, wanted)
    else:
        result = np.setxor1d(current, wanted)
    if np.array_equal(result, current):
        return {"ok": True, "changed": False, "selected": int(current.size), "note": "unchanged"}

    viewer.selected_indices = [int(value) for value in result]
    viewer._note_hand_selection()
    viewer.update_selection_visual()
    show = getattr(viewer, "_show_selection_status", None)
    if callable(show):
        show()
    return {"ok": True, "changed": True, "selected": int(result.size), "note": None}


def decode_node_set(text, count):
    """The node numbers in a bit set the page sent: base64 of bytes whose bit ``n % 8`` of byte ``n // 8`` is node ``n``.

    One update of a box over 44,000 leaves is then at most 5.5 KB (7.4 KB as text) whatever the box holds, and
    decoding it is one pass over those bytes. Returns the sorted node numbers as int64, or None when the text is not
    base64, is longer than the network needs, or names a node the network does not have.
    """
    if not isinstance(text, str) or len(text) > 4 * ((count + 7) // 8 // 3 + 2):
        return None
    try:
        raw = base64.b64decode(text.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError):
        return None
    if len(raw) > (count + 7) // 8:
        return None
    nodes = np.flatnonzero(np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")).astype(np.int64)
    if nodes.size and int(nodes[-1]) >= count:
        return None
    return nodes


def handle_tree_gesture(viewer, data):
    """A ``tree_select`` that belongs to a box the page is still drawing: the network's selection follows it.

    ``gesture`` is {"id", "phase", "seq"}: the id names the gesture (letters, digits, "_" and "-"), ``seq`` numbers
    its updates, and ``phase`` is "update" (the nodes in the box now), "alive" (the page is still there), "end" (the
    button was let go: the final nodes) or "cancel" (Esc: put the selection back). ``nodes`` (update and end) is the
    nodes in the box as a bit set (decode_node_set) and ``mode`` is "replace" or "toggle", as for a plain request. What
    the Viewer does with them, and what it does when messages come late or not at all, is in
    desktop/Viewer_Selection_Gesture.py; the page learns the selection from the Viewer's selection_changed events.
    A message that is not well formed changes nothing. Returns {"ok", "changed", "selected", "note"}.
    """
    def refuse(note):
        return {"ok": False, "changed": False, "selected": None, "note": note}

    info = data.get("gesture")
    if not isinstance(info, dict):
        return refuse("bad_gesture")
    gesture_id, phase, seq = info.get("id"), info.get("phase"), info.get("seq", 0)
    if not isinstance(gesture_id, str) or not GESTURE_ID.fullmatch(gesture_id) or phase not in GESTURE_PHASES:
        return refuse("bad_gesture")
    gesture = selection_gesture_of(viewer)

    def refuse_message(note):
        # A refused end must still leave the page the truth: the gesture it opened is cancelled, and one final event
        # tells the selection as it is.
        if phase == "end":
            gesture.refuse(gesture_id)
        return refuse(note)

    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0 or (phase == "update" and seq < 1):
        return refuse_message("bad_gesture")
    if phase in ("alive", "cancel"):
        return gesture.drive(gesture_id, phase)
    mode = data.get("mode", "replace")
    if mode not in ("replace", "toggle"):
        return refuse_message("bad_mode")
    count = int(getattr(viewer, "n_nodes", 0) or 0)
    nodes = decode_node_set(data.get("nodes"), count)
    if nodes is None:
        return refuse_message("bad_indices")
    visible = getattr(viewer, "visible_mask", None)
    if visible is None or len(visible) != count:
        return refuse_message("no_network")
    return gesture.drive(gesture_id, phase, seq, nodes, mode == "toggle")


def handle_tree_focus(viewer, data):
    """The ``tree_focus`` action: put the network's click focus on the node of a leaf, as a click on the node does.

    ``index`` (it must be there) is a Viewer node number that is shown in the network, or None to clear the click
    focus (the selection is not touched either way). Anything else, or a node out of range or hidden, changes
    nothing. Returns
    {"ok", "changed", "note"}.
    """
    if not isinstance(data, dict) or "index" not in data:
        return {"ok": False, "changed": False, "note": "bad_index"}
    index = data["index"]
    count = int(getattr(viewer, "n_nodes", 0) or 0)
    if index is None:
        clear = getattr(viewer, "clear_left_click_focus", None)
        if not callable(clear):
            return {"ok": False, "changed": False, "note": "no_network"}
        if getattr(viewer, "selected_node_idx", None) is None:
            return {"ok": True, "changed": False, "note": "unchanged"}
        clear()
        return {"ok": True, "changed": True, "note": None}
    if not _is_node_number(index) or not 0 <= int(index) < count:
        return {"ok": False, "changed": False, "note": "bad_index"}
    index = int(index)
    visible = getattr(viewer, "visible_mask", None)
    if visible is None or len(visible) != count or not bool(visible[index]):
        return {"ok": False, "changed": False, "note": "hidden"}
    focus = getattr(viewer, "apply_left_click_focus", None)
    if not callable(focus):
        return {"ok": False, "changed": False, "note": "no_network"}
    focus(index)
    return {"ok": True, "changed": True, "note": None}


def follow_colors(viewer):
    """Have the viewer tell this module when the nodes are drawn again; once, however often it is asked."""
    if getattr(viewer, "_tree_color_watch", None) is not None:
        return
    viewer._tree_color_watch = ColorWatch(viewer)
    if getattr(viewer, "node_update_listeners", None) is None:
        viewer.node_update_listeners = []
    viewer.node_update_listeners.append(viewer._tree_color_watch)


# ---- The tree in an inspection snapshot ------------------------------------------------------------------------------

# What a source that cannot be shown says, by the status the tree states give.
SNAPSHOT_REASONS = {
    "no_alignment": "no alignment is loaded",
    "unnamed_alignment": "the loaded alignment's name is not one the Embedding MSA tool writes, so it has no guide tree",
    "no_tree": "the loaded alignment has no guide tree file",
    "unreadable": "the guide tree file cannot be read",
    "no_overlap": "none of the tree's leaves is a node of the network",
    "no_network": "no network is loaded",
    "no_edges": "the network has no edges to build the tree from",
    "no_upload": "no tree file has been opened in Tree View",
}
SNAPSHOT_THRESHOLD_FIELDS = ("current", "kept", "cutoff", "k", "score_kind", "top", "bottom", "groups", "forest")


def snapshot_overview(viewer):
    """What a snapshot's summary says of the trees, without reading any: which can be shown, which opens first, why one cannot.

    ``available`` lists the sources (guide, threshold, uploaded) that can be captured as far as can be told without
    reading a file or building the tree (a guide tree file that is there may still be unreadable), ``opens_on``
    the one Tree View opens on (None when there is none), and ``unavailable`` the status of each source that cannot be shown.
    """
    opens_on, guide, threshold_reason = opening_source(viewer)
    unavailable = {}
    if guide["status"] != "present":
        unavailable[SOURCE_GUIDE] = guide["status"]
    if threshold_reason is not None:
        unavailable[SOURCE_THRESHOLD] = threshold_reason
    if stored_upload(viewer) is None:
        unavailable[SOURCE_UPLOADED] = "no_upload"
    available = [source for source in (SOURCE_GUIDE, SOURCE_THRESHOLD, SOURCE_UPLOADED) if source not in unavailable]
    return {"available": available, "opens_on": opens_on if available else None, "unavailable": unavailable}


def _unpacked(payload, key, dtype):
    """The array of a page payload's base64 text, read only."""
    return np.frombuffer(base64.b64decode(payload[key]), dtype=dtype)


def _fingerprint(parent, length, support, labels):
    """Eight hex digits that name a tree: the same arrays and leaf names give the same ones."""
    digest = zlib.crc32(parent.tobytes())
    digest = zlib.crc32(length.tobytes(), digest)
    digest = zlib.crc32(support.tobytes(), digest)
    return f"{zlib.crc32(chr(10).join(labels).encode('utf-8', 'surrogatepass'), digest):08x}"


def _source_state(viewer, source):
    """``(state, upload)`` of one tree source (guide, threshold or uploaded), without changing the source Tree View keeps.

    ``upload`` is the opened tree file's stored upload for the uploaded source, else None. Raises ValueError, in words,
    for a source that does not exist or cannot be shown.
    """
    if source not in SOURCES:
        raise ValueError(f"Tree View does not know a tree called {str(source)[:60]}.")
    upload = None
    if source == SOURCE_THRESHOLD:
        state = threshold_state(viewer)
    elif source == SOURCE_UPLOADED:
        upload = stored_upload(viewer)
        state = uploaded_state(viewer)
    else:
        state = guide_state(viewer)
    if state["status"] != "ok":
        words = SNAPSHOT_REASONS.get(state["status"], state["status"])
        detail = f": {state['reason']}" if state.get("reason") else ""
        shown = ", ".join(other for other in snapshot_overview(viewer)["available"] if other != source) or "none"
        raise ValueError(f"The {source} tree cannot be shown: {words} ({state['status']}{detail}). Trees that can be shown: {shown}.")
    return state, upload


def _snapshot_extra_bytes(upload):
    """Approximate in-memory bytes for freezing an uploaded tree's support_sets, clade_names and attributes."""
    if upload is None:
        return 0
    total = sum(len(name) + 56 for name in upload.clade_names.values())
    for item in upload.support_sets:
        total += len(item.raw) * 4 + len(item.support) + 64
    for attr in upload.attributes:
        if attr.nodes is not None:
            total += len(attr.nodes) * 4
        if attr.kind == "number":
            total += len(attr.values) * 4
        elif attr.kind == "range":
            total += len(attr.low) * 4 + len(attr.high) * 4
        elif attr.kind == "category":
            total += len(attr.codes) * 2 + sum(len(cat) + 48 for cat in attr.categories)
        else:
            total += sum(len(val) + 48 for val in attr.values)
    return total


def _readonly_copy(array, dtype):
    out = np.array(array, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


def _freeze_support_sets(upload):
    if upload is None or not upload.support_sets:
        return []
    frozen = []
    for idx, item in enumerate(upload.support_sets):
        frozen.append({
            "index": idx,
            "name": item.name,
            "scale": item.scale,
            "count": item.count,
            "min": item.min,
            "max": item.max,
            "raw": _readonly_copy(item.raw, "<f4"),
            "support": _readonly_copy(item.support, "i1"),
        })
    return frozen


def _freeze_attributes(upload):
    if upload is None or not upload.attributes:
        return {}
    frozen = {}
    for attr in upload.attributes:
        entry = {
            "key": attr.key,
            "kind": attr.kind,
            "encoding": attr.encoding,
            "scope": attr.scope,
            "count": attr.count,
            "nodes": None if attr.nodes is None else _readonly_copy(attr.nodes, "<i4"),
        }
        if attr.kind == "number":
            entry["min"] = attr.min
            entry["max"] = attr.max
            entry["values"] = _readonly_copy(attr.values, "<f4")
        elif attr.kind == "range":
            entry["min"] = attr.min
            entry["max"] = attr.max
            entry["low"] = _readonly_copy(attr.low, "<f4")
            entry["high"] = _readonly_copy(attr.high, "<f4")
        elif attr.kind == "category":
            entry["categories"] = tuple(attr.categories)
            entry["category_counts"] = tuple(attr.category_counts)
            entry["codes"] = _readonly_copy(attr.codes, "<i2")
        else:
            entry["values"] = tuple(attr.values)
        frozen[attr.key] = entry
    return frozen


def capture_snapshot_part(viewer, options, budget_bytes):
    """Freeze one tree for an inspection snapshot: ``options["tree_source"]`` (guide, threshold or uploaded), else the one Tree View opens on.

    Read only: the choice of source Tree View keeps is not touched. Raises ValueError, in words, for a source that cannot
    be shown or a tree too big for ``budget_bytes``. Returns what tree_snapshot reads: the arrays Tree View is sent,
    the leaf labels, the clade names, support sets and columnar attributes an uploaded file gives, ``artificial`` (the
    nodes whose place stands for no score), ``not_aligned`` and ``ambiguous`` leaves, ``index`` (tree_snapshot.tree_index)
    and the ``summary`` the snapshot's overview shows.
    """
    from web_ui.tree import tree_snapshot

    source = options.get("tree_source") or opening_source(viewer)[0]
    state, upload = _source_state(viewer, source)
    counts = state["counts"]
    needed = counts["nodes"] * 40 + sum(len(label) + 56 for label in state["labels"]) + _snapshot_extra_bytes(upload)
    if needed > budget_bytes:
        raise ValueError("The tree is too large for the snapshot memory budget.")
    parent = _unpacked(state, "parent", "<i4")
    length = _unpacked(state, "length", "<f4")
    support = _unpacked(state, "support", "i1")
    viewer_node = _unpacked(state, "viewer_node", "<i4")
    labels = list(state["labels"])
    frozen_support_sets = _freeze_support_sets(upload)
    frozen_attributes = _freeze_attributes(upload)
    index = tree_snapshot.tree_index(parent, length)
    root = len(parent) - 1
    artificial = np.zeros(len(parent), dtype=bool)
    threshold = None
    if source == SOURCE_THRESHOLD:
        info = state["threshold"]
        threshold = {key: info[key] for key in SNAPSHOT_THRESHOLD_FIELDS if key in info}
        if info["forest"]:
            # The groups that share no kept edge hang from one root put below the lowest score: its place and the
            # lengths of the branches to it stand for no score.
            artificial[root] = True
            artificial[np.flatnonzero(parent == root)] = True
        used = "artificial" if info["forest"] else "network"
        support_kind = None
    elif source == SOURCE_UPLOADED:
        used = "file"
        support_kind = "file" if ((support >= 0).any() or any(item["count"] > 0 for item in frozen_support_sets)) else None
    else:
        used = "file" if state["rooted"] is True else "midpoint"
        support_kind = "split_stability" if (support >= 0).any() else None
    shown = viewer_node >= 0
    not_aligned = np.zeros(len(labels), dtype=bool)
    if source == SOURCE_GUIDE:
        aligned = getattr(loaded_alignment(viewer)[0], "aligned_node_mask", None)
        headers = getattr(viewer, "full_headers", ()) or ()
        if aligned is not None and len(aligned) == len(headers) and shown.any():
            not_aligned[shown] = ~np.asarray(aligned, dtype=bool)[viewer_node[shown]]
    ambiguous = np.zeros(0, dtype=np.int64)
    if upload is not None and state["match"]["ambiguous"]:
        ambiguous = np.asarray(_match(upload.labels, [str(header) for header in (getattr(viewer, "full_headers", ()) or ())])[2], dtype=np.int64)
    summary = {
        "source": source,
        "name": state.get("name"),
        "file": state.get("tree_path") if source == SOURCE_GUIDE else upload.name if upload is not None else None,
        "rooted": state["rooted"],
        "root": used,
        "has_lengths": bool(state["has_lengths"]),
        "support_kind": support_kind,
        "counts": {**counts, "clades": counts["nodes"] - counts["leaves"]},
        "warnings": [{key: warning[key] for key in ("code", "count") if key in warning} for warning in state["warnings"]],
        "threshold": threshold,
        "fingerprint": _fingerprint(parent, length, support, labels),
    }
    if frozen_support_sets:
        summary["support_sets"] = [
            {
                "index": s["index"],
                "name": s["name"],
                "scale": s["scale"],
                "count": s["count"],
                "min": tree_snapshot.significant(s["min"]),
                "max": tree_snapshot.significant(s["max"]),
            }
            for s in frozen_support_sets
        ]
    if frozen_attributes:
        summary["attributes"] = [
            {
                "key": attr["key"],
                "kind": attr["kind"],
                "scope": attr["scope"],
                "count": attr["count"],
                **({"min": tree_snapshot.significant(attr["min"]), "max": tree_snapshot.significant(attr["max"])}
                   if attr["kind"] in ("number", "range") else {}),
                **({"categories": list(attr["categories"][:12]), "category_count": len(attr["categories"])}
                   if attr["kind"] == "category" else {}),
            }
            for attr in frozen_attributes.values()
        ]
    return {
        "source": source, "summary": summary, "parent": parent, "length": length, "support": support,
        "support_sets": frozen_support_sets, "attributes": frozen_attributes,
        "viewer_node": viewer_node, "labels": labels, "has_lengths": summary["has_lengths"],
        "clade_names": dict(upload.clade_names) if upload is not None else {}, "artificial": artificial,
        "not_aligned": not_aligned, "ambiguous": ambiguous, "index": index,
    }


# ---- Clades as selection-expression labels: #clade:N# -----------------------------------------------------------------

CLADE_NAMESPACE = "clade"


def _tree_name(source, file):
    """The tree a clade label was read against, as a phrase that a message holds (translated with it)."""
    if source == SOURCE_THRESHOLD:
        return Message("the network threshold tree")
    if source == SOURCE_UPLOADED:
        return Message("the tree file {file}", file=file or "")
    return Message("the MSA Guide Tree")


def _clade_nodes(index, viewer_node, node_count, value, tree):
    """The network nodes of the leaves of clade ``value`` (the text of N in ``#clade:N#``), as a boolean mask over the network.

    ``index`` is tree_snapshot.tree_index of the tree and ``viewer_node`` the network node of each leaf (-1 for a
    leaf that is no node). The clade number is the node's number in the arrays Tree View draws; it must name an
    internal node. ``tree`` is the tree's name for the messages. Raises ValueError with a Message otherwise.
    """
    text = str(value).strip()
    if not re.fullmatch(r"0|[1-9]\d*", text):
        raise ValueError(Message(
            "'{clade}' is not a clade number: write #clade:N# with N the whole number Tree View shows for a clade.",
            clade=text,
        ))
    clade = int(text)
    is_leaf = index["is_leaf"]
    if clade >= len(is_leaf) or is_leaf[clade]:
        raise ValueError(Message(
            "There is no clade {clade} in {tree}. A clade is an internal node of the tree, numbered as Tree View "
            "shows it; this tree has {count}.",
            tree=tree, clade=clade, count=int(len(is_leaf) - len(index["leaf_node"])),
        ))
    leaves = viewer_node[index["first_leaf"][clade]:index["last_leaf"][clade] + 1]
    mask = np.zeros(node_count, dtype=bool)
    mask[leaves[leaves >= 0]] = True
    return mask


def resolve_live_clade(viewer, value):
    """``#clade:N#`` in a command: the nodes of clade N of the tree Tree View keeps (else the one it opens on), and a note naming it.

    Builds the tree if it is not at hand (the guide tree file is read once per version, the threshold tree is cut from
    the edges). Raises ValueError, with a Message when the clade does not exist, and in words when the tree cannot be
    shown.
    """
    from web_ui.tree import tree_snapshot

    source = opening_source(viewer)[0]
    state, upload = _source_state(viewer, source)
    parent = _unpacked(state, "parent", "<i4")
    length = _unpacked(state, "length", "<f4")
    viewer_node = _unpacked(state, "viewer_node", "<i4")
    tree = _tree_name(source, upload.name if upload is not None else None)
    index = tree_snapshot.tree_index(parent, length)
    mask = _clade_nodes(index, viewer_node, len(getattr(viewer, "full_headers", ()) or ()), value, tree)
    return mask, Message("Clade {clade} of {tree}.", clade=int(str(value).strip()), tree=tree)


def resolve_snapshot_clade(frozen, snapshot, value):
    """``#clade:N#`` in an inspection snapshot: the nodes of clade N of the tree the snapshot froze."""
    summary = frozen["summary"]
    tree = _tree_name(frozen["source"], summary.get("file"))
    return _clade_nodes(frozen["index"], frozen["viewer_node"], len(snapshot["headers"]), value, tree)


# ---- Persistent Rooting & Phylogenetic Evolutionary Analysis (uploaded trees only) ------------------------------------


def _read_on_viewer_thread(viewer, reader):
    """Run a short read-only snapshot callable via the Viewer's Qt bridge when available."""
    web_server = getattr(viewer, "web_server", None)
    bridge = getattr(web_server, "inspection_bridge", None)
    call_fn = getattr(bridge, "call", None)
    if callable(call_fn):
        return call_fn(reader)
    return reader()


def _broadcast_event(viewer, payload: dict):
    broadcast = getattr(viewer, "broadcast_event", None)
    if callable(broadcast):
        broadcast(payload)


def _parse_json_body(request) -> dict:
    raw = getattr(request, "body", b"")
    if not raw:
        return {}
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(Message("Invalid JSON request body: {error}", error=str(error))) from error
    if not isinstance(data, dict):
        raise ValueError(Message("Request body must be a JSON object."))
    return data


def _query_str(qs: dict, key: str, default=None):
    values = qs.get(key)
    if not values:
        return default
    val = str(values[0]).strip()
    return val if val else default


def _query_int(qs: dict, key: str, default=None, *, required: bool = False, min_value=None, max_value=None):
    raw = _query_str(qs, key, None)
    if raw is None:
        if required:
            raise ValueError(Message("Missing required query parameter '{name}'.", name=key))
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(Message("Query parameter '{name}' must be an integer.", name=key)) from error
    if min_value is not None and value < min_value:
        raise ValueError(Message("Query parameter '{name}' is out of range.", name=key))
    if max_value is not None and value > max_value:
        raise ValueError(Message("Query parameter '{name}' is out of range.", name=key))
    return value


def _parse_float_param(params: dict, name: str, default: float) -> float:
    raw = params.get(name, default)
    if raw is None or raw == "":
        return float(default)
    if isinstance(raw, bool):
        raise ValueError(Message("Parameter '{name}' must be a number.", name=name))
    try:
        val = float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(Message("Parameter '{name}' must be a number.", name=name)) from error
    if not math.isfinite(val):
        raise ValueError(Message("Parameter '{name}' must be finite.", name=name))
    return val


def _parse_int_param(params: dict, name: str, default: int, *, min_value=None, max_value=None) -> int:
    raw = params.get(name, default)
    if raw is None or raw == "":
        val = int(default)
    elif isinstance(raw, bool):
        raise ValueError(Message("Parameter '{name}' must be an integer.", name=name))
    else:
        try:
            val = int(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(Message("Parameter '{name}' must be an integer.", name=name)) from error
    if min_value is not None:
        val = max(int(min_value), val)
    if max_value is not None:
        val = min(int(max_value), val)
    return val


def _leaf_nodes_of_parent(parent: np.ndarray) -> np.ndarray:
    n = int(len(parent))
    counts = np.bincount(parent[:-1], minlength=n) if n > 1 else np.zeros(n, dtype=np.int64)
    return np.flatnonzero(counts == 0).astype(np.int32, copy=False)


def _subtree_leaf_counts_arr(parent: np.ndarray, leaf_nodes: np.ndarray) -> np.ndarray:
    n = int(len(parent))
    counts = np.zeros(n, dtype=np.int32)
    counts[leaf_nodes] = 1
    for u in range(n - 1):
        counts[int(parent[u])] += counts[u]
    return counts


def _viewer_to_aln_map(viewer, n_nodes: int) -> np.ndarray:
    """Return length-``n_nodes`` int64 array mapping each Viewer node to its alignment matrix row (or -1)."""
    alignment = getattr(viewer, "alignment", None)
    if alignment is None or getattr(alignment, "aln", None) is None:
        return np.full(n_nodes, -1, dtype=np.int64)
    stored = getattr(alignment, "viewer_to_aln", None)
    if stored is not None:
        arr = np.asarray(stored, dtype=np.int64)
        if arr.shape == (n_nodes,):
            return arr.copy()
    aln = alignment.aln
    seq_map = getattr(alignment, "seq_map", None) or getattr(aln, "header_map", None) or {}
    headers = getattr(viewer, "full_headers", None) or ()
    out = np.full(n_nodes, -1, dtype=np.int64)
    for idx, hdr in enumerate(headers):
        if idx >= n_nodes:
            break
        row = seq_map.get(hdr)
        if row is not None:
            out[idx] = int(row)
    return out


def _extract_alignment_info(viewer) -> dict:
    """Inspect whether ``viewer`` has a usable alignment matrix on the owning thread."""
    alignment = getattr(viewer, "alignment", None)
    aln = getattr(alignment, "aln", None) if alignment is not None else None
    matrix = getattr(aln, "matrix", None) if aln is not None else None
    shape = getattr(matrix, "shape", None) if matrix is not None else None
    has_alignment = bool(
        alignment is not None
        and aln is not None
        and matrix is not None
        and isinstance(shape, tuple)
        and len(shape) == 2
        and int(shape[0]) > 0
        and int(shape[1]) > 0
    )
    if not has_alignment:
        return {
            "has_alignment": False,
            "msa_file": None,
            "matrix": None,
            "int_to_aa": {},
            "col_indices": [],
            "col_labels": [],
            "col_to_label": {},
        }
    raw_msa = getattr(alignment, "msa_file", None)
    msa_file = os.fspath(raw_msa) if (raw_msa and str(raw_msa).strip()) else None
    int_to_aa = dict(getattr(aln, "int_to_aa", None) or {})
    n_raw_cols = int(shape[1])
    raw_map = getattr(alignment, "col_to_label", None) or {}
    if raw_map:
        col_indices = sorted(int(c) for c in raw_map.keys() if 0 <= int(c) < n_raw_cols)
        col_labels = [str(raw_map[c]) for c in col_indices]
        col_to_label = {int(c): str(raw_map[c]) for c in col_indices}
    else:
        col_indices = list(range(n_raw_cols))
        col_labels = [str(c + 1) for c in col_indices]
        col_to_label = {c: str(c + 1) for c in col_indices}
    return {
        "has_alignment": True,
        "msa_file": msa_file,
        "matrix": matrix,
        "int_to_aa": int_to_aa,
        "col_indices": col_indices,
        "col_labels": col_labels,
        "col_to_label": col_to_label,
    }


def _clean_metadata_cell(val, col_type: str = "text"):
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            return None
        if col_type == "number":
            return str(int(fval)) if fval.is_integer() else f"{fval:g}"
        return f"{fval:g}"
    if isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_)):
        return str(int(val))
    text = str(val).strip()
    return text if text else None


def _cluster_label_str(cid):
    if cid is None:
        return None
    val = int(cid)
    return f"Cluster {val}" if val >= 0 else None


def _discover_discrete_traits(viewer_node: np.ndarray, cluster_labels, metadata, n_nodes: int) -> list[dict]:
    """List discrete SSN cluster and Meta Data traits with >= 2 categories across matched tree leaves."""
    matched = viewer_node[(viewer_node >= 0) & (viewer_node < n_nodes)]
    if matched.size < 2:
        return []
    matched_list = matched.tolist()
    traits: list[dict] = []

    if cluster_labels is not None and len(cluster_labels) == n_nodes:
        counts: dict[str, int] = {}
        for vnode in matched_list:
            lbl = _cluster_label_str(cluster_labels[vnode])
            if lbl is not None:
                counts[lbl] = counts.get(lbl, 0) + 1
        if len(counts) >= 2:
            ranked = [name for name, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
            traits.append({
                "id": "cluster",
                "label": "SSN Clusters",
                "kind": "category",
                "categories": ranked[:32],
                "category_count": len(ranked),
            })

    if isinstance(metadata, dict):
        for col_name, meta_entry in metadata.items():
            if not isinstance(meta_entry, dict):
                continue
            vals = meta_entry.get("values")
            if vals is None or len(vals) != n_nodes:
                continue
            col_type = str(meta_entry.get("type") or "text").strip().lower()
            counts = {}
            too_many = False
            for vnode in matched_list:
                cleaned = _clean_metadata_cell(vals[vnode], col_type)
                if cleaned is None:
                    continue
                counts[cleaned] = counts.get(cleaned, 0) + 1
                if col_type != "text" and len(counts) > EVO_MAX_DISCRETE_CARDINALITY:
                    too_many = True
                    break
            if too_many or len(counts) < 2:
                continue
            ranked = [name for name, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
            traits.append({
                "id": f"meta:{col_name}",
                "label": str(col_name),
                "kind": "category",
                "categories": ranked[:32],
                "category_count": len(ranked),
            })

    return traits


def _has_any_discrete_trait(viewer_node: np.ndarray, cluster_labels, metadata, n_nodes: int) -> bool:
    """Fast O(1)-exit check for whether at least one discrete trait exists on matched tree leaves."""
    matched = viewer_node[(viewer_node >= 0) & (viewer_node < n_nodes)]
    if matched.size < 2:
        return False
    matched_list = matched.tolist()

    if cluster_labels is not None and len(cluster_labels) == n_nodes:
        seen = set()
        for vnode in matched_list:
            lbl = _cluster_label_str(cluster_labels[vnode])
            if lbl is not None:
                seen.add(lbl)
                if len(seen) >= 2:
                    return True

    if isinstance(metadata, dict):
        for meta_entry in metadata.values():
            if not isinstance(meta_entry, dict):
                continue
            vals = meta_entry.get("values")
            if vals is None or len(vals) != n_nodes:
                continue
            col_type = str(meta_entry.get("type") or "text").strip().lower()
            seen = set()
            too_many = False
            for vnode in matched_list:
                cleaned = _clean_metadata_cell(vals[vnode], col_type)
                if cleaned is None:
                    continue
                seen.add(cleaned)
                if col_type == "text" and len(seen) >= 2:
                    return True
                if col_type != "text" and len(seen) > EVO_MAX_DISCRETE_CARDINALITY:
                    too_many = True
                    break
            if not too_many and len(seen) >= 2:
                return True
    return False


def _evo_data_meta(viewer, viewer_node: np.ndarray) -> dict:
    """Compute lightweight evolution availability flags for ``GET /api/tree/data``."""

    def _read():
        headers = getattr(viewer, "full_headers", None) or ()
        n_nodes = len(headers)
        aln_info = _extract_alignment_info(viewer)
        has_aln = aln_info["has_alignment"]
        n_aligned = 0
        if has_aln and n_nodes > 0:
            v2a = _viewer_to_aln_map(viewer, n_nodes)
            n_rows = int(aln_info["matrix"].shape[0])
            matched = viewer_node[(viewer_node >= 0) & (viewer_node < n_nodes)]
            if matched.size:
                rows = v2a[matched]
                n_aligned = int(np.count_nonzero((rows >= 0) & (rows < n_rows)))
        has_traits = _has_any_discrete_trait(
            viewer_node,
            getattr(viewer, "cluster_labels", None),
            getattr(viewer, "metadata", None),
            n_nodes,
        )
        return {
            "evo_has_alignment": has_aln,
            "evo_aligned_leaves": n_aligned,
            "can_evolve": bool(has_aln or has_traits),
        }

    return _read_on_viewer_thread(viewer, _read)


def _extract_trait_for_nodes(trait_id: str, node_indices: np.ndarray, cluster_labels, metadata, n_nodes: int):
    """Extract ``(trait_label, list[str | None])`` for ``node_indices`` (entries ``< 0`` yield None)."""
    tid = str(trait_id or "").strip()
    if tid == "cluster":
        if cluster_labels is None or len(cluster_labels) != n_nodes:
            raise ValueError(Message("No SSN cluster labels are available in the Viewer."))
        values = [
            _cluster_label_str(cluster_labels[int(vn)]) if 0 <= int(vn) < n_nodes else None
            for vn in node_indices.tolist()
        ]
        return "SSN Clusters", values

    if tid.startswith("meta:"):
        col_name = tid[len("meta:"):]
        if not isinstance(metadata, dict) or col_name not in metadata:
            raise ValueError(Message("Metadata column '{name}' was not found.", name=col_name))
        meta_entry = metadata[col_name]
        if not isinstance(meta_entry, dict):
            raise ValueError(Message("Metadata column '{name}' has an unsupported format.", name=col_name))
        vals = meta_entry.get("values")
        if vals is None or len(vals) != n_nodes:
            raise ValueError(Message("Metadata column '{name}' does not match the network size.", name=col_name))
        col_type = str(meta_entry.get("type") or "text").strip().lower()
        values = [
            _clean_metadata_cell(vals[int(vn)], col_type) if 0 <= int(vn) < n_nodes else None
            for vn in node_indices.tolist()
        ]
        return str(col_name), values

    raise ValueError(Message("Unsupported trait identifier '{trait}'.", trait=tid))


@dataclass
class _TreeEvoRun:
    run_id: str
    tree_id: str
    method: str
    method_label: str
    is_rooted: bool
    elapsed_sec: float
    n_aligned_leaves: int
    parent: np.ndarray
    length: np.ndarray
    leaf_nodes: np.ndarray
    col_indices: list[int]
    col_labels: list[str]
    col_to_site: dict[int, int]
    states: np.ndarray
    support: np.ndarray
    ambiguous: np.ndarray
    summary_payload: dict


class _TreeEvoSession:
    """Lazy per-viewer LRU cache of completed evolutionary runs and active job state."""

    def __init__(self):
        self._lock = threading.Lock()
        self._runs: OrderedDict[str, _TreeEvoRun] = OrderedDict()
        self._last_by_tree: dict[str, tuple[str, str]] = {}
        self._tree_epochs: dict[str, int] = {}
        self._fallback_job_seq = 0
        self._active_job: dict | None = None
        self._active_tree_id: str | None = None
        self._active_scheduler_job_id = None
        self._active_fallback_handle: JobHandle | None = None
        self._last_progress_emit = 0.0

    def tree_epoch(self, tree_id: str) -> int:
        with self._lock:
            return int(self._tree_epochs.get(tree_id, 0))

    def is_epoch_current(self, tree_id: str, epoch: int) -> bool:
        with self._lock:
            return int(self._tree_epochs.get(tree_id, 0)) == int(epoch)

    def put_run(self, entry: _TreeEvoRun, *, expected_epoch: int | None = None) -> bool:
        with self._lock:
            if expected_epoch is not None and int(self._tree_epochs.get(entry.tree_id, 0)) != int(expected_epoch):
                return False
            self._runs[entry.run_id] = entry
            self._runs.move_to_end(entry.run_id)
            while len(self._runs) > EVO_MAX_RUN_CACHE:
                evicted_id, evicted = self._runs.popitem(last=False)
                last_info = self._last_by_tree.get(evicted.tree_id)
                if last_info is not None and last_info[0] == evicted_id:
                    self._last_by_tree.pop(evicted.tree_id, None)
            self._last_by_tree[entry.tree_id] = (entry.run_id, entry.method)
            return True

    def get_run(self, tree_id: str, run_id: str | None = None) -> _TreeEvoRun | None:
        with self._lock:
            target = run_id
            if not target:
                last_info = self._last_by_tree.get(tree_id)
                target = last_info[0] if last_info is not None else None
            if not target:
                return None
            entry = self._runs.get(target)
            if entry is None or entry.tree_id != tree_id:
                return None
            self._runs.move_to_end(target)
            return entry

    def last_for_tree(self, tree_id: str) -> tuple[str | None, str | None]:
        with self._lock:
            info = self._last_by_tree.get(tree_id)
            if info is None or info[0] not in self._runs:
                return None, None
            return info[0], info[1]

    def invalidate_tree(self, tree_id: str):
        """Evict cached runs for ``tree_id`` and return any cancellation target for an active job on it."""
        with self._lock:
            self._tree_epochs[tree_id] = int(self._tree_epochs.get(tree_id, 0)) + 1
            stale = [rid for rid, run in self._runs.items() if run.tree_id == tree_id]
            for rid in stale:
                self._runs.pop(rid, None)
            self._last_by_tree.pop(tree_id, None)
            if self._active_job is not None and self._active_tree_id == tree_id:
                return True, self._active_scheduler_job_id, self._active_fallback_handle
            return False, None, None

    def has_active_job(self) -> bool:
        with self._lock:
            return self._active_job is not None

    def try_begin_job(self, *, tree_id: str, method: str) -> bool:
        with self._lock:
            if self._active_job is not None:
                return False
            self._active_job = {
                "job_id": None,
                "tree_id": tree_id,
                "stage": "queued",
                "pct": 0,
                "progress": 0,
                "message": "",
                "method": method,
            }
            self._active_tree_id = tree_id
            self._active_scheduler_job_id = None
            self._active_fallback_handle = None
            self._last_progress_emit = 0.0
            return True

    def bind_job(self, job_id, *, scheduler_job_id=None, fallback_handle: JobHandle | None = None):
        with self._lock:
            if self._active_job is not None:
                self._active_job["job_id"] = job_id
            self._active_scheduler_job_id = scheduler_job_id
            self._active_fallback_handle = fallback_handle

    def next_fallback_job_id(self) -> str:
        with self._lock:
            self._fallback_job_seq += 1
            return f"tree-evo-{self._fallback_job_seq}"

    def update_progress(self, stage: str, pct: int, message: str) -> tuple[bool, dict | None]:
        now = time.monotonic()
        with self._lock:
            if self._active_job is None:
                return False, None
            stage_changed = stage != self._active_job["stage"]
            pct_i = int(max(0, min(100, pct)))
            pct_changed = pct_i != self._active_job["pct"]
            msg_s = str(message)
            msg_changed = msg_s != self._active_job["message"]
            self._active_job["stage"] = str(stage)
            self._active_job["pct"] = pct_i
            self._active_job["progress"] = pct_i
            self._active_job["message"] = msg_s
            should_emit = (
                stage_changed
                or pct_i >= 100
                or ((pct_changed or msg_changed) and (now - self._last_progress_emit >= EVO_PROGRESS_COALESCE_SECONDS))
            )
            if should_emit:
                self._last_progress_emit = now
            return should_emit, dict(self._active_job)

    def clear_active_job(self):
        with self._lock:
            self._active_job = None
            self._active_tree_id = None
            self._active_scheduler_job_id = None
            self._active_fallback_handle = None

    def active_job_snapshot(self, tree_id: str | None = None) -> dict | None:
        with self._lock:
            if self._active_job is None:
                return None
            if tree_id is not None and self._active_tree_id != tree_id:
                return None
            return dict(self._active_job)

    def cancellation_target(self):
        with self._lock:
            if self._active_job is None:
                return False, None, None
            return True, self._active_scheduler_job_id, self._active_fallback_handle


def _get_evo_session(viewer) -> _TreeEvoSession:
    session = getattr(viewer, "_tree_evo_session", None)
    if session is not None:
        return session
    with _EVO_SESSION_INIT_LOCK:
        session = getattr(viewer, "_tree_evo_session", None)
        if session is None:
            session = _TreeEvoSession()
            viewer._tree_evo_session = session
        return session


def _cancel_target(viewer, scheduler_job_id, fallback_handle) -> bool:
    scheduler = getattr(viewer, "background_job_scheduler", None)
    if scheduler_job_id is not None and scheduler is not None and hasattr(scheduler, "cancel"):
        return bool(scheduler.cancel(scheduler_job_id))
    if fallback_handle is not None:
        fallback_handle.request()
        return True
    return False


def _invalidate_evo_for_tree(viewer, tree_id: str):
    session = getattr(viewer, "_tree_evo_session", None)
    if session is None or not tree_id:
        return
    running, scheduler_job_id, fallback_handle = session.invalidate_tree(tree_id)
    if running:
        _cancel_target(viewer, scheduler_job_id, fallback_handle)


def _active_uploaded_entry(viewer):
    """Return ``(entry, upload, user_root, saved_to_disk, tree_id)`` when active source is uploaded, else all None."""
    src = getattr(viewer, "_tree_source", None)
    if src is not None and src != SOURCE_UPLOADED:
        return None, None, None, False, None
    upload = stored_upload(viewer)
    if upload is None:
        return None, None, None, False, None
    if src != SOURCE_UPLOADED and opening_source(viewer)[0] != SOURCE_UPLOADED:
        return None, None, None, False, None
    with _UPLOAD_LOCK:
        entries, active_id = _ensure_library(viewer)
        entry = _find_entry(entries, active_id) if active_id else None
        if entry is None and entries:
            entry = entries[-1]
        user_root = entry.get("user_root") if entry is not None else getattr(viewer, "_tree_user_root", None)
        storage_available = _tree_storage_dir(viewer) is not None
        saved_to_disk = bool(storage_available and entry is not None and entry.get("saved"))
        tree_id = entry["id"] if entry is not None else "current"
    return entry, upload, user_root, saved_to_disk, tree_id


def _require_active_uploaded(viewer):
    entry, upload, user_root, saved_to_disk, tree_id = _active_uploaded_entry(viewer)
    if upload is None:
        raise ValueError(Message("Evolutionary analysis is only available for uploaded phylogenetic trees."))
    return entry, upload, user_root, saved_to_disk, tree_id


def handle_tree_root(viewer, request):
    """POST /api/tree/root: persistently root (midpoint/outgroup) or restore original root on the active uploaded tree."""
    src = getattr(viewer, "_tree_source", None)
    if src is not None and src != SOURCE_UPLOADED:
        raise ValueError(Message("Tree rooting is only available for uploaded phylogenetic trees."))
    if stored_upload(viewer) is None:
        raise ValueError(Message("Tree rooting is only available for uploaded phylogenetic trees."))
    if src != SOURCE_UPLOADED and opening_source(viewer)[0] != SOURCE_UPLOADED:
        raise ValueError(Message("Tree rooting is only available for uploaded phylogenetic trees."))

    params = _parse_json_body(request)
    mode = str(params.get("mode") or "").strip().lower()
    if mode not in ("midpoint", "outgroup", "original"):
        raise ValueError(Message("Unsupported rooting mode. Choose midpoint, outgroup, or original."))

    with _UPLOAD_LOCK:
        entries, active_id = _ensure_library(viewer)
        entry = _find_entry(entries, active_id) if active_id else (entries[-1] if entries else None)
        if entry is not None:
            effective = _load_entry_upload(viewer, entry)
            if effective is None:
                raise ValueError(Message("The active uploaded tree could not be read."))
            original = entry.get("original_upload") or effective
            tid = entry["id"]
        else:
            effective = getattr(viewer, "_tree_upload", None)
            if effective is None:
                raise ValueError(Message("Tree rooting is only available for uploaded phylogenetic trees."))
            original = getattr(viewer, "_tree_upload_original", None) or effective
            viewer._tree_upload_original = original
            tid = "current"

        if mode == "original":
            new_user_root = None
            new_effective = original
        elif mode == "midpoint":
            new_user_root = {"mode": "midpoint", "label": "Midpoint root", "leaves_count": 0}
            new_effective = _apply_user_root_to_upload(original, new_user_root)
        else:
            raw_node = params.get("node")
            if not _is_node_number(raw_node) or not (0 <= int(raw_node) < len(effective.parent) - 1):
                raise ValueError(Message("Outgroup node must be a non-root node index of the active tree."))
            pos = _clamp_root_position(params.get("position", 0.5))
            outgroup_leaves = Phylo_Evolution.subtree_leaf_labels(
                effective.parent, effective.labels, int(raw_node)
            )
            label = outgroup_leaves[0] if len(outgroup_leaves) == 1 else f"{len(outgroup_leaves)} leaves"
            new_user_root = {
                "mode": "outgroup",
                "leaves": outgroup_leaves,
                "position": pos,
                "label": label,
                "leaves_count": len(outgroup_leaves),
            }
            new_effective = _apply_user_root_to_upload(original, new_user_root)

        saved_to_disk = False
        storage_dir = _tree_storage_dir(viewer)
        if entry is not None:
            entry["original_upload"] = original
            entry["user_root"] = new_user_root
            entry["upload"] = new_effective
            viewer._tree_upload = new_effective
            if storage_dir is not None:
                try:
                    saved_to_disk = _save_entry_archive(storage_dir, entry["id"], original, user_root=new_user_root)
                    if saved_to_disk and not entry.get("saved"):
                        entry["saved"] = True
                        _write_library_index(storage_dir, entries, entry["id"])
                except OSError:
                    saved_to_disk = False
        else:
            viewer._tree_user_root = new_user_root
            viewer._tree_upload = new_effective

    _invalidate_evo_for_tree(viewer, tid)
    return 200, {
        "status": "ok",
        "tree_id": tid,
        "user_root": _public_user_root(new_user_root, saved_to_disk=saved_to_disk),
        "saved_to_disk": saved_to_disk,
    }


def handle_tree_evo_state(viewer, _request=None):
    """GET /api/tree/evo/state: overview of rooting, alignment coverage, discrete traits, and job state."""
    entry, upload, user_root, saved_to_disk, tree_id = _active_uploaded_entry(viewer)
    if upload is None:
        return 200, {
            "available": False,
            "reason": display_text(Message("Evolutionary analysis is only available for uploaded phylogenetic trees.")),
            "tree_id": None,
            "is_rooted": False,
            "user_root": None,
            "has_alignment": False,
            "msa_file": None,
            "n_leaves": 0,
            "n_aligned_leaves": 0,
            "n_cols": 0,
            "col_labels": [],
            "col_indices": [],
            "traits": [],
            "active_job": None,
            "last_run_id": None,
            "last_method": None,
        }

    def _read():
        headers = [str(h) for h in (getattr(viewer, "full_headers", None) or ())]
        n_nodes = len(headers)
        viewer_node, _report = match_labels(upload.labels, headers)
        aln_info = _extract_alignment_info(viewer)
        n_aligned = 0
        if aln_info["has_alignment"] and n_nodes > 0:
            v2a = _viewer_to_aln_map(viewer, n_nodes)
            n_rows = int(aln_info["matrix"].shape[0])
            matched = viewer_node[(viewer_node >= 0) & (viewer_node < n_nodes)]
            if matched.size:
                rows = v2a[matched]
                n_aligned = int(np.count_nonzero((rows >= 0) & (rows < n_rows)))
        traits = _discover_discrete_traits(
            viewer_node,
            getattr(viewer, "cluster_labels", None),
            getattr(viewer, "metadata", None),
            n_nodes,
        )
        return {
            "has_alignment": aln_info["has_alignment"],
            "msa_file": aln_info["msa_file"],
            "n_aligned_leaves": n_aligned,
            "col_indices": aln_info["col_indices"],
            "col_labels": aln_info["col_labels"],
            "traits": traits,
        }

    snap = _read_on_viewer_thread(viewer, _read)
    session = _get_evo_session(viewer)
    last_run_id, last_method = session.last_for_tree(tree_id)
    is_rooted = bool(user_root is not None or upload.rooted is True)

    return 200, {
        "available": True,
        "reason": None,
        "tree_id": tree_id,
        "is_rooted": is_rooted,
        "user_root": _public_user_root(user_root, saved_to_disk=saved_to_disk),
        "has_alignment": snap["has_alignment"],
        "msa_file": snap["msa_file"],
        "n_leaves": len(upload.labels),
        "n_aligned_leaves": snap["n_aligned_leaves"],
        "n_cols": len(snap["col_indices"]),
        "col_labels": snap["col_labels"],
        "col_indices": snap["col_indices"],
        "traits": snap["traits"],
        "active_job": session.active_job_snapshot(tree_id),
        "last_run_id": last_run_id,
        "last_method": last_method,
    }


def _extract_raw_submatrix(matrix, rows: np.ndarray, cols: list[int] | np.ndarray) -> np.ndarray:
    rows_arr = np.asarray(rows, dtype=np.intp)
    cols_arr = np.asarray(cols, dtype=np.intp)
    n_rows = int(rows_arr.size)
    n_cols = int(cols_arr.size)
    if n_rows == 0 or n_cols == 0:
        return np.zeros((n_rows, n_cols), dtype=np.uint8)
    if sparse.issparse(matrix):
        if getattr(matrix, "format", None) == "csr" and getattr(matrix, "has_canonical_format", False):
            fast = extract_csr_uint8_block(
                matrix.indptr,
                matrix.indices,
                matrix.data,
                int(matrix.shape[0]),
                int(matrix.shape[1]),
                rows_arr,
                cols_arr,
                has_sorted_indices=bool(getattr(matrix, "has_sorted_indices", False)),
            )
            if fast is not None:
                return fast
        sub = matrix[rows_arr]
        if sub.shape[1] != n_cols or not np.array_equal(cols_arr, np.arange(sub.shape[1])):
            sub = sub[:, cols_arr]
        return np.asarray(sub.toarray(), dtype=np.uint8)
    return np.asarray(matrix[np.ix_(rows_arr, cols_arr)], dtype=np.uint8)


def _compute_evo_run(
    *,
    tree_id: str,
    method: str,
    is_rooted: bool,
    parent: np.ndarray,
    length: np.ndarray,
    leaf_nodes: np.ndarray,
    leaf_aa_matrix: np.ndarray,
    n_aligned_leaves: int,
    col_indices: list[int],
    col_labels: list[str],
    ignore_gaps: bool,
    min_transitions: int,
    min_separation: int,
    max_pairs: int,
    progress_cb=None,
) -> _TreeEvoRun:
    started = time.perf_counter()
    raise_if_cancelled()

    def _scaled_cb(stage, pct, msg):
        if callable(progress_cb):
            progress_cb(stage, int(5 + float(pct) * 0.75), msg)

    if method == "parsimony":
        asr = Phylo_Evolution.run_parsimony_asr(
            parent,
            leaf_nodes,
            leaf_aa_matrix,
            ignore_gaps=ignore_gaps,
            progress_cb=_scaled_cb,
        )
    else:
        model_key = method[len("ml_"):]
        asr = Phylo_Evolution.run_ml_asr(
            parent,
            length,
            leaf_nodes,
            leaf_aa_matrix,
            model=model_key,
            progress_cb=_scaled_cb,
        )
    raise_if_cancelled()

    states = asr["states"]
    support = asr["support"]
    ambiguous = asr["ambiguous"]

    if callable(progress_cb):
        progress_cb("branches", 84, Message("Summarizing branch substitutions..."))
    branch_summary = Phylo_Evolution.summarize_branches(
        parent,
        length,
        states,
        support,
        ambiguous,
        leaf_nodes,
        col_indices,
        col_labels,
        is_rooted=is_rooted,
    )
    raise_if_cancelled()

    enriched_top_branches = []
    for tb in branch_summary["top_branches"]:
        raise_if_cancelled()
        b_info = Phylo_Evolution.inspect_branch_mutations(
            tb["node"],
            parent,
            length,
            states,
            support,
            ambiguous,
            leaf_nodes,
            col_indices,
            col_labels,
            is_rooted=is_rooted,
        )
        enriched_top_branches.append({
            **tb,
            "sub_count": int(tb["count"]),
            "defining_count": int(b_info["clade_defining_count"]),
        })

    if callable(progress_cb):
        progress_cb("coevolution", 92, Message("Detecting co-evolving alignment sites..."))
    coev = Phylo_Evolution.compute_coevolution(
        parent,
        states,
        col_indices,
        col_labels,
        is_rooted=is_rooted,
        min_transitions=min_transitions,
        min_separation=min_separation,
        max_pairs=max_pairs,
    )
    raise_if_cancelled()

    coev_same = [
        {
            **row,
            "shared_branches": int(row["observed"]),
            "i_only_count": len(row["i_only_nodes"]),
            "j_only_count": len(row["j_only_nodes"]),
        }
        for row in coev["coev_same_branch"]
    ]
    coev_ordered = [
        {
            **row,
            "ordered_stems": int(row["observed"]),
        }
        for row in coev["coev_ordered"]
    ]

    branch_counts = branch_summary["branch_counts"]
    elapsed_sec = round(time.perf_counter() - started, 3)
    run_id = uuid.uuid4().hex[:16]
    method_label = EVO_METHOD_LABELS.get(method, method)
    summary_payload = {
        "run_id": run_id,
        "tree_id": tree_id,
        "method": method,
        "method_label": method_label,
        "is_rooted": bool(is_rooted),
        "elapsed_sec": elapsed_sec,
        "n_aligned_leaves": int(n_aligned_leaves),
        "n_sites": len(col_indices),
        "total_substitutions": int(branch_summary["total_substitutions"]),
        "branch_counts_b64": _packed(branch_counts, "<u2"),
        "max_branch_count": int(branch_counts.max()) if branch_counts.size else 0,
        "top_branches": enriched_top_branches,
        "coev_same_branch": coev_same,
        "coev_ordered": coev_ordered,
        "ordered_requires_root": not bool(is_rooted),
    }

    if callable(progress_cb):
        progress_cb("done", 100, Message("Evolutionary analysis complete."))

    return _TreeEvoRun(
        run_id=run_id,
        tree_id=tree_id,
        method=method,
        method_label=method_label,
        is_rooted=bool(is_rooted),
        elapsed_sec=elapsed_sec,
        n_aligned_leaves=int(n_aligned_leaves),
        parent=parent,
        length=length,
        leaf_nodes=leaf_nodes,
        col_indices=list(col_indices),
        col_labels=list(col_labels),
        col_to_site={int(c): idx for idx, c in enumerate(col_indices)},
        states=states,
        support=support,
        ambiguous=ambiguous,
        summary_payload=summary_payload,
    )


def handle_tree_evo_run(viewer, request):
    """POST /api/tree/evo/run: run Fitch parsimony (sync fast path) or background ML/large evolutionary analysis."""
    _entry, upload, user_root, _saved_to_disk, tree_id = _require_active_uploaded(viewer)
    params = _parse_json_body(request)

    method = str(params.get("method") or "parsimony").strip().lower()
    if method not in EVO_METHOD_LABELS:
        raise ValueError(Message("Unsupported reconstruction method '{method}'.", method=method))

    min_occupancy = _parse_float_param(params, "min_occupancy", 0.5)
    if 1.0 < min_occupancy <= 100.0:
        min_occupancy /= 100.0
    if not (0.0 <= min_occupancy <= 1.0):
        raise ValueError(Message("Minimum occupancy must be between 0.0 and 1.0 (or 0 to 100%)."))

    raw_ignore = params.get("ignore_gaps", True)
    ignore_gaps = bool(raw_ignore) if raw_ignore is not None else True
    min_transitions = _parse_int_param(params, "min_transitions", 2, min_value=1, max_value=10000)
    max_pairs = _parse_int_param(params, "max_pairs", 200, min_value=1, max_value=2000)
    min_separation = _parse_int_param(params, "min_separation", 1, min_value=1, max_value=100000)

    is_rooted = bool(user_root is not None or upload.rooted is True)
    parent_copy = np.array(upload.parent, dtype="<i4", copy=True)
    length_copy = np.array(upload.length, dtype="<f4", copy=True)
    leaf_nodes = _leaf_nodes_of_parent(parent_copy)
    labels_copy = list(upload.labels)

    def _snapshot_alignment():
        aln_info = _extract_alignment_info(viewer)
        if not aln_info["has_alignment"]:
            raise ValueError(Message("No alignment is currently loaded in the Viewer."))
        headers = [str(h) for h in (getattr(viewer, "full_headers", None) or ())]
        n_nodes = len(headers)
        viewer_node, _report = match_labels(labels_copy, headers)
        v2a = _viewer_to_aln_map(viewer, n_nodes)
        matrix = aln_info["matrix"]
        n_rows = int(matrix.shape[0])

        n_leaves = len(labels_copy)
        leaf_aln_rows = np.full(n_leaves, -1, dtype=np.int64)
        for k in range(n_leaves):
            vn = int(viewer_node[k])
            if 0 <= vn < n_nodes:
                row = int(v2a[vn])
                if 0 <= row < n_rows:
                    leaf_aln_rows[k] = row

        aligned_leaf_pos = np.flatnonzero(leaf_aln_rows >= 0)
        n_aligned = int(aligned_leaf_pos.size)
        if n_aligned < 3:
            raise ValueError(
                Message(
                    "At least 3 tree leaves must match sequences in the loaded alignment; found %n match(es).",
                    n=n_aligned,
                )
            )

        all_cols = aln_info["col_indices"]
        col_to_label = aln_info["col_to_label"]
        int_to_aa = aln_info["int_to_aa"]
        aligned_rows = leaf_aln_rows[aligned_leaf_pos]
        sub_raw = _extract_raw_submatrix(matrix, aligned_rows, all_cols)

        max_code = int(sub_raw.max()) if sub_raw.size else 0
        max_lut_key = max((int(k) for k in int_to_aa.keys()), default=0)
        code_limit = max(256, max_code + 1, max_lut_key + 1)
        std_table = Alignment_Profiles.standard_residue_table(int_to_aa, code_limit)
        encoded_aligned = std_table[sub_raw]

        occ = np.mean(encoded_aligned >= 0, axis=0) if encoded_aligned.size else np.zeros(0, dtype=np.float64)
        kept_pos = np.flatnonzero(occ >= (min_occupancy - 1e-9))
        if kept_pos.size < 1:
            raise ValueError(
                Message("No alignment columns passed the minimum occupancy filter. Lower Min Occupancy and try again.")
            )

        kept_col_indices = [int(all_cols[p]) for p in kept_pos.tolist()]
        kept_col_labels = [col_to_label.get(c, str(c + 1)) for c in kept_col_indices]
        leaf_aa = np.full((n_leaves, len(kept_col_indices)), -2, dtype=np.int8)
        leaf_aa[aligned_leaf_pos, :] = encoded_aligned[:, kept_pos]

        return {
            "leaf_aa": leaf_aa,
            "n_aligned_leaves": n_aligned,
            "col_indices": kept_col_indices,
            "col_labels": kept_col_labels,
        }

    snap = _read_on_viewer_thread(viewer, _snapshot_alignment)
    session = _get_evo_session(viewer)
    n_leaves = len(labels_copy)
    l_kept = len(snap["col_indices"])
    start_epoch = session.tree_epoch(tree_id)

    # Fast synchronous path for Fitch parsimony on small/medium matrices.
    if method == "parsimony" and (n_leaves * l_kept <= EVO_FAST_PATH_CELLS):
        if session.has_active_job():
            return 409, {
                "error": display_text(
                    Message("An evolutionary analysis job is already running. Cancel it before starting a new run.")
                )
            }
        run_entry = _compute_evo_run(
            tree_id=tree_id,
            method=method,
            is_rooted=is_rooted,
            parent=parent_copy,
            length=length_copy,
            leaf_nodes=leaf_nodes,
            leaf_aa_matrix=snap["leaf_aa"],
            n_aligned_leaves=snap["n_aligned_leaves"],
            col_indices=snap["col_indices"],
            col_labels=snap["col_labels"],
            ignore_gaps=ignore_gaps,
            min_transitions=min_transitions,
            min_separation=min_separation,
            max_pairs=max_pairs,
        )
        session.put_run(run_entry, expected_epoch=start_epoch)
        return 200, {
            "status": "done",
            "run_id": run_entry.run_id,
            "summary": run_entry.summary_payload,
        }

    if not session.try_begin_job(tree_id=tree_id, method=method):
        return 409, {
            "error": display_text(
                Message("An evolutionary analysis job is already running. Cancel it before starting a new run.")
            )
        }

    result_holder: dict = {}
    job_ref: dict = {"id": None}
    ready_event = threading.Event()
    finish_lock = threading.Lock()
    finished = {"done": False}

    def _emit_progress(stage: str, pct: int, message):
        msg_str = display_text(message)
        should_emit, snap_job = session.update_progress(stage, pct, msg_str)
        if should_emit and snap_job is not None:
            _broadcast_event(
                viewer,
                {
                    "type": "tree_evo_progress",
                    "job_id": snap_job["job_id"] if snap_job["job_id"] is not None else job_ref["id"],
                    "stage": stage,
                    "pct": snap_job["pct"],
                    "progress": snap_job["pct"],
                    "message": msg_str,
                },
            )

    def _worker(_payload, job=None):
        ready_event.wait(timeout=5.0)
        raise_if_cancelled()

        def _cb(stage, pct, msg):
            text = display_text(msg)
            if job is not None and hasattr(job, "progress"):
                job.progress(text)
            _emit_progress(stage, int(pct), text)

        run_entry = _compute_evo_run(
            tree_id=tree_id,
            method=method,
            is_rooted=is_rooted,
            parent=parent_copy,
            length=length_copy,
            leaf_nodes=leaf_nodes,
            leaf_aa_matrix=snap["leaf_aa"],
            n_aligned_leaves=snap["n_aligned_leaves"],
            col_indices=snap["col_indices"],
            col_labels=snap["col_labels"],
            ignore_gaps=ignore_gaps,
            min_transitions=min_transitions,
            min_separation=min_separation,
            max_pairs=max_pairs,
            progress_cb=_cb,
        )
        if not session.put_run(run_entry, expected_epoch=start_epoch):
            raise JobCancelled()
        result_holder["entry"] = run_entry
        return {
            "run_id": run_entry.run_id,
            "message": Message(
                "Evolutionary analysis ({method}) completed on {sites} sites.",
                method=run_entry.method_label,
                sites=len(run_entry.col_indices),
            ),
        }

    def _on_finished(_job, outcome, error=None):
        with finish_lock:
            if finished["done"]:
                return
            finished["done"] = True
        active_snap = session.active_job_snapshot()
        job_id_val = (
            getattr(_job, "job_id", None)
            if getattr(_job, "job_id", None) is not None
            else (
                active_snap["job_id"]
                if active_snap is not None and active_snap["job_id"] is not None
                else job_ref["id"]
            )
        )
        session.clear_active_job()
        if outcome == "succeeded":
            run_entry = result_holder.get("entry")
            if run_entry is None:
                _broadcast_event(viewer, {"type": "tree_evo_cancelled", "job_id": job_id_val})
                return
            _broadcast_event(
                viewer,
                {
                    "type": "tree_evo_done",
                    "job_id": job_id_val,
                    "run_id": run_entry.run_id,
                },
            )
        elif outcome == "cancelled":
            _broadcast_event(
                viewer,
                {
                    "type": "tree_evo_cancelled",
                    "job_id": job_id_val,
                },
            )
        else:
            err_text = (
                display_text(error)
                if error is not None
                else display_text(Message("Evolutionary analysis failed."))
            )
            _broadcast_event(
                viewer,
                {
                    "type": "tree_evo_error",
                    "job_id": job_id_val,
                    "error": err_text,
                    "message": err_text,
                },
            )

    scheduler = getattr(viewer, "background_job_scheduler", None)
    if scheduler is not None and hasattr(scheduler, "enqueue"):
        if hasattr(scheduler, "register_lane"):
            scheduler.register_lane(EVO_LANE, Message("Phylogenetic Evolution"))
        try:
            job_id = scheduler.enqueue(
                command_name="tree_evo",
                description=Message(
                    "Phylogenetic evolution ({method}, {sites} sites)",
                    method=EVO_METHOD_LABELS.get(method, method),
                    sites=l_kept,
                ),
                payload={"tree_id": tree_id, "method": method, "n_sites": l_kept},
                worker=_worker,
                output_path=None,
                lane=EVO_LANE,
                lane_title=Message("Phylogenetic Evolution"),
                on_finished=_on_finished,
            )
            job_ref["id"] = job_id
            session.bind_job(job_id, scheduler_job_id=job_id)
            _emit_progress("queued", 0, Message("Queued evolutionary analysis..."))
            ready_event.set()
            return 202, {"status": "queued", "job_id": job_id}
        except Exception as error:
            ready_event.set()
            session.clear_active_job()
            raise ValueError(Message("Could not queue evolutionary analysis: {error}", error=str(error))) from error

    handle = JobHandle()
    job_id = session.next_fallback_job_id()
    job_ref["id"] = job_id
    session.bind_job(job_id, fallback_handle=handle)
    _emit_progress("queued", 0, Message("Queued evolutionary analysis..."))
    ready_event.set()

    def _run_direct():
        try:
            with bound_to(handle):
                _worker({}, job=handle)
            _on_finished(None, "succeeded", None)
        except JobCancelled:
            _on_finished(None, "cancelled", None)
        except Exception as error:
            _on_finished(None, "failed", error)

    thread = threading.Thread(target=_run_direct, name="SSN-TreeEvo-Worker", daemon=True)
    thread.start()
    return 202, {"status": "queued", "job_id": job_id}


def handle_tree_evo_cancel(viewer, _request=None):
    """POST /api/tree/evo/cancel: cancel any queued or running phylogenetic evolution job."""
    _require_active_uploaded(viewer)
    session = _get_evo_session(viewer)
    running, scheduler_job_id, fallback_handle = session.cancellation_target()
    if not running:
        return 200, {"status": "ok", "cancelled": False}
    cancelled = _cancel_target(viewer, scheduler_job_id, fallback_handle)
    return 200, {"status": "ok", "cancelled": bool(cancelled)}


def _get_evo_run_or_404(viewer, tree_id: str, run_id: str | None):
    entry = _get_evo_session(viewer).get_run(tree_id, run_id)
    if entry is None:
        return None, (404, {"error": display_text(Message("No evolutionary analysis run found for this tree."))})
    return entry, None


def handle_tree_evo_summary(viewer, request):
    """GET /api/tree/evo/summary[?run_id=...]: return branch substitution and co-evolution summary."""
    _entry, _upload, _user_root, _saved, tree_id = _require_active_uploaded(viewer)
    qs = parse_qs(getattr(request, "query", "") or "")
    run_id = _query_str(qs, "run_id", None)
    run_entry, err = _get_evo_run_or_404(viewer, tree_id, run_id)
    if err is not None:
        return err
    return 200, run_entry.summary_payload


def handle_tree_evo_branch(viewer, request):
    """GET /api/tree/evo/branch?run_id=...&node=...: inspect substitutions on branch ``parent[node] -> node``."""
    _entry, _upload, _user_root, _saved, tree_id = _require_active_uploaded(viewer)
    qs = parse_qs(getattr(request, "query", "") or "")
    run_id = _query_str(qs, "run_id", None)
    run_entry, err = _get_evo_run_or_404(viewer, tree_id, run_id)
    if err is not None:
        return err
    n_nodes = int(len(run_entry.parent))
    node = _query_int(qs, "node", required=True, min_value=0, max_value=n_nodes - 2)
    res = Phylo_Evolution.inspect_branch_mutations(
        node,
        run_entry.parent,
        run_entry.length,
        run_entry.states,
        run_entry.support,
        run_entry.ambiguous,
        run_entry.leaf_nodes,
        run_entry.col_indices,
        run_entry.col_labels,
        is_rooted=run_entry.is_rooted,
    )
    mutations = [
        {
            **m,
            "col": int(m["col_idx"]),
            "label": str(m["col_label"]),
        }
        for m in res["mutations"]
    ]
    return 200, {
        "run_id": run_entry.run_id,
        "node": res["node"],
        "parent": res["parent"],
        "leaf_count": res["leaf_count"],
        "sister_leaf_count": res["sister_leaf_count"],
        "branch_length": res["length"],
        "is_rooted": res["is_rooted"],
        "mutations": mutations,
    }


def handle_tree_evo_site(viewer, request):
    """GET /api/tree/evo/site?run_id=...&col=...: return reconstructed states and transitions for one MSA column."""
    _entry, _upload, _user_root, _saved, tree_id = _require_active_uploaded(viewer)
    qs = parse_qs(getattr(request, "query", "") or "")
    run_id = _query_str(qs, "run_id", None)
    run_entry, err = _get_evo_run_or_404(viewer, tree_id, run_id)
    if err is not None:
        return err
    col = _query_int(qs, "col", required=True, min_value=0)
    site_idx = run_entry.col_to_site.get(col)
    if site_idx is None:
        raise ValueError(Message("Column {col} was not included in this evolutionary analysis run.", col=col))

    res = Phylo_Evolution.compute_site_history(
        site_idx,
        run_entry.parent,
        run_entry.states,
        run_entry.support,
        run_entry.ambiguous,
        run_entry.leaf_nodes,
        run_entry.col_indices,
        run_entry.col_labels,
        is_rooted=run_entry.is_rooted,
    )
    node_states_str = "".join(
        STANDARD_AAS[int(st)] if int(st) >= 0 else "-" for st in res["node_states"].tolist()
    )
    legend = [
        {
            "state": item["aa"],
            "label": item["aa"],
            "color": item["color"],
            "leaf_count": int(item["count"]),
            "pct": float(item["pct"]),
        }
        for item in res["state_distribution"]
    ]
    conv_nodes = {
        int(node)
        for group in res["convergent_transitions"]
        for node in group.get("nodes", ())
    }
    transitions = [
        {
            **tr,
            "convergent": int(tr["node"]) in conv_nodes,
        }
        for tr in res["transitions"]
    ]
    return 200, {
        "run_id": run_entry.run_id,
        "col": int(col),
        "label": res["col_label"],
        "is_rooted": res["is_rooted"],
        "node_states": node_states_str,
        "state_palette": dict(RESIDUE_COLORS),
        "legend": legend,
        "transitions": transitions,
        "convergent_transitions": res["convergent_transitions"],
        "root_state": res["root_state"],
        "root_support": res["root_support"],
    }


def handle_tree_evo_pair(viewer, request):
    """GET /api/tree/evo/pair?run_id=...&col_i=...&col_j=...: joint pair-state tree history & co-transitions."""
    _entry, _upload, _user_root, _saved, tree_id = _require_active_uploaded(viewer)
    qs = parse_qs(getattr(request, "query", "") or "")
    run_id = _query_str(qs, "run_id", None)
    run_entry, err = _get_evo_run_or_404(viewer, tree_id, run_id)
    if err is not None:
        return err
    col_i = _query_int(qs, "col_i", required=True, min_value=0)
    col_j = _query_int(qs, "col_j", required=True, min_value=0)
    if col_i == col_j:
        raise ValueError(Message("Pair inspection requires two distinct alignment columns."))
    site_i = run_entry.col_to_site.get(col_i)
    site_j = run_entry.col_to_site.get(col_j)
    if site_i is None or site_j is None:
        raise ValueError(Message("Requested columns were not included in this evolutionary analysis run."))

    res = Phylo_Evolution.compute_pair_history(
        site_i,
        site_j,
        run_entry.parent,
        run_entry.states,
        run_entry.support,
        run_entry.ambiguous,
        run_entry.leaf_nodes,
        run_entry.col_indices,
        run_entry.col_labels,
        is_rooted=run_entry.is_rooted,
    )

    max_named = len(PAIR_STATE_PALETTE)
    pair_dist = res["pair_distribution"]
    total_aligned = sum(int(item["count"]) for item in pair_dist)
    legend = []
    pair_to_idx: dict[str, int] = {}
    for idx, item in enumerate(pair_dist[:max_named]):
        pk = str(item["pair"])
        pair_to_idx[pk] = idx
        legend.append({
            "idx": idx,
            "state": pk,
            "label": pk,
            "color": item["color"],
            "leaf_count": int(item["count"]),
            "pct": float(item["pct"]),
        })
    other_idx = None
    if len(pair_dist) > max_named:
        other_count = sum(int(item["count"]) for item in pair_dist[max_named:])
        other_idx = len(legend)
        legend.append({
            "idx": other_idx,
            "state": "Other",
            "label": "Other",
            "color": Phylo_Evolution.NOISE_HEX,
            "leaf_count": other_count,
            "pct": round(100.0 * other_count / float(total_aligned), 2) if total_aligned > 0 else 0.0,
        })

    n_nodes = int(len(run_entry.parent))
    node_state_idx = np.full(n_nodes, -1, dtype=np.int8)
    for u, pk in enumerate(res["node_pair_labels"]):
        if pk is None:
            continue
        mapped = pair_to_idx.get(pk)
        if mapped is not None:
            node_state_idx[u] = mapped
        elif other_idx is not None:
            node_state_idx[u] = other_idx

    transitions = [
        {
            **ev,
            "kind": "both",
            "notation": ev["swap"],
        }
        for ev in res["shared_events"]
    ]
    si = run_entry.states[:, site_i]
    sj = run_entry.states[:, site_j]
    leaf_counts = _subtree_leaf_counts_arr(run_entry.parent, run_entry.leaf_nodes)
    arrow = " → " if run_entry.is_rooted else " ↔ "
    for kind_name, nodes_list in (("i_only", res["i_only_nodes"]), ("j_only", res["j_only_nodes"])):
        for b in nodes_list:
            p = int(run_entry.parent[b])
            fp = f"{STANDARD_AAS[int(si[p])] if int(si[p]) >= 0 else '-'}-{STANDARD_AAS[int(sj[p])] if int(sj[p]) >= 0 else '-'}"
            tp = f"{STANDARD_AAS[int(si[b])] if int(si[b]) >= 0 else '-'}-{STANDARD_AAS[int(sj[b])] if int(sj[b]) >= 0 else '-'}"
            transitions.append({
                "node": int(b),
                "parent": p,
                "kind": kind_name,
                "from_pair": fp,
                "to_pair": tp,
                "swap": f"{fp}{arrow}{tp}",
                "notation": f"{fp}{arrow}{tp}",
                "leaf_count": int(leaf_counts[b]),
            })

    return 200, {
        "run_id": run_entry.run_id,
        "col_i": int(col_i),
        "col_j": int(col_j),
        "label_i": res["label_i"],
        "label_j": res["label_j"],
        "is_rooted": res["is_rooted"],
        "both_nodes": res["both_nodes"],
        "i_only_nodes": res["i_only_nodes"],
        "j_only_nodes": res["j_only_nodes"],
        "node_state_idx_b64": _packed(node_state_idx, "i1"),
        "legend": legend,
        "transitions": transitions,
        "i_then_j_stems": res["i_then_j_stems"],
        "i_then_j_follows": res["i_then_j_follows"],
        "j_then_i_stems": res["j_then_i_stems"],
        "j_then_i_follows": res["j_then_i_follows"],
    }


def handle_tree_evo_trait(viewer, request):
    """GET /api/tree/evo/trait?trait_id=...[&run_id=...]: reconstruct discrete trait transitions & associated MSA sites."""
    _entry, upload, user_root, _saved, tree_id = _require_active_uploaded(viewer)
    qs = parse_qs(getattr(request, "query", "") or "")
    trait_id = _query_str(qs, "trait_id", None)
    if not trait_id:
        raise ValueError(Message("Missing required query parameter '{name}'.", name="trait_id"))
    run_id = _query_str(qs, "run_id", None)

    is_rooted = bool(user_root is not None or upload.rooted is True)
    parent_copy = np.array(upload.parent, dtype="<i4", copy=True)
    leaf_nodes = _leaf_nodes_of_parent(parent_copy)
    labels_copy = list(upload.labels)

    def _read_trait():
        headers = [str(h) for h in (getattr(viewer, "full_headers", None) or ())]
        n_nodes = len(headers)
        viewer_node, _report = match_labels(labels_copy, headers)
        return _extract_trait_for_nodes(
            trait_id,
            viewer_node,
            getattr(viewer, "cluster_labels", None),
            getattr(viewer, "metadata", None),
            n_nodes,
        )

    trait_label, leaf_trait_values = _read_on_viewer_thread(viewer, _read_trait)

    run_entry = _get_evo_session(viewer).get_run(tree_id, run_id)
    if run_entry is not None and len(run_entry.parent) != len(parent_copy):
        run_entry = None

    asr_kwargs = {}
    if run_entry is not None:
        asr_kwargs = {
            "states": run_entry.states,
            "col_indices": run_entry.col_indices,
            "col_labels": run_entry.col_labels,
        }

    res = Phylo_Evolution.compute_trait_evolution(
        parent_copy,
        leaf_nodes,
        leaf_trait_values,
        is_rooted=is_rooted,
        max_categories=32,
        **asr_kwargs,
    )
    if run_entry is not None and res["switch_count"] == 1 and not res["associated_sites"]:
        res = Phylo_Evolution.compute_trait_evolution(
            parent_copy,
            leaf_nodes,
            leaf_trait_values,
            is_rooted=is_rooted,
            max_categories=32,
            min_co_transitions=1,
            **asr_kwargs,
        )

    node_state_idx = np.asarray(res["trait_states"], dtype=np.int8)
    total_assigned = sum(int(v) for v in res["category_counts"].values())
    legend = [
        {
            "idx": idx,
            "state": cat,
            "label": cat,
            "color": res["category_colors"][cat],
            "leaf_count": int(res["category_counts"].get(cat, 0)),
            "pct": round(100.0 * int(res["category_counts"].get(cat, 0)) / float(total_assigned), 2)
            if total_assigned > 0
            else 0.0,
        }
        for idx, cat in enumerate(res["categories"])
    ]
    transitions = [
        {
            **sw,
            "from_label": sw["from_trait"],
            "to_label": sw["to_trait"],
        }
        for sw in res["switches"]
    ]
    associated_sites = [
        {
            **item,
            "col": int(item["col_idx"]),
            "label": str(item["col_label"]),
            "shared_branches": int(item["observed"]),
            "top_mutation": str(item["main_mutation"]),
        }
        for item in res["associated_sites"]
    ]

    return 200, {
        "trait_id": trait_id,
        "trait_label": trait_label,
        "is_rooted": bool(res["is_rooted"]),
        "node_state_idx_b64": _packed(node_state_idx, "i1"),
        "legend": legend,
        "transitions": transitions,
        "associated_sites": associated_sites,
        "trait_steps": int(res["trait_steps"]),
        "switch_count": int(res["switch_count"]),
    }


def handle_tree_evo_export_csv(viewer, request):
    """GET /api/tree/evo/export/csv?run_id=...&kind=same_branch|ordered|branch[&node=...]: export UTF-8 CSV."""
    _entry, _upload, _user_root, _saved, tree_id = _require_active_uploaded(viewer)
    qs = parse_qs(getattr(request, "query", "") or "")
    run_id = _query_str(qs, "run_id", None)
    kind = str(_query_str(qs, "kind", "") or "").strip().lower()
    run_entry, err = _get_evo_run_or_404(viewer, tree_id, run_id)
    if err is not None:
        return err

    if kind in ("same_branch", "coev_same_branch"):
        csv_text = Phylo_Evolution.format_evo_csv("coev_same_branch", run_entry.summary_payload)
        safe_kind = "same_branch"
    elif kind in ("ordered", "coev_ordered"):
        csv_text = Phylo_Evolution.format_evo_csv("coev_ordered", run_entry.summary_payload)
        safe_kind = "ordered"
    elif kind in ("branch", "branch_mutations"):
        n_nodes = int(len(run_entry.parent))
        node = _query_int(qs, "node", required=True, min_value=0, max_value=n_nodes - 2)
        branch_res = Phylo_Evolution.inspect_branch_mutations(
            node,
            run_entry.parent,
            run_entry.length,
            run_entry.states,
            run_entry.support,
            run_entry.ambiguous,
            run_entry.leaf_nodes,
            run_entry.col_indices,
            run_entry.col_labels,
            is_rooted=run_entry.is_rooted,
        )
        csv_text = Phylo_Evolution.format_evo_csv("branch_mutations", branch_res)
        safe_kind = "branch"
    elif kind == "branches":
        csv_text = Phylo_Evolution.format_evo_csv("branches", run_entry.summary_payload)
        safe_kind = "branches"
    else:
        raise ValueError(Message("Unknown evolutionary CSV export type '{kind}'.", kind=kind))

    return (
        200,
        csv_text.encode("utf-8"),
        {
            "Content-Type": "text/csv; charset=utf-8",
            "Content-Disposition": f'attachment; filename="tree_evo_{safe_kind}.csv"',
        },
    )


def _emit_evo_feedback(viewer, ok: bool, message, *, colored_count: int | None = None) -> dict:
    text = display_text(message)
    payload = {
        "type": "tree_evo_feedback",
        "ok": bool(ok),
        "message": text,
    }
    if colored_count is not None:
        payload["colored_count"] = int(colored_count)
    _broadcast_event(viewer, payload)
    out = {"ok": bool(ok), "message": text}
    if colored_count is not None:
        out["colored_count"] = int(colored_count)
    return out


def _apply_evo_colors_to_viewer(viewer, n_nodes: int, nodes: np.ndarray, colors: np.ndarray, title, categories, slots):
    save_state = getattr(viewer, "_save_state", None)
    if callable(save_state):
        save_state()
    viewer.current_colors[nodes] = colors
    clear_default = getattr(viewer, "clear_default_color_nodes", None)
    if callable(clear_default):
        clear_default(nodes)
    declare_categories(viewer, title, categories, slots, nodes=nodes)
    colored_mask = np.zeros(n_nodes, dtype=bool)
    colored_mask[nodes] = True
    promote = getattr(viewer, "promote_nodes", None)
    if callable(promote):
        promote(colored_mask)
    update_nodes = getattr(viewer, "update_nodes", None)
    if callable(update_nodes):
        update_nodes()


def handle_tree_evo_color(viewer, data):
    """GUI-thread action ``tree_evo_color``: sync site, residue-pair, or discrete-trait colors onto the SSN."""
    if not isinstance(data, dict):
        return _emit_evo_feedback(viewer, False, Message("Invalid color synchronization request."))
    mode = str(data.get("mode") or "").strip().lower()
    if mode not in ("site", "pair", "trait"):
        return _emit_evo_feedback(viewer, False, Message("Unsupported color mode."))

    headers = list(getattr(viewer, "full_headers", None) or ())
    n_nodes = len(headers)
    current_colors = getattr(viewer, "current_colors", None)
    if n_nodes < 1 or current_colors is None or len(current_colors) != n_nodes:
        return _emit_evo_feedback(viewer, False, Message("No network is loaded to color."))

    vis_raw = getattr(viewer, "visible_mask", None)
    if vis_raw is not None and len(vis_raw) == n_nodes:
        visible_mask = np.asarray(vis_raw, dtype=bool)
    else:
        visible_mask = np.ones(n_nodes, dtype=bool)

    raw_top_n = data.get("top_n", 10)
    if isinstance(raw_top_n, bool):
        top_n = 10
    else:
        try:
            top_n = max(1, min(len(PAIR_STATE_PALETTE), int(raw_top_n)))
        except (TypeError, ValueError):
            top_n = 10

    if mode == "site":
        col = data.get("col")
        if not _is_node_number(col):
            return _emit_evo_feedback(viewer, False, Message("Invalid alignment column index."))
        col_idx = int(col)
        aln_info = _extract_alignment_info(viewer)
        if not aln_info["has_alignment"]:
            return _emit_evo_feedback(viewer, False, Message("No alignment is currently loaded in the Viewer."))
        matrix = aln_info["matrix"]
        if not (0 <= col_idx < int(matrix.shape[1])):
            return _emit_evo_feedback(viewer, False, Message("Requested column index is out of alignment bounds."))
        v2a = _viewer_to_aln_map(viewer, n_nodes)
        nodes = np.flatnonzero(visible_mask & (v2a >= 0) & (v2a < int(matrix.shape[0]))).astype(np.int64)
        if nodes.size == 0:
            return _emit_evo_feedback(viewer, False, Message("No visible aligned nodes are available to color."))

        aln_rows = v2a[nodes]
        raw_col = _extract_raw_submatrix(matrix, aln_rows, [col_idx]).ravel()
        int_to_aa = aln_info["int_to_aa"]
        unique_codes = np.unique(raw_col)
        code_to_letter = {
            int(code): (str(int_to_aa.get(int(code), "X")).upper() if int(code) != 0 else None)
            for code in unique_codes.tolist()
        }
        colors = np.empty((nodes.size, 4), dtype=np.float64)
        counts: dict[str | None, int] = {}
        for code, letter in code_to_letter.items():
            hit = raw_col == code
            colors[hit] = _EVO_RESIDUE_RGBA.get(letter, _EVO_NOISE_RGBA)
            counts[letter] = counts.get(letter, 0) + int(np.count_nonzero(hit))

        residues = sorted(
            ((cnt, letter) for letter, cnt in counts.items() if letter in _EVO_RESIDUE_RGBA),
            key=lambda item: (-item[0], item[1]),
        )
        n_gap = counts.get(None, 0)
        n_other = sum(
            cnt for letter, cnt in counts.items() if letter is not None and letter not in _EVO_RESIDUE_RGBA
        )
        categories = [(letter, _EVO_RESIDUE_RGBA[letter]) for _, letter in residues]
        slot_of: dict[str | None, int] = {letter: slot for slot, (_, letter) in enumerate(residues)}
        if n_gap:
            slot_of[None] = len(categories)
            categories.append((Message("Gap"), _EVO_NOISE_RGBA))
        other_slot = None
        if n_other:
            other_slot = len(categories)
            categories.append((Message("Other"), _EVO_NOISE_RGBA))

        slots = np.empty(nodes.size, dtype=np.int32)
        for code, letter in code_to_letter.items():
            slots[raw_col == code] = slot_of[letter] if letter in slot_of else other_slot

        label = aln_info["col_to_label"].get(col_idx, str(col_idx + 1))
        _apply_evo_colors_to_viewer(
            viewer,
            n_nodes,
            nodes,
            colors,
            Message("Residue at {position}", position=label),
            categories,
            slots,
        )
        return _emit_evo_feedback(
            viewer,
            True,
            Message("Colored %n node(s) by residue at position {position}.", n=int(nodes.size), position=label),
            colored_count=int(nodes.size),
        )

    if mode == "pair":
        col_i = data.get("col_i")
        col_j = data.get("col_j")
        if not _is_node_number(col_i) or not _is_node_number(col_j):
            return _emit_evo_feedback(viewer, False, Message("Invalid alignment column indices."))
        ci, cj = int(col_i), int(col_j)
        aln_info = _extract_alignment_info(viewer)
        if not aln_info["has_alignment"]:
            return _emit_evo_feedback(viewer, False, Message("No alignment is currently loaded in the Viewer."))
        matrix = aln_info["matrix"]
        n_raw_cols = int(matrix.shape[1])
        if not (0 <= ci < n_raw_cols and 0 <= cj < n_raw_cols):
            return _emit_evo_feedback(viewer, False, Message("Requested column index is out of alignment bounds."))
        v2a = _viewer_to_aln_map(viewer, n_nodes)
        nodes = np.flatnonzero(visible_mask & (v2a >= 0) & (v2a < int(matrix.shape[0]))).astype(np.int64)
        if nodes.size == 0:
            return _emit_evo_feedback(viewer, False, Message("No visible aligned nodes are available to color."))

        aln_rows = v2a[nodes]
        raw_pair = _extract_raw_submatrix(matrix, aln_rows, [ci, cj])
        int_to_aa = aln_info["int_to_aa"]
        max_code = int(raw_pair.max()) if raw_pair.size else 0
        max_lut_key = max((int(k) for k in int_to_aa.keys()), default=0)
        std_table = Alignment_Profiles.standard_residue_table(int_to_aa, max(256, max_code + 1, max_lut_key + 1))
        encoded = std_table[raw_pair]
        si = encoded[:, 0]
        sj = encoded[:, 1]
        is_non_gap = (si >= 0) & (sj >= 0)

        non_gap_codes = si[is_non_gap].astype(np.int64) * 20 + sj[is_non_gap].astype(np.int64)
        counts = np.bincount(non_gap_codes, minlength=400) if non_gap_codes.size else np.zeros(400, dtype=np.int64)
        nonzero = np.flatnonzero(counts)
        ranked_codes = sorted(
            nonzero.tolist(),
            key=lambda c: (-int(counts[c]), STANDARD_AAS[c // 20], STANDARD_AAS[c % 20]),
        )
        top_codes = ranked_codes[:top_n]
        has_other = len(ranked_codes) > top_n
        has_gap = bool(np.any(~is_non_gap))

        categories = []
        code_to_slot: dict[int, int] = {}
        for slot, pair_code in enumerate(top_codes):
            pair_lbl = f"{STANDARD_AAS[pair_code // 20]}-{STANDARD_AAS[pair_code % 20]}"
            categories.append((pair_lbl, _EVO_PAIR_PALETTE_RGBA[slot]))
            code_to_slot[pair_code] = slot

        other_slot = None
        if has_other:
            other_slot = len(categories)
            categories.append((Message("Other"), _EVO_NOISE_RGBA))
        gap_slot = None
        if has_gap:
            gap_slot = len(categories)
            categories.append((Message("Gap"), _EVO_NOISE_RGBA))

        colors = np.empty((nodes.size, 4), dtype=np.float64)
        slots = np.empty(nodes.size, dtype=np.int32)
        full_codes = np.where(is_non_gap, si.astype(np.int64) * 20 + sj.astype(np.int64), -1)
        if has_gap:
            gap_mask = ~is_non_gap
            colors[gap_mask] = _EVO_NOISE_RGBA
            slots[gap_mask] = gap_slot
        if has_other:
            colors[is_non_gap] = _EVO_NOISE_RGBA
            slots[is_non_gap] = other_slot
        for pair_code, slot in code_to_slot.items():
            hit = full_codes == pair_code
            colors[hit] = _EVO_PAIR_PALETTE_RGBA[slot]
            slots[hit] = slot

        label_i = aln_info["col_to_label"].get(ci, str(ci + 1))
        label_j = aln_info["col_to_label"].get(cj, str(cj + 1))
        _apply_evo_colors_to_viewer(
            viewer,
            n_nodes,
            nodes,
            colors,
            Message("Pair {pos_i}–{pos_j}", pos_i=label_i, pos_j=label_j),
            categories,
            slots,
        )
        return _emit_evo_feedback(
            viewer,
            True,
            Message(
                "Colored %n node(s) by residue pair {pos_i}–{pos_j}.",
                n=int(nodes.size),
                pos_i=label_i,
                pos_j=label_j,
            ),
            colored_count=int(nodes.size),
        )

    # mode == "trait"
    trait_id = str(data.get("trait_id") or "").strip()
    if not trait_id:
        return _emit_evo_feedback(viewer, False, Message("Missing trait identifier."))
    nodes = np.flatnonzero(visible_mask).astype(np.int64)
    if nodes.size == 0:
        return _emit_evo_feedback(viewer, False, Message("No visible nodes are available to color."))

    cluster_labels = getattr(viewer, "cluster_labels", None)
    metadata = getattr(viewer, "metadata", None)
    try:
        trait_label, vis_values = _extract_trait_for_nodes(trait_id, nodes, cluster_labels, metadata, n_nodes)
    except ValueError as error:
        return _emit_evo_feedback(viewer, False, error)

    # Match the tree legend's deterministic category ranking when an uploaded tree is active.
    vis_counts: dict[str, int] = {}
    for val in vis_values:
        if val is not None:
            vis_counts[val] = vis_counts.get(val, 0) + 1

    ranked_cats: list[str] = []
    _ent, active_upload, _ur, _saved, _tid = _active_uploaded_entry(viewer)
    if active_upload is not None:
        v_node, _rep = match_labels(active_upload.labels, headers)
        try:
            _lbl, tree_vals = _extract_trait_for_nodes(trait_id, v_node, cluster_labels, metadata, n_nodes)
        except ValueError:
            tree_vals = []
        tree_counts: dict[str, int] = {}
        for val in tree_vals:
            if val is not None:
                tree_counts[val] = tree_counts.get(val, 0) + 1
        ranked_cats.extend(name for name, _ in sorted(tree_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    seen_ranked = set(ranked_cats)
    extra_cats = [name for name, _ in sorted(vis_counts.items(), key=lambda kv: (-kv[1], kv[0])) if name not in seen_ranked]
    ranked_cats.extend(extra_cats)

    top_cats = ranked_cats[:top_n]
    has_other = any(val is not None and val not in set(top_cats) for val in vis_values)
    has_missing = any(val is None for val in vis_values)

    categories = []
    cat_to_slot: dict[str, int] = {}
    for slot, cat in enumerate(top_cats):
        categories.append((cat, _EVO_PAIR_PALETTE_RGBA[slot]))
        cat_to_slot[cat] = slot

    other_slot = None
    if has_other:
        other_slot = len(categories)
        categories.append((Message("Other"), _EVO_NOISE_RGBA))
    missing_slot = None
    if has_missing:
        missing_slot = len(categories)
        categories.append((Message("Unassigned"), _EVO_NOISE_RGBA))

    if not categories:
        return _emit_evo_feedback(viewer, False, Message("No trait values are available for visible nodes."))

    colors = np.empty((nodes.size, 4), dtype=np.float64)
    slots = np.empty(nodes.size, dtype=np.int32)
    for idx, val in enumerate(vis_values):
        if val is None:
            colors[idx] = _EVO_NOISE_RGBA
            slots[idx] = missing_slot
        elif val in cat_to_slot:
            slot = cat_to_slot[val]
            colors[idx] = _EVO_PAIR_PALETTE_RGBA[slot]
            slots[idx] = slot
        else:
            colors[idx] = _EVO_NOISE_RGBA
            slots[idx] = other_slot

    _apply_evo_colors_to_viewer(
        viewer,
        n_nodes,
        nodes,
        colors,
        Message("Trait: {name}", name=trait_label),
        categories,
        slots,
    )
    return _emit_evo_feedback(
        viewer,
        True,
        Message("Colored %n node(s) by trait {name}.", n=int(nodes.size), name=trait_label),
        colored_count=int(nodes.size),
    )


def register_snapshot_part(registry):
    """Declare Tree View's part of an inspection snapshot: ``include_tree`` asks for it, ``tree_source`` picks the tree."""
    from web_ui.tree import tree_snapshot

    registry.register_snapshot_part(
        "tree", "tree",
        overview=snapshot_overview,
        capture=capture_snapshot_part,
        queries={"query_clades": tree_snapshot.clade_rows, "query_tree_names": tree_snapshot.name_rows},
        summary_arguments={"include_tree": "switch", "tree_source": "option"},
        capability="tree_snapshots_v1",
        labels={CLADE_NAMESPACE: resolve_snapshot_clade},
    )


def register_backend(registry, viewer):
    """Register Tree View's web capabilities without adding a Console button."""
    _get_evo_session(viewer)
    registry.register_api_route("tree", DATA_ROUTE, lambda request: handle_tree_data(viewer, request))
    registry.register_api_route("tree", COLORS_ROUTE, lambda request: handle_tree_colors(viewer, request))
    registry.register_api_route("tree", MISMATCH_ROUTE, lambda request: handle_tree_mismatch(viewer, request))
    registry.register_api_route("tree", SELECTION_ROUTE, lambda request: handle_tree_selection(viewer, request))
    registry.register_action("tree", "tree_select", lambda data: handle_tree_select(viewer, data))
    registry.register_action("tree", "tree_focus", lambda data: handle_tree_focus(viewer, data))
    registry.register_action("tree", "tree_upload", lambda data: handle_tree_upload(viewer, data))
    registry.register_action("tree", "tree_evo_color", lambda data: handle_tree_evo_color(viewer, data))
    from web_ui import Web_Server

    registry.register_api_route(
        "tree", UPLOAD_ROUTE, lambda request: handle_tree_upload_request(viewer, request), ("POST",),
        max_body=Web_Server.MAX_ACTION_BYTES, content_types=("application/json",),
    )
    registry.register_api_route(
        "tree", MANAGE_ROUTE, lambda request: handle_tree_manage_request(viewer, request), ("POST",),
        max_body=64 * 1024, content_types=("application/json",),
    )
    registry.register_api_route(
        "tree", ROOT_ROUTE, lambda request: handle_tree_root(viewer, request), ("POST",),
        max_body=65536, content_types=("application/json",),
    )
    registry.register_api_route(
        "tree", EVO_STATE_ROUTE, lambda request: handle_tree_evo_state(viewer, request), ("GET",),
    )
    registry.register_api_route(
        "tree", EVO_RUN_ROUTE, lambda request: handle_tree_evo_run(viewer, request), ("POST",),
        max_body=65536, content_types=("application/json",),
    )
    registry.register_api_route(
        "tree", EVO_CANCEL_ROUTE, lambda request: handle_tree_evo_cancel(viewer, request), ("POST",),
        max_body=8192, content_types=("application/json",),
    )
    registry.register_api_route(
        "tree", EVO_SUMMARY_ROUTE, lambda request: handle_tree_evo_summary(viewer, request), ("GET",),
    )
    registry.register_api_route(
        "tree", EVO_BRANCH_ROUTE, lambda request: handle_tree_evo_branch(viewer, request), ("GET",),
    )
    registry.register_api_route(
        "tree", EVO_SITE_ROUTE, lambda request: handle_tree_evo_site(viewer, request), ("GET",),
    )
    registry.register_api_route(
        "tree", EVO_PAIR_ROUTE, lambda request: handle_tree_evo_pair(viewer, request), ("GET",),
    )
    registry.register_api_route(
        "tree", EVO_TRAIT_ROUTE, lambda request: handle_tree_evo_trait(viewer, request), ("GET",),
    )
    registry.register_api_route(
        "tree", EVO_EXPORT_CSV_ROUTE, lambda request: handle_tree_evo_export_csv(viewer, request), ("GET",),
    )
    register_snapshot_part(registry)
    registry.register_label_namespace("tree", CLADE_NAMESPACE, resolve_live_clade)
    follow_colors(viewer)


def activate(viewer):
    """Add the Tree View button to the Console and keep it for the session, as the pages' buttons are."""
    if hasattr(viewer, "add_console_button"):
        viewer.add_console_button(
            name="treeViewBtn",
            label=translate("Viewer", "Tree View"),
            callback=lambda: viewer.open_page("tree"),
            tooltip=translate("Viewer", "Open Tree View in browser: the guide tree, the network threshold tree or a tree file"),
            icon="list-tree",
        )
        if not hasattr(viewer, "sidebar_buttons_to_persist"):
            viewer.sidebar_buttons_to_persist = []
        if "tree" not in viewer.sidebar_buttons_to_persist:
            viewer.sidebar_buttons_to_persist.append("tree")


def register(viewer):
    """Compatibility wrapper: ensure backend registration, then activate its UI."""
    registry = ensure_registry(viewer)
    register_backend(registry, viewer)
    registry.registered_plugins.add("tree")
    return activate(viewer)
