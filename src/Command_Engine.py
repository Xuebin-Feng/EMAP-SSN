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

import numpy as np
import fnmatch
import re
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
import EMAPSSN_Config as cfg
from utilities.Localization import JoinedMessage, Message, display_text

# The endings of a FASTA file, in any case. `select save` writes sequences under
# them, and an @file@ selection reads the header lines of a file that has one.
FASTA_EXTENSIONS = (".fa", ".faa", ".fas", ".fasta")


class SelectionExpressionError(ValueError):
    """Raised when a Boolean selection expression is invalid."""


class SelectionContextError(SelectionExpressionError):
    """Raised when an expression references data absent from the current SSN."""


class SelectionClassificationKind(Enum):
    """Syntax-only classification for a possible selection-expression argument."""

    VALID_EXPRESSION = "valid_expression"
    NOT_EXPRESSION = "not_expression"
    MALFORMED_EXPRESSION = "malformed_expression"


@dataclass(frozen=True)
class SelectionClassification:
    kind: SelectionClassificationKind
    expression: object = None
    error: SelectionExpressionError = None


@dataclass(frozen=True)
class _SelectionAtom:
    kind: str
    value: object


@dataclass(frozen=True)
class _SelectionUnary:
    operand: object


@dataclass(frozen=True)
class _SelectionBinary:
    operator: str
    left: object
    right: object


@dataclass(frozen=True)
class ResolvedLabelTarget:
    """A context-validated #label# target shared by expressions and export."""

    kind: str
    name: str
    cluster_id: int = None


class _NotSelectionExpression(Exception):
    """Internal signal that a plain argument is not expression-shaped."""


# Property names as Metadata_Core accepts them: letters, digits, _, - and periods.
_METADATA_QUERY_PATTERN = re.compile(
    r'^([a-zA-Z0-9_.\-]+)\s*(>=|<=|!=|==|>|<|=)\s*(.*)$'
)
# Numeric metadata values. A range is LOW-HIGH; a negative bound must be in
# parentheses, as a negative alignment position must: {GRAVY=(-1)-0}. Any
# single value may be too: {GRAVY>=(-1)} reads as {GRAVY>=-1}.
_UNSIGNED_NUMBER = r'(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
_PARENTHESISED_NUMBER = rf'\(\s*([+-]?{_UNSIGNED_NUMBER})\s*\)'
_RANGE_BOUND = rf'(?:{_PARENTHESISED_NUMBER}|({_UNSIGNED_NUMBER}))'
_METADATA_RANGE_PATTERN = re.compile(rf'^{_RANGE_BOUND}\s*-\s*{_RANGE_BOUND}$')
_PARENTHESISED_VALUE_PATTERN = re.compile(rf'^{_PARENTHESISED_NUMBER}$')
_BARE_NEGATIVE_RANGE_PATTERN = re.compile(
    rf'^-?\s*{_UNSIGNED_NUMBER}\s*-\s*-?\s*{_UNSIGNED_NUMBER}$'
)


def parse_metadata_number(value_text):
    """A numeric comparison value, optionally in parentheses; ValueError if none."""
    text = value_text.strip()
    match = _PARENTHESISED_VALUE_PATTERN.match(text)
    return float(match.group(1) if match else text)


def parse_metadata_range(value_text):
    """(low, high) for a range value such as 300-500 or (-1)-0, else None.

    Raises SelectionExpressionError for a range whose negative bound lacks the
    parentheses that keep '-1-0' from reading ambiguously.
    """
    text = value_text.strip()
    match = _METADATA_RANGE_PATTERN.match(text)
    if match:
        low = match.group(1) or match.group(2)
        high = match.group(3) or match.group(4)
        return float(low), float(high)
    if _BARE_NEGATIVE_RANGE_PATTERN.match(text):
        raise SelectionExpressionError(Message(
            "Negative range bound in '{text}' must be written in parentheses, "
            "for example '(-1)-0' or '(-1.5)-(-0.5)'. Parentheses are required "
            "around negative values in a range.",
            text=text,
        ))
    return None
_AA_PREDICATE_PATTERN = re.compile(
    r'(?<!\w)([a-zA-Z_])(?:\((-\d+(?:\.\d+)?)\)|([\d.]+))(?![\w.])'
)
_AA_GROUP_PREDICATE_PATTERN = re.compile(
    r'(?<!\w)\(([a-zA-Z]*)\)(?:\((-\d+(?:\.\d+)?)\)|([\d.]+))(?![\w.])'
)
_BARE_NEGATIVE_AA_PATTERN = re.compile(
    r'(?<!\w)([a-zA-Z_])(-\d+(?:\.\d+)?)(?![\w.])'
)
_BARE_NEGATIVE_AA_GROUP_PATTERN = re.compile(
    r'(?<!\w)\(([a-zA-Z]+)\)(-\d+(?:\.\d+)?)(?![\w.])'
)
_SUGGESTION_LIMIT = 10


def _format_available(values, label):
    """Return a stable, bounded list of currently available expression targets."""
    cleaned = []
    seen = set()
    for value in values:
        display = str(value)
        key = display.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(display)

    cleaned.sort(key=lambda value: value.lower())
    if not cleaned:
        return f"No {label} are currently available."

    displayed = cleaned[:_SUGGESTION_LIMIT]
    suffix = ""
    if len(cleaned) > _SUGGESTION_LIMIT:
        suffix = f" ... (+{len(cleaned) - _SUGGESTION_LIMIT} more)"
    return f"Available {label}: {', '.join(displayed)}{suffix}"


def _selection_file_path(target):
    r"""Resolve an @file@ selection target to its configured header-list path.

    The name must be a plain file name (utilities.Output_Names), for the
    console, the web agent, MCP clients and VR alike: a path would make
    os.path.join drop the header-list folder. It is refused before anything
    touches the filesystem, because on Windows even checking whether
    \\host\share\name exists offers the user's credentials to that host.
    """
    from utilities.Output_Names import validate_output_basename

    file_name = target.strip()
    if file_name.lower().startswith('[ncbi]'):
        file_name = file_name[6:]
    elif file_name.lower().startswith('[pdb]'):
        file_name = file_name[5:]

    header_dir = getattr(
        cfg,
        'HEADER_LIST_DIR',
        os.path.join("Input_Files", "Header_Lists"),
    )
    try:
        file_name = validate_output_basename(file_name)
    except ValueError as error:
        raise SelectionContextError(JoinedMessage([
            Message(
                "Selection file '{file}' must be a plain file name in the header list folder.",
                file=file_name,
            ),
            error,
            f"Header list folder: {header_dir}",
        ], separator="\n")) from error
    path = os.path.join(header_dir, file_name)
    if file_name.lower().endswith(('.fasta', '.txt')):
        return path, header_dir
    if file_name.lower().endswith(FASTA_EXTENSIONS):
        # Before .fa, .faa and .fas were FASTA endings, `select save hits.fa`
        # wrote the header list hits.fa.txt. That list is still read when no
        # file of the exact name exists; the exact name wins when both do.
        if not os.path.isfile(path) and os.path.isfile(path + ".txt"):
            return path + ".txt", header_dir
        return path, header_dir
    return path + ".txt", header_dir


def _validate_file_target(target):
    load_path, header_dir = _selection_file_path(target)
    if not os.path.isfile(load_path):
        raise SelectionContextError(JoinedMessage([
            Message("Selection file '{file}' does not exist.", file=os.path.basename(load_path)),
            f"Expected location: {header_dir}",
        ], separator="\n"))


def _available_group_lookup(group_labels):
    lookup = {}
    if group_labels is not None:
        for groups in group_labels:
            if not groups:
                continue
            for group_name in groups:
                display = str(group_name)
                lookup.setdefault(display.lower(), display)
    return lookup


def resolve_label_target(cluster_labels, group_labels, target):
    """Resolve one label using canonical cluster spelling and explicit ambiguity."""
    target_name = str(target).strip()
    target_lower = target_name.lower()
    group_lookup = _available_group_lookup(group_labels)
    group_name = group_lookup.get(target_lower)

    if target_lower == "noise":
        if cluster_labels is None:
            raise SelectionContextError(JoinedMessage([
                Message("Noise cannot be selected because clusters have not been defined."),
                "Run the cluster command first.",
            ], separator="\n"))
        cluster_values = np.asarray(cluster_labels)
        if not np.any(cluster_values == -1):
            available = [
                f"cluster_{int(cluster_id)}"
                for cluster_id in np.unique(cluster_values)
                if int(cluster_id) != -1
            ]
            raise SelectionContextError(JoinedMessage([
                Message("Noise does not exist in the current clustering."),
                _format_available(available, "clusters"),
            ], separator="\n"))
        return ResolvedLabelTarget("noise", "noise", -1)

    cluster_match = re.fullmatch(r'cluster_(0|[1-9]\d*)', target_lower)
    cluster_id = int(cluster_match.group(1)) if cluster_match else None
    cluster_exists = False
    cluster_values = None
    if cluster_id is not None and cluster_labels is not None:
        cluster_values = np.asarray(cluster_labels)
        cluster_exists = bool(np.any(cluster_values == cluster_id))

    if cluster_exists and group_name is not None:
        raise SelectionContextError(Message(
            "Label '{label}' is ambiguous because it names both topology cluster "
            "{cluster} and a custom group. Rename or remove the custom group before "
            "using this label.",
            label=target_name,
            cluster=f"cluster_{cluster_id}",
        ))
    if cluster_exists:
        return ResolvedLabelTarget("cluster", f"cluster_{cluster_id}", cluster_id)
    if group_name is not None:
        return ResolvedLabelTarget("group", group_name)

    if cluster_id is not None:
        if cluster_labels is None:
            raise SelectionContextError(JoinedMessage([
                Message(
                    "Cluster '{cluster}' cannot be selected because clusters have not been defined.",
                    cluster=f"cluster_{cluster_id}",
                ),
                "Run the cluster command first.",
            ], separator="\n"))
        available = [
            "noise" if int(value) == -1 else f"cluster_{int(value)}"
            for value in np.unique(cluster_values)
        ]
        raise SelectionContextError(JoinedMessage([
            Message("Cluster '{cluster}' does not exist in the current SSN.", cluster=f"cluster_{cluster_id}"),
            _format_available(available, "clusters"),
        ], separator="\n"))

    raise SelectionContextError(JoinedMessage([
        Message("Group '{group}' does not exist in the current SSN.", group=target_name),
        _format_available(group_lookup.values(), "groups"),
    ], separator="\n"))


def _validate_aa_target(alignment, target_aa, target_pos_label):
    predicate = (
        f"{target_aa}({target_pos_label})"
        if str(target_pos_label).startswith('-')
        else f"{target_aa}{target_pos_label}"
    )
    if not re.fullmatch(r'-?\d+(?:\.\d+)?', target_pos_label):
        raise SelectionExpressionError(Message(
            "Alignment position '{position}' in predicate '{predicate}' is "
            "not a valid integer or insertion-position label.",
            position=target_pos_label,
            predicate=predicate,
        ))
    if alignment is None or getattr(alignment, 'aln', None) is None:
        raise SelectionContextError(Message(
            "Amino-acid predicate '{predicate}' cannot be evaluated because no "
            "alignment is loaded.",
            predicate=predicate,
        ))

    label_to_col = getattr(alignment, 'label_to_col', None) or {}
    if target_pos_label not in label_to_col:
        ordered_labels = []
        col_to_label = getattr(alignment, 'col_to_label', None) or {}
        if isinstance(col_to_label, dict):
            ordered_labels = [col_to_label[key] for key in sorted(col_to_label)]
        if not ordered_labels:
            ordered_labels = list(label_to_col.keys())
        raise SelectionContextError(JoinedMessage([
            Message(
                "Alignment position '{position}' in predicate '{predicate}' "
                "does not exist in the current displayed numbering.",
                position=target_pos_label,
                predicate=predicate,
            ),
            _format_available(ordered_labels, "alignment positions"),
        ], separator="\n"))


def _normalize_aa_group(target_aas):
    """Return a stable, case-insensitive residue set for a grouped predicate."""
    if len(target_aas) < 2:
        display = f"({target_aas})"
        raise SelectionExpressionError(Message(
            "Grouped amino-acid target '{target}' must contain at least two "
            "one-letter residue symbols.",
            target=display,
        ))
    return tuple(dict.fromkeys(target_aas.upper()))


def _validate_metadata_target(metadata, target):
    if not metadata:
        raise SelectionContextError(Message(
            "Metadata predicate cannot be evaluated because no metadata is loaded."
        ))

    match = _METADATA_QUERY_PATTERN.fullmatch(target.strip())
    if not match:
        raise SelectionExpressionError(Message(
            "Invalid metadata predicate '{{{predicate}}}'. Use '{{PropertyOperatorValue}}', "
            "for example '{{Length>500}}'.",
            predicate=target,
        ))

    key, operator, value_text = match.groups()
    value_text = value_text.strip()
    if not value_text:
        raise SelectionExpressionError(Message(
            "Metadata predicate '{{{predicate}}}' is missing a comparison value.", predicate=target
        ))

    metadata_key = next(
        (candidate for candidate in metadata if candidate.lower() == key.lower()),
        None,
    )
    if metadata_key is None:
        raise SelectionContextError(JoinedMessage([
            Message("Metadata property '{property}' does not exist in the current SSN.", property=key),
            _format_available(metadata.keys(), "metadata properties"),
        ], separator="\n"))

    property_type = metadata[metadata_key].get("type")
    if property_type == "number":
        try:
            parse_metadata_number(value_text)
            return
        except ValueError:
            if operator in ('=', '==') and parse_metadata_range(value_text) is not None:
                return
            raise SelectionExpressionError(Message(
                "Value '{value}' is not numeric for metadata property '{property}'.",
                value=value_text,
                property=metadata_key,
            ))

    if property_type == "text":
        if operator not in ('=', '==', '!='):
            raise SelectionExpressionError(Message(
                "Operator '{operator}' is not supported for text metadata property "
                "'{property}'. Use '=', '==', or '!='.",
                operator=operator,
                property=metadata_key,
            ))
        return

    raise SelectionExpressionError(Message(
        "Metadata property '{property}' has unsupported type '{type}'.",
        property=metadata_key,
        type=property_type,
    ))


def report_selection_error(viewer, expression, error, operation=None):
    """Report a concise HUD error and detailed terminal diagnostics.

    operation names what failed, such as Message("Selection"), which the
    console line starts with, before the error's first line. The terminal
    and MCP clients get every line, in English.
    """
    if operation is None:
        operation = Message("Selection")
    command_failed(viewer, str(error))
    error_lines = str(error).splitlines() or [str(error)]
    message_lines = [f"{operation} error: {error_lines[0]}"]
    message_lines.extend(error_lines[1:])
    if expression:
        message_lines.append(f"Expression: {expression}")
    message_lines.append("Operation aborted; no changes were applied.")
    first_line = (display_text(error).splitlines() or [""])[0]
    print_help(
        viewer,
        Message("{operation} error: {error}", operation=operation, error=first_line),
        terminal_msg="\n".join(message_lines),
    )


class _LogicMask:
    """Three-state boolean mask used to preserve unknown AA predicates."""

    UNKNOWN = np.int8(-1)
    FALSE = np.int8(0)
    TRUE = np.int8(1)

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.int8)

    @classmethod
    def known(cls, mask):
        return cls(np.asarray(mask, dtype=bool).astype(np.int8))

    @classmethod
    def partially_known(cls, mask, known_mask):
        mask = np.asarray(mask, dtype=bool)
        known_mask = np.asarray(known_mask, dtype=bool)
        values = np.full(mask.shape, cls.UNKNOWN, dtype=np.int8)
        values[known_mask & ~mask] = cls.FALSE
        values[known_mask & mask] = cls.TRUE
        return cls(values)

    @classmethod
    def _coerce(cls, other):
        return other if isinstance(other, cls) else cls.known(other)

    def __invert__(self):
        result = self.values.copy()
        result[self.values == self.TRUE] = self.FALSE
        result[self.values == self.FALSE] = self.TRUE
        return _LogicMask(result)

    def __and__(self, other):
        other = self._coerce(other)
        result = np.full(self.values.shape, self.UNKNOWN, dtype=np.int8)
        result[(self.values == self.FALSE) | (other.values == self.FALSE)] = self.FALSE
        result[(self.values == self.TRUE) & (other.values == self.TRUE)] = self.TRUE
        return _LogicMask(result)

    def __or__(self, other):
        other = self._coerce(other)
        result = np.full(self.values.shape, self.UNKNOWN, dtype=np.int8)
        result[(self.values == self.TRUE) | (other.values == self.TRUE)] = self.TRUE
        result[(self.values == self.FALSE) & (other.values == self.FALSE)] = self.FALSE
        return _LogicMask(result)

    def __xor__(self, other):
        other = self._coerce(other)
        result = np.full(self.values.shape, self.UNKNOWN, dtype=np.int8)
        known = (self.values != self.UNKNOWN) & (other.values != self.UNKNOWN)
        result[known] = (self.values[known] != other.values[known]).astype(np.int8)
        return _LogicMask(result)

    def to_bool(self):
        return self.values == self.TRUE


def get_alignment_mapping(viewer):
    """Return the authoritative network-to-alignment map and mapped indices."""
    full_headers = getattr(viewer, 'full_headers', [])
    n_nodes = len(full_headers)
    alignment = getattr(viewer, 'alignment', None)

    if alignment is not None:
        stored_mapping = getattr(alignment, 'viewer_to_aln', None)
        if stored_mapping is not None:
            stored_mapping = np.asarray(stored_mapping, dtype=int)
            if stored_mapping.shape == (n_nodes,):
                return stored_mapping, np.flatnonzero(stored_mapping >= 0)

    viewer_to_aln = np.full(n_nodes, -1, dtype=int)
    if alignment is not None and getattr(alignment, 'aln', None) is not None:
        seq_map = getattr(alignment, 'seq_map', {}) or {}
        for i, header in enumerate(full_headers):
            if header in seq_map:
                viewer_to_aln[i] = seq_map[header]
    return viewer_to_aln, np.flatnonzero(viewer_to_aln >= 0)


def get_embedding_mapping(viewer):
    """Return the network-to-embedding map and the embedded node indices.

    The twin of get_alignment_mapping: entry i is node i's row in the embedding
    file (Embedding_Manager.viewer_to_emb), or -1 when the embedding does not
    cover it. With no embedding loaded, every node is -1.
    """
    n_nodes = len(getattr(viewer, 'full_headers', []))
    embedding = getattr(viewer, 'embedding', None)
    if getattr(embedding, 'source', None) is not None:
        mapping = np.asarray(getattr(embedding, 'viewer_to_emb', ()), dtype=int)
        if mapping.shape == (n_nodes,):
            return mapping, np.flatnonzero(mapping >= 0)
    viewer_to_emb = np.full(n_nodes, -1, dtype=int)
    return viewer_to_emb, np.flatnonzero(viewer_to_emb >= 0)


def embedding_unavailable_message(viewer):
    """Why a command that needs the embedding cannot run now, or None when it can."""
    embedding = getattr(viewer, 'embedding', None)
    if getattr(embedding, 'source', None) is None:
        reason = getattr(embedding, 'load_failure', None)
        if reason is not None:
            return Message("Error: The embedding file failed to load: {reason}", reason=reason)
        return Message(
            "Error: No embedding loaded in the viewer. Select an embedding file in "
            "Config (Embedding Input)."
        )
    if not get_embedding_mapping(viewer)[1].size:
        return Message("Error: The selected embedding covers no node of the current network.")
    return None


def require_embedding(viewer):
    """The viewer's Embedding_Manager when a command can use it, else None.

    A command that needs each sequence's embedding calls this after handling
    its help, as the alignment commands check viewer.alignment. On None the
    failure has been reported (the command fails, and the terminal and the
    console line say why), so the command just returns. Declare the need in
    the command's catalog entry too: CATALOG_ENTRY (see desktop.Command_Metadata), requires=('embedding',).
    """
    message = embedding_unavailable_message(viewer)
    if message is not None:
        command_failed(viewer, message)
        print_help(viewer, message, report_message=False)
        return None
    return viewer.embedding

def _lowercase_all(strings):
    """Each string's str.lower(), lowering them all in one call where that is the same.

    They are joined by newlines, which are neither cased nor case-ignorable,
    so a context-dependent mapping (the Greek final sigma) never reaches
    across from one to the next. A string holding a newline itself, or one
    that is not text, is lowered on its own.
    """
    try:
        joined = "\n".join(strings)
    except TypeError:
        return [s.lower() for s in strings]
    if joined.count("\n") != len(strings) - 1:
        return [s.lower() for s in strings]
    return joined.lower().split("\n")


def evaluate_string_mask(full_headers, target):
    """Evaluates a raw string, NCBI ID, or wildcard pattern into a boolean mask.

    A header matches when it contains TARGET, letter case ignored, or matches
    it as an fnmatch pattern (*, ?, [seq]).
    """
    t_lower = target.lower()
    count = len(full_headers)
    # A pattern of stars alone matches every header.
    if t_lower and not t_lower.strip("*"):
        return np.ones(count, dtype=bool)

    # 1. Standard sub-string matching
    lowered = _lowercase_all(full_headers)
    mask = np.fromiter((t_lower in fh_lower for fh_lower in lowered), dtype=bool, count=count)

    # 2. Comprehensive wildcard evaluation (*, ?, [seq]) of the headers left.
    # A pattern without a wildcard matches only a header equal to it, which
    # the substring test has found already. fnmatch compares through
    # os.path.normcase, which also folds / into \ on Windows and lowercases
    # through the system's own tables there, so a pattern with a slash, or
    # with letters outside ASCII, is still matched as fnmatch matches it.
    if t_lower.isascii() and not any(character in t_lower for character in "*?[/\\"):
        return mask
    match = re.compile(fnmatch.translate(os.path.normcase(t_lower))).match
    normcase = os.path.normcase
    for i in np.flatnonzero(~mask).tolist():
        if match(normcase(lowered[i])) is not None:
            mask[i] = True
    return mask

# Identifiers that [NCBI] and [PDB] header lists select by: RefSeq (WP_0123.1)
# or GenBank (ABC12345.1) protein accessions, and PDB IDs with an optional
# chain (1XYZ_A). Network headers are canonical, and sanitize_header turned
# their spaces into "_", so an identifier ends at any character but a letter or
# a digit. \b counts "_" as part of a word and missed WP_0123.1 in
# WP_0123.1_kinase.
_NCBI_ACCESSION_PATTERN = re.compile(
    r'(?<![A-Z0-9])([A-Z]{2}_\d+(?:\.\d+)?|[A-Z]{3}\d{5,7}(?:\.\d+)?)(?![A-Z0-9])',
    re.IGNORECASE,
)
_PDB_ID_PATTERN = re.compile(
    r'(?<![A-Z0-9])([1-9][A-Z0-9]{3})(?:_[A-Z0-9]+)?(?![A-Z0-9])',
    re.IGNORECASE,
)

def _read_header_list(load_path):
    """Entries of a header list: a FASTA file's header lines, or another file's lines.

    A UTF-8 byte-order mark is skipped, as Sequence_Utils.read_fasta skips it.
    Text that is not UTF-8 raises SelectionContextError: decoding it anyway
    would change characters and leave those entries matching nothing.
    """
    is_fasta = load_path.lower().endswith(FASTA_EXTENSIONS)
    entries = []
    try:
        with open(load_path, 'r', encoding='utf-8-sig') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                if not is_fasta:
                    entries.append(line)
                elif line.startswith('>'):
                    entries.append(line[1:])
    except UnicodeDecodeError as error:
        raise SelectionContextError(JoinedMessage([
            Message("Selection file '{file}' is not UTF-8 text.", file=os.path.basename(load_path)),
            "Save it with UTF-8 encoding and try again.",
        ], separator="\n")) from error
    return entries

def evaluate_file_mask(full_headers, target):
    """Evaluates an external header file, FASTA file, or NCBI/PDB list into a boolean mask.

    Entries are sanitized as network headers were (Sequence_Utils.sanitize_header),
    so a header copied from the source FASTA, description and all, selects its
    node. A plain list matches whole headers. An [NCBI] or [PDB] list matches
    each entry's first accession or PDB ID with a header's first accession, or
    with any PDB ID in it. Letter case is ignored. Entries that select no node
    are printed.
    """
    from utilities.Sequence_Utils import sanitize_header

    mask = np.zeros(len(full_headers), dtype=bool)
    prefix = target.strip().lower()
    if prefix.startswith('[ncbi]'):
        id_pattern = _NCBI_ACCESSION_PATTERN
    elif prefix.startswith('[pdb]'):
        id_pattern = _PDB_ID_PATTERN
    else:
        id_pattern = None

    load_path, header_dir = _selection_file_path(target)
    if not os.path.isfile(load_path):
        print(f"Warning: Could not find file '{os.path.basename(load_path)}' in {header_dir}")
        return mask

    # Distinct entries, by canonical spelling, with the key each selects by:
    # that spelling, or the first identifier in it (None if it holds none).
    entries = {}
    for entry in _read_header_list(load_path):
        canonical = sanitize_header(entry)[0]
        if id_pattern is None:
            key = canonical.lower()
        else:
            match = id_pattern.search(canonical)
            key = match.group(1).lower() if match else None
        entries.setdefault(canonical.lower(), (canonical, key))
    wanted = {key for _, key in entries.values() if key is not None}

    found = set()
    for i, header in enumerate(full_headers):
        if id_pattern is None:
            keys = [header]
        elif id_pattern is _PDB_ID_PATTERN:
            keys = id_pattern.findall(header)
        else:
            match = id_pattern.search(header)
            keys = [match.group(1)] if match else []
        for key in keys:
            key = key.lower()
            if key in wanted:
                mask[i] = True
                found.add(key)

    unmatched = [canonical for canonical, key in entries.values() if key not in found]
    if unmatched:
        shown = unmatched[:_SUGGESTION_LIMIT]
        lines = [
            f"Warning: {len(unmatched)} of {len(entries)} entries in "
            f"'{os.path.basename(load_path)}' matched no node:"
        ]
        lines.extend(f"  {entry}" for entry in shown)
        if len(unmatched) > len(shown):
            lines.append(f"  ... (+{len(unmatched) - len(shown)} more)")
        print("\n".join(lines))
    return mask

def evaluate_label_mask(full_headers, cluster_labels, group_labels, target):
    """Evaluates a #Cluster_N#, #Noise#, or #Custom_Group# into a boolean mask."""
    mask = np.zeros(len(full_headers), dtype=bool)
    resolved = resolve_label_target(cluster_labels, group_labels, target)

    if resolved.kind == "noise":
        return np.asarray(cluster_labels) == -1
    if resolved.kind == "cluster":
        return np.asarray(cluster_labels) == resolved.cluster_id

    target_lower = resolved.name.lower()
    for i in range(len(full_headers)):
        if i >= len(group_labels) or not group_labels[i]:
            continue
        if any(str(group).lower() == target_lower for group in group_labels[i]):
            mask[i] = True

    return mask

def evaluate_aa_mask(full_headers, alignment, target_aa, target_pos_label, viewer_to_aln, valid_indices):
    """Evaluates an Amino Acid position into a boolean mask."""
    mask = np.zeros(len(full_headers), dtype=bool)
    
    if alignment is None or alignment.aln is None:
        print(f"Warning: Cannot evaluate '{target_aa}{target_pos_label}' without an alignment.")
        return mask
        
    target_aa = target_aa.upper()
    if not alignment.label_to_col or target_pos_label not in alignment.label_to_col:
        return mask
        
    col_idx = alignment.label_to_col[target_pos_label]
    is_gap_query = (target_aa == '_')
    aln_rows = viewer_to_aln[valid_indices]

    # The viewer's sparse alignment and frozen snapshot adapters both answer
    # whole-column residue checks; the sparse alignment also answers several
    # residues at once, reading the column only once.
    group_check = getattr(alignment.aln, 'bulk_residue_group_check', None)
    if is_gap_query and group_check is not None:
        aln_mask = group_check(col_idx, ('-', '.'))
    elif is_gap_query:
        mask_dash = alignment.aln.bulk_residue_check(col_idx, '-')
        mask_dot = alignment.aln.bulk_residue_check(col_idx, '.')
        aln_mask = mask_dash | mask_dot
    else:
        aln_mask = alignment.aln.bulk_residue_check(col_idx, target_aa)
    mask[valid_indices] = aln_mask[aln_rows]

    return mask


def evaluate_aa_group_mask(
    full_headers,
    alignment,
    target_aas,
    target_pos_label,
    viewer_to_aln,
    valid_indices,
):
    """Evaluate membership in a residue set at one displayed alignment position."""
    mask = np.zeros(len(full_headers), dtype=bool)
    # Each residue as evaluate_aa_mask checks it, from one read of the column
    # when the alignment can check several residues at once.
    aln = getattr(alignment, 'aln', None)
    group_check = getattr(aln, 'bulk_residue_group_check', None)
    if group_check is not None and alignment.label_to_col and target_pos_label in alignment.label_to_col:
        residues = []
        for target_aa in target_aas:
            target_aa = target_aa.upper()
            residues.extend(('-', '.') if target_aa == '_' else (target_aa,))
        aln_mask = group_check(alignment.label_to_col[target_pos_label], residues)
        mask[valid_indices] = aln_mask[viewer_to_aln[valid_indices]]
        return mask
    for target_aa in target_aas:
        mask |= evaluate_aa_mask(
            full_headers,
            alignment,
            target_aa,
            target_pos_label,
            viewer_to_aln,
            valid_indices,
        )
    return mask


def evaluate_metadata_mask(full_headers, metadata, target):
    """Evaluates a metadata query of the form 'PropertyOperatorValue' into a boolean mask.
    
    Example targets: 'Length>500', 'Organism=Escherichia coli', 'Organism=*coli*'
    """
    mask = np.zeros(len(full_headers), dtype=bool)
    if not metadata:
        print("Warning: No metadata loaded in the viewer to evaluate query.")
        return mask

    # Regex to extract Property, Operator, and Value
    # Supports operators: >=, <=, !=, ==, >, <, =
    match = _METADATA_QUERY_PATTERN.match(target.strip())
    if not match:
        print(f"Warning: Invalid metadata query format '{target}'. Use 'KeyOperatorValue' (e.g. 'Length>500').")
        return mask
        
    key, op, val_str = match.groups()
    val_str = val_str.strip()
    
    # Resolve the metadata key (case-insensitive lookup)
    meta_key = None
    for k in metadata.keys():
        if k.lower() == key.lower():
            meta_key = k
            break
            
    if meta_key is None:
        print(f"Warning: Metadata property '{key}' not found. Available properties: {list(metadata.keys())}")
        return mask
        
    meta_prop = metadata[meta_key]
    prop_type = meta_prop["type"]
    prop_vals = meta_prop["values"]
    
    # --- Numeric Evaluation ---
    if prop_type == "number":
        try:
            val = parse_metadata_number(val_str)
        except ValueError:
            # Range syntax: 100-200, or (-1)-0 with a negative bound.
            if op in ('=', '=='):
                try:
                    bounds = parse_metadata_range(val_str)
                except SelectionExpressionError as error:
                    print(f"Warning: {error}")
                    return mask
                if bounds is not None:
                    low_val, high_val = bounds
                    return (prop_vals >= low_val) & (prop_vals <= high_val)
            print(f"Warning: Cannot convert value '{val_str}' to number for property '{meta_key}'.")
            return mask
            
        if op == '>':
            mask = prop_vals > val
        elif op == '<':
            mask = prop_vals < val
        elif op == '>=':
            mask = prop_vals >= val
        elif op == '<=':
            mask = prop_vals <= val
        elif op in ('==', '='):
            mask = prop_vals == val
        elif op == '!=':
            # Like every other comparison, != skips nodes with no value (NaN);
            # !{Length=100} selects the complement, missing values included.
            mask = (prop_vals != val) & ~np.isnan(prop_vals)

    # --- Text/String Evaluation ---
    else:
        # Optional quotes delimit the value for wildcard patterns too:
        # {Organism="*coli"} is the pattern *coli, not "*coli" with its quotes.
        t_val = val_str.lower().strip('"\'')
        if op not in ('==', '=', '!='):
            return mask

        n_vals = len(prop_vals)
        if n_vals == 0:
            return mask

        vals_seq = prop_vals.tolist() if isinstance(prop_vals, np.ndarray) else prop_vals
        want_match = op in ('==', '=')

        if '*' in t_val or '?' in t_val:
            # Match fnmatch.fnmatch(str(v).lower(), t_val) identically on Windows & POSIX
            # by applying os.path.normcase to the pattern once and precompiling the regex.
            pat_match = re.compile(fnmatch.translate(os.path.normcase(t_val))).match
            if os.path.normcase("/") != "/":
                normcase = os.path.normcase
                if want_match:
                    result = np.fromiter(
                        (
                            (
                                pat_match(s.replace("/", "\\") if "/" in s else s) is not None
                                if (s := str(v).lower()).isascii()
                                else pat_match(normcase(s)) is not None
                            )
                            for v in vals_seq
                        ),
                        dtype=bool,
                        count=n_vals,
                    )
                else:
                    result = np.fromiter(
                        (
                            (
                                pat_match(s.replace("/", "\\") if "/" in s else s) is None
                                if (s := str(v).lower()).isascii()
                                else pat_match(normcase(s)) is None
                            )
                            for v in vals_seq
                        ),
                        dtype=bool,
                        count=n_vals,
                    )
            else:
                if want_match:
                    result = np.fromiter(
                        (pat_match(str(v).lower()) is not None for v in vals_seq),
                        dtype=bool,
                        count=n_vals,
                    )
                else:
                    result = np.fromiter(
                        (pat_match(str(v).lower()) is None for v in vals_seq),
                        dtype=bool,
                        count=n_vals,
                    )
        else:
            if want_match:
                result = np.fromiter(
                    (t_val in str(v).lower() for v in vals_seq),
                    dtype=bool,
                    count=n_vals,
                )
            else:
                result = np.fromiter(
                    (t_val not in str(v).lower() for v in vals_seq),
                    dtype=bool,
                    count=n_vals,
                )

        if n_vals == len(full_headers):
            return result
        mask[:n_vals] = result

    return mask

def _validate_metadata_syntax(target):
    match = _METADATA_QUERY_PATTERN.fullmatch(target.strip())
    if not match:
        raise SelectionExpressionError(Message(
            "Invalid metadata predicate '{{{predicate}}}'. Use '{{PropertyOperatorValue}}', "
            "for example '{{Length>500}}'.",
            predicate=target,
        ))
    if not match.group(3).strip():
        raise SelectionExpressionError(Message(
            "Metadata predicate '{{{predicate}}}' is missing a comparison value.", predicate=target
        ))


def _invalid_expression_message(expression):
    """The error for a Boolean expression that doesn't parse."""
    return Message(
        "Invalid Boolean expression '{expression}'. Ensure operators and "
        "parentheses are complete and do not place spaces inside individual "
        "predicates.",
        expression=expression,
    )


def _unterminated_target_message(kind, expression):
    """The error for a target whose closing delimiter is missing, by the target's kind."""
    if kind == "string":
        return Message("Unterminated string target in Boolean expression '{expression}'.", expression=expression)
    if kind == "file":
        return Message("Unterminated file target in Boolean expression '{expression}'.", expression=expression)
    if kind == "label":
        return Message("Unterminated label target in Boolean expression '{expression}'.", expression=expression)
    return Message("Unterminated metadata target in Boolean expression '{expression}'.", expression=expression)


class _SelectionSyntaxParser:
    """Recursive-descent parser for the shared Boolean selection language."""

    def __init__(self, text):
        self.text = text
        self.length = len(text)
        self.position = 0

    def _skip_space(self):
        while self.position < self.length and self.text[self.position].isspace():
            self.position += 1

    def _error(self, message=None):
        if message is None:
            message = _invalid_expression_message(self.text)
        raise SelectionExpressionError(message)

    def parse(self):
        self._skip_space()
        if self.position >= self.length:
            raise SelectionExpressionError(Message("Boolean selection expression is empty."))
        expression = self._parse_or()
        self._skip_space()
        if self.position != self.length:
            self._error()
        return expression

    def _parse_or(self):
        node = self._parse_xor()
        while True:
            self._skip_space()
            if self.position >= self.length or self.text[self.position] != "|":
                return node
            self.position += 1
            node = _SelectionBinary("|", node, self._parse_xor())

    def _parse_xor(self):
        node = self._parse_and()
        while True:
            self._skip_space()
            if self.position >= self.length or self.text[self.position] != "^":
                return node
            self.position += 1
            node = _SelectionBinary("^", node, self._parse_and())

    def _parse_and(self):
        node = self._parse_unary()
        while True:
            self._skip_space()
            if self.position >= self.length or self.text[self.position] != "&":
                return node
            self.position += 1
            node = _SelectionBinary("&", node, self._parse_unary())

    def _parse_unary(self):
        self._skip_space()
        if self.position < self.length and self.text[self.position] == "!":
            self.position += 1
            return _SelectionUnary(self._parse_unary())
        return self._parse_primary()

    def _delimited_atom(self, delimiter, kind):
        start = self.position
        end = self.text.find(delimiter, start + 1)
        if end == -1:
            self._error(_unterminated_target_message(kind, self.text))
        value = self.text[start + 1:end]
        if not value:
            self._error(Message(
                "Boolean expression '{expression}' contains empty or malformed targets.", expression=self.text
            ))
        self.position = end + 1
        if kind == "metadata":
            _validate_metadata_syntax(value)
        if kind == "string" and value.lower() == "$sele$":
            return _SelectionAtom("selection", "$sele$")
        return _SelectionAtom(kind, value)

    def _parse_primary(self):
        self._skip_space()
        if self.position >= self.length:
            self._error()

        start = self.position
        lower_remaining = self.text[start:].lower()
        if lower_remaining.startswith("$sele$"):
            self.position += len("$sele$")
            return _SelectionAtom("selection", "$sele$")

        char = self.text[start]
        if char == '"':
            return self._delimited_atom('"', "string")
        if char == "@":
            return self._delimited_atom("@", "file")
        if char == "#":
            return self._delimited_atom("#", "label")
        if char == "{":
            return self._delimited_atom("}", "metadata")

        grouped = _AA_GROUP_PREDICATE_PATTERN.match(self.text, start)
        if grouped:
            self.position = grouped.end()
            target_aas = _normalize_aa_group(grouped.group(1))
            position = grouped.group(2) or grouped.group(3)
            return _SelectionAtom("aa_group", (target_aas, position))

        bare_group = _BARE_NEGATIVE_AA_GROUP_PATTERN.match(self.text, start)
        if bare_group:
            target_aas, position = bare_group.groups()
            raise SelectionExpressionError(Message(
                "Negative alignment position '({residues}){position}' must be written as "
                "'({residues})({position})'. Parentheses are required around negative positions.",
                residues=target_aas,
                position=position,
            ))

        if char == "(":
            self.position += 1
            node = self._parse_or()
            self._skip_space()
            if self.position >= self.length or self.text[self.position] != ")":
                self._error()
            self.position += 1
            return node

        aa_match = _AA_PREDICATE_PATTERN.match(self.text, start)
        if aa_match:
            self.position = aa_match.end()
            aa = aa_match.group(1)
            position = aa_match.group(2) or aa_match.group(3)
            return _SelectionAtom("aa", (aa, position))

        bare_negative = _BARE_NEGATIVE_AA_PATTERN.match(self.text, start)
        if bare_negative:
            aa, position = bare_negative.groups()
            raise SelectionExpressionError(Message(
                "Negative alignment position '{residue}{position}' must be written as "
                "'{residue}({position})'. Parentheses are required around negative positions.",
                residue=aa,
                position=position,
            ))

        raise _NotSelectionExpression()


def _looks_expression_like(text):
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.lower() == "$sele$" or stripped[0] in '"@#{(!':
        return True
    if any(operator in stripped for operator in "&|^!"):
        return True
    if re.match(r'^[a-zA-Z_]\(?-?[\d.]', stripped):
        return True
    if re.match(r'^\([a-zA-Z]+\)', stripped):
        return True
    return False


def _parse_selection_expression(text):
    if not isinstance(text, str):
        raise _NotSelectionExpression()
    return _SelectionSyntaxParser(text).parse()


def classify_selection_expression(text):
    """Classify text without consulting viewer data or the filesystem."""
    try:
        expression = _parse_selection_expression(text)
        return SelectionClassification(
            SelectionClassificationKind.VALID_EXPRESSION,
            expression=expression,
        )
    except _NotSelectionExpression:
        if _looks_expression_like(str(text)):
            error = SelectionExpressionError(_invalid_expression_message(text))
            return SelectionClassification(
                SelectionClassificationKind.MALFORMED_EXPRESSION,
                error=error,
            )
        return SelectionClassification(SelectionClassificationKind.NOT_EXPRESSION)
    except SelectionExpressionError as error:
        return SelectionClassification(
            SelectionClassificationKind.MALFORMED_EXPRESSION,
            error=error,
        )


def parse_selection_expression(text):
    """Return a context-free Boolean AST or raise a syntax error."""
    classification = classify_selection_expression(text)
    if classification.kind == SelectionClassificationKind.VALID_EXPRESSION:
        return classification.expression
    if classification.kind == SelectionClassificationKind.MALFORMED_EXPRESSION:
        raise classification.error
    raise SelectionExpressionError(Message("'{text}' is not a Boolean selection expression.", text=text))


# --- The selection a command uses -------------------------------------------
# A command the Viewer's command queue (Command_Queue) runs later than it was
# given uses the selection as it stood when it was given: the select commands
# given before it count, even if they ran later, and a selection made by hand
# after it was given does not. While such a command runs its steps, the queue
# sets _COMMAND_JOB to its job, which answers bound_selection(viewer) with that
# selection, or None when the live one is it (nothing was selected by hand in
# between), and leave_selection(viewer, indices) with whether the selection the
# command leaves may become the live one.
_COMMAND_JOB = ContextVar('command_job', default=None)


@contextmanager
def command_job(job):
    """Run the block as one of job's steps: command_selection and set_command_selection follow job."""
    token = _COMMAND_JOB.set(job)
    try:
        yield
    finally:
        _COMMAND_JOB.reset(token)


def command_selection(viewer):
    """The selected node indices the running command uses, as a new list.

    Commands read the selection through this, not viewer.selected_indices, so
    that a queued command uses the selection it was given (see _COMMAND_JOB).
    """
    job = _COMMAND_JOB.get()
    bound = job.bound_selection(viewer) if job is not None else None
    if bound is not None:
        return [int(index) for index in bound]
    selected = getattr(viewer, 'selected_indices', None)
    return [] if selected is None else list(selected)


def command_cutoff(viewer):
    """The effective cutoff snapshot the running command uses (CutoffSnapshot).

    Queued commands receive the cutoff captured at dispatch time on their
    ``Job`` so concurrent slider drags cannot perturb queued pipelines; direct
    or immediate calls capture the Viewer's current cutoff state.
    """
    job = _COMMAND_JOB.get()
    if job is not None and job.viewer is viewer and getattr(job, 'cutoff_snapshot', None) is not None:
        return job.cutoff_snapshot
    from desktop.Viewer_State import capture_cutoff_snapshot
    return capture_cutoff_snapshot(viewer)


def set_command_selection(viewer, indices):
    """Leave indices as the selection the running command made.

    Returns whether they became the live selection: they do not when nodes were
    selected by hand after the command was given, whose selection is newer and
    stays (the commands given after this one still use these indices).
    """
    indices = list(indices)
    job = _COMMAND_JOB.get()
    if job is not None and not job.leave_selection(viewer, indices):
        return False
    viewer.selected_indices = indices
    return True


def get_selected_mask(viewer):
    """Return the selection the running command uses as a stable node-length Boolean mask."""
    n_nodes = int(getattr(viewer, "n_nodes", len(getattr(viewer, "full_headers", []))))
    mask = np.zeros(n_nodes, dtype=bool)
    for index in command_selection(viewer):
        try:
            index = int(index)
        except (TypeError, ValueError):
            continue
        if 0 <= index < n_nodes:
            mask[index] = True
    return mask


class _LabelProviders:
    """The label namespaces one evaluation resolves through providers, and the notes they gave.

    A provider is the ``resolve(value)`` of a namespace, which returns the mask of the nodes the label
    ``#namespace:value#`` names, or ``(mask, note)`` where the note says what the label was read against.
    It raises ValueError, with a Message as its argument, when the value names nothing.
    """

    def __init__(self, providers):
        self.providers = {str(name).strip().lower(): resolve for name, resolve in dict(providers).items()}
        self.notes = []

    def provider_for(self, target):
        """(namespace, value, resolve) for a label ``namespace:value`` whose namespace is declared, else None."""
        namespace, separator, value = str(target).strip().partition(":")
        resolve = self.providers.get(namespace.strip().lower()) if separator else None
        return None if resolve is None else (namespace.strip().lower(), value.strip(), resolve)


def label_providers(viewer):
    """The label namespaces the Viewer's plugins declare, as ``{namespace: resolve(value)}``; {} when there are none."""
    registry = getattr(viewer, 'web_plugin_registry', None)
    providers = registry.label_providers() if hasattr(registry, 'label_providers') else {}
    return providers if isinstance(providers, dict) else {}


_viewer_label_providers = label_providers


def _evaluate_label(full_headers, cluster_labels, group_labels, target, labels):
    """The mask of one ``#label#``: a declared namespace's provider answers ``#namespace:value#``, anything else is read as always."""
    found = labels.provider_for(target) if labels is not None else None
    if found is None:
        return evaluate_label_mask(full_headers, cluster_labels, group_labels, target)
    namespace, value, resolve = found
    group_name = _available_group_lookup(group_labels).get(str(target).strip().lower())
    if group_name is not None:
        raise SelectionContextError(Message(
            "Label '{label}' is ambiguous because it names both a '{namespace}' label and a custom group. "
            "Rename or remove the custom group before using this label.",
            label=str(target).strip(),
            namespace=namespace,
        ))
    try:
        answer = resolve(value)
    except SelectionExpressionError:
        raise
    except (ValueError, LookupError) as error:
        raise SelectionContextError(error.args[0] if error.args else str(error)) from error
    mask, note = answer if isinstance(answer, tuple) else (answer, None)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(full_headers),):
        raise SelectionContextError(Message(
            "Label '{label}' did not resolve to one value per SSN node.", label=str(target).strip()
        ))
    if note is not None and all(str(note) != str(known) for known in labels.notes):
        labels.notes.append(note)
    return mask


def _report_label_notes(labels):
    """Say what the labels of declared namespaces were read against: on the terminal and in the command's messages."""
    if not labels.notes:
        return
    from Viewer_Command_Portal import report
    for note in labels.notes:
        print(f"\n{note}")
        report(message=note)


def _evaluate_selection_node(
    node,
    viewer_to_aln,
    valid_indices,
    full_headers,
    cluster_labels,
    group_labels,
    alignment,
    metadata,
    selection_mask,
    labels=None,
):
    if isinstance(node, _SelectionUnary):
        return ~_evaluate_selection_node(
            node.operand,
            viewer_to_aln,
            valid_indices,
            full_headers,
            cluster_labels,
            group_labels,
            alignment,
            metadata,
            selection_mask,
            labels,
        )
    if isinstance(node, _SelectionBinary):
        left = _evaluate_selection_node(
            node.left,
            viewer_to_aln,
            valid_indices,
            full_headers,
            cluster_labels,
            group_labels,
            alignment,
            metadata,
            selection_mask,
            labels,
        )
        right = _evaluate_selection_node(
            node.right,
            viewer_to_aln,
            valid_indices,
            full_headers,
            cluster_labels,
            group_labels,
            alignment,
            metadata,
            selection_mask,
            labels,
        )
        if node.operator == "&":
            return left & right
        if node.operator == "|":
            return left | right
        if node.operator == "^":
            return left ^ right
        raise SelectionExpressionError(Message("Unsupported Boolean operator '{operator}'.", operator=node.operator))

    if not isinstance(node, _SelectionAtom):
        raise SelectionExpressionError(Message("Boolean expression contains an unsupported syntax node."))

    if node.kind == "string":
        return _LogicMask.known(evaluate_string_mask(full_headers, node.value))
    if node.kind == "file":
        _validate_file_target(node.value)
        return _LogicMask.known(evaluate_file_mask(full_headers, node.value))
    if node.kind == "metadata":
        _validate_metadata_target(metadata, node.value)
        return _LogicMask.known(
            evaluate_metadata_mask(full_headers, metadata, node.value)
        )
    if node.kind == "label":
        return _LogicMask.known(
            _evaluate_label(full_headers, cluster_labels, group_labels, node.value, labels)
        )
    if node.kind == "selection":
        if selection_mask is None:
            raise SelectionContextError(Message(
                "{token} cannot be evaluated because the current UI selection was not supplied.", token="$sele$"
            ))
        selected = np.asarray(selection_mask, dtype=bool)
        if selected.shape != (len(full_headers),):
            raise SelectionContextError(Message(
                "{token} selection mask does not match the current SSN node count.", token="$sele$"
            ))
        return _LogicMask.known(selected)
    if node.kind == "aa_group":
        target_aas, position = node.value
        display_target = f"({''.join(target_aas)})"
        _validate_aa_target(alignment, display_target, position)
        mask = evaluate_aa_group_mask(
            full_headers,
            alignment,
            target_aas,
            position,
            viewer_to_aln,
            valid_indices,
        )
        return _LogicMask.partially_known(mask, np.asarray(viewer_to_aln) >= 0)
    if node.kind == "aa":
        aa, position = node.value
        _validate_aa_target(alignment, aa, position)
        mask = evaluate_aa_mask(
            full_headers,
            alignment,
            aa,
            position,
            viewer_to_aln,
            valid_indices,
        )
        return _LogicMask.partially_known(mask, np.asarray(viewer_to_aln) >= 0)
    raise SelectionExpressionError(Message("Unsupported Boolean target kind '{kind}'.", kind=node.kind))


def evaluate_selection_expression(
    expression,
    viewer_to_aln,
    valid_indices,
    full_headers,
    cluster_labels=None,
    group_labels=None,
    alignment=None,
    metadata=None,
    selection_mask=None,
    label_providers=None,
):
    """Evaluate a parsed Boolean AST against current viewer context.

    ``label_providers`` is ``{namespace: resolve(value)}`` (see _LabelProviders) for the labels ``#namespace:value#`` that
    plugins resolve; every other label is a cluster, noise or a custom group. A provider's note is reported once the
    whole expression has been evaluated, so a failed expression says nothing of it.
    """
    labels = _LabelProviders(label_providers) if label_providers else None
    result = _evaluate_selection_node(
        expression,
        viewer_to_aln,
        valid_indices,
        full_headers,
        cluster_labels,
        group_labels,
        alignment,
        metadata,
        selection_mask,
        labels,
    ).to_bool()
    if result.shape != (len(full_headers),):
        raise SelectionExpressionError(Message(
            "Boolean expression did not resolve to one selection value per SSN node. "
            "Check for empty or malformed targets."
        ))
    if labels is not None:
        _report_label_notes(labels)
    return result


def parse_advanced_expression(
    expr,
    viewer_to_aln,
    valid_indices,
    full_headers,
    cluster_labels=None,
    group_labels=None,
    alignment=None,
    metadata=None,
    selection_mask=None,
    label_providers=None,
    viewer=None,
):
    """Compatibility wrapper that parses and evaluates one Boolean expression.

    The labels ``#namespace:value#`` that plugins resolve come from ``label_providers`` when it is given. Otherwise,
    when ``viewer`` is given, the namespaces that viewer's plugins declare are used, so a command only passes its
    viewer and calls no other helper (the VR viewer's own Command_Engine re-exports this function but has no
    ``label_providers``). With neither there are no such labels.
    """
    if label_providers is None and viewer is not None:
        label_providers = _viewer_label_providers(viewer)
    expression = parse_selection_expression(expr)
    return evaluate_selection_expression(
        expression,
        viewer_to_aln,
        valid_indices,
        full_headers,
        cluster_labels,
        group_labels,
        alignment,
        metadata,
        selection_mask,
        label_providers,
    )

def show_status(viewer, message):
    """Show message, a Message or plain text, on the Viewer's console line.

    Every write to the line goes through here, because it is the one place
    command feedback is translated: the terminal and the command portal (MCP
    clients and the agent page) keep a Message's English text.

    A command the queue runs later than it was given does not take the line
    from a command being typed: its feedback goes to the status line above it.
    """
    job = _COMMAND_JOB.get()
    step = _STEP_RECORD.get()
    if step is not None:
        step['wrote'] = True
    if job is not None:
        job.showed = True
    if (job is not None and getattr(job, 'deferred', False) and getattr(viewer, 'console_mode', False)
            and hasattr(viewer, 'set_background_job_status')):
        # The queue keeps what its job showed here, so what it writes about the job later keeps it in view.
        job.status_feedback = message
        viewer.set_background_job_status(message)
        return
    viewer.console_text.text = display_text(message)


# --- A failure no command shown --------------------------------------------------
# A command that only reports its failure (command_failed) leaves the console line
# at whatever it showed before, such as the command being typed. The step a typed
# command or a queue job runs is therefore recorded: what it wrote with show_status,
# and the failure it reported last. When the step ends failed with nothing written,
# the failure is shown through show_status, so the usual routing and translation
# apply. Nothing here changes what command_failed reports to the command portal or
# what recorded_outcome yields.
_STEP_RECORD = ContextVar('command_step_record', default=None)

@contextmanager
def command_step(viewer, silent=False, typed_only=False):
    """Run the block as one step of a command: show its failure on the console line if it showed nothing.

    typed_only leaves out a command the command portal runs (MCP, Agent), which must not take the line
    from a command being typed; it is for the steps of a dispatch, which a portal command shares.
    """
    record = {'wrote': False, 'failure': None}
    parent = _STEP_RECORD.get()
    token = _STEP_RECORD.set(record)
    try:
        yield record
    finally:
        _STEP_RECORD.reset(token)
        if parent is not None and record['wrote']:
            parent['wrote'] = True
    if typed_only:
        from Viewer_Command_Portal import CURRENT
        if CURRENT.get() is not None:
            return
    if (record['failure'] is not None and not record['wrote'] and not silent
            and hasattr(viewer, 'console_text')):
        show_status(viewer, record['failure'])
        if parent is not None:
            parent['wrote'] = True
        if hasattr(viewer, 'update_console_background'):
            viewer.update_console_background()

def print_help(viewer, msg, *, terminal_msg=None, report_message=True):
    """Prints help/errors to CLI, and a notification or status to the viewer console."""
    from Viewer_Command_Portal import report
    if report_message:
        report(message=msg if terminal_msg is None else terminal_msg, viewer=viewer)
    print(f"\n{msg if terminal_msg is None else terminal_msg}")

    if hasattr(viewer, 'console_text'):
        # Display single-line status, errors, warnings, or help headers directly on the on-screen console
        shown = display_text(msg)
        first_line = shown.split('\n')[0] if '\n' in shown else shown
        show_status(viewer, first_line.strip())
        
        if hasattr(viewer, 'update_console_background'):
            viewer.update_console_background()


def execute_reset(viewer, targets):
    """Executes reset on the specified targets, and returns the reply's text.

    The reset command's own code lives in Core_Commands, which finds what can be
    reset in the modules of the commands that own it. This is the name the
    other commands call, and the one the VR viewer aliases, so it stays.
    """
    import Core_Commands
    return Core_Commands.execute_reset(viewer, targets)


def run_reset_shortcut(viewer, args, default_targets, *, command_name, allowed_targets=None):
    """Handle `<command> reset [subtargets]` by delegating directly to Core_Commands."""
    import Core_Commands
    return Core_Commands.run_reset_shortcut(
        viewer,
        args,
        default_targets,
        command_name=command_name,
        allowed_targets=allowed_targets,
    )


# Shared command dispatch and explicit outcome reporting.
# A typed command has no command-portal record to read its outcome from. A
# caller that needs it, such as a typed run script, wraps the dispatch in
# recorded_outcome(); the outcome is kept as the portal's records keep theirs:
# the latest status reported, except that a failure or cancellation stays.
_RECORDED_OUTCOME = ContextVar('recorded_command_outcome', default=None)

@contextmanager
def recorded_outcome():
    """Yield a dict whose 'status' is the outcome the commands run inside the block reported, or None."""
    outcome = {'status': None}
    token = _RECORDED_OUTCOME.set(outcome)
    try:
        yield outcome
    finally:
        _RECORDED_OUTCOME.reset(token)

def _record_outcome(status):
    outcome = _RECORDED_OUTCOME.get()
    if outcome is not None and outcome['status'] not in {'failed', 'cancelled'}:
        outcome['status'] = status

def command_succeeded(viewer, message=None, artifact=None):
    from Viewer_Command_Portal import report
    _record_outcome('succeeded')
    report('succeeded', message, artifact, viewer)

def command_failed(viewer, message):
    from Viewer_Command_Portal import report
    _record_outcome('failed')
    step = _STEP_RECORD.get()
    if step is not None:
        step['failure'] = message
    report('failed', str(message), viewer=viewer)

def command_cancelled(viewer, message):
    from Viewer_Command_Portal import report
    _record_outcome('cancelled')
    report('cancelled', str(message), viewer=viewer)

def script_command(line):
    """The command a command-script line holds, or None for a blank or comment line.

    A line whose first non-space character is '#' is a comment, and so is the
    text from a '//' that starts the line or follows whitespace. A '//' inside
    a word, as in meta C://data/x.csv or "a//b", is part of the command.
    """
    if line.lstrip().startswith('#'):
        return None
    return _without_comment(line).strip() or None

def _without_comment(line):
    """line without the comment that a '//' starts, at the line's start or after whitespace."""
    comment = re.search(r'(?:^|\s)//', line)
    return line[:comment.start()] if comment else line

# --- A command over several lines ----------------------------------------------
# A line whose last non-whitespace character is a backslash that follows
# whitespace, or is the whole line, goes on at the next line: the backslash and
# the line break become one space. A backslash anywhere else is part of the text,
# as in the path C:\data\x.fasta (and C:\folder\ at a line's end), "a\b",
# {key=a\b}, #label# and @file@. This is the same wherever commands are typed
# or read from a script, and it names no command.

def continued_text(line):
    """What a line holds before its continuing backslash, or None when the line doesn't continue.

    The backslash must be the last non-whitespace character, and follow
    whitespace or be the whole line; spaces and tabs may follow it. The text is
    returned without the whitespace before the backslash, so a lone backslash
    gives ''.
    """
    text = line.rstrip()
    if not text.endswith('\\'):
        return None
    before = text[:-1]
    if before and not before[-1].isspace():
        return None
    return before.rstrip()

class ScriptContinuationError(ValueError):
    """A command script's last line continues, so its command has no rest; args[0] is the Message."""

def script_command_lines(lines):
    """The commands a command script's lines hold, each continued command's lines joined.

    lines are the physical lines of a script, with or without their line
    breaks. A line that continues (continued_text) is joined with the next line
    by one space, whatever the next line holds: the line after a continuation is
    command text even when it starts with '#', as a #label# does, and when it
    is blank the command ends there. '//' comments are removed from each
    physical line first, as script_command does, and a line whose first
    non-space character is '#' is a comment as a whole, so a comment line that
    ends in a backslash does not continue. Blank and comment lines hold no
    command, and a nested run line is left to the caller.

    A script whose last line continues has no rest for that command: the whole
    script is refused with ScriptContinuationError, which names the line, before
    any command runs.
    """
    commands = []
    pieces = []         # what the command in progress holds, before each of its continuations
    continued_on = None  # the line number of the latest continuation, or None
    for number, line in enumerate(lines, 1):
        if continued_on is None and line.lstrip().startswith('#'):
            continue
        text = _without_comment(line)
        before = continued_text(text)
        if before is not None:
            pieces.append(before)
            continued_on = number
            continue
        pieces.append(text)
        command = ' '.join(piece for piece in map(str.strip, pieces) if piece)
        pieces, continued_on = [], None
        if command:
            commands.append(command)
    if continued_on is not None:
        raise ScriptContinuationError(Message(
            "Error: Line {line} of the script ends with a backslash, but no line follows it for the command to continue on. None were run.",
            line=continued_on,
        ))
    return commands

def continued_command_line(text):
    """The command line as it stays open when Enter is pressed on text that continues, or None when it doesn't.

    The backslash goes and the text keeps one space after it, so the rest is
    typed straight on.
    """
    before = continued_text(text)
    if before is None:
        return None
    return before + ' ' if before else ''

def pasted_command_text(text):
    """Pasted text as the command line takes it, on one line.

    Each line break becomes a space and carriage returns go. A continuation
    that ends a pasted line goes with its break, and the next line's leading
    whitespace with it, so a continued command pastes as one clean command. A
    continuation at the very end of the text stays: Enter handles it.
    """
    lines = text.replace('\r\n', '\n').split('\n')
    pasted = []
    after_continuation = False
    for number, line in enumerate(lines):
        if after_continuation:
            line = line.lstrip()
        before = None if number == len(lines) - 1 else continued_text(line)
        if before is not None:
            pasted.append(before + ' ' if before else '')
        else:
            pasted.append(line if number == len(lines) - 1 else line + ' ')
        after_continuation = before is not None
    return ''.join(pasted).replace('\r', '')

def command_artifact(viewer, path):
    from Viewer_Command_Portal import report
    report(artifact=path, viewer=viewer)

# --- Which commands wait their turn --------------------------------------------
# A Viewer with a command queue (Command_Queue) runs the commands that read or
# change the network one at a time, in the order they were given; each runs on
# the network as the commands before it left it. The commands that read nothing
# a waiting command would change, or act on the commands that wait (the camera,
# the job and stop commands, the pages, undo typed by hand), run at once. Which
# they are is not decided here: each command's module says so, and one that says
# nothing waits its turn (Command_Declarations). Only the help words and
# --register-only run at once for every command, so they are the engine's.
INSTANT = 'instant'
ORDERED = 'ordered'
_HELP_WORDS = frozenset({'help', '-h', '--help', '-?'})

# Where the command being dispatched comes from: 'typed' at the Viewer's command
# line, 'script' for the lines of a script typed there (run), 'portal' for the
# command portal (MCP and the Agent page), which binds an execution context.
_COMMAND_SOURCE = ContextVar('command_source', default='typed')


@contextmanager
def typed_script():
    """Dispatch the commands of a script typed at the command line inside this block."""
    token = _COMMAND_SOURCE.set('script')
    try:
        yield
    finally:
        _COMMAND_SOURCE.reset(token)


def command_source():
    """'portal', 'script' or 'typed': where the command being dispatched comes from."""
    from Viewer_Command_Portal import CURRENT
    return 'portal' if CURRENT.get() is not None else _COMMAND_SOURCE.get()


def queue_kind(command_name, args, source='typed', module=None):
    """INSTANT for a command that runs at once, ORDERED for one that waits its turn.

    The help words and --register-only run at once for every command. For the
    rest the command's module decides (Command_Declarations.queue_kind): the
    one the caller has just loaded, or the one the name gives.
    """
    import Command_Declarations
    first = args[0].lower() if args else ''
    if first in _HELP_WORDS or first == '--register-only':
        return INSTANT
    return Command_Declarations.queue_kind(command_name, args, source, module)


def execute_command(viewer, cmd_str, record_history=True, silent=False):
    from Viewer_Command_Portal import CURRENT, bind
    from PySide6 import QtCore
    if getattr(viewer, '_command_dispatch_active', False):
        # Event processing may reenter manual command dispatch. Defer that input.
        def deferred_manual():
            with bind(None):
                execute_command(viewer, cmd_str, record_history, silent)
        QtCore.QTimer.singleShot(20, deferred_manual)
        return
    context = CURRENT.get()
    if context is not None:
        # A command the portal runs (MCP, an Agent reply, a script they run) may have been generated by a
        # model, so it cannot start another model request. Which commands do is declared by their modules.
        import Command_Declarations
        words = str(cmd_str).split()
        if words and Command_Declarations.starts_model_request(words[0].lower(), words[1:]):
            command_failed(viewer, 'Model-generated agent commands cannot start another model request.')
            return
    viewer._command_dispatch_active = True
    try:
        _dispatch_user_command(viewer, cmd_str, record_history, silent)
    finally:
        viewer._command_dispatch_active = False

def load_command_module(viewer, command_name):
    """The built-in core command or plugin module for ``command_name``, freshly loaded as a dispatch loads it.

    Precedence:
      1. Active override directories ahead of ``src/commands`` (e.g. ``opt_vr/src/commands``).
      2. Built-in core commands in ``Core_Commands`` (no ``importlib.reload`` overhead, cannot be shadowed
         by drop-in plugins in ``src/commands``).
      3. Plugin modules ``commands.<name>``, reloaded when not held by a waiting command in the queue.

    Raises ModuleNotFoundError for a name that is no command module. The dispatch loads the module it runs
    this way, and so does a command that shows another command's help.
    """
    import importlib
    import Command_Declarations
    if not Command_Declarations._has_override_module(command_name):
        import Core_Commands
        core = Core_Commands.get_command(command_name)
        if core is not None:
            return core
    module = importlib.import_module(f"commands.{command_name}")
    queue = getattr(viewer, 'command_queue', None)
    if getattr(module, "__spec__", None) is not None and not (
            queue is not None and queue.uses_module(command_name)):
        importlib.reload(module)
    return module

def _dispatch_user_command(viewer, cmd_str, record_history=True, silent=False):
    import os
    cmd_str = cmd_str.strip()
    if not cmd_str:
        command_failed(viewer, "Empty command")
        return

    # --- 0. FILE-BACKED HISTORY ---
    # Only record if it's different from the very last command typed
    if record_history:
        if not viewer.command_history or viewer.command_history[-1] != cmd_str:
            viewer.command_history.append(cmd_str)
            try:
                os.makedirs(os.path.dirname(viewer.history_file), exist_ok=True)
                with open(viewer.history_file, "a", encoding="utf-8") as f:
                    f.write(cmd_str + "\n")

                # Truncate if file exceeds 1 MB (1,048,576 bytes)
                if os.path.getsize(viewer.history_file) > 1048576:
                    # Keep latest ~2000 lines (safely under 1MB limit for string paths)
                    viewer.command_history = viewer.command_history[-2000:]
                    with open(viewer.history_file, "w", encoding="utf-8") as f:
                        for line in viewer.command_history:
                            f.write(line + "\n")
            except Exception as e:
                print(f"Warning: Failed to save history to {viewer.history_file} ({e})")

    # --- 3. PARSE COMMAND ---
    parts = cmd_str.split()
    if not parts: return

    # An alias a command declares is the command (Command_Declarations.canonical_command); the history above kept
    # what was typed, the queue, the status line and the module are the command's.
    import Command_Declarations
    command_name = Command_Declarations.canonical_command(parts[0])
    args = parts[1:]

    # --- 6. DYNAMIC EXTERNAL COMMANDS ---
    queue = getattr(viewer, 'command_queue', None)
    try:
        module = load_command_module(viewer, command_name)

        if not hasattr(module, 'run'):
            command_failed(viewer, f"No run entry point in {command_name}")
            # Like an unknown command, this reaches the Console and the log, not only the status line.
            print(f"Error: No run entry point in {command_name}")
            if not silent and hasattr(viewer, 'console_text'):
                show_status(viewer, Message("Error: No 'run' in {command}", command=command_name))
            if not silent and hasattr(viewer, 'update_console_background'):
                viewer.update_console_background()
        elif queue is not None and queue_kind(command_name, args, command_source(), module) == ORDERED:
            # It runs in its turn, after the commands given before it (Command_Queue).
            with command_step(viewer, silent, typed_only=True):
                queue.dispatch(module, command_name, args, cmd_str, source=command_source(), silent=silent)
        else:
            with command_step(viewer, silent, typed_only=True):
                _run_module(viewer, module, command_name, args, silent)

    except ModuleNotFoundError as error:
        _report_module_not_found(viewer, command_name, error, silent)
    except Exception as e:
        _report_command_error(viewer, e, silent)
    finally:
        _refresh_info_card(viewer)


def _run_module(viewer, module, command_name, args, silent=False):
    from vispy import app
    if not silent and hasattr(viewer, 'console_text'):
        job = _COMMAND_JOB.get()
        showed = job is not None and job.showed
        show_status(viewer, Message("Running {command}...", command=command_name))
        # The engine's own text: it does not stand for anything the command showed.
        step = _STEP_RECORD.get()
        if step is not None:
            step['wrote'] = False
        if job is not None:
            job.showed = showed
    if not silent and hasattr(viewer, 'update_console_background'):
        viewer.update_console_background()
    if hasattr(app, 'process_events'):
        app.process_events()
    module.run(viewer, args)
    if not silent and hasattr(viewer, 'update_console_background'):
        viewer.update_console_background()
    # Broadcast a complete browser state, including metadata shape.
    viewer.broadcast_metadata_state()


def run_command_module(viewer, module, command_name, args, silent=False):
    """Run a command module's run(viewer, args) now, on the GUI thread, as a typed command runs.

    What it raises is reported as the command's failure, and the info card is
    refreshed afterwards. The command queue runs a waiting command this way when
    its turn comes.
    """
    try:
        _run_module(viewer, module, command_name, args, silent)
    except ModuleNotFoundError as error:
        _report_module_not_found(viewer, command_name, error, silent)
    except Exception as e:
        _report_command_error(viewer, e, silent)
    finally:
        _refresh_info_card(viewer)


def _report_module_not_found(viewer, command_name, error, silent):
    unknown = error.name == f"commands.{command_name}"
    failure = f"Unknown command: {command_name}" if unknown else f"Command dependency unavailable: {error.name}"
    command_failed(viewer, failure)
    if not silent and hasattr(viewer, 'console_text'):
        show_status(viewer, Message("Unknown command: {command}", command=command_name))
    if not silent and hasattr(viewer, 'update_console_background'):
        viewer.update_console_background()
    # The failure line goes to the Console and the log, where "Error:" makes it red. Like the print in
    # _report_command_error it does not depend on silent, which only keeps the status line quiet.
    print(f"Error: {failure}. Type help for the list of commands." if unknown else f"Error: {failure}")


def _report_command_error(viewer, e, silent):
    command_failed(viewer, str(e))
    if not silent and hasattr(viewer, 'console_text'):
        show_status(viewer, Message("Error: {error}", error=e))
    if not silent and hasattr(viewer, 'update_console_background'):
        viewer.update_console_background()
    print(f"Command Error: {e}")
    import traceback
    traceback.print_exc()


def _refresh_info_card(viewer):
    # Whatever the command did, however it ended, the info card shows the session as it now is (a
    # command can change a file it lists, as alignment does). Nothing happens while the card is closed.
    refresh_card = getattr(viewer, '_refresh_session_card', None)
    if refresh_card is not None:
        try:
            refresh_card()
        except Exception as error:
            print(f"Warning: the info card could not be refreshed ({error})")
