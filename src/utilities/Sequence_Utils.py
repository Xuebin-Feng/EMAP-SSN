# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Consolidated sequence sanitization, FASTA cleaning, MSA validation, and position parsing."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import fnmatch
import os
import re
import sys

from utilities.Localization import Message
from utilities.Output_Names import new_partial_file
from utilities.Terminal_Colors import AMBER, print_coloured

# =====================================================================
# 1. Lexical Rules for Alignment-Position Arguments
# =====================================================================

POSITION_MAGNITUDE_PATTERN = r"\d+(?:\.\d+)?"
NONNEGATIVE_POSITION_PATTERN = rf"\+?{POSITION_MAGNITUDE_PATTERN}"
DISPLAYED_POSITION_ATOM_PATTERN = (
    rf"(?:{NONNEGATIVE_POSITION_PATTERN}|\(-{POSITION_MAGNITUDE_PATTERN}\))"
)

_NONNEGATIVE_POSITION_RE = re.compile(rf"^{NONNEGATIVE_POSITION_PATTERN}$")
_PARENTHESIZED_NEGATIVE_POSITION_RE = re.compile(
    rf"^\(-({POSITION_MAGNITUDE_PATTERN})\)$"
)
_BARE_NEGATIVE_POSITION_RE = re.compile(
    rf"(?<![\w.()])(-{POSITION_MAGNITUDE_PATTERN})(?![\d.])"
)


def reject_bare_negative_positions(value):
    """Reject the first bare negative position found in a position argument.

    The ValueError holds a Message: str(error) is English, and a window shows
    it translated.
    """
    text = str(value).strip()
    match = _BARE_NEGATIVE_POSITION_RE.search(text)
    if match:
        position = match.group(1)
        raise ValueError(Message(
            "Negative position '{position}' must be written as '({position})'. "
            "Parentheses are required around negative positions.",
            position=position,
        ))


# The dash of a range, with or without spaces around it. It sits between two
# items, so the dash inside a parenthesised negative, as in (-3), is not one.
_RANGE_DASH_RE = re.compile(r"(?<=[\w)])\s*-\s*(?=[\w(+])")


def split_position_list(position_spec):
    """Split a bracketed position list into its items, each a position or a range.

    The brackets may be left off, and spaces just inside them are ignored. A
    list that holds a comma is comma-separated, with spaces around its items
    and commas ignored: [1, 5, 9-12]. Any other list is space-separated:
    [1 5 9-12]. The two forms are never mixed, so an item of a comma-separated
    list that still holds a space is refused. The spaces around a range's dash
    belong to the range, as in [9 - 12] and [1 9 - 12], and a bare negative
    such as [1 -5] is refused as it always was.

    The items come back as written, apart from those spaces, for the caller to
    read as positions. A ValueError holds a Message, as reject_bare_negative_positions
    does, and nothing is returned for a list that is refused.
    """
    text = str(position_spec).strip()
    if text.startswith('[') and text.endswith(']'):
        text = text[1:-1]

    reject_bare_negative_positions(text)
    text = _RANGE_DASH_RE.sub("-", text.strip())

    if ',' not in text:
        return text.split()

    items = [item.strip() for item in text.split(',')]
    for item in items:
        if any(character.isspace() for character in item):
            raise ValueError(Message(
                "Separate positions with commas or with spaces, not both: '{item}' has a "
                "space inside a comma-separated list. Write [1,5,9-12] or [1 5 9-12].",
                item=item,
            ))
    return [item for item in items if item]


def rejoin_split_brackets(args):
    """Join the tokens of a bracketed argument that spaces split, e.g. "[1," "5]".

    A command line is split at its spaces, so a position list written with
    spaces arrives as several tokens, and a number among them would be read as
    an argument of its own. Tokens whose brackets never balance are returned
    as they were.
    """
    rejoined = []
    pending = []
    in_bracket = False

    for arg in args:
        if '[' in arg and not in_bracket:
            if arg.count('[') > arg.count(']'):
                in_bracket = True
                pending.append(arg)
            else:
                rejoined.append(arg)
        elif in_bracket:
            pending.append(arg)
            if ']' in arg:
                joined = " ".join(pending)
                if joined.count('[') <= joined.count(']'):
                    rejoined.append(joined)
                    pending = []
                    in_bracket = False
        else:
            rejoined.append(arg)

    rejoined.extend(pending)
    return rejoined


def normalize_displayed_position_atom(value, *, allow_end=False):
    """Return the alignment-label form of one user-facing position atom.

    An invalid atom raises ValueError holding a Message, as
    reject_bare_negative_positions does.
    """
    text = str(value).strip()
    upper_text = text.upper()
    if allow_end and upper_text in {"E", "END"}:
        return upper_text

    reject_bare_negative_positions(text)

    negative_match = _PARENTHESIZED_NEGATIVE_POSITION_RE.fullmatch(text)
    if negative_match:
        return f"-{negative_match.group(1)}"
    if _NONNEGATIVE_POSITION_RE.fullmatch(text):
        return text.removeprefix('+')

    if allow_end:
        raise ValueError(Message(
            "Invalid position label '{value}'; expected a non-negative integer or insertion "
            "label, E, or END, or a negative position enclosed in parentheses.",
            value=value,
        ))
    raise ValueError(Message(
        "Invalid position label '{value}'; expected a non-negative integer or insertion "
        "label, or a negative position enclosed in parentheses.",
        value=value,
    ))


def format_alignment_offset_display(alignment, configured_offset):
    """Format the active offset or mark the configured offset as inactive."""
    if alignment is not None and getattr(alignment, "has_reference", False):
        return str(getattr(alignment, "offset", 0))
    return f"{configured_offset} (inactive)"


def sort_alignment_labels(labels):
    """Sort integer and insertion-style alignment labels numerically."""

    def label_key(label):
        try:
            parts = str(label).split(".")
            major = int(parts[0])
            minor = int(parts[1]) if len(parts) > 1 else 0
            return major, minor
        except (TypeError, ValueError):
            return 0, 0

    return sorted(labels, key=label_key)


# =====================================================================
# 2. FASTA Sanitization, Deduplication & Normalization
# =====================================================================

VALID_RESIDUE_CODES = "ACDEFGHIKLMNPQRSTVWYBZJXUO"
RESIDUE_BOUNDARY_PATTERN = re.compile(
    rf"[{VALID_RESIDUE_CODES}].*[{VALID_RESIDUE_CODES}]|[{VALID_RESIDUE_CODES}]"
)
INVALID_RESIDUE_PATTERN = re.compile(rf"[^{VALID_RESIDUE_CODES}]")

# The three-letter names of the twenty amino acids, and selenomethionine, which stands for M.
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
}
STANDARD_LETTERS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def read_fasta(file_path):
    """Read a FASTA file into ordered header and sequence lists."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"FASTA file not found: {file_path}")

    headers = []
    sequences = []
    current_header = None
    current_sequence = []

    with open(file_path, "r", encoding="utf-8-sig") as fasta_file:
        for line in fasta_file:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if current_header is not None:
                    headers.append(current_header)
                    sequences.append("".join(current_sequence))
                current_header = line[1:]
                current_sequence = []
            else:
                current_sequence.append(line)

        if current_header is not None:
            headers.append(current_header)
            sequences.append("".join(current_sequence))

    return headers, sequences


def write_fasta_atomic(file_path, headers, sequences):
    """Atomically write canonical FASTA records as UTF-8 with LF newlines."""
    if len(headers) != len(sequences):
        raise ValueError("FASTA header and sequence counts do not match.")

    output_path = os.path.abspath(file_path)
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    temporary_path = None
    try:
        temporary_path = new_partial_file(output_dir, f".{os.path.basename(output_path)}.", ".tmp")
        with open(temporary_path, "w", encoding="utf-8", newline="\n") as temporary_file:
            for header, sequence in zip(headers, sequences):
                temporary_file.write(f">{header}\n{sequence}\n")

        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)

    return output_path


def sanitize_header(header):
    """Apply the canonical SSN header character and whitespace rules."""
    safe_header = header.translate(str.maketrans("[]{}", "()()"))
    safe_header = re.sub(r'[?*"#%@$/\\]', "_", safe_header)
    safe_header = re.sub(r"\s+", " ", safe_header).strip()
    safe_header = safe_header.replace(" ", "_")
    safe_header = re.sub(r"_+", "_", safe_header)
    return safe_header, safe_header != header


def simplify_node_label(header):
    """Return a compact accession or first-token label for a FASTA header."""
    match = re.search(
        r"\b([A-Z]{2}_\d+(?:\.\d+)?|[A-Z]{3}\d{5,7}(?:\.\d+)?)\b",
        header,
    )
    if match:
        return match.group(1)

    marker = "|gb|"
    if marker in header:
        try:
            return header.split(marker)[1].split("|")[0]
        except IndexError:
            pass

    return header.split()[0] if header else ""


# Canonical SSN headers (sanitize_header) hold no whitespace and none of the
# wildcard characters * ? [ ]: whitespace becomes `_`, so an identifier such as
# `WP_0123.1` is followed by `_` or by a `|` field separator.
_HEADER_SEGMENT_DELIMITER = re.compile(r"[_|]")


def header_identifiers(header):
    """Names a header answers to: its leading segments ending at `_` or `|`, and itself."""
    header_lower = header.lower()
    prefixes = [
        header_lower[:match.start()]
        for match in _HEADER_SEGMENT_DELIMITER.finditer(header_lower)
    ]
    return prefixes + [header_lower]


def reference_header_matches(candidates, target):
    """Every header TARGET names at its most exact tier, in CANDIDATES order.

    The tiers are the whole header, then a leading identifier, then a substring
    or a wildcard. `E1_RA` names the header `E1_RA` even when `E1_RA_variant`,
    which has `E1_RA` as its leading identifier, comes first. `WP_0123.1` names
    `WP_0123.1_protein_A` exactly and is only a substring of
    `WP_0123.10_protein_B`, so a versioned accession resolves to its own
    sequence. Wildcards match the whole header or any leading segment, which
    lets `*.1` select a version suffix.
    """
    target_lower = str(target).lower()
    identifiers = {header: header_identifiers(header) for header in candidates}
    return (
        [header for header in identifiers if header.lower() == target_lower]
        or [header for header, names in identifiers.items() if target_lower in names]
        or [
            header
            for header, names in identifiers.items()
            if target_lower in header.lower()
            or any(fnmatch.fnmatchcase(name, target_lower) for name in names)
        ]
    )


def pick_reference_header(candidates, target):
    """Choose the header TARGET names, or None when none does.

    The first of `reference_header_matches` is used; when several headers
    qualify at that tier, a warning names the one chosen.
    """
    matches = reference_header_matches(candidates, target)
    if len(matches) > 1:
        print(f"Warning: Multiple matches found for '{target}'. Using '{matches[0]}'.")
    return matches[0] if matches else None


def sanitize_sequence(seq):
    """Uppercase a sequence, trim terminal artifacts, and mask internal ones."""
    upper_seq = seq.upper()
    match = RESIDUE_BOUNDARY_PATTERN.search(upper_seq)

    if not match:
        return "", upper_seq, []

    core_seq = match.group(0)
    stripped_chars = upper_seq[:match.start()] + upper_seq[match.end():]
    invalid_internal_chars = INVALID_RESIDUE_PATTERN.findall(core_seq)
    final_seq = INVALID_RESIDUE_PATTERN.sub("X", core_seq)
    return final_seq, stripped_chars, invalid_internal_chars


def select_preferred_header(current_headers):
    """Select the longest header and report true duplicate-header counts."""
    header_counts = Counter(current_headers)
    unique_headers = list(header_counts)
    duplicate_headers = {
        header for header, count in header_counts.items() if count > 1
    }
    duplicates_count = sum(count - 1 for count in header_counts.values())

    if len(unique_headers) > 1:
        best_header = sorted(
            unique_headers,
            key=lambda value: (-len(value), value),
        )[0]
        discarded_headers = sorted(
            (header for header in unique_headers if header != best_header),
            key=lambda value: (-len(value), value),
        )
    else:
        best_header = unique_headers[0]
        discarded_headers = []

    return best_header, discarded_headers, duplicate_headers, duplicates_count


def allocate_unique_headers(header_to_seqs):
    """Allocate globally unique output headers without replacing existing names."""
    reserved_headers = set(header_to_seqs)
    used_headers = set()
    assigned_by_header = {}

    for header, unique_seqs in header_to_seqs.items():
        if len(unique_seqs) == 1:
            assigned_headers = [header]
        else:
            assigned_headers = []
            suffix = 1
            separator = "" if header.endswith("_") else "_"
            for _ in unique_seqs:
                candidate = f"{header}{separator}{suffix}"
                while candidate in reserved_headers or candidate in used_headers:
                    suffix += 1
                    candidate = f"{header}{separator}{suffix}"
                assigned_headers.append(candidate)
                suffix += 1

        for assigned_header in assigned_headers:
            if assigned_header in used_headers:
                raise RuntimeError(
                    f"Unable to allocate a unique FASTA header for '{header}'."
                )
            used_headers.add(assigned_header)

        assigned_by_header[header] = assigned_headers

    return assigned_by_header


def sanitize_fasta_records(headers, sequences):
    """Sanitize and deduplicate FASTA records without header or length filtering."""
    if len(headers) != len(sequences):
        raise ValueError("FASTA header and sequence counts do not match.")

    stats = {
        "original_records": len(headers),
        "final_records": 0,
        "headers_modified": 0,
        "sequences_modified": 0,
        "empty_sequences_removed": 0,
        "exact_duplicates_removed": 0,
        "different_headers_merged": 0,
        "headers_renamed": 0,
        "changed": False,
    }

    seq_to_headers = {}
    for header, seq in zip(headers, sequences):
        safe_header, header_modified = sanitize_header(header)
        cleaned_seq, _, _ = sanitize_sequence(seq)

        if header_modified:
            stats["headers_modified"] += 1
        if cleaned_seq != seq:
            stats["sequences_modified"] += 1

        if cleaned_seq:
            seq_to_headers.setdefault(cleaned_seq, []).append(safe_header)
        else:
            stats["empty_sequences_removed"] += 1

    header_to_seqs = {}
    for seq, current_headers in seq_to_headers.items():
        (
            best_header,
            discarded_headers,
            _,
            duplicates_count,
        ) = select_preferred_header(current_headers)

        stats["exact_duplicates_removed"] += duplicates_count
        stats["different_headers_merged"] += len(discarded_headers)
        header_to_seqs.setdefault(best_header, []).append(seq)

    assigned_headers_by_base = allocate_unique_headers(header_to_seqs)
    clean_headers = []
    clean_sequences = []

    for header, unique_seqs in header_to_seqs.items():
        assigned_headers = assigned_headers_by_base[header]
        if len(unique_seqs) > 1:
            stats["headers_renamed"] += len(unique_seqs)

        clean_headers.extend(assigned_headers)
        clean_sequences.extend(unique_seqs)

    if len(clean_headers) != len(set(clean_headers)):
        raise RuntimeError("FASTA sanitization produced duplicate output headers.")

    stats["final_records"] = len(clean_headers)
    stats["changed"] = any(
        stats[key]
        for key in (
            "headers_modified",
            "sequences_modified",
            "empty_sequences_removed",
            "exact_duplicates_removed",
            "different_headers_merged",
            "headers_renamed",
        )
    ) or stats["final_records"] != stats["original_records"]

    return clean_headers, clean_sequences, stats


def print_sanitization_result(stats):
    """Print a compact result only when sanitization changed the FASTA records."""
    if not stats["changed"]:
        return False

    print("\nFASTA sanitization result:")
    print(f"  Original records:          {stats['original_records']}")
    print(f"  Final records:             {stats['final_records']}")

    labels = (
        ("headers_modified", "Headers modified"),
        ("sequences_modified", "Sequences modified"),
        ("empty_sequences_removed", "Empty sequences removed"),
        ("exact_duplicates_removed", "Exact duplicates removed"),
        ("different_headers_merged", "Different headers merged"),
        ("headers_renamed", "Headers renamed"),
    )
    for key, label in labels:
        if stats[key]:
            print(f"  {label + ':':<27} {stats[key]}")

    return True


def load_sanitized_fasta(file_path, *, report=True):
    """Read, sanitize, optionally report, and return one FASTA record set."""
    headers, sequences = read_fasta(file_path)
    clean_headers, clean_sequences, stats = sanitize_fasta_records(
        headers,
        sequences,
    )
    if report:
        print_sanitization_result(stats)
    return clean_headers, clean_sequences, stats


# Average isotopic masses of the free amino acids (IUPAC).  One water molecule
# is released per peptide bond, so a polypeptide mass is the sum of the residue
# masses (free mass less one water) plus a single water.
_WATER_MASS = 18.0153
_FREE_AMINO_ACID_MASS = {
    "A": 89.0932, "C": 121.1582, "D": 133.1027, "E": 147.1293, "F": 165.1891,
    "G": 75.0666, "H": 155.1546, "I": 131.1729, "K": 146.1876, "L": 131.1729,
    "M": 149.2113, "N": 132.1179, "O": 255.3134, "P": 115.1305, "Q": 146.1445,
    "R": 174.2010, "S": 105.0926, "T": 119.1192, "U": 168.0532, "V": 117.1463,
    "W": 204.2252, "Y": 181.1885,
}

# Kyte-Doolittle hydropathy, the scale averaged by the GRAVY index.  No value is
# published for selenocysteine or pyrrolysine, so those stay unscored.
_HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Bjellqvist pKa values, matching the isoelectric points reported by ExPASy
# ProtParam.  Both termini carry residue-specific values where they are defined.
_POSITIVE_PKA = {"K": 10.0, "R": 12.0, "H": 5.98}
_NEGATIVE_PKA = {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
_NTERM_PKA = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}
_CTERM_PKA = {"D": 4.55, "E": 4.75}
_DEFAULT_NTERM_PKA = 7.5
_DEFAULT_CTERM_PKA = 3.55

# The bisection bracket spans the theoretical extremes of the Bjellqvist scale:
# an all-aspartate chain below, an all-arginine chain above.  Seventeen halvings
# narrow that bracket to under 0.0001 pH units.
_PI_MINIMUM = 4.05
_PI_MAXIMUM = 12.0
_PI_ITERATIONS = 17

# Ambiguity codes resolve to the mean of the residues they stand for.  Anything
# still unresolved carries an average mass, no charge, and no hydropathy.
_AMBIGUOUS_RESIDUES = {"B": ("D", "N"), "Z": ("E", "Q"), "J": ("L", "I")}
_HALF_AMBIGUOUS_CHARGE = {"D": "B", "E": "Z"}


def _residue_index(residue):
    return ord(residue) - ord("A")


def _residue_vector(values, default=0.0):
    """Spread a residue-keyed table across one 26-slot lookup vector."""
    import numpy as np

    vector = np.full(26, float(default), dtype=np.float64)
    for residue, value in values.items():
        vector[_residue_index(residue)] = value
    return vector


def _mass_vector():
    residue_mass = {
        residue: mass - _WATER_MASS
        for residue, mass in _FREE_AMINO_ACID_MASS.items()
    }
    standard = [residue_mass[residue] for residue in _HYDROPATHY]
    for code, candidates in _AMBIGUOUS_RESIDUES.items():
        residue_mass[code] = sum(residue_mass[r] for r in candidates) / len(candidates)
    residue_mass["X"] = sum(standard) / len(standard)
    return _residue_vector(residue_mass)


def _hydropathy_vectors():
    hydropathy = dict(_HYDROPATHY)
    for code, candidates in _AMBIGUOUS_RESIDUES.items():
        hydropathy[code] = sum(_HYDROPATHY[r] for r in candidates) / len(candidates)
    scored = {residue: 1.0 for residue in hydropathy}
    return _residue_vector(hydropathy), _residue_vector(scored)


def _residue_counts(full_headers, sequences):
    """Tabulate residue counts and both terminal residues for every node."""
    import numpy as np

    node_count = len(full_headers)
    counts = np.zeros((node_count, 26), dtype=np.int32)
    first_residue = np.zeros(node_count, dtype=np.intp)
    last_residue = np.zeros(node_count, dtype=np.intp)
    for index, header in enumerate(full_headers):
        try:
            sequence = sequences[header]
        except KeyError:
            raise ValueError(
                f"Network node header '{header}' has no sanitized FASTA record."
            ) from None
        residues = np.frombuffer(
            sequence.encode("utf-8"), dtype=np.uint8
        ).astype(np.int16) - ord("A")
        if residues.size == 0 or residues.min() < 0 or residues.max() > 25:
            raise ValueError(
                f"Sequence for '{header}' is empty or holds a non-residue character."
            )
        counts[index] = np.bincount(residues, minlength=26)
        first_residue[index] = residues[0]
        last_residue[index] = residues[-1]
    return counts, first_residue, last_residue


def _isoelectric_points(counts, first_residue, last_residue):
    """Bisect the Bjellqvist titration curve for every node at once."""
    import numpy as np

    node_count = counts.shape[0]
    ones = np.ones(node_count, dtype=np.float64)
    nterm_pka = _residue_vector(_NTERM_PKA, _DEFAULT_NTERM_PKA)[first_residue]
    cterm_pka = _residue_vector(_CTERM_PKA, _DEFAULT_CTERM_PKA)[last_residue]

    positive = [
        (counts[:, _residue_index(residue)].astype(np.float64), np.float64(pka))
        for residue, pka in _POSITIVE_PKA.items()
    ]
    positive.append((ones, nterm_pka))

    negative = []
    for residue, pka in _NEGATIVE_PKA.items():
        column = counts[:, _residue_index(residue)].astype(np.float64)
        ambiguous = _HALF_AMBIGUOUS_CHARGE.get(residue)
        if ambiguous is not None:
            column = column + 0.5 * counts[:, _residue_index(ambiguous)]
        negative.append((column, np.float64(pka)))
    negative.append((ones, cterm_pka))

    low = np.full(node_count, _PI_MINIMUM, dtype=np.float64)
    high = np.full(node_count, _PI_MAXIMUM, dtype=np.float64)
    ph = (low + high) / 2.0
    for _ in range(_PI_ITERATIONS):
        charge = sum(n / (10.0 ** (ph - pka) + 1.0) for n, pka in positive)
        charge -= sum(n / (10.0 ** (pka - ph) + 1.0) for n, pka in negative)
        rising = charge > 0.0
        low = np.where(rising, ph, low)
        high = np.where(rising, high, ph)
        ph = (low + high) / 2.0
    return ph


def derive_node_metadata(full_headers, records):
    """Derive the initial per-node metadata columns from sanitized FASTA records."""
    import numpy as np

    sequences = dict(records)
    if len(sequences) != len(records):
        raise ValueError("Sanitized FASTA records contain duplicate headers.")

    counts, first_residue, last_residue = _residue_counts(full_headers, sequences)
    hydropathy_vector, hydropathy_mask = _hydropathy_vectors()
    lengths = counts.sum(axis=1).astype(np.float64)
    masses = counts @ _mass_vector() + _WATER_MASS
    scored = counts @ hydropathy_mask
    gravy = np.divide(
        counts @ hydropathy_vector,
        scored,
        out=np.full(len(full_headers), np.nan),
        where=scored > 0,
    )
    return {
        "Length": {"type": "number", "values": lengths},
        "kDa": {"type": "number", "values": masses / 1000.0},
        "pI": {
            "type": "number",
            "values": _isoelectric_points(counts, first_residue, last_residue),
        },
        "GRAVY": {"type": "number", "values": gravy},
    }


# =====================================================================
# 3. Position-Preserving Multiple Sequence Alignment (MSA) Sanitization
# =====================================================================

GAP_CODES = frozenset({"-", "."})
VALID_RESIDUES = frozenset(VALID_RESIDUE_CODES)

AA_TO_INT = {
    "A": 1,
    "R": 2,
    "N": 3,
    "D": 4,
    "C": 5,
    "Q": 6,
    "E": 7,
    "G": 8,
    "H": 9,
    "I": 10,
    "L": 11,
    "K": 12,
    "M": 13,
    "F": 14,
    "P": 15,
    "S": 16,
    "T": 17,
    "W": 18,
    "Y": 19,
    "V": 20,
    "X": 21,
    "B": 22,
    "Z": 23,
    "J": 24,
    "U": 25,
    "O": 26,
}
INT_TO_AA = {code: residue for residue, code in AA_TO_INT.items()}


class MSAValidationError(ValueError):
    """Raised when an alignment is structurally unsafe or ambiguous to load.

    It holds a Message, so str(error) is English for the terminal and
    display_text(error) is the reason a window shows translated.
    """


@dataclass
class MSASanitizationStats:
    """Compact accounting for safe, position-preserving MSA repairs."""

    headers_modified: int = 0
    residues_uppercased: int = 0
    formatting_whitespace_removed: int = 0
    gap_symbols_normalized: int = 0
    illegal_residues_replaced: int = 0
    sparse_codes_canonicalized: int = 0
    sparse_entries_removed: int = 0
    invalid_symbols: Counter = field(default_factory=Counter)

    @property
    def changed(self):
        return any(
            (
                self.headers_modified,
                self.residues_uppercased,
                self.formatting_whitespace_removed,
                self.gap_symbols_normalized,
                self.illegal_residues_replaced,
                self.sparse_codes_canonicalized,
                self.sparse_entries_removed,
            )
        )


def sanitize_msa_header(header, stats=None):
    """Apply the shared header policy without renaming or merging MSA rows."""
    text = str(header)
    safe_header, modified = sanitize_header(text)
    if stats is not None and modified:
        stats.headers_modified += 1
    if not safe_header:
        raise MSAValidationError(Message("MSA headers must not be empty after sanitization."))
    return safe_header


def sanitize_aligned_sequence(sequence, stats=None):
    """Sanitize one aligned sequence while retaining every biological column."""
    stats = stats if stats is not None else MSASanitizationStats()
    output = []
    for char in str(sequence):
        if char.isspace():
            stats.formatting_whitespace_removed += 1
            continue

        upper = char.upper()
        if len(upper) == 1 and upper in VALID_RESIDUES:
            if char != upper:
                stats.residues_uppercased += 1
            output.append(upper)
        elif char == "-":
            output.append("-")
        elif char == ".":
            stats.gap_symbols_normalized += 1
            output.append("-")
        else:
            stats.illegal_residues_replaced += 1
            stats.invalid_symbols[char] += 1
            output.append("X")
    return "".join(output)


def sanitize_msa_headers(headers, stats=None):
    """Sanitize headers and reject duplicates or cleanup-induced collisions."""
    stats = stats if stats is not None else MSASanitizationStats()
    raw_seen = set()
    clean_seen = set()
    clean_headers = []

    for row_idx, header in enumerate(headers, start=1):
        raw_header = str(header)
        if not raw_header.strip():
            raise MSAValidationError(Message("MSA row {row} has an empty header.", row=row_idx))
        if raw_header in raw_seen:
            raise MSAValidationError(Message("Duplicate MSA header: '{header}'.", header=raw_header))
        raw_seen.add(raw_header)

        clean_header = sanitize_msa_header(raw_header, stats)
        if clean_header in clean_seen:
            raise MSAValidationError(Message(
                "MSA header sanitization creates a duplicate header: '{header}'.",
                header=clean_header,
            ))
        clean_seen.add(clean_header)
        clean_headers.append(clean_header)

    return clean_headers


def load_sanitized_msa_fasta(file_path):
    """Strictly parse and sanitize an aligned FASTA without modifying the file."""
    source_path = os.fspath(file_path)
    if not os.path.isfile(source_path):
        raise MSAValidationError(Message("MSA FASTA file not found: {path}", path=source_path))

    raw_headers = []
    raw_sequences = []
    current_header = None
    current_sequence = []

    try:
        with open(source_path, "r", encoding="utf-8-sig", errors="strict") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue
                if line.startswith(">"):
                    if current_header is not None:
                        if not current_sequence:
                            raise MSAValidationError(Message(
                                "MSA record '{header}' has no sequence data.",
                                header=current_header,
                            ))
                        raw_headers.append(current_header)
                        raw_sequences.append("".join(current_sequence))
                    current_header = line[1:]
                    current_sequence = []
                    if not current_header.strip():
                        raise MSAValidationError(Message(
                            "MSA FASTA line {line} has an empty header.",
                            line=line_number,
                        ))
                else:
                    if current_header is None:
                        raise MSAValidationError(Message(
                            "MSA FASTA line {line} contains sequence data "
                            "before the first header.",
                            line=line_number,
                        ))
                    current_sequence.append(line)
    except UnicodeDecodeError as exc:
        raise MSAValidationError(Message("MSA FASTA is not valid UTF-8: {error}", error=exc)) from exc
    except OSError as exc:
        raise MSAValidationError(Message("Unable to read MSA FASTA: {error}", error=exc)) from exc

    if current_header is not None:
        if not current_sequence:
            raise MSAValidationError(Message(
                "MSA record '{header}' has no sequence data.",
                header=current_header,
            ))
        raw_headers.append(current_header)
        raw_sequences.append("".join(current_sequence))

    if not raw_headers:
        raise MSAValidationError(Message("MSA FASTA contains no records."))

    stats = MSASanitizationStats()
    headers = sanitize_msa_headers(raw_headers, stats)
    sequences = [sanitize_aligned_sequence(sequence, stats) for sequence in raw_sequences]
    alignment_length = len(sequences[0])
    if alignment_length == 0:
        raise MSAValidationError(Message("MSA sequences must not be empty after sanitization."))

    unequal = [
        (headers[idx], len(sequence))
        for idx, sequence in enumerate(sequences)
        if len(sequence) != alignment_length
    ]
    if unequal:
        examples = ", ".join(
            f"'{header}' ({length})" for header, length in unequal[:5]
        )
        raise MSAValidationError(Message(
            "MSA sequences must have equal aligned lengths; expected "
            "{expected}, found {examples}.",
            expected=alignment_length,
            examples=examples,
        ))
    return headers, sequences, stats


def parse_int_to_aa_mapping(raw_mapping):
    """Validate and normalize a decoded sparse-HDF5 residue mapping."""
    if not isinstance(raw_mapping, dict):
        raise MSAValidationError(Message("HDF5 int_to_aa must decode to a JSON object."))

    mapping = {}
    for raw_code, symbol in raw_mapping.items():
        try:
            code = int(raw_code)
        except (TypeError, ValueError) as exc:
            raise MSAValidationError(Message(
                "HDF5 int_to_aa contains a non-integer code: {code}.",
                code=repr(raw_code),
            )) from exc
        if str(code) != str(raw_code).strip():
            raise MSAValidationError(Message(
                "HDF5 int_to_aa contains a non-canonical code: {code}.",
                code=repr(raw_code),
            ))
        if code in mapping:
            raise MSAValidationError(Message("Duplicate HDF5 residue code: {code}.", code=code))
        if not isinstance(symbol, str):
            raise MSAValidationError(Message(
                "HDF5 residue code {code} must map to a string.",
                code=code,
            ))
        mapping[code] = symbol
    return mapping


def canonicalize_sparse_values(values, int_to_aa, stats=None):
    """Map arbitrary sparse residue codes onto the canonical MSA code set."""
    import numpy as np

    stats = stats if stats is not None else MSASanitizationStats()
    source = np.asarray(values)
    canonical = np.empty(source.shape, dtype=np.uint8)
    keep = np.ones(source.shape, dtype=bool)

    for raw_code in np.unique(source):
        code = int(raw_code)
        mask = source == raw_code
        count = int(np.count_nonzero(mask))
        symbol = int_to_aa.get(code)

        if code == 0 or symbol in GAP_CODES:
            keep[mask] = False
            canonical[mask] = 0
            stats.sparse_entries_removed += count
            if code != 0 or symbol == ".":
                stats.gap_symbols_normalized += count
            continue

        upper = symbol.upper() if isinstance(symbol, str) else ""
        if len(upper) == 1 and upper in VALID_RESIDUES:
            target_code = AA_TO_INT[upper]
            if symbol != upper:
                stats.residues_uppercased += count
        else:
            target_code = AA_TO_INT["X"]
            stats.illegal_residues_replaced += count
            stats.invalid_symbols[
                symbol if isinstance(symbol, str) and symbol else f"code:{code}"
            ] += count

        canonical[mask] = target_code
        if code != target_code:
            stats.sparse_codes_canonicalized += count

    return canonical, keep


def print_msa_sanitization_result(
    stats,
    source_path,
    *,
    output_path=None,
    source_modified=False,
):
    """Print one compact warning when MSA sanitization changed loaded content."""
    if stats is None or not stats.changed:
        return False

    lines = [
        "WARNING: MSA sanitization was applied",
        f"  Source: {os.path.normpath(os.fspath(source_path))}",
    ]
    fields = (
        ("headers_modified", "Headers modified"),
        ("residues_uppercased", "Residues uppercased"),
        ("formatting_whitespace_removed", "Formatting whitespace removed"),
        ("gap_symbols_normalized", "Gap symbols normalized"),
        ("illegal_residues_replaced", "Illegal residues replaced with X"),
        ("sparse_codes_canonicalized", "Sparse codes canonicalized"),
        ("sparse_entries_removed", "Sparse gap/zero entries removed"),
    )
    for key, label in fields:
        value = getattr(stats, key)
        if value:
            lines.append(f"  {label}: {value}")
    if stats.invalid_symbols:
        examples = ", ".join(
            f"{symbol!r} ({count})"
            for symbol, count in stats.invalid_symbols.most_common(10)
        )
        lines.append(f"  Invalid symbol examples: {examples}")
    if output_path is not None:
        lines.append(
            f"  Sanitized sparse alignment written to: "
            f"{os.path.normpath(os.fspath(output_path))}"
        )
    elif not source_modified:
        lines.append("  Source file was not modified; sanitization is in memory only.")

    print_coloured("\n".join(lines), AMBER)
    return True


# =====================================================================
# 4. Pairwise Sequence Identity
# =====================================================================

# Only identical standard amino acids count toward pairwise identity, as in
# the logo command's identity weights; X, B, Z, J, U and O never count, nor do
# they count toward pairwise similarity (Embedding_PWA).
IDENTITY_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"


def identity_definition(mode):
    """Describe the numerator and the mode's denominator of percent identity."""
    if mode == "local":
        denominator = "alignment length incl. internal gaps"
    else:
        denominator = "full alignment length incl. end gaps"
    return f"Identical standard residues / {denominator}"


def similarity_definition(mode, matrix):
    """Describe the numerator of percent similarity; its denominator is identity's.

    Both modes divide by the length identity_definition(mode) names, so the
    wording is the same for either; mode is accepted to sit beside it.
    """
    return f"Identical or {matrix}-positive standard residue pairs / the same length"


def gap_definition(mode):
    """Describe the numerator of percent gaps; its denominator is identity's.

    The gap columns are the path's columns that are not aligned pairs. As for
    similarity_definition, the wording is the same for either mode.
    """
    return "Gap columns / the same length"


__all__ = [
    "POSITION_MAGNITUDE_PATTERN",
    "NONNEGATIVE_POSITION_PATTERN",
    "DISPLAYED_POSITION_ATOM_PATTERN",
    "reject_bare_negative_positions",
    "split_position_list",
    "rejoin_split_brackets",
    "normalize_displayed_position_atom",
    "format_alignment_offset_display",
    "sort_alignment_labels",
    "VALID_RESIDUE_CODES",
    "RESIDUE_BOUNDARY_PATTERN",
    "INVALID_RESIDUE_PATTERN",
    "read_fasta",
    "write_fasta_atomic",
    "sanitize_header",
    "simplify_node_label",
    "sanitize_sequence",
    "select_preferred_header",
    "allocate_unique_headers",
    "sanitize_fasta_records",
    "print_sanitization_result",
    "load_sanitized_fasta",
    "derive_node_metadata",
    "GAP_CODES",
    "VALID_RESIDUES",
    "AA_TO_INT",
    "INT_TO_AA",
    "MSAValidationError",
    "MSASanitizationStats",
    "sanitize_msa_header",
    "sanitize_aligned_sequence",
    "sanitize_msa_headers",
    "load_sanitized_msa_fasta",
    "parse_int_to_aa_mapping",
    "canonicalize_sparse_values",
    "print_msa_sanitization_result",
    "IDENTITY_RESIDUES",
    "identity_definition",
    "similarity_definition",
    "gap_definition",
]
