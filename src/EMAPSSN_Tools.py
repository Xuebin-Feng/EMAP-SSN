# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0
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

import unicodedata  # Pre-load to prevent Windows DLL search path conflicts with Qt/OpenGL
import sys
if __name__ == "__main__":
    # macOS starts the window through a link named for it (desktop/Window_Python.py); what it starts runs the real python.
    from desktop.Window_Python import restore_real_python
    restore_real_python()
    # Before any output: the desktop launcher gives this process a hidden console, and --headless output may be piped.
    # A headless run, or --console, only gets UTF-8 streams (utilities.Console_Capture).
    from utilities.Console_Capture import start as start_console_capture
    start_console_capture("tools")
if __name__ == "__main__" and "--headless" in sys.argv:
    from utilities.Headless_Settings import main as headless_main
    raise SystemExit(headless_main("tools"))
import html
import os
import ast
import json
import math
import markdown
import re
import traceback


def _configure_qtwebengine_rendering(
    environment=None,
    platform_name=sys.platform,
):
    """Use Chromium's software renderer for the static help panel on Linux and Windows.

    On Linux Wayland, QtWebEngine can load the documentation DOM successfully
    but paint a blank surface when Chromium's GBM/Vulkan fallback is
    unavailable. On Windows, Chromium's GPU frames, which it shares with Qt's
    Direct3D window, could come out sheared and partly black after the pane
    widened in one jump, such as the settings panel closing, and stayed so
    until the page drew again. In tests GPU drawing did this after up to one
    in eight such jumps, and software drawing after none of 320. The page is
    static text, so the CPU draws it just as well.
    Disabling Chromium GPU rendering avoids that compositor path. Preserve
    caller-supplied Chromium flags and leave macOS alone.
    """
    environment = os.environ if environment is None else environment
    if not str(platform_name).startswith(("linux", "win32")):
        return False

    existing_flags = environment.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
    if "--disable-gpu" in existing_flags.split():
        return False

    environment["QTWEBENGINE_CHROMIUM_FLAGS"] = " ".join(
        flag for flag in (existing_flags.strip(), "--disable-gpu") if flag
    )
    return True


# Chromium reads this before the QtWebEngine renderer process starts.
_configure_qtwebengine_rendering()

from utilities import Desktop_Open, Startup_Status
Startup_Status.report(Startup_Status.LOADING_PYTORCH, 0.45)
from utilities import Hardware_Acceleration as Hardware_Utils
from Embedding_Alignment_Engine import (
    DEFAULT_HOST_CACHE_CAP,
    GIB,
    bf16_accelerator_support,
    is_nvidia_cuda,
    normalize_execution_mode,
    normalize_precision_setting,
    resolve_host_cache_bytes,
    system_memory_bytes,
    tiled_accelerator_support,
)
from utilities import Help_Pages
from utilities.Localization import QT_TRANSLATE_NOOP, Message, display_text
from utilities.Console_Capture import install_qt_message_handler
from utilities.Terminal_Launcher import HoldMode, launch_in_terminal
from web_ui.Page_Texts import language_tag
from tools.tool_helpers.Model_Plugins import (
    discover_model_display_names,
    discover_model_execution_modes,
    discover_model_usage_terms,
    format_model_selector_label,
    is_model_license_accepted,
    model_usage_terms_message,
    record_model_license_acceptance,
)
from tools.tool_helpers.Tool_Pipeline import (
    DEFAULT_DIRECTORY_PATHS,
    ToolSettingsError,
    format_invocation_command,
    get_tool_spec_for_script,
    load_shared_settings,
    prepare_exported_invocation,
    prepare_gui_invocation,
    prepare_headless_invocation,
    read_shared_settings,
    save_shared_directories,
    save_shared_tool_settings,
    write_json_document,
)
from desktop.Desktop_App import (
    APP_USER_MODEL_IDS,
    APPLICATION_VERSION,
    SingleInstanceController,
    TOOLS_DESKTOP_FILE_NAME,
    TOOLS_DISPLAY_NAME,
    TaskbarIdentity,
    ToggleSwitch,
    configure_linux_qt_desktop_identity,
    fit_buttons_to_text,
    instance_handover_message,
    launcher_relaunch_command,
    NAME_ITEM_ROLE,
    mark_name_item,
    set_app_user_model_id,
    show_window_in_front,
    # The Tools window files its texts under one context, "Tools".
    translate,
)
from Cache_Manifest import (
    file_cache_key,
    inspect_embedding_model,
    inspect_network_completeness,
    validate_network_schema,
)
from utilities.Prefilter_Calibration import MIN_MISSING_FRACTION as CALIBRATION_MIN_MISSING_FRACTION

MAX_CORES = os.cpu_count() or 16
HOST_CACHE_MAX_GB = DEFAULT_HOST_CACHE_CAP / GIB
FP32_PRECISION_LABEL = QT_TRANSLATE_NOOP("Tools", "FP32 (Full Precision)")
TF32_PRECISION_LABEL = QT_TRANSLATE_NOOP("Tools", "TF32 (Nvidia GPU Only)")
BF16_PRECISION_LABEL = QT_TRANSLATE_NOOP("Tools", "BF16 (Low Precision)")
AUTOMATIC_32BIT_PRECISION_LABEL = QT_TRANSLATE_NOOP("Tools", "Automatic 32-bit")
# The stored TREE_METHOD value that tools/Embedding_MSA.py checks for.
NEIGHBOR_JOINING_TREE_METHOD = "Neighbor-joining (Slow)"
# A switch another setting turns off keeps the user's own choice under this
# property; it comes back when that setting changes back, and through a redraw.
KEPT_SWITCH_CHOICE = "keptSwitchChoice"
HOST_CACHE_SLIDER_SCALE = 10
HOST_CACHE_SLIDER_STEPS = round(HOST_CACHE_MAX_GB * HOST_CACHE_SLIDER_SCALE)

# A tab is one card (the window theme draws it): its tools are sections of it,
# a hairline between each two, as the Config's tabs are laid out.
TOOLS_TAB_CONTENT_MARGIN = 18
TOOLS_SECTION_SEPARATOR_PADDING = 24
TOOLS_FORM_ROW_SPACING = 12
TOOLS_FORM_HORIZONTAL_SPACING = 30
# A section title's icon, before its text: the title role's 2 px padding
# makes the gap between them 8 px.
TOOL_TITLE_ICON_SIZE = 16
TOOL_TITLE_ICON_GAP = 6
# Values a card keeps for the run but not in the saved settings file: a file picked on this computer with
# Browse. The run gets them in a document made for it alone (Save & Run), an export may hold them, and a
# window redrawn in another language carries them over, but tools_settings.json never does.
UNSAVED_SETTINGS = {
    "Predict_Structures.py": ("INPUT_FASTA",),
    "Embedding_Import.py": ("SOURCE_PATH", "ID_MAP_FILE"),
}
# The filters of the dialog that picks a FASTA file anywhere on the computer.
FASTA_FILE_FILTER = QT_TRANSLATE_NOOP("Tools", "FASTA files (*.fasta *.fa *.faa *.fna *.fas *.fsa);;All files (*)")
# The filters of the dialogs that pick Embedding Import's source file and ID mapping file.
EMBEDDING_SOURCE_FILTER = QT_TRANSLATE_NOOP("Tools", "Embedding files (*.h5 *.hdf5 *.hdf *.he5 *.npz);;All files (*)")
ID_MAP_FILE_FILTER = QT_TRANSLATE_NOOP("Tools", "ID mapping files (*.tsv *.csv *.txt);;All files (*)")
# How long a tool's Save & Run stays greyed out once clicked, in ms, so a
# double click starts the tool once. The console the tool opens in shows it
# started; no message box says so.
RUN_BUTTON_PAUSE_MS = 1000


COMPACT_ROW_GROUPS = {
    "Generate_Embeddings.py": [
        ("MODEL_NAME", "SAVING_MODE", "DEVICE_SELECTION"),
    ],
    "Embedding_Cropping.py": [
        ("CROP_MODE", "CROPPED_FASTA"),
        ("OUTPUT_NAME", "MIN_REF_COVERAGE", "LOCAL_GAP_P"),
    ],
    "Align_Similarity_Matrix.py": [
        ("LOCAL_GAP_P", "GLOBAL_GAP_P"),
        ("BATCH_SIZE", "WORKERS"),
        ("ACCELERATOR_PRECISION", "EXECUTION_MODE"),
    ],
    "Align_Substitution_Matrix.py": [
        ("BATCH_SIZE", "NUM_THREADS"),
    ],
    "Network_Injection.py": [
        ("BATCH_SIZE", "WORKERS"),
        ("EXECUTION_MODE", "DEVICE_SELECTION"),
    ],
    "Embedding_MSA.py": [
        ("GAP_OPEN", "GAP_EXTEND"),
        ("WORKERS", "DEVICE_SELECTION"),
    ],
    "Embedding_PWA.py": [
        ("HIGHLIGHT_POSITIONS", "EMBEDDING_MODEL"),
        ("LOCAL_GAP_P", "GLOBAL_GAP_P"),
    ],
    "Embedding_SSEARCH.py": [
        ("OUTPUT_NAME", "TOP_K", "NORM_THRESHOLD"),
        ("ALIGNMENT_MODE", "NORM_MODE"),
        ("LOCAL_GAP_P", "GLOBAL_GAP_P"),
        ("DEVICE_SELECTION", "ACCELERATOR_PRECISION"),
    ],
}
INLINE_FIELD_GROUPS = {
    "Align_Similarity_Matrix.py": [
        ("INPUT_HDF5", "DEVICE_SELECTION"),
    ],
    "Align_Substitution_Matrix.py": [
        ("INPUT_FASTA", "MATRIX"),
        ("BLASTP_DIR", "SCORE_METRIC"),
    ],
    "Parse_BLAST_Output.py": [
        ("INPUT_FASTA", "SCORE_METRIC"),
        ("BLAST_LAYOUT", "BITSCORE_COLUMN"),
        ("QUERY_COLUMN", "SUBJECT_COLUMN", "EVALUE_COLUMN"),
    ],
    "Sanitize_Sequences.py": [
        ("INPUT_FASTA", "OVER_WRITE"),
        ("SHOW_LENGTH_HISTOGRAM", "REMOVE_BY_HEADER_STRING"),
        # The switch on the row of the bounds it turns on.
        ("ENABLE_LENGTH_FILTER", "MIN_SEQ_LENGTH", "MAX_SEQ_LENGTH"),
    ],
    "Sparse_MSA_Converter.py": [
        ("CONVERT_ALL", "INPUT_FASTA"),
    ],
    "Embedding_MSA.py": [
        ("USE_SEQUENCE_FILTER", "INPUT_FASTA"),
        ("TREE_METHOD", "NUM_TREES", "BOOTSTRAP_TREE"),
        ("ALIGNMENT_SCORE", "SHOW_REGRESSION_PLOT"),
        ("NORMALIZATION_MODE", "CALIBRATED_IMPUTATION"),
    ],
    "Embedding_PWA.py": [
        ("REF_HEADER", "MANUAL_REF_SEQ"),
        ("TAR_HEADER", "MANUAL_TAR_SEQ"),
        ("ALIGNMENT_MODE", "SIMILARITY_MATRIX", "GENERATE_REPORT"),
    ],
    "Embedding_SSEARCH.py": [
        ("QUERY_HEADER", "MANUAL_QUERY_SEQ"),
        ("GENERATE_FASTA", "SIMILARITY_MATRIX", "WORKERS"),
    ],
    # Row 1: the model, the limit and, at the far right, the switch. Row 2 is the sequence alone.
    # Row 3: the name on the left, the FASTA file and Browse on the right.
    "Predict_Structures.py": [
        ("PREDICTION_MODEL", "MAX_SEQUENCES", "BATCH_INPUT"),
        ("SEQUENCE_NAME", "INPUT_FASTA"),
    ],
    # Row 1: the sequence set and the mapping file. Row 2 is the source alone. Row 3: the label and the mode.
    "Embedding_Import.py": [
        ("INPUT_FASTA", "ID_MAP_FILE"),
        ("MODEL_LABEL", "SAVING_MODE"),
    ],
    "Embedding_Cropping.py": [
        ("DEVICE_SELECTION", "ACCELERATOR_PRECISION", "GENERATE_REPORT"),
    ],
}
# Rows whose second column starts where another row's does, so their second labels start at one x
# (the fields need not): (the row that decides, the row that follows it).
ALIGNED_COLUMN_GROUPS = {
    "Predict_Structures.py": [(
        ("PREDICTION_MODEL", "MAX_SEQUENCES", "BATCH_INPUT"),
        ("SEQUENCE_NAME", "INPUT_FASTA"),
    )],
    "Embedding_Import.py": [(
        ("INPUT_FASTA", "ID_MAP_FILE"),
        ("MODEL_LABEL", "SAVING_MODE"),
    )],
}
INLINE_FIELD_RATIOS = {
    ("SEQUENCE_NAME", "INPUT_FASTA"): (1, 2),
    ("MODEL_NAME", "SAVING_MODE", "DEVICE_SELECTION"): (5, 3, 4),
    ("INPUT_HDF5", "DEVICE_SELECTION"): (2, 1),
    ("INPUT_FASTA", "MATRIX"): (2, 1),
    ("BLASTP_DIR", "SCORE_METRIC"): (2, 1),
    # Two of the three columns of the row of column fields below them.
    ("INPUT_FASTA", "SCORE_METRIC"): (2, 1),
    ("BLAST_LAYOUT", "BITSCORE_COLUMN"): (2, 1),
    ("QUERY_COLUMN", "SUBJECT_COLUMN", "EVALUE_COLUMN"): (1, 1, 1),
    ("OUTPUT_NAME", "MIN_REF_COVERAGE", "LOCAL_GAP_P"): (2, 1, 1),
}
# Ratios that count the columns of a row of that many equal fields.
INLINE_FIELD_GRID_GROUPS = {
    ("INPUT_FASTA", "SCORE_METRIC"),
    ("BLAST_LAYOUT", "BITSCORE_COLUMN"),
    ("OUTPUT_NAME", "MIN_REF_COVERAGE", "LOCAL_GAP_P"),
}
# Rows that are side by side or stacked together, at the widest width any needs.
STACK_TOGETHER_GROUPS = {
    "Parse_BLAST_Output.py": [(
        ("INPUT_FASTA", "SCORE_METRIC"),
        ("BLAST_LAYOUT", "BITSCORE_COLUMN"),
        ("QUERY_COLUMN", "SUBJECT_COLUMN", "EVALUE_COLUMN"),
    )],
    # The two rows whose second labels line up: never one side by side and the other stacked.
    "Embedding_Import.py": [(
        ("INPUT_FASTA", "ID_MAP_FILE"),
        ("MODEL_LABEL", "SAVING_MODE"),
    )],
}
# Labels that take one width, so their fields start at one x as well as the
# labels: the second column of one row over the last column of another.
ALIGNED_LABEL_GROUPS = {
    "Align_Substitution_Matrix.py": [("MATRIX", "SCORE_METRIC")],
    "Parse_BLAST_Output.py": [("SCORE_METRIC", "BITSCORE_COLUMN", "EVALUE_COLUMN")],
}
# The order of the fields as the card shows them, where the field list differs.
TAB_ORDERS = {
    "Align_Substitution_Matrix.py": (
        "INPUT_FASTA", "MATRIX", "BLASTP_DIR", "SCORE_METRIC",
        "BATCH_SIZE", "NUM_THREADS",
    ),
    "Parse_BLAST_Output.py": (
        "INPUT_BLAST_TABULAR", "INPUT_FASTA", "SCORE_METRIC", "BLAST_LAYOUT",
        "BITSCORE_COLUMN", "QUERY_COLUMN", "SUBJECT_COLUMN", "EVALUE_COLUMN",
    ),
    "Embedding_Import.py": (
        "INPUT_FASTA", "ID_MAP_FILE", "SOURCE_PATH", "MODEL_LABEL", "SAVING_MODE",
    ),
}
INLINE_TRAILING_CONTROL_GROUPS = {
    ("INPUT_FASTA", "OVER_WRITE"),
    ("TREE_METHOD", "NUM_TREES", "BOOTSTRAP_TREE"),
    ("ALIGNMENT_SCORE", "SHOW_REGRESSION_PLOT"),
    ("NORMALIZATION_MODE", "CALIBRATED_IMPUTATION"),
    ("REF_HEADER", "MANUAL_REF_SEQ"),
    ("TAR_HEADER", "MANUAL_TAR_SEQ"),
    ("ALIGNMENT_MODE", "SIMILARITY_MATRIX", "GENERATE_REPORT"),
    ("QUERY_HEADER", "MANUAL_QUERY_SEQ"),
    ("PREDICTION_MODEL", "MAX_SEQUENCES", "BATCH_INPUT"),
    ("DEVICE_SELECTION", "ACCELERATOR_PRECISION", "GENERATE_REPORT"),
}
MATCHED_TRAILING_LABEL_VARS = {
    "SHOW_REGRESSION_PLOT",
    "CALIBRATED_IMPUTATION",
}
TAB_DISPLAY_NAMES = {
    "Sequence_and_Embedding_Preparation": QT_TRANSLATE_NOOP("Tools", "Sequence && Embedding Preparation"),
    "Embedding_and_Network_Tools": QT_TRANSLATE_NOOP("Tools", "Embedding && Network Tools"),
    "Others": QT_TRANSLATE_NOOP("Tools", "Manual Tools"),
    "Sequence_Similarity_Calculations": QT_TRANSLATE_NOOP("Tools", "Sequence Similarity Calculations"),
    "Embedding_MSA": QT_TRANSLATE_NOOP("Tools", "Embedding MSA"),
}
NORMALIZATION_MODES = ("alignment_length", "shorter_sequence", "longer_sequence", "average_sequence")
# Each tool card's title, as the heading of its help file in
# src/tools/tool_descriptions names it (a test keeps the two alike).
TOOL_TITLES = {
    "Embedding_MSA.py": QT_TRANSLATE_NOOP("Tools", "Embedding Multiple Sequence Alignment"),
    "Sparse_MSA_Converter.py": QT_TRANSLATE_NOOP("Tools", "Sparse MSA Converter"),
    "Embedding_Injection.py": QT_TRANSLATE_NOOP("Tools", "Embedding Injection"),
    "Embedding_Extraction.py": QT_TRANSLATE_NOOP("Tools", "Embedding Extraction"),
    "Network_Injection.py": QT_TRANSLATE_NOOP("Tools", "Network Injection"),
    "Network_Extraction.py": QT_TRANSLATE_NOOP("Tools", "Network Extraction"),
    "Embedding_PWA.py": QT_TRANSLATE_NOOP("Tools", "Pairwise Embedding Alignment"),
    "Embedding_SSEARCH.py": QT_TRANSLATE_NOOP("Tools", "Embedding Database Search"),
    "Align_Similarity_Matrix.py": QT_TRANSLATE_NOOP("Tools", "Dynamic Programming Embedding Alignment"),
    "Align_Substitution_Matrix.py": QT_TRANSLATE_NOOP("Tools", "Substitution Matrix Alignment"),
    "Parse_BLAST_Output.py": QT_TRANSLATE_NOOP("Tools", "Parse BLAST Output"),
    "Sanitize_Sequences.py": QT_TRANSLATE_NOOP("Tools", "Sanitize Sequences"),
    "Generate_Embeddings.py": QT_TRANSLATE_NOOP("Tools", "Generate Embeddings"),
    "Embedding_Cropping.py": QT_TRANSLATE_NOOP("Tools", "Embedding Cropping"),
    "Embedding_Import.py": QT_TRANSLATE_NOOP("Tools", "Embedding Import"),
    "Predict_Structures.py": QT_TRANSLATE_NOOP("Tools", "Predict Structures"),
}
# The Lucide icon (src/resources/icons/lucide) beside each tool card's title,
# and before its help page's title.
TOOL_ICONS = {
    "Embedding_MSA.py": "dna",
    "Sparse_MSA_Converter.py": "trending-down",
    "Embedding_Injection.py": "dna",
    "Embedding_Extraction.py": "file-output",
    "Network_Injection.py": "dna",
    "Network_Extraction.py": "file-output",
    "Embedding_PWA.py": "dna",
    "Embedding_SSEARCH.py": "search",
    "Align_Similarity_Matrix.py": "dna",
    "Align_Substitution_Matrix.py": "dna",
    "Parse_BLAST_Output.py": "search",
    "Sanitize_Sequences.py": "sparkles",
    "Generate_Embeddings.py": "dna",
    "Embedding_Cropping.py": "scissors",
    "Embedding_Import.py": "file-input",
    "Predict_Structures.py": "layers",
}
# Cards and help headings that name no tool.
BENCHMARK_ICON = "timer"
DIRECTORIES_ICON = "folder-open"
INTERNAL_DOCUMENTATION_ICON = "file-text"
MISSING_DOCUMENTATION_ICON = "triangle-alert"
# The help pages' headings that name no script, in English and in each
# translation that ships: the help panel draws the icon before each. A help
# page's title that names its script gets the tool's icon from TOOL_ICONS.
HELP_HEADING_ICONS = {
    "Input": "file-input", "输入": "file-input",
    "Output": "file-output", "输出": "file-output",
    "Parameters": "settings", "参数": "settings",
    "Stages": "settings", "阶段": "settings",
    "Benchmark": BENCHMARK_ICON, "基准测试": BENCHMARK_ICON,
    "Embedding File Format": "file-text", "Embedding 文件格式": "file-text",
}

# The benchmark (src/resources/benchmark) has a card of its own at the end of
# the Manual Tools tab. It is no pipeline tool: it takes no settings, and its
# help-page heading names no script, so it stays out of TOOL_TITLES.
BENCHMARK_TAB = "Others"
BENCHMARK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "benchmark")
BENCHMARK_SCRIPT = os.path.join(BENCHMARK_DIR, "Run_Benchmark.py")


# What a dropdown shows for each stored mode. Code that rebuilds a dropdown
# takes its labels from these too, so it reads the same.
def alignment_mode_labels(modes):
    labels = {
        "global": translate("Tools", "global (Needleman-Wunsch)", "alignment mode"),
        "local": translate("Tools", "local (Smith-Waterman)", "alignment mode"),
    }
    return [labels[mode] for mode in modes]


def score_metric_labels(metrics):
    labels = {
        "evalue": translate("Tools", "E-value (−log10)", "score metric"),
        "efi_alignment_score": translate("Tools", "EFI alignment score", "score metric"),
    }
    return [labels[metric] for metric in metrics]


def normalization_labels(modes):
    labels = {
        "alignment_length": translate("Tools", "Alignment Length", "normalization mode"),
        "shorter_sequence": translate("Tools", "Shorter Sequence", "normalization mode"),
        "longer_sequence": translate("Tools", "Longer Sequence", "normalization mode"),
        "average_sequence": translate("Tools", "Average Sequence", "normalization mode"),
    }
    return [labels[mode] for mode in modes]


def execution_mode_labels(modes):
    labels = {
        "auto": translate("Tools", "Auto", "execution mode"),
        "scalar": translate("Tools", "Scalar", "execution mode"),
        "tiled": translate("Tools", "Tiled", "execution mode"),
    }
    return [labels[mode] for mode in modes]


def _unknown_completeness_tip(network_info):
    reason = network_info.reason or translate("Tools", "The network metadata could not be validated.")
    return translate("Tools", "Network completeness is unknown: {reason}").format(reason=reason)


def _incomplete_network_summary(network_info):
    observed = network_info.edge_count
    expected = network_info.expected_edge_count
    coverage = 100.0 if expected == 0 else 100.0 * observed / expected
    return translate(
        "Tools",
        "Incomplete network: {sequences:,} sequences and {observed:,}/{expected:,} "
        "observed pairs ({coverage:.2f}% coverage).",
    ).format(
        sequences=network_info.sequence_count, observed=observed,
        expected=expected, coverage=coverage,
    )


def calibrated_imputation_switch_state(network_info, is_blast):
    """Return the enabled state and explanatory tooltip for the Calibrated Imputation switch.

    It matters only for a sparse network made by this program's alignment (not a BLAST network) that
    records its gap penalties and lacks at least CALIBRATION_MIN_MISSING_FRACTION of its pairs, the
    limit Embedding MSA applies to its own sequences; for any other it is off the table. The window
    judges the whole network, the run judges the sequences it uses and has the last word.
    """
    if is_blast:
        return False, translate(
            "Tools",
            "BLAST network: its scores were not made by this program's alignment, so nothing can be calibrated "
            "and its missing pairs get the uniform fill.",
        )

    if network_info is None:
        return False, translate(
            "Tools",
            "No network is selected. Select a valid network to see whether calibration can be used.",
        )

    if network_info.status == "unknown":
        return False, _unknown_completeness_tip(network_info)

    if network_info.status == "complete":
        return False, translate(
            "Tools",
            "Complete network: {sequences:,} sequences and {observed:,}/{expected:,} "
            "observed pairs. Not applicable: no pair is missing, so nothing is imputed.",
        ).format(
            sequences=network_info.sequence_count, observed=network_info.edge_count,
            expected=network_info.expected_edge_count,
        )

    if not network_info.records_scoring:
        return False, " ".join([
            _incomplete_network_summary(network_info),
            translate(
                "Tools",
                "This network does not record how its scores were made (its gap penalties), so its missing "
                "pairs get the uniform fill.",
            ),
        ])

    expected = network_info.expected_edge_count
    missing_share = (expected - network_info.edge_count) / expected if expected else 0.0
    if missing_share < CALIBRATION_MIN_MISSING_FRACTION:
        return False, " ".join([
            translate(
                "Tools",
                "{share:.1f}% of its pairs are missing; calibration is used from {limit:g}%.",
            ).format(share=100.0 * missing_share, limit=100.0 * CALIBRATION_MIN_MISSING_FRACTION),
            translate(
                "Tools",
                "The window counts the whole network; the run counts the sequences it uses and has the last word.",
            ),
        ])

    return True, " ".join([
        _incomplete_network_summary(network_info),
        translate(
            "Tools",
            "At the start of the run a sample of the missing pairs is aligned with the network's own scoring, "
            "to fit and check the imputation. The run counts the sequences it uses and has the last word.",
        ),
    ])


def network_embeddings_state(switch_enabled, switch_checked, switch_tip):
    """Whether the Network Embeddings field is usable, and the tip saying why when it is not.

    It is usable only while the Calibrated Imputation switch is enabled and on.
    """
    if not switch_enabled:
        return False, translate("Tools", "Not used: {reason}").format(reason=switch_tip)
    if not switch_checked:
        return False, translate("Tools", "Not used while Calibrated Imputation is off.")
    return True, ""


def network_embeddings_warning(network_model, given_name, given_model, own_name, own_model):
    """The warning the Network Embeddings field shows about the models, or None.

    network_model is the model the network records ("" when none); given_name and given_model the chosen
    second embeddings file and the model it records (given_name "" when the field is empty; given_model None
    when the file could not be read); own_name and own_model the run's own embeddings (INPUT_EMBED), with
    own_model None when unreadable. It only warns: the run itself decides.
    """
    decides = translate(
        "Tools",
        "The run itself decides: the model, a check on 32 of the network's own edges, and every sequence being present.",
    )
    if given_name:
        if given_model is None:
            return translate("Tools", "{name} could not be read, so its model is unknown.").format(name=given_name) + " " + decides
        if not given_model:
            return translate("Tools", "{name} records no embedding model, so it cannot be checked against the network's.").format(
                name=given_name
            ) + " " + decides
        if not network_model:
            return translate("Tools", "The network records no model, so {name} (model {model}) cannot be checked against it.").format(
                name=given_name, model=given_model
            ) + " " + decides
        if given_model != network_model:
            return translate("Tools", "{name} is of model {model}, but the network was made with {network}.").format(
                name=given_name, model=given_model, network=network_model
            ) + " " + decides
        return None
    if network_model and own_name and own_model is not None:
        if not own_model:
            return translate(
                "Tools", "With this field empty the Embedding Set {name} serves; it records no embedding model, so it cannot be checked against the network's ({network})."
            ).format(name=own_name, network=network_model) + " " + decides
        if own_model != network_model:
            return translate(
                "Tools",
                "With this field empty the Embedding Set {name} (model {model}) serves, but the network was made with {network}: choose the network's embeddings here.",
            ).format(name=own_name, model=own_model, network=network_model) + " " + decides
    return None


def isotonic_regression_switch_state(network_info, is_blast, default_tip=None):
    """Return the enabled state and explanatory tooltip for the isotonic regression plot switch."""
    enabled, note = isotonic_regression_switch_note(network_info, is_blast)
    if not enabled:
        return False, note
    fallback = translate(
        "Tools",
        "Show Isotonic Regression Plot: Displays a diagnostic chart of the imputation fit for sparse networks.\n"
        "Shows the isotonic fit of normalized network scores on length-adjusted pooled-embedding similarity, "
        "with the calibration pairs and their held-out check when Calibrated Imputation is on.",
    )
    return True, " ".join([note, default_tip or fallback])


def isotonic_regression_switch_note(network_info, is_blast):
    """Return the enabled state of the isotonic regression plot switch and what its tip says of the network."""
    if is_blast:
        return False, translate("Tools", "Isotonic regression plots are unavailable for BLAST networks.")

    if network_info is None:
        return False, translate(
            "Tools",
            "No network is selected. Select a valid network to determine whether "
            "an isotonic regression plot can be displayed.",
        )

    if network_info.status == "unknown":
        return False, _unknown_completeness_tip(network_info)

    if network_info.status == "complete":
        return False, translate(
            "Tools",
            "Complete network: {sequences:,} sequences and {observed:,}/{expected:,} "
            "observed pairs. All pairs are already observed, so isotonic regression "
            "and diagnostic plots are only available for sparse networks.",
        ).format(
            sequences=network_info.sequence_count, observed=network_info.edge_count,
            expected=network_info.expected_edge_count,
        )

    return True, _incomplete_network_summary(network_info)

def get_tool_titles():
    """Map tool script filenames to their display titles in the Markdown descriptions.

    Only the English pages count; a translation's headings name the same tools.
    """
    descriptions_dir = Help_Pages.HELP_PAGES_DIR
    heading_pattern = re.compile(
        r"^#\s+(.+?)\s+\(`([^`]+\.py)`\)\s*$"
    )
    titles = {}
    if not os.path.isdir(descriptions_dir):
        return titles

    for filename in os.listdir(descriptions_dir):
        if not filename.endswith(".md") or Help_Pages.is_translation(filename):
            continue
        description_path = os.path.join(descriptions_dir, filename)
        try:
            with open(description_path, "r", encoding="utf-8") as description_file:
                for line in description_file:
                    match = heading_pattern.match(line.strip())
                    if match:
                        title, script_name = match.groups()
                        titles[script_name] = title
        except OSError:
            continue
    return titles

def get_supported_embedding_models():
    """
    Scans the src/resources/pLM_models/ folder and parses all scripts
    statically via AST to dynamically build the list of supported embedding models.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    plugin_dir = os.path.join(current_dir, "resources", "pLM_models")
    try:
        return list(discover_model_execution_modes(plugin_dir))
    except Exception as error:
        print(f"Failed to discover pLM plugin metadata: {error}")
        return []


def get_embedding_model_execution_modes():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    plugin_dir = os.path.join(current_dir, "resources", "pLM_models")
    return discover_model_execution_modes(plugin_dir)


def get_embedding_model_display_names():
    """The readable name each model's plugin gives it; a model without one shows as its identifier."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    plugin_dir = os.path.join(current_dir, "resources", "pLM_models")
    try:
        return discover_model_display_names(plugin_dir)
    except Exception as error:
        print(f"Failed to discover pLM model display names: {error}")
        return {}


def get_embedding_model_usage_terms():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    plugin_dir = os.path.join(current_dir, "resources", "pLM_models")
    try:
        return discover_model_usage_terms(plugin_dir)
    except Exception as error:
        print(f"Failed to discover pLM model usage terms: {error}")
        return {}


# Ensure src/ (the directory containing all project modules) is on sys.path.
# This is needed when the script is run as a subprocess or from a different working directory.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# Fix High-DPI scaling
os.environ["QT_API"] = "pyside6"
os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"



from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QTabWidget, QFormLayout, QLineEdit, 
                             QPushButton, QMessageBox, QLabel, QScrollArea, QTextEdit,
                             QTextBrowser, QSplitter, QComboBox, QSlider, QDoubleSpinBox, 
                             QSpinBox, QFileDialog, QStyle, QStyleOptionSlider,
                             QSizePolicy, QFrame, QInputDialog, QStackedWidget)
from PySide6.QtCore import QEvent, Qt, QTimer
from desktop.Desktop_App import ResponsiveFieldLayout

# QtWebEngine ships inside the PySide6-Addons wheel, but its bundled Chromium
# links against system libraries that pip cannot install. On a stock Linux
# desktop the import below is the first thing that fails. Keep the module
# importable on that path so __main__ can report which package is missing
# instead of dumping a traceback; ResponsiveTextBrowser is never instantiated
# when QTWEBENGINE_IMPORT_ERROR is set.
try:
    from PySide6.QtWebEngineWidgets import QWebEngineView
    QTWEBENGINE_IMPORT_ERROR = None
except ImportError as exc:
    QWebEngineView = object
    QTWEBENGINE_IMPORT_ERROR = str(exc)

from PySide6.QtGui import QColor, QIcon
from desktop.Desktop_App import (
    AppearanceButton,
    WEB_MONOSPACE_FONT_STACK,
    WEB_UI_FONT_STACK,
    add_combo_options,
    apply_appearance_mode_in_place,
    apply_high_contrast_in_place,
    apply_saved_theme,
    apply_theme_color_in_place,
    apply_window_titlebar_theme,
    choose_appearance_mode,
    combo_value,
    configured_appearance_mode,
    configure_qt_application_fonts,
    choose_high_contrast,
    choose_language,
    choose_theme_color,
    install_appearance_watcher,
    install_translations,
    installed_language,
    language_selector_row,
    language_web_font_css,
    LanguageFollower,
    LanguageSelector,
    redraw_in_language,
    resolved_dark_mode,
    select_combo_value,
    startup_language,
    SteadyPopupComboBox,
    HighContrastButton,
    ThemeColorButton,
    TOOLS_THEME_SETTING,
)
from desktop.Blast_Directory_Control import BlastDirectoryControl
from desktop.Tip_Panel import (
    MISSING,
    Code,
    CodeList,
    Field,
    FieldTip,
    LiveNote,
    PanelHeightAtFirstLayout,
    SpacedTipLabel,
    Tip,
    TipNote,
    TipOption,
    free_bytes,
    tip_plain,
    tooltip_text,
    with_note,
)
from desktop.Studio_Theme import (
    TOKENS,
    CardShadows,
    IconLabel,
    add_hint_icon,
    high_contrast,
    icon_button,
    icon_svg,
    is_dark,
    prepare_tab_widget,
    set_role,
    theme_color,
    tinted_tokens,
)


def confirm_model_usage_terms(parent, model_name, terms):
    """Prompt once per model-and-license fingerprint and persist an opt-in."""
    if is_model_license_accepted(model_name, terms):
        return True

    while True:
        dialog = QMessageBox(parent)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle(translate("Tools", "External Model License"))
        dialog.setText(
            translate("Tools", "{model} weights require separate publisher terms.").format(
                model=get_embedding_model_display_names().get(model_name, model_name)
            )
        )
        dialog.setInformativeText(model_usage_terms_message(model_name, terms).display())
        accept_button = dialog.addButton(
            translate("Tools", "I Accept These Terms"),
            QMessageBox.ButtonRole.AcceptRole,
        )
        view_button = dialog.addButton(
            translate("Tools", "View License"),
            QMessageBox.ButtonRole.ActionRole,
        )
        cancel_button = dialog.addButton(
            QMessageBox.StandardButton.Cancel,
        )
        dialog.setDefaultButton(cancel_button)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is view_button:
            Desktop_Open.open_url(terms["license_url"])
            continue
        if clicked is not accept_button:
            return False
        record_model_license_acceptance(model_name, terms)
        return True


def _selection_supports_tf32(device_selection, candidates=None):
    """Return whether the effective device selection can execute TF32."""
    candidates = (
        Hardware_Utils.get_available_devices()
        if candidates is None
        else list(candidates)
    )
    normalized = Hardware_Utils.normalize_device_selection(device_selection)
    if normalized == "auto":
        eligible = candidates
    else:
        eligible = [
            candidate for candidate in candidates
            if candidate.spec == normalized
        ]
    return any(
        candidate.backend == "cuda" and is_nvidia_cuda(candidate.device)
        for candidate in eligible
    )


def _selection_supports_bf16(device_selection, candidates=None):
    """Return whether any effective accelerator passes the BF16 probe."""
    candidates = (
        Hardware_Utils.get_available_devices()
        if candidates is None
        else list(candidates)
    )
    normalized = Hardware_Utils.normalize_device_selection(device_selection)
    eligible = (
        candidates
        if normalized == "auto"
        else [candidate for candidate in candidates if candidate.spec == normalized]
    )
    return any(
        not candidate.is_cpu
        and bf16_accelerator_support(candidate.device)[0]
        for candidate in eligible
    )


def _sync_tf32_precision_option(device_combo, precision_combo, candidates=None):
    """Synchronize device-dependent TF32 and BF16 precision choices."""
    selection = device_combo.currentData()
    available = _selection_supports_tf32(selection, candidates)
    tf32_index = precision_combo.findData("tf32")
    current_value = precision_combo.currentData()
    if not available:
        if current_value == "tf32":
            auto_index = precision_combo.findData("automatic_32bit")
            precision_combo.setCurrentIndex(max(0, auto_index))
        if tf32_index >= 0:
            precision_combo.removeItem(tf32_index)
    elif tf32_index < 0:
        precision_combo.addItem(translate("Tools", TF32_PRECISION_LABEL), "tf32")
    precision_combo.setProperty("tf32Available", available)
    bf16_available = _selection_supports_bf16(selection, candidates)
    bf16_index = precision_combo.findData("bf16")
    current_value = precision_combo.currentData()
    if not bf16_available and bf16_index >= 0 and current_value != "bf16":
        precision_combo.removeItem(bf16_index)
    elif bf16_available and bf16_index < 0:
        precision_combo.addItem(translate("Tools", BF16_PRECISION_LABEL), "bf16")
    precision_combo.setProperty("bf16Available", bf16_available)
    return available


def _sync_alignment_tiled_option(
    device_combo, execution_combo, candidates=None, *, allow_mps=False
):
    """Expose tiled execution when the selected accelerator supports it."""
    candidates = (
        Hardware_Utils.get_available_devices()
        if candidates is None
        else list(candidates)
    )
    selection = device_combo.currentData()
    normalized = Hardware_Utils.normalize_device_selection(selection)
    eligible = [
        candidate
        for candidate in candidates
        if not candidate.is_cpu
        and (allow_mps or candidate.backend != "mps")
        and tiled_accelerator_support(
            candidate.device, require_memory=True
        )[0]
    ]
    if normalized != "auto":
        eligible = [
            candidate for candidate in eligible if candidate.spec == normalized
        ]
    hide_tiled = not eligible
    tiled_index = execution_combo.findData("tiled")
    if hide_tiled:
        if execution_combo.currentData() == "tiled":
            auto_index = execution_combo.findData("auto")
            execution_combo.setCurrentIndex(max(0, auto_index))
        tiled_index = execution_combo.findData("tiled")
        if tiled_index >= 0:
            execution_combo.removeItem(tiled_index)
    elif tiled_index < 0:
        add_combo_options(execution_combo, ["tiled"], execution_mode_labels(["tiled"]))
    available = not hide_tiled
    execution_combo.setProperty("tiledAvailable", available)
    return available


QTWEBENGINE_MISSING_MESSAGE = QT_TRANSLATE_NOOP("Tools", """EMAP-SSN Tools could not load QtWebEngine, which renders the documentation panel.

  {error}

QtWebEngine is installed with PySide6, but its bundled Chromium needs system
libraries that pip cannot provide. Install them, then start EMAP-SSN Tools again.

Ubuntu / Debian:
  sudo apt install libnss3 libnspr4 libxcomposite1 libxdamage1 libxrandr2 \\
                   libxkbcommon-x11-0 libxtst6 libgbm1 libegl1 libxslt1.1 \\
                   libasound2t64 libcups2t64

  On Ubuntu 22.04, Debian 12 and older, use libasound2 and libcups2 instead --
  the t64 names exist only on Ubuntu 24.04+, Debian 13+ and distributions built
  on them, such as Linux Mint 22.

Fedora / RHEL:
  sudo dnf install nss nspr libXcomposite libXdamage libXrandr \\
                   libxkbcommon-x11 libXtst mesa-libgbm mesa-libEGL libxslt \\
                   alsa-lib cups-libs

The first line above names the exact library that failed to load; if it is not
covered by these commands, install the package that provides it.""")

class ResponsiveTextBrowser(QWebEngineView):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._help_html_content = None
        self._help_base_url = None
        self._last_page_html = None
        self._page_loaded = False
        self.setZoomFactor(1.0)
        # The window's colour shows until Chromium draws its first page (never
        # a black flash), and around the page's rounded card after.
        self.setAutoFillBackground(True)
        self.page().setBackgroundColor(QColor(TOKENS["window"]))
        self.loadFinished.connect(self._on_page_load_finished)
        # Warm up the Chromium renderer with a blank page in that colour
        super().setHtml(f"<html><body style='background:{TOKENS['window']}'></body></html>")

    def _on_page_load_finished(self, ok):
        self._page_loaded = bool(ok) and self._help_html_content is not None
        
    def setReadOnly(self, read_only):
        pass
        
    def font(self):
        from PySide6.QtGui import QFont
        return QFont()
        
    def setFont(self, font):
        pass
        
    @staticmethod
    def page_theme_css(language):
        """The CSS rules styling the help panel's card in the current Studio theme and language."""
        # The page is a card, as the settings beside it are (desktop.Studio_Theme):
        # the card scrolls inside its border, the window's colour around its
        # corners, and every colour is one of the theme's tokens, its greys
        # tinted in the theme colour (tinted_tokens) but for its icons' (ICON).
        page_style = """
        html, body {
            margin: 0;
            height: 100%;
            background: __WINDOW__;
            color-scheme: __COLOR_SCHEME__;
        }
        body {
            font-family: __UI_FONT_STACK__;
            font-size: 13.5px;
            line-height: 1.5;
            color: __TEXT_SOFT__;
        }
        .help-card {
            position: fixed;
            inset: 0;
            overflow: auto;
            box-sizing: border-box;
            background: __SURFACE__;
            border: 1px solid __BORDER__;
            border-radius: __RADIUS_CARD__px;
        }
        /* Scroll bars as the window's: an 8 px handle, 2 px from the edge, kept off the corners. */
        .help-card::-webkit-scrollbar { width: 10px; height: 10px; }
        .help-card::-webkit-scrollbar-track { background: transparent; margin: 6px; }
        .help-card::-webkit-scrollbar-corner { background: transparent; }
        .help-card::-webkit-scrollbar-thumb {
            background-color: __SCROLL__;
            background-clip: padding-box;
            border: 0px solid transparent;
            border-radius: 5px;
        }
        .help-card::-webkit-scrollbar-thumb:vertical { border-right-width: 2px; min-height: 32px; }
        .help-card::-webkit-scrollbar-thumb:horizontal { border-bottom-width: 2px; min-width: 32px; }
        .help-card::-webkit-scrollbar-thumb:hover { background-color: __SCROLL_HOVER__; }
        /* The page wraps to the pane however narrow it is: an over-long word, such
           as a script name, breaks rather than widening the page past the pane. */
        .help-page {
            padding: 20px 24px 24px;
            max-width: 800px;
            margin: 0 auto;
            overflow-wrap: break-word;
        }
        .help-page > :first-child {
            margin-top: 0;
        }
        h1, h2, h3, h4, h5, h6 {
            margin-top: 24px;
            margin-bottom: 16px;
            font-weight: 600;
            line-height: 1.25;
            color: __TEXT__;
        }
        h1 {
            font-size: 1.8em;
            padding-bottom: 0.3em;
            border-bottom: 1px solid __BORDER__;
        }
        h2 {
            font-size: 1.4em;
            padding-bottom: 0.3em;
            border-bottom: 1px solid __BORDER__;
        }
        h3 {
            font-size: 1.15em;
        }
        /* A heading's Lucide icon (add_help_heading_icons), drawn in the colour set here. */
        .heading-icon {
            display: inline-block;
            width: 0.95em;
            height: 0.95em;
            margin-right: 0.4em;
            vertical-align: -0.12em;
            color: __ICON__;
        }
        .heading-icon svg {
            display: block;
            width: 100%;
            height: 100%;
        }
        p, ul, ol {
            margin-top: 0;
            margin-bottom: 16px;
        }
        li {
            margin-top: 0.25em;
        }
        a {
            color: __ACCENT__;
        }
        code {
            font-family: __MONOSPACE_FONT_STACK__;
            font-size: 85%;
            background-color: __SURFACE_MUTED__;
            padding: 2px 0.4em;
            border-radius: max(6px, 0.6em);
            color: __TEXT__;
            overflow-wrap: anywhere;
        }
        pre {
            font-family: __MONOSPACE_FONT_STACK__;
            font-size: 85%;
            padding: 16px;
            line-height: 1.45;
            background-color: __WINDOW__;
            border-radius: __RADIUS__px;
            border: 1px solid __BORDER__;
            margin-bottom: 16px;
            overflow: auto;
        }
        pre code {
            padding: 0;
            background-color: transparent;
            overflow-wrap: normal;
        }
        .table-scroll {
            overflow-x: auto;
            margin-bottom: 16px;
        }
        .table-scroll::-webkit-scrollbar { height: 10px; }
        .table-scroll::-webkit-scrollbar-thumb {
            background-color: __SCROLL__;
            background-clip: padding-box;
            border: 0px solid transparent;
            border-top-width: 2px;
            border-radius: 5px;
        }
        table {
            border-collapse: collapse;
            border: 1px solid __BORDER__;
            width: 100%;
            margin: 0;
        }
        table th {
            font-weight: 600;
            color: __TEXT__;
            background-color: __WINDOW__;
            border: 1px solid __BORDER__;
            padding: 6px 10px;
            text-align: left;
        }
        table td {
            border: 1px solid __BORDER__;
            padding: 6px 10px;
            text-align: left;
        }
        details {
            border: 1px solid __BORDER__;
            border-radius: __RADIUS__px;
            padding: 12px 16px;
            margin-top: 15px;
            margin-bottom: 15px;
            background-color: __WINDOW__;
        }
        summary {
            font-weight: 600;
            font-size: 110%;
            cursor: pointer;
            color: __ACCENT__;
            outline: none;
        }
        summary::marker {
            color: __ICON__;
        }
        details[open] {
            background-color: __SURFACE__;
        }
        details[open] summary {
            border-bottom: 1px solid __BORDER__;
            padding-bottom: 8px;
            margin-bottom: 12px;
        }
        """
        for name, value in (
            ("UI_FONT_STACK", WEB_UI_FONT_STACK),
            ("MONOSPACE_FONT_STACK", WEB_MONOSPACE_FONT_STACK),
            ("COLOR_SCHEME", "dark" if is_dark() else "light"),
            ("ICON", TOKENS["text_subtle"]),
            *((token.upper(), value) for token, value in tinted_tokens().items()),
        ):
            page_style = page_style.replace(f"__{name}__", str(value))
        return (
            f"{language_web_font_css(language, 'fonts/desktop/')}\n"
            f"                {page_style}{Help_Pages.parameter_table_css(tinted_tokens())}"
        )

    @classmethod
    def page_html(cls, html_content, language):
        """The help panel's page around html_content, in language's bundled font, if it has one.

        Its links are relative to src/resources/, the baseUrl setHtml gives it.
        """
        theme_css = cls.page_theme_css(language)
        # A language with a bundled font draws its script in it; English stays as it was.
        tag = language_tag(language)
        return f"""
        <!DOCTYPE html>
        <html{f' lang="{tag}"' if tag else ''}>
        <head>
            <meta charset="utf-8">
            <link rel="stylesheet" href="fonts/fonts.css">
            <style id="studio-help-theme">
                {theme_css}
            </style>
            <!-- KaTeX is vendored under src/resources so math renders offline.
                 These paths are relative to the baseUrl set below. -->
            <link rel="stylesheet" href="katex.min.css">
            <script defer src="katex.min.js"></script>
            <script defer src="katex-auto-render.min.js"
                    onload="renderMathInElement(document.body, {{
                        delimiters: [
                            {{left: '$$', right: '$$', display: true}},
                            {{left: '$', right: '$', display: false}},
                            {{left: '\\\\(', right: '\\\\)', display: false}},
                            {{left: '\\\\[', right: '\\\\]', display: true}}
                        ],
                        throwOnError : false
                    }});"></script>
        </head>
        <body>
            <div class="help-card"><main class="help-page">
            {html_content}
            </main></div>
        </body>
        </html>
        """

    def setHtml(self, html_content, baseUrl=None):
        self._help_html_content = html_content
        self._help_base_url = baseUrl
        self._page_loaded = False
        full_html = self.page_html(html_content, installed_language())
        self._last_page_html = full_html
        # The vendored KaTeX assets are referenced relatively, so the page needs a
        # baseUrl pointing at src/resources/. Without one, setHtml() resolves
        # against about:blank and the relative paths silently fail to load.
        if not baseUrl:
            from PySide6.QtCore import QUrl
            resources_dir = os.path.join(_SRC_DIR, "resources")
            baseUrl = QUrl.fromLocalFile(resources_dir + os.sep)
        super().setHtml(full_html, baseUrl)

    def refresh_theme(self):
        """Update the help card's backing colour and stylesheet in place for the current Studio theme."""
        page = self.page()
        if page is not None:
            page.setBackgroundColor(QColor(TOKENS["window"]))
        content = getattr(self, "_help_html_content", None)
        if content is None:
            super().setHtml(f"<html><body style='background:{TOKENS['window']}'></body></html>")
            return
        language = installed_language()
        css = self.page_theme_css(language)
        self._last_page_html = self.page_html(content, language)
        if getattr(self, "_page_loaded", False) and page is not None:
            js = (
                "(function(css){"
                "var el=document.getElementById('studio-help-theme');"
                "if(!el){el=document.createElement('style');el.id='studio-help-theme';document.head.appendChild(el);}"
                "el.textContent=css;"
                "})(" + json.dumps(css) + ");"
            )
            page.runJavaScript(js)
        else:
            self.setHtml(content, getattr(self, "_help_base_url", None))

class NoScrollComboBox(SteadyPopupComboBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    def wheelEvent(self, e):
        e.ignore()

class NoScrollSlider(QSlider):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        
    def wheelEvent(self, e):
        e.ignore()
        
    def mousePressEvent(self, event):
        from PySide6.QtCore import Qt
        if event.button() == Qt.MouseButton.LeftButton:
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            sr = self.style().subControlRect(QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, self)
            
            # If the user clicked the track (not the handle itself), calculate the jump
            if not sr.contains(event.pos()):
                val = self.style().sliderValueFromPosition(self.minimum(), self.maximum(), int(event.position().x()), self.width())
                self.setValue(val)
                event.accept()
                return
        super().mousePressEvent(event)

class NoScrollSpinBox(QSpinBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(28)
    def wheelEvent(self, e):
        e.ignore()

class NoScrollDoubleSpinBox(QDoubleSpinBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(28)
    def wheelEvent(self, e):
        e.ignore()


def _logical_cpu_note(field):
    """What this computer offers a CPU Workers field: its logical CPUs."""
    return LiveNote(translate("Tools", "This computer has %n logical CPU(s).", None, MAX_CORES))


def _host_cache_note(field):
    """What AUTO would give a Host Cache field now: the same budget a run resolves for it."""
    budget = resolve_host_cache_bytes("auto") / GIB
    available = system_memory_bytes()[1] / GIB
    return LiveNote(
        translate("Tools", "AUTO would use {budget} now, with {available} of memory available."),
        {"budget": Code(f"{budget:.1f} GiB"), "available": Code(f"{available:.1f} GiB")},
    )


def _detected_devices_note(field):
    """The live note of a device dropdown: the devices it found on this computer, by name."""
    combo = field.widget
    names = [
        combo.itemText(index) for index in range(combo.count())
        if combo.itemData(index, NAME_ITEM_ROLE)
    ]
    if not names:
        return None
    return LiveNote(translate("Tools", "Detected devices: {devices}"), {"devices": CodeList(names)})


def _field_folder(field):
    """The absolute folder a directory field names now (relative paths start at the project root), or ""."""
    widget = field.widget
    edit = widget if isinstance(widget, QLineEdit) else getattr(widget, "line_edit", None)
    typed = edit.text().strip() if edit is not None else ""
    if not typed:
        return ""
    folder = os.path.expanduser(typed)
    if not os.path.isabs(folder):
        folder = os.path.join(_PROJECT_ROOT, folder)
    return os.path.abspath(folder)


def _folder_note(field):
    """The live note of a directory field: the folder it resolves to now."""
    folder = _field_folder(field)
    if not folder:
        return None
    return LiveNote(translate("Tools", "Resolves to {folder}."), {"folder": Code(folder)})


def _folder_space_note(field):
    """The live notes of a directory that gets large files: its folder, and the room free on its drive."""
    notes = [_folder_note(field)]
    free = free_bytes(_field_folder(field)) if notes[0] is not None else None
    if free is not None:
        notes.append(LiveNote(
            translate("Tools", "{free} free on its drive."), {"free": Code(f"{free / GIB:.1f} GiB")}
        ))
    return notes


def tool_tip_entry(tip, key, label, widget, default=MISSING):
    """What tip_db holds for a tool setting: plain text as it is, a Tip with the field it describes.

    A setting with no tip of its own still shows its title, default, range and key.
    """
    if tip is None:
        tip = Tip("")
    if isinstance(tip, Tip):
        return FieldTip(tip, Field(key=key, label=label, widget=widget, default=default))
    return tip


def set_tip_tooltip(widget, entry):
    """Give widget the plain text of a tip_db entry as its tooltip, and remember it was the entry's.

    A tooltip changed afterwards (a message about the widget's state) then shows
    in the panel instead of the entry.
    """
    text = tooltip_text(entry)
    widget.setToolTip(text)
    widget.setProperty("registeredTooltip", text)


class HostCacheControl(QWidget):
    """Auto/manual host-cache selector with a linear GiB slider."""

    def __init__(self, value="auto", parent=None):
        super().__init__(parent)
        control_layout = QHBoxLayout(self)
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(12)

        self.auto_button = ToggleSwitch(translate("Tools", "AUTO ON"), translate("Tools", "AUTO OFF"))
        self.auto_button.setObjectName("hostCacheAutoButton")
        self.auto_button.setAccessibleName(translate("Tools", "Automatic host cache"))

        self.slider = NoScrollSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("hostCacheSlider")
        self.slider.setAccessibleName(translate("Tools", "Host cache size linear slider"))
        self.slider.setRange(0, HOST_CACHE_SLIDER_STEPS)
        self.slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider.setTickInterval(HOST_CACHE_SLIDER_STEPS // 4)

        self.spinbox = NoScrollDoubleSpinBox()
        self.spinbox.setObjectName("hostCacheSpinBox")
        self.spinbox.setAccessibleName(translate("Tools", "Host cache size in GiB"))
        self.spinbox.setRange(0.0, HOST_CACHE_MAX_GB)
        self.spinbox.setDecimals(1)
        self.spinbox.setSingleStep(1.0)
        self.spinbox.setFixedWidth(78)

        control_layout.addWidget(self.auto_button)
        control_layout.addWidget(self.slider, 1)
        control_layout.addWidget(self.spinbox)

        is_auto = str(value).strip().lower() == "auto"
        try:
            manual_value = float(value) if not is_auto else HOST_CACHE_MAX_GB
        except (TypeError, ValueError):
            is_auto = True
            manual_value = HOST_CACHE_MAX_GB
        if not math.isfinite(manual_value):
            is_auto = True
            manual_value = HOST_CACHE_MAX_GB
        manual_value = min(HOST_CACHE_MAX_GB, max(0.0, manual_value))

        self.slider.valueChanged.connect(self._sync_spinbox_from_slider)
        self.spinbox.valueChanged.connect(self._sync_slider_from_spinbox)
        self.auto_button.toggled.connect(self._apply_auto_state)

        self.spinbox.setValue(manual_value)
        self._sync_slider_from_spinbox(manual_value)
        self.auto_button.setChecked(is_auto)
        self._apply_auto_state(is_auto)

    @staticmethod
    def slider_position_for_gb(value):
        value = min(HOST_CACHE_MAX_GB, max(0.0, float(value)))
        return round(value * HOST_CACHE_SLIDER_SCALE)

    @staticmethod
    def gb_for_slider_position(position):
        position = min(
            HOST_CACHE_SLIDER_STEPS,
            max(0, int(position)),
        )
        return position / HOST_CACHE_SLIDER_SCALE

    def _sync_spinbox_from_slider(self, position):
        value = round(self.gb_for_slider_position(position), 1)
        self.spinbox.blockSignals(True)
        self.spinbox.setValue(value)
        self.spinbox.blockSignals(False)

    def _sync_slider_from_spinbox(self, value):
        position = self.slider_position_for_gb(value)
        self.slider.blockSignals(True)
        self.slider.setValue(position)
        self.slider.blockSignals(False)

    def _apply_auto_state(self, enabled):
        self.slider.setEnabled(not enabled)
        self.spinbox.setEnabled(not enabled)

    def setting_value(self):
        if self.auto_button.isChecked():
            return "auto"
        value = float(self.spinbox.value())
        return int(value) if value.is_integer() else value

class DynamicComboBox(SteadyPopupComboBox):
    def __init__(self, folder, ext, include_ext=False, exclude_str=None, parent=None, optional=False):
        super().__init__(parent)
        self.folder = folder
        self.ext = ext
        self.include_ext = include_ext
        self.exclude_str = exclude_str
        # An optional chooser lists a blank entry first; choosing it means no file, saved as an empty value.
        self.optional = optional

    def chosen(self):
        """The file the chooser stands for, "" for the optional chooser's blank entry."""
        if self.optional and self.currentIndex() == 0 and self.currentData() == "":
            return ""
        return self.currentData() or self.currentText()

    def wheelEvent(self, e):
        e.ignore()

    def populate(self):
        current_text = self.currentText()
        current_index = self.currentIndex()
        # A saved file the folder doesn't list stays selected (see select_file).
        kept_file = self.currentData()
        signals_were_blocked = self.blockSignals(True)
        try:
            self.clear()
            options = []
            if self.optional:
                self.addItem("", "")  # Blank: no file, as Config's file choosers do.
            if os.path.exists(self.folder):
                for f in os.listdir(self.folder):
                    if f.endswith(self.ext):
                        # --- NEW: Skip files containing the exclusion string ---
                        if self.exclude_str and self.exclude_str in f:
                            continue
                        # -------------------------------------------------------
                        if self.include_ext:
                            options.append(f)
                        else:
                            options.append(f.replace(self.ext, ""))
            self.addItems(options)
            for index in range(1 if self.optional else 0, self.count()):
                mark_name_item(self, index)  # File names, which no language translates.
            if kept_file:
                self.select_file(kept_file)
            elif current_text:
                idx = self.findText(current_text)
                if idx >= 0:
                    self.setCurrentIndex(idx)
        finally:
            self.blockSignals(signals_were_blocked)

        if not signals_were_blocked:
            refreshed_index = self.currentIndex()
            refreshed_text = self.currentText()
            if refreshed_index != current_index:
                self.currentIndexChanged.emit(refreshed_index)
            if refreshed_text != current_text:
                self.currentTextChanged.emit(refreshed_text)

    def select_file(self, name):
        """Select the saved file name, adding it when the folder doesn't list it.

        An added file that exists, such as one saved by its full path, shows as
        it is. One that no longer exists shows as unavailable, as a removed
        model does, instead of the folder's first file taking its place unseen.
        The added item holds the file as its data, and stays selected when the
        dropdown lists its folder again.
        """
        index = self.findText(name)
        if index < 0:
            if os.path.isfile(os.path.join(self.folder, name)):
                self.addItem(name, name)
                mark_name_item(self, self.count() - 1)
            else:
                self.addItem(translate("Tools", "Unavailable saved file [{file}]").format(file=name), name)
            index = self.count() - 1
        self.setCurrentIndex(index)

    def missing_file(self):
        """The selected saved file if it is not in the folder, else None."""
        kept_file = self.currentData()
        if kept_file and not os.path.isfile(os.path.join(self.folder, kept_file)):
            return kept_file
        return None

    def showPopup(self):
        self.populate()
        super().showPopup()


def bind_custom_blast_column_controls(inputs, row_widgets):
    """Enable custom BLAST column controls only for the custom layout.

    The score is read from one column only: the E-value column, or with the EFI
    alignment score the bit score column. The other stays disabled.
    """
    layout_input = inputs.get("BLAST_LAYOUT")
    custom_names = ("QUERY_COLUMN", "SUBJECT_COLUMN", "EVALUE_COLUMN", "BITSCORE_COLUMN")
    if not layout_input or any(name not in inputs for name in custom_names):
        return

    layout_combo = layout_input["widget"]
    score_input = inputs.get("SCORE_METRIC")
    score_combo = score_input["widget"] if score_input else None

    def selected(combo):
        return combo.currentData() if combo.property("persistItemData") else combo.currentText()

    def sync_custom_blast_columns(current_text=None):
        custom = selected(layout_combo) == "custom_columns"
        efi = score_combo is not None and selected(score_combo) == "efi_alignment_score"
        for name in custom_names:
            if name == "EVALUE_COLUMN":
                enabled = custom and not efi
            elif name == "BITSCORE_COLUMN":
                enabled = custom and efi
            else:
                enabled = custom
            inputs[name]["widget"].setEnabled(enabled)
            label = row_widgets.get(name, (None, None))[0]
            if label is not None:
                label.setEnabled(enabled)

    layout_combo.currentTextChanged.connect(sync_custom_blast_columns)
    if score_combo is not None:
        score_combo.currentTextChanged.connect(sync_custom_blast_columns)
    sync_custom_blast_columns()

def follow_field_order_in_tab_order(inputs, order):
    """Make Tab visit the fields in the order they have on the card, left to right.

    Moving a field into a shared row reparents its widgets, which puts them out of
    step with the rows above and below. The controls of one field keep the order
    they have among themselves.
    """
    owner = {}
    for index, name in enumerate(order):
        widget = inputs[name]["widget"]
        for member in [widget] + widget.findChildren(QWidget):
            owner[member] = index
    first = inputs[order[0]]["widget"]
    members = {}
    current = first
    while True:
        index = owner.get(current)
        if index is not None and current.focusPolicy() != Qt.FocusPolicy.NoFocus:
            members.setdefault(index, []).append(current)
        current = current.nextInFocusChain()
        if current is first:
            break
    chain = [widget for index in sorted(members) for widget in members[index]]
    for before, after in zip(chain, chain[1:]):
        QWidget.setTabOrder(before, after)


def render_markdown_with_math(text):
    # The parser misses a fenced block indented under a list item: set it aside, and put it back below (Help_Pages)
    text, fenced_blocks = Help_Pages.stash_indented_fences(text)
    # Temporarily hide display math ($$ ... $$) and inline math ($ ... $) from the markdown parser
    block_math = []
    inline_math = []
    
    # Replace display math
    def block_repl(match):
        placeholder = f"<!--BLOCK_MATH_{len(block_math)}-->"
        block_math.append(match.group(0))
        return placeholder
    
    # We use re.DOTALL to handle multi-line display math blocks
    text = re.sub(r"\$\$(.*?)\$\$", block_repl, text, flags=re.DOTALL)
    
    # Replace inline math
    def inline_repl(match):
        placeholder = f"<!--INLINE_MATH_{len(inline_math)}-->"
        inline_math.append(match.group(0))
        return placeholder
        
    text = re.sub(r"(?<!\\)\$(?!\$)(.*?)(?<!\\)\$", inline_repl, text)
    
    # Compile markdown to HTML
    html = markdown.markdown(text, extensions=['tables', 'fenced_code', 'md_in_html'])
    # A table wider than the pane scrolls on its own; Parameter tables share one column width (Help_Pages).
    html = Help_Pages.mark_parameter_tables(html.replace("<table>", '<div class="table-scroll"><table>').replace("</table>", "</table></div>"))
    
    # Restore inline math
    for i, math_str in enumerate(inline_math):
        html = html.replace(f"<!--INLINE_MATH_{i}-->", math_str)
        
    # Restore display math
    for i, math_str in enumerate(block_math):
        html = html.replace(f"<!--BLOCK_MATH_{i}-->", math_str)

    # Each set-aside block is a code block again, taking the place of its marker and of a paragraph end the marker may have left
    for i, block in enumerate(fenced_blocks):
        code = markdown.markdown(block, extensions=['fenced_code'])
        html = re.sub(rf"(?:<p>)?<!--FENCE_{i}-->(?:</p>)?", lambda _match: code, html)

    return html


_HELP_HEADING = re.compile(r"<h([1-6])>(.*?)</h\1>", re.S)
_HELP_HEADING_SCRIPT = re.compile(r"<code>([\w.]+\.py)</code>")


def inline_icon_svg(name):
    """A bundled Lucide icon as one line of inline SVG, its strokes in the CSS colour (currentColor)."""
    svg = re.sub(r"<!--.*?-->", "", icon_svg(name), flags=re.S)
    svg = re.sub(r">\s+<", "><", " ".join(svg.split()))
    return svg.replace("<svg ", '<svg aria-hidden="true" focusable="false" ', 1)


def add_help_heading_icons(page_html, headings=None):
    """Put an icon before each heading of a rendered help page that has one.

    A heading that names a tool's script, as a help page's title does, gets
    the tool's icon (TOOL_ICONS). Any other heading whose text is in
    HELP_HEADING_ICONS, or in ``headings`` (its text to an icon's name), gets
    that icon. The Markdown stays plain: the icons are added to its HTML.
    """
    known = {**HELP_HEADING_ICONS, **(headings or {})}

    def with_icon(match):
        level, inner = match.groups()
        script = _HELP_HEADING_SCRIPT.search(inner)
        if script:
            name = TOOL_ICONS.get(script.group(1))
        else:
            name = known.get(html.unescape(re.sub(r"<[^>]+>", "", inner)).strip())
        if not name:
            return match.group(0)
        icon = f'<span class="heading-icon">{inline_icon_svg(name)}</span>'
        return f"<h{level}>{icon}{inner}</h{level}>"

    return _HELP_HEADING.sub(with_icon, page_html)


class ToolTitleLabel(QLabel):
    """A card's title, after its icon.

    The icon sits in the label's left margin, so the title starts where the
    card's fields start and its text follows the icon. The icon stays level
    with the first line when the title wraps.
    """

    def __init__(self, text, icon_name, parent=None):
        super().__init__(text, parent)
        self.setObjectName("toolTitle")
        set_role(self, "title")
        self.icon = IconLabel(icon_name, TOOL_TITLE_ICON_SIZE, parent=self)
        self.icon.setObjectName("toolTitleIcon")
        self.icon.setProperty("iconName", icon_name)
        self.setContentsMargins(TOOL_TITLE_ICON_SIZE + TOOL_TITLE_ICON_GAP, 0, 0, 0)

    def _place_icon(self):
        contents = self.contentsRect()
        metrics = self.fontMetrics()
        line = metrics.height()
        text = line
        if self.wordWrap():
            text = metrics.boundingRect(contents, Qt.TextFlag.TextWordWrap, self.text()).height()
        top = contents.top() + max(0, (contents.height() - text) // 2)
        self.icon.move(0, top + (line - TOOL_TITLE_ICON_SIZE) // 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_icon()


def tool_tab_page():
    """A tab's scrolling page, (scroll area, page, its layout): sections on the tab's card."""
    page = QWidget()
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidget(page)
    layout = QVBoxLayout(page)
    margin = TOOLS_TAB_CONTENT_MARGIN
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(0)
    return scroll, page, layout


def tool_section():
    """A tool's section of a tab, (frame, its form): drawn on the tab's card, not a card itself."""
    section = QFrame()
    section.setObjectName("toolSectionCard")
    layout = QFormLayout(section)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setHorizontalSpacing(TOOLS_FORM_HORIZONTAL_SPACING)
    layout.setVerticalSpacing(TOOLS_FORM_ROW_SPACING)
    return section, layout


def add_tool_section(page_layout, section):
    """Add a section to a tab's page, after a hairline if a section comes before it."""
    if page_layout.count():
        wrapper = QWidget()
        wrapper_layout = QVBoxLayout(wrapper)
        padding = TOOLS_SECTION_SEPARATOR_PADDING
        wrapper_layout.setContentsMargins(0, padding, 0, padding)
        separator = QFrame()
        separator.setObjectName("toolSectionSeparator")
        separator.setFrameShape(QFrame.Shape.NoFrame)
        separator.setFixedHeight(TOKENS["separator_thickness"])
        separator.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        set_role(separator, "separator")
        wrapper_layout.addWidget(separator)
        page_layout.addWidget(wrapper)
    page_layout.addWidget(section)


def _saved_settings_document():
    """tools_settings.json as saved, or {} when it is missing or unusable.

    ToolsGUI reports an unusable file when its window opens (see
    report_settings_load_error), so the fields fall back to their defaults.
    """
    try:
        return read_shared_settings(_PROJECT_ROOT)
    except ToolSettingsError:
        return {}


def _starting_settings_document(window):
    """The values a Tools window starts from.

    A window redrawn in another language starts from what the window it
    replaces showed (ToolsGUI(carried=...)); any other starts as saved.
    """
    carried = getattr(window, "_carried", None)
    return carried["document"] if carried else _saved_settings_document()


def _dropdown_folder(window, dir_key):
    """The folder a file dropdown lists: its directory as the tools find it.

    The directory is the Directories tab's or, before that tab exists, the one
    the window starts from. A blank directory means the default, and a
    relative one is relative to the project root, not the working directory.
    """
    dir_inputs = getattr(window, "dir_inputs", None)
    if dir_inputs is not None and dir_key in dir_inputs:
        directory = dir_inputs[dir_key].text()
    else:
        directories = _starting_settings_document(window).get("DIRECTORIES")
        directory = directories.get(dir_key) if isinstance(directories, dict) else None
    directory = str(directory or "").strip() or DEFAULT_DIRECTORY_PATHS[dir_key]
    if not os.path.isabs(directory):
        directory = os.path.join(_PROJECT_ROOT, directory)
    return os.path.normpath(directory)


def _missing_saved_file(window, script_path):
    """(file, folder) of a saved file a tool's dropdown shows as unavailable, or None."""
    inputs = getattr(window, "script_data", {}).get(script_path, {}).get("inputs", {})
    for entry in inputs.values():
        if entry["type"] == "dropdown_from_folder":
            if not entry["widget"].isEnabled():
                continue
            combo = entry["widget"].combo
            missing = combo.missing_file()
            if missing:
                return missing, combo.folder
    return None


class ToolsGUI(QMainWindow):
    COMMON_TAB_VIEWPORT_MINIMUM_WIDTH = 600

    def __init__(self, carried=None):
        super().__init__()
        # carried: what a redraw in another language keeps (language_carry_over).
        self._carried = carried
        self.setWindowTitle(translate("Tools", TOOLS_DISPLAY_NAME))
        self.tool_titles = get_tool_titles()
        
        # Set Window Icon
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "logos", "tool_logo.ico")
        if not os.path.exists(icon_path):
            icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "logos", "tool_logo.png")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
            if icon_path.endswith(".ico"):  # the taskbar button shows this icon, not the large one of the desktop shortcut
                TaskbarIdentity(self, APP_USER_MODEL_IDS["tools"], icon_path,
                                translate("Tools", TOOLS_DISPLAY_NAME), launcher_relaunch_command("tools"))

        self.resize(850, 650)
        
        # --- CENTRALIZED SCRIPT TIPS DICTIONARY ---
        self.SCRIPT_TIPS = {
            "Sanitize_Sequences.py": {
                "INPUT_FASTA": Tip(
                    translate("Tools", "The raw FASTA sequence database to clean."),
                    details=(translate("Tools", "Uppercases residues, trims terminal non-residues, masks invalid characters with `X`, and deduplicates headers."),),
                ),
                "ENABLE_LENGTH_FILTER": Tip(
                    translate("Tools", "Toggle to filter sequences by amino acid length."),
                    details=(translate("Tools", "When enabled, only sequences within the minimum and maximum length bounds will be retained."),),
                ),
                "SHOW_LENGTH_HISTOGRAM": Tip(
                    translate("Tools", "Displays the length histogram of the sanitized sequences when the run ends."),
                    notes=(
                        TipNote("info", translate("Tools", "A run from a settings file (CLI or MCP) prints the same bins as a table instead. Turn off to skip both.")),
                    ),
                ),
                "OVER_WRITE": Tip(
                    translate("Tools", "Chooses whether the sanitized sequences replace the input FASTA file or go to a new file."),
                    options=(
                        TipOption(True, translate("Tools", "Replaces the input FASTA file with the sanitized sequences.")),
                        TipOption(False, translate("Tools", "Creates a new file named `<input_name>_sanitized.fasta` to preserve the original file.")),
                    ),
                ),
                "REMOVE_BY_HEADER_STRING": Tip(
                    translate("Tools", "Case-sensitive substring filter on raw headers."),
                    details=(translate("Tools", "Sequences containing this exact text (e.g. `fragment`, `partial`) are discarded. Leave blank to disable."),),
                ),
                "MIN_SEQ_LENGTH": Tip(
                    translate("Tools", "Lower length bound (inclusive) in amino acids."),
                    details=(translate("Tools", "Sequences shorter than this threshold will be discarded during sanitization."),),
                ),
                "MAX_SEQ_LENGTH": Tip(
                    translate("Tools", "Upper length bound (inclusive) in amino acids."),
                    details=(translate("Tools", "Sequences longer than this threshold will be discarded during sanitization."),),
                ),
            },
            "Generate_Embeddings.py": {
                "INPUT_FASTA": Tip(
                    translate("Tools", "FASTA sequence database to embed."),
                    details=(translate("Tools", "Records are sanitized in memory (uppercased, invalid residues masked, duplicates merged) before model inference."),),
                ),
                "MODEL_NAME": Tip(
                    translate("Tools", "Protein language model (pLM) architecture used to generate residue embeddings."),
                    details=(translate("Tools", "Supports local ESM-2/ESM-C/ProtBERT/ProtT5/ProstT5/Ankh/Ankh3 and remote API models (e.g. `ESM C 6B` with API key)."),),
                ),
                "SAVING_MODE": Tip(
                    translate("Tools", "Floating-point precision for storing embedding tensors in HDF5."),
                    options=(
                        TipOption("float16", translate("Tools", "Saves 50% disk space and RAM with minimal precision loss.")),
                        TipOption("float32", translate("Tools", "Retains full precision.")),
                    ),
                ),
                "DEVICE_SELECTION": Tip(
                    translate("Tools", "Hardware compute device used for neural network inference."),
                    options=(
                        TipOption("auto", translate("Tools", "Profiles CPU and available local accelerators (CUDA, XPU, MPS) on representative sequences.")),
                    ),
                    live=_detected_devices_note,
                ),
            },
            "Embedding_Cropping.py": {
                "INPUT_EMBED": Tip(
                    translate("Tools", "Pre-computed HDF5 database containing embeddings of full-length sequences."),
                    details=(translate("Tools", "Contextual residue embeddings for cropped segments are sliced directly from these full-context tensors."),),
                ),
                "CROP_MODE": Tip(
                    translate("Tools", "Selects how cropped domain bounds are determined."),
                    options=(
                        TipOption("cropped_fasta", translate("Tools", "Slices exact contiguous substrings supplied by a cropped FASTA file (no language model run).")),
                        TipOption("domain_template", translate("Tools", "Embeds a reference domain sequence with the database model, aligns it locally against every target, and slices the matched domain span.")),
                    ),
                ),
                "CROPPED_FASTA": Tip(
                    translate("Tools", "FASTA file containing partial/cropped sequence segments."),
                    details=(translate("Tools", "Used only in Cropped FASTA mode. Headers and sequences must match exact contiguous substrings within the full embedding database."),),
                ),
                "DOMAIN_REFERENCE_SEQ": Tip(
                    translate("Tools", "Amino acid sequence (or single-record FASTA text) of the reference domain template."),
                    details=(translate("Tools", "Used only in Reference Domain Template mode. Sanitized and embedded on the fly using the source database's model, then aligned locally against every full-length sequence."),),
                ),
                "OUTPUT_NAME": Tip(
                    translate("Tools", "Optional base name for the cropped embedding database, cropped FASTA, and optional cropping report."),
                    details=(translate("Tools", "Used only in Reference Domain Template mode. If left blank, defaults to `<source_set>_cropped`."),),
                ),
                "LOCAL_GAP_P": Tip(
                    translate("Tools", "Linear gap penalty applied during Smith-Waterman local domain alignment."),
                    details=(translate("Tools", "More negative values penalize gap insertions. Uses EMAP-SSN's standard local score shift of 2.0."),),
                ),
                "MIN_REF_COVERAGE": Tip(
                    translate("Tools", "Optional minimum percentage (0 to 100) of the reference domain length spanned by the local alignment."),
                    details=(translate("Tools", "Sequences below this threshold are excluded from the cropped embeddings and FASTA. Leave blank to keep all sequences with a positive local alignment."),),
                ),
                "WORKERS": Tip(
                    translate("Tools", "Number of parallel CPU workers allocated for domain-template alignment dynamic programming."),
                    details=(translate("Tools", "Running with more workers speeds up alignment across multi-core systems."),),
                    live=_logical_cpu_note,
                ),
                "DEVICE_SELECTION": Tip(
                    translate("Tools", "Hardware used for domain-template reference embedding and local alignment."),
                    notes=(
                        TipNote("info", translate("Tools", "Auto benchmarks CPU and available accelerators on a sample of targets to pick the fastest device and plan; small sets stay on CPU. A device you choose is still tuned for its fastest plan.")),
                    ),
                    live=_detected_devices_note,
                ),
                "ACCELERATOR_PRECISION": Tip(
                    translate("Tools", "Numeric format the accelerator uses for the score matrices."),
                    options=(
                        TipOption("automatic_32bit", translate("Tools", "Considers IEEE FP32 and validated TF32 only (TF32 is considered for at least 4,096 targets).")),
                        TipOption("bf16", translate("Tools", "Low precision; explicit and never automatic.")),
                    ),
                    notes=(
                        TipNote("warning", translate("Tools", "BF16 prints a low-precision warning and an informational FP32 comparison report on up to 2,048 representative targets; finite numerical differences never block execution.")),
                    ),
                ),
                "GENERATE_REPORT": Tip(
                    translate("Tools", "Toggle to save text and Viewer-compatible Excel cropping reports (.txt and .xlsx)."),
                    details=(translate("Tools", "Reports are written to the `Cropping_Report` subfolder inside the embeddings directory."),),
                ),
            },
            "Embedding_Import.py": {
                "INPUT_FASTA": Tip(
                    translate("Tools", "The sequences the new embedding file holds."),
                    details=(translate("Tools", "Sanitized as Sanitize Sequences does. Every sanitized record must find one array in the source, with one row per residue of its sanitized sequence."),),
                ),
                "SOURCE_PATH": Tip(
                    translate("Tools", "Per-residue embeddings computed elsewhere, chosen with File or Folder from anywhere on this computer."),
                    details=(
                        translate("Tools", "An HDF5 file with one dataset per protein named by its ID (such as UniProt's per-residue files), a .npz file, or a folder of .npy files named by ID."),
                        translate("Tools", "It is not saved: the field is empty the next time the window opens, and a run gets it for that run only."),
                    ),
                ),
                "ID_MAP_FILE": Tip(
                    translate("Tools", "Optional file that gives a FASTA header the ID its embedding has in the source."),
                    details=(
                        translate("Tools", "First column: a FASTA header of the sequence set (as written there, its first word, or the sanitized header). Second column: that protein's ID in the embedding source. Any further column is ignored."),
                        translate("Tools", "A .csv file is comma-separated (a value with a comma goes in double quotes); a .tsv or .txt file is tab-separated. A line with fewer than two columns stops the run."),
                        translate("Tools", "A line of column names is not recognised and would be read as a pair: start it with # to skip it, as with any comment line. Blank lines are skipped too."),
                        translate("Tools", "Tried before the automatic rules (the original header, its first word, the sanitized header, and a UniProt accession such as P12345 from sp|P12345|NAME), which handle every sequence the file does not list. A listed ID the source lacks is reported, not retried."),
                        translate("Tools", "It is not saved: the field is empty the next time the window opens, and a run gets it for that run only."),
                    ),
                ),
                "MODEL_LABEL": Tip(
                    translate("Tools", "Names the model in the file and in the names of the files made from it."),
                    details=(translate("Tools", "Lower-case letters, digits, `_` and `-`. It may not be the identifier of a model EMAP-SSN computes itself, such as `prot_t5`: use a label of your own, such as `uniprot_prot_t5`."),),
                ),
                "SAVING_MODE": Tip(
                    translate("Tools", "Floating-point precision for storing embedding tensors in HDF5."),
                    options=(
                        TipOption("float16", translate("Tools", "Saves 50% disk space and RAM with minimal precision loss.")),
                        TipOption("float32", translate("Tools", "Retains full precision.")),
                    ),
                ),
            },
            "Align_Similarity_Matrix.py": {
                "INPUT_HDF5": Tip(
                    translate("Tools", "HDF5 database containing dense residue embeddings."),
                    details=(translate("Tools", "Vectors are used to compute pairwise residue similarity matrices and dynamic programming alignment scores."),),
                ),
                "EDGE_PREFILTERING": Tip(
                    translate("Tools", "Pre-filters sequence pairs using cosine similarity of global pooled embeddings."),
                    details=(
                        translate("Tools", "Skips full residue-level dynamic programming for highly dissimilar pairs to accelerate calculation."),
                        translate("Tools", "Only the kept pairs are aligned and stored; the network records nothing of the cut."),
                    ),
                ),
                "PREFILTER_STRENGTH": Tip(
                    translate("Tools", "Percentage of candidate sequence pairs with lowest cosine similarity to discard."),
                    details=(translate("Tools", "Higher percentages speed up calculations by performing residue alignments on only the most promising pairs."),),
                ),
                "WORKERS": Tip(
                    translate("Tools", "Number of parallel CPU worker processes allocated for sequence alignment calculations."),
                    details=(translate("Tools", "Increasing workers speeds up alignment of large datasets across multiple CPU cores."),),
                    live=_logical_cpu_note,
                ),
                "LOCAL_GAP_P": Tip(
                    translate("Tools", "Gap penalty applied in Smith-Waterman local alignment."),
                    details=(translate("Tools", "More negative values penalize gap insertions and extensions, resulting in fewer gaps."),),
                ),
                "GLOBAL_GAP_P": Tip(
                    translate("Tools", "Gap penalty applied in Needleman-Wunsch global alignment."),
                    details=(translate("Tools", "Controls gap insertion penalties across end-to-end full-length alignments."),),
                ),
                "BATCH_SIZE": Tip(
                    translate("Tools", "Number of sequence pairs processed in a single chunk before writing to HDF5."),
                    details=(translate("Tools", "Enter an integer or `auto`."),),
                    notes=(
                        TipNote("warning", translate("Tools", "Larger values improve throughput but require more RAM.")),
                    ),
                ),
                "DEVICE_SELECTION": Tip(
                    translate("Tools", "Hardware compute device used for pairwise residue score matrix calculation."),
                    options=(
                        TipOption("auto", translate("Tools", "Benchmarks CPU and accelerators.")),
                    ),
                    notes=(
                        TipNote("info", translate("Tools", "On CUDA/ROCm, tiled execution fuses Z-score normalization and dynamic programming on GPU (set `SSN_ALIGN_GPU_KERNELS=0` to opt out); XPU, MPS, and CPU runs use CPU DP.")),
                    ),
                    live=_detected_devices_note,
                ),
                "EXECUTION_MODE": Tip(
                    translate("Tools", "How the pairwise score matrices are processed."),
                    options=(
                        TipOption("auto", translate("Tools", "Benchmarks the scalar and tiled plans where they are supported.")),
                        TipOption("scalar", translate("Tools", "Processes one pairwise score matrix at a time.")),
                        TipOption("tiled", translate("Tools", "Uses memory-bounded embedding tiles and padded microbatches on CUDA/ROCm, XPU, or supported Apple MPS runtimes.")),
                    ),
                ),
                "HOST_CACHE_GB": Tip(
                    translate("Tools", "Maximum RAM used to retain packed embeddings and reduce repeated HDF5 reads."),
                    options=(
                        TipOption(None, translate("Tools", "Selects a safe system-memory budget up to {cap:g} GiB.").format(cap=HOST_CACHE_MAX_GB), label=translate("Tools", "AUTO ON")),
                        TipOption(None, translate("Tools", "Choose 0 to {cap:g} GiB with the linear slider or spinbox; 0 disables persistent caching.").format(cap=HOST_CACHE_MAX_GB), label=translate("Tools", "AUTO OFF")),
                    ),
                    live=_host_cache_note,
                    unit="GiB",
                ),
                "ACCELERATOR_PRECISION": Tip(
                    translate("Tools", "Numeric format the accelerator uses for the score matrices."),
                    options=(
                        TipOption("automatic_32bit", translate("Tools", "Tests IEEE FP32 and TF32 only, validates alignment lengths and scores, and requires at least a 10% best-plan TF32 speedup.")),
                        TipOption("float32", translate("Tools", "Forces IEEE FP32.")),
                        TipOption("tf32", translate("Tools", "NVIDIA only.")),
                        TipOption("bf16", translate("Tools", "Low precision; explicit and never automatic.")),
                    ),
                    notes=(
                        TipNote("warning", translate("Tools", "BF16 prints a low-precision warning and an informational FP32 comparison report on up to 2,048 representative cases; finite numerical differences never block execution.")),
                    ),
                ),
            },
            "Align_Substitution_Matrix.py": {
                "INPUT_FASTA": Tip(
                    translate("Tools", "FASTA sequence database to align with BLASTP."),
                    details=(translate("Tools", "Records undergo canonical header sanitization, residue masking, and duplicate deduplication before alignment."),),
                ),
                "MATRIX": Tip(
                    translate("Tools", "Amino acid substitution matrix (e.g. `BLOSUM62`, `PAM250`) used for scoring."),
                    details=(translate("Tools", "Select based on the expected evolutionary distance of the sequence set."),),
                ),
                "SCORE_METRIC": Tip(
                    translate("Tools", "Edge score the network stores for each pair of sequences."),
                    details=(translate("Tools", "For either score, the strongest hit of a pair, in either direction, is kept."),),
                    options=(
                        TipOption("evalue", translate("Tools", "The negative log10 of the BLAST E-value; saved as `<set>_[BLAST]_EValue.h5`.")),
                        TipOption("efi_alignment_score", translate("Tools", "The EFI-EST alignment score: the bit score times log10(2), minus the log10 of the product of the two full sequence lengths; saved as `<set>_[BLAST-EFI]_EValue.h5`.")),
                    ),
                ),
                "NUM_THREADS": Tip(
                    translate("Tools", "Number of parallel CPU threads allocated for BLASTP execution and parsing."),
                    details=(translate("Tools", "Increasing threads accelerates all-vs-all search across multi-core systems."),),
                    live=_logical_cpu_note,
                ),
                "BATCH_SIZE": Tip(
                    translate("Tools", "Maximum number of parsed alignment edges buffered per chunk during HDF5 writing."),
                    details=(translate("Tools", "Tuning this parameter controls RAM usage and optimizes disk write performance."),),
                ),
                "BLASTP_DIR": Tip(
                    translate("Tools", "Directory containing local `blastp` and `makeblastdb` executable binaries."),
                    details=(
                        translate("Tools", "If left blank, BLAST+ is searched for automatically: the system PATH, then the standard install folder (the newest version) or the usual Unix folders. The field shows what that search finds."),
                        translate("Tools", "A directory that is set must hold both programs. The Download button installs NCBI BLAST+ in a folder you choose and fills this field."),
                    ),
                ),
            },
            "Embedding_MSA.py": {
                "USE_SEQUENCE_FILTER": Tip(
                    translate("Tools", "Toggle to restrict alignment to sequences in an explicit FASTA file."),
                    details=(translate("Tools", "When OFF, aligns all sequences present in the intersection of the embedding and network databases."),),
                ),
                "INPUT_FASTA": Tip(
                    translate("Tools", "FASTA file used to filter sequences when Sequence Filter is ON."),
                    details=(translate("Tools", "Ignored and blanked out when Use Sequence Filter is disabled."),),
                ),
                "INPUT_EMBED": Tip(
                    translate("Tools", "HDF5 embedding database containing dense residue embeddings."),
                    details=(translate("Tools", "Used to weight progressive profile-profile alignments along evolutionary guide tree nodes."),),
                ),
                "INPUT_NETWORK": Tip(
                    translate("Tools", "Pairwise similarity network (`.h5`) used to construct the guide tree."),
                    details=(
                        translate("Tools", "For sparse networks, missing edge scores are automatically imputed using isotonic regression."),
                        translate("Tools", "With Calibrated Imputation on, a sample of the missing pairs is aligned at the start of the run, and the other missing pairs are estimated from their embedding similarity and from chains of computed pairs."),
                    ),
                ),
                "INPUT_NETWORK_EMBED": Tip(
                    translate("Tools", "The embeddings the network was made from. Needed only when the Embedding Set is of another model than the network's."),
                    details=(
                        translate("Tools", "Calibrated Imputation aligns a sample of the missing pairs with the network's own scoring, and that needs the embeddings the network was made from. They must be of the network's model and hold every sequence of the run."),
                        translate("Tools", "Leave it blank to use the Embedding Set for this; that is right when the Embedding Set is of the network's model."),
                    ),
                ),
                "SHOW_REGRESSION_PLOT": Tip(
                    translate("Tools", "Displays a diagnostic chart of the imputation fit for sparse networks."),
                    details=(translate("Tools", "Shows the isotonic fit of normalized network scores on length-adjusted pooled-embedding similarity, with the calibration pairs and their held-out check when Calibrated Imputation is on."),),
                ),
                "TREE_METHOD": Tip(
                    translate("Tools", "Algorithm used to construct the evolutionary guide tree."),
                    options=(
                        TipOption("UPGMA (Fast)", translate("Tools", "Uses average linkage.")),
                        TipOption(NEIGHBOR_JOINING_TREE_METHOD, translate("Tools", "Accounts for unequal evolutionary rates.")),
                    ),
                ),
                "ALIGNMENT_SCORE": Tip(
                    translate("Tools", "Selects whether to weight guide tree branches using global or local network scores."),
                    details=(translate("Tools", "Determines the hierarchical branching and progressive alignment order."),),
                ),
                "NORMALIZATION_MODE": Tip(
                    translate("Tools", "Formula used to normalize network scores by sequence or alignment length."),
                    details=(translate("Tools", "Corrects for sequence length discrepancies before distance matrix conversion (disabled for BLAST)."),),
                    options=(
                        TipOption("alignment_length", translate("Tools", "Divides the score by the alignment length.")),
                        TipOption("shorter_sequence", translate("Tools", "Divides the score by the length of the shorter sequence.")),
                        TipOption("longer_sequence", translate("Tools", "Divides the score by the length of the longer sequence.")),
                        TipOption("average_sequence", translate("Tools", "Divides the score by the average length of the two sequences.")),
                    ),
                ),
                "BOOTSTRAP_TREE": Tip(
                    translate("Tools", "Toggle to average guide trees across randomly perturbed distance replicates."),
                    details=(translate("Tools", "Assesses tree sensitivity to distance fluctuations; disabling this runs a single deterministic tree."),),
                ),
                "NUM_TREES": Tip(
                    translate("Tools", "Number of noise-perturbed replicate trees used to build consensus."),
                    details=(translate("Tools", "Higher values yield a more stable consensus guide tree but increase computation time."),),
                ),
                "CALIBRATED_IMPUTATION": Tip(
                    translate("Tools", "Fills a sparse network's missing pairs from their embedding similarity and from chains of computed pairs, calibrated on a sample of them aligned at the start of the run."),
                    details=(translate("Tools", "ON aligns a sample of this run's missing pairs (1% of them, from 5,000 to 100,000 pairs) with the network's own scoring, and the sample sets the weights that combine the two estimates. The log and the guide tree give the check, the share of pairs with a chain and the weights. OFF aligns nothing: the fit takes the pairs the network has, and every missing pair below its range gets the fit's lowest value."),),
                    options=(
                        TipOption(True, translate("Tools", "Aligns a sample of the missing pairs.")),
                        TipOption(False, translate("Tools", "Aligns nothing.")),
                    ),
                    notes=(
                        TipNote("info", translate("Tools", "Used only for a sparse network made by this program that records its gap penalties and lacks at least 10% of its pairs; the run counts the sequences it uses and has the last word.")),
                    ),
                ),
                "NOISE_SCALE": Tip(
                    translate("Tools", "Gaussian standard deviation expressed as a fraction of max distance (e.g. `0.02` = 2%)."),
                    details=(translate("Tools", "Applies additive noise across all observed and regression-imputed distances, clamped to valid bounds."),),
                ),
                "GAP_OPEN": Tip(
                    translate("Tools", "Penalty score applied for opening a new gap in profile alignments."),
                    details=(translate("Tools", "More negative values penalize gap initiation, yielding fewer overall gap regions."),),
                ),
                "GAP_EXTEND": Tip(
                    translate("Tools", "Penalty score applied for extending an existing gap in profile alignments."),
                    details=(translate("Tools", "More negative values shorten gap lengths."),),
                ),
                "WORKERS": Tip(
                    translate("Tools", "Number of CPU worker processes allocated for parallel guide-tree replicate calculations."),
                    details=(translate("Tools", "Increasing workers accelerates consensus tree generation on multi-core systems."),),
                    notes=(
                        TipNote("warning", translate("Tools", "Each UPGMA worker holds about 16 bytes per sequence pair (about 16 GB for 44,000 sequences).")),
                        TipNote("info", translate("Tools", "Neighbor-joining workers also share all but two logical CPUs as threads, so a single worker already uses several cores.")),
                    ),
                    live=_logical_cpu_note,
                ),
                "DEVICE_SELECTION": Tip(
                    translate("Tools", "Hardware used for sequential profile score-matrix construction."),
                    options=(
                        TipOption("auto", translate("Tools", "Compares CPU and available accelerators on three representative leaf merges.")),
                    ),
                    notes=(
                        TipNote("info", translate("Tools", "Guide-tree calculations and dynamic-programming traceback remain on CPU.")),
                    ),
                    live=_detected_devices_note,
                ),
                "SAFE_TEMP_DIR": Tip(
                    translate("Tools", "Directory for caching intermediate files and memory-mapped matrices."),
                    details=(translate("Tools", "Ensures large guide tree and distance matrix calculations do not exceed system RAM."),),
                ),
            },
            "Sparse_MSA_Converter.py": {
                "CONVERT_ALL": Tip(
                    translate("Tools", "Converts FASTA alignments to sparse HDF5 format."),
                    options=(
                        TipOption(True, translate("Tools", "Converts all FASTA MSA files in the alignment directory.")),
                        TipOption(False, translate("Tools", "Converts only the selected FASTA alignment file.")),
                    ),
                ),
                "INPUT_FASTA": Tip(
                    translate("Tools", "Standard FASTA multiple sequence alignment file to convert."),
                    details=(translate("Tools", "Compresses alignment residues into a SciPy CSR sparse matrix (`.h5`), reducing file size by up to 95%."),),
                ),
            },
            "Parse_BLAST_Output.py": {
                "INPUT_BLAST_TABULAR": Tip(
                    translate("Tools", "Tab-delimited BLASTP or DIAMOND blastp output in standard `outfmt 6`, metadata-bearing `outfmt 7`, or an explicitly mapped custom layout."),
                    details=(translate("Tools", "Run DIAMOND with `-k 0` so no query's hits are truncated, and with `--header verbose` to record its version and command."),),
                ),
                "INPUT_FASTA": Tip(
                    translate("Tools", "Original FASTA used for the BLAST search. Full headers are sanitized without changing or deduplicating sequences and become the viewer node headers."),
                ),
                "SCORE_METRIC": Tip(
                    translate("Tools", "Edge score the imported network stores for each pair of sequences."),
                    details=(translate("Tools", "For either score, the strongest hit of a pair, in either direction, is kept."),),
                    options=(
                        TipOption("evalue", translate("Tools", "The negative log10 of the E-value; saved as `<name>_[BLAST]_EValue.h5`.")),
                        TipOption("efi_alignment_score", translate("Tools", "The EFI-EST alignment score, from each hit's bit score and the two sequence lengths in the FASTA; saved as `<name>_[BLAST-EFI]_EValue.h5`.")),
                    ),
                    notes=(
                        TipNote("info", translate("Tools", "The bit score is column 12 of `outfmt 6`, the `bit score` field of `outfmt 7`, or the Bit Score Column of a custom layout.")),
                    ),
                ),
                "BLAST_LAYOUT": Tip(
                    translate("Tools", "How the columns of the BLAST tabular file are read."),
                    options=(
                        TipOption("standard_outfmt6", translate("Tools", "Standard `outfmt 6` requires exactly 12 columns.")),
                        TipOption("outfmt7_fields", translate("Tools", "`outfmt 7` reads the full query from `# Query` and the subject and score (E-value or bit score) positions from `# Fields`.")),
                        TipOption("custom_columns", translate("Tools", "Uses the three one-based column settings below.")),
                    ),
                ),
                "QUERY_COLUMN": Tip(
                    translate("Tools", "One-based full query-header column used only for Custom Columns."),
                ),
                "SUBJECT_COLUMN": Tip(
                    translate("Tools", "One-based full subject-header column used only for Custom Columns."),
                ),
                "EVALUE_COLUMN": Tip(
                    translate("Tools", "One-based E-value column used only for Custom Columns."),
                    details=(translate("Tools", "Not read for the EFI alignment score."),),
                ),
                "BITSCORE_COLUMN": Tip(
                    translate("Tools", "One-based bit score column used only for Custom Columns with the EFI alignment score."),
                    details=(translate("Tools", "Not read for the E-value score."),),
                ),
            },
            "Embedding_Injection.py": {
                "INPUT_EMBED": Tip(
                    translate("Tools", "Master HDF5 embedding database to receive new sequences."),
                    details=(translate("Tools", "Existing sequence embeddings are preserved and reused without recalculation."),),
                ),
                "INPUT_FASTA": Tip(
                    translate("Tools", "FASTA file containing existing sequences plus newly added targets."),
                    details=(translate("Tools", "Embeddings are computed only for the newly introduced sequences to optimize compute time."),),
                ),
            },
            "Predict_Structures.py": {
                "BATCH_INPUT": Tip(
                    translate("Tools", "Chooses what is folded: one typed sequence, or every sequence of a FASTA file."),
                    options=(
                        TipOption(False, translate("Tools", "Folds the sequence typed below. The FASTA file field is greyed out and keeps its content.")),
                        TipOption(True, translate("Tools", "Folds every sequence of the FASTA file chosen below. The sequence and name fields are greyed out and keep their content.")),
                    ),
                ),
                "INPUT_FASTA": Tip(
                    translate("Tools", "FASTA file whose sequences are folded, chosen with Browse from anywhere on this computer."),
                    details=(translate("Tools", "Used only while Batch Input is on. It is not saved: the field is empty the next time the window opens, and a run gets it for that run only."),),
                ),
                "SEQUENCE": Tip(
                    translate("Tools", "One amino acid sequence typed or pasted in."),
                    details=(translate("Tools", "Used only while Batch Input is off. Cleaned like any typed sequence: uppercase, ends trimmed to residues, other characters masked as `X`."),),
                ),
                "SEQUENCE_NAME": Tip(
                    translate("Tools", "Optional name of the typed sequence; it becomes the structure's file name."),
                    details=(translate("Tools", "Without a name, the structure is named `sequence_` and the first 10 hexadecimal digits of the sequence's SHA-256, so the same sequence finds its structure again. Used only while Batch Input is off."),),
                ),
                "PREDICTION_MODEL": Tip(
                    translate("Tools", "Where the structures are predicted."),
                    details=(translate("Tools", "The local model runs on the first available accelerator, and on the CPU, which is extremely slow, only when there is none."),),
                    options=(
                        TipOption("local", translate("Tools", "Runs the ESM3 open model on this computer.")),
                        TipOption("remote", translate("Tools", "Sends the sequences to the Biohub API, with the saved token and the model of the saved API settings. Used only when chosen here; the local model never takes its place.")),
                    ),
                ),
                "MAX_SEQUENCES": Tip(
                    translate("Tools", "Maximum number of sequences one run folds."),
                    title=translate("Tools", "Maximum Sequences"),
                    details=(translate("Tools", "A run that would fold more is refused before anything is folded. Structures that already exist are not counted. Raise it, or use a smaller FASTA file, to fold more."),),
                ),
            },
            "Embedding_Extraction.py": {
                "INPUT_EMBED": Tip(
                    translate("Tools", "Master HDF5 embedding database from which subset embeddings are extracted."),
                    details=(translate("Tools", "Extracts matching residue embedding datasets without re-running language model inference."),),
                ),
                "INPUT_FASTA": Tip(
                    translate("Tools", "FASTA file or text list defining the whitelist of sequence headers to extract."),
                    details=(translate("Tools", "Only embeddings matching these headers are saved to the new HDF5 database."),),
                ),
            },
            "Network_Injection.py": {
                "OLD_NETWORK": Tip(
                    translate("Tools", "Pre-existing HDF5 similarity network file."),
                    details=(translate("Tools", "Pre-computed alignment scores between existing sequence pairs are reused directly."),),
                ),
                "NEW_EMBEDDINGS": Tip(
                    translate("Tools", "Updated HDF5 embedding database containing all sequence embeddings."),
                    details=(translate("Tools", "Newly introduced sequence pairs are aligned and injected into the updated network file."),),
                ),
                "WORKERS": Tip(
                    translate("Tools", "Number of parallel CPU worker processes allocated for dynamic programming alignments."),
                    details=(translate("Tools", "Distributes alignment of newly added sequence pairs across CPU cores."),),
                    live=_logical_cpu_note,
                ),
                "BATCH_SIZE": Tip(
                    translate("Tools", "Number of sequence alignments calculated and buffered per write block."),
                    details=(translate("Tools", "Tuning this parameter controls RAM usage and optimizes file write performance."),),
                ),
                "DEVICE_SELECTION": Tip(
                    translate("Tools", "Hardware used for new residue score matrices."),
                    notes=(
                        TipNote("info", translate("Tools", "TF32 source networks require NVIDIA CUDA. Tiled CUDA/ROCm runs fuse Z-score normalization and dynamic programming on GPU (`SSN_ALIGN_GPU_KERNELS=0` disables); XPU, MPS, and CPU runs use CPU DP.")),
                    ),
                    live=_detected_devices_note,
                ),
                "EXECUTION_MODE": Tip(
                    translate("Tools", "How the pairwise score matrices are processed."),
                    options=(
                        TipOption("auto", translate("Tools", "Benchmarks the scalar and tiled plans where they are supported.")),
                        TipOption("scalar", translate("Tools", "Processes one pairwise score matrix at a time.")),
                        TipOption("tiled", translate("Tools", "Uses accelerator embedding tiles and padded microbatches on CUDA/ROCm or XPU.")),
                    ),
                    notes=(
                        TipNote("info", translate("Tools", "Tiled mode is hidden when MPS is selected or is the only available accelerator.")),
                    ),
                ),
                "HOST_CACHE_GB": Tip(
                    translate("Tools", "RAM cap for retaining packed embeddings across injection batches."),
                    options=(
                        TipOption(None, translate("Tools", "Selects a safe system-memory budget up to {cap:g} GiB.").format(cap=HOST_CACHE_MAX_GB), label=translate("Tools", "AUTO ON")),
                        TipOption(None, translate("Tools", "Choose 0 to {cap:g} GiB with the linear slider or spinbox.").format(cap=HOST_CACHE_MAX_GB), label=translate("Tools", "AUTO OFF")),
                    ),
                    live=_host_cache_note,
                    unit="GiB",
                ),
            },
            "Network_Extraction.py": {
                "INPUT_NET": Tip(
                    translate("Tools", "Master HDF5 network file containing pairwise similarity scores or E-values."),
                    details=(translate("Tools", "Edges connecting sequences outside the whitelist are filtered out."),),
                ),
                "INPUT_FASTA": Tip(
                    translate("Tools", "Whitelist FASTA file defining the subset of sequence nodes to retain."),
                    details=(translate("Tools", "Only edges connecting two whitelist sequences are extracted and re-indexed into the sub-network."),),
                ),
            },
            "Embedding_PWA.py": {
                "INPUT_EMBED": Tip(
                    translate("Tools", "HDF5 database containing pre-computed sequences and residue embeddings."),
                    details=(translate("Tools", "Supplies stored sequences and models whenever a manual sequence switch is OFF."),),
                ),
                "REF_HEADER": Tip(
                    translate("Tools", "Header of the reference sequence in the embedding database."),
                    details=(translate("Tools", "Typed text is sanitized before lookup; if left blank, the first database sequence is used."),),
                ),
                "MANUAL_REF_SEQ": Tip(
                    translate("Tools", "Toggle to enter a raw reference sequence manually."),
                    details=(translate("Tools", "When OFF, the reference sequence and embedding are loaded from the database by header."),),
                ),
                "REF_SEQUENCE": Tip(
                    translate("Tools", "Raw amino acid sequence for the reference protein."),
                    details=(translate("Tools", "Used only when Manual Ref Seq is ON; sanitized and embedded on the fly."),),
                ),
                "TAR_HEADER": Tip(
                    translate("Tools", "Header of the target sequence in the embedding database."),
                    details=(translate("Tools", "Typed text is sanitized before lookup; if left blank, the second database sequence is used."),),
                ),
                "MANUAL_TAR_SEQ": Tip(
                    translate("Tools", "Toggle to enter a raw target sequence manually."),
                    details=(translate("Tools", "When OFF, the target sequence and embedding are loaded from the database by header."),),
                ),
                "TAR_SEQUENCE": Tip(
                    translate("Tools", "Raw amino acid sequence for the target protein."),
                    details=(translate("Tools", "Used only when Manual Tar Seq is ON; sanitized and embedded on the fly."),),
                ),
                "HIGHLIGHT_POSITIONS": Tip(
                    translate("Tools", "Comma-separated 1-indexed residue positions or ranges in the reference."),
                    details=(translate("Tools", "Tracked through the alignment and highlighted directly on target sequence positions."),),
                ),
                "EMBEDDING_MODEL": Tip(
                    translate("Tools", "Protein language model used when both sequences are entered manually."),
                    details=(translate("Tools", "When either sequence is selected from an embedding database, that database's model is used instead."),),
                ),
                "ALIGNMENT_MODE": Tip(
                    translate("Tools", "Selects global (Needleman-Wunsch) or local (Smith-Waterman) alignment."),
                    details=(translate("Tools", "Calculates dynamic programming alignment based on residue embedding cosine similarities."),),
                    options=(
                        TipOption("global", translate("Tools", "Aligns the sequences end to end.")),
                        TipOption("local", translate("Tools", "Aligns their best-matching regions.")),
                    ),
                ),
                "LOCAL_GAP_P": Tip(
                    translate("Tools", "Gap penalty applied in Smith-Waterman local alignment."),
                    details=(translate("Tools", "More negative values penalize gap insertions within local alignments."),),
                ),
                "GLOBAL_GAP_P": Tip(
                    translate("Tools", "Gap penalty applied in Needleman-Wunsch global alignment."),
                    details=(translate("Tools", "More negative values penalize gap insertions across full-length alignments."),),
                ),
                "SIMILARITY_MATRIX": Tip(
                    translate("Tools", "Substitution matrix (e.g. `BLOSUM62`, `PAM250`) used only to count similar residue pairs."),
                    details=(translate("Tools", "The alignment itself comes from the embeddings. A pair of standard residues counts as similar when it is identical or the matrix scores it above 0."),),
                ),
                "GENERATE_REPORT": Tip(
                    translate("Tools", "Toggle to save an interactive, color-coded HTML alignment report."),
                    details=(translate("Tools", "Outputs a formatted report with highlighted residue mappings to the report directory."),),
                ),
            },
            "Embedding_SSEARCH.py": {
                "INPUT_EMBED": Tip(
                    translate("Tools", "Master HDF5 database containing pre-computed sequence embeddings."),
                    details=(translate("Tools", "Database sequences are scanned against the query sequence using parallelized dynamic programming."),),
                ),
                "QUERY_HEADER": Tip(
                    translate("Tools", "Header of a sequence in the embedding database used as the search query."),
                    details=(translate("Tools", "Sanitized before lookup when Manual Query Seq is OFF."),),
                ),
                "MANUAL_QUERY_SEQ": Tip(
                    translate("Tools", "Toggle to provide a custom query sequence manually."),
                    details=(translate("Tools", "When OFF, the query sequence and embedding are loaded from the database by header."),),
                ),
                "QUERY_SEQUENCE": Tip(
                    translate("Tools", "Raw amino acid sequence for the query protein."),
                    details=(translate("Tools", "Used only when Manual Query Seq is ON; embedded on the fly using the database model."),),
                ),
                "OUTPUT_NAME": Tip(
                    translate("Tools", "Custom prefix for exported report files (`.txt`, `.xlsx`, `.fasta`)."),
                    details=(translate("Tools", "If left blank, defaults to the sanitized query header."),),
                ),
                "TOP_K": Tip(
                    translate("Tools", "Maximum number of highest-scoring database matches to export in results."),
                    details=(translate("Tools", "Controls the output hit list size in summary tables and reports."),),
                ),
                "NORM_THRESHOLD": Tip(
                    translate("Tools", "Minimum normalized similarity score threshold for database hits."),
                    details=(translate("Tools", "Hits scoring below this cutoff are excluded from results. Leave empty to disable."),),
                ),
                "ALIGNMENT_MODE": Tip(
                    translate("Tools", "Selects global (Needleman-Wunsch) or local (Smith-Waterman) alignment."),
                    details=(translate("Tools", "Compares database sequence embeddings against the query using dynamic programming."),),
                    options=(
                        TipOption("global", translate("Tools", "Aligns the sequences end to end.")),
                        TipOption("local", translate("Tools", "Aligns their best-matching regions.")),
                    ),
                ),
                "NORM_MODE": Tip(
                    translate("Tools", "Formula used to normalize alignment scores by sequence or alignment length."),
                    details=(translate("Tools", "Prevents score bias toward longer or shorter sequences."),),
                    options=(
                        TipOption("alignment_length", translate("Tools", "Divides the score by the alignment length.")),
                        TipOption("shorter_sequence", translate("Tools", "Divides the score by the length of the shorter sequence.")),
                        TipOption("longer_sequence", translate("Tools", "Divides the score by the length of the longer sequence.")),
                        TipOption("average_sequence", translate("Tools", "Divides the score by the average length of the two sequences.")),
                    ),
                ),
                "LOCAL_GAP_P": Tip(
                    translate("Tools", "Gap penalty applied during local (Smith-Waterman) database search."),
                    details=(translate("Tools", "More negative values penalize gap insertions."),),
                ),
                "GLOBAL_GAP_P": Tip(
                    translate("Tools", "Gap penalty applied during global (Needleman-Wunsch) database search."),
                    details=(translate("Tools", "More negative values penalize gap insertions across full sequences."),),
                ),
                "SIMILARITY_MATRIX": Tip(
                    translate("Tools", "Substitution matrix (e.g. `BLOSUM62`, `PAM250`) used only to count similar residue pairs."),
                    details=(translate("Tools", "The alignment itself comes from the embeddings. A pair of standard residues counts as similar when it is identical or the matrix scores it above 0."),),
                ),
                "WORKERS": Tip(
                    translate("Tools", "Number of parallel CPU worker processes allocated for database search."),
                    details=(translate("Tools", "Running with more workers speeds up database scanning on multi-core systems."),),
                    live=_logical_cpu_note,
                ),
                "GENERATE_FASTA": Tip(
                    translate("Tools", "Toggle to export a FASTA file containing top hit sequences."),
                    details=(translate("Tools", "Outputs the query sequence followed by ranked matching sequences."),),
                ),
                "DEVICE_SELECTION": Tip(
                    translate("Tools", "Hardware used for residue score matrices."),
                    notes=(
                        TipNote("info", translate("Tools", "Auto times a short sample of the search to pick the fastest device and plan; a search estimated at 1 s or less stays on the CPU. A device you choose is still tuned for its fastest plan.")),
                    ),
                    live=_detected_devices_note,
                ),
                "ACCELERATOR_PRECISION": Tip(
                    translate("Tools", "Numeric format the accelerator uses for the score matrices."),
                    options=(
                        TipOption("automatic_32bit", translate("Tools", "Considers IEEE FP32 and validated TF32 only (TF32 is considered for at least 4,096 targets).")),
                        TipOption("bf16", translate("Tools", "Low precision; explicit and never automatic.")),
                    ),
                    notes=(
                        TipNote("warning", translate("Tools", "BF16 prints a low-precision warning and an informational FP32 comparison report on up to 2,048 representative targets; finite numerical differences never block execution.")),
                    ),
                ),
            }
        }
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        self.MANUAL_SETTINGS = {
            "Sequence_and_Embedding_Preparation": {
                "scripts": {
                    "Sanitize_Sequences.py": [
                        {
                            "var_name": "title_sanitize",
                            "type": "title",
                            "display": translate("Tools", "Sequence Sanitization Settings:")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": ".fasta",
                            "include_ext": True,    # <-- Added
                            "dir_key": "FASTA_DIR",
                            "display": translate("Tools", "Sequence Set (.fasta):")
                        },
                        {
                            "var_name": "SHOW_LENGTH_HISTOGRAM",
                            "type": "switch",
                            "display": translate("Tools", "Show Length Histogram:")
                        },
                        {
                            "var_name": "OVER_WRITE",
                            "type": "switch",
                            "display": translate("Tools", "Overwrite Original File:")
                        },
                        {
                            "var_name": "REMOVE_BY_HEADER_STRING",
                            "type": "text",
                            "display": translate("Tools", "Remove Header Substring:")
                        },
                        {
                            "var_name": "ENABLE_LENGTH_FILTER",
                            "type": "switch",
                            "display": translate("Tools", "Enable Length Filter:")
                        },
                        {
                            "var_name": "MIN_SEQ_LENGTH",
                            "type": "number",
                            "display": translate("Tools", "Min Seq Length:")
                        },
                        {
                            "var_name": "MAX_SEQ_LENGTH",
                            "type": "number",
                            "display": translate("Tools", "Max Seq Length:")
                        }
                    ],
                    "Generate_Embeddings.py": [
                        {
                            "var_name": "title_embed",
                            "type": "title",
                            "display": translate("Tools", "Embedding Generation Settings:")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": ".fasta",
                            "include_ext": True,    # <-- Added
                            "dir_key": "FASTA_DIR",
                            "display": translate("Tools", "Sequence Set (.fasta):")
                        },
                        {
                            "var_name": "MODEL_NAME",
                            "type": "dropdown",
                            "options": get_supported_embedding_models(),
                            "model_license_labels": True,
                            # Its row is as wide as when the options were the model identifiers.
                            "minimum_characters": 20,
                            "display": translate("Tools", "Model Name:")
                        },
                        {
                            "var_name": "SAVING_MODE",
                            "type": "dropdown",
                            "options": [
                                translate("Tools", "Float32 (Full Precision)", "saving mode"),
                                translate("Tools", "Float16 (Half Size)", "saving mode"),
                            ],
                            "option_values": ["float32", "float16"],
                            # Its row is as wide as when the options read float32 and float16.
                            "minimum_characters": 2,
                            "display": translate("Tools", "Saving Mode:")
                        },
                        {
                            "var_name": "DEVICE_SELECTION",
                            "type": "device_dropdown",
                            "display": translate("Tools", "Device:")
                        }
                    ],
                    "Embedding_Cropping.py": [
                        {
                            "var_name": "title_crop",
                            "type": "title",
                            "display": translate("Tools", "Embedding Cropping Settings:")
                        },
                        {
                            "var_name": "INPUT_EMBED",
                            "type": "dropdown_from_folder",
                            "folder": "Embeddings",
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "EMBED_DIR",
                            "display": translate("Tools", "Full Embedding Set (.h5):")
                        },
                        {
                            "var_name": "CROP_MODE",
                            "type": "dropdown",
                            "options": [
                                translate("Tools", "Cropped FASTA (Exact Substring)", "cropping mode"),
                                translate("Tools", "Reference Domain Template (Alignment)", "cropping mode"),
                            ],
                            "option_values": ["cropped_fasta", "domain_template"],
                            "display": translate("Tools", "Cropping Mode:")
                        },
                        {
                            "var_name": "CROPPED_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": ".fasta",
                            "include_ext": True,
                            "dir_key": "FASTA_DIR",
                            "display": translate("Tools", "Cropped Sequence Set (.fasta):")
                        },
                        {
                            "var_name": "title_crop_template",
                            "type": "title",
                            "display": translate("Tools", "Domain Template Alignment:")
                        },
                        {
                            "var_name": "DOMAIN_REFERENCE_SEQ",
                            "type": "text",
                            "display": translate("Tools", "Reference Domain Sequence:")
                        },
                        {
                            "var_name": "OUTPUT_NAME",
                            "type": "text",
                            "display": translate("Tools", "Output FASTA Name:")
                        },
                        {
                            "var_name": "MIN_REF_COVERAGE",
                            "type": "text",
                            "minimum_characters": 5,
                            "display": translate("Tools", "Min Ref Coverage (%):")
                        },
                        {
                            "var_name": "LOCAL_GAP_P",
                            "type": "negative_number",
                            "display": translate("Tools", "Gap Penalty:")
                        },
                        {
                            "var_name": "WORKERS",
                            "type": "slider",
                            "min": 1,
                            "max": MAX_CORES,
                            "display": translate("Tools", "CPU Workers:")
                        },
                        {
                            "var_name": "DEVICE_SELECTION",
                            "type": "device_dropdown",
                            "display": translate("Tools", "Device:")
                        },
                        {
                            "var_name": "ACCELERATOR_PRECISION",
                            "type": "dropdown",
                            "options": [
                                translate("Tools", AUTOMATIC_32BIT_PRECISION_LABEL),
                                translate("Tools", FP32_PRECISION_LABEL),
                                translate("Tools", TF32_PRECISION_LABEL),
                                translate("Tools", BF16_PRECISION_LABEL),
                            ],
                            "option_values": [
                                "automatic_32bit", "float32", "tf32", "bf16"
                            ],
                            "display": translate("Tools", "Precision:")
                        },
                        {
                            "var_name": "GENERATE_REPORT",
                            "type": "switch",
                            "display": translate("Tools", "Generate Report:")
                        }
                    ],
                    "Embedding_Import.py": [
                        {
                            "var_name": "title_import",
                            "type": "title",
                            "display": translate("Tools", "Embedding Import Settings:")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": ".fasta",
                            "include_ext": True,
                            "dir_key": "FASTA_DIR",
                            "display": translate("Tools", "Sequence Set (.fasta):")
                        },
                        {
                            "var_name": "SOURCE_PATH",
                            "type": "file_browse",
                            "filter": EMBEDDING_SOURCE_FILTER,
                            "dialog_title": QT_TRANSLATE_NOOP("Tools", "Select Embedding Source"),
                            "button_text": QT_TRANSLATE_NOOP("Tools", "File..."),
                            # A folder of .npy files is a source too.
                            "folder_button": QT_TRANSLATE_NOOP("Tools", "Folder..."),
                            "display": translate("Tools", "Embedding Source:")
                        },
                        {
                            "var_name": "ID_MAP_FILE",
                            "type": "file_browse",
                            "filter": ID_MAP_FILE_FILTER,
                            "dialog_title": QT_TRANSLATE_NOOP("Tools", "Select ID Mapping File"),
                            "display": translate("Tools", "ID Mapping (.tsv/.csv):")
                        },
                        {
                            "var_name": "MODEL_LABEL",
                            "type": "text",
                            "display": translate("Tools", "Model Label:")
                        },
                        {
                            "var_name": "SAVING_MODE",
                            "type": "dropdown",
                            "options": [
                                translate("Tools", "Float32 (Full Precision)", "saving mode"),
                                translate("Tools", "Float16 (Half Size)", "saving mode"),
                            ],
                            "option_values": ["float32", "float16"],
                            "minimum_characters": 2,
                            "display": translate("Tools", "Saving Mode:")
                        }
                    ]
                }
            },
            "Sequence_Similarity_Calculations": {
                "scripts": {
                    "Align_Similarity_Matrix.py": [
                {
                    "var_name": "title_asm_io",
                    "type": "title",
                    "display": translate("Tools", "Input & Output Settings:")
                },
                {
                    "var_name": "INPUT_HDF5",
                    "type": "dropdown_from_folder",
                    "folder": "Embeddings",
                    "extension": ".h5",
                    "include_ext": True,
                    "dir_key": "EMBED_DIR",
                    "display": translate("Tools", "Embedding Set (.h5):")
                },
                {
                    "var_name": "EDGE_PREFILTERING",
                    "type": "switch",
                    "display": translate("Tools", "Edge Prefiltering:")
                },
                {
                    "var_name": "PREFILTER_STRENGTH",
                    "type": "slider",
                    "min": 0,
                    "max": 80,
                    "display": translate("Tools", "Strength (%):")
                },
                {
                    "var_name": "title_asm_align",
                    "type": "title",
                    "display": translate("Tools", "Alignment Settings:")
                },
                {
                    "var_name": "LOCAL_GAP_P",
                    "type": "negative_number",
                    "display": translate("Tools", "Local Align Gap Penalty:")
                },
                {
                    "var_name": "GLOBAL_GAP_P",
                    "type": "negative_number",
                    "display": translate("Tools", "Global Align Gap Penalty:")
                },
                {
                    "var_name": "title_asm_hw",
                    "type": "title",
                    "display": translate("Tools", "Hardware Settings:")
                },
                {
                    "var_name": "WORKERS",
                    "type": "slider",
                    "min": 1,
                    "max": MAX_CORES,
                    "display": translate("Tools", "CPU Workers:")
                },
                {
                    "var_name": "BATCH_SIZE",
                    "type": "text",
                    "display": translate("Tools", "Batch Size:")
                },
                {
                    "var_name": "DEVICE_SELECTION",
                    "type": "device_dropdown",
                    "display": translate("Tools", "Device:")
                },
                {
                    "var_name": "ACCELERATOR_PRECISION",
                    "type": "dropdown",
                    "options": [
                        translate("Tools", AUTOMATIC_32BIT_PRECISION_LABEL),
                        translate("Tools", FP32_PRECISION_LABEL),
                        translate("Tools", TF32_PRECISION_LABEL),
                        translate("Tools", BF16_PRECISION_LABEL),
                    ],
                    "option_values": [
                        "automatic_32bit", "float32", "tf32", "bf16"
                    ],
                    "display": translate("Tools", "Precision:")
                },
                {
                    "var_name": "EXECUTION_MODE",
                    "type": "dropdown",
                    "options": execution_mode_labels(["auto", "scalar", "tiled"]),
                    "option_values": ["auto", "scalar", "tiled"],
                    "display": translate("Tools", "Execution Mode:")
                },
                {
                    "var_name": "HOST_CACHE_GB",
                    "type": "host_cache",
                    "display": translate("Tools", "Host Cache (GiB):")
                }
                    ],
                    "Align_Substitution_Matrix.py": [
                        {
                            "var_name": "title_sub_io",
                            "type": "title",
                            "display": translate("Tools", "Input Settings:")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": (".fasta", ".fa", ".faa"),
                            "include_ext": True,
                            "dir_key": "FASTA_DIR",
                            "display": translate("Tools", "Sequence Set (.fasta/.fa/.faa):")
                        },
                        {
                            "var_name": "MATRIX",
                            "type": "dropdown",
                            "options": ["BLOSUM45", "BLOSUM50", "BLOSUM62", "BLOSUM80", "BLOSUM90", "PAM30", "PAM70", "PAM250"],
                            "name_options": True,
                            "display": translate("Tools", "Substitution Matrix:")
                        },
                        {
                            "var_name": "BLASTP_DIR",
                            "type": "blast_directory",
                            "display": translate("Tools", "BLASTP Directory:")
                        },
                        {
                            "var_name": "SCORE_METRIC",
                            "type": "dropdown",
                            "options": score_metric_labels(["evalue", "efi_alignment_score"]),
                            "option_values": ["evalue", "efi_alignment_score"],
                            "display": translate("Tools", "Score:")
                        },
                        {
                            "var_name": "title_sub_hw",
                            "type": "title",
                            "display": translate("Tools", "Hardware & Workspace Settings:")
                        },
                        {
                            "var_name": "NUM_THREADS",
                            "type": "slider",
                            "min": 1,
                            "max": MAX_CORES,
                            "display": translate("Tools", "CPU Workers:")
                        },
                        {
                            "var_name": "BATCH_SIZE",
                            "type": "text",
                            "display": translate("Tools", "Batch Size:")
                        }
                    ],
                    "Parse_BLAST_Output.py": [
                        {
                            "var_name": "title_parse",
                            "type": "title",
                            "display": translate("Tools", "Parse External BLAST Output:")
                        },
                        {
                            "var_name": "INPUT_BLAST_TABULAR",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Networks_EValues"),
                            "extension": (".tabular", ".txt", ".tab", ".tsv"),
                            "include_ext": True,
                            "dir_key": "NETWORK_DIR",
                            "display": translate("Tools", "BLAST Results (.tabular/.txt/.tab/.tsv):")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": ".fasta",
                            "include_ext": True,
                            "dir_key": "FASTA_DIR",
                            "display": translate("Tools", "Sequence Set (.fasta):")
                        },
                        {
                            "var_name": "SCORE_METRIC",
                            "type": "dropdown",
                            "options": score_metric_labels(["evalue", "efi_alignment_score"]),
                            "option_values": ["evalue", "efi_alignment_score"],
                            "display": translate("Tools", "Score:")
                        },
                        {
                            "var_name": "BLAST_LAYOUT",
                            "type": "dropdown",
                            "options": [
                                translate("Tools", "Standard (outfmt 6)", "BLAST layout"),
                                translate("Tools", "Fields Header (outfmt 7)", "BLAST layout"),
                                translate("Tools", "Custom Columns (1-based indexing)")
                            ],
                            "option_values": [
                                "standard_outfmt6",
                                "outfmt7_fields",
                                "custom_columns"
                            ],
                            "display": translate("Tools", "BLAST Layout:")
                        },
                        {
                            "var_name": "BITSCORE_COLUMN",
                            "type": "number",
                            "display": translate("Tools", "Bit Score Column:")
                        },
                        {
                            "var_name": "QUERY_COLUMN",
                            "type": "number",
                            "display": translate("Tools", "Query Column:")
                        },
                        {
                            "var_name": "SUBJECT_COLUMN",
                            "type": "number",
                            "display": translate("Tools", "Subject Column:")
                        },
                        {
                            "var_name": "EVALUE_COLUMN",
                            "type": "number",
                            "display": translate("Tools", "EValue Column:")
                        }
                    ]
                }
            },
            "Embedding_MSA": {
                "scripts": {
                    "Embedding_MSA.py": [
                        {
                            "var_name": "title_io",
                            "type": "title",
                            "display": translate("Tools", "Input & Output Settings:")
                        },
                        {
                            "var_name": "USE_SEQUENCE_FILTER",
                            "type": "switch",
                            "display": translate("Tools", "Use Sequence Filter:")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": ".fasta",
                            "include_ext": True,
                            "dir_key": "FASTA_DIR",
                            "display": translate("Tools", "Sequence Set (.fasta):")
                        },
                        {
                            "var_name": "INPUT_EMBED",
                            "type": "dropdown_from_folder",
                            "folder": "Embeddings",
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "EMBED_DIR",
                            "display": translate("Tools", "Embedding Set (.h5):")
                        },
                        {
                            "var_name": "INPUT_NETWORK",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Networks_EValues"),
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "NETWORK_DIR",
                            "display": translate("Tools", "Network File (.h5):")
                        },
                        {
                            "var_name": "INPUT_NETWORK_EMBED",
                            "type": "dropdown_from_folder",
                            "folder": "Embeddings",
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "EMBED_DIR",
                            "optional": True,
                            "display": translate("Tools", "Network Embeddings:")
                        },
                        {
                            "var_name": "title_guide",
                            "type": "title",
                            "display": translate("Tools", "Guide Tree Settings:")
                        },
                        {
                            "var_name": "TREE_METHOD",
                            "type": "dropdown",
                            "options": [
                                translate("Tools", "UPGMA (Fast)"),
                                translate("Tools", "Neighbor-joining (Slow)"),
                            ],
                            "option_values": ["UPGMA (Fast)", NEIGHBOR_JOINING_TREE_METHOD],
                            "display": translate("Tools", "Tree Building Method:")
                        },
                        {
                            "var_name": "BOOTSTRAP_TREE",
                            "type": "switch",
                            "display": translate("Tools", "Noise-Perturbed Trees:")
                        },
                        {
                            "var_name": "NUM_TREES",
                            "type": "number",
                            "display": translate("Tools", "Number of Perturbed Trees:")
                        },
                        {
                            "var_name": "NOISE_SCALE",
                            "type": "slider_float",
                            "min": 0,
                            "max": 100,
                            "scale": 1000.0,
                            "display": translate("Tools", "Normalized Noise Scale (0 to 0.1):")
                        },
                        {
                            "var_name": "ALIGNMENT_SCORE",
                            "type": "dropdown",
                            "options": alignment_mode_labels(["global", "local"]),
                            "option_values": ["global", "local"],
                            "display": translate("Tools", "Score Mode:")
                        },
                        {
                            "var_name": "SHOW_REGRESSION_PLOT",
                            "type": "switch",
                            "display": translate("Tools", "Show Isotonic Regression Plot:")
                        },
                        {
                            "var_name": "NORMALIZATION_MODE",
                            "type": "dropdown",
                            "options": normalization_labels(NORMALIZATION_MODES),
                            "option_values": list(NORMALIZATION_MODES),
                            "display": translate("Tools", "Normalization Mode:")
                        },
                        {
                            "var_name": "CALIBRATED_IMPUTATION",
                            "type": "switch",
                            "display": translate("Tools", "Calibrated Imputation:")
                        },
                        {
                            "var_name": "title_align",
                            "type": "title",
                            "display": translate("Tools", "Alignment Settings:")
                        },
                        {
                            "var_name": "GAP_OPEN",
                            "type": "negative_number",
                            "display": translate("Tools", "Gap Open Penalty:")
                        },
                        {
                            "var_name": "GAP_EXTEND",
                            "type": "negative_number",
                            "display": translate("Tools", "Gap Extend Penalty:")
                        },
                        {
                            "var_name": "WORKERS",
                            "type": "slider",
                            "min": 1,
                            "max": MAX_CORES,
                            "display": translate("Tools", "CPU Workers:")
                        },
                        {
                            "var_name": "DEVICE_SELECTION",
                            "type": "device_dropdown",
                            "display": translate("Tools", "Device:")
                        }
                    ],
                    "Sparse_MSA_Converter.py": [
                        {
                            "var_name": "title_sparse",
                            "type": "title",
                            "display": translate("Tools", "Sparse MSA Converter Settings:")
                        },
                        {
                            "var_name": "CONVERT_ALL",
                            "type": "switch",
                            "display": translate("Tools", "Convert All Alignments:")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Multiple_Alignments"),
                            "extension": ".fasta",
                            "include_ext": True,
                            "dir_key": "MSA_DIR",
                            "display": translate("Tools", "Input MSA (.fasta):")
                        }
                    ]
                }
            },
            "Embedding_and_Network_Tools": {
                "scripts": {
                    "Embedding_Injection.py": [
                        {
                            "var_name": "title_inj",
                            "type": "title",
                            "display": translate("Tools", "Embedding Injection Settings:")
                        },
                        {
                            "var_name": "INPUT_EMBED",
                            "type": "dropdown_from_folder",
                            "folder": "Embeddings",
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "EMBED_DIR",  # <-- Added
                            "display": translate("Tools", "Input Embedding Set (.h5):")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": ".fasta",
                            "include_ext": True,
                            "dir_key": "FASTA_DIR",  # <-- Added
                            "display": translate("Tools", "Input Sequence Set (.fasta):")
                        }
                    ],
                    "Embedding_Extraction.py": [
                        {
                            "var_name": "title_ext",
                            "type": "title",
                            "display": translate("Tools", "Embedding Extraction Settings:")
                        },
                        {
                            "var_name": "INPUT_EMBED",
                            "type": "dropdown_from_folder",
                            "folder": "Embeddings",
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "EMBED_DIR",  # <-- Added
                            "display": translate("Tools", "Input Embedding Set (.h5):")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": ".fasta",
                            "include_ext": True,
                            "dir_key": "FASTA_DIR",  # <-- Added
                            "display": translate("Tools", "Input Sequence Set (.fasta):")
                        }
                    ],
                    "Network_Injection.py": [
                        {
                            "var_name": "title_net_inj",
                            "type": "title",
                            "display": translate("Tools", "Network Injection Settings:")
                        },
                        {
                            "var_name": "OLD_NETWORK",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Networks_EValues"),
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "NETWORK_DIR",
                            "display": translate("Tools", "Input Network Edges (.h5):")
                        },
                        {
                            "var_name": "NEW_EMBEDDINGS",
                            "type": "dropdown_from_folder",
                            "folder": "Embeddings",
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "EMBED_DIR",  # <-- Added
                            "display": translate("Tools", "Input Embedding Set (.h5):")
                        },
                        {
                            "var_name": "WORKERS",
                            "type": "slider",
                            "min": 1,
                            "max": MAX_CORES,
                            "display": translate("Tools", "CPU Workers:")
                        },
                        {
                            "var_name": "BATCH_SIZE",
                            "type": "text",
                            "display": translate("Tools", "Batch Size:")
                        },
                        {
                            "var_name": "DEVICE_SELECTION",
                            "type": "device_dropdown",
                            "display": translate("Tools", "Device:")
                        },
                        {
                            "var_name": "EXECUTION_MODE",
                            "type": "dropdown",
                            "options": execution_mode_labels(["auto", "scalar", "tiled"]),
                            "option_values": ["auto", "scalar", "tiled"],
                            "display": translate("Tools", "Execution Mode:")
                        },
                        {
                            "var_name": "HOST_CACHE_GB",
                            "type": "host_cache",
                            "display": translate("Tools", "Host Cache (GiB):")
                        }
                    ],
                    "Network_Extraction.py": [
                        {
                            "var_name": "title_net_ext",
                            "type": "title",
                            "display": translate("Tools", "Network Extraction Settings:")
                        },
                        {
                            "var_name": "INPUT_NET",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Networks_EValues"),
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "NETWORK_DIR",  # <-- Added
                            "display": translate("Tools", "Input Network Edges (.h5):")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "dropdown_from_folder",
                            "folder": os.path.join("Input_Files", "Sequence_Sets"),
                            "extension": ".fasta",
                            "include_ext": True,
                            "dir_key": "FASTA_DIR",  # <-- Added
                            "display": translate("Tools", "Input Sequence Set (.fasta):")
                        }
                    ]
                }
            },
            "Others": {
                "scripts": {
                    "Embedding_PWA.py": [
                        {
                            "var_name": "title_pwa_io",
                            "type": "title",
                            "display": translate("Tools", "Embedding Input:")
                        },
                        {
                            "var_name": "INPUT_EMBED",
                            "type": "dropdown_from_folder",
                            "folder": "Embeddings",
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "EMBED_DIR",
                            "display": translate("Tools", "Embedding Set (.h5):")
                        },
                        {
                            "var_name": "title_pwa_headers",
                            "type": "title",
                            "display": translate("Tools", "Target Sequences:")
                        },
                        {
                            "var_name": "REF_HEADER",
                            "type": "text",
                            "display": translate("Tools", "Reference Header:")
                        },
                        {
                            "var_name": "MANUAL_REF_SEQ",
                            "type": "switch",
                            "display": translate("Tools", "Manual Ref Seq:")
                        },
                        {
                            "var_name": "REF_SEQUENCE",
                            "type": "text",
                            "display": translate("Tools", "Ref Sequence (Optional):")
                        },
                        {
                            "var_name": "TAR_HEADER",
                            "type": "text",
                            "display": translate("Tools", "Target Header:")
                        },
                        {
                            "var_name": "MANUAL_TAR_SEQ",
                            "type": "switch",
                            "display": translate("Tools", "Manual Tar Seq:")
                        },
                        {
                            "var_name": "TAR_SEQUENCE",
                            "type": "text",
                            "display": translate("Tools", "Tar Sequence (Optional):")
                        },
                        {
                            "var_name": "HIGHLIGHT_POSITIONS",
                            "type": "text",
                            "display": translate("Tools", "Highlight Pos (e.g., 1, 4-6):")
                        },
                        {
                            "var_name": "EMBEDDING_MODEL",
                            "type": "dropdown",
                            "options": get_supported_embedding_models(),
                            "model_license_labels": True,
                            "minimum_characters": 20,
                            "display": translate("Tools", "Embedding Model:")
                        },
                        {
                            "var_name": "title_pwa_params",
                            "type": "title",
                            "display": translate("Tools", "Alignment Parameters:")
                        },
                        {
                            "var_name": "ALIGNMENT_MODE",
                            "type": "dropdown",
                            "options": alignment_mode_labels(["global", "local"]),
                            "option_values": ["global", "local"],
                            "display": translate("Tools", "Alignment Mode:")
                        },
                        {
                            "var_name": "LOCAL_GAP_P",
                            "type": "negative_number",
                            "display": translate("Tools", "Local Align Gap Penalty:")
                        },
                        {
                            "var_name": "GLOBAL_GAP_P",
                            "type": "negative_number",
                            "display": translate("Tools", "Global Align Gap Penalty:")
                        },
                        {
                            "var_name": "SIMILARITY_MATRIX",
                            "type": "dropdown",
                            "options": ["BLOSUM45", "BLOSUM50", "BLOSUM62", "BLOSUM80", "BLOSUM90", "PAM30", "PAM70", "PAM250"],
                            "name_options": True,
                            "display": translate("Tools", "Similarity Matrix:")
                        },
                        {
                            "var_name": "GENERATE_REPORT",
                            "type": "switch",
                            "display": translate("Tools", "Generate Report:")
                        }
                    ],
                    "Embedding_SSEARCH.py": [
                        {
                            "var_name": "title_ss_io",
                            "type": "title",
                            "display": translate("Tools", "Input Files:")
                        },
                        {
                            "var_name": "INPUT_EMBED",
                            "type": "dropdown_from_folder",
                            "folder": "Embeddings",
                            "extension": ".h5",
                            "include_ext": True,
                            "dir_key": "EMBED_DIR",
                            "display": translate("Tools", "Embedding Set (.h5):")
                        },
                        {
                            "var_name": "title_ss_query",
                            "type": "title",
                            "display": translate("Tools", "Query Parameters:")
                        },
                        {
                            "var_name": "QUERY_HEADER",
                            "type": "text",
                            "display": translate("Tools", "Query Header:")
                        },
                        {
                            "var_name": "MANUAL_QUERY_SEQ",
                            "type": "switch",
                            "display": translate("Tools", "Manual Query Seq:")
                        },
                        {
                            "var_name": "QUERY_SEQUENCE",
                            "type": "text",
                            "display": translate("Tools", "Query Sequence (Optional):")
                        },
                        {
                            "var_name": "OUTPUT_NAME",
                            "type": "text",
                            "display": translate("Tools", "Output Name:")
                        },
                        {
                            "var_name": "TOP_K",
                            "type": "number",
                            "display": translate("Tools", "Top K Hits:")
                        },
                        {
                            "var_name": "NORM_THRESHOLD",
                            "type": "text",
                            "display": translate("Tools", "Norm Score Cutoff (Optional):")
                        },
                        {
                            "var_name": "title_ss_params",
                            "type": "title",
                            "display": translate("Tools", "Alignment Parameters:")
                        },
                        {
                            "var_name": "ALIGNMENT_MODE",
                            "type": "dropdown",
                            "options": alignment_mode_labels(["global", "local"]),
                            "option_values": ["global", "local"],
                            "display": translate("Tools", "Alignment Mode:")
                        },
                        {
                            "var_name": "NORM_MODE",
                            "type": "dropdown",
                            "options": normalization_labels(NORMALIZATION_MODES),
                            "option_values": list(NORMALIZATION_MODES),
                            "display": translate("Tools", "Normalization Mode:")
                        },
                        {
                            "var_name": "LOCAL_GAP_P",
                            "type": "negative_number",
                            "display": translate("Tools", "Local Align Gap Penalty:")
                        },
                        {
                            "var_name": "GLOBAL_GAP_P",
                            "type": "negative_number",
                            "display": translate("Tools", "Global Align Gap Penalty:")
                        },
                        {
                            "var_name": "SIMILARITY_MATRIX",
                            "type": "dropdown",
                            "options": ["BLOSUM45", "BLOSUM50", "BLOSUM62", "BLOSUM80", "BLOSUM90", "PAM30", "PAM70", "PAM250"],
                            "name_options": True,
                            "display": translate("Tools", "Similarity Matrix:")
                        },
                        {
                            "var_name": "WORKERS",
                            "type": "slider",
                            "min": 1,
                            "max": MAX_CORES,
                            "display": translate("Tools", "CPU Workers:")
                        },
                        {
                            "var_name": "DEVICE_SELECTION",
                            "type": "device_dropdown",
                            "display": translate("Tools", "Device:")
                        },
                        {
                            "var_name": "ACCELERATOR_PRECISION",
                            "type": "dropdown",
                            "options": [
                                translate("Tools", AUTOMATIC_32BIT_PRECISION_LABEL),
                                translate("Tools", FP32_PRECISION_LABEL),
                                translate("Tools", TF32_PRECISION_LABEL),
                                translate("Tools", BF16_PRECISION_LABEL),
                            ],
                            "option_values": [
                                "automatic_32bit", "float32", "tf32", "bf16"
                            ],
                            "display": translate("Tools", "Precision:")
                        },
                        {
                            "var_name": "GENERATE_FASTA",
                            "type": "switch",
                            "display": translate("Tools", "Generate FASTA File:")
                        }
                    ],
                    "Predict_Structures.py": [
                        {
                            "var_name": "PREDICTION_MODEL",
                            "type": "dropdown",
                            "options": [
                                translate("Tools", "Local (ESM3 Open Model)", "prediction model"),
                                translate("Tools", "Remote (Biohub API)", "prediction model"),
                            ],
                            "option_values": ["local", "remote"],
                            "display": translate("Tools", "Folding Model:")
                        },
                        {
                            "var_name": "MAX_SEQUENCES",
                            "type": "number",
                            "accessible_name": translate("Tools", "Maximum Sequences"),
                            "display": translate("Tools", "Max Seq:")
                        },
                        {
                            "var_name": "BATCH_INPUT",
                            "type": "switch",
                            "display": translate("Tools", "Batch Input:")
                        },
                        {
                            "var_name": "SEQUENCE",
                            "type": "text",
                            "display": translate("Tools", "Sequence:")
                        },
                        {
                            "var_name": "SEQUENCE_NAME",
                            "type": "text",
                            "display": translate("Tools", "Sequence Name:")
                        },
                        {
                            "var_name": "INPUT_FASTA",
                            "type": "file_browse",
                            "filter": FASTA_FILE_FILTER,
                            "display": translate("Tools", "FASTA File:")
                        }
                    ]
                }
            }
        }
        
        # --- SPLIT LAYOUT ---
        self.main_layout = QVBoxLayout(self.central_widget)
        
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(12)
        self.main_layout.addWidget(self.splitter)
        
        # --- LEFT SIDE SETUP ---
        self.left_widget = QWidget()
        self.left_panel = QVBoxLayout(self.left_widget)
        self.left_panel.setContentsMargins(0, 0, 0, 0)
        self.splitter.addWidget(self.left_widget)
        
        self.left_split = QSplitter(Qt.Orientation.Vertical)
        self.left_split.setHandleWidth(12)
        self.left_panel.addWidget(self.left_split)
        
        # Left Top: Tabs
        self.left_top_widget = QWidget()
        self.left_top_layout = QVBoxLayout(self.left_top_widget)
        self.left_top_layout.setContentsMargins(0, 0, 0, 0)
        
        self.tabs = prepare_tab_widget(QTabWidget())
        self.left_top_layout.addWidget(self.tabs)
        
        # Left Bottom: the Tip Panel, down to the window's bottom
        self.left_bottom_widget = QWidget()
        self.left_bottom_layout = QVBoxLayout(self.left_bottom_widget)
        self.left_bottom_layout.setContentsMargins(0, 0, 0, 0)
        self.left_bottom_layout.setSpacing(TOKENS["card_gap"])

        self.tip_panel = SpacedTipLabel(translate("Tools", "Hover or focus on an input to see its description."))
        self.tip_panel.setMinimumHeight(20)
        add_hint_icon(self.tip_panel)
        self.left_bottom_layout.addWidget(self.tip_panel, 1)

        self.left_split.addWidget(self.left_top_widget)
        self.left_split.addWidget(self.left_bottom_widget)

        # The initial heights: the tabs get most of the room, the tip panel its fixed
        # height (TIP_PANEL_LINES). What the panel shows never changes its height.
        self.left_split.setSizes([500, self.left_bottom_widget.sizeHint().height()])
        PanelHeightAtFirstLayout(self.left_split)

        # Ensure that if the user resizes the window, extra space goes to the tabs
        self.left_split.setStretchFactor(0, 1)
        self.left_split.setStretchFactor(1, 0)

        # --- RIGHT SIDE SETUP ---
        self.right_widget = QWidget()
        self.right_panel = QVBoxLayout(self.right_widget)
        self.right_panel.setContentsMargins(0, 0, 0, 0)
        self.right_panel.setSpacing(TOKENS["card_gap"])
        self.splitter.addWidget(self.right_widget)

        # Set initial partition to 70% main panel (left) and 30% side panel (right)
        self.splitter.setSizes([70, 30])
        self.splitter.setStretchFactor(0, 7)
        self.splitter.setStretchFactor(1, 3)

        # Level with the tab bar once the tabs exist (_align_help_with_tabs).
        self.desc_title = set_role(QLabel(translate("Tools", "Script Description")), "title")
        self.right_panel.addWidget(self.desc_title, 0)

        # The help page draws its own card (ResponsiveTextBrowser.page_html).
        self.script_desc_text = ResponsiveTextBrowser()
        self.script_desc_text.setReadOnly(True)
        font = self.script_desc_text.font()
        font.setPointSize(10)
        self.script_desc_text.setFont(font)
        self.right_panel.addWidget(self.script_desc_text, 1)
        self.language_selector = LanguageSelector()
        self.language_selector.language_chosen.connect(lambda setting: choose_language(self, setting))
        # A language chosen in another window comes here when this one is next activated.
        self.language_follower = LanguageFollower(self)
        self.appearance_switch = AppearanceButton(mode=configured_appearance_mode(), dark=is_dark())
        self.appearance_switch.appearance_changed.connect(lambda mode: choose_appearance_mode(self, mode))
        self.theme_switch = ThemeColorButton(TOOLS_THEME_SETTING, color=theme_color())
        self.theme_switch.color_chosen.connect(lambda color: choose_theme_color(self, color))
        self.contrast_switch = HighContrastButton()
        self.contrast_switch.high_contrast_chosen.connect(lambda on: choose_high_contrast(self, on))
        # Exit fills the row under the help card up to the Language dropdown, so
        # the tip panel reaches the window's bottom.
        self.btn_exit = QPushButton(translate("Tools", "Exit"))
        self.btn_exit.clicked.connect(self.close)
        self.right_panel.addLayout(
            language_selector_row(self.language_selector, self.theme_switch, leading=self.btn_exit,
                                  contrast_switch=self.contrast_switch,
                                  appearance_switch=self.appearance_switch)
        )

        self.script_data = {} 
        self.tab_paths = [] 
        self._tool_form_layouts = []

        self.tip_db = {}
        self.network_completeness_cache = dict(carried["network_completeness_cache"]) if carried else {}
        # The model each embeddings file records, per file (file_cache_key), like the network facts above.
        self.embedding_model_cache = dict(carried["embedding_model_cache"]) if carried and "embedding_model_cache" in carried else {}

        self.tabs.currentChanged.connect(self.on_tab_changed)

        # An unusable tools_settings.json is left as it is: the fields show their
        # defaults, report_settings_load_error() says so once the window is
        # shown, and Save Directories and Run refuse until the file is fixed.
        if carried:
            self.settings_load_error = carried["settings_load_error"]
        else:
            try:
                read_shared_settings(_PROJECT_ROOT)
                self.settings_load_error = None
            except ToolSettingsError as error:
                self.settings_load_error = error

        self.load_tools()
        self.create_directories_tab()
        self._prepare_responsive_controls()
        self._align_all_tool_cards()
        self._harmonize_tab_page_widths()
        self._apply_initial_window_geometry()
        self._align_help_with_tabs()
        self._route_native_tooltips_to_tip_panel()
        self._appearance_watcher = install_appearance_watcher(self, self._on_system_appearance_changed)
        apply_window_titlebar_theme(self, is_dark())

    def report_settings_load_error(self):
        """Warn, once the window is shown, that tools_settings.json is unusable."""
        if self.settings_load_error is None:
            return
        QMessageBox.warning(
            self,
            translate("Tools", "Tools Settings Not Loaded"),
            translate(
                "Tools",
                "{error}\n\nThe window shows the default values, "
                "and the file was left unchanged. Saving directories and running "
                "tools will not work until you correct the file, or delete it to "
                "start over from the default settings.",
            ).format(error=self.settings_load_error),
        )

    def _align_help_with_tabs(self):
        """Start the help card level with the tabs' card, and shade both cards."""
        bar = self.tabs.tabBar()
        bar.ensurePolished()
        self.desc_title.setFixedHeight(bar.sizeHint().height())
        self._card_shadows = CardShadows(
            self.central_widget, [self.tabs.findChild(QStackedWidget), self.script_desc_text]
        )

    def _set_state_tip(self, widgets, base, note=None, kind="info"):
        """Show base on widgets with a note about their state added (base itself without one)."""
        entry = with_note(base, kind, note) if note else base
        for widget in widgets:
            set_tip_tooltip(widget, entry)
            self.tip_db[widget] = entry
            widget.installEventFilter(self)

    def _route_native_tooltips_to_tip_panel(self):
        """Route every native widget tooltip through the shared help panel."""
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.installEventFilter(self)
    
    def create_directories_tab(self):
        scroll, tab, main_layout = tool_tab_page()
        form_widget, layout = tool_section()

        header = QWidget()
        header.setObjectName("toolHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(0)

        desc_label = ToolTitleLabel(translate("Tools", "Global Directory Settings"), DIRECTORIES_ICON)

        btn_save = set_role(QPushButton(translate("Tools", "Save Directories")), "primary")
        btn_save.setObjectName("saveDirectoriesButton")
        fit_buttons_to_text(btn_save)
        btn_save.clicked.connect(self.save_directories)

        directory_actions = QWidget()
        directory_actions.setObjectName("directoryActionButtons")
        directory_actions.setProperty(
            "originalSingleButtonHeight", btn_save.sizeHint().height()
        )
        directory_action_layout = QHBoxLayout(directory_actions)
        directory_action_layout.setContentsMargins(0, 0, 0, 0)
        directory_action_layout.setSpacing(0)
        directory_action_layout.addWidget(btn_save)
        directory_action_layout.addStretch()

        header_layout.addWidget(
            directory_actions,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        header_layout.addWidget(desc_label, 1)
        layout.addRow(header)
        
        self.dir_inputs = {}
        self.directory_open_buttons = {}
        dir_defaults = dict(DEFAULT_DIRECTORY_PATHS)
        
        # Saved paths replace the defaults (an unusable file is reported on opening)
        saved_directories = _starting_settings_document(self).get("DIRECTORIES", {})
        if isinstance(saved_directories, dict):
            for key in dir_defaults:
                if key in saved_directories:
                    dir_defaults[key] = saved_directories[key]

        # Each shows the folder it names now; the two that get large files also the room free there.
        dir_tips = {
            "FASTA_DIR": Tip(translate("Tools", "Directory containing unaligned FASTA sequence files (`.fasta`) for sequence sets and subsets."), live=_folder_note),
            "MSA_DIR": Tip(translate("Tools", "Directory containing multiple sequence alignment files (`.fasta`, `.h5`, or `_sparse.h5`)."), live=_folder_note),
            "EMBED_DIR": Tip(translate("Tools", "Directory containing pre-computed protein language model embedding databases (`.h5`)."), live=_folder_note),
            "NETWORK_DIR": Tip(translate("Tools", "Directory containing pairwise similarity networks, E-value matrices, and BLAST tabular files (`.h5`, `.tabular`)."), live=_folder_note),
            "REPORT_DIR": Tip(translate("Tools", "Directory where generated pairwise alignment HTML reports and SSEARCH result files are saved."), live=_folder_space_note),
            "STRUCTURE_DIR": Tip(translate("Tools", "Directory where Predict Structures saves the predicted structures (`.pdb`). They are separate from the structures the Viewer's `esmfold` command keeps."), live=_folder_space_note),
            "SETTING_EXPORT_DIR": Tip(translate("Tools", "Directory where per-tool JSON settings files are exported for command-line execution."), live=_folder_space_note),
        }
        dir_labels = {
            "EMBED_DIR": translate("Tools", "Embedding Directory:"),
            "FASTA_DIR": translate("Tools", "FASTA Directory:"),
            "MSA_DIR": translate("Tools", "MSA Directory:"),
            "NETWORK_DIR": translate("Tools", "Network Directory:"),
            "REPORT_DIR": translate("Tools", "Alignment Report Directory:"),
            "STRUCTURE_DIR": translate("Tools", "Folded Structure Directory:"),
            "SETTING_EXPORT_DIR": translate("Tools", "Setting Export Directory:"),
        }
        
        for key, current_val in dir_defaults.items():
            ui_element = QWidget()
            h_lay = QHBoxLayout(ui_element)
            h_lay.setContentsMargins(0, 0, 0, 0)
            
            clean_val_str = str(current_val).replace('r"', '"').replace("r'", "'").strip("\"'")
            le = QLineEdit(clean_val_str)
            open_button = icon_button("folder-open", translate("Tools", "Open Folder"))
            open_button.setFixedWidth(30)
            open_button.setEnabled(bool(le.text().strip()))
            btn = set_role(QPushButton(translate("Tools", "Browse...")), "compact")

            def open_selected_folder(checked=False, line_edit=le):
                raw_path = line_edit.text().strip()
                if not raw_path:
                    return
                folder = os.path.expanduser(raw_path)
                if not os.path.isabs(folder):
                    folder = os.path.join(_PROJECT_ROOT, folder)
                folder = os.path.abspath(folder)
                os.makedirs(folder, exist_ok=True)
                Desktop_Open.open_path(folder)

            open_button.clicked.connect(open_selected_folder)
            le.textChanged.connect(
                lambda text, target=open_button: target.setEnabled(bool(text.strip()))
            )
            self.directory_open_buttons[key] = open_button
            
            def open_folder_dialog(checked=False, line_edit=le):
                folder = QFileDialog.getExistingDirectory(
                    self, translate("Tools", "Select Directory"), line_edit.text() if line_edit.text() else ""
                )
                if folder:
                    import os
                    line_edit.setText(os.path.normpath(folder))
                    
            btn.clicked.connect(open_folder_dialog)
            h_lay.addWidget(le)
            h_lay.addWidget(open_button)
            h_lay.addWidget(btn)
            
            lbl = QLabel(dir_labels[key])
            layout.addRow(lbl, ui_element)
            self.dir_inputs[key] = le
            
            tip = tool_tip_entry(dir_tips.get(key), key, lbl, le, DEFAULT_DIRECTORY_PATHS.get(key, MISSING))
            set_tip_tooltip(ui_element, tip)
            self.tip_db[ui_element] = tip
            self.tip_db[lbl] = tip
            self.tip_db[le] = tip
            ui_element.installEventFilter(self)
            lbl.installEventFilter(self)
            le.installEventFilter(self)
            
        add_tool_section(main_layout, form_widget)
        main_layout.addStretch() # Pushes the form strictly to the top
        self._tool_form_layouts.append(layout)

        self.tabs.addTab(scroll, translate("Tools", "Directories"))
        self.tab_paths.append("DIRECTORIES_TAB")

    def save_directories(self):
        new_settings = {}
        for key, le in self.dir_inputs.items():
            raw_path = le.text().strip()
            # Save the path exactly as written
            new_settings[key] = os.path.normpath(raw_path) if raw_path else ""

        # Only DIRECTORIES is replaced. A settings file that cannot be read is
        # reported and kept, because rewriting it would drop every tool section.
        try:
            save_shared_directories(_PROJECT_ROOT, new_settings)
        except ToolSettingsError as error:
            QMessageBox.critical(
                self,
                translate("Tools", "Directories Not Saved"),
                translate(
                    "Tools",
                    "{error}\n\nThe file was left unchanged. Correct it, or delete "
                    "it to start over from the default settings, then save the "
                    "directories again.",
                ).format(error=error),
            )
            return
        except Exception as e:
            QMessageBox.critical(
                self, translate("Tools", "Error"),
                translate("Tools", "Failed to save directories:\n{error}").format(error=e),
            )
            return
        QMessageBox.information(
            self, translate("Tools", "Success"),
            translate("Tools", "Global directories saved to JSON successfully."),
        )

    def load_tools(self):
        tools_dir = os.path.join(_SRC_DIR, "tools")
        if not os.path.exists(tools_dir):
            QMessageBox.critical(
                self, translate("Tools", "Error"),
                translate("Tools", "Could not find '{folder}' directory.").format(folder=tools_dir),
            )
            return
            
        for tab_key, settings_def in self.MANUAL_SETTINGS.items():
            self.create_combined_tab(
                tools_dir,
                tab_key,
                settings_def["scripts"],
            )

        if self.tabs.count() > 0:
            self.on_tab_changed(0)
            
    def on_tab_changed(self, index):
        if index >= 0 and index < len(self.tab_paths):
            path = self.tab_paths[index]
            if path == "DIRECTORIES_TAB":
                # The Markdown stays in the code; only the words are translated.
                heading = translate("Tools", "Global Directory Settings")
                dir_md = "## {heading}\n\n{text}".format(
                    heading=heading,
                    text=translate(
                        "Tools",
                        "Define paths to folders used globally across the SSN tool scripts. "
                        "These configurations are automatically saved, validated, and loaded at runtime by all scripts.",
                    ),
                )
                dir_html = render_markdown_with_math(dir_md)
                dir_html = dir_html.replace("<table>", '<table border="1" cellpadding="6" style="border-collapse: collapse;">')
                self.script_desc_text.setHtml(add_help_heading_icons(dir_html, {heading: DIRECTORIES_ICON}))
                return
                
            # Get the exact name of the current tab
            tab_name = self.tabs.tabText(index)
            tab_widget = self.tabs.widget(index)
            description_key = (
                tab_widget.property("descriptionKey")
                if tab_widget is not None
                else None
            ) or tab_name
            
            # Formulate the target Markdown file paths (checking both exact match and underscore match)
            md_name = f"{description_key}.md"
            alt_md_name = f"{description_key.replace(' ', '_')}.md"
            
            md_path = os.path.join(Help_Pages.HELP_PAGES_DIR, md_name)
            alt_md_path = os.path.join(Help_Pages.HELP_PAGES_DIR, alt_md_name)
            
            markdown_content = ""
            # Headings this window writes; a help page's own come from HELP_HEADING_ICONS.
            headings = {translate("Tools", "Benchmark"): BENCHMARK_ICON}
            
            # Try the exact Markdown file, then the underscore version. Each
            # shows in the window's language when it has a current translation.
            for candidate in (md_path, alt_md_path):
                if os.path.exists(candidate):
                    markdown_content = Help_Pages.help_page_text(candidate, installed_language())
                    break
            
            # Otherwise fall back to the Python script's internal docstring
            if not markdown_content.strip():
                s_data = self.script_data.get(path, {})
                docstring = s_data.get('docstring', '')
                
                if docstring.strip():
                    heading = translate("Tools", "Internal Documentation")
                    headings[heading] = INTERNAL_DOCUMENTATION_ICON
                    markdown_content = "## {heading}\n\n```text\n{docstring}\n```".format(
                        heading=heading,
                        docstring=docstring.strip(),
                    )
                else:
                    # Final placeholder if absolutely nothing is found
                    heading = translate("Tools", "Documentation Missing")
                    headings[heading] = MISSING_DOCUMENTATION_ICON
                    markdown_content = "## {heading}\n\n{missing}\n\n{add_one}\n\n`{path}`".format(
                        heading=heading,
                        missing=translate("Tools", "No documentation file found for this tab."),
                        add_one=translate("Tools", "To add one, create a Markdown document at:"),
                        path=os.path.join('src', 'tools', 'tool_descriptions', md_name),
                    )
            
            html_content = render_markdown_with_math(markdown_content.strip())
            html_content = html_content.replace("<table>", '<table border="1" cellpadding="6" style="border-collapse: collapse;">')
            self.script_desc_text.setHtml(add_help_heading_icons(html_content, headings))
            
    def _populate_script_layout(
        self,
        layout,
        script_name,
        script_path,
        script_settings_def,
        source,
        tree,
    ):
        defined_vars = {item["var_name"]: item for item in script_settings_def}
        settings = []
        saved_values = _starting_settings_document(self).get(script_name)
        if not isinstance(saved_values, dict):
            saved_values = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in defined_vars:
                        val_str = ast.get_source_segment(source, node.value)
                        
                        # First get the hardcoded default via AST
                        try:
                            default_val = ast.literal_eval(node.value)
                            shown_default = default_val
                        except Exception:
                            default_val = val_str.strip("\"'")
                            shown_default = MISSING  # an expression: nothing fixed to show
                            
                        actual_val = default_val
                        
                        # Then overwrite it with the saved value, if there is one
                        if target.id in saved_values:
                            actual_val = saved_values[target.id]
                            if default_val is None and actual_val == "None":
                                # What an earlier version saved for a field it showed as "None".
                                actual_val = None

                        # Dynamic default fallbacks for GUI fields if empty or containing expressions
                        if target.id == "SAFE_TEMP_DIR" and (actual_val is None or str(actual_val).strip() == "" or "os.path" in str(actual_val)):
                            actual_val = os.path.normpath(os.path.join(os.path.expanduser("~"), "Alignment_TEMP"))
                            
                        settings.append({
                            'name': target.id, 'value': val_str, 'actual_val': actual_val,
                            'default': shown_default,
                            'lineno': node.lineno, 'node': node, 'def': defined_vars[target.id]
                        })
                        
        if len(settings) == 0:
            return
            
        inputs = {}
        row_widgets = {}
        skip_vars = set()
        for s_def in script_settings_def:
            if s_def['type'] == "title":
                continue
                
            var_name = s_def['var_name']
            if var_name in skip_vars:
                continue
                
            # Look up the actual value for the current variable from the parsed settings list
            setting = next((s for s in settings if s['name'] == var_name), None)
            actual_val = setting['actual_val'] if setting else None
            
            if var_name == "EDGE_PREFILTERING":
                # Create the switch button
                switch_btn = ToggleSwitch()
                switch_btn.setChecked(bool(actual_val))
                
                # The row's label comes first: a tip's title is its label's words.
                label = QLabel(s_def['display'])
                prefilter_tip = tool_tip_entry(
                    self.SCRIPT_TIPS.get(script_name, {}).get("EDGE_PREFILTERING"),
                    "EDGE_PREFILTERING", label, switch_btn, setting["default"] if setting else MISSING,
                )
                set_tip_tooltip(switch_btn, prefilter_tip)
                self.tip_db[switch_btn] = prefilter_tip
                switch_btn.installEventFilter(self)
                
                # Create the slider + spinbox
                strength_def = next((d for d in script_settings_def if d.get('var_name') == 'PREFILTER_STRENGTH'), None)
                strength_setting = next((s for s in settings if s['name'] == 'PREFILTER_STRENGTH'), None)
                
                if strength_def and strength_setting:
                    skip_vars.add("PREFILTER_STRENGTH")
                    strength_actual_val = strength_setting['actual_val']
                    
                    strength_widget = QWidget()
                    strength_lay = QHBoxLayout(strength_widget)
                    strength_lay.setContentsMargins(0, 0, 0, 0)
                    
                    sl = NoScrollSlider(Qt.Orientation.Horizontal)
                    sl.setMinimum(strength_def['min'])
                    sl.setMaximum(strength_def['max'])
                    
                    box = NoScrollSpinBox()
                    box.setRange(strength_def['min'], strength_def['max'])
                    box.setFixedWidth(60)
                    
                    try: 
                        val = int(strength_actual_val)
                        sl.setValue(val)
                        box.setValue(val)
                    except: 
                        pass
                    
                    sl.setTickPosition(QSlider.TickPosition.TicksBelow)
                    sl.setTickInterval(10)
                    
                    sl.valueChanged.connect(box.setValue)
                    box.valueChanged.connect(sl.setValue)
                    
                    strength_lay.addWidget(sl)
                    strength_lay.addWidget(box)
                    strength_widget.slider = sl
                    
                    strength_lbl = QLabel(translate("Tools", "Strength (%):"))
                    strength_tip = tool_tip_entry(
                        self.SCRIPT_TIPS.get(script_name, {}).get("PREFILTER_STRENGTH"),
                        "PREFILTER_STRENGTH", strength_lbl, strength_widget, strength_setting["default"],
                    )
                    set_tip_tooltip(strength_widget, strength_tip)
                    self.tip_db[strength_widget] = strength_tip
                    strength_widget.installEventFilter(self)
                    
                    set_tip_tooltip(sl, strength_tip)
                    self.tip_db[sl] = strength_tip
                    sl.installEventFilter(self)
                    
                    set_tip_tooltip(box, strength_tip)
                    self.tip_db[box] = strength_tip
                    box.installEventFilter(self)
                else:
                    strength_widget = None
                
                # Assemble in compound widget
                compound_widget = QWidget()
                
                if strength_widget:
                    # Tooltip for the label
                    set_tip_tooltip(strength_lbl, strength_tip)
                    self.tip_db[strength_lbl] = strength_tip
                    strength_lbl.installEventFilter(self)
                    
                    # Connect switch to enable/disable the strength widget
                    def update_strength_state(checked, sl_ref=sl, w_ref=strength_widget):
                        w_ref.setEnabled(checked)
                        if checked:
                            if sl_ref.value() == 0:
                                sl_ref.setValue(20)
                        else:
                            sl_ref.setValue(0)
                    
                    switch_btn.toggled.connect(update_strength_state)
                    update_strength_state(switch_btn.isChecked())
                    
                    # Connect slider changes to automatically toggle switch based on value
                    def on_strength_changed(val, btn_ref=switch_btn):
                        if val == 0:
                            btn_ref.setChecked(False)
                        else:
                            btn_ref.setChecked(True)
                    sl.valueChanged.connect(on_strength_changed)
                    
                    # Register strength in inputs
                    inputs["PREFILTER_STRENGTH"] = {'widget': strength_widget, 'type': 'slider'}
                
                # The row's label, made above
                set_tip_tooltip(label, prefilter_tip)
                self.tip_db[label] = prefilter_tip
                label.installEventFilter(self)
                
                label.setProperty("compactColumnLabel", True)
                compound_widget.setObjectName("edgePrefilteringRow")
                pairs = [(label, switch_btn)]
                if strength_widget is not None:
                    pairs.append((strength_lbl, strength_widget))
                ResponsiveFieldLayout(
                    compound_widget, pairs, (1,) * len(pairs),
                    spacing=max(0, layout.horizontalSpacing()),
                    trailing=True, wrap_labels=False,
                )
                layout.addRow(compound_widget)
                inputs["EDGE_PREFILTERING"] = {'widget': switch_btn, 'type': 'switch'}
                continue

            if var_name == "ENABLE_LENGTH_FILTER":
                # Create the switch button for length filter
                filter_btn = ToggleSwitch()
                filter_btn.setChecked(bool(actual_val))
                
                label = QLabel(s_def['display'])
                filter_tip = tool_tip_entry(
                    self.SCRIPT_TIPS.get(script_name, {}).get("ENABLE_LENGTH_FILTER"),
                    "ENABLE_LENGTH_FILTER", label, filter_btn, setting["default"] if setting else MISSING,
                )
                set_tip_tooltip(filter_btn, filter_tip)
                self.tip_db[filter_btn] = filter_tip
                filter_btn.installEventFilter(self)
                
                # The row's label, made above
                set_tip_tooltip(label, filter_tip)
                self.tip_db[label] = filter_tip
                label.installEventFilter(self)
                
                layout.addRow(label, filter_btn)
                row_widgets["ENABLE_LENGTH_FILTER"] = (label, filter_btn)
                inputs["ENABLE_LENGTH_FILTER"] = {'widget': filter_btn, 'type': 'switch'}
                continue
                
            setting = next((s for s in settings if s['name'] == var_name), None)
            if not setting: continue
            
            actual_val = setting['actual_val']
            ui_element = None
            
            if s_def['type'] == "dropdown":
                ui_element = NoScrollComboBox()
                if s_def.get("minimum_characters"):
                    # A dropdown with long labels keeps room for this many characters at
                    # its narrowest, so its row is no wider than before the labels grew.
                    # Set before anything measures it: a combo box keeps the minimum
                    # width it first works out.
                    ui_element.setMinimumContentsLength(s_def["minimum_characters"])
                    ui_element.setSizeAdjustPolicy(
                        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
                    )
                    # _prepare_responsive_controls keeps it, whenever it first measures the combo.
                    ui_element.setProperty("minimumCharacters", s_def["minimum_characters"])
                if s_def.get("option_values") is not None:
                    option_values = s_def["option_values"]
                    if len(option_values) != len(s_def["options"]):
                        raise ValueError(
                            f"Dropdown {var_name} has mismatched options and values."
                        )
                    for display_value, stored_value in zip(
                        s_def["options"], option_values
                    ):
                        ui_element.addItem(display_value, stored_value)
                    ui_element.setProperty("persistItemData", True)
                    idx = ui_element.findData(str(actual_val))
                elif s_def.get("model_license_labels", False):
                    usage_terms = get_embedding_model_usage_terms()
                    display_names = get_embedding_model_display_names()
                    for model_name in s_def['options']:
                        label = format_model_selector_label(
                            model_name,
                            usage_terms.get(model_name),
                            display_names.get(model_name),
                        )
                        ui_element.addItem(display_text(label), model_name)
                        if isinstance(label, str):
                            # A model's name alone, which no language translates.
                            mark_name_item(ui_element, ui_element.count() - 1)
                    ui_element.setProperty("persistItemData", True)
                    idx = ui_element.findData(str(actual_val))
                    if idx < 0 and isinstance(actual_val, str) and actual_val.strip():
                        # Same rule as the device dropdown: a saved model that
                        # no plugin provides any more stays visible instead of
                        # silently becoming the first model in the list.
                        ui_element.addItem(
                            translate("Tools", "Unavailable saved model [{model}]").format(model=actual_val),
                            actual_val,
                        )
                        idx = ui_element.count() - 1
                else:
                    # Without option_values, each option is stored as itself.
                    add_combo_options(ui_element, s_def['options'])
                    idx = ui_element.findData(str(actual_val))
                # Options that are names, such as BLOSUM62, show as they are.
                names = s_def.get("name_options", ())
                for index in range(ui_element.count()):
                    if names is True or ui_element.itemText(index) in names:
                        mark_name_item(ui_element, index)
                if idx >= 0: ui_element.setCurrentIndex(idx)

            elif s_def['type'] == "device_dropdown":
                ui_element = NoScrollComboBox()
                for display, spec in Hardware_Utils.device_selection_options():
                    if spec == Hardware_Utils.AUTO_DEVICE:
                        ui_element.addItem(translate("Tools", "Auto Benchmark"), spec)
                    else:
                        ui_element.addItem(display, spec)
                        mark_name_item(ui_element, ui_element.count() - 1)
                normalized = Hardware_Utils.normalize_device_selection(actual_val)
                idx = ui_element.findData(normalized)
                if idx < 0 and normalized != "auto":
                    ui_element.addItem(
                        translate("Tools", "Unavailable saved device [{device}]").format(device=normalized),
                        normalized,
                    )
                    idx = ui_element.count() - 1
                ui_element.setCurrentIndex(max(0, idx))
                
            elif s_def['type'] == "dropdown_from_folder":
                ui_element = QWidget()
                h_lay = QHBoxLayout(ui_element)
                h_lay.setContentsMargins(0, 0, 0, 0)

                folder = s_def['folder']
                ext = s_def['extension']
                include_ext = s_def.get('include_ext', False)
                dir_key = s_def.get('dir_key')
                exclude_str = s_def.get('exclude_str', None) # <-- Fetch exclusion
                
                combo = DynamicComboBox(folder, ext, include_ext, exclude_str, optional=s_def.get('optional', False)) # <-- Pass it in
                
                # Override the populate method to fetch the live directory path right before opening
                original_populate = combo.populate
                
                # By passing them as default arguments (c=combo, dk=dir_key, op=original_populate), 
                # Python locks in their values instantly during the loop!
                def dynamic_populate(c=combo, dk=dir_key, op=original_populate):
                    if dk:
                        c.folder = _dropdown_folder(self, dk)
                    op()
                    
                combo.populate = dynamic_populate
                
                # Initial population
                combo.populate()
                clean_val = str(actual_val).replace('"','')
                if var_name in saved_values and isinstance(actual_val, str) and clean_val.strip():
                    # A saved file stays selected, even one its folder doesn't list.
                    combo.select_file(clean_val)
                else:
                    idx = combo.findText(clean_val)
                    if idx >= 0: combo.setCurrentIndex(idx)
                
                # Add the folder button
                btn = icon_button("folder-open", translate("Tools", "Open Folder"))
                btn.setFixedWidth(30)
                def open_folder(checked, dk=dir_key, df=folder):
                    import os
                    path = _dropdown_folder(self, dk) if dk else df
                    abs_path = os.path.abspath(path)
                    os.makedirs(abs_path, exist_ok=True)
                    Desktop_Open.open_path(abs_path)
                btn.clicked.connect(open_folder)
                
                h_lay.addWidget(combo)
                h_lay.addWidget(btn)
                
                ui_element.combo = combo # Save a reference so save_and_run can extract the text
                
            elif s_def['type'] == "file_browse":
                # A path field and Browse, as the Directories tab has, for a file picked anywhere on the computer.
                ui_element = QWidget()
                h_lay = QHBoxLayout(ui_element)
                h_lay.setContentsMargins(0, 0, 0, 0)
                line_edit = QLineEdit("" if actual_val is None else str(actual_val).strip("\"'"))
                # A row may name its dialog and button, and add a Folder button for a folder as the value.
                dialog_title = s_def.get("dialog_title")
                dialog_title = translate("Tools", dialog_title) if dialog_title else translate("Tools", "Select FASTA File")
                button_text = s_def.get("button_text")
                button_text = translate("Tools", button_text) if button_text else translate("Tools", "Browse...")
                browse_button = set_role(QPushButton(button_text), "compact")

                def browse_for_file(checked=False, edit=line_edit, file_filter=s_def.get("filter", ""), title=dialog_title):
                    start = edit.text().strip()
                    start = os.path.dirname(os.path.abspath(os.path.expanduser(start))) if start else ""
                    chosen, _selected_filter = QFileDialog.getOpenFileName(
                        self, title, start, translate("Tools", file_filter)
                    )
                    if chosen:
                        edit.setText(os.path.normpath(chosen))

                browse_button.clicked.connect(browse_for_file)
                h_lay.addWidget(line_edit)
                h_lay.addWidget(browse_button)
                folder_button = None
                if s_def.get("folder_button"):
                    folder_button = set_role(QPushButton(translate("Tools", s_def["folder_button"])), "compact")

                    def browse_for_folder(checked=False, edit=line_edit, title=dialog_title):
                        start = edit.text().strip()
                        start = os.path.abspath(os.path.expanduser(start)) if start else ""
                        if start and not os.path.isdir(start):
                            start = os.path.dirname(start)
                        chosen = QFileDialog.getExistingDirectory(self, title, start)
                        if chosen:
                            edit.setText(os.path.normpath(chosen))

                    folder_button.clicked.connect(browse_for_folder)
                    h_lay.addWidget(folder_button)
                ui_element.line_edit = line_edit
                ui_element.browse_button = browse_button
                ui_element.folder_button = folder_button

            elif s_def['type'] == "switch":
                ui_element = ToggleSwitch()
                ui_element.setChecked(bool(actual_val))
                
            elif s_def['type'] == "slider":
                ui_element = QWidget()
                h_lay = QHBoxLayout(ui_element)
                h_lay.setContentsMargins(0, 0, 0, 0)
                
                sl = NoScrollSlider(Qt.Orientation.Horizontal)
                sl.setMinimum(s_def['min'])
                sl.setMaximum(s_def['max'])
                
                # Replace QLabel with NoScrollSpinBox
                box = NoScrollSpinBox()
                box.setRange(s_def['min'], s_def['max'])
                box.setFixedWidth(60)
                
                try: 
                    val = int(actual_val)
                    sl.setValue(val)
                    box.setValue(val)
                except: 
                    pass
                
                sl.setTickPosition(QSlider.TickPosition.TicksBelow)
                sl.setTickInterval(1)
                
                # Two-way signal binding
                sl.valueChanged.connect(box.setValue)
                box.valueChanged.connect(sl.setValue)
                
                h_lay.addWidget(sl)
                h_lay.addWidget(box)
                ui_element.slider = sl
                
            elif s_def['type'] == "slider_float":
                ui_element = QWidget()
                h_lay = QHBoxLayout(ui_element)
                h_lay.setContentsMargins(0, 0, 0, 0)
                
                sl = NoScrollSlider(Qt.Orientation.Horizontal)
                vmin = s_def.get('min', 0)
                vmax = s_def.get('max', 100)
                scale = s_def.get('scale', 1000.0) 
                
                sl.setMinimum(vmin)
                sl.setMaximum(vmax)
                
                # Replace QLabel with NoScrollDoubleSpinBox
                box = NoScrollDoubleSpinBox()
                box.setRange(vmin / scale, vmax / scale)
                box.setDecimals(3) # Set to 3 to accommodate a scale of 1000.0 safely
                box.setSingleStep(1.0 / scale)
                box.setFixedWidth(70)
                
                try: 
                    sl_val = int(float(actual_val) * scale)
                    sl.setValue(sl_val)
                    box.setValue(float(actual_val))
                except: 
                    pass
                
                sl.setTickPosition(QSlider.TickPosition.TicksBelow)
                sl.setTickInterval(10)
                
                # Two-way signal binding with scaling math
                sl.valueChanged.connect(lambda v, b=box, sc=scale: b.setValue(v / sc))
                box.valueChanged.connect(lambda v, s=sl, sc=scale: s.setValue(int(v * sc)))
                
                h_lay.addWidget(sl)
                h_lay.addWidget(box)
                ui_element.slider = sl
                ui_element.scale = scale

            elif s_def['type'] == "host_cache":
                ui_element = HostCacheControl(actual_val)

            elif s_def['type'] == "negative_number":
                ui_element = NoScrollDoubleSpinBox()
                ui_element.setMinimum(-1000.0)
                ui_element.setMaximum(0.0)
                ui_element.setDecimals(1)
                ui_element.setSingleStep(0.5)
                try: ui_element.setValue(float(actual_val))
                except: pass
                
            elif s_def['type'] == "number":
                ui_element = NoScrollSpinBox()
                ui_element.setRange(0, 999999)
                try: ui_element.setValue(int(actual_val))
                except: pass

            elif s_def['type'] == "blast_directory":
                # A blank value stays blank, which means "search automatically": the field's
                # placeholder says what the search finds, and nothing is filled in for the user.
                clean_val_str = "" if actual_val is None else str(actual_val).replace('r"', '"').replace("r'", "'").strip("\"'")
                ui_element = BlastDirectoryControl(clean_val_str, _PROJECT_ROOT)

            else:
                # A default of None shows as an empty field, as the Browse and BLASTP Directory fields do.
                # The run treats an empty value as not given; the text "None" showed in the field, was saved
                # as text and was exported as text (the tool's loader reads it back as None).
                ui_element = QLineEdit("" if actual_val is None else str(actual_val))
                if s_def.get("minimum_characters"):
                    ui_element.setProperty("minimumCharacters", s_def["minimum_characters"])

            label = QLabel(s_def['display'])
            if s_def.get("accessible_name"):
                # A field whose label is an abbreviation is read out in full.
                ui_element.setAccessibleName(s_def["accessible_name"])
            # The panel reads the title, options, range and default from the field.
            tip = tool_tip_entry(
                self.SCRIPT_TIPS.get(script_name, {}).get(var_name),
                var_name, label, ui_element, setting['default'],
            )
                
            # The tooltip is the plain text, which is the widget's accessible description.
            set_tip_tooltip(ui_element, tip)
            self.tip_db[ui_element] = tip
            ui_element.installEventFilter(self)
            
            self.tip_db[label] = tip
            label.installEventFilter(self)
            
            if hasattr(ui_element, 'layout') and ui_element.layout() is not None:
                 for child in ui_element.children():
                     if child.isWidgetType():
                         self.tip_db[child] = tip
                         child.installEventFilter(self)

            if (
                script_name == "Embedding_MSA.py"
                and var_name in {"INPUT_EMBED", "INPUT_NETWORK"}
            ):
                responsive_policy = ui_element.sizePolicy()
                responsive_policy.setHorizontalPolicy(
                    QSizePolicy.Policy.Ignored
                )
                ui_element.setSizePolicy(responsive_policy)
                ui_element.setMinimumWidth(0)
            
            layout.addRow(label, ui_element)
            row_widgets[var_name] = (label, ui_element)
            inputs[var_name] = {'widget': ui_element, 'type': s_def['type']}

        self._merge_compact_rows(layout, script_name, row_widgets)
        self._merge_inline_field_rows(layout, script_name, row_widgets)
        for names in ALIGNED_LABEL_GROUPS.get(script_name, []):
            if all(name in row_widgets for name in names):
                for name in names:
                    row_widgets[name][0].setProperty(
                        "alignedLabelGroup", "+".join(names)
                    )
        self.script_data[script_path] = {'inputs': inputs, 'settings': settings}

        if script_name == "Parse_BLAST_Output.py":
            bind_custom_blast_column_controls(inputs, row_widgets)

        if script_name in TAB_ORDERS:
            follow_field_order_in_tab_order(inputs, TAB_ORDERS[script_name])

        if script_name in {
            "Align_Similarity_Matrix.py",
            "Embedding_SSEARCH.py",
            "Embedding_Cropping.py",
        }:
            device_input = inputs.get("DEVICE_SELECTION")
            precision_input = inputs.get("ACCELERATOR_PRECISION")
            if device_input and precision_input:
                device_combo = device_input["widget"]
                precision_combo = precision_input["widget"]

                def update_precision_options(index=None):
                    _sync_tf32_precision_option(
                        device_combo,
                        precision_combo,
                    )

                device_combo.currentIndexChanged.connect(
                    update_precision_options
                )
                update_precision_options()

        if script_name in {
            "Align_Similarity_Matrix.py", "Network_Injection.py"
        }:
            device_input = inputs.get("DEVICE_SELECTION")
            execution_input = inputs.get("EXECUTION_MODE")
            if device_input and execution_input:
                device_combo = device_input["widget"]
                execution_combo = execution_input["widget"]

                def update_execution_options(index=None):
                    _sync_alignment_tiled_option(
                        device_combo,
                        execution_combo,
                        allow_mps=script_name == "Align_Similarity_Matrix.py",
                    )
                    # The tooltip lists the options the dropdown holds: without Tiled (no accelerator
                    # here) it must not list it, as the tip panel, built from the dropdown, does not.
                    entry = self.tip_db.get(execution_combo)
                    if isinstance(entry, FieldTip) and execution_combo.toolTip() in (
                        "", execution_combo.property("registeredTooltip")
                    ):
                        set_tip_tooltip(execution_combo, entry)

                device_combo.currentIndexChanged.connect(
                    update_execution_options
                )
                update_execution_options()

        if script_name == "Generate_Embeddings.py":
            model_input = inputs.get("MODEL_NAME")
            device_input = inputs.get("DEVICE_SELECTION")
            if model_input and device_input:
                model_combo = model_input['widget']
                device_combo = device_input['widget']
                execution_modes = get_embedding_model_execution_modes()

                def selected_model_name():
                    return (
                        model_combo.currentData()
                        if model_combo.property("persistItemData")
                        else model_combo.currentText()
                    )

                def update_embedding_device(model_name):
                    is_remote = execution_modes.get(model_name) == "remote_api"
                    if is_remote:
                        if device_combo.currentData() != "__remote_api__":
                            device_combo.setProperty(
                                "localDeviceSelection", device_combo.currentData()
                            )
                        remote_index = device_combo.findData("__remote_api__")
                        if remote_index < 0:
                            device_combo.addItem(
                                translate("Tools", "Remote API — local device not applicable"),
                                "__remote_api__",
                            )
                            remote_index = device_combo.count() - 1
                        device_combo.setCurrentIndex(remote_index)
                        device_combo.setEnabled(False)
                        device_combo.setToolTip(
                            translate("Tools", "Remote API — local device not applicable")
                        )
                    else:
                        local_selection = device_combo.property(
                            "localDeviceSelection"
                        )
                        if device_combo.currentData() == "__remote_api__":
                            restore_index = device_combo.findData(
                                local_selection or "auto"
                            )
                            device_combo.setCurrentIndex(max(0, restore_index))
                        device_combo.setEnabled(True)
                        set_tip_tooltip(device_combo, self.tip_db[device_combo])

                model_combo.currentIndexChanged.connect(
                    lambda index: update_embedding_device(selected_model_name())
                )
                update_embedding_device(selected_model_name())

        if script_name == "Embedding_MSA.py":
            use_filter_input = inputs.get("USE_SEQUENCE_FILTER")
            fasta_input = inputs.get("INPUT_FASTA")

            if use_filter_input and fasta_input:
                filter_switch = use_filter_input['widget']
                fasta_widget = fasta_input['widget']
                fasta_combo = getattr(fasta_widget, 'combo', None)

                def update_seq_filter_toggle(checked):
                    fasta_widget.setEnabled(checked)
                    if fasta_combo is not None:
                        fasta_combo.blockSignals(True)
                        if not checked:
                            fasta_combo.setCurrentIndex(-1)
                        else:
                            if fasta_combo.currentIndex() == -1 and fasta_combo.count() > 0:
                                fasta_combo.setCurrentIndex(0)
                        fasta_combo.blockSignals(False)

                filter_switch.toggled.connect(update_seq_filter_toggle)
                update_seq_filter_toggle(filter_switch.isChecked())

            net_input = inputs.get("INPUT_NETWORK")
            score_input = inputs.get("ALIGNMENT_SCORE")
            norm_input = inputs.get("NORMALIZATION_MODE")
            bootstrap_input = inputs.get("BOOTSTRAP_TREE")
            num_trees_input = inputs.get("NUM_TREES")
            calibrated_input = inputs.get("CALIBRATED_IMPUTATION")
            noise_scale_input = inputs.get("NOISE_SCALE")
            tree_method_input = inputs.get("TREE_METHOD")
            show_plot_input = inputs.get("SHOW_REGRESSION_PLOT")

            if net_input:
                net_combo = net_input['widget'].combo

                def selected_network_path():
                    # A kept saved file holds its name as data (DynamicComboBox.select_file).
                    filename = (net_combo.currentData() or net_combo.currentText()).strip()
                    if not filename:
                        return None
                    return os.path.join(_dropdown_folder(self, "NETWORK_DIR"), filename)

                def cached_network_completeness():
                    network_path = selected_network_path()
                    if network_path is None:
                        return None
                    try:
                        cache_key = file_cache_key(network_path)
                    except OSError:
                        return inspect_network_completeness(network_path)
                    if cache_key not in self.network_completeness_cache:
                        self.network_completeness_cache[cache_key] = (
                            inspect_network_completeness(network_path)
                        )
                    return self.network_completeness_cache[cache_key]
            
            if net_input and score_input and norm_input and show_plot_input:
                score_combo = score_input['widget']
                norm_combo = norm_input['widget']
                show_plot_switch = show_plot_input['widget']
                show_plot_label = row_widgets.get(
                    "SHOW_REGRESSION_PLOT", (None, None)
                )[0]
                # What each says of the network is added to its tip as a note.
                score_base_tip = self.tip_db[score_combo]
                norm_base_tip = self.tip_db[norm_combo]
                show_plot_base_tip = self.tip_db[show_plot_switch]

                def update_show_plot_control(enabled, note):
                    if not enabled:
                        show_plot_switch.setChecked(False)
                    show_plot_switch.setEnabled(enabled)
                    self._set_state_tip([show_plot_switch], show_plot_base_tip, note, "info" if enabled else "warning")
                    if show_plot_label is not None:
                        show_plot_label.setEnabled(enabled)
                        self._set_state_tip([show_plot_label], show_plot_base_tip, note, "info" if enabled else "warning")
                
                def sync_local_norm_mode():
                    if not score_combo.isEnabled():
                        norm_combo.blockSignals(True)
                        norm_combo.clear()
                        norm_combo.setCurrentIndex(-1)
                        norm_combo.blockSignals(False)
                        return
                    
                    current_norm = combo_value(norm_combo)
                    norm_combo.blockSignals(True)
                    norm_combo.clear()
                    
                    is_local = combo_value(score_combo) == "local"
                    if is_local:
                        add_combo_options(norm_combo, ["shorter_sequence", "longer_sequence", "average_sequence"], normalization_labels(["shorter_sequence", "longer_sequence", "average_sequence"]))
                        if current_norm == "alignment_length":
                            current_norm = "longer_sequence"
                    else:
                        add_combo_options(norm_combo, ["alignment_length", "shorter_sequence", "longer_sequence", "average_sequence"], normalization_labels(["alignment_length", "shorter_sequence", "longer_sequence", "average_sequence"]))
                        
                    select_combo_value(norm_combo, current_norm)
                    norm_combo.blockSignals(False)
                
                def update_msa_toggles(_text):
                    network_path = selected_network_path()
                    try:
                        if network_path is None:
                            raise ValueError(translate("Tools", "No network is selected."))
                        network_metadata = validate_network_schema(network_path)
                    except (OSError, ValueError) as error:
                        error_tip = translate("Tools", "Unable to determine network type: {error}").format(error=error)
                        score_combo.setEnabled(False)
                        norm_combo.setEnabled(False)
                        self._set_state_tip([score_combo], score_base_tip, error_tip, "warning")
                        self._set_state_tip([norm_combo], norm_base_tip, error_tip, "warning")
                        update_show_plot_control(False, error_tip)
                        score_combo.blockSignals(True)
                        norm_combo.blockSignals(True)
                        score_combo.setCurrentIndex(-1)
                        norm_combo.setCurrentIndex(-1)
                        score_combo.blockSignals(False)
                        norm_combo.blockSignals(False)
                        return

                    is_blast = network_metadata.network_type == "blast"
                    self._set_state_tip([score_combo], score_base_tip)
                    self._set_state_tip([norm_combo], norm_base_tip)

                    network_info = cached_network_completeness()
                    plot_enabled, plot_note = isotonic_regression_switch_note(network_info, is_blast)
                    update_show_plot_control(plot_enabled, plot_note)
                    
                    score_combo.setEnabled(not is_blast)
                    norm_combo.setEnabled(not is_blast)
                    
                    score_combo.blockSignals(True)
                    norm_combo.blockSignals(True)
                    if is_blast:
                        score_combo.setCurrentIndex(-1)
                        norm_combo.setCurrentIndex(-1)
                    else:
                        if score_combo.currentIndex() == -1: select_combo_value(score_combo, "global")
                    score_combo.blockSignals(False)
                    norm_combo.blockSignals(False)
                    
                    sync_local_norm_mode()
                    if not is_blast and norm_combo.currentIndex() == -1:
                        select_combo_value(norm_combo, "alignment_length")
                    
                score_combo.currentTextChanged.connect(lambda text: sync_local_norm_mode())
                net_combo.currentTextChanged.connect(update_msa_toggles)
                update_msa_toggles(net_combo.currentText()) # Trigger once on load
                
            if bootstrap_input and num_trees_input and noise_scale_input:
                bootstrap_switch = bootstrap_input['widget']
                num_trees_widget = num_trees_input['widget']
                noise_scale_widget = noise_scale_input['widget']
                
                def update_bootstrap_toggles(checked):
                    num_trees_widget.setEnabled(checked)
                    noise_scale_widget.setEnabled(checked)
                    
                bootstrap_switch.toggled.connect(update_bootstrap_toggles)
                update_bootstrap_toggles(bootstrap_switch.isChecked())
                
            if tree_method_input and bootstrap_input:
                tree_method_combo = tree_method_input['widget']
                bootstrap_switch = bootstrap_input['widget']
                # Neighbor-joining turns perturbed trees off; UPGMA gets back
                # the state the switch had. Save & Run still collects OFF.
                bootstrap_switch.setProperty(KEPT_SWITCH_CHOICE, bootstrap_switch.isChecked())

                def is_neighbor_joining():
                    return combo_value(tree_method_combo) == NEIGHBOR_JOINING_TREE_METHOD

                def update_tree_method_toggles(*_):
                    if is_neighbor_joining():
                        bootstrap_switch.setChecked(False)
                        bootstrap_switch.setEnabled(False)
                    else:
                        # Enabled first: the toggle's listeners read both states.
                        bootstrap_switch.setEnabled(True)
                        bootstrap_switch.setChecked(bool(bootstrap_switch.property(KEPT_SWITCH_CHOICE)))

                def remember_bootstrap_choice(checked):
                    if not is_neighbor_joining():
                        bootstrap_switch.setProperty(KEPT_SWITCH_CHOICE, checked)

                bootstrap_switch.toggled.connect(remember_bootstrap_choice)
                tree_method_combo.currentIndexChanged.connect(update_tree_method_toggles)
                update_tree_method_toggles() # Trigger once on load

            if net_input and calibrated_input:
                calibrated_switch = calibrated_input['widget']
                calibrated_label = row_widgets.get("CALIBRATED_IMPUTATION", (None, None))[0]
                calibrated_base_tip = self.tip_db[calibrated_switch]
                calibrated_state = {"tip": ""}
                network_embeddings_update = []  # the Network Embeddings field's refresh, once it is built below

                def update_calibrated_toggle(*_):
                    # The switch keeps its state when it is greyed out; the tip says why.
                    network_path = selected_network_path()
                    network_info, is_blast = None, False
                    if network_path is not None:
                        network_info = cached_network_completeness()
                        try:
                            is_blast = validate_network_schema(network_path).network_type == "blast"
                        except (OSError, ValueError):
                            pass
                    enabled, tip = calibrated_imputation_switch_state(network_info, is_blast)
                    calibrated_switch.setEnabled(enabled)
                    self._set_state_tip([calibrated_switch], calibrated_base_tip, tip, "info" if enabled else "warning")
                    if calibrated_label is not None:
                        calibrated_label.setEnabled(enabled)
                        self._set_state_tip([calibrated_label], calibrated_base_tip, tip, "info" if enabled else "warning")
                    calibrated_state["tip"] = tip
                    for refresh in network_embeddings_update:
                        refresh()

                net_combo.currentTextChanged.connect(update_calibrated_toggle)
                update_calibrated_toggle()

                # The Network Embeddings field: usable while the switch is enabled and on; its tip warns, never blocks,
                # about the models (the file's, or with the field empty the Embedding Set's, against the network's).
                embed_input = inputs.get("INPUT_NETWORK_EMBED")
                own_input = inputs.get("INPUT_EMBED")
                if embed_input:
                    embed_widget = embed_input['widget']
                    embed_combo = embed_widget.combo
                    own_combo = own_input['widget'].combo if own_input else None
                    embed_label = row_widgets.get("INPUT_NETWORK_EMBED", (None, None))[0]
                    embed_base_tip = self.tip_db[embed_widget]

                    def embeddings_path(combo):
                        name = combo.chosen().strip()
                        return os.path.join(_dropdown_folder(self, "EMBED_DIR"), name) if name else None

                    def cached_embedding_model(path):
                        """The model a file records, "" for none, None when it cannot be read; cached per file."""
                        try:
                            key = file_cache_key(path)
                        except OSError:
                            info = inspect_embedding_model(path)
                        else:
                            if key not in self.embedding_model_cache:
                                self.embedding_model_cache[key] = inspect_embedding_model(path)
                            info = self.embedding_model_cache[key]
                        return info.model_name if info.status == "ok" else None

                    def update_network_embeddings(*_):
                        enabled, note = network_embeddings_state(
                            calibrated_switch.isEnabled(), calibrated_switch.isChecked(), calibrated_state["tip"]
                        )
                        kind = "warning"
                        if enabled:
                            network_info = cached_network_completeness()
                            network_model = (network_info.model_name if network_info is not None else "") or ""
                            given_path = embeddings_path(embed_combo)
                            own_path = embeddings_path(own_combo) if own_combo is not None else None
                            note = network_embeddings_warning(
                                network_model,
                                os.path.basename(given_path) if given_path else "",
                                cached_embedding_model(given_path) if given_path else "",
                                os.path.basename(own_path) if own_path else "",
                                cached_embedding_model(own_path) if own_path else "",
                            )
                        embed_widget.setEnabled(enabled)
                        targets = [embed_widget] + ([embed_label] if embed_label is not None else [])
                        if embed_label is not None:
                            embed_label.setEnabled(enabled)
                        self._set_state_tip(targets, embed_base_tip, note, kind)

                    network_embeddings_update.append(update_network_embeddings)
                    for signal_source in (calibrated_switch, ):
                        signal_source.toggled.connect(update_network_embeddings)
                    for combo in (embed_combo, own_combo):
                        if combo is not None:
                            combo.currentTextChanged.connect(update_network_embeddings)
                    update_network_embeddings()

        if script_name == "Sparse_MSA_Converter.py":
            conv_all_input = inputs.get("CONVERT_ALL")
            fasta_input = inputs.get("INPUT_FASTA")
            
            if conv_all_input and fasta_input:
                conv_all_switch = conv_all_input['widget'] 
                fasta_combo = fasta_input['widget'].combo # Extract the underlying combobox
                
                def update_convert_all(checked):
                    # Grey out the dropdown if Convert All is ON
                    fasta_combo.setEnabled(not checked)
                    
                    if checked:
                        # Clear the selection to indicate it's empty/inactive
                        fasta_combo.setCurrentIndex(-1)
                        
                conv_all_switch.toggled.connect(update_convert_all)
                update_convert_all(conv_all_switch.isChecked()) # Trigger once on load
        
        if script_name == "Sanitize_Sequences.py":
            filter_input = inputs.get("ENABLE_LENGTH_FILTER")
            min_input = inputs.get("MIN_SEQ_LENGTH")
            max_input = inputs.get("MAX_SEQ_LENGTH")
            
            if filter_input and min_input and max_input:
                filter_switch = filter_input['widget'] 
                min_spinbox = min_input['widget'] 
                max_spinbox = max_input['widget']
                
                min_label = row_widgets.get("MIN_SEQ_LENGTH", (None, None))[0]
                max_label = row_widgets.get("MAX_SEQ_LENGTH", (None, None))[0]
                
                def update_length_filters(checked):
                    min_spinbox.setEnabled(checked)
                    max_spinbox.setEnabled(checked)
                    if min_label: min_label.setEnabled(checked)
                    if max_label: max_label.setEnabled(checked)
                        
                filter_switch.toggled.connect(update_length_filters)
                update_length_filters(filter_switch.isChecked()) # Trigger once on load

        if script_name == "Embedding_PWA.py":
            embedding_set_input = inputs.get("INPUT_EMBED")
            ref_toggle_input = inputs.get("MANUAL_REF_SEQ")
            ref_sequence_input = inputs.get("REF_SEQUENCE")
            tar_toggle_input = inputs.get("MANUAL_TAR_SEQ")
            tar_sequence_input = inputs.get("TAR_SEQUENCE")
            model_input = inputs.get("EMBEDDING_MODEL")

            if all((
                embedding_set_input,
                ref_toggle_input,
                ref_sequence_input,
                tar_toggle_input,
                tar_sequence_input,
                model_input,
            )):
                embedding_set_widget = embedding_set_input['widget']
                embedding_set_combo = embedding_set_widget.combo
                ref_toggle = ref_toggle_input['widget']
                ref_sequence = ref_sequence_input['widget']
                tar_toggle = tar_toggle_input['widget']
                tar_sequence = tar_sequence_input['widget']
                model_combo = model_input['widget']
                embedding_set_label = row_widgets.get(
                    "INPUT_EMBED", (None, None)
                )[0]
                ref_sequence_label = row_widgets.get(
                    "REF_SEQUENCE", (None, None)
                )[0]
                tar_sequence_label = row_widgets.get(
                    "TAR_SEQUENCE", (None, None)
                )[0]
                model_label = row_widgets.get(
                    "EMBEDDING_MODEL", (None, None)
                )[0]
                # A gated field looks disabled through the theme's :disabled rules.
                previous_embedding_set = embedding_set_combo.currentText()

                def sync_manual_pairwise_controls():
                    nonlocal previous_embedding_set
                    ref_enabled = ref_toggle.isChecked()
                    tar_enabled = tar_toggle.isChecked()
                    both_manual = ref_enabled and tar_enabled
                    if both_manual:
                        current_embedding_set = embedding_set_combo.currentText()
                        if current_embedding_set:
                            previous_embedding_set = current_embedding_set
                        embedding_set_combo.setCurrentIndex(-1)
                    elif embedding_set_combo.currentIndex() < 0:
                        restore_index = embedding_set_combo.findText(
                            previous_embedding_set
                        )
                        if restore_index >= 0:
                            embedding_set_combo.setCurrentIndex(restore_index)

                    embedding_set_widget.setEnabled(not both_manual)
                    if embedding_set_label is not None:
                        embedding_set_label.setEnabled(not both_manual)
                    model_enabled = (
                        both_manual
                        and model_combo.count() > 0
                    )
                    for widget, label, enabled in (
                        (ref_sequence, ref_sequence_label, ref_enabled),
                        (tar_sequence, tar_sequence_label, tar_enabled),
                        (model_combo, model_label, model_enabled),
                    ):
                        widget.setEnabled(enabled)
                        if label is not None:
                            label.setEnabled(enabled)

                ref_toggle.toggled.connect(
                    lambda checked: sync_manual_pairwise_controls()
                )
                tar_toggle.toggled.connect(
                    lambda checked: sync_manual_pairwise_controls()
                )
                sync_manual_pairwise_controls()

        if script_name == "Predict_Structures.py":
            batch_input = inputs.get("BATCH_INPUT")
            typed_names = ("SEQUENCE", "SEQUENCE_NAME")
            if batch_input and "INPUT_FASTA" in inputs and all(name in inputs for name in typed_names):
                batch_switch = batch_input['widget']

                def sync_batch_input_controls(batch):
                    # Greyed out, never cleared: a field keeps its content for when its input is chosen again.
                    for name, enabled in (("INPUT_FASTA", batch), ("SEQUENCE", not batch), ("SEQUENCE_NAME", not batch)):
                        inputs[name]['widget'].setEnabled(enabled)
                        label = row_widgets.get(name, (None, None))[0]
                        if label is not None:
                            label.setEnabled(enabled)

                batch_switch.toggled.connect(sync_batch_input_controls)
                sync_batch_input_controls(batch_switch.isChecked())

        if script_name == "Embedding_Cropping.py":
            mode_input = inputs.get("CROP_MODE")
            if mode_input:
                mode_combo = mode_input["widget"]
                template_fields = (
                    "DOMAIN_REFERENCE_SEQ",
                    "OUTPUT_NAME",
                    "MIN_REF_COVERAGE",
                    "LOCAL_GAP_P",
                    "GENERATE_REPORT",
                    "WORKERS",
                    "DEVICE_SELECTION",
                    "ACCELERATOR_PRECISION",
                )

                def sync_crop_mode_controls(index=None):
                    is_template = combo_value(mode_combo) == "domain_template"
                    fasta_entry = inputs.get("CROPPED_FASTA")
                    if fasta_entry:
                        fasta_entry["widget"].setEnabled(not is_template)
                        fasta_label = row_widgets.get("CROPPED_FASTA", (None, None))[0]
                        if fasta_label is not None:
                            fasta_label.setEnabled(not is_template)
                    for name in template_fields:
                        entry = inputs.get(name)
                        if entry:
                            entry["widget"].setEnabled(is_template)
                            label = row_widgets.get(name, (None, None))[0]
                            if label is not None:
                                label.setEnabled(is_template)

                mode_combo.currentIndexChanged.connect(sync_crop_mode_controls)
                sync_crop_mode_controls()

        if script_name == "Embedding_SSEARCH.py":
            score_input = inputs.get("ALIGNMENT_MODE")
            norm_input = inputs.get("NORM_MODE")
            query_toggle_input = inputs.get("MANUAL_QUERY_SEQ")
            query_sequence_input = inputs.get("QUERY_SEQUENCE")

            if query_toggle_input and query_sequence_input:
                query_toggle = query_toggle_input['widget']
                query_sequence = query_sequence_input['widget']
                query_sequence_label = row_widgets.get(
                    "QUERY_SEQUENCE", (None, None)
                )[0]

                def sync_manual_query_control(checked):
                    query_sequence.setEnabled(checked)
                    if query_sequence_label is not None:
                        query_sequence_label.setEnabled(checked)

                query_toggle.toggled.connect(sync_manual_query_control)
                sync_manual_query_control(query_toggle.isChecked())
            
            if score_input and norm_input:
                score_combo = score_input['widget']
                norm_combo = norm_input['widget']
                
                def sync_local_norm_mode_ssearch():
                    current_norm = combo_value(norm_combo)
                    norm_combo.blockSignals(True)
                    norm_combo.clear()
                    
                    is_local = combo_value(score_combo) == "local"
                    if is_local:
                        add_combo_options(norm_combo, ["shorter_sequence", "longer_sequence", "average_sequence"], normalization_labels(["shorter_sequence", "longer_sequence", "average_sequence"]))
                        if current_norm == "alignment_length":
                            current_norm = "longer_sequence"
                    else:
                        add_combo_options(norm_combo, ["alignment_length", "shorter_sequence", "longer_sequence", "average_sequence"], normalization_labels(["alignment_length", "shorter_sequence", "longer_sequence", "average_sequence"]))
                        
                    select_combo_value(norm_combo, current_norm)
                    norm_combo.blockSignals(False)
                    
                score_combo.currentTextChanged.connect(lambda text: sync_local_norm_mode_ssearch())
                sync_local_norm_mode_ssearch() # Trigger once on load

    @staticmethod
    def _merge_responsive_rows(layout, script_name, row_widgets, groups, inline=False):
        merged_layouts = {}
        for variable_group in groups.get(script_name, []):
            if any(name not in row_widgets for name in variable_group):
                continue
            pairs = [row_widgets[name] for name in variable_group]
            positions = [layout.getWidgetPosition(label)[0] for label, _ in pairs]
            if any(row < 0 for row in positions):
                continue
            for row in sorted(positions, reverse=True):
                layout.takeRow(row)

            batch_pair = (
                variable_group[0] == "BATCH_SIZE"
                and variable_group[1] in {"WORKERS", "NUM_THREADS"}
            )
            ratios = ((1, 3) if batch_pair else INLINE_FIELD_RATIOS.get(
                variable_group, tuple(1 for _ in pairs)
            ))
            trailing = inline and (
                variable_group in INLINE_TRAILING_CONTROL_GROUPS
                or isinstance(pairs[0][1], QPushButton)
            )
            group = QWidget()
            group.setObjectName("compactRow_" + "_".join(variable_group))
            group.setProperty(
                "compactColumnRatio",
                "inline" if trailing else ":".join(map(str, ratios)),
            )
            pairs[0][0].setProperty("compactColumnLabel", True)
            for name, (label, _) in zip(variable_group, pairs):
                if name in MATCHED_TRAILING_LABEL_VARS:
                    label.setProperty("matchedTrailingLabel", True)
            ResponsiveFieldLayout(
                group, pairs, ratios, field_ratios=inline or batch_pair,
                trailing=trailing, spacing=max(0, layout.horizontalSpacing()),
                grid=variable_group in INLINE_FIELD_GRID_GROUPS,
            )
            layout.insertRow(min(positions), group)
            merged_layouts[variable_group] = group.layout()
        if inline:
            for reference, following in ALIGNED_COLUMN_GROUPS.get(script_name, []):
                if reference in merged_layouts and following in merged_layouts:
                    merged_layouts[following].align_to = merged_layouts[reference]
        for peer_groups in STACK_TOGETHER_GROUPS.get(script_name, []):
            peers = [merged_layouts[g] for g in peer_groups if g in merged_layouts]
            for row_layout in peers:
                row_layout.stack_peers = peers

    @staticmethod
    def _merge_compact_rows(layout, script_name, row_widgets):
        ToolsGUI._merge_responsive_rows(
            layout, script_name, row_widgets, COMPACT_ROW_GROUPS
        )

    @staticmethod
    def _merge_inline_field_rows(layout, script_name, row_widgets):
        ToolsGUI._merge_responsive_rows(
            layout, script_name, row_widgets, INLINE_FIELD_GROUPS, inline=True
        )

    def _create_tool_header(self, script_name, script_path):
        header = QWidget()
        header.setObjectName("toolHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(0)

        if script_name in TOOL_TITLES:
            tool_title = translate("Tools", TOOL_TITLES[script_name])
        else:
            tool_title = self.tool_titles.get(
                script_name,
                script_name.removesuffix(".py").replace("_", " "),
            )
        title_label = ToolTitleLabel(tool_title, TOOL_ICONS.get(script_name, "wrench"))

        # Running is the card's main action; Export a secondary one.
        btn_run = set_role(QPushButton(translate("Tools", "Save && Run")), "primary")
        btn_run.setObjectName("saveRunButton")
        btn_run.setToolTip(translate(
            "Tools",
            "Save the current tool settings to the shared settings file "
            "and run this tool.",
        ))
        btn_run.clicked.connect(
            lambda checked, sp=script_path, button=btn_run: self._run_from_button(button, sp)
        )

        btn_export = QPushButton(translate("Tools", "Export"))
        btn_export.setObjectName("exportSettingButton")
        btn_export.setAccessibleName(translate("Tools", "Export Settings"))
        btn_export.setToolTip(translate(
            "Tools",
            "Export this tool's current settings, with the directories, to a "
            "standalone JSON file in the Setting Export Directory, and show the "
            "command that runs the tool from it. The shared settings file is not "
            "changed, and the tool does not run.",
        ))
        btn_export.clicked.connect(
            lambda checked, sp=script_path: self.export_settings(sp)
        )

        # Each button is as wide as its own text; both share one height.
        button_height = btn_run.sizeHint().height()
        for button in (btn_run, btn_export):
            fit_buttons_to_text(button)
            button.setFixedHeight(button_height)

        button_row = QWidget()
        button_row.setObjectName("toolActionButtons")
        button_layout = QHBoxLayout(button_row)
        button_layout.setContentsMargins(0, 0, 0, 0)
        button_layout.setSpacing(10)
        button_layout.addWidget(btn_run)
        button_layout.addWidget(btn_export)
        button_layout.addStretch()
        button_row.setProperty("originalSingleButtonHeight", button_height)

        header_layout.addWidget(
            button_row,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        header_layout.addWidget(title_label, 1)
        return header

    @staticmethod
    def _align_form_label_columns(form_layouts, minimum_width=0):
        label_widgets = []
        matched_trailing_labels = []
        shared_width = minimum_width

        for form_layout in form_layouts:
            for row in range(form_layout.rowCount()):
                label_item = form_layout.itemAt(
                    row,
                    QFormLayout.ItemRole.LabelRole,
                )
                if label_item is None or label_item.widget() is None:
                    continue
                label_widget = label_item.widget()
                label_widgets.append(label_widget)
                shared_width = max(shared_width, label_widget.sizeHint().width())

            form_widget = form_layout.parentWidget()
            compact_labels = [
                label
                for label in form_widget.findChildren(QLabel)
                if label.property("compactColumnLabel")
            ]
            label_widgets.extend(compact_labels)
            for label_widget in compact_labels:
                shared_width = max(
                    shared_width,
                    label_widget.sizeHint().width(),
                )
            matched_trailing_labels.extend(
                label
                for label in form_widget.findChildren(QLabel)
                if label.property("matchedTrailingLabel")
            )
        for label_widget in label_widgets:
            label_widget.setFixedWidth(shared_width)

        aligned_labels = {}
        for form_layout in form_layouts:
            for label in form_layout.parentWidget().findChildren(QLabel):
                group = label.property("alignedLabelGroup")
                if group:
                    aligned_labels.setdefault(
                        (form_layout.parentWidget(), group), []
                    ).append(label)
        for labels in aligned_labels.values():
            aligned_width = max(label.sizeHint().width() for label in labels)
            for label in labels:
                label.setFixedWidth(aligned_width)

        if matched_trailing_labels:
            matched_width = max(
                label.sizeHint().width() for label in matched_trailing_labels
            )
            for label_widget in matched_trailing_labels:
                label_widget.setFixedWidth(matched_width)

        return shared_width

    @staticmethod
    def _tool_card_action_rows(form_layouts):
        """Yield each card header's row of action buttons."""
        for form_layout in form_layouts:
            for row in range(form_layout.rowCount()):
                spanning_item = form_layout.itemAt(
                    row,
                    QFormLayout.ItemRole.SpanningRole,
                )
                if (
                    spanning_item is not None
                    and spanning_item.widget() is not None
                    and spanning_item.widget().objectName() == "toolHeader"
                ):
                    action_row = spanning_item.widget().layout().itemAt(0).widget()
                    if action_row is not None:
                        yield action_row
                    break

    @staticmethod
    def _align_tool_card_headers(form_layouts, left_width):
        """Start each card's title where its fields start.

        Every card has a left section, holding the header's action buttons and
        the field labels, and a right section, holding the title and the
        fields. The right section starts the forms' horizontal spacing after
        the left section, so the action row spans both.
        """
        if not form_layouts:
            return 0

        horizontal_spacing = max(
            max(0, form_layout.horizontalSpacing())
            for form_layout in form_layouts
        )
        title_start_x = left_width + horizontal_spacing
        for form_layout in form_layouts:
            form_layout.setHorizontalSpacing(horizontal_spacing)
        for action_row in ToolsGUI._tool_card_action_rows(form_layouts):
            header = action_row.parentWidget()
            header.layout().setSpacing(0)
            button_height = int(action_row.property("originalSingleButtonHeight") or 0)
            action_row.setFixedSize(title_start_x, button_height)
            header.setProperty("sharedTitleStartX", title_start_x)

        return title_start_x

    @staticmethod
    def _align_tool_cards(form_layouts):
        """Size every card's left section by its widest element across all tabs.

        That element is a field label or a header's row of action buttons,
        which keep the widths of their texts. Returns the left section's width
        and the x at which the right section starts.
        """
        action_width = max(
            (row.sizeHint().width()
             for row in ToolsGUI._tool_card_action_rows(form_layouts)),
            default=0,
        )
        left_width = ToolsGUI._align_form_label_columns(
            form_layouts, minimum_width=action_width
        )
        return left_width, ToolsGUI._align_tool_card_headers(form_layouts, left_width)

    def _align_all_tool_cards(self):
        self._align_tool_cards(self._tool_form_layouts)

    def _harmonize_tab_page_widths(self):
        scroll_pages = [
            self.tabs.widget(index)
            for index in range(self.tabs.count())
            if isinstance(self.tabs.widget(index), QScrollArea)
        ]
        content_pages = [
            scroll_page.widget()
            for scroll_page in scroll_pages
            if scroll_page.widget() is not None
        ]
        if not content_pages:
            return 0

        # A wide card must not impose its preferred width on other tabs.
        for scroll_page in scroll_pages:
            scroll_page.setMinimumWidth(self.COMMON_TAB_VIEWPORT_MINIMUM_WIDTH)
            scroll_page.setProperty(
                "commonViewportMinimumWidth", self.COMMON_TAB_VIEWPORT_MINIMUM_WIDTH
            )
        for content_page in content_pages:
            content_page.setMinimumWidth(0)
        self.tabs.setProperty(
            "commonViewportMinimumWidth", self.COMMON_TAB_VIEWPORT_MINIMUM_WIDTH
        )

    def _apply_initial_window_geometry(self):
        """Open wide enough that no tab card shows a horizontal scroll bar on launch."""
        self.ensurePolished()
        max_inner_min = 0
        for index in range(self.tabs.count()):
            scroll_page = self.tabs.widget(index)
            if isinstance(scroll_page, QScrollArea) and scroll_page.widget() is not None:
                scroll_page.widget().ensurePolished()
                max_inner_min = max(max_inner_min, scroll_page.widget().minimumSizeHint().width())

        scrollbar_extent = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        # Room for the scroll area frame, vertical scroll bar, and tab pane frame.
        left_target = max(self.COMMON_TAB_VIEWPORT_MINIMUM_WIDTH, max_inner_min + scrollbar_extent + 24)
        right_target = max(360, self.right_widget.minimumSizeHint().width())
        margins = self.main_layout.contentsMargins()
        chrome = margins.left() + margins.right() + self.splitter.handleWidth()
        desired_width = left_target + right_target + chrome
        desired_height = 680

        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        is_offscreen = app is not None and app.platformName().lower() == "offscreen"
        if screen is not None and not is_offscreen:
            avail = screen.availableGeometry()
            if avail.width() > 0:
                desired_width = min(desired_width, max(850, avail.width() - 40))
            if avail.height() > 0:
                desired_height = min(desired_height, max(600, avail.height() - 60))

        self.resize(desired_width, desired_height)
        right_width = max(right_target, desired_width - left_target - chrome)
        self.splitter.setSizes([left_target, right_width])

    def _prepare_responsive_controls(self):
        for combo in self.findChildren(QComboBox):
            if isinstance(combo, LanguageSelector):
                continue  # It fits its entries, beside the row's stretch.
            combo.setMinimumContentsLength(combo.property("minimumCharacters") or 12)
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for editor in self.findChildren(QLineEdit):
            if isinstance(editor.parentWidget(), (QSpinBox, QDoubleSpinBox, QComboBox)):
                continue
            chars = editor.property("minimumCharacters") or 12
            editor.setMinimumWidth(editor.fontMetrics().horizontalAdvance("M" * chars))
            editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for slider in self.findChildren(QSlider):
            slider.setMinimumWidth(slider.fontMetrics().horizontalAdvance("M" * 8))
        for form in self._tool_form_layouts:
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for title in self.findChildren(QLabel, "toolTitle"):
            title.setWordWrap(True)

    def create_combined_tab(
        self,
        tools_dir,
        tab_key,
        scripts_dict,
    ):
        scroll, tab, main_layout = tool_tab_page()

        combined_docstring = ""
        script_idx = 0
        
        for script_name, script_settings_def in scripts_dict.items():
            script_path = os.path.join(tools_dir, script_name)
            if not os.path.exists(script_path): continue
                
            with open(script_path, "r", encoding="utf-8") as f:
                source = f.read()
            
            try: tree = ast.parse(source)
            except SyntaxError: continue
                
            docstring = ast.get_docstring(tree) or ""
            if not combined_docstring: combined_docstring = docstring
                
            form_widget, layout = tool_section()
            layout.addRow(self._create_tool_header(script_name, script_path))
            
            self._populate_script_layout(
                layout,
                script_name,
                script_path,
                script_settings_def,
                source,
                tree,
            )
            add_tool_section(main_layout, form_widget)
            self._tool_form_layouts.append(layout)
            script_idx += 1

        if tab_key == BENCHMARK_TAB:
            benchmark_card, benchmark_layout = self._create_benchmark_card()
            add_tool_section(main_layout, benchmark_card)
            self._tool_form_layouts.append(benchmark_layout)

        main_layout.addStretch()

        pseudo_path = os.path.join(tools_dir, tab_key) + "_GUI_tab"
        self.script_data[pseudo_path] = {'inputs': {}, 'settings': [], 'docstring': combined_docstring}
        self.tab_paths.append(pseudo_path)
        
        scroll.setProperty("descriptionKey", tab_key)
        if tab_key in TAB_DISPLAY_NAMES:
            tab_name = translate("Tools", TAB_DISPLAY_NAMES[tab_key])
        else:
            tab_name = tab_key.replace("_", " ")
        self.tabs.addTab(scroll, tab_name)

    def _create_benchmark_card(self):
        """The Benchmark card: Run Benchmark in its header, and the folder its reports go to.

        The header holds one button, as narrow as a tool card's two, so the
        card shares every card's left section without widening it.
        """
        card, layout = tool_section()

        header = QWidget()
        header.setObjectName("toolHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(0)

        title_label = ToolTitleLabel(translate("Tools", "Benchmark"), BENCHMARK_ICON)

        run_button = set_role(QPushButton(translate("Tools", "Run Benchmark")), "primary")
        run_button.setObjectName("runBenchmarkButton")
        run_button.setToolTip(translate(
            "Tools",
            "Time EMAP-SSN's heavy calculations on the bundled sequence set and "
            "write a report. It asks before it starts.",
        ))
        fit_buttons_to_text(run_button)
        run_button.clicked.connect(self.run_benchmark)

        button_row = QWidget()
        button_row.setObjectName("toolActionButtons")
        button_layout = QHBoxLayout(button_row)
        button_layout.setContentsMargins(0, 0, 0, 0)
        button_layout.setSpacing(10)
        button_layout.addWidget(run_button)
        button_layout.addStretch()
        button_row.setProperty("originalSingleButtonHeight", run_button.sizeHint().height())

        header_layout.addWidget(
            button_row,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        header_layout.addWidget(title_label, 1)
        layout.addRow(header)

        folder_row = QWidget()
        folder_layout = QHBoxLayout(folder_row)
        folder_layout.setContentsMargins(0, 0, 0, 0)
        folder_edit = QLineEdit(os.path.normpath(BENCHMARK_DIR))
        folder_edit.setReadOnly(True)
        open_button = icon_button("folder-open", translate("Tools", "Open Folder"))
        open_button.setObjectName("openBenchmarkFolderButton")
        open_button.setFixedWidth(30)
        open_button.clicked.connect(self.open_benchmark_folder)
        folder_layout.addWidget(folder_edit)
        folder_layout.addWidget(open_button)

        folder_label = QLabel(translate("Tools", "Report Folder:"))
        layout.addRow(folder_label, folder_row)
        tip = translate(
            "Tools",
            "The benchmark's folder. Each run saves its report here as a .txt "
            "named by the date and time the run started, in the window's "
            "language, with an English .json beside it. Reports are never deleted.",
        )
        folder_row.setToolTip(tip)
        for widget in (folder_row, folder_label, folder_edit):
            self.tip_db[widget] = tip
            widget.installEventFilter(self)
        return card, layout

    def run_benchmark(self):
        """Ask, then start the benchmark in a console of its own, as Save & Run starts a tool."""
        answer = QMessageBox.question(
            self,
            translate("Tools", "Run Benchmark"),
            translate(
                "Tools",
                "The benchmark times EMAP-SSN's heavy calculations on a bundled set "
                "of 860 public protein sequences and writes a report in its folder.\n\n"
                "A run takes about 6 minutes on a recent GPU workstation, and longer "
                "on a computer without a GPU. It uses the CPU and the GPU fully, so "
                "close other heavy programs for results you can compare. The first "
                "run downloads the ESM-2 8M model, about 30 MB.\n\n"
                "Start the benchmark?",
            ),
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            launch_in_terminal(
                [sys.executable, "-u", BENCHMARK_SCRIPT],
                cwd=BENCHMARK_DIR,
                hold=HoldMode.ALWAYS,
                title=os.path.basename(BENCHMARK_SCRIPT),
            )
        except Exception as e:
            QMessageBox.critical(
                self, translate("Tools", "Error"),
                translate("Tools", "Failed to run {path}:\n{error}").format(path=BENCHMARK_SCRIPT, error=e),
            )

    def open_benchmark_folder(self):
        Desktop_Open.open_path(BENCHMARK_DIR)

    def showEvent(self, event):
        super().showEvent(event)
        apply_window_titlebar_theme(self, is_dark())

    def closeEvent(self, event):
        # A BLAST+ download in progress is cancelled, and its thread ends before the window goes.
        controls = [c for c in self.findChildren(BlastDirectoryControl) if c.is_downloading()]
        if controls:
            self.hide()
            for control in controls:
                control.stop_download()
        super().closeEvent(event)

    def switch_language(self, language, **options):
        """Redraw this window in language (None for English), keeping all it shows.

        The new window starts from every tool's values and the directories
        as shown, unsaved edits included, as if they had been saved, and
        appears at this one's size, position, splitter positions, tabs and
        scroll positions. Returns the window that shows the language.
        """
        if language == installed_language():
            return self
        carried = self.language_carry_over()
        return redraw_in_language(self, language, lambda: type(self)(carried=carried), **options)

    def refresh_theme(self):
        """Refresh Tools visuals that hold theme tokens outside the app stylesheet."""
        if hasattr(self.script_desc_text, "refresh_theme"):
            self.script_desc_text.refresh_theme()
        else:
            self.script_desc_text.update()
        self.tip_panel.refresh_theme()
        if getattr(self, "_card_shadows", None) is not None:
            self._card_shadows.refresh()

    def switch_theme_color(self, color):
        """Switch this window in place to the theme colour named ``color``, keeping all it shows."""
        if color == theme_color() and self.theme_switch.color() == color:
            return self
        return apply_theme_color_in_place(self, color, on_refresh=self.refresh_theme)

    def switch_high_contrast(self, on):
        """Switch this window in place with high contrast mode on or off, keeping all it shows."""
        if bool(on) == high_contrast() and self.contrast_switch.isChecked() == bool(on):
            return self
        return apply_high_contrast_in_place(self, on, on_refresh=self.refresh_theme)

    def switch_appearance_mode(self, mode):
        """Switch this window in place to appearance ``mode`` ("system", "light", or "dark"), keeping all it shows."""
        normalized = mode.strip().lower() if isinstance(mode, str) else mode
        if normalized == self.appearance_switch.mode() and resolved_dark_mode(normalized) == is_dark():
            return self
        return apply_appearance_mode_in_place(self, mode, on_refresh=self.refresh_theme)

    def _on_system_appearance_changed(self, dark):
        """Switch in place when the OS Light/Dark preference flips while APPEARANCE_MODE is 'system'."""
        if configured_appearance_mode() != "system":
            return self
        if bool(dark) == is_dark():
            self.appearance_switch.set_mode("system", dark=dark)
            return self
        return apply_appearance_mode_in_place(
            self, "system", on_refresh=self.refresh_theme, dark=bool(dark)
        )

    def language_carry_over(self):
        """What a redraw in another language keeps beyond the view."""
        document = {"DIRECTORIES": self._current_directory_settings()}
        for script_path, data in self.script_data.items():
            if data.get("settings"):
                settings = self._collect_tool_settings(script_path)
                for var_name, input_data in data["inputs"].items():
                    if input_data["type"] != "switch" or var_name not in settings:
                        continue
                    kept = input_data["widget"].property(KEPT_SWITCH_CHOICE)
                    if kept is not None:
                        settings[var_name] = bool(kept)
                document[os.path.basename(script_path)] = settings
        return {
            "document": document,
            "settings_load_error": self.settings_load_error,
            "network_completeness_cache": dict(self.network_completeness_cache),
            "embedding_model_cache": dict(self.embedding_model_cache),
        }

    def eventFilter(self, obj, event):
        event_type = event.type()
        routed_events = (
            QEvent.Type.FocusIn,
            QEvent.Type.MouseButtonPress,
            QEvent.Type.Enter,
            QEvent.Type.ToolTip,
        )
        if event_type in routed_events:
            entry = self.tip_db.get(obj, "")
            tooltip = obj.toolTip() if isinstance(obj, QWidget) else ""
            if isinstance(entry, FieldTip) and tooltip in ("", obj.property("registeredTooltip")):
                tip = entry  # laid out by the panel; its tooltip is only the plain text
            else:
                tip = tooltip or entry  # a message about the widget's state, say
            if tip:
                self.tip_panel.setTip(tip)
                if event_type == QEvent.Type.ToolTip:
                    return True
        return super().eventFilter(obj, event)

    def _collect_tool_settings(self, script_path):
        data = self.script_data[script_path]
        inputs = data['inputs']
        settings = data['settings']

        new_settings = {}
        for s in settings:
            var_name = s['name']
            input_data = inputs[var_name]
            widget = input_data['widget']
            w_type = input_data['type']
            
            if w_type in ["dropdown", "dropdown_from_folder", "device_dropdown"]:
                if w_type == "dropdown_from_folder":
                    # A kept saved file, shown as itself or as unavailable, is its data.
                    val = widget.combo.chosen()
                elif w_type == "device_dropdown":
                    val = widget.currentData()
                else:
                    val = (
                        combo_value(widget)
                        if widget.property("persistItemData")
                        else widget.currentText()
                    )
                    
                if w_type == "dropdown_from_folder" and s['def'].get('include_ext', False):
                    extensions = s['def']['extension']
                    if val and not val.endswith(extensions):
                        val += extensions[0] if isinstance(extensions, tuple) else extensions
                new_settings[var_name] = val
            elif w_type == "switch":
                new_settings[var_name] = widget.isChecked()
            elif w_type == "slider":
                new_settings[var_name] = int(widget.slider.value())
            elif w_type == "slider_float":
                new_settings[var_name] = float(widget.slider.value() / widget.scale)
            elif w_type == "host_cache":
                new_settings[var_name] = widget.setting_value()
            elif w_type == "negative_number":
                new_settings[var_name] = float(widget.value())
            elif w_type == "number":
                new_settings[var_name] = int(widget.value())
            elif w_type == "blast_directory":
                raw_path = widget.line_edit.text().strip()
                new_settings[var_name] = os.path.normpath(raw_path) if raw_path else ""
            elif w_type == "file_browse":
                raw_path = widget.line_edit.text().strip()
                new_settings[var_name] = os.path.normpath(raw_path) if raw_path else ""
            else:
                new_settings[var_name] = widget.text()

        return new_settings

    def _current_directory_settings(self):
        directories = {}
        for key, line_edit in self.dir_inputs.items():
            raw_path = line_edit.text().strip()
            directories[key] = os.path.normpath(raw_path) if raw_path else ""
        return directories

    @staticmethod
    def _normalized_export_filename(raw_name):
        name = raw_name.strip()
        if not name:
            raise ValueError(translate("Tools", "Enter a name for the exported settings file."))
        if name.lower().endswith(".json"):
            stem = name[:-5]
        else:
            stem = name
            name += ".json"
        if not stem or stem in {".", ".."}:
            raise ValueError(translate("Tools", "Enter a valid settings filename."))
        if any(character in name for character in '<>:"/\\|?*'):
            raise ValueError(translate("Tools", "The settings name cannot contain path separators or <>:\"|?*."))
        if stem[-1] in {" ", "."}:
            raise ValueError(translate("Tools", "The settings name cannot end with a space or period."))
        reserved = {"CON", "PRN", "AUX", "NUL"}
        reserved.update(f"COM{index}" for index in range(1, 10))
        reserved.update(f"LPT{index}" for index in range(1, 10))
        if stem.split(".", 1)[0].upper() in reserved:
            raise ValueError(translate("Tools", "'{name}' is a reserved filename.").format(name=stem))
        return name

    def export_settings(self, script_path):
        script_name = os.path.basename(script_path)
        suggested_name = script_name.removesuffix(".py")
        raw_name, accepted = QInputDialog.getText(
            self,
            translate("Tools", "Export Tool Settings"),
            translate("Tools", "Settings name:"),
            QLineEdit.EchoMode.Normal,
            suggested_name,
        )
        if not accepted:
            return

        try:
            filename = self._normalized_export_filename(raw_name)
            current_directories = self._current_directory_settings()
            export_directory = current_directories.get("SETTING_EXPORT_DIR", "")
            if not export_directory:
                export_directory = DEFAULT_DIRECTORY_PATHS["SETTING_EXPORT_DIR"]
            if not os.path.isabs(export_directory):
                export_directory = os.path.join(_PROJECT_ROOT, export_directory)
            export_directory = os.path.normpath(export_directory)
            target_path = os.path.join(export_directory, filename)

            if os.path.exists(target_path):
                answer = QMessageBox.question(
                    self,
                    translate("Tools", "Replace Exported Settings?"),
                    translate("Tools", "'{path}' already exists. Replace it?").format(path=target_path),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return

            tool_spec = get_tool_spec_for_script(script_path)
            tool_settings = self._collect_tool_settings(script_path)
            from utilities.Headless_Settings import build_pipeline_export
            payload = build_pipeline_export(
                tool_spec.tool_id, current_directories, tool_settings, _PROJECT_ROOT,
            )

            write_json_document(
                target_path,
                payload,
                atomic=True,
                trailing_newline=True,
            )
            invocation = prepare_exported_invocation(
                tool_spec.tool_id,
                target_path,
                _PROJECT_ROOT,
                python_executable=sys.executable,
            )
            command = format_invocation_command(invocation)
            QMessageBox.information(
                self,
                translate("Tools", "Settings Exported"),
                translate(
                    "Tools", "Settings exported to:\n{path}\n\nCommand-line usage:\n{command}"
                ).format(path=os.path.abspath(target_path), command=command),
            )
        except Exception as error:
            QMessageBox.critical(self, translate("Tools", "Export Settings Error"), display_text(error))

    def _run_from_button(self, button, script_path):
        """Save & Run from a tool's button, greyed out for RUN_BUTTON_PAUSE_MS.

        It greys out before the tool starts, so the second click of a double
        click, queued meanwhile, reaches a disabled button and is dropped.
        """
        button.setEnabled(False)
        # Timed on the button, so the timer goes with it if the window closes first.
        QTimer.singleShot(RUN_BUTTON_PAUSE_MS, button, lambda: button.setEnabled(True))
        self.save_and_run(script_path)

    def save_and_run(self, script_path):
        # 1. Collect current values from GUI
        new_settings = self._collect_tool_settings(script_path)

        # 2. Load existing JSON to avoid overwriting unrelated settings. A file
        # that cannot be read is kept, and the tool is not started from it.
        try:
            combined_settings = load_shared_settings(_PROJECT_ROOT)
        except ToolSettingsError as error:
            QMessageBox.critical(
                self,
                translate("Tools", "Tool Not Started"),
                translate(
                    "Tools",
                    "{error}\n\nThe file was left unchanged and the tool was not "
                    "started. Correct the file, or delete it to start over from the "
                    "default settings, then run the tool again.",
                ).format(error=error),
            )
            return
        tool_spec = get_tool_spec_for_script(script_path)
        script_name = tool_spec.script_name
        missing_file = _missing_saved_file(self, script_path)
        if missing_file:
            # A saved file shown as "Unavailable saved file" in its dropdown;
            # the script would stop on it anyway.
            QMessageBox.critical(
                self,
                translate("Tools", "Unavailable Saved File"),
                translate(
                    "Tools", "'{file}' is no longer in {folder}. Choose another file before running."
                ).format(file=missing_file[0], folder=missing_file[1]),
            )
            return
        selected_model = None
        if script_name == "Generate_Embeddings.py":
            selected_model = new_settings.get("MODEL_NAME")
        elif (
            script_name == "Embedding_PWA.py"
            and new_settings.get("MANUAL_REF_SEQ")
            and new_settings.get("MANUAL_TAR_SEQ")
        ):
            selected_model = new_settings.get("EMBEDDING_MODEL")
        if selected_model and selected_model not in get_supported_embedding_models():
            # A saved model that no plugin provides, shown as "Unavailable
            # saved model" in its dropdown; the script would reject it anyway.
            QMessageBox.critical(
                self,
                translate("Tools", "Unsupported Model"),
                translate(
                    "Tools", "'{model}' is no longer supported. Choose another model before running."
                ).format(model=selected_model),
            )
            return
        if selected_model:
            usage_terms = get_embedding_model_usage_terms().get(selected_model)
            if (
                usage_terms
                and usage_terms.get("requires_acknowledgement", False)
                and not confirm_model_usage_terms(
                    self,
                    selected_model,
                    usage_terms,
                )
            ):
                return

        if script_name == "Generate_Embeddings.py":
            execution_modes = get_embedding_model_execution_modes()
            execution_mode = execution_modes.get(new_settings.get("MODEL_NAME"))
            if execution_mode == "remote_api":
                previous_device = combined_settings.get(script_name, {}).get(
                    "DEVICE_SELECTION"
                )
                if previous_device is None:
                    new_settings.pop("DEVICE_SELECTION", None)
                else:
                    new_settings["DEVICE_SELECTION"] = previous_device
            else:
                try:
                    Hardware_Utils.resolve_device_selection(
                        new_settings.get("DEVICE_SELECTION", "auto")
                    )
                except ValueError as error:
                    QMessageBox.critical(
                        self, translate("Tools", "Invalid Hardware Selection"), display_text(error)
                    )
                    return

        if script_name in {
            "Align_Similarity_Matrix.py",
            "Network_Injection.py",
            "Embedding_SSEARCH.py",
            "Embedding_MSA.py",
        } or (
            script_name == "Embedding_Cropping.py"
            and new_settings.get("CROP_MODE", "cropped_fasta") == "domain_template"
        ):
            available_devices = Hardware_Utils.get_available_devices()
            try:
                Hardware_Utils.resolve_device_selection(
                    new_settings.get("DEVICE_SELECTION", "auto"),
                    available_devices,
                )
            except ValueError as error:
                QMessageBox.critical(self, translate("Tools", "Invalid Hardware Selection"), display_text(error))
                return
            if script_name in {
                "Align_Similarity_Matrix.py",
                "Embedding_SSEARCH.py",
                "Embedding_Cropping.py",
            }:
                try:
                    precision = normalize_precision_setting(
                        new_settings.get(
                            "ACCELERATOR_PRECISION", "automatic_32bit"
                        )
                    )
                except ValueError as error:
                    QMessageBox.critical(
                        self, translate("Tools", "Invalid Accelerator Precision"), display_text(error)
                    )
                    return
                new_settings["ACCELERATOR_PRECISION"] = precision
                if precision == "tf32" and not _selection_supports_tf32(
                    new_settings.get("DEVICE_SELECTION", "auto"),
                    available_devices,
                ):
                    QMessageBox.critical(
                        self,
                        translate("Tools", "Invalid Accelerator Precision"),
                        translate("Tools", "TF32 requires an available NVIDIA CUDA device."),
                    )
                    return
                if precision == "bf16" and not _selection_supports_bf16(
                    new_settings.get("DEVICE_SELECTION", "auto"),
                    available_devices,
                ):
                    QMessageBox.critical(
                        self,
                        translate("Tools", "Invalid Accelerator Precision"),
                        translate(
                            "Tools",
                            "BF16 requires a CUDA/ROCm, XPU, or MPS accelerator "
                            "that passes the runtime BF16 capability probe.",
                        ),
                    )
                    return
            if script_name in {
                "Align_Similarity_Matrix.py", "Network_Injection.py"
            }:
                try:
                    execution_mode = normalize_execution_mode(
                        new_settings.get("EXECUTION_MODE", "auto")
                    )
                except ValueError as error:
                    QMessageBox.critical(
                        self, translate("Tools", "Invalid Execution Mode"), display_text(error)
                    )
                    return
                if execution_mode == "tiled":
                    available = Hardware_Utils.get_available_devices()
                    selected = Hardware_Utils.resolve_device_selection(
                        new_settings.get("DEVICE_SELECTION", "auto"), available
                    )
                    eligible_backends = (
                        {"cuda", "xpu", "mps"}
                        if script_name == "Align_Similarity_Matrix.py"
                        else {"cuda", "xpu"}
                    )
                    eligible = [
                        candidate for candidate in available
                        if candidate.backend in eligible_backends
                        and tiled_accelerator_support(
                            candidate.device, require_memory=True
                        )[0]
                    ]
                    if selected is not None:
                        eligible = (
                            [selected]
                            if selected.backend in eligible_backends
                            and tiled_accelerator_support(
                                selected.device, require_memory=True
                            )[0]
                            else []
                        )
                    if not eligible:
                        QMessageBox.critical(
                            self,
                            translate("Tools", "Invalid Execution Mode"),
                            (
                                translate(
                                    "Tools",
                                    "Tiled alignment requires an available "
                                    "CUDA/ROCm, XPU, or MPS accelerator.",
                                )
                                if script_name == "Align_Similarity_Matrix.py"
                                else translate(
                                    "Tools",
                                    "Tiled execution requires an available "
                                    "CUDA/ROCm or XPU accelerator.",
                                )
                            ),
                        )
                        return
                host_cache = str(new_settings.get("HOST_CACHE_GB", "auto")).strip()
                if host_cache.lower() != "auto":
                    try:
                        host_cache_value = float(host_cache)
                    except ValueError:
                        host_cache_value = -1.0
                    if not math.isfinite(host_cache_value) or host_cache_value < 0:
                        QMessageBox.critical(
                            self,
                            translate("Tools", "Invalid Host Cache"),
                            translate("Tools", "Host Cache must be 'auto' or a non-negative GiB value."),
                        )
                        return

        # 3. Replace and save only the selected script's complete settings section.
        # This removes stale keys that are no longer represented in the GUI while
        # preserving DIRECTORIES and every other script section.
        unsaved = UNSAVED_SETTINGS.get(script_name, ())
        try:
            save_shared_tool_settings(
                _PROJECT_ROOT,
                tool_spec,
                {name: value for name, value in new_settings.items() if name not in unsaved},
                base_document=combined_settings,
            )
        except Exception as e:
            QMessageBox.critical(
                self, translate("Tools", "Error"),
                translate("Tools", "Failed to save JSON settings:\n{error}").format(error=e),
            )
            return
            
        # 4. Run the script
        try:
            if unsaved:
                # The tool reads a document made for this run alone, which holds what is not saved.
                invocation = prepare_headless_invocation(
                    tool_spec.tool_id,
                    {
                        "DIRECTORIES": {
                            key: value for key, value in combined_settings["DIRECTORIES"].items()
                            if key in tool_spec.required_directories
                        },
                        script_name: new_settings,
                    },
                    _PROJECT_ROOT,
                    python_executable=sys.executable,
                )
            else:
                invocation = prepare_gui_invocation(
                    script_path,
                    _PROJECT_ROOT,
                    python_executable=sys.executable,
                )
            script_name = invocation.tool.script_name
            
            print(f"Executing: {script_name} in {invocation.cwd}")
            
            # The tool's own console shows it started (RUN_BUTTON_PAUSE_MS).
            launch_in_terminal(
                list(invocation.argv),
                cwd=invocation.cwd,
                hold=HoldMode.ALWAYS,
                title=script_name,
            )

        except Exception as e:
            QMessageBox.critical(
                self, translate("Tools", "Error"),
                translate("Tools", "Failed to run {path}:\n{error}").format(path=script_path, error=e),
            )

if __name__ == "__main__":
    set_app_user_model_id(APP_USER_MODEL_IDS["tools"])  # before the first window: the taskbar says EMAP-SSN
    existing_qt_application = QApplication.instance()
    app = existing_qt_application or QApplication(sys.argv)
    install_qt_message_handler()  # Qt's warnings reach the Console tagged; a no-op without a capture
    app.setApplicationVersion(APPLICATION_VERSION)
    try:
        install_translations(app, startup_language())
    except Exception as e:
        print(f"Warning: Could not load translations, so text stays English: {e}")
    single_instance = None
    if existing_qt_application is None:
        single_instance = SingleInstanceController("SSN_Tools", app)
        try:
            is_primary_instance = single_instance.acquire_or_notify()
        except RuntimeError as error:
            QMessageBox.critical(
                None,
                translate("Tools", "{window} Startup Error").format(
                    window=translate("Tools", TOOLS_DISPLAY_NAME)
                ),
                str(error),
            )
            raise SystemExit(1)
        if not is_primary_instance:
            print(instance_handover_message(TOOLS_DISPLAY_NAME))
            raise SystemExit(0)
        app.aboutToQuit.connect(single_instance.close)

    configure_linux_qt_desktop_identity(app, TOOLS_DESKTOP_FILE_NAME)
    def _exit_on_uncaught_exception(exc_type, exc_value, exc_traceback):
        traceback.print_exception(exc_type, exc_value, exc_traceback)
        app.exit(1)

    sys.excepthook = _exit_on_uncaught_exception
    try:
        configure_qt_application_fonts(app)
    except Exception as e:
        print(f"Warning: Could not configure bundled application fonts: {e}")

    # Report a missing QtWebEngine before building the GUI, since ToolsGUI
    # constructs a ResponsiveTextBrowser. Print as well as show a dialog: if
    # the Qt platform plugin itself is broken no window can appear, and the
    # launchers run in a terminal where the printed copy is still readable.
    if QTWEBENGINE_IMPORT_ERROR is not None:
        print(QTWEBENGINE_MISSING_MESSAGE.format(error=QTWEBENGINE_IMPORT_ERROR), file=sys.stderr)
        try:
            QMessageBox.critical(
                None,
                translate("Tools", "Missing QtWebEngine libraries"),
                translate("Tools", QTWEBENGINE_MISSING_MESSAGE).format(error=QTWEBENGINE_IMPORT_ERROR),
            )
        except Exception:
            pass
        sys.exit(1)

    # Set Application-wide Icon
    icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "logos", "tool_logo.ico")
    if not os.path.exists(icon_path):
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "logos", "tool_logo.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
        
    try:
        apply_saved_theme(app, TOOLS_THEME_SETTING)
    except Exception as e:
        print(f"Warning: Could not apply the window theme: {e}")
        app.setStyle("Fusion")
    Startup_Status.report(Startup_Status.BUILDING_WINDOW, 0.8)
    window = ToolsGUI()
    window.single_instance = single_instance  # a language redraw hands it on
    if single_instance is not None:
        single_instance.set_activation_callback(
            lambda active_window=window: show_window_in_front(active_window)
        )
    show_window_in_front(window)
    window.report_settings_load_error()
    sys.exit(app.exec())
