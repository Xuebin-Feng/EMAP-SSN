# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Discoverable MCP contracts and export-only serialization (no tool imports)."""

from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path

from jsonschema import Draft202012Validator

from tools.tool_helpers.Model_Plugins import (
    discover_model_execution_modes,
    discover_model_usage_terms,
    is_model_license_accepted,
)
from utilities.Sequence_Utils import sanitize_sequence
from tools.tool_helpers.Tool_Pipeline import (
    DEFAULT_DIRECTORY_PATHS,
    ToolSettingsError,
    get_tool_spec,
    list_tool_specs,
    read_shared_settings,
    split_retired_settings,
)


SCHEMA_VERSION = 1
# The TREE_METHOD value for which jobs build one guide tree (EMAPSSN_Tools.NEIGHBOR_JOINING_TREE_METHOD).
_NEIGHBOR_JOINING = "Neighbor-joining (Slow)"
_CONTRACTS =json.loads(Path(__file__).with_name("Pipeline_Settings_Contracts.json").read_text(encoding="utf-8"))
DESCRIPTIONS = {
    "sanitize_sequences": "Clean, deduplicate, and optionally filter FASTA sequences.",
    "generate_embeddings": "Generate residue embeddings from FASTA sequences.",
    "embedding_cropping": "Crop full-length embedding residues using a cropped FASTA set or by local alignment to a reference domain sequence.",
    "embedding_import": "Convert per-residue embeddings computed elsewhere (HDF5, .npz or .npy folder) into an embedding database.",
    "embedding_extraction": "Extract embeddings for a FASTA subset.",
    "embedding_injection": "Add FASTA sequences to an embedding database.",
    "align_similarity_matrix": "Build a network from embedding alignment scores.",
    "align_substitution_matrix": "Build a BLAST substitution-matrix network.",
    "parse_blast_output": "Import external BLAST or DIAMOND tabular results into a network.",
    "embedding_msa": "Build a multiple alignment from embeddings and a network.",
    "sparse_msa_converter": "Convert aligned FASTA files to sparse MSA storage.",
    "network_injection": "Extend a network using an expanded embedding database.",
    "network_extraction": "Extract a network for a FASTA subset.",
    "embedding_pwa": "Align two stored or manually supplied protein sequences.",
    "embedding_ssearch": "Search an embedding database with a stored or manual query.",
    "predict_structures": "Predict 3D structures (local ESM3, or ESMFold 2 through Biohub) for one typed sequence or the sequences of a FASTA.",
}


class PipelineSettingsError(ValueError):
    """One or more field-specific configuration errors."""

    def __init__(self, errors):
        self.errors = errors
        super().__init__("; ".join(f"{e['field']}: {e['message']}" for e in errors))


def _saved_tool_directories(project_root):
    """This project's persisted tool directory preferences (tools_settings.json), if any.

    Raises ToolSettingsError when the file exists but cannot be used, rather
    than letting a job run on the default directories in its place.
    """
    directories = read_shared_settings(project_root).get("DIRECTORIES")
    return directories if isinstance(directories, dict) else {}


def _required_fields(*names):
    return {"required": list(names), "properties": {
        name: {"type": "string", "pattern": r"\S"} for name in names
    }}


def _when(key, value, *required):
    return {"if": {"properties": {key: {"const": value}}, "required": [key]},
            "then": _required_fields(*required)}


def _local_scores_need_sequence_length(score_key, norm_key):
    # As in the Tools window, local scores cannot be normalized by their own alignment length.
    return {"if": {"properties": {score_key: {"const": "local"}}, "required": [score_key]},
            "then": {"properties": {norm_key: {
                "enum": ["shorter_sequence", "longer_sequence", "average_sequence"]}}}}


def _parameter_schema(tool_id, project_root, *, execution=True):
    spec = get_tool_spec(tool_id)
    contract = deepcopy(_CONTRACTS[spec.script_name])
    props = contract["properties"]
    for prop in props.values():
        if prop.get("x-choice-provider") == "plm_models":
            models = list(discover_model_execution_modes(os.path.join(project_root, "src", "resources", "pLM_models")))
            prop["enum"] = models + ([None] if prop["default"] is None else [])
        if not execution and "enum" in prop:
            # Empty selectors are valid incomplete exports, not executable inputs.
            prop["enum"] += [""]
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema",
              "type": "object", "additionalProperties": False, "properties": props}
    if not execution:
        return schema
    rules = [_required_fields(*contract["required"])] if contract["required"] else []
    if tool_id == "embedding_msa":
        rules.extend([_when("USE_SEQUENCE_FILTER", True, "INPUT_FASTA"),
                      _local_scores_need_sequence_length("ALIGNMENT_SCORE", "NORMALIZATION_MODE")])
    elif tool_id == "sparse_msa_converter":
        rules.append(_when("CONVERT_ALL", False, "INPUT_FASTA"))
    elif tool_id == "embedding_pwa":
        for prefix in ("REF", "TAR"):
            rules.extend([_when(f"MANUAL_{prefix}_SEQ", True, f"{prefix}_SEQUENCE"),
                          _when(f"MANUAL_{prefix}_SEQ", False, "INPUT_EMBED")])
        rules.append({"if": {"properties": {"MANUAL_REF_SEQ": {"const": True}, "MANUAL_TAR_SEQ": {"const": True}},
                              "required": ["MANUAL_REF_SEQ", "MANUAL_TAR_SEQ"]},
                      "then": _required_fields("EMBEDDING_MODEL")})
    elif tool_id == "embedding_cropping":
        rules.extend([_when("CROP_MODE", "cropped_fasta", "CROPPED_FASTA"),
                      _when("CROP_MODE", "domain_template", "DOMAIN_REFERENCE_SEQ")])
    elif tool_id == "embedding_ssearch":
        rules.extend([_when("MANUAL_QUERY_SEQ", True, "QUERY_SEQUENCE"),
                      _when("MANUAL_QUERY_SEQ", False, "QUERY_HEADER"),
                      _local_scores_need_sequence_length("ALIGNMENT_MODE", "NORM_MODE")])
    if rules:
        schema["allOf"] = rules
    return schema


def model_availability(project_root):
    """Whether each embedding model can run in an MCP job on this machine.

    Jobs cannot prompt, so a remote model needs stored credentials and a model
    with separately licensed weights needs an earlier acknowledgement. Only
    the presence of credentials is checked; they are never read.
    """
    plugin_dir = os.path.join(project_root, "src", "resources", "pLM_models")
    modes = discover_model_execution_modes(plugin_dir)
    terms = discover_model_usage_terms(plugin_dir)
    credentials = (
        os.path.isfile(os.path.join(project_root, "src", "resources", "Biohub_API.json"))
        or bool(os.environ.get("ESM_API_KEY", "").strip())
    )
    from mcp_server.pipeline.Pipeline_Guide import embedding_width
    report = {}
    for model, mode in modes.items():
        entry = {"execution": mode, "embedding_width": embedding_width(model),
                 "usable_in_mcp_jobs": True, "action_needed": None}
        if mode == "remote_api":
            entry["credentials_stored"] = credentials
            if not credentials:
                entry.update(usable_in_mcp_jobs=False, action_needed=(
                    "The user must store a Biohub API token first (run Generate_Embeddings.py with "
                    "this model in a terminal once, or set ESM_API_KEY for the MCP server)."))
        model_terms = terms.get(model)
        if model_terms and model_terms.get("requires_acknowledgement"):
            accepted = is_model_license_accepted(model, model_terms)
            entry.update(weights_license=model_terms["license_id"], license_acknowledged=accepted)
            if not accepted:
                entry.update(usable_in_mcp_jobs=False, action_needed=(
                    "The user must accept the weights license once: python src/tools/Generate_Embeddings.py "
                    f"--accept-model-license {model}"))
        report[model] = entry
    return report


def get_pipeline_schema(tool_id, project_root):
    spec = get_tool_spec(tool_id)
    schema = _parameter_schema(tool_id, project_root)
    example = {key: ("esmc_300m" if key == "MODEL_NAME" else "example.fasta" if "FASTA" in key else "example.h5")
               for key in _CONTRACTS[spec.script_name]["required"]}
    if tool_id == "sparse_msa_converter":
        example = {"CONVERT_ALL": True}
    elif tool_id == "embedding_pwa":
        example = {"MANUAL_REF_SEQ": True, "REF_SEQUENCE": "ACDE", "MANUAL_TAR_SEQ": True, "TAR_SEQUENCE": "ACDF"}
    elif tool_id == "parse_blast_output":
        example["INPUT_BLAST_TABULAR"] = "example.tsv"
    elif tool_id == "predict_structures":
        example = {"SEQUENCE": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "SEQUENCE_NAME": "my_protein"}
    elif tool_id == "embedding_cropping":
        example = {"INPUT_EMBED": "example.h5", "CROPPED_FASTA": "cropped.fasta"}
    elif tool_id == "embedding_import":
        example = {"INPUT_FASTA": "example.fasta", "SOURCE_PATH": "/path/to/per-residue.h5",
                   "MODEL_LABEL": "uniprot_prot_t5"}
    from mcp_server.pipeline.Pipeline_Guide import tool_guide
    guide = tool_guide(tool_id)
    extra = {}
    if any(prop.get("x-choice-provider") == "plm_models" for prop in schema["properties"].values()):
        extra["model_availability"] = model_availability(project_root)
    return {"schema_version": SCHEMA_VERSION, "tool_id": tool_id,
            "description": DESCRIPTIONS[tool_id], **guide, **extra, "parameters_schema": schema,
            "directories_schema": {"type": "object", "additionalProperties": False, "properties": {
                key: {"type": ["string", "null"], "default": DEFAULT_DIRECTORY_PATHS[key],
                      "description": "Project-relative or absolute directory. Omitted, null or blank uses the "
                                     "user's saved Tools directory (tools_settings.json), else this default; "
                                     "validate_settings reports the effective directory."}
                for key in spec.required_directories}},
            "headless_behavior": {"SHOW_REGRESSION_PLOT": False} if tool_id == "embedding_msa" else
                ({"length_distribution": "a 'Length statistics:' line (count, min, median, mean, SD, max), "
                                         "then a text table unless SHOW_LENGTH_HISTOGRAM is false: one row per "
                                         "length when the lengths span 50 values or fewer, else 50 equal bins; "
                                         "no figure"}
                 if tool_id == "sanitize_sequences" else {}),
            "validation_notes": ["Defaults are applied before conditional requirements.",
                "Enabled minimum/maximum length bounds must be ordered; custom BLAST columns must be distinct.",
                "Tiled execution cannot select CPU; explicit TF32 cannot select a non-CUDA device.",
                "Local alignment scores cannot use alignment_length normalization.",
                "Neighbor-joining (Slow) builds one guide tree: BOOTSTRAP_TREE true is overridden to false.",
                "A retired setting (embedding_msa INCLUDE_IMPUTED_PAIRS_IN_CONSENSUS) in an old document is accepted, dropped and listed under overrides; any other unknown key is an error.",
                "Configuration validation does not check file existence, credentials, or hardware readiness.",
                "Relative directories resolve against the project root. A relative input filename resolves inside "
                "the directory named in inputs.<field>.directory; an absolute path is used as given."],
            "example": {"tool_id": tool_id, "parameters": example}}


def _errors(schema, values, prefix):
    errors = []
    for error in Draft202012Validator(schema).iter_errors(values):
        field = ".".join([prefix, *map(str, error.absolute_path)])
        if error.validator == "additionalProperties" and isinstance(error.instance, dict):
            for key in error.instance.keys() - error.schema.get("properties", {}).keys():
                errors.append({"field": f"{field}.{key}", "message": "Unknown setting key."})
        elif error.validator == "required":
            for key in error.validator_value:
                if key not in error.instance:
                    errors.append({"field": f"{field}.{key}", "message": "Required input is missing."})
        else:
            errors.append({"field": field, "message": error.message})
    def finite(value, path):
        if isinstance(value, float) and not math.isfinite(value):
            errors.append({"field": path, "message": "Must be a finite JSON number."})
        elif isinstance(value, dict):
            for key, child in value.items(): finite(child, f"{path}.{key}")
        elif isinstance(value, list):
            for i, child in enumerate(value): finite(child, f"{path}.{i}")
    finite(values, prefix)
    return errors


def _combination_errors(tool_id, values, project_root):
    errors = []
    def fail(field, message): errors.append({"field": f"parameters.{field}", "message": message})
    if tool_id == "sanitize_sequences" and values["ENABLE_LENGTH_FILTER"]:
        low, high = values["MIN_SEQ_LENGTH"], values["MAX_SEQ_LENGTH"]
        if low > 0 and high > 0 and low > high:
            fail("MAX_SEQ_LENGTH", "Must be at least MIN_SEQ_LENGTH when both bounds are enabled.")
    if tool_id == "parse_blast_output" and values["BLAST_LAYOUT"] == "custom_columns":
        # The score is read from the E-value column, or with the EFI alignment score from the bit score column.
        efi = values["SCORE_METRIC"] == "efi_alignment_score"
        score_key = "BITSCORE_COLUMN" if efi else "EVALUE_COLUMN"
        if len({values[k] for k in ("QUERY_COLUMN", "SUBJECT_COLUMN", score_key)}) != 3:
            fail(score_key, f"Query, subject, and {'bit score' if efi else 'E-value'} columns must be distinct.")
    if values.get("ACCELERATOR_PRECISION") == "tf32" and values.get("DEVICE_SELECTION") not in (None, "auto"):
        if not values["DEVICE_SELECTION"].startswith("cuda:"):
            fail("ACCELERATOR_PRECISION", "TF32 requires auto selection or a NVIDIA CUDA device; availability is checked at execution.")
    if values.get("EXECUTION_MODE") == "tiled" and values.get("DEVICE_SELECTION") == "cpu":
        fail("EXECUTION_MODE", "Tiled execution requires an accelerator, not CPU.")
    if tool_id == "predict_structures":
        # The switch decides which input counts; the other is ignored.
        if values["BATCH_INPUT"]:
            if not (values.get("INPUT_FASTA") or "").strip():
                fail("INPUT_FASTA", "Batch Input is on, so a FASTA file is needed: set INPUT_FASTA.")
        elif not (values.get("SEQUENCE") or "").strip():
            fail("SEQUENCE", "Batch Input is off, so a sequence is needed: set SEQUENCE, or set BATCH_INPUT to true.")
        elif not sanitize_sequence(values["SEQUENCE"])[0]:
            fail("SEQUENCE", "Sequence is empty after sanitization.")
    if tool_id == "embedding_import" and values.get("MODEL_LABEL") in discover_model_execution_modes(
            os.path.join(project_root, "src", "resources", "pLM_models")):
        fail("MODEL_LABEL", "Names a model EMAP-SSN computes itself; give imported embeddings a label of "
                            "their own, such as 'uniprot_' followed by the model's identifier.")
    if tool_id == "embedding_cropping" and values.get("CROP_MODE") == "domain_template":
        raw_ref = str(values.get("DOMAIN_REFERENCE_SEQ") or "").strip()
        ref_lines = [line.strip() for line in raw_ref.splitlines() if line.strip()]
        if ref_lines and ref_lines[0].startswith(">"):
            if any(line.startswith(">") for line in ref_lines[1:]):
                fail("DOMAIN_REFERENCE_SEQ", "Provide a single reference domain sequence, not multiple FASTA records.")
            ref_lines = ref_lines[1:]
        compact_ref = "".join("".join(ref_lines).split())
        if not sanitize_sequence(compact_ref)[0]:
            fail("DOMAIN_REFERENCE_SEQ", "Reference domain sequence is empty after sanitization.")
    for switch, field in (("MANUAL_REF_SEQ", "REF_SEQUENCE"), ("MANUAL_TAR_SEQ", "TAR_SEQUENCE"),
                          ("MANUAL_QUERY_SEQ", "QUERY_SEQUENCE")):
        if values.get(switch) and not sanitize_sequence(values[field])[0]:
            fail(field, "Manual sequence is empty after sanitization.")
    return errors


def normalize_pipeline_settings(tool_id, project_root, *, parameters=None, directories=None,
                                settings_document=None, settings_path=None):
    """Return a side-effect-free preview; submission must use this exact document."""
    result = {"schema_version": SCHEMA_VERSION, "tool_id": tool_id, "valid": False,
              "errors": [], "settings_document": None, "effective_directories": {},
              "applied_defaults": {}, "overrides": []}
    def fail(field, message): result["errors"].append({"field": field, "message": message})
    try:
        spec = get_tool_spec(tool_id)
    except KeyError as error:
        fail("tool_id", str(error)); return result
    if sum(v is not None for v in (parameters, settings_document, settings_path)) != 1:
        fail("input", "Provide exactly one of parameters, settings_document, or settings_path.")
    if directories is not None and parameters is None:
        fail("directories", "Allowed only with parameters.")
    if result["errors"]:
        return result
    if parameters is not None:
        document = {"DIRECTORIES": {} if directories is None else directories, spec.settings_section: parameters}
    else:
        document = settings_document
        if settings_path is not None:
            try:
                path = os.fspath(settings_path)
                if not os.path.isabs(path):
                    path = os.path.join(project_root, path)
                with open(path, encoding="utf-8") as handle:
                    document = json.load(handle)
            except (OSError, ValueError, TypeError) as error:
                fail("settings_path", str(error))
                return result
    if not isinstance(document, dict):
        fail("settings_document", "Must be a JSON object.")
        return result
    allowed_sections = {s.settings_section for s in list_tool_specs()} | {"DIRECTORIES"}
    for key in document.keys() - allowed_sections:
        fail(str(key), "Unknown settings section.")
    for section in ("DIRECTORIES", spec.settings_section):
        if not isinstance(document.get(section), dict):
            fail(section, "A JSON object is required.")
    if result["errors"]:
        return result
    directory_values = document["DIRECTORIES"]
    allowed_dirs = spec.required_directories if parameters is not None else DEFAULT_DIRECTORY_PATHS
    for key, value in directory_values.items():
        if key not in allowed_dirs:
            fail(f"directories.{key}", "Unknown or inapplicable directory key.")
        elif value is not None and not isinstance(value, str):
            fail(f"directories.{key}", "Must be a string or null.")
    if result["errors"]:
        return result
    # Directories left out fall back to the saved ones, which an unusable
    # tools_settings.json cannot supply; it is read only when one is needed.
    saved_directories = {}
    if parameters is not None and any(
        not (directory_values.get(key) or "").strip() for key in spec.required_directories
    ):
        try:
            saved_directories = _saved_tool_directories(project_root)
        except ToolSettingsError as error:
            fail("directories", f"{str(error).rstrip('.')}. Correct it or delete it to use "
                 "the default directories, or give every required directory in directories.")
    resolved = {}
    for key in spec.required_directories:
        value = directory_values.get(key)
        if value is None or not value.strip():
            saved_value = saved_directories.get(key)
            value = saved_value if isinstance(saved_value, str) and saved_value.strip() else DEFAULT_DIRECTORY_PATHS[key]
            result["applied_defaults"][f"directories.{key}"] = value
        if not os.path.isabs(value):
            value = os.path.join(project_root, value)
        resolved[key] = os.path.abspath(os.path.normpath(value))
    schema = _parameter_schema(tool_id, project_root)
    # A retired setting is accepted and dropped, and reported; any other unknown key is an error.
    supplied, retired = split_retired_settings(spec.settings_section, document[spec.settings_section])
    for key, value, note in retired:
        result["overrides"].append({"field": f"parameters.{key}", "supplied": value, "effective": None, "reason": note})
    values = {key: deepcopy(prop["default"]) for key, prop in schema["properties"].items()}
    result["applied_defaults"].update({f"parameters.{key}": deepcopy(value) for key, value in values.items() if key not in supplied})
    values.update(supplied)
    result["errors"].extend(_errors(schema, values, "parameters"))
    if not result["errors"]:
        result["errors"].extend(_combination_errors(tool_id, values, project_root))
    if result["errors"]:
        return result
    # Match Tool_Settings' treatment of configured tool-specific directories.
    for key, value in values.items():
        if key.endswith("_DIR") and isinstance(value, str) and value.strip():
            if not os.path.isabs(value):
                value = os.path.join(project_root, value)
            values[key] = os.path.abspath(os.path.normpath(value))
    if tool_id == "embedding_msa" and values["SHOW_REGRESSION_PLOT"]:
        result["overrides"].append({"field": "parameters.SHOW_REGRESSION_PLOT", "supplied": True, "effective": False, "reason": "Headless execution disables figures."})
        values["SHOW_REGRESSION_PLOT"] = False
    if tool_id == "embedding_msa" and values["TREE_METHOD"] == _NEIGHBOR_JOINING and values["BOOTSTRAP_TREE"]:
        # As in the Tools window: each replicate is a whole neighbor-joining tree.
        result["overrides"].append({"field": "parameters.BOOTSTRAP_TREE", "supplied": True, "effective": False, "reason": (
            "Neighbor-joining builds one guide tree, as in the Tools window; every perturbed replicate "
            "would be another full neighbor-joining tree, which takes hours for large networks.")})
        values["BOOTSTRAP_TREE"] = False
    result.update(valid=True, effective_directories=resolved,
                  settings_document={"DIRECTORIES": resolved, spec.settings_section: values})
    return result


def serialize_export_settings(tool_id, values, project_root):
    """Convert GUI text controls only; do not alter GUI execution or require inputs."""
    schema = _parameter_schema(tool_id, project_root, execution=False)
    # A retired setting a saved section still holds is left out of the export without a word.
    output, _retired = split_retired_settings(get_tool_spec(tool_id).script_name, deepcopy(values))
    for key, value in output.items():
        prop = schema["properties"].get(key)
        if prop is None or not isinstance(value, str):
            continue
        types = prop.get("type", [])
        types = [types] if isinstance(types, str) else types
        if key == "HOST_CACHE_GB":
            types = ["number"]
        if value.strip() in ("", "None", "null") and "null" in types and "string" not in types:
            output[key] = None
        elif "integer" in types or "number" in types or "boolean" in types or "array" in types:
            if key == "HOST_CACHE_GB" and value == "auto":
                continue
            try:
                output[key] = json.loads(value)
            except (ValueError, TypeError):
                # Leave the invalid value for a field-specific validation error.
                pass
    errors = _errors(schema, output, "parameters")
    if errors:
        raise PipelineSettingsError(errors)
    return output


def inspection_parameters(tool_id, values, project_root):
    """Validate inspection context without requiring unrelated job inputs."""
    schema = _parameter_schema(tool_id, project_root)
    schema.pop("allOf", None)
    errors = _errors(schema, values, "parameters")
    if errors:
        raise PipelineSettingsError(errors)
    effective = {key: deepcopy(prop["default"]) for key, prop in schema["properties"].items()}
    effective.update(values)
    if tool_id == "parse_blast_output" and effective["BLAST_LAYOUT"] == "custom_columns":
        score_key = "BITSCORE_COLUMN" if effective["SCORE_METRIC"] == "efi_alignment_score" else "EVALUE_COLUMN"
        columns = [effective[key] for key in ("QUERY_COLUMN", "SUBJECT_COLUMN", score_key)]
        if len(set(columns)) != 3:
            raise PipelineSettingsError([{"field": "parameters", "message": "Custom BLAST columns must be distinct."}])
    return effective
