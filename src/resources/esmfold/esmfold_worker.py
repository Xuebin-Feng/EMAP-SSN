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

import argparse
import contextlib
import getpass
import json
import os
import re
import sys
import time
import urllib.request

# torch is imported where local folding starts (run_predictions), not here: a
# missing or broken torch can crash the import, and main() must have read and
# deleted the private --delete-input file before anything that can.


WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
RESOURCES_DIR = os.path.dirname(WORKER_DIR)
SRC_DIR = os.path.dirname(RESOURCES_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from resources import Biohub_API
from utilities import Torch_Environment
from utilities.Job_Cancellation import remove_partial, replace_file


# A Viewer that is busy or gone must not stall folding.
NOTIFY_TIMEOUT_SECONDS = 5.0

# The exit code of a run that Biohub's rejection of the API token ended. The Viewer that started it, which has a
# window to ask in, asks for a replacement and runs the structures not yet folded again.
EXIT_AUTHENTICATION = 3

# The longest sequence one fold request may carry: the 768 tokens Biohub's README documents for its Sync API.
# That is where the number comes from; it has not been confirmed by a call, and the SDK does not check it.
FOLD_MAX_RESIDUES = 768
# Seconds one fold request may take before it is given up (the SDK class's own default is 120).
FOLD_REQUEST_TIMEOUT_SECONDS = 300
# A server that answers one of these did not process the request: it is sent again, after these waits.
TRANSIENT_STATUSES = frozenset({502, 503, 504})
TRANSIENT_RETRY_WAITS = (2.0, 6.0)
# Times a request is sent again when Biohub answers 429 with words that say neither a per-minute limit nor a
# credit limit: not waited for as long as a per-minute one is.
UNRECOGNISED_429_RESENDS = 3

# Words of a 429 reply (lower case). A credit or a longer-than-a-minute limit does not clear in time to wait
# for it; one per minute does.
_QUOTA_WORDS = re.compile(r"credit|daily|monthly|hourly|weekly|last (?:hour|day|week|month)")
_MINUTE_WORDS = re.compile(r"last minute|per minute|too many requests|rate limit")
_ERROR_PREFIX = re.compile(r"^Failure in fold:\s*")


class CreditLimitError(RuntimeError):
    """Biohub refuses to fold more because a credit or other quota limit is reached; str() is its own text."""


class StructureRefused(RuntimeError):
    """One structure is not sent or cannot be folded; str() is the plain reason."""


def server_text(error_message):
    """What the server said in an ESMProteinError's message, without the SDK's own "Failure in fold:" prefix."""
    return _ERROR_PREFIX.sub("", str(error_message)).strip()


def classify_rate_limit(error_message):
    """"quota", "minute" or "unknown": what a 429 reply's text says its limit is."""
    text = str(error_message).lower()
    if _QUOTA_WORDS.search(text):
        return "quota"
    if _MINUTE_WORDS.search(text):
        return "minute"
    return "unknown"


def sanitize_filename(name):
    return re.sub(r"[^a-zA-Z0-9_\-\.]", "_", name)


def prediction_filename(rec_id, model_suffix=None):
    """Return the PDB filename a record is written to."""
    suffix = f"_{sanitize_filename(model_suffix)}" if model_suffix else ""
    return f"{sanitize_filename(rec_id)}{suffix}.pdb"


# Per-residue data (what the Viewer computed from its alignment) is written beside a
# structure, as <pdb stem>.residues.json. The Mol* page reads it from there.
RESIDUE_DATA_FORMAT = "emapssn-residue-data"
RESIDUE_DATA_VERSION = 1
RESIDUE_DATA_SUFFIX = ".residues.json"
# ESM's PDB writer names the chain A and numbers the residues from 1.
DEFAULT_CHAIN = "A"
DEFAULT_FIRST_RESIDUE = 1


def residue_data_filename(pdb_filename):
    """The residue-data file beside a PDB: ``XP_1.pdb`` gives ``XP_1.residues.json``."""
    stem, extension = os.path.splitext(pdb_filename)
    return (stem if extension.lower() == ".pdb" else pdb_filename) + RESIDUE_DATA_SUFFIX


def pdb_residue_numbering(pdb_text, length):
    """The (chain, first residue number) of the ``length`` residues a PDB holds.

    The residues must be one chain, numbered consecutively without insertion
    codes, or ValueError says why they are not (a value in the file would then
    point at the wrong residue). A text with no atoms at all gets the numbering
    ESM writes.
    """
    residues = []
    for line in pdb_text.splitlines():
        if line.startswith("ATOM  "):
            residue = (line[21], line[22:27])
            if not residues or residues[-1] != residue:
                residues.append(residue)
    if not residues:
        return DEFAULT_CHAIN, DEFAULT_FIRST_RESIDUE
    chains = {chain for chain, _ in residues}
    if len(chains) != 1:
        raise ValueError(f"the structure has {len(chains)} chains")
    try:
        numbers = [int(number) for _, number in residues]
    except ValueError:
        raise ValueError("the structure's residue numbers have insertion codes") from None
    first = numbers[0]
    if numbers != list(range(first, first + length)):
        raise ValueError(f"the structure's {len(numbers)} numbered residues are not the {length} of the sequence")
    return chains.pop().strip() or DEFAULT_CHAIN, first


def checked_properties(properties, length):
    """(the properties that hold one value per residue, a message for each one dropped)."""
    kept, problems = {}, []
    for property_id, data in properties.items():
        values = data.get("values") if isinstance(data, dict) else None
        if not isinstance(values, list) or len(values) != length:
            held = len(values) if isinstance(values, list) else "no"
            problems.append(f"{property_id} has {held} values for {length} residues")
        else:
            kept[property_id] = data
    return kept, problems


def build_sidecar(structure, header, sequence, chain, first, properties):
    """The document of ``<pdb stem>.residues.json``.

    ``values[i]`` of each property belongs to residue i + 1 of ``sequence``,
    which is residue number ``first + i`` of ``chain`` in the structure.
    """
    return {
        "format": RESIDUE_DATA_FORMAT,
        "version": RESIDUE_DATA_VERSION,
        "structure": structure,
        "header": header,
        "sequence": sequence,
        "residue_numbering": {"chain": chain, "first": first},
        "properties": properties,
    }


def notify_server(node_id, pdb_filename, action_url=None, run=None):
    """Tell the Viewer at ``action_url`` about a new structure; no URL, no request.

    ``run`` is the id the Viewer gave this run (--run-id), so that it can tell which of its runs the structure is of.
    """
    if not action_url:
        return
    payload = {
        "action": "structure_folded",
        "node_id": node_id,
        "pdb_filename": pdb_filename,
    }
    if run:
        payload["run"] = run
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        action_url,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=NOTIFY_TIMEOUT_SECONDS):
            pass
    except Exception as error:
        print(f"Warning: Could not notify main visualizer server: {error}")


_job_notice_failed = False


def notify_job(event, action_url=None, **fields):
    """Tell the Viewer at ``action_url`` how the run is going, for the Fold View page; no URL, no request.

    ``event`` is "started", "progress", "structure_failed", "failed" or
    "finished"; ``fields`` are what the page shows of it (total, index, name,
    reason, log, succeeded). The page works without any of it, so a Viewer that
    cannot be reached costs one warning, not one for each event.
    """
    global _job_notice_failed
    if not action_url:
        return
    payload = {"action": "esmfold_job", "event": event, **fields}
    request = urllib.request.Request(
        action_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=NOTIFY_TIMEOUT_SECONDS):
            pass
    except Exception as error:
        if not _job_notice_failed:
            _job_notice_failed = True
            print(f"Warning: Could not report progress to the main visualizer server: {error}")


def _replace_file(source, target, attempts=10):
    """Move ``source`` over ``target``, waiting for readers to let go of it: ``attempts`` tries, 0.2 s apart.

    Windows refuses to replace a file while another process has it open
    without delete sharing, which Python's ``open`` never grants. The readers
    here (the Viewer's web server serving a PDB, its WorkerTracker or an
    external monitor polling the status file) release it quickly. The wait is
    replace_file's, with the pauses this caller asks for.
    """
    replace_file(source, target, delays=(0.2,) * (attempts - 1))


_portal_path = None
_portal_noninteractive = False
_portal_state = {}

# The Viewer's WorkerTracker reports the job's result only once it reads one of
# these, so they wait longer for readers to close the status file (about 10 s)
# than a progress update (about 2 s), which the next update repeats anyway.
PORTAL_FINAL_STATUSES = frozenset({'succeeded', 'failed', 'cancelled'})
PORTAL_PROGRESS_ATTEMPTS = 10
PORTAL_FINAL_ATTEMPTS = 50


def portal_event(status, message=None, **result):
    if not _portal_path:
        return
    import psutil
    if _portal_state.get('status') == 'cancelled':
        return
    _portal_state.update(pid=os.getpid(), created=psutil.Process().create_time(), status=status)
    if message is not None:
        _portal_state['message'] = message
    if result:
        _portal_state.setdefault('result', {}).update(result)
    temporary = _portal_path + '.partial'
    attempts = PORTAL_FINAL_ATTEMPTS if status in PORTAL_FINAL_STATUSES else PORTAL_PROGRESS_ATTEMPTS
    try:
        with open(temporary, 'w', encoding='utf-8') as handle:
            json.dump(_portal_state, handle)
        _replace_file(temporary, _portal_path, attempts)
    except OSError as error:
        # The status file only reports on the run: failing to write it must not
        # fail a structure that is already saved. _portal_state is cumulative,
        # so the next event's write also carries this one.
        print(f"Warning: Could not update the worker status file ({status}): {error}")
        try:
            os.remove(temporary)
        except OSError:
            pass


def can_ask():
    """Whether anyone can be asked something: not under --noninteractive, and the input is a terminal.

    The Viewer starts the worker with no window and no input, and says --noninteractive; run by hand from
    a terminal, it still pauses and prompts. Without a terminal it never waits for input that cannot come.
    """
    if _portal_noninteractive:
        return False
    try:
        return bool(sys.stdin) and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


@contextlib.contextmanager
def never_ask():
    """Within the block nothing is asked of anyone, whatever the input is: a caller that is no Viewer (a tool run by a person or an agent) says so.

    A Biohub token that is rejected ends the run with BiohubAuthenticationError, as under --noninteractive,
    instead of prompting in the terminal.
    """
    global _portal_noninteractive
    previous = _portal_noninteractive
    _portal_noninteractive = True
    try:
        yield
    finally:
        _portal_noninteractive = previous


def portal_pause(message):
    if can_ask():
        input(message)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Run local ESM3 structure prediction, or Biohub-backed ESMFold 2 structure prediction."
    )
    parser.add_argument("input_json_path")
    parser.add_argument(
        "structures_dir",
        nargs="?",
        default=os.path.join("Cache_Files", "Structures"),
    )
    parser.add_argument("device", nargs="?", default=None)
    parser.add_argument(
        "--mode",
        choices=("local", "large"),
        default="local",
        help="local ESM3 1.4B, or remote Biohub ESMFold 2",
    )
    parser.add_argument(
        "--fold-model",
        default=None,
        help="the Biohub fold model to use (large mode) instead of the saved settings' FOLD_MODEL; "
        "the Viewer says which it reserved the structure files' names for",
    )
    parser.add_argument(
        "--action-url",
        default=None,
        help="Viewer instance endpoint that receives structure-folded notifications; "
        "when omitted, no Viewer is notified",
    )
    parser.add_argument("--portal-status", default=None)
    parser.add_argument("--noninteractive", action="store_true")
    parser.add_argument(
        "--run-id",
        default=None,
        help="the id the Viewer gave this run: every event the worker posts carries it",
    )
    parser.add_argument(
        "--delete-input",
        action="store_true",
        help="delete input_json_path after reading it (for a private temporary file)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="keep an existing PDB for a record instead of predicting it again",
    )
    return parser.parse_args(argv)


def _terminal_token_prompt(replacement=False):
    if not can_ask():
        raise RuntimeError("Biohub credentials require terminal input; configure credentials before headless execution.")
    portal_event("awaiting_user_input", "Enter Biohub credentials in the worker terminal")
    action = "Replacement" if replacement else "Biohub"
    try:
        token = getpass.getpass(
            f"{action} API token (input hidden; press Enter to cancel): "
        )
        portal_event("running", "Credential prompt completed")
        if not token:
            portal_event("cancelled", "Credential entry cancelled")
        return token
    except (EOFError, KeyboardInterrupt):
        portal_event("cancelled", "Credential entry cancelled")
        return None


def _load_nodes(input_json_path, delete=False):
    try:
        with open(input_json_path, "r", encoding="utf-8") as handle:
            nodes_to_fold = json.load(handle)
    finally:
        # Only a caller that hands over a private file (the Viewer's esmfold
        # command passes --delete-input) gives up ownership of it.
        if delete:
            try:
                os.remove(input_json_path)
            except OSError:
                pass
    if not isinstance(nodes_to_fold, list):
        raise ValueError("The ESMFold input JSON must contain a list of node records.")
    return nodes_to_fold


def download_progress_class(report):
    """A tqdm class for huggingface_hub's snapshot_download: it draws nothing and calls report(percent).

    The percent is that of the bytes of the weights fetched so far, never going back
    (the total grows as the files start), at most twice a second and each whole percent once.
    """
    import time
    from tqdm.auto import tqdm

    state = {"percent": -1, "time": 0.0}

    class Progress(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)  # huggingface_hub names its bars for its own class
            super().__init__(*args, **kwargs)

        def display(self, msg=None, pos=None):
            total = self.total
            if self.unit != "B" or not total:
                return
            percent = int(100 * min(self.n, total) / total)
            moment = time.monotonic()
            if percent > state["percent"] and (percent >= 100 or moment - state["time"] >= 0.5):
                state["percent"], state["time"] = percent, moment
                report(percent)

    return Progress


def _gated_error(error):
    """Whether error is Hugging Face refusing access to the weights: not logged in, or the terms not accepted."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return type(error).__name__ in {"GatedRepoError", "RepositoryNotFoundError"} or status in {401, 403}


def _use_float32(model):
    """Make model, and the parts esm loads on first use, float32. Returns model."""
    model.float()
    for name in ("structure_encoder_fn", "structure_decoder_fn", "function_decoder_fn"):
        loader = getattr(model, name, None)
        if loader is not None:
            setattr(model, name, lambda device, loader=loader: loader(device).float())
    # A part that was already loaded is converted too.
    for name in ("_structure_encoder", "_structure_decoder", "_function_decoder"):
        part = getattr(model, name, None)
        if part is not None:
            part.float()
    return model


def _load_local_model(device, job_event=None):
    import torch
    import esm.pretrained
    from esm.utils.constants.esm3 import data_root as package_data_root
    from huggingface_hub import snapshot_download
    from pathlib import Path

    def custom_data_root(model_type: str):
        # Only ESM3 is loaded here. Its weights are looked up in the local cache
        # first, so a machine that already has them never needs the network;
        # any other model keeps esm's own repository mapping.
        if not model_type.startswith("esm3"):
            return package_data_root(model_type)
        try:
            return Path(
                snapshot_download(
                    repo_id="biohub/esm3-sm-open-v1",
                    local_files_only=True,
                )
            )
        except Exception:
            print(
                "Model weights not found in local cache. Downloading/resolving "
                "MIT-licensed ESM3 1.4B model weights "
                "(biohub/esm3-sm-open-v1)..."
            )
            options = {}
            if job_event is not None:
                options["tqdm_class"] = download_progress_class(lambda percent: job_event("downloading", percent=percent))
            try:
                return Path(snapshot_download(repo_id="biohub/esm3-sm-open-v1", **options))
            except Exception as error:
                if not _gated_error(error):
                    raise
                raise RuntimeError(
                    "Hugging Face refused access to the ESM3 weights (biohub/esm3-sm-open-v1). Accept the "
                    "model's terms on its Hugging Face page and log in (hf auth login), or fold with esmfold large."
                ) from error

    esm.pretrained.data_root = custom_data_root
    from esm.models.esm3 import ESM3

    print("Loading local MIT-licensed ESM3 1.4B model (biohub/esm3-sm-open-v1)...")
    device = torch.device(device)
    if device.type == "cuda":
        return ESM3.from_pretrained("esm3_sm_open_v1").to(device)
    # Off CUDA the weights stay in float32: esm keeps them as bfloat16, and only
    # its CUDA path turns on the bfloat16 autocast that makes that work.
    model = ESM3.from_pretrained("esm3_sm_open_v1", device=torch.device("cpu"))
    return _use_float32(model).to(device)


def _load_large_client(prompt_callback=None, model=None):
    """(the Biohub ESMFold 2 client, the settings with their defaults filled in).

    ``model`` names the fold model instead of the saved settings' FOLD_MODEL (the Viewer says which it
    reserved file names for). The client is not created through esm.sdk.esmfold2_client, whose default model
    is the fast one and whose request timeout is none.
    """
    from esm.sdk.forge import SequenceStructureForgeInferenceClient

    callback = prompt_callback or (lambda: _terminal_token_prompt(False))
    settings = Biohub_API.load_api_settings(prompt_callback=callback)
    if model:
        settings["FOLD_MODEL"] = Biohub_API.validate_api_settings(
            {"ESM_API_TOKEN": settings["ESM_API_TOKEN"], "FOLD_MODEL": model}
        )["FOLD_MODEL"]
    print(
        f"Connecting to Biohub ESMFold 2 model {settings['FOLD_MODEL']} at "
        f"{settings['ESM_API_URL']} ({settings['FOLD_PARALLEL_REQUESTS']} request(s) at a time)..."
    )
    client = SequenceStructureForgeInferenceClient(
        url=settings["ESM_API_URL"],
        model=settings["FOLD_MODEL"],
        token=settings["ESM_API_TOKEN"],
        request_timeout=FOLD_REQUEST_TIMEOUT_SECONDS,
    )
    # The SDK makes its HTTP client on first use; make it here, once, before several threads use it.
    getattr(client, "client", None)
    return client, settings


def _api_error_message(result, operation):
    code = getattr(result, "error_code", "unknown")
    detail = getattr(result, "error_msg", str(result))
    return f"Biohub {operation} error (code {code}): {detail}"


def _rate_limit_error(message):
    """The exception for a 429 reply whose text is ``message``.

    A credit (or longer-than-a-minute) limit is a CreditLimitError, which ends the run with the server's own
    text and is never sent again. A per-minute limit is a RateLimitedError: the request is sent again, and
    fewer requests go at once. A text that says neither is sent again only UNRECOGNISED_429_RESENDS times.
    """
    from tools.tool_helpers.Remote_Requests import RateLimitedError

    text = server_text(message)
    kind = classify_rate_limit(message)
    if kind == "quota":
        return CreditLimitError(text)
    error = RateLimitedError(text)
    if kind == "unknown":
        error.max_resends = UNRECOGNISED_429_RESENDS
    return error


def _prepare_plddt(protein):
    """Make ``protein``'s pLDDT the 0 to 1 values ``to_pdb_string`` scales to a B-factor of 0 to 100.

    A missing value (NaN) becomes 0. Values above 1.5 are taken as already 0 to 100 and divided by 100: a second
    factor of 100 overflows the PDB's temperature-factor column. Whether Biohub's ESMFold 2 ever answers either is
    not known without a call; each case is said in the log. Anything that cannot be read is left as it is.
    """
    plddt = getattr(protein, "plddt", None)
    if plddt is None:
        return
    try:
        import torch

        values = torch.as_tensor(plddt, dtype=torch.float32)
        missing = torch.isnan(values)
        changed = False
        if bool(missing.any()):
            values = torch.where(missing, torch.zeros_like(values), values)
            print(f"Warning: {int(missing.sum())} residue(s) have no pLDDT in Biohub's reply; they are saved as 0.")
            changed = True
        finite = values[torch.isfinite(values)]
        if finite.numel() and float(finite.max()) > 1.5:
            values = values / 100.0
            print("Note: Biohub's pLDDT values are on a scale of 0 to 100; they are divided by 100 before the PDB is written.")
            changed = True
        if changed:
            protein.plddt = values
    except (ImportError, TypeError, ValueError, RuntimeError):
        return


def _fold_remote(client, sequence, sleep=time.sleep):
    """Fold one sequence through Biohub; return the PDB text. Runs in a worker thread, and touches nothing shared.

    The SDK's own retry is switched off (inside this thread: a ContextVar set elsewhere is not seen here) so that
    the answer is classified here:
    - a sequence longer than FOLD_MAX_RESIDUES is refused before anything is sent (StructureRefused);
    - HTTP 401/403: Biohub_API.BiohubAuthenticationError (the run ends, see run_predictions);
    - HTTP 429: _rate_limit_error (a CreditLimitError ends the run; a RateLimitedError is sent again);
    - HTTP 502/503/504: the request was not processed; sent again after TRANSIENT_RETRY_WAITS, then a failure;
    - anything else: a failure of this structure with the server's own text, not sent again.
    """
    from esm.sdk.api import ESMProteinError
    from esm.sdk.retry import skip_retries_var

    skip_retries_var.set(True)
    if len(sequence) > FOLD_MAX_RESIDUES:
        raise StructureRefused(
            f"The sequence has {len(sequence)} residues, more than the {FOLD_MAX_RESIDUES} residues Biohub documents "
            "for one fold request; nothing was sent."
        )
    waits = iter(TRANSIENT_RETRY_WAITS)
    while True:
        result = client.fold(sequence)
        if not isinstance(result, ESMProteinError):
            break
        code = getattr(result, "error_code", None)
        message = getattr(result, "error_msg", str(result))
        status = Biohub_API.authentication_status(result)
        if status is not None:
            raise Biohub_API.BiohubAuthenticationError(status, "Biohub rejected the API token.")
        if code == 429:
            raise _rate_limit_error(message)
        if code in TRANSIENT_STATUSES:
            wait = next(waits, None)
            if wait is not None:
                sleep(wait)
                continue
        text = server_text(message)
        if code == 500 and text.startswith("Failed to submit request") and text.endswith(":"):
            text += f" no answer within {FOLD_REQUEST_TIMEOUT_SECONDS} s, or the connection failed"
        raise RuntimeError(f"Biohub fold error (code {code}): {text}")
    _prepare_plddt(result)
    return result.to_pdb_string()


def _publish_text(path, text):
    """Write ``text`` to ``path`` as a whole file or not at all.

    The text goes to ``<path>.<pid>.partial`` first, which is renamed into place,
    so an interrupted run never leaves a truncated file (a later --skip-existing
    run would keep a truncated PDB). The Viewer's `esmfold stop` deletes the
    ``*.<pid>.partial`` files of a worker it ended. A reader, or a virus scan or
    sync client that opened the file just written, may hold it for a moment:
    replace_file waits for it, and remove_partial leaves a partial file that
    stays held to be deleted when this worker ends.
    """
    partial_path = f"{path}.{os.getpid()}.partial"
    try:
        with open(partial_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        replace_file(partial_path, path)
    finally:
        remove_partial(partial_path)


def _write_prediction(output_protein, rec_id, structures_dir, model_suffix=None):
    # ESMProtein.plddt is on a 0-1 scale and to_pdb_string() already applies
    # esm's PLDDT_B_FACTOR_SCALE (100.0) when it builds the atom array. Do not
    # pre-scale here: a second factor of 100 overflows the 6-column PDB
    # temperature-factor field and biotite rejects the structure.
    return _write_pdb_text(output_protein.to_pdb_string(), rec_id, structures_dir, model_suffix)


def _write_pdb_text(pdb_content, rec_id, structures_dir, model_suffix=None):
    """Write the PDB text of a structure to its file, whole or not at all; return (file name, path)."""
    pdb_filename = prediction_filename(rec_id, model_suffix)
    pdb_path = os.path.join(structures_dir, pdb_filename)
    _publish_text(pdb_path, pdb_content)
    return pdb_filename, pdb_path


def _write_residue_data(structures_dir, pdb_filename, rec_id, sequence, extra):
    """Write the per-residue data beside the PDB ``pdb_filename``; return the file's name, or None.

    ``extra`` is the third item of the node's record: ``{"header": ..., "properties": {...}}``.
    Nothing is written when it holds no usable property. The structure is read
    back from disk for its residue numbering, so a kept structure from an older
    run whose residues are not these (another sequence under the same name) gets
    no file instead of one that points at the wrong residues. A failure only
    costs this file: the structure itself is saved already.
    """
    properties = extra.get("properties") if isinstance(extra, dict) else None
    if not isinstance(properties, dict) or not properties:
        return None
    properties, problems = checked_properties(properties, len(sequence))
    for problem in problems:
        print(f"Warning: Dropped a residue-data property for {rec_id}: {problem}.")
    if not properties:
        return None
    sidecar_filename = residue_data_filename(pdb_filename)
    try:
        with open(os.path.join(structures_dir, pdb_filename), encoding="utf-8") as handle:
            chain, first = pdb_residue_numbering(handle.read(), len(sequence))
        document = build_sidecar(
            pdb_filename, extra.get("header") or rec_id, sequence, chain, first, properties
        )
        _publish_text(
            os.path.join(structures_dir, sidecar_filename),
            json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        )
    except (OSError, ValueError, TypeError) as error:
        print(f"Warning: Could not write the residue data for {rec_id}: {error}")
        return None
    return sidecar_filename


def _allow_mps_fallback(platform_name=None):
    """On macOS let operations MPS lacks run on the CPU.

    PyTorch reads PYTORCH_ENABLE_MPS_FALLBACK when it loads, so this must run
    before the process's first torch import. It is harmless on the CPU, so it
    is set whatever device is chosen; a value the user already set is kept.
    """
    if (platform_name or sys.platform) == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def run_predictions(
    nodes_to_fold,
    structures_dir,
    *,
    mode,
    target_device=None,
    token_prompt=None,
    notifier=notify_server,
    skip_existing=False,
    residue_data_saved=None,
    job_event=None,
    fold_model=None,
):
    """Fold each [rec_id, sequence] or [rec_id, sequence, extra]; return (completed, errors_occurred).

    ``mode`` "local" folds with the ESM3 open model on this computer, one structure at a time. Mode "large"
    folds through Biohub with ESMFold 2 (the saved settings' FOLD_MODEL, or ``fold_model``), keeping up to
    FOLD_PARALLEL_REQUESTS requests in flight. Only the calling thread writes files, tells ``notifier`` and
    ``job_event``, and keeps the counts; the worker threads only send a request (_fold_remote). A rejected API
    token ends the run with Biohub_API.BiohubAuthenticationError, after the requests in flight were saved, and a
    credit limit with CreditLimitError, which holds Biohub's own words.

    ``job_event(event, **fields)``, if given, is told "progress" (index,
    total, name) for the first structure not yet finished (before it is folded, and again when it is
    finished and another is the first) and "structure_failed"
    (name, reason) for one that fails: what the Fold View page shows of a run.

    ``extra`` is what the Viewer computed for the node from its alignment,
    ``{"header": ..., "properties": {...}}``: it is written beside the PDB as
    ``<pdb stem>.residues.json`` (see _write_residue_data) before ``notifier`` is
    told, so the page finds it when it loads the structure. Without ``extra``
    nothing is written, and an older file is left as it is.

    Records kept because their PDB already exists (``skip_existing``) count
    as completed but are not passed to ``notifier``; their residue data is still
    written, since the alignment behind it may have changed since the structure
    was folded. ``residue_data_saved(path)`` is called with each residue-data
    file saved (after ``notifier`` for a structure just folded).
    """
    # Before the first import that can load torch: esm.sdk.api does.
    _allow_mps_fallback()
    Torch_Environment.keep_builtin_kernels()
    from esm.sdk.api import ESMProtein, ESMProteinError, GenerationConfig

    os.makedirs(structures_dir, exist_ok=True)
    model = None
    close_model = False
    settings = None

    if mode == "large":
        print("Using remote Biohub inference; local CPU/GPU selection is not applicable.")
        model, settings = _load_large_client(token_prompt, fold_model)
        model_suffix = settings["FOLD_MODEL"]
        close_model = True
    else:
        import torch

        device = torch.device(
            target_device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"Using device: {device}")
        model = _load_local_model(device, job_event)
        model_suffix = None

    # What the run has done so far; only this thread changes it.
    counts = {"folded": 0, "skipped": 0, "refreshed": 0, "errors": False}
    total = len(nodes_to_fold)
    claimed_names = {}

    def plan(index, node_record):
        """The record to fold as (rec_id, sequence, extra, pdb_filename, pdb_path), or None when it is not folded now.

        A record that is invalid, or whose structure is kept (``skip_existing``), is dealt with here.
        """
        try:
            if not isinstance(node_record, (list, tuple)) or len(node_record) not in (2, 3):
                raise ValueError(node_record)
            rec_id, sequence = node_record[:2]
            extra = node_record[2] if len(node_record) == 3 else None
        except (TypeError, ValueError):
            print(f"Error: Invalid node record at position {index}: {node_record!r}")
            counts["errors"] = True
            return None
        if extra is not None and not isinstance(extra, dict):
            print(f"Warning: Ignoring the residue data of {rec_id}: it is not a JSON object.")
            extra = None

        pdb_filename = prediction_filename(rec_id, model_suffix)
        pdb_path = os.path.join(structures_dir, pdb_filename)
        first_claim = claimed_names.setdefault(pdb_filename, rec_id)
        if first_claim != rec_id:
            print(f"Warning: {rec_id!r} and {first_claim!r} both map to {pdb_filename}; "
                  "only one structure can be kept under that name.")
        if skip_existing and os.path.exists(pdb_path):
            print(f"\n[{index}/{total}] Keeping existing structure for {rec_id}: {pdb_path}")
            sidecar = _write_residue_data(structures_dir, pdb_filename, rec_id, sequence, extra)
            if sidecar:
                print(f"Refreshed the residue data of the kept structure from the alignment now loaded: {sidecar}")
                counts["refreshed"] += 1
                if residue_data_saved is not None:
                    residue_data_saved(os.path.join(structures_dir, sidecar))
            counts["skipped"] += 1
            return None
        return rec_id, sequence, extra, pdb_filename, pdb_path

    def save(rec_id, sequence, extra, pdb_path, write):
        """Write a folded structure (``write()`` returns its file name and path), its residue data, and tell the Viewer."""
        if os.path.exists(pdb_path):
            print(f"Warning: replacing existing structure {pdb_path}")
        pdb_filename, pdb_path = write()
        print(f"Saved predicted structure to: {pdb_path}")
        # Before the Viewer is told, so the page finds the file when it loads the structure.
        sidecar = _write_residue_data(structures_dir, pdb_filename, rec_id, sequence, extra)
        if sidecar:
            print(f"Saved residue data to: {os.path.join(structures_dir, sidecar)}")
        notifier(rec_id, pdb_filename)
        if sidecar and residue_data_saved is not None:
            residue_data_saved(os.path.join(structures_dir, sidecar))
        counts["folded"] += 1

    def fail(rec_id, error):
        print(f"Error folding sequence {rec_id}: {error}")
        counts["errors"] = True
        if job_event is not None:
            job_event("structure_failed", name=str(rec_id), reason=str(error))

    try:
        if mode == "large":
            _fold_through_biohub(
                [(index, plan(index, record)) for index, record in enumerate(nodes_to_fold, 1)],
                model, settings, model_suffix, structures_dir, total, save, fail, job_event,
            )
        else:
            for index, node_record in enumerate(nodes_to_fold, 1):
                item = plan(index, node_record)
                if item is None:
                    continue
                rec_id, sequence, extra, _pdb_filename, pdb_path = item
                print(f"\n[{index}/{total}] Folding sequence: {rec_id} ({len(sequence)} aa)...")
                if job_event is not None:
                    job_event("progress", index=index, total=total, name=str(rec_id))
                try:
                    protein = ESMProtein(sequence=sequence)
                    generation_config = GenerationConfig(track="structure", num_steps=8)
                    output_protein = model.generate(protein, generation_config)
                    if isinstance(output_protein, ESMProteinError):
                        raise RuntimeError(_api_error_message(output_protein, "generation"))
                    save(rec_id, sequence, extra, pdb_path,
                         lambda output=output_protein, name=rec_id: _write_prediction(
                             output, name, structures_dir, model_suffix=model_suffix))
                except Exception as error:
                    fail(rec_id, error)
        if counts["skipped"]:
            print(f"\nKept {counts['skipped']} existing structure(s) without predicting them again.")
            if counts["refreshed"]:
                print(f"Refreshed the residue data of {counts['refreshed']} of them.")
    finally:
        if close_model and model is not None:
            try:
                model.close()
            except Exception as error:
                print(f"Warning: Could not close the Biohub API client cleanly: {error}")

    return counts["folded"] + counts["skipped"], counts["errors"]


def _explicit_settings(settings):
    """``settings`` (defaults filled in) as the file holds it: only the FOLD_* settings that are not defaults."""
    explicit = {"ESM_API_TOKEN": settings["ESM_API_TOKEN"], "ESM_API_URL": settings["ESM_API_URL"]}
    if settings["FOLD_MODEL"] != Biohub_API.DEFAULT_FOLD_MODEL:
        explicit["FOLD_MODEL"] = settings["FOLD_MODEL"]
    if settings["FOLD_PARALLEL_REQUESTS"] != Biohub_API.DEFAULT_FOLD_PARALLEL_REQUESTS:
        explicit["FOLD_PARALLEL_REQUESTS"] = settings["FOLD_PARALLEL_REQUESTS"]
    return explicit


def _fold_through_biohub(planned, client, settings, model_suffix, structures_dir, total, save, fail, job_event):
    """Fold the planned records through Biohub, several requests at once; the calling thread does all the rest.

    ``planned`` is [(position, plan or None)]: the plan is what ``plan`` of run_predictions returned. Each result
    is written as it arrives (the structures are independent files). The structure the page names in its progress
    event is the first one not finished, so with one request at a time it is the one being folded.

    A rejected token or a credit limit ends the run once the requests in flight were saved. In a terminal a
    rejected token is asked for once, and the structures not finished are sent again; where no one can be asked
    (the Viewer's worker, a tool) the error goes on.
    """
    from tools.tool_helpers.Remote_Requests import notify, run_as_completed

    items = [(position,) + plan for position, plan in planned if plan is not None]
    if not items:
        return
    unfinished = {item[0] for item in items}
    by_position = {item[0]: item for item in items}
    shown = {"position": None}

    def show_progress():
        if job_event is None or not unfinished:
            return
        position = min(unfinished)
        if position != shown["position"]:
            shown["position"] = position
            job_event("progress", index=position, total=total, name=str(by_position[position][1]))

    def on_start(_index, item):
        position, rec_id, sequence = item[0], item[1], item[2]
        print(f"\n[{position}/{total}] Folding sequence: {rec_id} ({len(sequence)} aa)...")
        show_progress()

    def consume(_index, item, pdb_text, error):
        position, rec_id, sequence, extra, _pdb_filename, pdb_path = item
        unfinished.discard(position)
        if error is None:
            try:
                save(rec_id, sequence, extra, pdb_path,
                     lambda: _write_pdb_text(pdb_text, rec_id, structures_dir, model_suffix))
            except Exception as write_error:
                fail(rec_id, write_error)
        else:
            fail(rec_id, error)
        show_progress()

    def work(item):
        return _fold_remote(client, item[2])

    pending = items
    replaced = False
    while True:
        try:
            run_as_completed(
                pending, work, consume,
                max_in_flight=settings["FOLD_PARALLEL_REQUESTS"],
                fatal=(Biohub_API.BiohubAuthenticationError, CreditLimitError),
                on_start=on_start,
                report=lambda text: notify(f"Note: {text}"),
            )
            return
        except Biohub_API.BiohubAuthenticationError:
            if replaced or not can_ask():
                raise
            replaced = True
            print("Biohub rejected the saved API token. Enter a replacement to retry once.")
            refreshed = Biohub_API.refresh_api_token(
                _explicit_settings(settings), lambda: _terminal_token_prompt(True)
            )
            settings = {**settings, "ESM_API_TOKEN": refreshed["ESM_API_TOKEN"]}
            Biohub_API.update_client_token(client, refreshed["ESM_API_TOKEN"])
            pending = [item for item in items if item[0] in unfinished]
            if not pending:
                return


def main(argv=None):
    global _portal_path, _portal_noninteractive, _portal_state
    arguments = parse_arguments(argv)
    _portal_path = arguments.portal_status
    _portal_noninteractive = arguments.noninteractive
    _portal_state = {"artifacts": []}
    if _portal_path:
        import sys
        class WorkerOutput:
            def __init__(self, stream, name):
                self.stream = stream
                self.path = _portal_path + '.' + name
            def write(self, text):
                with open(self.path, 'ab') as handle:
                    handle.write(text.encode('utf-8', errors='replace'))
                return self.stream.write(text)
            def flush(self): return self.stream.flush()
            def __getattr__(self, name): return getattr(self.stream, name)
        sys.stdout = WorkerOutput(sys.stdout, 'stdout')
        sys.stderr = WorkerOutput(sys.stderr, 'stderr')
    portal_event("running", "Worker started")
    os.makedirs(arguments.structures_dir, exist_ok=True)

    def job_event(event, **fields):
        if arguments.run_id:
            fields["run"] = arguments.run_id
        notify_job(event, arguments.action_url, **fields)

    # Where the worker's output of this run is kept, when it is kept (the Viewer's terminal shows it otherwise).
    log_path = _portal_path + '.stdout' if _portal_path else None

    try:
        nodes_to_fold = _load_nodes(arguments.input_json_path, delete=arguments.delete_input)
    except Exception as error:
        print(f"Error reading input JSON {arguments.input_json_path}: {error}")
        job_event("failed", reason=str(error), log=log_path)
        portal_event("failed", str(error))
        portal_pause("\nError occurred. Press Enter to close this window...")
        return 1

    if not nodes_to_fold:
        print("No nodes to fold found in input JSON.")
        portal_event("succeeded", "No nodes to fold", succeeded=0, total=0)
        job_event("finished", succeeded=0, total=0, failed=False)
        return 0

    job_event("started", total=len(nodes_to_fold), names=[
        str(record[0]) if isinstance(record, (list, tuple)) and record else "?" for record in nodes_to_fold[:50]])

    import warnings

    warnings.filterwarnings("ignore", category=UserWarning, module="esm")
    try:
        folded = []

        def notifier(node_id, pdb_filename):
            if arguments.run_id:
                notify_server(node_id, pdb_filename, arguments.action_url, run=arguments.run_id)
            else:
                notify_server(node_id, pdb_filename, arguments.action_url)
            folded.append(node_id)
            _portal_state['artifacts'].append(os.path.abspath(os.path.join(arguments.structures_dir, pdb_filename)))
            portal_event('running', f'Folded {node_id}', succeeded=len(folded), total=len(nodes_to_fold))

        def residue_data_saved(path):
            # An artifact too, listed after its structure and reported at once, so that a worker
            # stopped before its next update has still told what it saved.
            _portal_state['artifacts'].append(os.path.abspath(path))
            portal_event(
                'running', f'Saved per-residue data {os.path.basename(path)}',
                succeeded=len(folded), total=len(nodes_to_fold),
            )

        folded_count, errors_occurred = run_predictions(
            nodes_to_fold,
            arguments.structures_dir,
            mode=arguments.mode,
            target_device=arguments.device,
            notifier=notifier,
            skip_existing=arguments.skip_existing,
            residue_data_saved=residue_data_saved,
            job_event=job_event,
            fold_model=arguments.fold_model,
        )
    except CreditLimitError as error:
        # Biohub's own words, and what is kept: the structures folded so far were saved and reported already.
        reason = (
            f"Biohub stopped folding: {error} {len(folded)} of {len(nodes_to_fold)} structure(s) were folded in this "
            "run and are kept. Run the command again after the limit is lifted: structures already saved are not "
            "folded again."
        )
        print(f"Error: {reason}")
        job_event("failed", reason=reason, log=log_path)
        portal_event("failed", reason)
        portal_pause("\nError occurred. Press Enter to close this window...")
        return 1
    except Biohub_API.BiohubAuthenticationError as error:
        # Not a failure: the structures folded so far are kept, and the Viewer may ask for a replacement token
        # and fold the rest. The status is one that waits for the user, so that it is not read as an end.
        print(f"Biohub rejected the API token (HTTP {error.error_code}); the structures already saved are kept.")
        job_event("authentication", status=error.error_code)
        portal_event("awaiting_user_input", "Biohub rejected the API token", authentication=error.error_code,
                     succeeded=len(folded), total=len(nodes_to_fold))
        return EXIT_AUTHENTICATION
    except Exception as error:
        label = "Error initializing ESM3 prediction" if arguments.mode == "local" else "Error"
        print(f"{label}: {error}")
        job_event("failed", reason=str(error), log=log_path)
        portal_event("failed", str(error))
        portal_pause("\nError occurred. Press Enter to close this window...")
        return 1

    print(
        f"\nSuccessfully completed {folded_count} / {len(nodes_to_fold)} "
        "structure prediction(s)."
    )
    if errors_occurred or folded_count < len(nodes_to_fold):
        job_event("finished", succeeded=folded_count, total=len(nodes_to_fold), failed=True, log=log_path)
        portal_event("failed", "One or more structures failed", succeeded=folded_count, total=len(nodes_to_fold))
        portal_pause("\nErrors occurred. Press Enter to close this window...")
        return 1
    residue_files = sum(path.endswith(RESIDUE_DATA_SUFFIX) for path in _portal_state["artifacts"])
    message = "Structure prediction completed"
    if residue_files:
        message += f"; per-residue data saved for {residue_files} structure(s)"
    job_event("finished", succeeded=folded_count, total=len(nodes_to_fold), failed=False)
    portal_event("succeeded", message, succeeded=folded_count, total=len(nodes_to_fold))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
