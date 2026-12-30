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

import base64
import collections
import http.server
import errno
import hashlib
import hmac
import socket
import threading
import time
import queue
import json
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit

from desktop.Theme_Colors import (
    DEFAULT_THEME_COLOR,
    THEME_COLORS,
    web_theme_css as _theme_colors_web_css,
)
from desktop.Viewer_Inspection import (
    INSPECTION_ACTIONS,
    ViewerInspectionError,
    ViewerInspectionService,
)
from web_ui.Page_Texts import translated_file
from web_ui.Plugin_Manager import ApiRequest, bundled_pages, match_api_route
from utilities.Localization import display_text, ui_translate as translate
from utilities.Viewer_Sessions import (
    SESSION_PROTOCOL_VERSION,
    VIEWER_BRIDGE_SECONDS,
    publish_viewer_session,
    remove_viewer_session,
)


def _configured_web_theme(settings=None, *, theme_key="THEME_COLOR"):
    """Read ``(theme_color, high_contrast)`` from app_settings.json without Qt."""
    if settings is None:
        try:
            from utilities.App_Settings import read_app_settings
            settings = read_app_settings()
        except Exception:
            settings = {}
    if not isinstance(settings, dict):
        settings = {}
    raw_color = settings.get(theme_key) or settings.get("THEME_COLOR")
    color = raw_color.strip().lower() if isinstance(raw_color, str) else DEFAULT_THEME_COLOR
    if color not in THEME_COLORS:
        color = DEFAULT_THEME_COLOR
    contrast = bool(settings.get("HIGH_CONTRAST", False))
    return color, contrast


def _qt_app_instance():
    """Return the active QCoreApplication/QApplication without importing PySide6."""
    qt_widgets = sys.modules.get("PySide6.QtWidgets")
    if qt_widgets is not None:
        app = qt_widgets.QApplication.instance()
        if app is not None:
            return app
    qt_core = sys.modules.get("PySide6.QtCore")
    if qt_core is not None:
        return qt_core.QCoreApplication.instance()
    return None


def configured_appearance_mode(settings=None):
    """Return saved APPEARANCE_MODE ('system', 'light', or 'dark') without importing PySide6."""
    desktop_app = sys.modules.get("desktop.Desktop_App")
    if desktop_app is not None and callable(getattr(desktop_app, "configured_appearance_mode", None)):
        return desktop_app.configured_appearance_mode(settings)
    if settings is None:
        try:
            from utilities.App_Settings import read_app_settings
            settings = read_app_settings()
        except Exception:
            settings = {}
    if isinstance(settings, dict):
        raw = settings.get("APPEARANCE_MODE")
        if isinstance(raw, str) and raw.strip().lower() in ("system", "light", "dark"):
            return raw.strip().lower()
    return "system"


def installed_language():
    """Return the active UI language code without importing PySide6."""
    desktop_app = sys.modules.get("desktop.Desktop_App")
    if desktop_app is not None and callable(getattr(desktop_app, "installed_language", None)):
        return desktop_app.installed_language()
    return None


def language_web_font_css(language, url_prefix):
    """Return bundled @font-face CSS for ``language`` without importing PySide6."""
    desktop_app = sys.modules.get("desktop.Desktop_App")
    if desktop_app is not None and callable(getattr(desktop_app, "language_web_font_css", None)):
        return desktop_app.language_web_font_css(language, url_prefix)
    return ""


def high_contrast():
    """Return whether high contrast mode is active without importing PySide6."""
    studio = sys.modules.get("desktop.Studio_Theme")
    if studio is not None and callable(getattr(studio, "high_contrast", None)):
        return bool(studio.high_contrast())
    _, contrast = _configured_web_theme()
    return bool(contrast)


def web_theme_css(color=None, high_contrast=None):
    """Return themed page CSS, delegating to Studio_Theme when loaded else Theme_Colors."""
    studio = sys.modules.get("desktop.Studio_Theme")
    if studio is not None and callable(getattr(studio, "web_theme_css", None)):
        return studio.web_theme_css(color=color, high_contrast=high_contrast)
    cfg_color, cfg_contrast = _configured_web_theme()
    return _theme_colors_web_css(
        cfg_color if color is None else color,
        high_contrast=cfg_contrast if high_contrast is None else bool(high_contrast),
    )


LOOPBACK_HOST = "127.0.0.1"
# Spellings a browser or a local tool may legitimately use to reach this
# server. A request naming anything else was pointed here by a DNS record
# the Viewer does not control, which is how a rebound name reads loopback
# data that is otherwise unreachable from the web.
LOOPBACK_HOST_NAMES = ("127.0.0.1", "localhost")
# /api/action reads its whole body into memory before parsing it, so it needs
# a bound -- but not the inspection endpoints' 64 KiB. The bundled pages post
# far more through here: agent.html sends base64 PNG attachments, and
# esmfold.html re-posts the entire Mol* session after every folded structure.
# The ceiling belongs to agent_images.validate_attachments, which accepts
# MAX_ATTACHMENTS data URLs of MAX_IMAGE_BYTES * 4 // 3 + 100 bytes each; a
# transport cap under that would reject messages the agent layer would then
# have accepted. tests/test_viewer_web_origin.py fails if the two drift apart.
MAX_ACTION_BYTES = 300 * 1024 * 1024
# How long show_session waits before reading whether the window got the foreground.
WINDOW_SETTLE_SECONDS = 0.4
# How often an action that arrived during a mouse gesture looks again whether the gesture has ended.
GESTURE_RETRY_MS = 20

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        try:
            import numpy as np
            if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.bool_):
                return bool(obj)
        except ImportError:
            pass
        return super().default(obj)

def _gesture_message(data):
    """(id, phase) of an action that belongs to a selection gesture a page drives, or None.

    Such an action carries ``"gesture": {"id": text, "phase": "update" | "alive" | "end" | "cancel"}``
    (desktop/Viewer_Selection_Gesture.py). Nothing here knows which page or which action it is.
    """
    gesture = data.get("gesture") if isinstance(data, dict) else None
    if not isinstance(gesture, dict):
        return None
    gesture_id, phase = gesture.get("id"), gesture.get("phase")
    if isinstance(gesture_id, str) and isinstance(phase, str):
        return gesture_id, phase
    return None


class HeadlessCommunicator:
    """Qt-free action dispatcher for headless/VR Viewers (serialized worker thread).

    Preserves the exact gesture-coalescing semantics of ``QtCommunicator`` so
    all bundled web plugins (``dca``, ``tree``, ``meta``, ``esmfold``,
    ``agent``) can post ``/api/action`` updates safely without a Qt event loop.
    """

    def __init__(self, viewer):
        self.viewer = viewer
        self._latest = {}
        self._latest_lock = threading.Lock()
        self._queue = queue.Queue()
        self._stopped = False
        self._thread = None

    def _ensure_worker(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._run,
                name="SSN-Headless-Web-Actions",
                daemon=True,
            )
            self._thread.start()

    def handle_action(self, data):
        if self._stopped:
            return
        message = _gesture_message(data)
        if message is not None:
            gesture_id, phase = message
            with self._latest_lock:
                if phase == "update":
                    waiting = gesture_id in self._latest
                    self._latest[gesture_id] = data
                    if waiting:
                        return
                elif phase in ("end", "cancel"):
                    self._latest.pop(gesture_id, None)
        self._ensure_worker()
        self._queue.put(data)

    def _resolve(self, data):
        message = _gesture_message(data)
        if message is not None and message[1] == "update":
            with self._latest_lock:
                return self._latest.pop(message[0], None)
        return data

    def _run(self):
        while not self._stopped:
            try:
                data = self._queue.get(timeout=0.5)
            except queue.Empty:
                if not getattr(self.viewer, "running", True):
                    return
                continue
            if data is None:
                return
            resolved = self._resolve(data)
            if resolved is None:
                continue
            lock = getattr(self.viewer, "_command_lock", None)
            try:
                if lock is not None:
                    with lock:
                        self._deliver(resolved)
                else:
                    self._deliver(resolved)
            except Exception as exc:
                print(f"Warning: Web action handler raised: {exc}")

    def _deliver(self, data):
        if hasattr(self.viewer, "handle_web_action"):
            self.viewer.handle_web_action(data)

    def stop(self):
        self._stopped = True
        self._queue.put(None)


class HeadlessInspectionBridge:
    """Qt-free inspection bridge for headless/VR Viewers."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.service = getattr(viewer, "viewer_inspection", None)
        if self.service is None:
            self.service = ViewerInspectionService(viewer)

    def _lock_for(self, method_name=None):
        if method_name == "command_action":
            return getattr(self.viewer, "_command_lock", None)
        return getattr(self.viewer, "_state_lock", None) or getattr(self.viewer, "_command_lock", None)

    def request(self, method_name, *, timeout=None, **arguments):
        lock = self._lock_for(method_name)
        if lock is not None:
            with lock:
                return getattr(self.service, method_name)(**arguments)
        return getattr(self.service, method_name)(**arguments)

    def call(self, callback, *, timeout=None):
        lock = self._lock_for()
        if lock is not None:
            with lock:
                return callback()
        return callback()


class _InspectionCall:
    def __init__(self, method_name, arguments, *, callback=None):
        self.method_name = method_name
        self.arguments = arguments
        self.callback = callback
        self.event = threading.Event()
        self.result = None
        self.error = None


_QT_CLASSES_LOADED = False


def _ensure_qt_classes():
    """Define ``QtCommunicator`` and ``QtInspectionBridge`` lazily on first Qt use."""
    global _QT_CLASSES_LOADED
    if _QT_CLASSES_LOADED:
        return
    from PySide6 import QtCore

    class QtCommunicator(QtCore.QObject):
        action_signal = QtCore.Signal(dict)

        def __init__(self, viewer):
            super().__init__()
            self.viewer = viewer
            self._held = collections.deque()
            self._latest = {}
            self._latest_lock = threading.Lock()
            self.action_signal.connect(self.dispatch_action)

        def handle_action(self, data):
            message = _gesture_message(data)
            if message is not None:
                gesture_id, phase = message
                with self._latest_lock:
                    if phase == "update":
                        waiting = gesture_id in self._latest
                        self._latest[gesture_id] = data
                        if waiting:
                            return
                    elif phase in ("end", "cancel"):
                        self._latest.pop(gesture_id, None)
            self.action_signal.emit(data)

        def _resolve(self, data):
            message = _gesture_message(data)
            if message is not None and message[1] == "update":
                with self._latest_lock:
                    return self._latest.pop(message[0], None)
            return data

        def _owns_gesture(self, data):
            message = _gesture_message(data)
            gesture = getattr(self.viewer, "outside_selection_gesture", None)
            return message is not None and gesture is not None and gesture.owns(message[0])

        def _gesture_open(self):
            from Command_Queue import gesture_open
            return gesture_open(self.viewer)

        def dispatch_action(self, data):
            if self._owns_gesture(data):
                data = self._resolve(data)
                if data is not None:
                    self._deliver(data)
                return
            if self._held or self._gesture_open():
                self._held.append(data)
                if len(self._held) == 1:
                    QtCore.QTimer.singleShot(GESTURE_RETRY_MS, self._release_held)
                return
            data = self._resolve(data)
            if data is not None:
                self._deliver(data)

        def _release_held(self):
            try:
                while self._held and not self._gesture_open():
                    data = self._resolve(self._held.popleft())
                    if data is not None:
                        self._deliver(data)
            finally:
                if self._held:
                    QtCore.QTimer.singleShot(GESTURE_RETRY_MS, self._release_held)

        def _deliver(self, data):
            if hasattr(self.viewer, "handle_web_action"):
                self.viewer.handle_web_action(data)

    class QtInspectionBridge(QtCore.QObject):
        """Run read-only snapshots on the Viewer's owning Qt thread."""

        inspection_signal = QtCore.Signal(object)

        def __init__(self, viewer):
            super().__init__()
            self.service = getattr(viewer, "viewer_inspection", None)
            if self.service is None:
                self.service = ViewerInspectionService(viewer)
            self.inspection_signal.connect(
                self._dispatch,
                QtCore.Qt.ConnectionType.QueuedConnection,
            )

        def request(self, method_name, *, timeout=None, **arguments):
            if QtCore.QThread.currentThread() == self.thread():
                return getattr(self.service, method_name)(**arguments)
            call = _InspectionCall(method_name, arguments)
            self.inspection_signal.emit(call)
            timeout = VIEWER_BRIDGE_SECONDS if timeout is None else timeout
            if not call.event.wait(timeout):
                raise TimeoutError("The Viewer did not answer the inspection request in time.")
            if call.error is not None:
                raise call.error
            return call.result

        def call(self, callback, *, timeout=None):
            if QtCore.QThread.currentThread() == self.thread():
                return callback()
            pending = _InspectionCall(None, None, callback=callback)
            self.inspection_signal.emit(pending)
            timeout = VIEWER_BRIDGE_SECONDS if timeout is None else timeout
            if not pending.event.wait(timeout):
                raise TimeoutError("The Viewer did not answer the inspection request in time.")
            if pending.error is not None:
                raise pending.error
            return pending.result

        @QtCore.Slot(object)
        def _dispatch(self, call):
            try:
                if call.callback is not None:
                    call.result = call.callback()
                else:
                    call.result = getattr(self.service, call.method_name)(**call.arguments)
            except Exception as error:
                call.error = error
            finally:
                call.event.set()

    globals()["QtCommunicator"] = QtCommunicator
    globals()["QtInspectionBridge"] = QtInspectionBridge
    _QT_CLASSES_LOADED = True


def __getattr__(name):
    if name in ("QtCommunicator", "QtInspectionBridge"):
        _ensure_qt_classes()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class ThreadSafeHTTPServer(http.server.ThreadingHTTPServer):
    def server_bind(self):
        _configure_address_reuse(self, platform_name=os.name)
        super().server_bind()

    def __init__(self, server_address, RequestHandlerClass, viewer):
        super().__init__(server_address, RequestHandlerClass)
        self.viewer = viewer
        if getattr(viewer, "_qt_free_web_server", False) or _qt_app_instance() is None:
            self.inspection_bridge = HeadlessInspectionBridge(viewer)
        else:
            _ensure_qt_classes()
            self.inspection_bridge = globals()["QtInspectionBridge"](viewer)
        self.inspection_token = secrets.token_urlsafe(32)
        from utilities.Viewer_Sessions import ensure_viewer_identity
        self.inspection_session_id = ensure_viewer_identity(viewer)
        self.inspection_started_at = (
            datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        )
        self.inspection_descriptor = None
        self.serve_thread = None
        self.serve_error = None
        self._lifecycle_lock = threading.Lock()
        self._stopping = False
        self._stopped = False
        self.event_queues = []
        self.event_clients = {}
        self.queues_lock = threading.Lock()
        registry = getattr(viewer, "web_plugin_registry", None)
        self.static_routes = (
            registry.static_routes if registry is not None else {}
        )
        # What the plugins declared: the API routes they answer, and their
        # pages' policy, theme and texts. Without a registry the pages are the
        # bundled plugins' (page_registry is None, see _page_registry).
        self.api_routes = registry.api_routes if registry is not None else {}
        self.page_registry = registry

        # Vendored fonts are a shared resource rather than one panel's asset, so
        # they are registered here instead of by an individual backend. This
        # keeps the web UI working without network access.
        self.static_routes["/fonts/"] = os.path.join(
            os.path.dirname(BASE_DIR), "resources", "fonts"
        )

    def register_event_queue(self, event_queue, client_id=None):
        with self.queues_lock:
            self.event_queues.append(event_queue)
            if client_id:
                self.event_clients.setdefault(client_id, set()).add(event_queue)
                pending = getattr(self.viewer, "_web_ui_pending_opens", None)
                if isinstance(pending, dict):
                    pending.pop(client_id, None)

    def unregister_event_queue(self, event_queue, client_id=None):
        with self.queues_lock:
            if event_queue in self.event_queues:
                self.event_queues.remove(event_queue)
            if client_id:
                client_queues = self.event_clients.get(client_id)
                if client_queues is not None:
                    client_queues.discard(event_queue)
                    if not client_queues:
                        self.event_clients.pop(client_id, None)

    def has_event_client(self, client_id):
        with self.queues_lock:
            return bool(self.event_clients.get(client_id))

    def handle_error(self, request, client_address):
        # Suppress traceback print for socket/connection abortions when browser tabs close
        import sys
        exc_type, exc_value, _ = sys.exc_info()
        if exc_type in (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            return
        super().handle_error(request, client_address)


def _configure_address_reuse(server, *, platform_name):
    """Apply portable loopback address-ownership policy before ``bind``."""
    if platform_name == "nt":
        server.allow_reuse_address = False
        exclusive_option = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        if exclusive_option is not None:
            server.socket.setsockopt(socket.SOL_SOCKET, exclusive_option, 1)
        return
    server.allow_reuse_address = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # src/web_ui/

# The only kinds of file the server sends, from the bundled pages' folder and
# from every plugin route: a file of another extension, such as the web layer's
# own .py sources or the .pyc files beside them, is answered as a missing one
# (served_type). .pdb is what the Fold View page loads from /structures/.
MIME_TYPES = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "application/javascript",
    ".json": "application/json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".gif": "image/gif",
    ".ico": "image/x-icon",
    ".md": "text/plain",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".pdb": "chemical/x-pdb",
}


def served_type(filepath):
    """The content type the server gives the file ``filepath``, or None when it serves no such file."""
    return MIME_TYPES.get(os.path.splitext(filepath)[1].lower())


# Content-Security-Policy sent with every HTML page. Inline <script> blocks
# run only by their SHA-256 hashes, computed from the file being served, so
# markup injected into a page (event-handler attributes, javascript: URLs)
# cannot run script. Chat attachments and Mol* snapshots are data:/blob:
# images; images from other hosts, such as one named in a model's reply, are
# not loaded.
PAGE_POLICY = {
    "default-src": "'self'",
    "script-src": "'self'",
    "style-src": "'self' 'unsafe-inline'",
    "img-src": "'self' data: blob:",
    "connect-src": "'self'",
    "object-src": "'none'",
    "base-uri": "'none'",
    "form-action": "'none'",
    "frame-ancestors": "'none'",
}
# A page may ask for more than this base policy only as the plugin that serves
# it declares in its manifest (web_ui/Plugin_Manager.py, "csp"), and only the
# relaxations of Plugin_Manager.ALLOWED_CSP_RELAXATIONS, which is the server's
# decision: a manifest that asks for another is refused. A page's relaxations
# are kept by the absolute path of the file its plugin serves it from,
# normalized, so that only that file has them: a file of the same name that a
# plugin route or another folder serves does not.
INLINE_SCRIPT = re.compile(
    rb"<script\b(?![^>]*\ssrc\s*=)[^>]*>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL
)


def _page_registry(pages):
    """The registry that answers for the pages: the server's, or the bundled plugins' pages for a server without one."""
    return pages if pages is not None else bundled_pages()


def content_security_policy(filepath, body, pages=None):
    """Return the Content-Security-Policy for ``body``, the HTML page in the file ``filepath``.

    pages is the registry of the plugins that declared their pages' policy:
    the Viewer's, or by default the bundled plugins'.
    """
    directives = dict(PAGE_POLICY)
    additions = _page_registry(pages).csp_additions(filepath)
    for name, sources in additions.items():
        directives[name] += " " + sources
    for script in INLINE_SCRIPT.findall(body):
        # Browsers hash a script's text after the HTML parser has turned CRLF
        # and CR into LF.
        text = script.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        digest = base64.b64encode(hashlib.sha256(text).digest()).decode("ascii")
        directives["script-src"] += f" 'sha256-{digest}'"
    return "; ".join(f"{name} {sources}" for name, sources in directives.items())


def page_in_viewer_language(filepath, body, pages=None):
    """body, the bytes of a file to serve, in the Viewer's language.

    A plugin's page and its scripts, the files its manifest names, come with
    their marked texts translated (web_ui/Page_Texts.py), and a page with the
    language's bundled font, if it has one; any other file comes as it is. A
    page that can't be translated comes in English, with a warning.
    """
    language = installed_language()
    try:
        return translated_file(
            filepath, body, language, translate, styles=language_web_font_css(language, "/fonts/desktop/"),
            context_of=_page_registry(pages).text_context,
        )
    except Exception as error:
        print(f"Warning: Could not show {os.path.basename(filepath)} in the Viewer's language: {error}")
        return body


HEAD_START = re.compile(rb"<head\b[^>]*>", re.IGNORECASE)
HEAD_END = re.compile(rb"</head\s*>", re.IGNORECASE)
HTML_START = re.compile(rb"<html\b", re.IGNORECASE)
HIGH_CONTRAST_MARK = b' data-contrast="high"'


def page_in_theme_color(filepath, body, pages=None, *, appearance_mode=None):
    """body, the bytes of a file to serve, in the Viewer's theme colour, appearance seed, and high contrast mode.

    A page whose plugin declared it themed ends its head with the theme
    colour's custom properties (desktop/Studio_Theme.py web_theme_css), after
    the page's own, which are Purple's; in high contrast mode those carry the
    darker greys, and its <html> is marked data-contrast="high" for the
    page's own rules. When APPEARANCE_MODE is explicitly "light" or "dark",
    a <meta name="ssn-default-theme" content="..."> seed is inserted at the
    start of <head> so the page's early theme script matches Config's forced
    appearance whenever localStorage.ssn_theme is unset. Any other file comes
    as it is.
    """
    if not _page_registry(pages).is_themed(filepath):
        return body
    mode = configured_appearance_mode() if appearance_mode is None else appearance_mode
    if mode in ("light", "dark"):
        meta = f'\n    <meta name="ssn-default-theme" content="{mode}">'.encode("utf-8")
        body = HEAD_START.sub(lambda match: match.group(0) + meta, body, count=1)
    styles = f"<style>\n{web_theme_css()}\n</style>\n".encode("utf-8")
    body = HEAD_END.sub(lambda match: styles + match.group(0), body, count=1)
    if high_contrast():
        body = HTML_START.sub(lambda match: match.group(0) + HIGH_CONTRAST_MARK, body, count=1)
    return body


def event_client_from_path(path):
    """Return a bounded client label from an SSE request URL, if present."""
    values = parse_qs(urlsplit(path).query).get("client", [])
    if len(values) != 1:
        return None
    client_id = values[0].strip().lower()
    if re.fullmatch(r"[a-z0-9_-]{1,64}", client_id) is None:
        return None
    return client_id


def contained_path(directory, relative):
    """Return the absolute path ``relative`` names inside ``directory``, or None.

    ``relative`` is a request path minus its route prefix. A drive, a root or
    a ``..`` component in it is refused before joining: os.path.join honours
    a rooted ``\\x`` and a drive-relative ``C:..\\x``, and neither counts as
    absolute to ntpath.isabs on Python 3.13. Names that only start with two
    dots stay servable; ESMFold writes ``..x.pdb`` for the node "..x". The
    joined path must then lie inside ``directory`` component by component,
    because as a string ``<directory>_secret.txt`` starts with it too. It
    must do so as written and again with links and junctions resolved on
    both sides: a link inside ``directory`` may not lead out of it, while a
    ``directory`` that is itself a link still serves its files. A link
    swapped in between this check and the file's opening is not caught.
    """
    normalized = os.path.normpath(relative)
    drive, tail = os.path.splitdrive(normalized)
    # normpath has already turned os.altsep into os.sep.
    if drive or tail.startswith(os.sep) or os.pardir in tail.split(os.sep):
        return None
    # abspath resolves the path the way Windows opens it, so NUL in any
    # folder becomes the \\.\nul device, which is on no drive.
    candidate = os.path.abspath(os.path.join(directory, normalized))
    for resolve in (os.path.abspath, os.path.realpath):
        root = os.path.normcase(resolve(directory))
        try:
            if os.path.commonpath([root, os.path.normcase(resolve(candidate))]) != root:
                return None
        except ValueError:  # Different drives, such as that device's.
            return None
    return candidate


def _plugin_subpackage_candidates(filename):
    """Subpackage folder names under BASE_DIR that may own ``filename`` (longest prefix first)."""
    stem, _ = os.path.splitext(filename)
    if not stem or "." in stem:
        return ()
    candidates = [stem]
    index = stem.rfind("_")
    while index > 0:
        candidates.append(stem[:index])
        index = stem.rfind("_", 0, index)
    return tuple(candidates)


def resolve_web_file(directory, relative):
    """Return ``(filepath, forbidden)`` for ``relative`` under ``directory``.

    Checks ``directory`` directly first, then matching plugin subpackage folders
    for single-segment filenames (e.g. ``foo.html`` -> ``foo/foo.html`` and
    ``foo_helper.js`` -> ``foo/foo_helper.js``). ``forbidden`` is True when the
    request path or a resolved link escapes ``directory``.
    """
    filepath = contained_path(directory, relative)
    if filepath is None:
        return None, True
    if os.path.isfile(filepath):
        return filepath, False
    normalized = os.path.normpath(relative)
    if os.sep not in normalized:
        for folder in _plugin_subpackage_candidates(normalized):
            candidate = contained_path(directory, os.path.join(folder, normalized))
            if candidate is None:
                return None, True
            if os.path.isfile(candidate):
                return candidate, False
    return filepath, False


class WebServerHandler(http.server.BaseHTTPRequestHandler):
    # A reply sent over an unread request body is followed by a lingering
    # close (see finish). Both caps keep one connection from holding its
    # server thread: a loopback client that wants the reply sends its body in
    # milliseconds, so 2 s and 2 MiB are generous for it and small for a
    # client that sends forever or stalls.
    LINGER_SECONDS = 2.0
    LINGER_BYTES = 2 * 1024 * 1024
    _body_unread = False

    def finish(self):
        if self._body_unread:
            self._linger_close()
        super().finish()

    def _linger_close(self):
        """Let the client finish sending an unread body before the socket closes.

        Closing a socket that still has unread received data makes Windows
        send RST, which discards the reply the client has not read yet. So
        flush the reply, shut down only the sending side (the client sees the
        reply and EOF), then read and drop what the client still sends until
        it closes, the time cap passes or the byte cap is reached. Nothing is
        kept: a 64 KiB buffer is reused. On Linux and macOS this is the
        standard lingering close and only costs the wait for the client's FIN.
        """
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
        except (OSError, ValueError):
            return
        deadline = time.monotonic() + self.LINGER_SECONDS
        remaining_bytes = self.LINGER_BYTES
        try:
            while remaining_bytes > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.connection.settimeout(remaining)
                chunk = self.connection.recv(min(65536, remaining_bytes))
                if not chunk:
                    break
                remaining_bytes -= len(chunk)
        except (OSError, ValueError):
            pass

    def log_message(self, format, *args):
        # Silences console log spam
        pass

    def do_GET(self):
        if self._reject_foreign_request():
            return
        parsed_path = urlsplit(self.path)
        clean_path = parsed_path.path
        if clean_path.startswith("/api/mcp/v1/"):
            self.handle_mcp_inspection(clean_path)
            return
        if clean_path == "/api/events":
            self.handle_sse(event_client_from_path(self.path))
            return
        if self._plugin_api("GET", clean_path):
            return

        # Strip query parameters (e.g. ?v=1)
        if clean_path == "/" or clean_path == "":
            clean_path = "/index.html"

        # Check dynamically registered static routes first (e.g. for agent files)
        for route_prefix, local_dir in self.server.static_routes.items():
            if clean_path.startswith(route_prefix):
                self.serve_inside(local_dir, clean_path[len(route_prefix):])
                return

        # Fallback to serving public files inside BASE_DIR (src/web_ui and plugin subpackages)
        self.serve_inside(BASE_DIR, clean_path.lstrip("/"), allow_plugin_subpackage=True)

    def serve_inside(self, directory, relative, *, allow_plugin_subpackage=False):
        """Answer a request for the file ``relative`` names inside ``directory``.

        A path that leaves ``directory`` is 403. A file that is not there, or
        whose extension is not one of MIME_TYPES, is 404. The extension is read
        from the path contained_path returns, which is the file's own name: on
        Windows a trailing dot, which the system drops when it opens the file,
        does not hide a ``.py``.
        """
        if allow_plugin_subpackage:
            filepath, forbidden = resolve_web_file(directory, relative)
            if forbidden:
                self.send_error(403, "Forbidden")
                return
        else:
            filepath = contained_path(directory, relative)
            if filepath is None:
                self.send_error(403, "Forbidden")
                return
        content_type = served_type(filepath)
        if content_type is None or not os.path.isfile(filepath):
            self.send_error(404, "File Not Found")
            return
        self.serve_file(filepath, content_type)

    def _plugin_api(self, method, clean_path):
        """Answer the request with the API route a plugin registered for it; return whether there was one.

        The same-origin guard has run already, as for every route. A POST's
        body is checked and read here: 1 to the route's max_body bytes, and of
        one of its content types if it names any. The handler gets an
        ApiRequest and answers (status, payload) or (status, payload,
        headers); a ``bytes``/``bytearray`` payload is sent raw with the
        handler's Content-Type (defaulting to ``application/octet-stream``)
        and custom headers, and any other payload is JSON-encoded. A
        ValueError it raises is a 400 with its text, in the Viewer's language,
        and any other error a 500.
        """
        route = match_api_route(getattr(self.server, "api_routes", None) or {}, method, clean_path)
        if route is None:
            return False
        body = b""
        if method == "POST":
            body = self._read_api_body(route)
            if body is None:
                return True
        request = ApiRequest(method, clean_path, urlsplit(self.path).query, self.headers, body)
        try:
            reply = route.handler(request)
            if not isinstance(reply, tuple) or len(reply) not in (2, 3):
                raise TypeError("an API handler answers (status, payload) or (status, payload, headers)")
            status, payload, *extra = reply
        except ValueError as error:
            self._send_json(400, {"error": display_text(error)})
            return True
        except TimeoutError as error:
            self._send_json(503, {"error": str(error)[:1000]})
            return True
        except Exception as error:
            self._send_json(500, {"error": str(error)[:1000]})
            return True
        extra_headers = extra[0] if extra else None
        if isinstance(payload, (bytes, bytearray)):
            self._send_bytes(status, bytes(payload), headers=extra_headers)
        else:
            self._send_json(status, payload, headers=extra_headers)
        return True

    def _read_api_body(self, route):
        """The body of a POST to route, or None after answering that it is not acceptable."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            self._send_json(400, {"error": display_text(error)}, headers=self._discard_request_body(route.max_body))
            return None
        if length <= 0 or length > route.max_body:
            self.close_connection = True
            message = route.size_error or f"Request body must be 1..{route.max_body} bytes"
            self._send_json(413, {"error": display_text(message)}, headers=self._discard_request_body(route.max_body))
            return None
        if route.content_types is not None:
            media_type = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if media_type not in route.content_types:
                self._send_json(
                    415, {"error": "Requests must use Content-Type: " + ", ".join(route.content_types)},
                    headers=self._discard_request_body(route.max_body),
                )
                return None
        return self.rfile.read(length)

    def _send_json(self, status, payload, *, headers=None):
        body = json.dumps(payload, cls=NumpyEncoder, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)
        try:
            self.wfile.flush()
        except Exception:
            pass

    def _send_bytes(self, status, body, *, headers=None):
        extra = dict(headers or {})
        content_type = None
        has_cache_control = False
        for name in list(extra.keys()):
            lowered = name.lower()
            if lowered == "content-type":
                content_type = extra.pop(name)
            elif lowered == "content-length":
                extra.pop(name)
            elif lowered == "cache-control":
                has_cache_control = True
        self.send_response(status)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        if not has_cache_control:
            self.send_header("Cache-Control", "no-store")
        for name, value in extra.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)
        try:
            self.wfile.flush()
        except Exception:
            pass

    def _inspection_authorized(self):
        supplied = self.headers.get("Authorization", "")
        expected = f"Bearer {self.server.inspection_token}"
        return hmac.compare_digest(supplied, expected)

    def _part_registry(self):
        """The Viewer's plugin registry, which declares the snapshot parts the inspection routes serve, or None without one."""
        return getattr(self.server.viewer, "web_plugin_registry", None)

    def _local_addresses(self):
        """Return the ``host:port`` and origin spellings naming this server."""
        port = self.server.server_address[1]
        hosts = {f"{name}:{port}" for name in LOOPBACK_HOST_NAMES}
        return hosts, {f"http://{host}" for host in hosts}

    def _foreign_request(self):
        """Return why this request is not from a page this Viewer served.

        A browser sends a cross-origin POST carrying a ``text/plain`` body
        without asking the server first, so without this check any page the
        user visits could drive ``/api/action`` blind. ``Origin`` and
        ``Sec-Fetch-Site`` are set by the browser and cannot be forged by a
        page's scripts, while local callers such as the ESMFold worker send
        neither, so an absent header stays allowed. ``Host`` is always
        present, so it can be required to match: that is what stops a
        rebound DNS name from reading ``/api/events`` or the bundled pages.
        """
        hosts, origins = self._local_addresses()
        origin = self.headers.get("Origin")
        if origin is not None and origin not in origins:
            return "Cross-origin requests are not accepted."
        site = self.headers.get("Sec-Fetch-Site")
        if site is not None and site not in {"same-origin", "none"}:
            return "Cross-site requests are not accepted."
        if self.headers.get("Host") not in hosts:
            return "Requests must address this Viewer as 127.0.0.1 or localhost."
        return None

    def _reject_foreign_request(self):
        """Answer 403 and return whether the request was rejected."""
        reason = self._foreign_request()
        if reason is None:
            return False
        # Nothing has read the body at this point, so drain it before
        # replying; Windows resets the connection otherwise and the client
        # loses this 403 (see _discard_request_body).
        self._send_json(403, {"error": reason}, headers=self._discard_request_body())
        return True

    def _discard_request_body(self, limit=65536):
        """Read and drop an unused request body; return extra reply headers.

        Windows resets the connection (RST instead of FIN) when a socket is
        closed with unread received data, so the client can lose an early
        reply such as a 401. A body that is chunked, has an invalid length
        or exceeds ``limit`` stays unread, and the reply gets
        ``Connection: close`` instead.
        """
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if self.headers.get("Transfer-Encoding") or not 0 <= length <= limit:
            self._body_unread = bool(self.headers.get("Transfer-Encoding")) or length != 0
            return {"Connection": "close"}
        self.rfile.read(length)
        return {}

    def handle_mcp_inspection(self, clean_path):
        if not self._inspection_authorized():
            self._send_json(
                401,
                {"error": "Missing or invalid Viewer inspection token."},
                headers={"WWW-Authenticate": "Bearer", **self._discard_request_body()},
            )
            return
        try:
            if clean_path == "/api/mcp/v1/session":
                payload = {
                    "protocol_version": SESSION_PROTOCOL_VERSION,
                    "inspection_capabilities": ["snapshots_v1", "commands_v1", "capture_view_v1", "alignment_snapshots_v1", "node_projection_v1", "embedding_input_v1", "window_v1",
                                                *(self._part_registry().part_capabilities() if self._part_registry() is not None else [])],
                    "window_mode": getattr(self.server.viewer, "window_mode", None),
                    "window_requested_mode": getattr(self.server.viewer, "requested_window_mode", None),
                    "window_fallback_reason": getattr(self.server.viewer, "window_fallback_reason", None),
                    "inputs": self.server.inspection_bridge.service._input_paths(),
                    "session_id": self.server.inspection_session_id,
                    "session_alias": self.server.viewer.inspection_session_alias,
                    "pid": os.getpid(),
                    "started_at": self.server.inspection_started_at,
                    "launch_id": os.environ.get("SSN_VIEWER_LAUNCH_ID"),
                }
            elif clean_path == "/api/mcp/v1/summary":
                payload = self.server.inspection_bridge.request("get_summary")
            else:
                self._send_json(404, {"error": "Inspection endpoint not found."})
                return
        except ViewerInspectionError as error:
            self._send_json(400, {"error": str(error)})
            return
        except TimeoutError as error:
            self._send_json(503, {"error": str(error)})
            return
        except Exception as error:
            self._send_json(500, {"error": f"Viewer inspection failed: {error}"})
            return
        self._send_json(200, payload)

    def serve_file(self, filepath, content_type):
        if not os.path.exists(filepath):
            self.send_error(404, f"File {filepath} Not Found")
            return
        # What the plugins declared of this file, if it is a page of theirs.
        pages = getattr(self.server, "page_registry", None)
        with open(filepath, "rb") as f:
            body = page_in_theme_color(filepath, page_in_viewer_language(filepath, f.read(), pages), pages)
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        if content_type == "text/html":
            self.send_header(
                "Content-Security-Policy",
                content_security_policy(filepath, body, pages),
            )
        self.end_headers()
        self.wfile.write(body)

    def handle_sse(self, client_id=None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        
        q = queue.Queue()
        self.server.register_event_queue(q, client_id)
        
        try:
            # Send initial configuration
            # A page that declared it does not read the whole state gets an init
            # without it: the state is megabytes at 44K sequences and building
            # it holds the GIL.
            pages = _page_registry(getattr(self.server, "page_registry", None))
            initial_data = (self.server.viewer.get_initial_web_state()
                            if pages.wants_initial_state(client_id) else None)
            self.wfile.write(f"data: {json.dumps({'type': 'init', 'data': initial_data}, cls=NumpyEncoder)}\n\n".encode('utf-8'))
            self.wfile.flush()
            
            while True:
                try:
                    event = q.get(timeout=1.0)
                    self.wfile.write(f"data: {json.dumps(event, cls=NumpyEncoder)}\n\n".encode('utf-8'))
                    self.wfile.flush()
                except queue.Empty:
                    # Send a keep-alive ping to prevent timeouts
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
        except Exception:
            pass
        finally:
            self.server.unregister_event_queue(q, client_id)

    def do_POST(self):
        if self._reject_foreign_request():
            return
        if self.path == "/api/mcp/v1/commands":
            if not self._inspection_authorized():
                self._send_json(401, {"error": "Missing or invalid Viewer inspection token."},
                                headers=self._discard_request_body())
                return
            body = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("Command request must be 1..65536 bytes")
                body = self.rfile.read(length)
                request = json.loads(body.decode("utf-8"))
                from mcp_server.core.Workflow_Dispatch import REGISTRY
                action = request['action']
                workflow = 'emapssn_viewer_control' if action == 'execute_commands' else 'emapssn_viewer_data'
                if action not in {'execute_commands', 'get_command_request', 'list_command_requests', 'read_command_output', 'capture_view', 'get_command_catalog'}:
                    raise ValueError('Unknown command portal action')
                arguments = REGISTRY[workflow][action].model.model_validate(request.get('arguments', {})).model_dump()
                arguments.pop('session_id', None)
                result = self.server.inspection_bridge.request('command_action', action=action, arguments=arguments)
                self._send_json(200, result)
            except TimeoutError:
                self._send_json(503, {'error': 'The Viewer did not answer in time and may already have queued the commands. Retry with the SAME submission_id (it never runs them twice) or call wait_command_request with it.'})
            except (ValueError, TypeError, KeyError) as error:
                self._send_json(400, {'error': str(error)[:1000]},
                                headers=self._discard_request_body() if body is None else None)
            return
        if self.path == "/api/mcp/v1/data":
            if not self._inspection_authorized():
                self._send_json(401, {"error": "Missing or invalid Viewer inspection token."},
                                headers=self._discard_request_body())
                return
            body = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ViewerInspectionError("Inspection request must be 1..65536 bytes")
                body = self.rfile.read(length)
                request = json.loads(body.decode("utf-8"))
                action = request["action"]
                from mcp_server.core.Workflow_Dispatch import REGISTRY
                registry = self._part_registry()
                declared = registry.part_queries() if registry is not None else {}
                if action not in {*INSPECTION_ACTIONS, *declared}:
                    raise ViewerInspectionError("Unknown read-only inspection action")
                arguments = REGISTRY["emapssn_viewer_data"][action].model.model_validate(request.get("arguments", {})).model_dump()
                arguments.pop("session_id", None)
                service = self.server.inspection_bridge.service
                if action == "get_summary":
                    # The arguments the plugins' snapshot parts declare are theirs: the Viewer reads them by what they declared.
                    parts = registry.take_part_arguments(arguments) if registry is not None else {}
                    flags = {key: True for key in ("include_visual", "include_alignment") if arguments.pop(key, False)}
                    unsupported = sorted(key for key, value in arguments.items() if key != "max_bytes" and value not in (None, False))
                    if unsupported:
                        raise ViewerInspectionError(f"This Viewer does not support: {', '.join(unsupported)}")
                    arguments = {key: value for key, value in arguments.items() if key == "max_bytes"}
                    sid = self.server.inspection_bridge.request("capture_snapshot", **({"parts": parts} if parts else {}), **flags)
                else:
                    sid = arguments.pop("snapshot_id")
                payload = service.snapshots.execute(action, sid, **arguments)
                self._send_json(200, payload)
            except TimeoutError:
                self._send_json(503, {"error": "Viewer snapshot capture timed out; retry when idle."})
            except (ValueError, TypeError, KeyError) as error:
                self._send_json(400, {"error": str(error)[:1000]},
                                headers=self._discard_request_body() if body is None else None)
            return
        if self.path == "/api/mcp/v1/window":
            if not self._inspection_authorized():
                self._send_json(401, {"error": "Missing or invalid Viewer inspection token."},
                                headers=self._discard_request_body())
                return
            body = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ViewerInspectionError("Window request must be 1..4096 bytes")
                body = self.rfile.read(length)
                action = json.loads(body.decode("utf-8"))["action"]
                if action not in {"show", "hide"}:
                    raise ViewerInspectionError("Unknown window action: expected show or hide.")
                bridge = self.server.inspection_bridge
                state = bridge.request("window_action", action=action)
                if action == "show":
                    # The platform grants or refuses the foreground a moment after the window
                    # appears; the state reported is the one after that.
                    time.sleep(WINDOW_SETTLE_SECONDS)
                    state = bridge.request("window_action", action="state")
                self._send_json(200, state)
            except TimeoutError:
                self._send_json(503, {"error": "The Viewer did not answer the window request in time."})
            except (ValueError, TypeError, KeyError) as error:
                self._send_json(400, {"error": str(error)[:1000]},
                                headers=self._discard_request_body() if body is None else None)
            return
        if self.path == "/api/mcp/v1/shutdown":
            # No shutdown reply uses the request body; drain it before any.
            closing = self._discard_request_body()
            if not self._inspection_authorized():
                self._send_json(
                    401,
                    {"error": "Missing or invalid Viewer inspection token."},
                    headers={"WWW-Authenticate": "Bearer", **closing},
                )
                return
            qapp = _qt_app_instance()
            if qapp is not None:
                qt_core = sys.modules.get("PySide6.QtCore")
                queued = bool(
                    qt_core is not None
                    and qt_core.QMetaObject.invokeMethod(
                        qapp, "quit", qt_core.Qt.ConnectionType.QueuedConnection
                    )
                )
                if not queued:
                    self._send_json(503, {"error": "Could not queue Viewer shutdown."}, headers=closing)
                    return
                self._send_json(202, {"status": "accepted", "message": "Viewer shutdown queued."},
                                headers=closing)
                return
            request_shutdown = getattr(self.server.viewer, "request_shutdown", None)
            if callable(request_shutdown):
                request_shutdown()
                self._send_json(202, {"status": "accepted", "message": "Viewer shutdown requested."},
                                headers=closing)
                return
            self._send_json(503, {"error": "Viewer application is unavailable."}, headers=closing)
            return

        if self._plugin_api("POST", urlsplit(self.path).path):
            return

        if self.path == "/api/action":
            body = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_ACTION_BYTES:
                    raise ValueError(f"Action request must be 1..{MAX_ACTION_BYTES} bytes")
                # A cross-origin caller cannot set this content type without a
                # CORS preflight, which this server never answers. That makes it
                # a barrier independent of Origin and Sec-Fetch-Site, built from
                # a request this server deliberately does not handle.
                media_type = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
                if media_type != "application/json":
                    raise ValueError("Action requests must use Content-Type: application/json")
                body = self.rfile.read(length)
                data = json.loads(body.decode("utf-8"))
                self.server.viewer.communicator.handle_action(data)
                self._send_json(200, {"status": "ok"})
            except ValueError as error:
                # Drain only a small body: the point is to stop Windows
                # resetting the connection before a short reply lands. Draining
                # up to MAX_ACTION_BYTES would instead read hundreds of
                # megabytes to answer a 400, so anything larger gets
                # Connection: close and the client hangs up.
                self._send_json(
                    400,
                    {"error": str(error)[:1000]},
                    headers=self._discard_request_body() if body is None else None,
                )
            except Exception as error:
                self._send_json(500, {"error": str(error)[:1000]})
            return

        # No route took it. Without a reply the client sees an empty response;
        # the body is drained when small (else Connection: close) so Windows
        # does not reset the connection before the 404 lands.
        self._send_json(404, {"error": "Not found."}, headers=self._discard_request_body())

def _address_unavailable(error):
    return (
        error.errno in {errno.EADDRINUSE, errno.EACCES}
        or getattr(error, "winerror", None) in {10013, 10048}
    )


def _serve(server):
    try:
        server.serve_forever()
    except Exception as error:
        server.serve_error = error
        print(f"WebServer serving thread stopped unexpectedly: {error}")


def is_running(server):
    """Return whether ``server`` still owns an open socket and serving thread."""
    if server is None or getattr(server, "_stopping", False):
        return False
    thread = getattr(server, "serve_thread", None)
    server_socket = getattr(server, "socket", None)
    try:
        socket_open = server_socket is not None and server_socket.fileno() >= 0
    except (OSError, ValueError):
        socket_open = False
    return bool(thread is not None and thread.is_alive() and socket_open)


def stop_server(server):
    """Stop and close ``server`` once; repeated calls are safe."""
    if server is None:
        return
    lifecycle_lock = getattr(server, "_lifecycle_lock", None)
    if lifecycle_lock is None:
        lifecycle_lock = threading.Lock()
        server._lifecycle_lock = lifecycle_lock
    with lifecycle_lock:
        if getattr(server, "_stopping", False) or getattr(server, "_stopped", False):
            return
        server._stopping = True

    thread = getattr(server, "serve_thread", None)
    try:
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            server.shutdown()
    finally:
        try:
            server.server_close()
        finally:
            descriptor = getattr(server, "inspection_descriptor", None)
            if descriptor is not None:
                remove_viewer_session(descriptor)
                server.inspection_descriptor = None
            server._stopped = True


def start_server(viewer, preferred_port=8000):
    """Start on the traditional port, falling back when another Viewer owns it."""
    try:
        server = ThreadSafeHTTPServer(
            (LOOPBACK_HOST, preferred_port), WebServerHandler, viewer
        )
    except OSError as error:
        if not _address_unavailable(error):
            raise
        server = ThreadSafeHTTPServer((LOOPBACK_HOST, 0), WebServerHandler, viewer)
    thread = threading.Thread(
        target=_serve,
        args=(server,),
        daemon=True,
        name=f"SSNWebServer:{server.server_address[1]}",
    )
    server.serve_thread = thread
    try:
        thread.start()
    except Exception:
        server.server_close()
        raise
    try:
        server.inspection_descriptor = publish_viewer_session(
            session_id=server.inspection_session_id,
            pid=os.getpid(),
            host=LOOPBACK_HOST,
            port=int(server.server_address[1]),
            token=server.inspection_token,
            started_at=server.inspection_started_at,
        )
    except Exception as error:
        # The existing browser server remains useful even when discovery cannot
        # be published (for example, a locked-down temporary directory).
        print(f"Warning: Could not publish Viewer inspection session: {error}")
    return server


def ensure_server(viewer, server, preferred_port=8000):
    """Return a live server, replacing a stopped instance when necessary."""
    if is_running(server):
        return server
    stop_server(server)
    return start_server(viewer, preferred_port=preferred_port)
