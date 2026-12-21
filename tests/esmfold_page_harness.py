# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Fold View page tests' shared harness: the real web server, Qt WebEngine and the bundled Mol*.

esmfold.html is opened in Qt WebEngine over the real Viewer web server, which
serves the page, its scripts, Mol* and a folder of fixture structures
(tests/esmfold_layer_fixtures.py). The offscreen engine has no WebGL here, so
Mol* has no canvas and a page is checked through its state and its DOM, not
pixels; tests/test_esmfold_shell_webgl.py runs the checks that need a canvas
in a child process that has WebGL, and skips where there is none.

Not collected by unittest; import with ``from tests.esmfold_page_harness import ...``.
"""

import atexit
import json
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# web_page_harness sets the offscreen platform and the GPU flag before Qt WebEngine starts Chromium.
from tests.web_page_harness import ConsolePage, http_get, page_headers  # noqa: E402, F401

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer, QUrl  # noqa: E402
from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


_DEFAULT_SIZE = (1300, 800)
_SHARED_VIEW = None
_SHARED_CONSOLE = None
_SHUTDOWN_REGISTERED = False


def _run_js_now(view, source, timeout=1.0):
    """Run ``source`` on ``view`` via an event-driven QEventLoop; return ``(ok, value)``."""
    result = []
    loop = QEventLoop()

    def _on_result(value):
        result.append(value)
        if loop.isRunning():
            loop.quit()

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    view.page().runJavaScript(source, _on_result)
    if not result:
        timer.start(int(timeout * 1000))
        loop.exec()
    timer.stop()
    return (True, result[0]) if result else (False, None)


def _clear_page_storage(view, app, timeout=1.0):
    """Clear localStorage and sessionStorage while still on a test's HTTP origin."""
    if view.url().scheme() not in ("http", "https"):
        return
    try:
        _run_js_now(
            view,
            "(() => { try { localStorage.clear(); sessionStorage.clear(); } catch (e) {} return 1; })()",
            timeout=timeout,
        )
    except Exception:
        pass
    app.processEvents()


def _navigate_blank(view, app, timeout=3.0):
    """Navigate ``view`` to ``about:blank`` and await ``loadFinished`` via QEventLoop."""
    if view.url().toString() == "about:blank":
        app.processEvents()
        return
    loop = QEventLoop()
    done = []

    def _on_finished(ok):
        done.append(ok)
        if loop.isRunning():
            loop.quit()

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    view.loadFinished.connect(_on_finished)
    try:
        view.setUrl(QUrl("about:blank"))
        if not done:
            timer.start(int(timeout * 1000))
            loop.exec()
    finally:
        timer.stop()
        try:
            view.loadFinished.disconnect(_on_finished)
        except (RuntimeError, TypeError):
            pass
    app.processEvents()


def _shutdown_shared_view():
    """Cleanly tear down the process-wide QWebEngineView before Qt/Chromium exits."""
    global _SHARED_VIEW, _SHARED_CONSOLE
    view, console = _SHARED_VIEW, _SHARED_CONSOLE
    _SHARED_VIEW = None
    _SHARED_CONSOLE = None
    if view is None:
        return
    app = QApplication.instance()
    if app is None:
        return
    try:
        _navigate_blank(view, app, timeout=2.0)
    except Exception:
        pass
    try:
        view.setPage(None)
    except Exception:
        pass
    try:
        view.close()
    except Exception:
        pass
    if console is not None:
        try:
            console.deleteLater()
        except Exception:
            pass
    try:
        view.deleteLater()
    except Exception:
        pass
    try:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
    except Exception:
        pass


def _get_shared_view():
    """Lazily create and reuse one process-wide QWebEngineView + ConsolePage."""
    global _SHARED_VIEW, _SHARED_CONSOLE, _SHUTDOWN_REGISTERED
    app = QApplication.instance() or QApplication([])
    if _SHARED_VIEW is None:
        view = QWebEngineView()
        console = ConsolePage(view)
        view.setPage(console)
        view.resize(*_DEFAULT_SIZE)
        view.show()
        _SHARED_VIEW = view
        _SHARED_CONSOLE = console
        if not _SHUTDOWN_REGISTERED:
            atexit.register(_shutdown_shared_view)
            _SHUTDOWN_REGISTERED = True
    return app, _SHARED_VIEW, _SHARED_CONSOLE


# What the page's console says when a save it had in flight is aborted by the navigation that leaves the page.
ABORTED_SAVE = ("ErrorMessageLevel", "Network error during auto-save: TypeError: Failed to fetch")


def make_viewer():
    """The little a Viewer must have for the real web server to run over it.

    Its plugin registry holds the pages the bundled manifests declare (their
    policy, theme and texts); serve_fold_view adds the Fold View plugin's routes.
    """
    from desktop.Viewer_Inspection import ViewerInspectionService
    from web_ui import Web_Server
    from web_ui.Plugin_Manager import WebPluginRegistry, register_bundled_pages

    viewer = SimpleNamespace(
        n_nodes=2, full_headers=["a", "b"], metadata={}, edges=[], visible_mask=[True, True], selected_indices=[],
        group_labels=[[], []], cluster_labels=None)
    viewer.web_plugin_registry = register_bundled_pages(WebPluginRegistry(viewer))
    viewer.viewer_inspection = ViewerInspectionService(viewer)
    viewer.communicator = Web_Server.QtCommunicator(viewer)
    viewer.get_initial_web_state = lambda: {"rows": []}
    viewer.handle_web_action = lambda data: None
    return viewer


def serve_fold_view(viewer, directory):
    """Register the Fold View plugin's routes in the registry of viewer, with directory as /structures/'s folder.

    The plugin's own registration, so the page's structures, Mol* and the layers
    route are the ones the Viewer serves.
    """
    from web_ui.esmfold import esmfold_backend

    with mock.patch.object(esmfold_backend, "get_structures_directory", return_value=directory):
        esmfold_backend.register_backend(viewer.web_plugin_registry, viewer)


class FoldViewServerMixin:
    """setUp for a TestCase: a folder of structures, and the real web server over it.

    Gives self.directory (what /structures/ serves), self.outer (a folder around
    it that nothing may reach), self.viewer and self.server. Put it before
    unittest.TestCase.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        from web_ui import Web_Server

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.outer = folder.name
        self.directory = os.path.join(self.outer, "structures")
        os.makedirs(self.directory)
        sessions = tempfile.TemporaryDirectory()
        self.addCleanup(sessions.cleanup)
        environment = mock.patch.dict(os.environ, {"SSN_VIEWER_SESSION_DIR": sessions.name})
        environment.start()
        self.addCleanup(environment.stop)
        self.viewer = make_viewer()
        serve_fold_view(self.viewer, self.directory)
        self.server = Web_Server.start_server(self.viewer, preferred_port=0)
        self.addCleanup(Web_Server.stop_server, self.server)

    def get_json(self, path, headers=None):
        status, response_headers, body = http_get(
            self.server, path, page_headers(self.server) if headers is None else headers)
        try:
            return status, response_headers, json.loads(body)
        except ValueError:
            return status, response_headers, body


class FoldViewPageMixin:
    """The page in a Qt WebEngine view, and the Viewer's side of its conversation.

    Put it before the class that starts the server (self.server, self.viewer).
    The Viewer's side: a restore_session answer to the page's load request
    (self.session is what it restores), every saved session in self.saved, and
    every other action the page posts in self.actions.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.app, cls.view, cls.console = _get_shared_view()
        cls.view.setZoomFactor(1.0)
        cls.view.resize(*_DEFAULT_SIZE)
        cls.console.messages.clear()

    @classmethod
    def tearDownClass(cls):
        _clear_page_storage(cls.view, cls.app)
        _navigate_blank(cls.view, cls.app)
        cls.view.setZoomFactor(1.0)
        cls.view.resize(*_DEFAULT_SIZE)
        cls.console.messages.clear()
        super().tearDownClass()

    def setUp(self):
        super().setUp()
        self.session = None
        self.saved = []
        self.actions = []
        self.console.messages.clear()
        self.navigation_began = 0
        self.viewer.handle_web_action = self.handle_action

    def tearDown(self):
        _clear_page_storage(self.view, self.app)
        _navigate_blank(self.view, self.app)
        self.view.setZoomFactor(1.0)
        self.console.messages.clear()
        super().tearDown()

    def reset_blank(self):
        """Navigate the shared view back to about:blank and await loadFinished."""
        _navigate_blank(self.view, self.app)

    def pump(self, seconds):
        deadline = time.monotonic() + seconds
        while True:
            self.app.processEvents()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.005, remaining))

    def handle_action(self, data):
        """The Viewer's side of the page's session handshake and its saves."""
        if data.get("action") == "load_molstar_session":
            self.broadcast({"type": "restore_session", "session": self.session})
        elif data.get("action") == "save_molstar_session":
            self.saved.append(data["session"])
        else:
            self.actions.append(data)

    def broadcast(self, event):
        with self.server.queues_lock:
            for queue in list(self.server.event_queues):
                queue.put(event)

    def js(self, source, timeout=20):
        ok, value = _run_js_now(self.view, source, timeout=timeout)
        self.assertTrue(ok, source)
        return value

    def script(self, body, timeout=60):
        """The JSON result of the async JavaScript `body`, which may await."""
        self.js("window.__result = null; (async () => { try { window.__result = JSON.stringify(await (async () => {"
                + body + "})()); } catch (error) { window.__result = 'ERROR ' + error.message; } })()")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = self.js("window.__result")
            if value:
                self.assertFalse(value.startswith("ERROR"), value)
                return json.loads(value)
            self.pump(0.008)
        self.fail("Timed out: " + body)

    def console_errors(self):
        """What the page's scripts wrote to the console as errors or warnings since the test began.

        Mol* itself complains three times when the engine gives it no WebGL
        (it cannot make a canvas, and a call that reads the canvas fails);
        those are left out, as the page's job then is to say so (data-view
        "webgl"), and a test that has WebGL does not have them to leave out.
        """
        return [(level, message) for level, message, _, source in self.console.messages
                if level in ("ErrorMessageLevel", "WarningMessageLevel")
                and not (source.endswith("/esmfold/molstar.js")
                         and ("Could not create a WebGL rendering context" in message
                              or "Cannot read properties of undefined (reading 'reprCount')" in message))]

    def forget_aborted_saves(self):
        """Drop what the console said, since the last navigation began, about a save the navigation aborted.

        The page saves its session 1.5 s after a change, and a test that opens the page again (a restored
        session, a second scene) leaves it in the middle of such a save when the machine is slow: the fetch is
        aborted and the page's console reports it. That is the navigation's doing, not an error of either page.
        Only that message is dropped, and only from the navigation's own time.
        """
        start = self.navigation_began
        self.console.messages[start:] = [message for message in self.console.messages[start:] if message[:2] != ABORTED_SAVE]

    def load_page(self, path="/esmfold.html"):
        self.navigation_began = len(self.console.messages)
        loaded = []
        loop = QEventLoop()

        def _on_finished(ok):
            loaded.append(ok)
            if loop.isRunning():
                loop.quit()

        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        self.view.loadFinished.connect(_on_finished)
        try:
            self.view.load(QUrl(f"http://127.0.0.1:{self.server.server_address[1]}{path}"))
            if not loaded:
                timer.start(30_000)
                loop.exec()
        finally:
            timer.stop()
            try:
                self.view.loadFinished.disconnect(_on_finished)
            except (RuntimeError, TypeError):
                pass
        self.assertEqual(loaded, [True])
        self.forget_aborted_saves()

    def open_page(self):
        self.load_page()
        # Mol* is up and the page has had its session answer.
        self.script("""
            for (let i = 0; i < 6000 && !(typeof plugin !== 'undefined' && plugin && !isRestoring); i++) {
                await new Promise(resolve => setTimeout(resolve, 10));
            }
            if (isRestoring) throw new Error('the page never finished restoring');
            return 1;
            """, timeout=90)
        self.forget_aborted_saves()
        self.js(HELPERS)

    def push(self, name):
        """Send the page a folded structure, as the Viewer does, and wait until it is loaded and listed.

        It returns when the load queue is idle, the Color by card is drawn, and the Structures card's list
        has a row (a ".srow" carrying the structure's ref in data-ref, which job and failure rows lack) for
        every loaded structure. The list is drawn by the page's own timer after the load; this waits for it
        and never draws it.
        """
        before = self.script("return loadedStructures().length")
        self.broadcast({"type": "esmfold_pdb", "node_id": name[:-4], "pdb_url": f"/structures/{name}"})
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.script("await structureQueue; return loadedStructures().length") > before:
                break
            self.pump(0.01)
        else:
            self.fail(f"{name} was not loaded")
        listed = """
            await structureQueue;
            await cardNow();
            const shown = new Set([...byId('struct-list').querySelectorAll('.srow[data-ref]')].map(row => row.dataset.ref));
            return loadedStructures().every(structure => shown.has(structure.cell.transform.ref));
            """
        while time.monotonic() < deadline:
            if self.script(listed):
                return
            self.pump(0.01)
        self.fail(f"{name} was loaded, but the Structures card did not list it")


# Test-side readers of the page's Mol* state. Everything they return is plain JSON.
HELPERS = """
// Without WebGL, Mol* has no canvas, and a snapshot that includes the camera cannot be taken.
(() => {
    const snapshot = plugin.state.getSnapshot.bind(plugin.state);
    plugin.state.getSnapshot = params => snapshot({camera: !!plugin.canvas3d, ...params});
})();
window.layerState = function (index) {
    const structure = loadedStructures()[index];
    const model = structure.model.properties.cell.transform.params;
    const props = structure.properties.cell.transform.params;
    return {active: activeLayerId(structure), file: structureFile(structure),
            isMvs: model.properties['mvs-is-mvs-model'].isMvs,
            annotations: model.properties['mvs-annotations'].annotations.map(
                a => ({id: a.id, url: a.source.params.url, schema: a.schema})),
            modelAttach: model.autoAttach, tooltips: props.properties['mvs-annotation-tooltips'].tooltips,
            structureAttach: props.autoAttach,
            themes: structure.components.flatMap(c => c.representations.map(r => r.cell.transform.params.colorTheme))};
};
window.reprThemes = function () {
    return loadedStructures().map(s => s.components[0].representations[0].cell.transform.params.colorTheme);
};
window.colors = function (index, themeName, params) {
    const L = molstar.lib.structure;
    const data = loadedStructures()[index].cell.obj.data;
    const theme = plugin.representation.structure.themes.colorThemeRegistry.create(themeName, {structure: data}, params);
    const location = L.StructureElement.Location.create(data);
    const out = {};
    for (const unit of data.units) {
        location.unit = unit;
        for (const element of unit.elements) {
            location.element = element;
            if (L.StructureProperties.atom.label_atom_id(location) !== 'CA') continue;
            out[L.StructureProperties.residue.auth_seq_id(location)] =
                '#' + theme.color(location, false).toString(16).padStart(6, '0');
        }
    }
    return out;
};
// What Mol* shows for the pointer over residue `group` (counted from 0) of a structure.
window.tooltip = async function (index, group) {
    const repr = loadedStructures()[index].components[0].representations[0].cell.obj.data.repr;
    const loci = repr.getLoci({objectId: repr.renderObjects[0].id, instanceId: 0, groupId: group});
    plugin.managers.interactivity.lociHighlights.highlightOnly({loci, repr});
    await new Promise(resolve => setTimeout(resolve, 200));
    const labels = plugin.managers.lociLabels.getLabels().map(String);
    plugin.managers.interactivity.lociHighlights.clearHighlights();
    return labels;
};
window.fit = function (index) {
    const structure = loadedStructures()[index];
    const trace = s => readCaTrace((s.transform || s).cell.obj.data);
    const a = trace(loadedStructures()[0]), b = trace(structure);
    let sum = 0;
    const n = Math.min(a.coords.length, b.coords.length);
    for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) sum += (a.coords[i][d] - b.coords[i][d]) ** 2;
    const node = structure.transform ? structure.transform.cell.transform.params : null;
    return {transformed: !!structure.transform, rmsd: Math.sqrt(sum / n), matrix: node ? Array.from(node.transform.params.data) : null};
};
// The Colors tab as a person sees it: its buttons, the texts it says of the chosen coloring, and the legend over the canvas, which
// is the one place the colors of the coloring are drawn (the card has none: `cardColors` counts what it has of them, a bar or keys).
window.card = function () {
    const body = document.getElementById('color-body');
    const chips = [...body.querySelectorAll('.seg-btn')];
    const legend = body.querySelector('#color-legend');
    const compact = document.getElementById('canvas-legend');
    const text = node => (node ? node.textContent : null);
    const chosen = chips.find(chip => chip.querySelector('input').checked);
    const shown = compact.dataset.shown === '1';
    const title = shown ? compact.querySelector('.t') : null;
    return {
        title: text(document.getElementById('h-color')),
        chips: chips.map(chip => [chip.dataset.coloring, chip.querySelector('.seg-label').textContent, text(chip.querySelector('.cov')) || '']),
        selected: chosen ? chosen.dataset.coloring : null,
        legendTitle: title ? title.firstChild.textContent : null,
        legendUnit: title ? text(title.querySelector('small')) : null,
        bar: !!(shown && compact.querySelector('.ramp')),
        ends: shown ? [...compact.querySelectorAll('.ticks span:not(.tick-mark)')].map(s => s.textContent) : [],
        marks: shown ? [...compact.querySelectorAll('.tick-mark')].map(s => s.textContent) : [],
        keys: shown ? [...compact.querySelectorAll('.band')].map(k => k.textContent) : [],
        box: !!legend,
        cardColors: legend ? legend.querySelectorAll('.ramp, .ticks, .bands, .band, .t').length : 0,
        legendText: legend ? legend.textContent : null,
        legendNote: legend ? text(legend.querySelector('.legend-note')) : null,
        noData: legend ? text(legend.querySelector('.nodata span')) : null,
        caution: legend ? text(legend.querySelector('.caution')) : null,
        source: legend ? text(legend.querySelector('.src summary span')) : null,
        description: legend ? text(legend.querySelector('.src p')) : null,
        layerNote: text(body.querySelector('.empty-layers > summary > span, .empty-layers > span')),
        layerNotes: [...body.querySelectorAll('.empty-layers .empty-layer-list > div')].map(n => n.textContent),
        compact: {shown: compact.dataset.shown, title: text(compact.querySelector('.t')), ends: [...compact.querySelectorAll('.ticks span:not(.tick-mark)')].map(s => s.textContent)}
    };
};
window.cardNow = async function () { await renderColorCard(true); return card(); };
// The Representation tab as a person sees it: its chips in order, the one checked (the kind every structure shares), and its note.
window.repCard = function () {
    const body = document.getElementById('representation-body');
    const chips = [...body.querySelectorAll('.seg-btn')];
    const chosen = chips.find(chip => chip.querySelector('input').checked);
    const note = body.querySelector('.note-text');
    return {
        chips: chips.map(chip => [chip.dataset.representation, chip.querySelector('.seg-label').textContent]),
        checked: chosen ? chosen.dataset.representation : null,
        note: note ? note.textContent : null,
        group: body.querySelector('[role="radiogroup"]').getAttribute('aria-label'),
        hidden: body.hidden
    };
};
// What each structure shows of the kinds a person can set: its representation, opacity and colour theme (as Mol* has them).
window.drawn = function () {
    return loadedStructures().map(structure => ({
        name: structureName(structure), type: representationType(structure), opacity: structureOpacity(structure),
        theme: JSON.stringify(colorThemeOf(structure))
    }));
};
"""
