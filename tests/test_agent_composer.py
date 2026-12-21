"""Exercise the real Agent page (composer and model cards) in Qt WebEngine against a local HTTP fixture.

Run separately from suites that create a QCoreApplication. Set
AGENT_UI_SCREENSHOTS to a directory to save the responsive-layout checks.
"""
import atexit
import base64
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from types import SimpleNamespace
import unittest

# tests/__init__ already selects the offscreen platform; this must be set
# before Qt WebEngine starts Chromium. Its Chromium (140) has the Sanitizer API
# that browsers ship from Chrome 146 and Firefox 148 behind a flag, switched on
# so the page's setHTML path is tested beside its own sanitiser.
os.environ.setdefault('QTWEBENGINE_CHROMIUM_FLAGS', '--disable-gpu --enable-blink-features=SanitizerAPI')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, Qt, QTimer, QUrl
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from PySide6.QtWebEngineCore import QWebEngineScript
from PySide6.QtWebEngineWidgets import QWebEngineView
from http.server import ThreadingHTTPServer
from web_ui.agent import agent_backend
from web_ui.Plugin_Manager import WebPluginRegistry
from web_ui.Web_Server import MIME_TYPES, WebServerHandler
from tests.agent_fixtures import image_bytes

ROOT = Path(__file__).resolve().parents[1]
# The agent resources served by exact name. model_card.json is never among
# them: the real one holds the user's API keys.
AGENT_RESOURCES = {
    path.name for path in (ROOT / 'src/resources/agent').iterdir() if path.name != 'model_card.json'
}


class FixtureHandler(WebServerHandler):
    # Every path the page asked for, so a test can tell that something was never requested.
    requested = []

    def do_GET(self):
        self.requested.append(self.path)
        path = self.path.split('?')[0]
        name = path.rsplit('/', 1)[-1]
        if name == 'model_card.json':
            self._send_json(200, {'cards': [{'id': 'test', 'name': 'Test vision model', 'url': 'http://test', 'model': 'test'}]})
            return
        if path == '/agent':
            file = ROOT / 'src/web_ui/agent/agent.html'
        elif path == '/page_text.js':
            file = ROOT / 'src/web_ui/page_text.js'
        elif path.startswith('/agent_resource/') and name in AGENT_RESOURCES:
            file = ROOT / 'src/resources/agent' / name
        else:
            self.send_error(404)
            return
        # serve_file sends the page's Content-Security-Policy, so every test
        # here also runs under the real policy.
        self.serve_file(str(file), MIME_TYPES[file.suffix])


_AGENT_VIEW = None
_AGENT_SHUTDOWN_REGISTERED = False


def _navigate_blank(view, app, timeout=2.0):
    if view.url().toString() == 'about:blank':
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
        view.setUrl(QUrl('about:blank'))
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


def _shutdown_agent_view():
    global _AGENT_VIEW
    view = _AGENT_VIEW
    _AGENT_VIEW = None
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
        view.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
    except Exception:
        pass


def _get_agent_view():
    global _AGENT_VIEW, _AGENT_SHUTDOWN_REGISTERED
    app = QApplication.instance() or QApplication([])
    if _AGENT_VIEW is None:
        _AGENT_VIEW = QWebEngineView()
        _AGENT_VIEW.resize(1000, 800)
        _AGENT_VIEW.show()
        if not _AGENT_SHUTDOWN_REGISTERED:
            atexit.register(_shutdown_agent_view)
            _AGENT_SHUTDOWN_REGISTERED = True
    return app, _AGENT_VIEW


class ComposerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app, cls.view = _get_agent_view()
        cls.actions = []
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), FixtureHandler)
        cls.server.viewer = SimpleNamespace(communicator=SimpleNamespace(handle_action=cls.actions.append))
        # The page checks the images it attaches with the Agent plugin's own API route, registered as the Viewer's
        # plugin manager registers it; the handler answers it through the server's own checks.
        registry = WebPluginRegistry(cls.server.viewer)
        agent_backend.register_backend(registry, cls.server.viewer)
        cls.server.api_routes = registry.api_routes
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        cls.thread.start()
        cls._init_script = QWebEngineScript()
        cls._init_script.setInjectionPoint(QWebEngineScript.DocumentCreation)
        cls._init_script.setWorldId(QWebEngineScript.MainWorld)
        cls._init_script.setSourceCode('window.EventSource = class { close() {} };')
        cls.view.page().scripts().insert(cls._init_script)
        cls.view.resize(1000, 800)

    @classmethod
    def tearDownClass(cls):
        _navigate_blank(cls.view, cls.app)
        cls.view.page().scripts().remove(cls._init_script)
        cls.view.resize(1000, 800)
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def js(self, source):
        result = []
        loop = QEventLoop()

        def _on_result(value):
            result.append(value)
            if loop.isRunning():
                loop.quit()

        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        self.view.page().runJavaScript(source, _on_result)
        if not result:
            timer.start(5000)
            loop.exec()
        timer.stop()
        self.assertTrue(result, source)
        return result[0]

    def wait_for(self, source):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if self.js(source):
                return
            self.app.processEvents()
            time.sleep(.008)
        detail = self.js("document.getElementById('attachment-notice')?.textContent || ''")
        self.fail('Timed out: ' + source + '; ' + str(detail))

    def settle_frames(self, ms=40):
        """Await two animation frames plus a brief settle window for any pending microtask/error handler."""
        self.js(
            "window.__settled = false; "
            f"requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(() => {{ window.__settled = true; }}, {int(ms)}))); 1"
        )
        self.wait_for('window.__settled === true')

    def setUp(self):
        self.actions.clear()
        self.open_page()

    def open_page(self):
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
            self.view.load(QUrl(f'http://127.0.0.1:{self.server.server_port}/agent'))
            if not loaded:
                timer.start(10_000)
                loop.exec()
        finally:
            timer.stop()
            try:
                self.view.loadFinished.disconnect(_on_finished)
            except (RuntimeError, TypeError):
                pass
        self.assertEqual(loaded, [True])
        self.wait_for("typeof modelCards !== 'undefined' && modelCards.length === 1 && document.getElementById('capture-viewer-btn').onclick !== null")
        self.js("updateLLMState({llm_loaded:true, llm_model_name:'Test vision model'}, true)")

    def file_expression(self, fmt='PNG', animated=False, size=(20, 10), name='image.png'):
        encoded = base64.b64encode(image_bytes(fmt, animated, size)).decode()
        mime = {'PNG': 'png', 'JPEG': 'jpeg', 'GIF': 'gif', 'WEBP': 'webp', 'BMP': 'bmp', 'AVIF': 'avif'}[fmt]
        return f"new File([Uint8Array.from(atob('{encoded}'), c=>c.charCodeAt(0))], {json.dumps(name)}, {{type:'image/{mime}'}})"

    def test_capture_remove_correlation_and_send(self):
        self.js("document.getElementById('chat-input-field').value='Look at these'; captureViewerAttachment(); captureViewerAttachment()")
        self.wait_for('captureRequests.size === 2')
        encoded = base64.b64encode(image_bytes()).decode()
        self.js(f"handleServerEvent({{type:'agent_capture',capture_token:'another-browser',image_base64:'{encoded}'}})")
        self.assertEqual(self.js("document.querySelectorAll('#attachment-tray img').length"), 0)
        self.js(f"Array.from(captureRequests.keys()).forEach(token => handleServerEvent({{type:'agent_capture',capture_token:token,image_base64:'{encoded}'}}))")
        self.assertEqual(self.js("document.querySelectorAll('#chat-log img').length"), 0)
        self.assertEqual(self.js("document.querySelectorAll('#attachment-tray img').length"), 2)
        self.js("document.querySelector('#attachment-tray button').click()")
        self.assertEqual(self.js('pendingAttachments.length'), 1)
        self.js('sendAgentQuery(); sendAgentQuery()')
        self.wait_for('pendingSubmission !== null')
        self.js("handleServerEvent({type:'agent_accepted',submission_id:pendingSubmission.submission_id})")
        self.assertEqual(self.js("document.querySelectorAll('#chat-log img').length"), 1)
        self.assertEqual(self.js('pendingAttachments.length'), 0)
        self.assertTrue(self.js("document.getElementById('chat-input-field').disabled"))
        self.js("handleServerEvent({type:'agent_response',submission_id:pendingSubmission.submission_id,explanation:'Image received'})")
        self.wait_for("!document.getElementById('chat-send-btn').disabled")
        queries = [item for item in self.actions if item['action'] == 'agent_query']
        self.assertEqual(len(queries), 1)
        self.assertEqual(len(queries[0]['attachments']), 1)

    def test_drop_paste_conversion_rejection_and_order(self):
        first = self.file_expression(size=(2000, 1000), name='first.png')
        second = self.file_expression('JPEG', name='second.jpg')
        self.js(f"var dt = new DataTransfer(); dt.items.add({first}); dt.items.add({second}); document.getElementById('chat-composer').dispatchEvent(new DragEvent('drop', {{dataTransfer:dt,bubbles:true,cancelable:true}}))")
        self.wait_for('pendingAttachments.length === 2 && pendingAttachments.every(i=>!i.processing)')
        self.assertEqual(self.js('pendingAttachments.map(i=>i.name).join(",")'), 'first.png,second.jpg')
        self.wait_for("document.querySelector('#attachment-tray img').naturalWidth === 1600")
        self.assertEqual(self.js("document.querySelector('#attachment-tray img').naturalHeight"), 800)
        gif = self.file_expression('GIF', True, name='animation.gif')
        self.js(f"addImageFiles([{gif}, new File(['text'], 'note.txt', {{type:'text/plain'}})])")
        self.wait_for('pendingAttachments.every(i=>!i.processing)')
        self.assertEqual(self.js('pendingAttachments.length'), 2)
        self.assertTrue(self.js("document.getElementById('attachment-notice').textContent.length > 0"))
        self.js(f"var clip = new DataTransfer(); clip.items.add({second}); document.getElementById('chat-input-field').dispatchEvent(new ClipboardEvent('paste', {{clipboardData:clip,bubbles:true,cancelable:true}}))")
        self.wait_for('pendingAttachments.length === 3 && pendingAttachments.every(i=>!i.processing)')
        self.assertTrue(self.js("var plain = new DataTransfer(); plain.setData('text/plain','hello'); document.getElementById('chat-input-field').dispatchEvent(new ClipboardEvent('paste',{clipboardData:plain,bubbles:true,cancelable:true}))"))

    def test_failure_retry_history_and_clear(self):
        self.js(f'addImageFiles([{self.file_expression()}])')
        self.wait_for('pendingAttachments.length === 1 && !pendingAttachments[0].processing')
        self.js('sendAgentQuery()')
        original_id = self.js('pendingSubmission.submission_id')
        self.js('submissionTransportFailed(pendingSubmission); sendAgentQuery()')
        self.assertEqual(self.js('pendingSubmission.submission_id'), original_id)
        self.js("handleServerEvent({type:'agent_accepted',submission_id:pendingSubmission.submission_id}); handleServerEvent({type:'agent_error',submission_id:pendingSubmission.submission_id,error:'Vision unsupported'})")
        self.assertEqual(self.js('pendingAttachments.length'), 1)
        self.assertEqual(self.js("document.querySelectorAll('#chat-log .msg-user').length"), 0)
        self.js("renderHistory([{role:'user',content:'old text'},{role:'user',content:'',attachments:pendingAttachments}])")
        self.assertEqual(self.js("document.querySelectorAll('#chat-log img').length"), 1)
        self.js("document.getElementById('clear-chat-btn').click()")
        self.assertIn('will be lost', self.js("document.getElementById('clear-chat-dialog').open && document.getElementById('clear-chat-text').textContent"))
        self.js("document.querySelector('#clear-chat-dialog button[value=cancel]').click()")
        self.wait_for("!document.getElementById('clear-chat-dialog').open")
        self.settle_frames(10)
        self.assertEqual(self.js('pendingAttachments.length'), 1)
        self.js("document.getElementById('clear-chat-btn').click(); document.querySelector('#clear-chat-dialog button[value=clear]').click()")
        self.wait_for('pendingAttachments.length === 0')
        self.assertEqual(self.js("document.querySelectorAll('#chat-log img').length"), 0)

    def test_a_turn_dropped_with_its_model_stops_the_spinner_and_returns_the_draft(self):
        # The event is the one agent_backend sends when the model is switched
        # or turned off during a turn, whether from this page or the console.
        self.js("document.getElementById('chat-input-field').value = 'select cluster 1'; sendAgentQuery()")
        self.wait_for('pendingSubmission !== null')
        self.js("handleServerEvent({type:'agent_accepted',submission_id:pendingSubmission.submission_id}); handleServerEvent({type:'agent_thinking',model_name:'Test vision model',submission_id:pendingSubmission.submission_id})")
        self.assertTrue(self.js("document.getElementById('thinking-bubble') !== null"))
        self.assertEqual(self.js("document.getElementById('chat-input-field').value"), '')

        self.js("handleServerEvent({type:'agent_error',submission_id:pendingSubmission.submission_id,error:'The agent turn was stopped because the model was changed or switched off.'}); handleServerEvent({type:'backend_state',llm_loaded:true,llm_model_name:'Other model'})")
        self.assertTrue(self.js("document.getElementById('thinking-bubble') === null"))
        self.assertTrue(self.js('pendingSubmission === null'))
        self.assertEqual(self.js("document.getElementById('chat-input-field').value"), 'select cluster 1')
        self.assertIn('stopped', self.js("document.querySelector('#chat-log .msg-error').textContent"))
        self.assertFalse(self.js("document.getElementById('chat-send-btn').disabled"))

    def test_limits_clear_during_processing_and_layout(self):
        self.js(f'addImageFiles(Array.from({{length:11}},()=>{self.file_expression()}))')
        self.wait_for('pendingAttachments.length === 10 && pendingAttachments.every(i=>!i.processing)')
        self.assertIn('10', self.js("document.getElementById('attachment-notice').textContent"))
        for width in (1000, 390):
            self.view.resize(width, 800)
            self.wait_for(f'window.innerWidth === {width}')
            if os.environ.get('AGENT_UI_SCREENSHOTS'):
                QTest.qWait(150)  # Allow Chromium's compositor to present the new size.
            else:
                self.settle_frames(0)
            self.assertTrue(self.js("document.getElementById('chat-composer').getBoundingClientRect().right <= innerWidth"))
            self.assertTrue(self.js("document.getElementById('chat-send-btn').getBoundingClientRect().right <= innerWidth"))
            self.assertTrue(self.js("document.getElementById('chat-send-btn').getBoundingClientRect().bottom <= innerHeight"))
            folder = os.environ.get('AGENT_UI_SCREENSHOTS')
            if folder:
                Path(folder).mkdir(parents=True, exist_ok=True)
                self.app.processEvents()
                self.view.grab().save(str(Path(folder) / f'agent-composer-{width}.png'))
        self.js('clearAttachmentDraft(); captureViewerAttachment(); clearAttachmentDraft()')
        self.assertEqual(self.js('captureRequests.size'), 0)
        self.assertEqual(self.js('pendingAttachments.length'), 0)

    def test_reconnect_restores_sent_images_without_duplicates(self):
        self.js(f'addImageFiles([{self.file_expression()}])')
        self.wait_for('pendingAttachments.length === 1 && !pendingAttachments[0].processing')
        self.js("sendAgentQuery(); handleServerEvent({type:'agent_accepted',submission_id:pendingSubmission.submission_id})")
        self.js("handleServerEvent({type:'init',data:{llm_loaded:true,llm_model_name:'Test vision model',llm_history:[]}})")
        self.assertEqual(self.js("document.querySelectorAll('#chat-log img').length"), 1)
        self.js("var completed = [{role:'user',content:'',attachments:pendingSubmission.attachments,submission_id:pendingSubmission.submission_id},{role:'assistant',content:'seen'}]; handleServerEvent({type:'init',data:{llm_loaded:true,llm_model_name:'Test vision model',llm_history:completed}})")
        self.assertTrue(self.js('pendingSubmission === null'))
        self.assertEqual(self.js("document.querySelectorAll('#chat-log img').length"), 1)
        self.assertFalse(self.js("document.getElementById('chat-send-btn').disabled"))

    def test_buttons_stretch_with_multiline_input(self):
        for width in (1000, 390):
            self.view.resize(width, 800)
            self.wait_for(f'window.innerWidth === {width}')
            self.js("var input = document.getElementById('chat-input-field'); input.value = 'First line\\nSecond line\\nThird line\\nFourth line'; input.dispatchEvent(new Event('input'))")
            self.assertTrue(self.js("['capture-viewer-btn','chat-send-btn'].every(id => Math.abs(document.getElementById(id).getBoundingClientRect().height - document.getElementById('chat-input-field').getBoundingClientRect().height) < 1)"))
            # Capture Viewer: a camera and a one-line label, or where the label
            # would squeeze the input, the camera alone, named by its title.
            capture = json.loads(self.js("""JSON.stringify((() => {
                const button = document.getElementById('capture-viewer-btn');
                const label = button.querySelector('.btn-label');
                return {
                    shown: label.getClientRects().length > 0,
                    lines: label.getBoundingClientRect().height / parseFloat(getComputedStyle(label).fontSize),
                    icon: button.querySelector('use').getAttribute('href'),
                    names: [button.title, button.getAttribute('aria-label')],
                    input: document.getElementById('chat-input-field').getBoundingClientRect().width,
                };
            })())"""))
            self.assertEqual(capture['shown'], width == 1000)
            if capture['shown']:
                self.assertLess(capture['lines'], 1.6)
            self.assertEqual(capture['icon'], '#i-camera')
            self.assertEqual(capture['names'], ['Capture Viewer', 'Capture Viewer'])
            self.assertGreater(capture['input'], 600 if width == 1000 else 180)

    def test_the_message_box_fits_its_text_wherever_the_text_came_from(self):
        """The box was 40 px, which one line overflowed by a pixel, so a short line showed a scroll
        bar. It grew only as you typed: a draft given back after an error came back in one line's
        height, a narrower window wrapped the text inside a box that kept its height, and a box
        emptied by Send stayed as tall as the message until the reply."""
        box = """JSON.stringify((() => {
            const field = document.getElementById('chat-input-field');
            return {height: Math.round(field.getBoundingClientRect().height), fits: field.scrollHeight <= field.clientHeight,
                    send: Math.round(document.getElementById('chat-send-btn').getBoundingClientRect().height)};
        })())"""
        self.addCleanup(self.view.resize, 1000, 800)
        self.view.resize(1000, 800)
        self.wait_for('window.innerWidth === 1000')
        self.js("document.getElementById('chat-input-field').focus()")
        QTest.keyClicks(self.view.focusProxy(), 'select cluster 1')
        QTest.qWait(50)
        self.assertEqual(json.loads(self.js(box)), {'height': 40, 'fits': True, 'send': 40})

        # Text the page puts in, with no input event, and the same text wrapped by a narrower window.
        text = 'Fold the selected sequences with ESMFold and colour them by pLDDT. ' * 2
        self.js(f"document.getElementById('chat-input-field').value = {json.dumps(text)}")
        wide = json.loads(self.js(box))
        self.view.resize(390, 800)
        self.wait_for('window.innerWidth === 390')
        self.wait_for(f"Math.round(document.getElementById('chat-input-field').getBoundingClientRect().height) > {wide['height']}")
        narrow = json.loads(self.js(box))
        self.assertTrue(wide['fits'] and narrow['fits'])
        self.assertGreater(narrow['height'], wide['height'])
        self.assertEqual(narrow['send'], narrow['height'])

        self.view.resize(1000, 800)
        self.wait_for('window.innerWidth === 1000')
        self.js("document.getElementById('chat-input-field').value = 'First line\\nSecond line\\nThird line\\nFourth line'; sendAgentQuery()")
        self.wait_for('pendingSubmission !== null')
        self.js("handleServerEvent({type:'agent_accepted',submission_id:pendingSubmission.submission_id})")
        self.assertEqual(json.loads(self.js(box))['height'], 40)
        self.js("handleServerEvent({type:'agent_error',submission_id:pendingSubmission.submission_id,error:'stopped'})")
        returned = json.loads(self.js(box))
        self.assertTrue(returned['fits'])
        self.assertGreater(returned['height'], 90)

    def sanitizer_paths(self):
        """The page's two ways of cleaning a reply, each a wrapper for a JavaScript expression: the
        Sanitizer API's setHTML where the browser has it, and the page's own sanitiser where it does not."""
        paths = {'own': lambda source: (
            "(() => { const saved = Object.getOwnPropertyDescriptor(Element.prototype, 'setHTML');"
            " delete Element.prototype.setHTML;"
            f" try {{ return {source}; }} finally {{ if (saved) Object.defineProperty(Element.prototype, 'setHTML', saved); }} }})()")}
        if self.js("'setHTML' in Element.prototype"):
            paths['setHTML'] = lambda source: source
        else:
            print('\nThis Qt WebEngine has no Sanitizer API: only the page\'s own sanitiser is tested.', file=sys.stderr)
        return paths

    def test_explanation_markup_is_inert(self):
        explanation = '\n\n'.join([
            'Raw <img src="missing.png" onerror="window.pwned = 1"> stays text.',
            '<div onmouseover="window.pwned = 2">Block HTML</div>',
            '[script](javascript:window.pwned=3) [entity](javascript&#58;window.pwned=4) '
            '[case](JaVaScRiPt:window.pwned=5) <javascript:window.pwned=6> '
            '[data](data:text/html,hi) [vb](vbscript:msgbox(1))',
            '![bad image](javascript:window.pwned=7) ![svg image](data:image/svg+xml,%3Csvg/%3E) ![relative](chart.png)',
            '[docs](https://example.org/docs) [local](help/page.html)',
            '```python\nprint("<b>")\n```',
            '| a | b |\n|---|:-:|\n| 1 | 2 |',
        ])
        # runJavaScript only converts primitive results, so the report is JSON.
        report = """(() => {
            const elements = Array.from(document.querySelectorAll('#chat-log *'));
            const message = document.querySelector('#chat-log .msg-agent');
            return JSON.stringify({
                handlers: elements.flatMap(el => el.getAttributeNames().filter(name => name.startsWith('on'))),
                schemes: elements.flatMap(el => ['href', 'src'].filter(name => el.hasAttribute(name))
                    .map(name => new URL(el.getAttribute(name), document.baseURI).protocol)),
                links: Array.from(message.querySelectorAll('a')).map(a => a.getAttribute('href')),
                images: Array.from(message.querySelectorAll('img')).map(img => img.getAttribute('src')),
                code: message.querySelector('pre code.language-python')?.textContent,
                centered: Array.from(message.querySelectorAll('[align=center]')).map(cell => cell.textContent),
                text: message.textContent,
                pwned: window.pwned ?? null,
            });
        })()"""
        deliveries = {
            'response': "handleServerEvent({type:'agent_response',explanation:%s})",
            'history': "handleServerEvent({type:'init',data:{llm_loaded:true,llm_model_name:'Test vision model',"
                       "llm_history:[{role:'assistant',explanation:%s}]}})",
        }
        for sanitizer, run in self.sanitizer_paths().items():
            for path, event in deliveries.items():
                with self.subTest(sanitizer=sanitizer, path=path):
                    self.js("document.getElementById('chat-log').replaceChildren(); window.pwned = undefined")
                    FixtureHandler.requested.clear()
                    self.js(run((event % json.dumps(explanation)) + ', true'))
                    self.settle_frames(40)  # A rendered <img onerror> would fire once its load fails.
                    result = json.loads(self.js(report))
                    self.assertEqual(result['handlers'], [])
                    self.assertLessEqual(set(result['schemes']), {'http:', 'https:', 'data:'})
                    self.assertEqual(result['links'], ['https://example.org/docs', 'help/page.html'])
                    # An image the reply carries is shown; one it would fetch is shown as its text, and never fetched.
                    self.assertEqual(result['images'], ['data:image/svg+xml,%3Csvg/%3E'])
                    self.assertFalse([path for path in FixtureHandler.requested if 'png' in path], FixtureHandler.requested)
                    self.assertIsNone(result['pwned'])
                    for shown in ('<img src="missing.png" onerror="window.pwned = 1">',
                                  '<div onmouseover="window.pwned = 2">Block HTML</div>',
                                  'script entity case javascript:window.pwned=6 data vb',
                                  'bad image  relative'):
                        self.assertIn(shown, result['text'])
                    self.assertEqual(result['code'], 'print("<b>")\n')
                    self.assertEqual(result['centered'], ['b', '2'])

    def test_both_sanitisers_leave_the_pages_markdown_as_marked_wrote_it(self):
        # Everything marked writes for a reply; a 1x1 PNG stands for an image the reply carries.
        markdown = '\n\n'.join([
            '# One', '## Two', '### Three', '#### Four', '##### Five', '###### Six',
            'Some **bold**, *em*, ~~gone~~ and `code`,\nbroken there, a [link](https://example.org/docs "The docs"), '
            '[mail](mailto:help@example.org), [a section](#section) and [a page](help/page.html).',
            '- one\n- two\n  - nested', '3. three\n4. four', '- [x] done\n- [ ] to do', '> quoted',
            '```python\nprint("<b>")\n```', '| a | b | c |\n|---|:-:|--:|\n| 1 | 2 | 3 |', '---',
            '![dot](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII= "A dot")',
        ])
        rendered = {}
        for sanitizer, run in self.sanitizer_paths().items():
            rendered[sanitizer] = self.js(run(f"(() => {{ const box = document.createElement('div');"
                                              f" box.appendChild(renderExplanation({json.dumps(markdown)})); return box.innerHTML; }})()"))
        # marked's own markup, read by the browser, with nothing taken out.
        written = self.js(f"(() => {{ const raw = document.createElement('template'); raw.innerHTML = marked.parse({json.dumps(markdown)});"
                          " return raw.innerHTML; })()")
        for sanitizer, html in rendered.items():
            with self.subTest(sanitizer=sanitizer):
                self.assertEqual(html, written)
        for element in ('<h1>', '<h6>', '<strong>', '<em>', '<del>', '<code>', '<br>', '<ol start="3">', '<ul>', '<li>',
                        '<input checked="" disabled="" type="checkbox">', '<blockquote>', '<pre><code class="language-python">',
                        '<th align="center">', '<td align="right">', '<hr>', 'href="mailto:help@example.org"',
                        'href="#section"', 'href="help/page.html"', 'title="The docs"', '<img src="data:image/png;base64,'):
            self.assertIn(element, written)

    def test_markup_that_is_not_markdown_is_taken_out_of_a_reply(self):
        # marked writes no such markup (its html renderer shows raw HTML as text), so it is handed
        # to the sanitisers directly, as a renderer that let it through would.
        port = self.server.server_port
        markup = (
            '<p id="kept" class="note" style="color: red" data-x="1" onclick="window.pwned = 1">kept <b>bold</b> <span>plain</span></p>'
            '<script>window.pwned = 2</script><style>body { display: none }</style>'
            '<iframe src="frame.html"></iframe><object data="object.bin"></object><embed src="embed.bin">'
            '<template><img src="template.png"></template><svg><a href="javascript:window.pwned = 3"><text>in svg</text></a></svg>'
            '<math><mi>in math</mi></math><!-- a comment -->'
            '<img src="relative.png" onerror="window.pwned = 4" alt="relative image">'
            '<img src="/rooted.png" alt="rooted image">'
            f'<img src="http://127.0.0.1:{port}/absolute.png" alt="absolute image">'
            '<img src="data:image/gif;base64,R0lGODlhAQABAAAAACw=" alt="inline image">'
            '<input type="image" src="input.png" alt="input">'
            '<a href="javascript:window.pwned = 5" onclick="window.pwned = 6">script link</a> '
            '<a href=" JaVa&#x09;sCrIpT:window.pwned = 7">spaced link</a> '
            '<a href="mailto:help@example.org">mail</a> <a href="#here">here</a>'
        )
        report = """JSON.stringify((() => {
            const box = document.createElement('div');
            const renderer = window.marked;
            window.marked = {parse: () => %s};
            try { box.appendChild(renderExplanation('ignored')); } finally { window.marked = renderer; }
            document.getElementById('chat-log').appendChild(box);
            const elements = Array.from(box.querySelectorAll('*'));
            return {
                names: [...new Set(elements.map(element => element.localName))].sort(),
                attributes: [...new Set(elements.flatMap(element => element.getAttributeNames()))].sort(),
                images: Array.from(box.querySelectorAll('img'), img => img.alt),
                links: Array.from(box.querySelectorAll('a'), a => a.getAttribute('href')),
                comments: document.createTreeWalker(box, NodeFilter.SHOW_COMMENT).nextNode() !== null,
                text: box.textContent,
            };
        })())""" % json.dumps(markup)
        unfetched = ('frame.html', 'object.bin', 'embed.bin', 'template.png', 'relative.png', 'rooted.png', 'absolute.png', 'input.png')
        for sanitizer, run in self.sanitizer_paths().items():
            with self.subTest(sanitizer=sanitizer):
                self.js("document.getElementById('chat-log').replaceChildren(); window.pwned = undefined")
                FixtureHandler.requested.clear()
                result = json.loads(self.js(run(report)))
                self.settle_frames(40)  # A rendered <img onerror> would fire once its load fails.
                self.assertTrue(self.js('window.pwned === undefined'))
                self.assertFalse([path for path in FixtureHandler.requested if path.lstrip('/').startswith(unfetched)],
                                 FixtureHandler.requested)
                self.assertLessEqual(set(result['names']), {'p', 'img', 'a'})
                # A class other than a code block's language goes too: the page's own would dress a reply up.
                self.assertLessEqual(set(result['attributes']), {'src', 'alt', 'href'})
                self.assertEqual(result['images'], ['inline image'])
                self.assertEqual(result['links'], ['mailto:help@example.org', '#here'])
                self.assertFalse(result['comments'])
                for gone in ('window.pwned', 'display: none', 'in svg', 'in math'):
                    self.assertNotIn(gone, result['text'])
                for shown in ('kept', 'relative image', 'rooted image', 'absolute image', 'script link', 'spaced link', 'mail', 'here'):
                    self.assertIn(shown, result['text'])
                if sanitizer == 'own':
                    # The page's own sanitiser gives way to the text of an element it does not know...
                    self.assertIn('kept bold plain', result['text'])
                else:
                    # ...where the Sanitizer API drops it with its text.
                    self.assertNotIn('bold', result['text'])
        # Without marked, the reply is its text, line breaks kept.
        plain = json.loads(self.js("""JSON.stringify((() => {
            const renderer = window.marked;
            window.marked = undefined;
            const box = document.createElement('div');
            try { box.appendChild(renderExplanation('<b>one</b>\\ntwo')); } finally { window.marked = renderer; }
            return {html: box.innerHTML, text: box.textContent};
        })())"""))
        self.assertEqual(plain, {'html': '&lt;b&gt;one&lt;/b&gt;<br>two', 'text': '<b>one</b>two'})

    def test_the_pages_own_messages_hold_text_as_text(self):
        hostile = '<img src="x.png" onerror="window.pwned = 1"> & <b>bold</b>'
        self.js(f"appendSystemMsg({json.dumps(hostile)}); appendErrorMsg({json.dumps(hostile)}); setAgentThinking({json.dumps(hostile)})")
        self.settle_frames(40)
        report = json.loads(self.js("""JSON.stringify({
            system: document.querySelector('#chat-log .msg-system').textContent,
            error: document.querySelector('#chat-log .msg-error').textContent,
            bold: Array.from(document.querySelectorAll('#chat-log .msg-error b'), b => b.textContent),
            thinking: document.querySelector('#thinking-bubble .thinking-text').textContent,
            spinner: document.querySelectorAll('#thinking-bubble svg.icon-spin').length,
            images: document.querySelectorAll('#chat-log img').length,
            pwned: window.pwned ?? null,
        })"""))
        self.assertEqual(report, {'system': hostile, 'error': 'Error: ' + hostile, 'bold': ['Error:'],
                                  'thinking': f'Thinking ({hostile})...', 'spinner': 1, 'images': 0, 'pwned': None})

    def test_content_security_policy_blocks_injected_markup(self):
        # Markup that bypassed the renderer still cannot run script: the page's
        # inline <script> is allowed by hash, injected handlers and URLs are not.
        self.js("window.violations = []; document.addEventListener('securitypolicyviolation', e => violations.push(e.effectiveDirective));"
                "document.body.insertAdjacentHTML('beforeend', '<img src=\"missing.png\" onerror=\"window.pwned = 1\"><a id=\"bad\" href=\"javascript:window.pwned = 2\">x</a>');"
                "document.getElementById('bad').click()")
        self.wait_for('violations.length >= 2')
        self.assertFalse(self.js("'pwned' in window"))
        self.assertTrue(self.js("violations.every(directive => directive.startsWith('script-src'))"))

    def test_the_theme_button_switches_the_palette_and_its_icon(self):
        state = """JSON.stringify({
            theme: document.documentElement.dataset.theme,
            label: document.getElementById('theme-toggle-btn').textContent,
            icon: document.querySelector('#theme-toggle-btn use').getAttribute('href'),
            page: getComputedStyle(document.body).backgroundColor,
            card: getComputedStyle(document.querySelector('header')).backgroundColor,
            primary: getComputedStyle(document.documentElement).getPropertyValue('--primary').trim(),
        })"""
        # The page remembers the choice for the next page this view loads.
        self.addCleanup(self.js, "localStorage.removeItem('ssn_theme')")
        self.js("document.documentElement.dataset.theme = 'light'; updateThemeBtn('light')")
        light = json.loads(self.js(state))
        self.js("document.getElementById('theme-toggle-btn').click()")
        dark = json.loads(self.js(state))
        # Purple's colours, the default theme colour's: its accents on the greys every colour shares.
        self.assertEqual(light, {'theme': 'light', 'label': 'Dark Mode', 'icon': '#i-moon',
                                 'page': 'rgb(250, 250, 250)', 'card': 'rgb(255, 255, 255)', 'primary': '#5b5bd6'})
        self.assertEqual(dark, {'theme': 'dark', 'label': 'Light Mode', 'icon': '#i-sun',
                                'page': 'rgb(9, 9, 11)', 'card': 'rgb(24, 24, 27)', 'primary': '#8289ff'})
        self.js("document.getElementById('theme-toggle-btn').click()")
        self.assertEqual(json.loads(self.js(state))['theme'], 'light')

    def test_a_saved_theme_is_in_place_before_the_page_can_be_drawn(self):
        # The theme chosen last, here or on the Metadata page, is set when the
        # page's <body> first exists, so a dark page never shows light first.
        probe = QWebEngineScript()
        probe.setInjectionPoint(QWebEngineScript.DocumentCreation)
        probe.setWorldId(QWebEngineScript.MainWorld)
        probe.setSourceCode(
            "new MutationObserver((records, observer) => {"
            "  if (!document.body) return;"
            "  window.themeWhenDrawable = document.documentElement.getAttribute('data-theme');"
            "  observer.disconnect();"
            "}).observe(document, {childList: true, subtree: true});"
        )
        self.view.page().scripts().insert(probe)
        self.addCleanup(self.view.page().scripts().remove, probe)
        self.addCleanup(self.js, "localStorage.removeItem('ssn_theme')")
        for theme, icon in (('dark', '#i-sun'), ('light', '#i-moon')):
            self.js(f"localStorage.setItem('ssn_theme', '{theme}')")
            self.open_page()
            with self.subTest(theme=theme):
                self.assertEqual(self.js('window.themeWhenDrawable'), theme)
                self.assertEqual(self.js("document.querySelector('#theme-toggle-btn use').getAttribute('href')"), icon)

    def test_every_icon_draws_a_symbol_of_the_pages_sprite(self):
        # The page in the states that show icons: the cards panel with a card
        # open and its key shown, a reply with its reasoning and commands, and
        # the next turn in progress.
        self.js("document.getElementById('models-panel-btn').click();"
                "document.querySelector('.model-card-header').click();"
                "document.querySelector('.show-key-btn').click();"
                "appendAgentMsg('Done', 'select 1', null, '', 'Because');"
                "document.querySelector('.thought-box-header').click();"
                "setAgentThinking('Test vision model');"
                "reserveAttachment('shot.png')")
        # runJavaScript only converts primitive results, so the report is JSON.
        report = json.loads(self.js("""JSON.stringify({
            symbols: Array.from(document.querySelectorAll('.icon-sprite symbol'), symbol => '#' + symbol.id),
            icons: Array.from(document.querySelectorAll('svg.icon use'))
                .filter(use => use.closest('svg').getClientRects().length)
                .map(use => [use.getAttribute('href'), use.getBBox().width]),
            keyButton: document.querySelector('.show-key-btn').title,
            removeAttachment: document.querySelector('#attachment-tray button use').getAttribute('href'),
            text: document.body.innerText,
        })"""))
        shown = {href for href, _ in report['icons']}
        self.assertLessEqual({'#i-bot', '#i-moon', '#i-settings', '#i-x', '#i-plus', '#i-save', '#i-send',
                              '#i-menu', '#i-trash-2', '#i-chevron-down', '#i-eye-off', '#i-copy',
                              '#i-loader-circle', '#i-camera'}, shown)
        self.assertEqual(report['removeAttachment'], '#i-x')
        self.assertLessEqual(shown, set(report['symbols']))
        for href, width in report['icons']:
            with self.subTest(icon=href):
                self.assertGreater(width, 0)  # Its symbol was found, and has shapes to draw.
        self.assertEqual(report['keyButton'], 'Hide')
        for glyph in '🤖🌙☀⚙✕×💾✓☰⏳▾▴▶▼':
            self.assertNotIn(glyph, report['text'])

    def press(self, key, modifier=Qt.NoModifier):
        """A key pressed on the page, delivered as Qt delivers the user's."""
        if not self.js('Boolean(window.__painted)'):
            self.js('window.__painted = false; requestAnimationFrame(() => requestAnimationFrame(() => { window.__painted = true; })); 1')
            self.wait_for('window.__painted === true')
        QTest.keyClick(self.view.focusProxy(), key, modifier)
        QTest.qWait(50)

    def active(self):
        return self.js("document.activeElement.id || document.activeElement.className")

    def keydown(self, target, init, key_code=None):
        """Dispatch a keydown on target; whether the page let it do what it does by default."""
        code = f"Object.defineProperty(event, 'keyCode', {{value: {key_code}}});" if key_code else ''
        return self.js(f"(() => {{ const event = new KeyboardEvent('keydown', {{bubbles: true, cancelable: true, ...{init}}}); {code}"
                       f" return {target}.dispatchEvent(event); }})()")

    def test_an_enter_that_confirms_an_input_method_candidate_does_not_send(self):
        field = "document.getElementById('chat-input-field')"
        self.js(f"{field}.value = 'ni hao'; {field}.focus()")
        # Pinyin's Enter that confirms a candidate: composing, or keyCode 229 where the
        # composition ended first (Safari). The IME has it, so the page leaves it be.
        for init, key_code in (("{key: 'Enter', isComposing: true}", None), ("{key: 'Enter'}", 229)):
            with self.subTest(init=init, key_code=key_code):
                self.assertTrue(self.keydown(field, init, key_code))
                self.assertTrue(self.js('pendingSubmission === null'))
        # Shift+Enter is a new line, the page's to leave alone too; Enter alone sends.
        self.assertTrue(self.keydown(field, "{key: 'Enter', shiftKey: true}"))
        self.assertTrue(self.js('pendingSubmission === null'))
        self.press(Qt.Key_Return)
        self.wait_for('pendingSubmission !== null')
        self.assertEqual(self.js('pendingSubmission.query'), 'ni hao')

    def test_tab_moves_on_from_the_custom_options_field(self):
        self.js("document.getElementById('models-panel-btn').click(); document.querySelector('.model-card-header').click()")
        options = "document.querySelector('.card-options')"
        self.js(f"{options}.value = '{{\"top_p\": 1}}'; {options}.focus()")
        for init in ("{key: 'Tab'}", "{key: 'Tab', shiftKey: true}"):
            with self.subTest(init=init):
                self.assertTrue(self.keydown(options, init))
        self.press(Qt.Key_Tab)
        self.assertNotEqual(self.active(), 'card-options')
        self.js(f"{options}.focus()")
        self.press(Qt.Key_Backtab, Qt.ShiftModifier)
        self.assertNotEqual(self.active(), 'card-options')
        self.assertEqual(self.js(f'{options}.value'), '{"top_p": 1}')

    def test_the_thought_process_is_a_disclosure_the_keyboard_opens(self):
        self.js("appendAgentMsg('Done', '', null, '', '<b>Because</b>')")
        state = """JSON.stringify((() => {
            const box = document.querySelector('.thought-box'), summary = box.querySelector('summary');
            const content = box.querySelector('.thought-box-content');
            return {tag: box.localName, first: box.firstElementChild === summary, name: summary.textContent, open: box.open,
                    shown: content.checkVisibility(), text: content.textContent, bold: content.querySelectorAll('b').length,
                    chevron: getComputedStyle(summary.querySelector('.thought-box-toggle')).transform};
        })())"""
        closed = json.loads(self.js(state))
        self.assertEqual({key: closed[key] for key in ('tag', 'first', 'name', 'open', 'shown')},
                         {'tag': 'details', 'first': True, 'name': 'Thought Process', 'open': False, 'shown': False})
        # The model's text is shown as text.
        self.assertEqual((closed['text'], closed['bold']), ('<b>Because</b>', 0))
        self.assertNotEqual(closed['chevron'], 'none')
        # A summary is in the Tab order, and Enter or Space opens and closes it.
        self.js("document.querySelector('.thought-box summary').focus()")
        self.assertEqual(self.active(), 'thought-box-header')
        self.press(Qt.Key_Return)
        opened = json.loads(self.js(state))
        self.assertEqual((opened['open'], opened['shown']), (True, True))
        self.wait_for("getComputedStyle(document.querySelector('.thought-box-toggle')).transform === 'none'")
        self.press(Qt.Key_Space)
        self.assertEqual(json.loads(self.js(state))['open'], False)

    def test_the_closed_models_panel_is_out_of_reach(self):
        panel = """JSON.stringify((() => {
            const panel = document.getElementById('models-panel'), button = document.getElementById('models-panel-btn');
            return {inert: panel.inert, expanded: button.getAttribute('aria-expanded'), controls: button.getAttribute('aria-controls'),
                    tag: panel.localName, name: document.getElementById(panel.getAttribute('aria-labelledby')).textContent.trim(),
                    active: document.activeElement.id};
        })())"""
        closed = json.loads(self.js(panel))
        # An <aside> named by its heading: a complementary landmark.
        self.assertEqual(closed, {'inert': True, 'expanded': 'false', 'controls': 'models-panel', 'tag': 'aside',
                                  'name': 'Model Cards', 'active': ''})
        # Its controls take no focus, so Tab passes them by.
        self.assertFalse(self.js("document.getElementById('add-card-btn').focus(); document.activeElement.id === 'add-card-btn'"))
        self.js("document.getElementById('models-panel-btn').focus()")
        self.press(Qt.Key_Return)
        opened = json.loads(self.js(panel))
        self.assertEqual((opened['inert'], opened['expanded'], opened['active']), (False, 'true', 'models-panel-title'))
        self.press(Qt.Key_Tab)
        self.assertEqual(self.active(), 'close-panel-btn')
        self.press(Qt.Key_Return)
        closed = json.loads(self.js(panel))
        # Closed from inside, it gives the keyboard back to the button that opens it.
        self.assertEqual((closed['inert'], closed['expanded'], closed['active']), (True, 'false', 'models-panel-btn'))
        # So does the Models button, which closes it as well.
        self.press(Qt.Key_Return)
        self.assertEqual(self.active(), 'models-panel-title')
        self.js("document.getElementById('models-panel-btn').click()")
        self.assertEqual(json.loads(self.js(panel))['active'], 'models-panel-btn')
        # Closed while the keyboard is elsewhere, it leaves the keyboard there.
        self.js("document.getElementById('models-panel-btn').click(); document.getElementById('chat-input-field').focus();"
                "document.getElementById('close-panel-btn').click()")
        self.assertTrue(json.loads(self.js(panel))['inert'])
        self.assertEqual(self.active(), 'chat-input-field')

    def test_the_panel_titles_are_headings_drawn_as_the_titles_were(self):
        report = json.loads(self.js("""JSON.stringify({
            outline: Array.from(document.querySelectorAll('h1, h2, h3, h4, h5, h6'), heading => [heading.localName, heading.textContent.trim()]),
            landmarks: Array.from(document.querySelectorAll('header, main, aside'), element => element.localName),
            panelInMain: document.querySelector('main').contains(document.getElementById('models-panel')),
            looks: Array.from(document.querySelectorAll('.pane-title, .panel-title'), heading => {
                const style = getComputedStyle(heading);
                return [style.fontSize, style.fontWeight, style.lineHeight, style.margin];
            }),
        })"""))
        # One page heading, a heading for each panel, and the dialog's own (shown only when it opens).
        self.assertEqual(report['outline'], [['h1', 'EMAP-SSN Agent (Beta)'], ['h2', 'Agent Control Panel'],
                                             ['h2', 'Model Cards'], ['h2', 'Clear Chat']])
        self.assertEqual(report['landmarks'], ['header', 'main', 'aside'])
        self.assertTrue(report['panelInMain'])
        # The size and weight the title text had, and no margin of a heading's own.
        self.assertEqual(report['looks'], [['14px', '600', 'normal', '0px']] * 2)

    def stylesheet_rules(self):
        """The page's style rules: those that always apply, and those for each motion preference, as CSS text."""
        return json.loads(self.js("""JSON.stringify((() => {
            const rules = Array.from(document.styleSheets).flatMap(sheet => Array.from(sheet.cssRules));
            const inside = condition => rules.filter(rule => rule instanceof CSSMediaRule && rule.conditionText === condition)
                .flatMap(rule => Array.from(rule.cssRules, inner => inner.cssText));
            return {always: rules.filter(rule => rule instanceof CSSStyleRule).map(rule => rule.cssText),
                    motion: inside('(prefers-reduced-motion: no-preference)'), reduced: inside('(prefers-reduced-motion: reduce)')};
        })())"""))

    def test_movement_waits_for_no_motion_preference_and_the_spinner_only_slows(self):
        # Qt WebEngine cannot switch the preference, so the stylesheet is read.
        rules = self.stylesheet_rules()
        # Nothing moves for a user who asked for reduced motion: no animation but the spinner's,
        # no transition of a place, size or turn...
        moving = [rule for rule in rules['always']
                  if ('animation' in rule and 'spin' not in rule) or re.search(r'transition:[^;]*\b(transform|width|min-width)\b', rule)]
        self.assertEqual(moving, [])
        # ...which move only for a user who said nothing about it.
        motion = ' '.join(rules['motion'])
        for selector, movement in (('.msg-wrapper', 'fadeInUp'), ('.models-panel', 'width 0.25s'), ('.ios-toggle-thumb', 'transform'),
                                   ('.thought-box-toggle', 'transform'), ('.card-expand-btn .icon', 'transform')):
            with self.subTest(selector=selector):
                self.assertTrue(any(rule.startswith(selector + ' {') and movement in rule for rule in rules['motion']), motion)
        # The spinner turns slower instead of stopping, so it still says that the agent is at work.
        self.assertEqual(rules['reduced'], ['.icon-spin { animation-duration: 6s; }'])
        self.assertTrue(any(rule.startswith('.icon-spin {') and re.search(r'animation: .*\b1s\b.*\binfinite\b', rule) for rule in rules['always']))

    def test_a_new_card_scrolls_into_view_smoothly_only_without_reduced_motion(self):
        self.js("window.scrolls = []; Element.prototype.scrollIntoView = function (options) { scrolls.push(options.behavior); };"
                "window.reduced = false; window.matchMedia = (real => query => query === '(prefers-reduced-motion: reduce)'"
                " ? {matches: window.reduced} : real(query))(window.matchMedia.bind(window)); setModelsPanelOpen(true)")
        self.js("window.reduced = true; document.getElementById('add-card-btn').click()")
        self.js("window.reduced = false; document.getElementById('add-card-btn').click()")
        self.assertEqual(json.loads(self.js('JSON.stringify(scrolls)')), ['auto', 'smooth'])

    def test_clear_chat_asks_in_a_dialog_first(self):
        self.js("window.confirmed = 0; window.confirm = () => { window.confirmed++; return true; }; appendUserMsg('Keep this')")
        dialog = "document.getElementById('clear-chat-dialog')"
        state = f"""JSON.stringify({{open: {dialog}.open, modal: {dialog}.matches(':modal'),
            active: document.activeElement.id || document.activeElement.textContent,
            kept: document.querySelectorAll('#chat-log .msg-user').length}})"""
        clear = "document.getElementById('clear-chat-btn')"

        def open_dialog():
            self.js(f"{clear}.focus()")
            self.press(Qt.Key_Return)
            opened = json.loads(self.js(state))
            # Modal, with the safe choice focused first.
            self.assertEqual(opened, {'open': True, 'modal': True, 'active': 'Cancel', 'kept': 1})

        open_dialog()
        report = json.loads(self.js(f"""JSON.stringify({{
            role: {dialog}.getAttribute('role'),
            name: document.getElementById({dialog}.getAttribute('aria-labelledby')).textContent,
            description: document.getElementById({dialog}.getAttribute('aria-describedby')).textContent,
            buttons: Array.from({dialog}.querySelectorAll('button'), button => button.textContent),
            card: [getComputedStyle({dialog}).backgroundColor, getComputedStyle({dialog}).borderRadius],
            backdrop: getComputedStyle({dialog}, '::backdrop').backgroundColor,
        }})"""))
        self.assertEqual(report, {
            'role': 'alertdialog', 'name': 'Clear Chat',
            'description': 'Clear chat? All chat history, including saved images, will be lost. '
                           'Pending attachments will also be removed. This cannot be undone.',
            'buttons': ['Cancel', 'Clear Chat'], 'card': ['rgb(255, 255, 255)', '12px'], 'backdrop': 'rgba(9, 9, 11, 0.45)',
        })
        # Esc and Cancel leave the chat as it is, and give the keyboard back to Clear Chat.
        self.press(Qt.Key_Escape)
        self.assertEqual(json.loads(self.js(state)), {'open': False, 'modal': False, 'active': 'clear-chat-btn', 'kept': 1})
        open_dialog()
        self.press(Qt.Key_Return)
        self.wait_for("!document.getElementById('clear-chat-dialog').open && document.activeElement.id === 'clear-chat-btn'")
        self.assertEqual(json.loads(self.js(state)), {'open': False, 'modal': False, 'active': 'clear-chat-btn', 'kept': 1})
        self.assertNotIn('clear_history', [action['action'] for action in self.actions])
        # Its own Clear Chat clears.
        open_dialog()
        self.press(Qt.Key_Tab)
        self.assertEqual(self.active(), 'btn btn-danger')
        self.press(Qt.Key_Return)
        self.wait_for("document.querySelectorAll('#chat-log .msg-user').length === 0")
        self.assertEqual(json.loads(self.js(state)), {'open': False, 'modal': False, 'active': 'clear-chat-btn', 'kept': 0})
        self.assertEqual(self.js("document.querySelector('#chat-log .msg-system').textContent"), 'Chat history and context memory cleared.')
        deadline = time.monotonic() + 5
        while 'clear_history' not in [action['action'] for action in self.actions] and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.02)
        self.assertIn('clear_history', [action['action'] for action in self.actions])
        # The browser's own confirm box is gone for good.
        self.assertEqual(self.js('window.confirmed'), 0)
        self.assertNotIn('confirm(', (ROOT / 'src/web_ui/agent/agent.html').read_text(encoding='utf-8'))

    def test_replies_errors_and_the_connection_are_announced(self):
        announcer = "document.getElementById('chat-announcer')"
        region = json.loads(self.js(f"""JSON.stringify({{role: {announcer}.getAttribute('role'), live: {announcer}.getAttribute('aria-live'),
            width: {announcer}.getBoundingClientRect().width, badge: document.getElementById('connection-status').getAttribute('role')}})"""))
        self.assertEqual((region['role'], region['live'], region['badge']), ('status', 'polite', 'status'))
        self.assertLessEqual(region['width'], 1)  # Read, not drawn.

        # The history a page draws as it opens is not announced.
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', "
                "llm_history:[{role:'user', content:'q'}, {role:'assistant', explanation:'Old answer'}]}})")
        self.settle_frames(40)
        self.assertEqual(self.js(f'{announcer}.textContent'), '')
        # A reply is, in a few words and not read whole.
        self.js("handleServerEvent({type:'agent_response', explanation:'A long answer'})")
        self.wait_for(f"{announcer}.textContent === 'Assistant replied'")
        # An error is an alert, read as it is added.
        self.js("handleServerEvent({type:'agent_error', error:'The server refused.'})")
        self.assertEqual(self.js("document.querySelector('#chat-log .msg-error').getAttribute('role')"), 'alert')

        # The badge says what changed, once: a retry that fails again does not repeat it.
        self.js("eventSource.onopen()")
        self.assertEqual(self.js("document.getElementById('connection-status').textContent"), 'Connected')
        self.js("eventSource.onerror(); window.badgeText = document.getElementById('connection-status').firstChild; eventSource.onerror()")
        self.assertTrue(self.js("document.getElementById('connection-status').firstChild === window.badgeText"))
        self.assertEqual(self.js("document.getElementById('connection-status').textContent"), 'Reconnecting...')

    def test_the_token_count_keeps_its_subtle_text(self):
        self.js("appendAgentMsg('Done', '', {total: 12, prompt: 10, completion: 2}, '', '')")
        # The page's subtle text colour, in either theme, as it always had.
        colours = """JSON.stringify((() => {
            const info = document.querySelector('.token-info'), probe = document.createElement('span');
            probe.style.color = 'var(--text-subtle)';
            info.parentNode.appendChild(probe);
            const pair = [getComputedStyle(info).color, getComputedStyle(probe).color];
            probe.remove();
            return pair;
        })())"""
        for theme in ('light', 'dark'):
            with self.subTest(theme=theme):
                self.js(f"document.documentElement.dataset.theme = '{theme}'")
                info, subtle = json.loads(self.js(colours))
                self.assertEqual(info, subtle)


class ModelCardFixtureHandler(FixtureHandler):
    """Serve model_card.json as a test sets it: bytes, an HTTP error status, or None (404)."""
    model_card = None

    def do_GET(self):
        if self.path.split('?')[0].rsplit('/', 1)[-1] != 'model_card.json':
            super().do_GET()
            return
        body = type(self).model_card
        if not isinstance(body, bytes):
            self.send_error(body or 404)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ModelCardPageTests(unittest.TestCase):
    """What the page sends the Viewer: it never saves its cards over a model_card.json
    it could not load, activates a model by its saved card's id, and runs or
    discards an agent's command only when the user presses Run or Discard."""
    DEFAULT_NAMES = ['Ollama (Local)', 'LM Studio (Local)', 'Llama.cpp (Local)']
    js = ComposerTests.js
    wait_for = ComposerTests.wait_for
    settle_frames = ComposerTests.settle_frames

    @classmethod
    def setUpClass(cls):
        cls.app, cls.view = _get_agent_view()
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), ModelCardFixtureHandler)
        cls.server.viewer = SimpleNamespace(communicator=SimpleNamespace(handle_action=lambda data: None))
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        cls.thread.start()
        # Actions are recorded as the page sends them, so a save made while the
        # page loads is already listed once its controls are set up.
        cls._init_script = QWebEngineScript()
        cls._init_script.setInjectionPoint(QWebEngineScript.DocumentCreation)
        cls._init_script.setWorldId(QWebEngineScript.MainWorld)
        cls._init_script.setSourceCode(
            'window.EventSource = class { close() {} };'
            'window.sentActions = [];'
            '(() => { const pageFetch = window.fetch; window.fetch = (url, options) => {'
            ' if (url === "/api/action") sentActions.push(JSON.parse(options.body));'
            ' return pageFetch(url, options); }; })();'
        )
        cls.view.page().scripts().insert(cls._init_script)
        cls.view.resize(1000, 800)

    @classmethod
    def tearDownClass(cls):
        _navigate_blank(cls.view, cls.app)
        cls.view.page().scripts().remove(cls._init_script)
        cls.view.resize(1000, 800)
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def open_page(self, model_card):
        ModelCardFixtureHandler.model_card = model_card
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
            self.view.load(QUrl(f'http://127.0.0.1:{self.server.server_port}/agent'))
            if not loaded:
                timer.start(10_000)
                loop.exec()
        finally:
            timer.stop()
            try:
                self.view.loadFinished.disconnect(_on_finished)
            except (RuntimeError, TypeError):
                pass
        self.assertEqual(loaded, [True])
        # The controls are set up once loadModelCards has finished.
        self.wait_for("document.getElementById('capture-viewer-btn').onclick !== null")

    def state(self):
        return json.loads(self.js("""JSON.stringify({
            actions: sentActions,
            cards: modelCards.map(card => card.name),
            errors: Array.from(document.querySelectorAll('#chat-log .msg-error'), e => e.textContent),
            button: document.getElementById('save-cards-btn').textContent,
            buttonIcon: document.querySelector('#save-cards-btn use').getAttribute('href'),
        })"""))

    def test_a_file_that_cannot_be_loaded_is_never_saved_over(self):
        unusable = {
            # Chromium's own message would quote this file, sk-SECRET included.
            'invalid JSON': (b'{"cards": [{"name": "My API", "api_key": sk-SECRET}]}', 'it is not valid JSON'),
            'array root': (b'[{"name": "My API", "api_key": "sk-SECRET"}]', 'must contain a JSON object'),
            'cards not a list': (b'{"cards": {"0": {"name": "My API"}}}', 'must contain a JSON object'),
            'server error': (500, 'the Viewer answered HTTP 500'),
        }
        for label, (model_card, reason) in unusable.items():
            with self.subTest(label):
                self.open_page(model_card)
                self.js("document.getElementById('save-cards-btn').click()")
                clicked = self.state()
                # Connecting renders the history into a cleared chat log.
                self.js("handleServerEvent({type:'init',data:{llm_loaded:false,llm_history:[]}})")
                connected = self.state()

                self.assertEqual(clicked['actions'], [])
                self.assertEqual(clicked['cards'], self.DEFAULT_NAMES)
                self.assertEqual((clicked['button'], clicked['buttonIcon']), ('Save', '#i-save'))
                # Then only the request for the Viewer's own parse error, which
                # gives the position without quoting the file.
                self.assertEqual(connected['actions'], [{'action': 'check_model_cards'}])
                for state in (clicked, connected):
                    self.assertEqual(len(state['errors']), 1)
                    self.assertIn(reason, state['errors'][0])
                    self.assertIn('will not be saved', state['errors'][0])
                    self.assertNotIn('SECRET', state['errors'][0])

    def test_without_saved_cards_the_defaults_are_saved(self):
        for model_card in (None, b'{"cards": []}', b'{}'):
            with self.subTest(model_card=model_card):
                self.open_page(model_card)
                state = self.state()

                [save] = state['actions']
                self.assertEqual(save['action'], 'save_model_cards')
                self.assertEqual([card['name'] for card in save['cards']], self.DEFAULT_NAMES)
                # agent_backend's defaults have these ids, so they activate
                # before this save completes.
                self.assertEqual([card['id'] for card in save['cards']], ['ollama', 'lmstudio', 'llamacpp'])
                self.assertTrue(save['save_id'])
                self.assertEqual(state['errors'], [])

    def test_saved_cards_are_shown_and_a_save_is_confirmed_by_the_viewer(self):
        self.open_page(json.dumps({'cards': [{'id': 'mine', 'name': 'My API', 'url': 'https://api.example/v1'}]}).encode())
        self.assertEqual(self.state()['actions'], [])
        self.assertEqual(self.state()['cards'], ['My API'])

        self.js("setAgentThinking('Test model'); document.getElementById('save-cards-btn').click()")
        [save] = self.state()['actions']
        self.assertEqual([card['name'] for card in save['cards']], ['My API'])
        self.assertEqual([self.state()['button'], self.state()['buttonIcon']], ['Save', '#i-save'])
        self.js("handleServerEvent({type:'model_cards_saved',save_id:'another page'})")
        self.assertEqual([self.state()['button'], self.state()['buttonIcon']], ['Save', '#i-save'])
        self.js(f"handleServerEvent({{type:'model_cards_saved',save_id:{json.dumps(save['save_id'])}}})")
        self.assertEqual([self.state()['button'], self.state()['buttonIcon']], ['Saved!', '#i-check'])
        self.assertTrue(self.js("document.getElementById('save-cards-btn').classList.contains('is-saved')"))

        self.js("handleServerEvent({type:'model_cards_error',save_id:'x',error:'Model cards were not saved: disk full'})")
        self.assertEqual(self.state()['errors'], ['Error: Model cards were not saved: disk full'])
        self.assertTrue(self.js("document.getElementById('thinking-bubble') !== null"))

    def system_messages(self):
        return json.loads(self.js("JSON.stringify(Array.from(document.querySelectorAll('#chat-log .msg-system'), e => e.textContent))"))

    def test_a_model_is_activated_by_its_saved_card_id(self):
        self.open_page(json.dumps({'cards': [{'id': 'mine', 'name': 'My API', 'url': 'https://api.example/v1'}]}).encode())
        toggle = "document.getElementById('agent-toggle-input').click()"
        self.js(toggle)
        self.js(toggle)
        self.assertEqual(self.state()['actions'], [{'action': 'set_backend', 'card_id': 'mine'},
                                                   {'action': 'set_backend', 'card_id': None}])
        self.assertEqual(self.system_messages(), [])

        # The Viewer uses the saved card, so unsaved edits are pointed out.
        self.js("modelCards[0].url = 'http://other.example/v1'")
        self.js(toggle)
        self.assertEqual(self.state()['actions'][-1], {'action': 'set_backend', 'card_id': 'mine'})
        self.assertEqual(len(self.system_messages()), 1)
        self.assertIn('Using the saved settings of "My API"', self.system_messages()[0])
        self.js(toggle)
        self.js("document.getElementById('save-cards-btn').click()")
        save = self.state()['actions'][-1]
        self.js(f"handleServerEvent({{type:'model_cards_saved',save_id:{json.dumps(save['save_id'])}}})")
        self.js(toggle)
        self.assertEqual(len(self.system_messages()), 1)

        # The Viewer refuses a card it has not saved.
        self.js("handleServerEvent({type:'backend_state', llm_loaded:false, error:'This model is not saved yet.'})")
        self.assertEqual(self.state()['errors'], ['Error: This model is not saved yet.'])
        self.assertFalse(self.js("document.getElementById('agent-toggle-input').checked"))

    def test_a_card_saved_without_an_id_is_given_one(self):
        # A hand-written file; the Viewer can activate the card once it is saved.
        self.open_page(json.dumps({'cards': [{'name': 'Hand-written', 'url': 'http://localhost:1234/v1'}]}).encode())
        self.js("document.getElementById('agent-toggle-input').click()")
        [action] = self.state()['actions']
        self.assertEqual(action['action'], 'set_backend')
        self.assertIsInstance(action.get('card_id'), str)
        self.assertEqual(self.js('modelCards[0].id'), action['card_id'])

    def card_inputs(self, card_index):
        """The text fields of a card in the panel: name, URL, model, temperature."""
        return f"document.querySelectorAll('.model-card')[{card_index}].querySelectorAll('.card-field input')"

    def type_into(self, input_expression, text):
        self.js(f"(() => {{ const field = {input_expression}; field.value = {json.dumps(text)}; field.dispatchEvent(new Event('input')); }})()")

    def test_a_blank_temperature_is_kept_blank_and_zero_is_kept_zero(self):
        self.open_page(json.dumps({'cards': [{'id': 'mine', 'name': 'My API', 'temperature': 0.3}, {'id': 'two', 'name': 'Second'}]}).encode())
        shown = json.loads(self.js(f"JSON.stringify([0, 1].map(i => {{ const field = {self.card_inputs('i')}[3]; return [field.value, field.placeholder]; }}))"))
        self.assertEqual(shown, [['0.3', 'blank: not sent'], ['', 'blank: not sent']])

        field = f"{self.card_inputs(0)}[3]"
        for text, expected in (('', None), ('0', 0), ('0.7', 0.7), ('', None)):
            with self.subTest(text=text):
                self.type_into(field, text)
                self.assertEqual(json.loads(self.js('JSON.stringify(modelCards[0].temperature)')), expected)
        self.type_into(field, '0.2')
        self.js("document.getElementById('save-cards-btn').click()")
        [save] = [a for a in self.state()['actions'] if a['action'] == 'save_model_cards']
        self.assertEqual([card.get('temperature') for card in save['cards']], [0.2, None])

        self.js("document.getElementById('add-card-btn').click()")
        self.assertEqual(json.loads(self.js('JSON.stringify(modelCards[2].temperature)')), None)
        self.assertEqual(self.js(f"{self.card_inputs(2)}[3].value"), '')

    def test_the_viewer_telling_the_page_about_a_card_is_not_undone_by_the_next_save(self):
        self.open_page(json.dumps({'cards': [{'id': 'mine', 'name': 'My API', 'url': 'https://api.example/v1', 'temperature': 0.0}]}).encode())
        note = "document.querySelector('.model-card .card-note')"
        self.assertTrue(self.js(f'{note}.hidden'))
        update = {'type': 'model_card_updated', 'card_id': 'mine', 'fields': {'omit_sampling': True}}
        self.js(f'handleServerEvent({json.dumps(update)})')
        self.assertFalse(self.js(f'{note}.hidden'))
        self.assertIn('rejected sampling parameters', self.js(f'{note}.textContent'))
        self.js("handleServerEvent({type:'model_card_updated', card_id:'nobody', fields:{omit_sampling:true}})")

        # The change is the saved card's too, so activating it is not "using the saved settings".
        self.js("document.getElementById('agent-toggle-input').click()")
        self.assertEqual(self.system_messages(), [])
        self.js("document.getElementById('save-cards-btn').click()")
        [save] = [a for a in self.state()['actions'] if a['action'] == 'save_model_cards']
        self.assertEqual(save['cards'][0]['omit_sampling'], True)

        # Typing a temperature asks for it to be sent again.
        self.type_into(f"{self.card_inputs(0)}[3]", '0.5')
        self.assertTrue(self.js(f'{note}.hidden'))
        self.assertNotIn('omit_sampling', json.loads(self.js('JSON.stringify(modelCards[0])')))

    CARD = {'cards': [{'id': 'mine', 'name': 'My API'}]}

    @staticmethod
    def command(command_id, text, status, approval=None):
        return {'command_id': command_id, 'command': text, 'status': status, 'approval': approval}

    def request_event(self, request_id, *commands, status='awaiting_user_input', kind='command_request_updated'):
        event = {'type': kind, 'request_id': request_id, 'status': status, 'commands': list(commands)}
        self.js(f'handleServerEvent({json.dumps(event)})')

    def request_cards(self):
        return json.loads(self.js("""JSON.stringify(Array.from(document.querySelectorAll('#chat-log .command-request'), card => ({
            request: card.dataset.requestId, status: card.dataset.status,
            commands: Array.from(card.querySelectorAll('.command-item'), item => [
                item.querySelector('.command-text').textContent, item.dataset.status,
                item.querySelector('.command-status').textContent, item.querySelectorAll('.command-approval').length])})))"""))

    IN_VIEW = """(element => { const log = document.getElementById('chat-log').getBoundingClientRect();
        const box = element.getBoundingClientRect(); return box.top >= log.top - 1 && box.bottom <= log.bottom + 1; })"""

    def fill_the_log(self, count=40):
        self.js(f"for (let i = 0; i < {count}; i++) appendSystemMsg('Earlier message ' + i + ' of the conversation.')")
        self.assertTrue(self.js("document.getElementById('chat-log').scrollHeight > document.getElementById('chat-log').clientHeight"))

    def test_each_request_has_its_own_card_with_a_status_for_every_command(self):
        self.open_page(json.dumps(self.CARD).encode())
        select = self.command('a1', 'select "a"', 'succeeded')
        save = self.command('a2', 'save x.h5', 'awaiting_user_input', 'pending')
        printing = self.command('a3', 'print', 'queued')
        self.request_event('r1', select, save, printing, kind='agent_command_request')

        [card] = self.request_cards()
        self.assertEqual((card['request'], card['status']), ('r1', 'awaiting_user_input'))
        self.assertEqual(card['commands'], [['select "a"', 'succeeded', 'succeeded', 0],
                                            ['save x.h5', 'awaiting_user_input', 'waiting for your approval', 1],
                                            ['print', 'queued', 'queued', 0]])
        # There is no single line of status any more.
        self.assertEqual(self.js("document.querySelectorAll('#command-request-status').length"), 0)
        self.assertEqual(self.js("document.querySelector('.command-request').getAttribute('aria-label')"), 'Viewer commands')

        # An update changes the statuses and keeps the rows, and the buttons, that it leaves as they were.
        self.js("window.firstRow = document.querySelector('.command-item'); window.runButton = document.querySelector('.command-approval button')")
        self.request_event('r1', select, save, {**printing, 'status': 'skipped'})
        self.assertTrue(self.js("document.querySelector('.command-item') === window.firstRow && "
                                "document.querySelector('.command-approval button') === window.runButton"))
        self.assertEqual(self.request_cards()[0]['commands'][2][1:3], ['skipped', 'skipped'])

        self.request_event('r1', select, {**save, 'status': 'running', 'approval': 'approved'}, printing, status='running')
        self.assertEqual(self.request_cards()[0]['commands'][1], ['save x.h5', 'running', 'running', 0])
        self.request_event('r1', select, {**save, 'status': 'failed', 'approval': 'approved'},
                           {**printing, 'status': 'skipped'}, status='failed')
        [card] = self.request_cards()
        self.assertEqual((card['status'], [c[1] for c in card['commands']]), ('failed', ['succeeded', 'failed', 'skipped']))
        self.assertEqual(len(card['commands']), 3)

    def test_a_later_requests_buttons_are_in_view_and_have_the_focus(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.request_event('r1', self.command('a1', 'select "a"', 'succeeded'), status='succeeded', kind='agent_command_request')
        self.fill_the_log()
        self.js("document.getElementById('chat-log').scrollTop = 0")
        self.request_event('r2', self.command('b1', 'save y.h5', 'awaiting_user_input', 'pending'), kind='agent_command_request')

        # Two cards, the second one below the conversation and showing its own buttons.
        self.assertEqual([card['request'] for card in self.request_cards()], ['r1', 'r2'])
        self.assertTrue(self.js(f"{self.IN_VIEW}(document.querySelector('.command-request[data-request-id=r2] .command-approval'))"))
        # The whole card the buttons are in, where it fits, so the commands around them are seen too.
        self.assertTrue(self.js(f"{self.IN_VIEW}(document.querySelector('.command-request[data-request-id=r2]'))"))
        self.assertEqual(self.js("document.querySelectorAll('.command-request[data-request-id=r1] .command-approval').length"), 0)
        # A later update of the first request, which finished meanwhile, goes to its own card; one of a request
        # this page never showed is not this page's.
        self.request_event('r1', self.command('a1', 'select "a"', 'failed'), status='failed')
        self.request_event('r0', self.command('z1', 'zoom 100', 'running'), status='running')
        self.assertEqual([(card['request'], card['commands'][0][1]) for card in self.request_cards()], [('r1', 'failed'), ('r2', 'awaiting_user_input')])
        # The row has the focus, not Run: a key pressed at that moment approves nothing.
        focused = json.loads(self.js("""JSON.stringify({row: document.activeElement.classList.contains('command-approval'),
            tag: document.activeElement.tagName, label: document.activeElement.getAttribute('aria-label'),
            role: document.activeElement.getAttribute('role'), run: document.activeElement.querySelector('button').textContent})"""))
        self.assertEqual(focused, {'row': True, 'tag': 'DIV', 'label': 'The agent wants to run save y.h5', 'role': 'group', 'run': 'Run'})
        self.assertEqual(self.state()['actions'], [])

    def test_the_buttons_come_into_view_without_taking_the_focus_from_the_cards_panel(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.fill_the_log()
        self.js("document.getElementById('chat-log').scrollTop = 0;"
                "document.getElementById('models-panel-btn').click();"
                "document.querySelector('.model-card-header').click();"
                "document.querySelector('.model-card .card-field input').focus()")
        self.request_event('r1', self.command('a1', 'save y.h5', 'awaiting_user_input', 'pending'), kind='agent_command_request')
        self.assertTrue(self.js(f"{self.IN_VIEW}(document.querySelector('.command-approval'))"))
        self.assertTrue(self.js("document.activeElement.matches('.model-card .card-field input')"))

    def test_a_page_opened_while_a_command_waits_shows_it_in_view_with_the_focus(self):
        self.open_page(json.dumps(self.CARD).encode())
        history = [item for number in range(25) for item in (
            {'role': 'user', 'content': f'question {number}'},
            {'role': 'assistant', 'content': f'answer {number}', 'explanation': f'answer {number}', 'commands': '', 'terminal_output': ''})]
        request = {'request_id': 'r9', 'status': 'awaiting_user_input',
                   'commands': [self.command('c1', 'save z.h5', 'awaiting_user_input', 'pending')]}
        init = {'type': 'init', 'data': {'llm_loaded': True, 'llm_history': history, 'agent_request_id': 'r9', 'agent_command_request': request}}
        self.js(f'handleServerEvent({json.dumps(init)})')
        self.assertTrue(self.js(f"{self.IN_VIEW}(document.querySelector('.command-approval'))"))
        self.assertTrue(self.js("document.activeElement.classList.contains('command-approval')"))
        # The same request, shown again by a later event, keeps its one card and one pair of buttons.
        self.request_event('r9', *request['commands'])
        self.assertEqual((len(self.request_cards()), self.js("document.querySelectorAll('.command-approval').length")), (1, 1))

    def test_a_card_whose_log_was_cleared_is_made_again(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.request_event('r1', self.command('a1', 'select "a"', 'running'), status='running', kind='agent_command_request')
        self.js("document.getElementById('chat-log').innerHTML = ''")
        self.request_event('r1', self.command('a1', 'select "a"', 'succeeded'), status='succeeded')
        self.assertEqual(self.request_cards(), [{'request': 'r1', 'status': 'succeeded',
                                                 'commands': [['select "a"', 'succeeded', 'succeeded', 0]]}])

    def start_turn(self, text='hello'):
        """The page with a model loaded and a message of its own sent, accepted and being thought about."""
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[]}})")
        self.js(f"document.getElementById('chat-input-field').value = {json.dumps(text)}; sendAgentQuery()")
        self.wait_for('pendingSubmission !== null')
        self.js("handleServerEvent({type:'agent_accepted', submission_id: pendingSubmission.submission_id, query: pendingSubmission.query, attachments: []});"
                "handleServerEvent({type:'agent_thinking', model_name:'m', submission_id: pendingSubmission.submission_id})")

    STOP = "document.getElementById('chat-stop-btn')"

    def stop_button(self):
        return json.loads(self.js(f"""JSON.stringify({{
            shown: {self.STOP}.getClientRects().length > 0, hidden: {self.STOP}.hidden, disabled: {self.STOP}.disabled,
            label: {self.STOP}.getAttribute('aria-label'), title: {self.STOP}.title, text: {self.STOP}.textContent.trim(),
            icon: {self.STOP}.querySelector('use').getAttribute('href'), role: {self.STOP}.tagName,
            send: document.getElementById('chat-send-btn').disabled, input: document.getElementById('chat-input-field').disabled}})"""))

    def test_stop_shows_during_a_turn_and_asks_the_viewer_to_stop_it(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[]}})")
        idle = self.stop_button()
        self.assertEqual((idle['shown'], idle['hidden']), (False, True))
        self.assertEqual((idle['send'], idle['input']), (False, False))

        self.start_turn()
        running = self.stop_button()
        self.assertEqual((running['shown'], running['disabled'], running['send'], running['input']), (True, False, True, True))
        # A button with a name and a title whatever its width, an icon from the page's sprite, and a label.
        self.assertEqual((running['label'], running['title'], running['text'], running['icon'], running['role']),
                         ('Stop', 'Stop', 'Stop', '#i-x', 'BUTTON'))
        submission = self.js('pendingSubmission.submission_id')

        self.js(f"{self.STOP}.click(); {self.STOP}.click(); stopTurn(); stopTurn()")
        stops = [a for a in self.state()['actions'] if a['action'] == 'cancel_turn']
        # Once, whatever the clicks, naming the turn this page started; and the button waits for the Viewer's answer.
        self.assertEqual(stops, [{'action': 'cancel_turn', 'submission_id': submission}])
        self.assertTrue(self.stop_button()['disabled'])

        self.js(f"handleServerEvent({{type:'agent_stopped', submission_id:{json.dumps(submission)}}})")
        stopped = self.stop_button()
        self.assertEqual((stopped['shown'], stopped['disabled'], stopped['send'], stopped['input']), (False, False, False, False))
        self.assertTrue(self.js("document.getElementById('thinking-bubble') === null"))
        self.assertEqual(self.system_messages()[-1], 'Stopped. Commands that had already run were not undone.')
        # The message goes back to the draft, as for a turn that failed.
        self.assertEqual(self.js("document.getElementById('chat-input-field').value"), 'hello')
        self.assertEqual(self.js("document.querySelectorAll('#chat-log .msg-user').length"), 0)
        self.assertTrue(self.js('pendingSubmission === null'))

    def test_a_turn_started_from_the_terminal_locks_the_composer_and_can_be_stopped(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[]}})")
        self.js("handleServerEvent({type:'agent_thinking', model_name:'m'})")
        running = self.stop_button()
        self.assertEqual((running['shown'], running['send'], running['input']), (True, True, True))
        self.js(f"{self.STOP}.click()")
        self.assertEqual([a for a in self.state()['actions'] if a['action'] == 'cancel_turn'], [{'action': 'cancel_turn'}])
        self.js("handleServerEvent({type:'agent_stopped'})")
        stopped = self.stop_button()
        self.assertEqual((stopped['shown'], stopped['send'], stopped['input']), (False, False, False))
        self.assertTrue(self.js("document.getElementById('thinking-bubble') === null"))

    def test_stop_goes_when_the_turn_ends_any_other_way(self):
        self.open_page(json.dumps(self.CARD).encode())
        for ending in ("{type:'agent_response', explanation:'Done'}", "{type:'agent_error', error:'The server refused.'}",
                       "{type:'backend_state', llm_loaded:false}"):
            with self.subTest(ending=ending):
                self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[]}});"
                        "handleServerEvent({type:'agent_thinking', model_name:'m'})")
                self.assertTrue(self.stop_button()['shown'])
                self.js(f'handleServerEvent({ending})')
                self.assertFalse(self.stop_button()['shown'])

    def test_a_refused_model_switch_during_a_turn_leaves_the_turn_running(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.start_turn()
        submission = self.js('pendingSubmission.submission_id')
        # The Viewer refused the switch (the card needs the data-use answer, say) and the turn runs on.
        refused = {'type': 'backend_state', 'llm_loaded': True, 'llm_model_name': 'm', 'agent_busy': True,
                   'agent_submission_id': submission, 'agent_query': 'hello', 'error': 'Refused.'}
        self.js(f'handleServerEvent({json.dumps(refused)})')
        running = self.stop_button()
        self.assertEqual((running['shown'], running['send'], running['input']), (True, True, True))
        self.assertEqual(self.js('pendingSubmission && pendingSubmission.submission_id'), submission)
        self.js(f"handleServerEvent({{type:'agent_response', submission_id:{json.dumps(submission)}, explanation:'The reply'}})")
        done = self.stop_button()
        self.assertEqual((done['shown'], done['send'], done['input']), (False, False, False))
        self.assertIn('The reply', self.js("document.getElementById('chat-log').textContent"))

    def test_a_model_state_during_a_terminal_turn_keeps_the_box_locked_until_it_ends(self):
        self.open_page(json.dumps(self.CARD).encode())
        for ending in ("{type:'agent_response', explanation:'Done'}", "{type:'agent_error', error:'The server refused.'}",
                       "{type:'agent_stopped'}"):
            with self.subTest(ending=ending):
                self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[]}});"
                        "handleServerEvent({type:'agent_thinking', model_name:'m'})")
                # A refused switch is answered while the turn, which has no id, runs on.
                self.js("handleServerEvent({type:'backend_state', llm_loaded:true, llm_model_name:'m', agent_busy:true, "
                        "agent_submission_id:null, error:'Refused.'})")
                running = self.stop_button()
                self.assertEqual((running['shown'], running['send'], running['input']), (True, True, True))
                self.js(f'handleServerEvent({ending})')
                gone = self.stop_button()
                self.assertEqual((gone['shown'], gone['send'], gone['input']), (False, False, False))

    def test_a_model_state_that_ends_the_turn_still_unlocks_the_page(self):
        self.open_page(json.dumps(self.CARD).encode())
        for state in ({'agent_busy': False, 'agent_submission_id': None},
                      {'agent_busy': True, 'agent_submission_id': 'another'}):
            with self.subTest(state=state):
                self.start_turn('again')
                event = {'type': 'backend_state', 'llm_loaded': True, 'llm_model_name': 'other', **state}
                self.js(f'handleServerEvent({json.dumps(event)})')
                # What the page sent is given back to it; another page's turn it joins is followed, not its own.
                self.assertEqual(self.js('!!(pendingSubmission && pendingSubmission.following)'), bool(state['agent_busy']))
                self.assertEqual(self.js("document.querySelectorAll('#chat-log .msg-user').length"), 0)
                self.assertEqual(self.js("document.getElementById('chat-input-field').value"), 'again')
                self.js("pendingSubmission = null; setTurnActive(false); refreshComposer()")

    def following_init(self, submission, busy=True):
        return ("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[], "
                f"agent_busy:{json.dumps(busy)}, agent_submission_id:{json.dumps(submission)}}}}})")

    def test_a_page_opened_during_a_turn_follows_it_to_its_end(self):
        self.open_page(json.dumps(self.CARD).encode())
        for ending, shows in (("{type:'agent_response', submission_id:'s1', explanation:'Done'}", 'Done'),
                              ("{type:'agent_error', submission_id:'s1', error:'The server refused.'}", None),
                              ("{type:'agent_stopped', submission_id:'s1'}", None)):
            with self.subTest(ending=ending):
                self.js(self.following_init('s1'))
                self.assertTrue(self.stop_button()['shown'])
                # Another turn's event is still not this page's.
                self.js("handleServerEvent({type:'agent_response', submission_id:'other', explanation:'No'})")
                self.assertTrue(self.stop_button()['shown'])
                self.js("document.getElementById('chat-input-field').value = 'typed here'")
                self.js(f'handleServerEvent({ending})')
                gone = self.stop_button()
                self.assertEqual((gone['shown'], gone['send'], gone['input']), (False, False, False))
                self.assertTrue(self.js('pendingSubmission === null'))
                # What the user typed in this page meanwhile stays.
                self.assertEqual(self.js("document.getElementById('chat-input-field').value"), 'typed here')
                if shows:
                    self.assertIn(shows, self.js("document.getElementById('chat-log').textContent"))

    def test_a_page_that_joins_a_turn_draws_its_question_as_text(self):
        self.open_page(json.dumps(self.CARD).encode())
        question = '<img src=x onerror=window.pwned=1> why?'
        init = ("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[], agent_busy:true, "
                f"agent_submission_id:'s1', agent_query:{json.dumps(question)}}}}})")
        self.js(init)
        bubbles = json.loads(self.js("JSON.stringify([...document.querySelectorAll('#chat-log .msg-user')].map(b => b.textContent))"))
        self.assertEqual(bubbles, [question])
        self.assertEqual(self.js("document.querySelectorAll('#chat-log .msg-user img').length"), 0)
        # Joined again by a reconnect, the question is not drawn twice.
        self.js(init)
        self.assertEqual(self.js("document.querySelectorAll('#chat-log .msg-user').length"), 1)
        # A turn that does not answer takes its question away, as it does on the page that sent it.
        self.js("handleServerEvent({type:'agent_error', submission_id:'s1', error:'Refused.'})")
        self.assertEqual(self.js("document.querySelectorAll('#chat-log .msg-user').length"), 0)

    def test_a_page_that_follows_a_turn_that_ended_while_it_was_away_unlocks(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.js(self.following_init('s1'))
        self.assertTrue(self.stop_button()['shown'])
        # The connection came back after the turn was stopped: init says nothing is running.
        self.js(self.following_init(None, busy=False))
        idle = self.stop_button()
        self.assertEqual((idle['shown'], idle['send'], idle['input']), (False, False, False))
        self.assertTrue(self.js('pendingSubmission === null'))
        # A reconnect during the same turn asks the Viewer nothing.
        self.js(self.following_init('s2'))
        before = len(self.state()['actions'])
        self.js(self.following_init('s2'))
        self.assertEqual(len(self.state()['actions']), before)
        self.assertTrue(self.stop_button()['shown'])

    def test_a_page_opened_during_a_turn_from_the_terminal_does_not_wait_for_an_id(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.js(self.following_init(None))
        self.assertTrue(self.js('pendingSubmission === null'))
        self.assertTrue(self.stop_button()['shown'])
        self.js("handleServerEvent({type:'agent_response', explanation:'Done'})")
        gone = self.stop_button()
        self.assertEqual((gone['shown'], gone['send'], gone['input']), (False, False, False))

    def test_a_page_opened_during_a_turn_shows_stop(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[], agent_busy:true}})")
        running = self.stop_button()
        self.assertEqual((running['shown'], running['send'], running['input']), (True, True, True))
        self.assertTrue(self.js("document.getElementById('thinking-bubble') !== null"))
        # A reconnect that finds the Viewer idle takes it away.
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[], agent_busy:false}})")
        self.assertFalse(self.stop_button()['shown'])

    def test_stop_can_be_pressed_again_when_its_request_did_not_get_through(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.start_turn()
        self.js("window.fetch = () => Promise.resolve({ok: false, status: 500})")
        self.js(f"{self.STOP}.click()")
        self.wait_for(f"!{self.STOP}.disabled")
        self.assertEqual(self.state()['errors'], ['Error: Request failed (HTTP 500).'])
        self.assertTrue(self.stop_button()['shown'])

    def test_stop_fits_the_composer_at_any_width(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.start_turn()
        for width in (1000, 390):
            self.view.resize(width, 800)
            self.wait_for(f'window.innerWidth === {width}')
            geometry = json.loads(self.js(f"""JSON.stringify((() => {{
                const stop = {self.STOP}, label = stop.querySelector('.btn-label');
                return {{right: stop.getBoundingClientRect().right, window: innerWidth, labelShown: label.getClientRects().length > 0,
                         input: document.getElementById('chat-input-field').getBoundingClientRect().width,
                         height: stop.getBoundingClientRect().height, send: document.getElementById('chat-send-btn').getBoundingClientRect().height}};
            }})())"""))
            self.assertLessEqual(geometry['right'], geometry['window'])
            self.assertEqual(geometry['labelShown'], width == 1000)
            self.assertGreater(geometry['input'], 120)
            self.assertAlmostEqual(geometry['height'], geometry['send'], delta=1)
        self.view.resize(1000, 800)

    NOTICE = {'card_id': 'mine', 'name': 'Provider', 'host': 'api.provider.example', 'origin': 'https://api.provider.example',
              'plain_http_key': False, 'ref': {'id': 'mine', 'name': 'Provider', 'url': 'https://api.provider.example/v1'}}

    def show_notice(self, **changes):
        event = {'type': 'backend_state', 'llm_loaded': False, 'data_use': {**self.NOTICE, **changes}}
        self.js(f'handleServerEvent({json.dumps(event)})')

    def notice(self):
        return json.loads(self.js("""JSON.stringify(Array.from(document.querySelectorAll('#data-use-notice'), notice => ({
            role: notice.getAttribute('role'), labelled: document.getElementById(notice.getAttribute('aria-labelledby'))?.textContent,
            title: notice.querySelector('.data-use-title').textContent,
            paragraphs: Array.from(notice.querySelectorAll(':scope > p'), p => p.textContent),
            items: Array.from(notice.querySelectorAll('li'), li => li.textContent),
            warnings: Array.from(notice.querySelectorAll('.is-warning'), w => w.textContent),
            buttons: Array.from(notice.querySelectorAll('button'), b => [b.textContent, b.className.includes('btn-primary')]),
            focused: document.activeElement === notice})))"""))

    def test_a_notice_says_what_a_remote_card_receives_and_continue_or_cancel_answers_it(self):
        self.open_page(json.dumps({'cards': [{'id': 'mine', 'name': 'Provider', 'url': 'https://api.provider.example/v1'}]}).encode())
        self.js("handleServerEvent({type:'init', data:{llm_loaded:false, llm_history:[]}})")
        self.show_notice()
        [notice] = self.notice()
        # The wording the user sees before a card first sends anything to a server that is not on this computer.
        self.assertEqual(notice['role'], 'group')
        self.assertEqual(notice['labelled'], 'Send data to api.provider.example?')
        self.assertEqual(notice['paragraphs'], [
            'With every message, the model card "Provider" sends the following to api.provider.example, a server that is not on this computer.',
            "api.provider.example's own terms and privacy policy apply to what it receives.",
            'You are not asked again for this card unless its address changes.'])
        self.assertEqual(notice['items'], [
            "the agent's instructions",
            'a summary of the open session: file names, metadata column names, selection counts and the reference header',
            'your messages, and the output of the commands the agent runs',
            'any images you attach'])
        self.assertEqual((notice['warnings'], notice['buttons']), ([], [['Continue', True], ['Cancel', False]]))
        # It is where the user is looking, and has the keyboard, which reaches the buttons next.
        self.assertTrue(notice['focused'])
        self.assertTrue(self.js(f"{self.IN_VIEW}(document.getElementById('data-use-notice'))"))
        self.assertFalse(self.js("document.getElementById('agent-toggle-input').checked"))

        # Another event for the same notice replaces it; Continue accepts, once, for the card named.
        self.show_notice()
        self.assertEqual(len(self.notice()), 1)
        self.js("document.querySelector('#data-use-notice .btn-primary').click()")
        self.assertEqual(self.notice(), [])
        self.assertEqual(self.state()['actions'], [{'action': 'set_backend', 'card_id': 'mine', 'accept_data_use': True}])

        self.show_notice()
        self.js("document.querySelectorAll('#data-use-notice button')[1].click()")
        self.assertEqual(self.notice(), [])
        self.assertEqual(self.state()['actions'][-1], {'action': 'decline_data_use'})

        # The Viewer answering without a notice takes a shown one away.
        self.show_notice()
        self.js("handleServerEvent({type:'backend_state', llm_loaded:true, llm_model_name:'big'})")
        self.assertEqual(self.notice(), [])

    def test_the_notice_of_a_card_whose_key_would_cross_the_network_in_the_clear_says_so(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.show_notice(plain_http_key=True, host='gpu-box.lan:1234', name='LAN box')
        [notice] = self.notice()
        self.assertEqual(notice['warnings'], ['This card would also send its API key over plain http://, which anyone on the '
                                              'network path could read. Use an https:// address.'])
        self.assertEqual(self.notice()[0]['title'], 'Send data to gpu-box.lan:1234?')

    def test_a_page_opened_while_a_notice_waits_shows_it(self):
        self.open_page(json.dumps(self.CARD).encode())
        init = {'type': 'init', 'data': {'llm_loaded': False, 'llm_history': [], 'data_use': self.NOTICE}}
        self.js(f'handleServerEvent({json.dumps(init)})')
        [notice] = self.notice()
        self.assertEqual(notice['title'], 'Send data to api.provider.example?')

    def test_a_card_the_page_knows_by_name_only_is_accepted_by_that_name(self):
        self.open_page(json.dumps({'cards': [{'name': 'Hand-written', 'url': 'https://api.provider.example/v1'}]}).encode())
        self.show_notice(card_id=None, name='Hand-written')
        self.js("document.querySelector('#data-use-notice .btn-primary').click()")
        [action] = self.state()['actions']
        self.assertEqual((action['action'], action['accept_data_use']), ('set_backend', True))
        self.assertEqual(action['card_id'], self.js('modelCards[0].id'))

    def test_a_warning_from_the_viewer_is_shown_when_a_card_is_switched_on(self):
        self.open_page(json.dumps(self.CARD).encode())
        text = "Warning: Model card 'LAN box' sends its API key over plain http:// to gpu-box.lan:1234, which is not on this computer."
        self.js(f"handleServerEvent({{type:'backend_state', llm_loaded:true, llm_model_name:'m', warning:{json.dumps(text)}}})")
        shown = json.loads(self.js("""JSON.stringify(Array.from(document.querySelectorAll('#chat-log .msg-warning'), w => [w.textContent, w.getAttribute('role'),
            w.querySelector('use').getAttribute('href')]))"""))
        self.assertEqual(shown, [[text, 'note', '#i-triangle-alert']])

    def test_the_card_editor_warns_about_a_key_sent_in_the_clear_to_another_computer(self):
        self.open_page(json.dumps({'cards': [{'id': 'mine', 'name': 'My API', 'url': 'http://gpu-box.lan:1234/v1', 'api_key': 'sk-FAKE'}]}).encode())
        warning = "document.querySelectorAll('.model-card .card-note.is-warning')[0]"
        text = ('This card would send its API key over plain http:// to gpu-box.lan:1234, which is not on this computer: '
                'anyone on the network path could read it. Use an https:// address.')
        self.assertFalse(self.js(f'{warning}.hidden'))
        self.assertEqual(self.js(f'{warning}.textContent'), text)
        self.assertEqual(self.js(f"{warning}.getAttribute('role')"), 'note')

        url, key = f"{self.card_inputs(0)}[1]", "document.querySelector('.model-card input[type=password]')"
        for typed_url, typed_key, shown in (
            ('https://gpu-box.lan:1234/v1', 'sk-FAKE', False),      # encrypted
            ('http://localhost:1234/v1', 'sk-FAKE', False),         # this computer
            ('http://127.0.0.1:1234/v1', 'sk-FAKE', False),
            ('http://[::1]:1234/v1', 'sk-FAKE', False),
            ('http://192.168.0.7/v1', '', False),                   # nothing to send
            ('http://192.168.0.7/v1', 'sk-FAKE', True),
            ('http://localhost.example.com/v1', 'sk-FAKE', True),
            ('not a url', 'sk-FAKE', False),
        ):
            with self.subTest(url=typed_url, key=typed_key):
                self.type_into(url, typed_url)
                self.type_into(key, typed_key)
                self.assertEqual(not self.js(f'{warning}.hidden'), shown)
        self.type_into(url, 'http://192.168.0.7/v1')
        self.assertEqual(self.js(f'{warning}.textContent'), text.replace('gpu-box.lan:1234', '192.168.0.7'))

    def test_a_card_without_a_key_or_with_a_local_address_shows_no_warning(self):
        self.open_page(json.dumps({'cards': [{'id': 'a', 'name': 'A', 'url': 'http://localhost:1234/v1', 'api_key': 'sk-FAKE'},
                                             {'id': 'b', 'name': 'B', 'url': 'http://gpu-box.lan/v1'}]}).encode())
        self.assertEqual(self.js("Array.from(document.querySelectorAll('.model-card .card-note.is-warning')).filter(n => !n.hidden).length"), 0)

    def log(self):
        """The chat log as [kind, text] for each message in it."""
        return json.loads(self.js("""JSON.stringify(Array.from(document.querySelectorAll('#chat-log .msg-wrapper'), wrapper => {
            const message = wrapper.querySelector('.msg');
            return [Array.from(message.classList).find(name => name !== 'msg'), message.textContent.trim().replace(/\\s+/g, ' '),
                    wrapper.querySelectorAll('img').length];
        }))"""))

    def test_a_message_typed_in_the_terminal_is_shown_as_the_users_and_its_answer_follows(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[]}})")
        # The events a turn started by `agent <message>` sends: they name no submission.
        self.js("handleServerEvent({type:'agent_thinking', model_name:'m'});"
                "handleServerEvent({type:'agent_accepted', query:'hide noise clusters', attachments:[]})")
        # The message, then the spinner that waits for its answer, whichever of the two events came first.
        self.assertEqual([entry[:2] for entry in self.log()][-2:], [['msg-user', 'hide noise clusters'], ['msg-system', 'Thinking (m)...']])
        locked = self.stop_button()
        self.assertEqual((locked['shown'], locked['send'], locked['input']), (True, True, True))

        self.js("handleServerEvent({type:'agent_response', explanation:'Hidden.', commands:'hide #noise#', terminal_output:'', tokens:null, reasoning:''})")
        self.assertEqual([entry[0] for entry in self.log()][-2:], ['msg-user', 'msg-agent'])
        self.assertEqual(self.js("document.querySelectorAll('#chat-log .msg-user').length"), 1)
        done = self.stop_button()
        self.assertEqual((done['shown'], done['send'], done['input']), (False, False, False))
        self.assertTrue(self.js('pendingSubmission === null'))

    def test_a_terminal_message_is_shown_as_text_and_with_its_images(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[]}})")
        shown = '<img src=x onerror="window.pwned = 1"> & <b>bold</b>'
        png = base64.b64encode(image_bytes()).decode()
        event = {'type': 'agent_accepted', 'query': shown, 'attachments': [{'name': 'a.png', 'data_url': 'data:image/png;base64,' + png},
                                                                          {'name': 'bad', 'data_url': 'https://example.org/x.png'}]}
        self.js(f'handleServerEvent({json.dumps(event)})')
        self.settle_frames(40)
        [entry] = [entry for entry in self.log() if entry[0] == 'msg-user']
        self.assertEqual(entry[1], shown)
        self.assertEqual(entry[2], 1)  # The picture; a link that is not an image the page was sent is not shown.
        self.assertIsNone(self.js('window.pwned ?? null') or None)

    def test_a_turn_of_another_page_is_not_shown_here(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[]}})")
        before = self.log()
        self.js("handleServerEvent({type:'agent_accepted', submission_id:'someone else', query:'not mine', attachments:[]});"
                "handleServerEvent({type:'agent_thinking', model_name:'m', submission_id:'someone else'})")
        self.assertEqual(self.log(), before)
        self.assertFalse(self.stop_button()['shown'])

    def test_a_message_sent_from_the_page_is_still_shown_once(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.start_turn('from here')
        self.assertEqual(self.js("document.querySelectorAll('#chat-log .msg-user').length"), 1)
        self.assertEqual([entry[1] for entry in self.log() if entry[0] == 'msg-user'], ['from here'])

    def test_a_history_problem_is_shown_as_an_error_and_keeps_the_spinner(self):
        self.open_page(json.dumps(self.CARD).encode())
        self.js("handleServerEvent({type:'init', data:{llm_loaded:true, llm_model_name:'m', llm_history:[]}});"
                "handleServerEvent({type:'agent_thinking', model_name:'m'});"
                "handleServerEvent({type:'agent_history_error', error:'The chat history could not be saved: disk full. It stays in memory until the Viewer is closed.'})")
        self.assertEqual(self.state()['errors'], ['Error: The chat history could not be saved: disk full. It stays in memory until the Viewer is closed.'])
        self.assertTrue(self.js("document.getElementById('thinking-bubble') !== null"))
        self.assertTrue(self.stop_button()['shown'])

    def test_a_page_opened_after_the_history_file_was_set_aside_is_told(self):
        self.open_page(json.dumps(self.CARD).encode())
        problem = 'The chat history C:/x/agent_history.json is unusable (Expecting value). It was kept as C:/x/agent_history.json.corrupt-1, and a new history was started.'
        init = {'type': 'init', 'data': {'llm_loaded': False, 'llm_history': [], 'history_problem': problem}}
        self.js(f'handleServerEvent({json.dumps(init)})')
        # The log is rebuilt for the history, so the error is written after it.
        self.assertEqual(self.state()['errors'], ['Error: ' + problem])

    def test_a_command_waiting_for_approval_is_run_or_discarded(self):
        self.open_page(json.dumps({'cards': [{'id': 'mine', 'name': 'My API'}]}).encode())
        waiting = {'command_id': 'c1', 'command': 'save <img src=x onerror=alert(1)>.h5',
                   'status': 'awaiting_user_input', 'approval': 'pending'}

        def update(request_id, *commands):
            event = {'type': 'command_request_updated', 'request_id': request_id,
                     'status': 'awaiting_user_input', 'commands': list(commands)}
            self.js(f'handleServerEvent({json.dumps(event)})')

        def approval():
            return json.loads(self.js("""JSON.stringify(Array.from(document.querySelectorAll('.command-approval'), row => ({
                text: row.textContent, images: row.querySelectorAll('img').length,
                buttons: Array.from(row.querySelectorAll('button'), b => [b.textContent, b.disabled])})))"""))

        self.js("handleServerEvent({type:'agent_command_request', request_id:'r1', status:'queued'})")
        update('another request', waiting)
        self.assertEqual(approval(), [])
        done = {'command_id': 'c0', 'command': 'select "a"', 'status': 'succeeded', 'approval': None}
        update('r1', done, waiting)
        [row] = approval()
        # The command is the model's text: shown, never parsed as markup.
        self.assertIn('save <img src=x onerror=alert(1)>.h5', row['text'])
        self.assertEqual(row['images'], 0)
        self.assertEqual(row['buttons'], [['Run', False], ['Discard', False]])

        self.js("document.querySelector('.command-approval .btn-primary').click()")
        self.assertEqual(self.state()['actions'][-1], {'action': 'decide_agent_command', 'request_id': 'r1', 'command_id': 'c1', 'run': True})
        self.assertEqual(approval()[0]['buttons'], [['Run', True], ['Discard', True]])

        update('r1', done, {**waiting, 'command_id': 'c2', 'command': 'print'})
        self.js("document.querySelectorAll('.command-approval button')[1].click()")
        self.assertEqual(self.state()['actions'][-1], {'action': 'decide_agent_command', 'request_id': 'r1', 'command_id': 'c2', 'run': False})

        # A page opened while a command waits shows it from the Viewer's state.
        init = {'type': 'init', 'data': {'llm_loaded': True, 'llm_history': [], 'agent_request_id': 'r1',
                'agent_command_request': {'request_id': 'r1', 'status': 'awaiting_user_input', 'commands': [waiting]}}}
        self.js(f'handleServerEvent({json.dumps(init)})')
        self.assertEqual([button for button, _ in approval()[0]['buttons']], ['Run', 'Discard'])

    press = ComposerTests.press

    def active(self):
        return self.js("document.activeElement.id || document.activeElement.className")

    def test_form_controls_and_the_buttons_of_a_card_are_named(self):
        self.open_page(json.dumps({'cards': [{'id': 'a', 'name': 'Alpha', 'url': 'http://localhost:1/v1'},
                                             {'id': 'b', 'name': 'Beta'}]}).encode())
        names = json.loads(self.js("""JSON.stringify(['chat-input-field', 'model-selector', 'agent-toggle-input', 'close-panel-btn']
            .map(id => document.getElementById(id).getAttribute('aria-label')))"""))
        self.assertEqual(names, ['Message to the agent', 'Select model card', 'Toggle agent on/off', 'Close panel'])
        # Each caption is the label of its own field, and no id is used twice.
        fields = json.loads(self.js("""JSON.stringify(Array.from(document.querySelectorAll('.model-card'), card =>
            Array.from(card.querySelectorAll('.card-field')).map(field => {
                const label = field.querySelector('label'), control = field.querySelector('input, textarea');
                return [label.localName, label.htmlFor === control.id, control.labels[0] === label, label.textContent];
            })))"""))
        captions = ['Name', 'Base URL', 'Model Name', 'Temperature', 'API Key', 'Custom Options (JSON)']
        for card in fields:
            self.assertEqual([entry[3] for entry in card], captions)
            self.assertTrue(all(entry[:3] == ['label', True, True] for entry in card))
        self.assertTrue(self.js("(ids => new Set(ids).size === ids.length)(Array.from(document.querySelectorAll('[id]'), e => e.id))"))

        buttons = """JSON.stringify(Array.from(document.querySelectorAll('.model-card'), card => Array.from(
            card.querySelectorAll('.model-card-header button'), b => [b.getAttribute('aria-label'), b.getAttribute('aria-expanded')])))"""
        self.assertEqual(json.loads(self.js(buttons)), [
            [['Move Alpha', None], ['Remove Alpha', None], ['Show details of Alpha', 'false']],
            [['Move Beta', None], ['Remove Beta', None], ['Show details of Beta', 'false']]])
        # The name follows an edit of the card's name, and aria-expanded the card's state.
        self.type_into(f"{self.card_inputs(1)}[0]", 'Gamma')
        self.js("document.querySelectorAll('.card-expand-btn')[1].click()")
        self.assertEqual(json.loads(self.js(buttons))[1], [['Move Gamma', None], ['Remove Gamma', None], ['Show details of Gamma', 'true']])
        self.js("document.querySelectorAll('.model-card-header')[1].click()")
        self.assertEqual(self.js("document.querySelectorAll('.card-expand-btn')[1].getAttribute('aria-expanded')"), 'false')
        self.js("document.getElementById('add-card-btn').click()")
        self.assertEqual(json.loads(self.js("(b => JSON.stringify([b.getAttribute('aria-expanded'), b.closest('.model-card').classList.contains('expanded')]))"
                                            "(Array.from(document.querySelectorAll('.card-expand-btn')).pop())")), ['true', True])

    def test_the_copy_button_says_how_the_copy_went_and_goes_back(self):
        self.open_page(json.dumps({'cards': [{'id': 'a', 'name': 'Alpha'}]}).encode())
        # Scale the 1.5 s reset timer down by 10x (150 ms) while exercising real setTimeout/clearTimeout cancellation.
        self.js(
            "(() => { const realSetTimeout = window.setTimeout.bind(window); "
            "window.setTimeout = (fn, ms, ...rest) => realSetTimeout(fn, ms >= 1000 ? Math.round(ms / 10) : ms, ...rest); })();"
            "window.copyResult = 'resolve'; navigator.clipboard.writeText = () => copyResult === 'resolve' ? Promise.resolve() : Promise.reject(new Error('denied'));"
            "appendAgentMsg('Done', 'select 1', null, '', ''); true"
        )
        button = "document.querySelector('.copy-btn')"
        state = f"JSON.stringify([{button}.textContent.trim(), {button}.getAttribute('aria-label'), {button}.classList.contains('is-copied')])"
        self.assertEqual(json.loads(self.js(state)), ['Copy', 'Copy commands', False])
        self.js(f'{button}.click(); true')
        self.wait_for(f"{button}.textContent.trim() === 'Copied!'")
        self.assertEqual(json.loads(self.js(state)), ['Copied!', 'Copied!', True])
        self.wait_for("document.getElementById('chat-announcer').textContent === 'Copied!'")
        # A second click while it says Copied! must not make that the label it goes back to.
        QTest.qWait(90)
        self.js(f'{button}.click(); true')
        QTest.qWait(90)  # past the first click's scaled 150 ms, inside the second's
        self.assertEqual(self.js(f'{button}.textContent.trim()'), 'Copied!')
        self.wait_for(f"{button}.textContent.trim() === 'Copy'")
        self.assertEqual(json.loads(self.js(state)), ['Copy', 'Copy commands', False])
        # A refused copy is shown and announced, not only logged.
        self.js("copyResult = 'reject'; true")
        self.js(f'{button}.click(); true')
        self.wait_for(f"{button}.textContent.trim() === 'Copy failed'")
        self.assertTrue(self.js(f"{button}.classList.contains('is-failed')"))
        self.wait_for("document.getElementById('chat-announcer').textContent === 'Copy failed'")
        self.wait_for(f"{button}.textContent.trim() === 'Copy' && !{button}.classList.contains('is-failed')")

    def test_custom_options_that_are_not_an_object_are_marked_and_are_not_saved(self):
        self.open_page(json.dumps({'cards': [{'id': 'a', 'name': 'Alpha', 'options': {'top_p': 1}}, {'id': 'b', 'name': 'Beta'}]}).encode())
        options = "document.querySelectorAll('.card-options')[0]"
        state = f"""JSON.stringify((() => {{
            const field = {options}, message = document.getElementById(field.getAttribute('aria-describedby') || 'none');
            return [field.getAttribute('aria-invalid'), message && !message.hidden && message.textContent,
                    document.getElementById('cards-save-message').hidden, JSON.stringify(modelCards[0].options)];
        }})())"""
        self.assertEqual(json.loads(self.js(state)), [None, None, True, '{"top_p":1}'])
        for typed in ('{"top_p": ', '[1, 2]', '3'):
            with self.subTest(typed=typed):
                self.type_into(options, typed)
                invalid, text, _, stored = json.loads(self.js(state))
                self.assertEqual((invalid, text), ('true', 'Custom Options must be a JSON object.'))
                self.assertEqual(stored, '{"top_p":1}')  # the card keeps its last valid options
        # Save does not store them: it stays pressable, says why, and takes the keyboard to the field.
        self.js("setModelsPanelOpen(true); document.getElementById('save-cards-btn').click(); true")
        self.assertEqual([a for a in self.state()['actions'] if a['action'] == 'save_model_cards'], [])
        self.assertFalse(self.js("document.getElementById('cards-save-message').hidden"))
        self.assertEqual(self.js("document.getElementById('cards-save-message').textContent"),
                         'Not saved: correct the Custom Options that show an error first.')
        self.assertEqual(self.js("document.getElementById('cards-save-message').getAttribute('role')"), 'alert')
        self.assertEqual(self.js("document.activeElement === document.querySelectorAll('.card-options')[0]"), True)
        self.assertFalse(self.js("document.getElementById('save-cards-btn').disabled"))
        # A card moved meanwhile does not save them either, and the text is not lost with the redraw.
        self.js("reorderCard(0, 1); true")
        self.assertEqual([a for a in self.state()['actions'] if a['action'] == 'save_model_cards'], [])
        moved = "document.querySelectorAll('.card-options')[1]"
        self.assertEqual(self.js(f'{moved}.value'), '3')
        self.assertEqual(self.js(f"{moved}.getAttribute('aria-invalid')"), 'true')
        # Corrected, the marks and the message go and Save stores it.
        self.type_into(moved, '{"top_p": 0.5}')
        self.assertEqual(self.js(f"{moved}.hasAttribute('aria-invalid') || {moved}.hasAttribute('aria-describedby')"), False)
        self.assertTrue(self.js("document.getElementById('cards-save-message').hidden"))
        self.js("document.getElementById('save-cards-btn').click(); true")
        [save] = [a for a in self.state()['actions'] if a['action'] == 'save_model_cards']
        self.assertEqual([card.get('options') for card in save['cards']], [None, {'top_p': 0.5}])

    def test_a_card_is_moved_with_the_arrow_keys_and_the_move_is_announced(self):
        self.open_page(json.dumps({'cards': [{'id': 'a', 'name': 'Alpha'}, {'id': 'b', 'name': 'Beta'}, {'id': 'c', 'name': 'Gamma'}]}).encode())
        self.js("setModelsPanelOpen(true); document.querySelectorAll('.model-card-header')[0].click(); true")
        handle = lambda i: f"document.querySelectorAll('.drag-handle')[{i}]"
        self.assertEqual(json.loads(self.js(f"JSON.stringify([{handle(0)}.localName, {handle(0)}.type, {handle(0)}.getAttribute('aria-label')])")),
                         ['button', 'button', 'Move Alpha'])
        hint = self.js(f"document.getElementById({handle(0)}.getAttribute('aria-describedby')).textContent")
        self.assertEqual(hint, 'Up and Down arrows move the card')
        self.js(f'{handle(0)}.focus(); true')
        self.press(Qt.Key_Down)
        self.assertEqual(self.js('modelCards.map(c => c.name).join()'), 'Beta,Alpha,Gamma')
        # The dropdown and the saved order follow, as after a drag; the card stays open.
        self.assertEqual(self.js("Array.from(document.getElementById('model-selector').options, o => o.textContent).join()"), 'Beta,Alpha,Gamma')
        [save] = [a for a in self.state()['actions'] if a['action'] == 'save_model_cards']
        self.assertEqual([card['name'] for card in save['cards']], ['Beta', 'Alpha', 'Gamma'])
        self.assertTrue(self.js("document.querySelectorAll('.model-card')[1].classList.contains('expanded')"))
        # The keyboard stays on the moved card's handle, and the new place is said.
        self.assertEqual(self.js(f"document.activeElement === {handle(1)}"), True)
        self.wait_for("document.getElementById('chat-announcer').textContent === 'Alpha moved to position 2 of 3'")
        self.press(Qt.Key_Down)
        self.wait_for("document.getElementById('chat-announcer').textContent === 'Alpha moved to position 3 of 3'")
        self.assertEqual(self.js('modelCards.map(c => c.name).join()'), 'Beta,Gamma,Alpha')
        # At the end, a further press moves nothing and saves nothing more.
        saves = len([a for a in self.state()['actions'] if a['action'] == 'save_model_cards'])
        self.press(Qt.Key_Down)
        self.assertEqual(len([a for a in self.state()['actions'] if a['action'] == 'save_model_cards']), saves)
        self.assertEqual(self.js(f"document.activeElement === {handle(2)}"), True)
        self.press(Qt.Key_Up)
        self.assertEqual(self.js('modelCards.map(c => c.name).join()'), 'Beta,Alpha,Gamma')
        # As a button, the handle is drawn as the plain handle was: its icon in the disabled-text colour, in either theme.
        for theme in ('light', 'dark'):
            self.js(f"document.documentElement.dataset.theme = '{theme}'; true")
            colours = json.loads(self.js("""JSON.stringify((() => {
                const handle = document.querySelector('.drag-handle'), probe = document.createElement('span');
                probe.style.color = 'var(--text-disabled)';
                handle.parentNode.appendChild(probe);
                const style = getComputedStyle(handle);
                const look = [style.color, getComputedStyle(probe).color, style.backgroundColor, style.borderTopColor];
                probe.remove();
                return look;
            })())"""))
            with self.subTest(theme=theme):
                self.assertEqual(colours[0], colours[1])
                self.assertEqual(colours[2:], ['rgba(0, 0, 0, 0)'] * 2)


if __name__ == '__main__':
    unittest.main()
