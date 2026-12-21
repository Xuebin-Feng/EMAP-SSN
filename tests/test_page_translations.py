# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The web pages the Viewer serves, shown in the Viewer's language.

A page marks its texts (web_ui/Page_Texts.py), the update command files
them in the catalogs (tests/test_update_translations.py), and the Viewer's
web server writes each one's translation in place of its English as it
serves the page or one of its scripts. These tests read and translate
pages, serve them, and open the Agent and metadata pages in Qt WebEngine
under the pseudo-language, where every ASCII letter a catalog supplies is
accented: a plain one a page shows, once the values a test filled in are
taken out, came from no catalog. The messages the Viewer sends the pages
are checked the same way. The Fold View page (esmfold.html and its scripts) is
translated like the others; Mol*'s own panels, which it shows only in its
Advanced view, stay English, since Mol* has no translations.
"""

import atexit
import contextlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from urllib.parse import urlsplit

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Set before Qt WebEngine starts Chromium, as tests/test_agent_composer.py does.
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for folder in (SRC, ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from http.server import ThreadingHTTPServer

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import QInputMethodEvent
from PySide6.QtTest import QTest
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineScript
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication

from desktop.Desktop_App import install_translations, language_web_font_css
from desktop.Studio_Theme import web_theme_css
from utilities.Localization import Message, display_text, pseudo_translate
from web_ui import Page_Texts
from web_ui.Page_Texts import (
    PAGE_CONTEXTS,
    language_tag,
    page_context,
    read_page,
    translated_file,
    translated_source,
)
from web_ui.Web_Server import (
    MIME_TYPES,
    WebServerHandler,
    content_security_policy,
    page_in_theme_color,
    page_in_viewer_language,
)
from tests.agent_fixtures import image_bytes
from tests.translation_fixtures import pseudo_language, unmarked_page_texts

LINK = re.compile(r"https?://\S+")


def pseudo(context, text):
    """The pseudo-language as translated_file's translate: the context is the catalog's business."""
    return pseudo_translate(text)


class ReadPageTests(unittest.TestCase):
    def texts(self, source, suffix=".html"):
        page = read_page(source, suffix)
        self.assertEqual(page.problems, [])
        for text in page.texts:
            self.assertTrue(source[text.start:text.end])
        return [(text.kind, text.text) for text in page.texts]

    def test_a_marked_elements_content_is_one_text_with_its_markup(self):
        source = '<p>\r\n<b data-i18n>\r\n   Range <code>min-max</code>,\r\n   say  </b> left</p>'
        page = read_page(source, ".html")
        (text,) = page.texts
        self.assertEqual((text.kind, text.text, text.line), ("content", "Range <code>min-max</code>, say", 3))
        self.assertEqual(source[text.start:text.end], "Range <code>min-max</code>,\r\n   say")
        self.assertEqual(page.unmarked, [(4, "left")])

    def test_a_text_attribute_with_a_letter_is_a_text_wherever_it_is(self):
        source = ('<div title="Close &amp; go" class="Plain" data-note="Plain">'
                  "<input placeholder='Ask...' value=\"Plain\"><img alt=Logo>"
                  '<span aria-label="Two&#10;lines" title="✕"></span></div>')
        self.assertEqual(self.texts(source), [
            ("attribute", "Close & go"), ("attribute", "Ask..."), ("attribute", "Logo"), ("attribute", "Two\nlines"),
        ])

    def test_attributes_inside_a_marked_element_belong_to_its_text(self):
        source = '<p data-i18n title="Own">Say <abbr title="Inner">it</abbr></p>'
        self.assertEqual(self.texts(source), [("attribute", "Own"), ("content", 'Say <abbr title="Inner">it</abbr>')])

    def test_a_script_marks_its_texts_with_t(self):
        script = (
            "// t('A comment')\n"
            "/* t(\"Another\") */\n"
            "const a = t(\"Plain\"), b = t('Single {name}', {name: 'Plain value'});\n"
            "const c = t(\"Say \\\"hi\\\"\\u0021\\x21\"), d = obj.t('Method'), e = t;\n"
            "const f = `Tab ${t(\"Inside a template\")} ${`nested ${t('Deeper')}`}`;\n"
            "const g = text.replace(/t\\(\"x/g, '') / 2;\n"
            "function t(text) { return text; }\n"
            "const h = 'it\\'s t(\"not\") marked';\n"
        )
        self.assertEqual(self.texts(script, ".js"), [
            ("script", "Plain"), ("script", "Single {name}"), ("script", 'Say "hi"!!'),
            ("script", "Inside a template"), ("script", "Deeper"),
        ])
        page = read_page(f"<script>\n{script}</script><p data-i18n>Last</p>", ".html")
        self.assertEqual([(text.kind, text.text, text.line) for text in page.texts][-2:],
                         [("script", "Deeper", 6), ("content", "Last", 10)])

    def test_unmarked_text_is_what_an_element_shows_outside_marked_ones(self):
        source = ("<title>Page</title><style>p { content: 'Style'; }</style>"
                  "<script>const s = 'Script';</script><p translate=\"no\">Name <b>Bold</b></p>"
                  "<template><p>Template</p></template><p data-i18n>Marked</p><p>  Plain\n text </p>&times;")
        self.assertEqual(read_page(source, ".html").unmarked, [(1, "Page"), (1, "Plain text")])

    def test_texts_no_catalog_can_list_are_problems(self):
        source = (
            "<br data-i18n>\n"
            "<p data-i18n>Outer <b data-i18n>inner</b></p>\n"
            "<p data-i18n> <span class=\"x\"></span> </p>\n"
            "<p data-i18n>%n files</p>\n"
            "<script>\nt(`Template ${x}`); t(name); t('Sum ' + x); t();\n</script>\n"
            "<script>const broken = 'never closed;</script>\n"
        )
        problems = read_page(source, ".html").problems
        self.assertEqual([line for line, _ in problems], [1, 2, 3, 4, 6, 6, 6, 6, 8])
        self.assertIn("<br> has none", problems[0][1])
        self.assertIn("inside another marked element", problems[1][1])
        self.assertIn("holds no text", problems[2][1])
        self.assertIn("can't be counted", problems[3][1])
        self.assertTrue(all("plain string literal" in explanation for _, explanation in problems[4:8]))
        self.assertIn("can't be read", problems[8][1])


class TranslatedFileTests(unittest.TestCase):
    def test_each_text_is_written_as_its_place_needs(self):
        source = ('<html lang="en"><p data-i18n>Say <b>it</b></p><i title=\'Quote\'></i>'
                  '<script>t("Script");</script></html>')
        translations = {"Say <b>it</b>": "Sag <b>es</b>", "Quote": 'A "q" & <b>', "Script": "</script><b>"}
        self.assertEqual(
            translated_source(source, ".html", translations.get),
            '<html lang="en"><p data-i18n>Sag <b>es</b></p><i title="A &quot;q&quot; &amp; &lt;b&gt;"></i>'
            '<script>t("\\u003c/script>\\u003cb>");</script></html>',
        )
        script = "a = t('Line'); b = t(\"Sep\");"
        self.assertEqual(translated_source(script, ".js", {"Line": "x\u2028y", "Sep": 'q"'}.get),
                         'a = t("x\\u2028y"); b = t("q\\"");')

    def test_only_the_pages_files_are_translated(self):
        page = SRC / "web_ui" / "agent" / "agent.html"
        body = page.read_bytes()
        self.assertEqual(translated_file(page, body, None, pseudo), body)
        for other in (SRC / "web_ui" / "page_text.js", SRC / "resources" / "agent" / "marked.umd.js",
                      SRC / "resources" / "esmfold" / "molstar.js", SRC / "resources" / "esmfold" / "molstar.css",
                      SRC / "resources" / "esmfold" / "molstar-dark.css"):
            with self.subTest(other=other.name):
                self.assertIsNone(page_context(other))
                self.assertEqual(translated_file(other, other.read_bytes(), "pseudo", pseudo), other.read_bytes())
        self.assertIsNone(page_context(ROOT / "agent.html"))
        self.assertEqual({page_context(SRC / relative) for relative in PAGE_CONTEXTS}, set(PAGE_CONTEXTS.values()))

    def test_a_real_language_names_itself_in_the_page(self):
        page = SRC / "web_ui" / "agent" / "agent.html"
        body = page.read_bytes()
        self.assertIn('<html lang="en">', body.decode("utf-8"))
        shown = translated_file(page, body, "zh_CN", lambda context, text: text).decode("utf-8")
        self.assertIn('<html lang="zh-CN">', shown)
        self.assertIn('<html lang="en">', translated_file(page, body, "pseudo", pseudo).decode("utf-8"))
        self.assertEqual([language_tag(code) for code in ("zh_CN", "de", "pt_BR", "sr_Latn_RS", "pseudo", None)],
                         ["zh-CN", "de", "pt-BR", "sr-Latn-RS", None, None])

    def test_a_language_with_a_bundled_font_brings_it_to_the_page(self):
        page = SRC / "web_ui" / "agent" / "agent.html"
        body = page.read_bytes()
        styles = "@font-face { font-family: 'Noto Sans'; src: url('/fonts/x.ttf'); }"
        shown = translated_file(page, body, "zh_CN", lambda context, text: text, styles=styles).decode("utf-8")
        head, end, _ = shown.partition("</head>")
        self.assertTrue(end and head.endswith(f"<style>\n{styles}\n</style>\n"), head[-200:])
        self.assertEqual(shown.count(styles), 1)
        # Only a page in a real language: not English, the pseudo-language or a script.
        self.assertEqual(translated_file(page, body, None, pseudo, styles=styles), body)
        self.assertNotIn(styles, translated_file(page, body, "pseudo", pseudo, styles=styles).decode("utf-8"))
        script = SRC / "resources" / "agent" / "attachments.js"
        self.assertNotIn(
            styles, translated_file(script, script.read_bytes(), "zh_CN", lambda c, t: t, styles=styles).decode("utf-8")
        )

    def test_every_page_file_reads_without_problems(self):
        for relative in PAGE_CONTEXTS:
            path = SRC / relative
            with self.subTest(page=relative):
                page = read_page(path.read_text(encoding="utf-8"), path.suffix)
                self.assertEqual(page.problems, [])
                # A page has many texts; one of its scripts may have only a few.
                self.assertGreater(len(page.texts), 10 if path.suffix == ".html" else 0)


class PageCheckTests(unittest.TestCase):
    """unmarked_page_texts (tests/translation_fixtures.py) on the real pages and a made-up one."""

    def test_every_text_the_pages_show_is_marked(self):
        for relative in PAGE_CONTEXTS:
            path = SRC / relative
            with self.subTest(page=relative):
                self.assertEqual(unmarked_page_texts(path.read_text(encoding="utf-8"), path.suffix), [])

    def test_the_check_finds_each_way_a_script_shows_text(self):
        script = "\n".join([
            "a.textContent = 'Set';",
            "a.innerHTML = `<b class=\"x\">Template</b> ${name}`;",
            "a.title = flag === 'compared' ? t('Marked') : 'Either';",
            "a.placeholder = t('Marked {x}', {x: 'Value'});",
            "a.setAttribute('aria-label', 'Labelled'); a.setAttribute('class', 'not text');",
            "row.append('Appended ', code);",
            "window.confirm('Confirmed?'); throw new Error(`Failed ${t('Inner')}`);",
            "columns.push({title: 'Column', field: 'Not shown', placeholder: \"Empty\"});",
            "a.innerHTML = '<div class=\"no letters shown\"></div>'; a.textContent = x.replaceAll('_', ' ');",
            "a.title = url || 'https://example.org/link'; console.error('Developer');",
            "a.textContent = name.replace('Prefix', '');",
        ])
        self.assertEqual(sorted(text for _, text in unmarked_page_texts(script, ".js")), sorted([
            "Set", "<b class=\"x\">Template</b> ", "Either", "Value", "Labelled", "Appended ", "Confirmed?",
            "Failed ", "Column", "Empty",
        ]))


class FixtureHandler(WebServerHandler):
    """Serves the files a test names, through the Viewer's own serve_file."""

    files = {}
    body = None

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/agent_resource/model_card.json":
            # Never the real file, which holds the user's API keys.
            status, body = type(self).body
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        file = type(self).files.get(path)
        if file is None:
            self.send_error(404)
            return
        self.serve_file(str(file), MIME_TYPES.get(file.suffix, "application/octet-stream"))


class PageHandler(FixtureHandler):
    files = {
        "/agent.html": SRC / "web_ui" / "agent" / "agent.html",
        "/page_text.js": SRC / "web_ui" / "page_text.js",
        "/agent_resource/attachments.js": SRC / "resources" / "agent" / "attachments.js",
        "/agent_resource/marked.umd.js": SRC / "resources" / "agent" / "marked.umd.js",
        "/meta.html": SRC / "web_ui" / "meta" / "meta.html",
        "/meta_resource/tabulator.min.js": SRC / "resources" / "meta" / "tabulator.min.js",
        "/meta_resource/tabulator.min.css": SRC / "resources" / "meta" / "tabulator.min.css",
        "/fonts/fonts.css": SRC / "resources" / "fonts" / "fonts.css",
        "/fonts/desktop/noto/NotoSansSC/NotoSansSC-Regular.ttf":
            SRC / "resources" / "fonts" / "desktop" / "noto" / "NotoSansSC" / "NotoSansSC-Regular.ttf",
        "/fonts/desktop/noto/NotoSansSC/NotoSansSC-Bold.ttf":
            SRC / "resources" / "fonts" / "desktop" / "noto" / "NotoSansSC" / "NotoSansSC-Bold.ttf",
        "/esmfold.html": SRC / "web_ui" / "esmfold" / "esmfold.html",
        "/esmfold_shell.js": SRC / "web_ui" / "esmfold" / "esmfold_shell.js",
        "/esmfold_layers.js": SRC / "web_ui" / "esmfold" / "esmfold_layers.js",
        "/esmfold_superposition.js": SRC / "web_ui" / "esmfold" / "esmfold_superposition.js",
        "/esmfold_structures.js": SRC / "web_ui" / "esmfold" / "esmfold_structures.js",
        "/esmfold_session.js": SRC / "web_ui" / "esmfold" / "esmfold_session.js",
        "/esmfold_color.js": SRC / "web_ui" / "esmfold" / "esmfold_color.js",
        "/esmfold_residue.js": SRC / "web_ui" / "esmfold" / "esmfold_residue.js",
        "/esmfold_sequence.js": SRC / "web_ui" / "esmfold" / "esmfold_sequence.js",
        "/esmfold_tools.js": SRC / "web_ui" / "esmfold" / "esmfold_tools.js",
        "/esmfold_image.js": SRC / "web_ui" / "esmfold" / "esmfold_image.js",
        "/esmfold_jobs.js": SRC / "web_ui" / "esmfold" / "esmfold_jobs.js",
        "/esmfold/molstar.js": SRC / "resources" / "esmfold" / "molstar.js",
        "/tree.html": SRC / "web_ui" / "tree" / "tree.html",
        **{f"/tree_{name}.js": SRC / "web_ui" / "tree" / f"tree_{name}.js" for name in ("model", "layout", "render", "nav", "session")},
    }


# A text each page file shows, to find in the file as it is served.
SERVED_TEXTS = {
    "/agent.html": "Clear Chat",
    "/agent_resource/attachments.js": "Remove attachment",
    "/meta.html": "Got it",
    "/esmfold.html": "Skip to the controls",
    "/esmfold_shell.js": "Reconnecting...",
    "/esmfold_layers.js": "no layer {layer} for {file}",
    "/esmfold_superposition.js": "structure data is not loaded",
    "/esmfold_structures.js": "Make pivot",
    "/esmfold_session.js": "Session saved.",
    "/esmfold_color.js": "More colorings",
    "/esmfold_residue.js": "Pinned. Escape clears it.",
    "/esmfold_sequence.js": "Sequence of {name}, chain {chain}",
    "/esmfold_tools.js": "Click a residue to label it.",
    "/esmfold_image.js": "Saved fold-view.png.",
    "/esmfold_jobs.js": "Copied the log path.",
    "/tree.html": "Check again",
    "/tree_session.js": "No alignment is loaded",
    "/tree_nav.js": "A node of this network",
}


def start_server(test_case, handler, viewer=None):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.viewer = viewer or SimpleNamespace(communicator=SimpleNamespace(handle_action=lambda data: None))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()

    def stop():
        server.shutdown()
        server.server_close()
        thread.join()

    test_case.addCleanup(stop)
    return server


def request(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response, response.read()
    finally:
        connection.close()


class ServedPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_pages_come_in_the_viewers_language_with_a_policy_for_what_is_served(self):
        server = start_server(self, PageHandler)
        english = {path: request(server, "GET", path)[1] for path in PageHandler.files}
        for path, file in PageHandler.files.items():
            # In the theme colour, which tests/test_web_page_theme.py checks.
            self.assertEqual(english[path], page_in_theme_color(str(file), file.read_bytes()), path)
        pseudo_language(self, self.app)
        for path, file in PageHandler.files.items():
            response, body = request(server, "GET", path)
            with self.subTest(path=path):
                if page_context(file) is None:
                    self.assertEqual(body, file.read_bytes())
                    continue
                self.assertNotEqual(body, file.read_bytes())
                self.assertIn(pseudo_translate(SERVED_TEXTS[path]), body.decode("utf-8"))
                if file.suffix == ".html":
                    self.assertEqual(response.getheader("Content-Security-Policy"),
                                     content_security_policy(str(file), body))
        self.assertEqual({path for path, file in PageHandler.files.items() if page_context(file)},
                         set(SERVED_TEXTS))

    def test_a_chinese_page_names_the_bundled_chinese_font(self):
        server = start_server(self, PageHandler)
        install_translations(self.app, "zh_CN")
        self.addCleanup(install_translations, self.app, None)
        fonts = language_web_font_css("zh_CN", "/fonts/desktop/")
        self.assertIn("url('/fonts/desktop/noto/NotoSansSC/NotoSansSC-Regular.ttf')", fonts)
        for path in ("/agent.html", "/meta.html"):
            with self.subTest(path=path):
                body = request(server, "GET", path)[1].decode("utf-8")
                self.assertIn('<html lang="zh-CN">', body)
                # At the end of the head, before only the theme colour's styles.
                self.assertIn(f"<style>\n{fonts}\n</style>\n<style>\n{web_theme_css()}\n</style>\n</head>", body)

    def test_a_page_that_cannot_be_translated_comes_in_english(self):
        page = SRC / "web_ui" / "agent" / "agent.html"
        with mock.patch("web_ui.Web_Server.translated_file", side_effect=UnicodeDecodeError("utf-8", b"", 0, 1, "x")), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(page_in_viewer_language(str(page), b"body"), b"body")
        self.assertIn("Could not show agent.html in the Viewer's language", printed.getvalue())

    def test_the_image_check_answers_in_the_viewers_language(self):
        from web_ui.agent import agent_backend
        from web_ui.Plugin_Manager import WebPluginRegistry

        viewer = SimpleNamespace(communicator=SimpleNamespace(handle_action=lambda data: None))
        server = start_server(self, PageHandler, viewer)
        # The Agent plugin answers it, as the Viewer's plugin manager registers it.
        registry = WebPluginRegistry(viewer)
        agent_backend.register_backend(registry, viewer)
        server.api_routes = registry.api_routes
        pseudo_language(self, self.app)
        headers = {"Host": f"127.0.0.1:{server.server_port}", "Content-Type": "application/octet-stream"}
        _, body = request(server, "POST", "/api/agent/image", b"not an image", headers)
        self.assert_translated(json.loads(body)["error"])
        _, body = request(server, "POST", "/api/agent/image", b"", headers)
        self.assert_translated(json.loads(body)["error"])

    def assert_translated(self, text, *values):
        for value in values:
            text = text.replace(str(value), "")
        self.assertEqual(re.findall("[A-Za-z]", text), [], text)


class RecordingPage(QWebEnginePage):
    """A page that keeps the text of each alert() and confirm(), and answers confirm() with answer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dialogs = []
        self.answer = False

    def javaScriptAlert(self, origin, message):
        self.dialogs.append(message)

    def javaScriptConfirm(self, origin, message):
        self.dialogs.append(message)
        return self.answer


# The texts every element shows, its title, placeholder, screen-reader
# name and image description, and the page's title.
SHOWN_TEXTS = """(() => {
    const shown = [document.title];
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (!node.parentElement.closest('script, style')) shown.push(node.textContent);
    }
    for (const element of document.querySelectorAll('[title], [placeholder], [aria-label], [alt]')) {
        for (const name of ['title', 'placeholder', 'aria-label', 'alt']) {
            if (element.hasAttribute(name)) shown.push(element.getAttribute(name));
        }
    }
    return JSON.stringify(shown.filter(text => text.trim()));
})()"""

# Card names and every value the conversation fills in hold no letter, so
# whatever letter shows came from the page. The page shows data of its own
# too: the JSON the Custom Options field shows as its example, and the
# names of the cards it starts with or adds, which it saves in
# model_card.json and so leaves English.
PAGE_DATA = ('{\n  "reasoning_effort": "low"\n}', "Ollama (Local)", "LM Studio (Local)", "Llama.cpp (Local)",
             "New Model")
CARDS = {"cards": [
    {"id": "first", "name": "1", "url": "http://localhost:1/v1", "model": "2", "api_key": "", "temperature": 0},
    {"id": "second", "name": "", "url": "http://localhost:3/v1", "model": "4", "api_key": "", "temperature": 0},
]}


_SHARED_VIEW = None
_SHARED_PAGE = None
_SHARED_SHUTDOWN_REGISTERED = False


def _run_js_now(page, source, timeout=5.0):
    result = []
    loop = QEventLoop()

    def _on_result(value):
        result.append(value)
        if loop.isRunning():
            loop.quit()

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    page.runJavaScript(source, _on_result)
    if not result:
        timer.start(int(timeout * 1000))
        loop.exec()
    timer.stop()
    return (True, result[0]) if result else (False, None)


def _navigate_blank(view, app, timeout=3.0):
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
    global _SHARED_VIEW, _SHARED_PAGE
    view, page = _SHARED_VIEW, _SHARED_PAGE
    _SHARED_VIEW = None
    _SHARED_PAGE = None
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
    if page is not None:
        try:
            page.deleteLater()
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
    global _SHARED_VIEW, _SHARED_PAGE, _SHARED_SHUTDOWN_REGISTERED
    app = QApplication.instance() or QApplication([])
    if _SHARED_VIEW is None:
        view = QWebEngineView()
        page = RecordingPage(view)
        view.setPage(page)
        script = QWebEngineScript()
        script.setInjectionPoint(QWebEngineScript.DocumentCreation)
        script.setWorldId(QWebEngineScript.MainWorld)
        script.setSourceCode(
            "window.EventSource = class { close() {} };"
            "Object.defineProperty(navigator, 'clipboard', {value: {writeText: () => Promise.resolve()}});"
            "window.__pendingFetches = 0;"
            "(() => { const realFetch = window.fetch.bind(window);"
            "  window.fetch = (...args) => {"
            "    window.__pendingFetches++;"
            "    return Promise.resolve(realFetch(...args)).finally(() => { window.__pendingFetches--; });"
            "  }; })();"
        )
        page.scripts().insert(script)
        view.resize(1200, 800)
        view.show()
        _SHARED_VIEW = view
        _SHARED_PAGE = page
        if not _SHARED_SHUTDOWN_REGISTERED:
            atexit.register(_shutdown_shared_view)
            _SHARED_SHUTDOWN_REGISTERED = True
    return app, _SHARED_VIEW, _SHARED_PAGE


class WebPageTestCase(unittest.TestCase):
    """A page in Qt WebEngine under the pseudo-language, served as the Viewer serves it.

    page_data lists what a page shows that is data, not its own text.
    """

    page_data = ()

    @classmethod
    def setUpClass(cls):
        cls.app, cls.view, cls.page = _get_shared_view()
        cls.view.setZoomFactor(1.0)
        cls.view.resize(1200, 800)
        cls._shared_server = ThreadingHTTPServer(("127.0.0.1", 0), PageHandler)
        cls._shared_server.viewer = SimpleNamespace(
            communicator=SimpleNamespace(handle_action=lambda data: None)
        )
        cls._shared_thread = threading.Thread(
            target=cls._shared_server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        cls._shared_thread.start()

    @classmethod
    def tearDownClass(cls):
        _navigate_blank(cls.view, cls.app)
        cls.view.setZoomFactor(1.0)
        cls.view.resize(1200, 800)
        cls._shared_server.shutdown()
        cls._shared_server.server_close()
        cls._shared_thread.join()

    def setUp(self):
        self.actions = []

        def handle(data):
            if data.get("action") == "fail":
                raise RuntimeError("The test asked for a failed action.")
            self.actions.append(data)

        self.server = self._shared_server
        self.server.viewer.communicator.handle_action = handle
        pseudo_language(self, self.app)
        self.page.dialogs.clear()
        self.page.answer = False
        self.shown = []

    def tearDown(self):
        if self.view.url().scheme() in ("http", "https"):
            try:
                _run_js_now(
                    self.page,
                    "(() => { try { localStorage.clear(); sessionStorage.clear(); } catch (e) {} return 1; })()",
                    timeout=1.0,
                )
            except Exception:
                pass
        super().tearDown()

    def js(self, source):
        ok, value = _run_js_now(self.page, source, timeout=5.0)
        self.assertTrue(ok, source)
        return value

    def wait_for(self, source):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if self.js(source):
                return
            self.app.processEvents()
            time.sleep(0.008)
        self.fail("Timed out: " + source)

    def load(self, path, ready):
        """Open the page at path, and wait until the script ready says it has set itself up."""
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
            self.view.load(QUrl(f"http://127.0.0.1:{self.server.server_port}{path}"))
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
        self.wait_for(ready)

    def flush_actions(self, timeout=5.0):
        """Wait until any queued macrotask and in-flight /api/action fetches have settled."""
        self.js("window.__actionFlushed = false; setTimeout(() => { window.__actionFlushed = true; }, 0); 1")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.js("Boolean(window.__actionFlushed) && (window.__pendingFetches || 0) === 0"):
                self.app.processEvents()
                return
            self.app.processEvents()
            time.sleep(0.005)
        self.fail("Timed out waiting for pending actions to settle")

    def collect(self):
        self.shown += json.loads(self.js(SHOWN_TEXTS))

    def run_and_collect(self, *sources):
        for source in sources:
            self.js(source)
            self.collect()

    def assert_translated(self, *values):
        self.assertTrue(self.shown)
        values = sorted({str(value) for value in values + tuple(self.page_data)}, key=len, reverse=True)
        for text in self.shown:
            left = LINK.sub("", text)
            for value in values:
                left = left.replace(value, "")
            self.assertEqual(re.findall("[A-Za-z]", left), [], text)

class AgentPageTests(WebPageTestCase):
    """The Agent page in each state it can show."""

    page_data = PAGE_DATA

    def open(self, cards=CARDS, status=200):
        PageHandler.body = (status, cards if isinstance(cards, bytes) else json.dumps(cards).encode())
        self.load("/agent.html", "document.getElementById('capture-viewer-btn').onclick !== null")

    def test_the_page_as_it_opens_and_connects(self):
        self.open()
        self.assertEqual(self.js("document.documentElement.lang"), "en")
        self.collect()
        self.run_and_collect(
            "handleServerEvent({type: 'init', data: {llm_loaded: false, llm_history: []}})",
            "handleServerEvent({type: 'init', data: {llm_loaded: true, llm_model_name: '5', llm_history: []}})",
            "eventSource.onopen()",
            "eventSource.onerror()",
            "toggleTheme()",
            "toggleTheme()",
        )
        self.assertEqual(self.js("t('{a} {{b}} {c}', {a: 1})"), "1 {b} {c}")
        self.assert_translated()

    def test_the_model_cards(self):
        self.open()
        self.run_and_collect(
            "document.getElementById('models-panel-btn').click()",
            "document.querySelectorAll('.model-card-header').forEach(header => header.click())",
            "document.querySelector('.show-key-btn').click()",
            "showCardsSaved()",
            "modelCards[0].name = '6'; activateCard(modelCards[0])",
            "modelCards[1].temperature = 1; activateCard(modelCards[1])",
            "addCard()",
            "removeCard(2); removeCard(1); removeCard(0)",
        )
        self.assertEqual(self.js("modelCards.length"), 1)
        self.assert_translated()

    def test_a_card_file_the_page_cannot_use(self):
        for body, status in ((b"{", 200), (b"[]", 200), (b"{}", 500)):
            with self.subTest(body=body, status=status):
                self.open(body, status)
                self.run_and_collect("handleServerEvent({type: 'init', data: {llm_loaded: false, llm_history: []}})")
                self.assertEqual(self.js("document.querySelectorAll('#chat-log .msg-error').length"), 1)
        self.assert_translated("500")

    def test_a_conversation(self):
        self.open()
        self.run_and_collect(
            "handleServerEvent({type: 'init', data: {llm_loaded: true, llm_model_name: '5', llm_history: []}})",
            "updateLLMState({llm_loaded: false}); updateLLMState({llm_loaded: true, llm_model_name: '7'})",
            "setAgentThinking('8')",
            "setAgentThinking('8', true)",
            "appendUserMsg('9', [{data_url: 'data:image/png;base64,AAAA'}])",
            "appendAgentMsg('10', '11', {total: 12, prompt: 13, completion: 14, requests: 15}, '16', '17')",
            "document.querySelector('.thought-box-header').click()",
            "document.querySelector('.copy-btn').click()",
            "appendErrorMsg('18')",
        )
        self.wait_for("document.querySelector('.copy-btn').textContent !== " + json.dumps(pseudo_translate("Copy")))
        self.collect()
        statuses = ("queued", "running", "succeeded", "failed", "cancelled", "skipped", "awaiting_user_input")
        for status in statuses:
            self.run_and_collect(f"activeCommandRequest = 'request'; showCommandRequest('request', '{status}', ["
                                 "{approval: 'pending', status: 'awaiting_user_input', command: '19', command_id: 'c'},"
                                 f"{{approval: null, status: '{status}', command: '20', command_id: 'status-{status}'}}])")
        self.assertEqual(self.js("document.querySelectorAll('.command-approval button').length"), 2)
        self.run_and_collect("sendAction({action: 'fail'})")
        self.wait_for("document.querySelectorAll('#chat-log .msg-error').length === 2")
        self.collect()
        # Clear Chat asks in the page's own dialog, whose texts are collected with the page's, not with confirm().
        self.run_and_collect("document.getElementById('clear-chat-btn').click()")
        self.assertTrue(self.js("document.getElementById('clear-chat-dialog').open"))
        self.js("document.querySelector('#clear-chat-dialog button[value=clear]').click()")
        self.wait_for("document.querySelectorAll('#chat-log .msg-user').length === 0")
        self.collect()
        self.assertEqual(self.page.dialogs, [])
        self.assert_translated("500")

    def test_attachments(self):
        self.open()
        self.js("handleServerEvent({type: 'init', data: {llm_loaded: true, llm_model_name: '5', llm_history: []}})")
        self.run_and_collect(
            "reserveAttachment('20')",
            "addImageFiles([new File(['21'], '', {type: 'text/plain'})])",
        )
        self.wait_for("document.getElementById('attachment-notice').textContent !== ''")
        self.collect()
        self.run_and_collect(
            "captureViewerAttachment()",
            "finishCapture({capture_token: Array.from(captureRequests.keys())[0], error: '22'})",
            "for (let i = 0; i < 11; i++) reserveAttachment(String(i))",
            "pendingSubmission = {submission_id: 'one', query: '', attachments: []};"
            "submissionTransportFailed(pendingSubmission)",
        )
        self.assert_translated()


class ChinesePageFontTests(WebPageTestCase):
    """A page served in Simplified Chinese draws its Chinese in the bundled font (Noto Sans SC).

    The page names it by Desktop_App.WEB_LANGUAGE_FAMILY, which the shown
    language's @font-face rules declare.
    """

    def setUp(self):
        super().setUp()
        install_translations(self.app, "zh_CN")
        self.addCleanup(install_translations, self.app, None)

    def test_the_agent_page_loads_the_bundled_chinese_font(self):
        PageHandler.body = (200, json.dumps(CARDS).encode())
        self.load("/agent.html", "document.getElementById('capture-viewer-btn').onclick !== null")
        self.assertEqual(self.js("document.documentElement.lang"), "zh-CN")
        # The faces Desktop_App.language_web_font_css adds load once Chinese shows,
        # the regular one for the page's ordinary text.
        chinese = "[...document.fonts].filter(face => face.unicodeRange.toUpperCase().includes('4E00-9FFF'))"
        self.wait_for(f"{chinese}.some(face => face.weight === '400' && face.status === 'loaded')")
        faces = json.loads(self.js(f"JSON.stringify({chinese}.map(face => [face.family, face.weight, face.status]))"))
        from desktop.Desktop_App import WEB_LANGUAGE_FAMILY

        self.assertIn([WEB_LANGUAGE_FAMILY, "400", "loaded"],
                      [[family.strip('"'), weight, status] for family, weight, status in faces])


class AgentErrorLineTests(WebPageTestCase):
    """The Agent page's error line is one text, so each language punctuates it as it writes.

    It once put a translated bold "Error:" before the message with a space of
    its own, and Chinese read "错误： …".
    """

    def shown_error(self, message):
        """The error line's text, and its bold label's, after the page shows message."""
        PageHandler.body = (200, json.dumps(CARDS).encode())
        self.load("/agent.html", "document.getElementById('capture-viewer-btn').onclick !== null")
        self.js(f"appendErrorMsg({json.dumps(message)})")
        line = "document.querySelector('#chat-log .msg-error')"
        return self.js(f"{line}.textContent"), self.js(f"{line}.querySelector('b').textContent")

    def test_english_reads_as_before(self):
        install_translations(self.app, None)  # These page tests start in the pseudo-language.
        # The message is still escaped: its markup shows as text.
        self.assertEqual(self.shown_error("<x> & y"), ("Error: <x> & y", "Error:"))

    def test_the_pseudo_language_shows_it_as_one_text(self):
        shown, label = self.shown_error("18")
        self.assertTrue(shown.startswith("[") and shown.endswith("18]"), shown)
        self.assertEqual(label, pseudo_translate("Error:")[1:-1], "the label stays bold inside the one text")

    def test_chinese_puts_no_space_after_its_colon(self):
        install_translations(self.app, "zh_CN")
        self.addCleanup(install_translations, self.app, None)
        self.assertEqual(self.shown_error("<连接失败>"), ("错误：<连接失败>", "错误："))


class MetadataPageTests(WebPageTestCase):
    """The metadata spreadsheet page, its table built by Tabulator, and its help."""

    # The help's wildcard examples, which a translation keeps as written.
    page_data = ("*coli*", "*subtilis")
    # Column names and values without letters: they are the user's data.
    TABLE = {
        "columns": ["Node ID", "1", "2"], "types": {"1": "number", "2": "text"},
        "rows": [{"id": 0, "Node ID": "3", "1": 4, "2": "5"}, {"id": 1, "Node ID": "6", "1": 7, "2": "8"}],
        "selected_indices": [], "visible_mask": [True, True],
    }
    BADGES = ("JSON.stringify(Array.from(document.querySelectorAll('.tabulator-header-filter'),"
              " filter => getComputedStyle(filter, '::before').content))")

    def open(self, table, prelude=""):
        """Open the page and show table; prelude is a script to run before the table is made."""
        self.load("/meta.html", "typeof handleServerEvent === 'function'")
        self.collect()
        self.js(f"{prelude}handleServerEvent({{type: 'init', data: {json.dumps(table)}}})")
        self.wait_for(f"document.querySelectorAll('.tabulator-header-filter').length === {len(table['columns'])}")
        self.collect()

    def _ensure_painted(self):
        if not self.js("Boolean(window.__painted)"):
            self.js("window.__painted = false; requestAnimationFrame(() => requestAnimationFrame(() => { window.__painted = true; })); 1")
            self.wait_for("window.__painted === true")

    def press(self, key, modifier=Qt.NoModifier):
        """A key pressed on the page, delivered as Qt delivers the user's."""
        self._ensure_painted()
        QTest.keyClick(self.view.focusProxy(), key, modifier)
        QTest.qWait(25)

    def click(self, x, y):
        """A click at x, y on the page, delivered as Qt delivers the user's."""
        self._ensure_painted()
        QTest.mouseClick(self.view.focusProxy(), Qt.LeftButton, Qt.NoModifier, QPoint(round(x), round(y)))
        QTest.qWait(25)

    def sent(self):
        """The actions the page has sent, once any request it made has arrived."""
        self.flush_actions()
        return self.actions

    # What has the keyboard's focus: its id or first class, and its column's field.
    FOCUSED = """(() => {
        const element = document.activeElement;
        const name = element.id || element.className.split(' ')[0] || element.tagName.toLowerCase();
        const column = element.closest('.tabulator-col');
        return column ? name + ' ' + column.getAttribute('tabulator-field') : name;
    })()"""

    def test_the_page_its_table_and_help(self):
        self.open(self.TABLE)
        badges = [badge for badge in json.loads(self.js(self.BADGES)) if badge != "none"]
        self.assertEqual(badges, [f'"{pseudo_translate(badge)}"' for badge in ("NUM", "TXT")])
        self.shown += badges
        self.run_and_collect("eventSource.onopen()", "eventSource.onerror()",
                             "toggleTheme()", "toggleTheme()",
                             "document.getElementById('help-btn').click()")
        self.assertTrue(self.js("document.getElementById('help-modal').open"))
        self.js("document.getElementById('help-modal').close()")
        # Why a number cell kept its value.
        self.js("table.getRows()[0].getCell('1').edit(); document.activeElement.value = '1e'")
        self.press(Qt.Key_Return)
        self.wait_for("document.getElementById('edit-message').textContent !== ''")
        self.collect()
        self.press(Qt.Key_Escape)
        self.js("document.querySelector('.metadata-delete-column').click()")
        self.js("handleServerEvent({type: 'metadata_error'})")
        self.js("handleServerEvent({type: 'metadata_error', message: '9'})")
        self.assertEqual(len(self.page.dialogs), 3)
        self.shown += self.page.dialogs
        # Where a column moved to, for a screen reader.
        self.js("table.getColumn('1').getElement().querySelector('.column-title-button').focus()")
        self.press(Qt.Key_Right, Qt.AltModifier)
        self.wait_for("document.getElementById('table-announcer').textContent !== ''")
        self.collect()
        # An action the Viewer refused, with its reason or without, and one that did not reach it.
        message = "document.getElementById('edit-message')"
        for answer in ("""Promise.resolve(new Response('{"error": "9"}', {status: 500}))""",
                       "Promise.resolve(new Response('', {status: 503}))", "Promise.reject(new TypeError())"):
            shown = self.js(f"{message}.textContent")
            self.js(f"window.fetch = () => {answer}; sendAction({{action: 'export_metadata'}})")
            self.wait_for(f"{message}.textContent !== {json.dumps(shown)}")
            self.collect()
        self.assert_translated()

    def test_a_press_on_a_buttons_icon_or_label_keeps_the_selection(self):
        # A press elsewhere on the page clears the selection; the header
        # buttons' icons and labels are elements of their own.
        self.open(self.TABLE)
        self.actions.clear()
        press = "document.querySelector({!r}).dispatchEvent(new MouseEvent('mousedown', {{bubbles: true}}))"
        for target in ("#export-btn .icon", "#export-btn span", "#help-btn .icon", "#undo-btn"):
            self.js(press.format(target))
        self.js(press.format(".workspace"))
        self.flush_actions()
        self.assertEqual(self.actions, [{"action": "clear_selection"}])

    def test_a_column_keeps_the_width_the_user_gave_it(self):
        """A window resize redraws the table, and the fitDataFill layout once fitted
        every column to its data again at each redraw, undoing a width the user
        dragged. A Viewer update rebuilds the columns: the dragged one keeps its
        width, and one the user left alone fits its new values."""
        self.addCleanup(self.view.resize, 1200, 800)
        self.open(self.TABLE)
        widths = "JSON.stringify(Object.fromEntries(table.getColumns().map(c => [c.getField() || '#', c.getWidth()])))"
        fitted = json.loads(self.js(widths))
        # Drag the right edge of column 1's header 120 px to the right.
        self.js("""(() => {
            const column = table.getColumn('1').getElement();
            const handle = column.nextElementSibling;
            if (!handle.classList.contains('tabulator-col-resize-handle')) throw new Error('no resize handle');
            const x = column.getBoundingClientRect().right - 2, y = column.getBoundingClientRect().top + 8;
            handle.dispatchEvent(new MouseEvent('mousedown', {bubbles: true, clientX: x, clientY: y}));
            document.body.dispatchEvent(new MouseEvent('mousemove', {bubbles: true, clientX: x + 120, clientY: y}));
            document.body.dispatchEvent(new MouseEvent('mouseup', {bubbles: true, clientX: x + 120, clientY: y}));
        })()""")
        dragged = json.loads(self.js(widths))
        self.assertEqual(dragged, {**fitted, "1": fitted["1"] + 120})

        self.js("window.redraws = 0; const redraw = table.redraw.bind(table);"
                "table.redraw = (...args) => { window.redraws++; return redraw(...args); }")
        self.view.resize(900, 800)
        self.wait_for("window.redraws > 0")
        self.assertEqual(json.loads(self.js(widths)), dragged)

        rows = [{**row, "2": "5" * 60} for row in self.TABLE["rows"]]
        self.js(f"handleServerEvent({{type: 'state_updated', metadata: {json.dumps(rows)},"
                f" columns: {json.dumps(self.TABLE['columns'])}, types: {json.dumps(self.TABLE['types'])},"
                " selected_indices: [], visible_mask: [true, true]})")
        self.wait_for(f"table.getRows()[0].getCell('2').getValue() === '{'5' * 60}'"
                      f" && table.getColumn('2').getWidth() > {fitted['2']}")
        updated = json.loads(self.js(widths))
        self.assertEqual(updated["1"], dragged["1"])
        self.assertEqual(updated["Node ID"], dragged["Node ID"])

    def test_a_header_filter_and_a_sort_survive_a_viewer_update(self):
        """A Viewer update rebuilds the columns, which empties the header's filter
        inputs and sort arrow while the table still filtered and sorted by them. A
        filter and a sort the user set stay for each column that remains, and a
        column new values lengthen still widens. A filter on a column that is
        gone ends."""
        types = {"1": "number", "2": "text", "3": "text"}
        self.open({**self.TABLE, "columns": ["Node ID", "1", "2", "3"], "types": types})
        state = """JSON.stringify({
            inputs: Array.from(document.querySelectorAll('.tabulator-header-filter input'), i => i.value),
            filters: table.getHeaderFilters().map(f => [f.field, f.value]),
            shown: table.getRows('active').map(r => r.getData().id),
            sorters: table.getSorters().map(s => [s.field, s.dir]),
            arrows: Array.from(document.querySelectorAll('.tabulator-col'), c => c.getAttribute('aria-sort')),
        })"""

        def update(columns, rows):
            self.js(f"handleServerEvent({{type: 'state_updated', metadata: {json.dumps(rows)},"
                    f" columns: {json.dumps(columns)}, types: {json.dumps(types)},"
                    " selected_indices: [], visible_mask: [true, true]})")
            self.wait_for("!isEditingFromVispy")
            return json.loads(self.js(state))

        rows = [{**row, "3": "x"} for row in self.TABLE["rows"]]
        self.js("table.setHeaderFilterValue('2', '8'); table.setSort('1', 'desc')")
        self.wait_for("table.getRows('active').length === 1")
        # Row numbers, Node ID, then 1, 2 and 3.
        kept = {"inputs": ["", "", "8", ""], "filters": [["2", "8"]], "shown": [1],
                "sorters": [["1", "desc"]], "arrows": ["none", "none", "descending", "none", "none"]}
        self.assertEqual(update(["Node ID", "1", "2", "3"], rows), kept)
        # The input still works after the update: typing in it changes the filter.
        self.js("""(() => { const input = table.getColumn('2').getElement().querySelector('input');
            input.value = '5'; input.dispatchEvent(new InputEvent('input', {data: '5', bubbles: true})); })()""")
        self.wait_for("table.getHeaderFilters()[0].value === '5'")
        self.assertEqual(self.js("table.getRows('active').map(r => r.getData().id).join()"), "0")
        self.js("table.setHeaderFilterValue('2', '8')")
        self.wait_for("table.getRows('active').length === 1")
        # A longer value in the filtered column still widens it.
        width = self.js("table.getColumn('2').getWidth()")
        longer = [rows[0], {**rows[1], "2": "8" * 60}]
        self.assertEqual(update(["Node ID", "1", "2", "3"], longer), kept)
        self.assertGreater(self.js("table.getColumn('2').getWidth()"), width)
        # A column removed: the sort on it ends, the filter on another stays.
        self.assertEqual(update(["Node ID", "2", "3"], rows), {
            "inputs": ["", "8", ""], "filters": [["2", "8"]], "shown": [1],
            "sorters": [], "arrows": ["none"] * 4})
        # The filtered column removed: its filter ends and every row shows.
        self.assertEqual(update(["Node ID", "3"], rows), {
            "inputs": ["", ""], "filters": [], "shown": [0, 1], "sorters": [], "arrows": ["none"] * 3})

    def test_text_being_typed_in_a_header_filter_survives_a_viewer_update(self):
        self.open(self.TABLE)
        self.js("""(() => {
            const input = table.getColumn('2').getElement().querySelector('input');
            input.focus();
            input.value = '88';  // Typed less than the filter's delay ago: not yet a filter.
            input.setSelectionRange(1, 1);
        })()""")
        self.assertEqual(self.js("table.getHeaderFilters().length"), 0)
        self.assertTrue(self.js("document.activeElement === table.getColumn('2').getElement().querySelector('input')"))
        self.js(f"handleServerEvent({{type: 'state_updated', metadata: {json.dumps(self.TABLE['rows'])},"
                f" columns: {json.dumps(self.TABLE['columns'])}, types: {json.dumps(self.TABLE['types'])},"
                " selected_indices: [], visible_mask: [true, true]})")
        self.wait_for("!isEditingFromVispy")
        self.assertEqual(json.loads(self.js("""JSON.stringify((() => {
            const input = table.getColumn('2').getElement().querySelector('input');
            return [input.value, document.activeElement === input, input.selectionStart, input.selectionEnd];
        })())""")), ["88", True, 1, 1])

    def test_a_header_filter_and_a_sort_survive_a_column_dropped_before_the_row_numbers(self):
        self.open(self.TABLE)
        self.js("table.setHeaderFilterValue('2', '8'); table.setSort('1', 'desc')")
        self.js("table.moveColumn('2', table.getColumns()[0], false)")
        self.wait_for("table.getColumns().map(c => c.getField() || '#').join() === '#,Node ID,2,1'")
        self.assertEqual(json.loads(self.js("""JSON.stringify({
            inputs: Array.from(document.querySelectorAll('.tabulator-header-filter input'), i => i.value),
            shown: table.getRows('active').length,
            arrows: Array.from(document.querySelectorAll('.tabulator-col'), c => c.getAttribute('aria-sort')),
        })""")), {"inputs": ["", "8", ""], "shown": 1, "arrows": ["none", "none", "none", "descending"]})

    def test_a_moved_column_keeps_its_place(self):
        """A Viewer update rebuilds the columns, once in the Viewer's order each
        time, putting back a column the user moved. A moved column keeps its
        place, and one an undo brings back returns to it. A column new to the
        page goes before the next column the Viewer lists that the page has, so
        one the Viewer adds last comes last."""
        types = {"1": "number", "2": "text", "3": "text", "4": "text", "5": "text"}
        self.open({**self.TABLE, "columns": ["Node ID", "1", "2", "3"], "types": types})
        order = "JSON.stringify(table.getColumns().map(c => c.getField() || '#'))"

        def update(*columns):
            self.js(f"handleServerEvent({{type: 'state_updated', metadata: {json.dumps(self.TABLE['rows'])},"
                    f" columns: {json.dumps(['Node ID', *columns])}, types: {json.dumps(types)},"
                    " selected_indices: [], visible_mask: [true, true]})")
            self.wait_for("!isEditingFromVispy")  # The handler has rebuilt the columns.
            return json.loads(self.js(order))

        self.js("table.moveColumn('3', '1', false)")
        self.assertEqual(json.loads(self.js(order)), ["#", "Node ID", "3", "1", "2"])
        self.assertEqual(update("1", "2", "3"), ["#", "Node ID", "3", "1", "2"])
        # Deleted, then brought back by an undo where the Viewer had it.
        self.assertEqual(update("1", "2"), ["#", "Node ID", "1", "2"])
        self.assertEqual(update("1", "2", "3"), ["#", "Node ID", "3", "1", "2"])
        # An import adds 4 last; 5 comes before 2, which the Viewer lists after it.
        self.assertEqual(update("1", "2", "3", "4"), ["#", "Node ID", "3", "1", "2", "4"])
        self.assertEqual(update("1", "5", "2", "3", "4"), ["#", "Node ID", "3", "1", "5", "2", "4"])
        # Dropped before the row numbers, a column goes behind Sequence Header, and stays there.
        self.js("table.moveColumn('4', table.getColumns()[0], false)")
        moved = ["#", "Node ID", "4", "3", "1", "5", "2"]
        self.assertEqual(json.loads(self.js(order)), moved)
        self.assertEqual(update("1", "5", "2", "3", "4"), moved)

    def test_a_second_init_refreshes_the_page(self):
        """The Viewer sends init each time the page connects to it, again after a
        lost connection. The page shows the new init's data in its one table, a
        column the user moved keeps its place, and a button or shortcut still
        sends its action once, not once for each init."""
        self.open(self.TABLE)
        self.js("table.moveColumn('2', '1', false)")
        again = {**self.TABLE, "columns": ["Node ID", "1", "2", "3"], "types": {**self.TABLE["types"], "3": "text"},
                 "rows": [{**row, "3": "9"} for row in self.TABLE["rows"]]}
        self.js(f"handleServerEvent({{type: 'init', data: {json.dumps(again)}}})")
        self.wait_for("!isEditingFromVispy && table.getColumn('3') !== false"
                      " && table.getRows()[0].getCell('3').getValue() === '9'")
        self.assertEqual(json.loads(self.js("JSON.stringify(table.getColumns().map(c => c.getField() || '#'))")),
                         ["#", "Node ID", "2", "1", "3"])
        self.assertEqual(self.js("Tabulator.registry.tables.length"), 1)

        self.actions.clear()
        self.js("document.getElementById('import-btn').click()")
        self.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'z', ctrlKey: true, bubbles: true}))")
        self.flush_actions()
        self.assertCountEqual(self.actions, [{"action": "import_metadata"}, {"action": "metadata_undo"}])

    def test_the_theme_is_the_agent_pages(self):
        """The page keeps its theme as ssn_theme, as the Agent page does: it opens
        in the theme chosen last on either page, and while both are open a choice
        made on one shows on the other at once."""
        state = """JSON.stringify({
            theme: document.documentElement.dataset.theme,
            icon: document.querySelector('#theme-toggle-btn use').getAttribute('href'),
            page: getComputedStyle(document.body).backgroundColor,
            table: getComputedStyle(document.getElementById('spreadsheet-table')).backgroundColor,
        })"""
        # Purple's colours, the default theme colour's: its accents on the greys every colour shares.
        light = {"theme": "light", "icon": "#i-moon", "page": "rgb(250, 250, 250)", "table": "rgb(255, 255, 255)"}
        dark = {"theme": "dark", "icon": "#i-sun", "page": "rgb(9, 9, 11)", "table": "rgb(24, 24, 27)"}
        self.open(self.TABLE)
        self.addCleanup(self.js, "localStorage.removeItem('ssn_theme')")
        self.js("localStorage.setItem('ssn_theme', 'dark')")
        self.open(self.TABLE)
        self.assertEqual(json.loads(self.js(state)), dark)
        self.js("document.getElementById('theme-toggle-btn').click()")
        self.assertEqual(json.loads(self.js(state)), light)
        self.assertEqual(self.js("localStorage.getItem('ssn_theme')"), "light")

        # Cross-tab storage sync on the Metadata page (as sent when the Agent page toggles ssn_theme).
        self.js("window.dispatchEvent(new StorageEvent('storage', {key: 'ssn_theme', newValue: 'dark', storageArea: localStorage}))")
        self.assertEqual(json.loads(self.js(state)), dark)
        self.js("window.dispatchEvent(new StorageEvent('storage', {key: 'ssn_theme', newValue: 'light', storageArea: localStorage}))")
        self.assertEqual(json.loads(self.js(state)), light)

        # Open the Agent page on the same origin in the shared view: it inherits ssn_theme,
        # toggles ssn_theme in localStorage, and reacts to cross-tab storage events.
        PageHandler.body = (200, json.dumps(CARDS).encode())
        self.load(
            "/agent.html",
            "document.getElementById('theme-toggle-btn') !== null && Boolean(document.documentElement.dataset.theme)",
        )
        self.assertEqual(self.js("document.documentElement.dataset.theme"), "light")
        self.js("document.getElementById('theme-toggle-btn').click()")
        self.assertEqual(self.js("document.documentElement.dataset.theme"), "dark")
        self.assertEqual(self.js("localStorage.getItem('ssn_theme')"), "dark")
        self.js("window.dispatchEvent(new StorageEvent('storage', {key: 'ssn_theme', newValue: 'light', storageArea: localStorage}))")
        self.assertEqual(self.js("document.documentElement.dataset.theme"), "light")
        self.assertEqual(self.js("document.querySelector('#theme-toggle-btn use').getAttribute('href')"), "#i-moon")

    def test_an_empty_table(self):
        self.open({"columns": ["Node ID"], "types": {}, "rows": [], "selected_indices": [], "visible_mask": []})
        self.wait_for("document.querySelector('.tabulator-placeholder') !== null")
        self.collect()
        self.assertIn(pseudo_translate("No network data loaded"), self.shown)
        self.assert_translated()

    def test_the_help_is_a_modal_dialog(self):
        """The help was a box drawn over the page: the focus stayed on Help, Tab went
        on through the page behind, Esc did nothing, and closing it left the focus
        nowhere. It is a modal dialog: the page behind takes no focus, Esc, its
        buttons and a click outside it close it, and the focus goes back to Help.
        Where the browser does not close a dialog on a click outside, the page does;
        a click in the help's own padding is in it."""
        dialog = "document.getElementById('help-modal')"
        state = f"JSON.stringify([{dialog}.open, {dialog}.matches(':modal'), document.activeElement.id])"
        closed = [False, False, "help-btn"]
        fallback = ("delete HTMLDialogElement.prototype.closedBy;"
                    " document.getElementById('help-modal').removeAttribute('closedby');")
        for prelude in ("", fallback):
            with self.subTest(fallback=bool(prelude)):
                self.open(self.TABLE, prelude)
                self.actions.clear()
                self.assertEqual(self.js(f"{dialog}.tagName"), "DIALOG")
                self.assertFalse(self.js(f"{dialog}.hasAttribute('role') || {dialog}.hasAttribute('aria-modal')"))
                self.js("document.getElementById('help-btn').focus()")
                self.press(Qt.Key_Return)
                self.assertEqual(json.loads(self.js(state)), [True, True, "close-modal-btn"])
                self.js("document.getElementById('import-btn').focus()")
                self.assertEqual(self.js("document.activeElement.id"), "close-modal-btn")
                self.press(Qt.Key_Escape)
                self.assertEqual(json.loads(self.js(state)), closed)
                self.press(Qt.Key_Return)
                self.js("document.getElementById('close-modal-btn-ok').click()")
                self.assertEqual(json.loads(self.js(state)), closed)

                self.press(Qt.Key_Return)
                box = json.loads(self.js(f"JSON.stringify({dialog}.getBoundingClientRect())"))
                self.click(box["left"] + 4, box["top"] + 100)
                self.assertTrue(self.js(f"{dialog}.open"))
                self.click(box["left"] - 10, box["top"] + 100)
                self.assertEqual(json.loads(self.js(state)), closed)
                # A press on the help's backdrop does not clear the Viewer's selection.
                self.assertEqual(self.sent(), [])

    def test_tab_stops_once_at_the_table_where_the_arrow_keys_and_enter_work(self):
        """Tabulator made the header and each editable cell a stop for Tab, without a
        focus ring, and took Tab in the table to move its selected cell, so the
        focus never left it; Enter edited the selected cell, not the focused one.
        The table's body is the one stop, the table ringed while it has the focus,
        and Tab leaves the table. The arrow keys move the selected cell, Enter
        edits it, and in the edit the arrow keys move the caret. Each column's
        name, a button, and its delete button come before its filter, each
        ringed while it has the focus."""
        self.open(self.TABLE)
        ring = "getComputedStyle(document.getElementById('spreadsheet-table')).outlineStyle"
        # The range selection gives the table the focus as the page opens, which
        # the browser counts as visible; no key has moved it, so no ring shows.
        self.assertEqual([self.js(self.FOCUSED), self.js(ring)], ["tabulator-tableholder", "none"])
        self.js("document.getElementById('help-btn').focus()")
        # A name's ring goes round its header's title row, which shows the whole of it.
        own_ring = """(() => {
            const element = document.activeElement;
            const ringed = element.closest('.tabulator-col-title-holder:has(.column-title-button:focus-visible)')
                || element;
            return getComputedStyle(ringed).outlineStyle + ' ' + getComputedStyle(ringed).outlineColor;
        })()"""
        accent = self.js("getComputedStyle(document.documentElement).getPropertyValue('--accent').trim()")
        accent = "rgb({}, {}, {})".format(*(int(accent[i:i + 2], 16) for i in (1, 3, 5)))
        stops, rings = [], []
        for _ in range(9):
            self.press(Qt.Key_Tab)
            stops.append([self.js(self.FOCUSED), self.js(ring)])
            rings.append(self.js(own_ring))
        self.assertEqual(stops, [
            ["column-title-button Node ID", "none"], ["input Node ID", "none"],
            ["column-title-button 1", "none"], ["metadata-delete-column 1", "none"], ["input 1", "none"],
            ["column-title-button 2", "none"], ["metadata-delete-column 2", "none"], ["input 2", "none"],
            ["tabulator-tableholder", "solid"],
        ])
        # The names and delete buttons in the theme colour; a filter's ring is
        # its border and shadow, its outline clear but for a contrast theme.
        self.assertEqual([rings[index] for index in (0, 2, 3)], [f"solid {accent}"] * 3)
        self.assertEqual(rings[1], "solid rgba(0, 0, 0, 0)")
        self.press(Qt.Key_Tab)
        self.assertFalse(self.js("document.getElementById('spreadsheet-table').contains(document.activeElement)"))
        cells = "Array.from(document.querySelectorAll('.tabulator-cell'), cell => cell.tabIndex)"
        self.assertEqual(self.js(f"{cells}.filter(index => index >= 0).length"), 0)
        self.assertEqual(self.js(f"{cells}.length"), 8)
        self.js("document.querySelector('.tabulator-cell[tabulator-field=\"2\"]').focus()")
        self.assertEqual(self.js("getComputedStyle(document.activeElement).outlineStyle"), "solid")

        self.press(Qt.Key_Backtab, Qt.ShiftModifier)
        self.assertEqual(self.js(self.FOCUSED), "tabulator-tableholder")
        # From the row numbers of the first row to column 1 of the second.
        for key in (Qt.Key_Right, Qt.Key_Right, Qt.Key_Down):
            self.press(key)
        self.press(Qt.Key_Return)
        editor = "document.querySelector('.tabulator-cell.tabulator-editing input')"
        self.assertEqual(json.loads(self.js(f"""JSON.stringify([
            {editor}.closest('.tabulator-cell').getAttribute('tabulator-field'),
            {editor}.value, document.activeElement === {editor}])""")), ["1", "7", True])
        self.js(f"{editor}.value = '75'; {editor}.setSelectionRange(1, 1)")
        self.press(Qt.Key_Left)
        self.assertEqual(self.js("document.activeElement.selectionStart"), 0)
        self.press(Qt.Key_Escape)
        self.assertEqual([self.js(self.FOCUSED), self.js(ring)], ["tabulator-tableholder", "solid"])
        self.assertEqual(self.sent(), [])
        # A click in the table, as a mouse user's, takes the ring away.
        cell = json.loads(self.js("JSON.stringify(document.querySelector("
                                  "'.tabulator-cell[tabulator-field=\"2\"]').getBoundingClientRect())"))
        self.click(cell["x"] + cell["width"] / 2, cell["y"] + cell["height"] / 2)
        self.assertEqual([self.js(self.FOCUSED), self.js(ring)], ["tabulator-tableholder", "none"])

        # The cells a Viewer update draws are no stops either.
        self.js(f"handleServerEvent({{type: 'state_updated', metadata: {json.dumps(self.TABLE['rows'])},"
                f" columns: {json.dumps(self.TABLE['columns'])}, types: {json.dumps(self.TABLE['types'])},"
                " selected_indices: [], visible_mask: [true, true]})")
        self.wait_for("!isEditingFromVispy")
        self.assertEqual(self.js(f"{cells}.filter(index => index >= 0).length"), 0)

    def test_a_number_cell_keeps_its_value_when_what_is_typed_is_no_number(self):
        """A number input reads text it cannot parse, such as "1e" (or "abc" in
        Firefox), as empty, which emptied the cell and sent the Viewer an empty
        value. Text that is no number keeps the edit open and the cell's value,
        says why, and sends nothing, until Esc ends it. A number, inf, and nothing,
        which empties the cell, still go to the Viewer."""
        self.open(self.TABLE)
        cell = "table.getRows()[0].getCell('1')"
        message = "document.getElementById('edit-message')"

        def commit(text):
            self.js(f"{cell}.edit(); document.activeElement.value = {json.dumps(text)}")
            self.press(Qt.Key_Return)

        for text in ("1e", "abc", "0x10", "1,5", "--1"):
            with self.subTest(text=text):
                commit(text)
                self.wait_for(f"{message}.textContent !== ''")
                self.assertEqual(json.loads(self.js(f"""JSON.stringify([{cell}.getValue(),
                    document.activeElement.value, document.activeElement.getAttribute('aria-invalid'),
                    document.activeElement.getAttribute('aria-describedby')])""")), [4, text, "true", "edit-message"])
                self.press(Qt.Key_Escape)
                self.assertEqual(json.loads(self.js(f"JSON.stringify([{cell}.getValue(), {message}.textContent,"
                                                    " document.querySelector('.tabulator-editing') === null])")),
                                 [4, "", True])
        self.assertEqual(self.sent(), [])

        for text, value in (("2.5e1", 25), (" -3 ", -3), ("4.", 4), ("inf", "inf"), ("", "")):
            with self.subTest(text=text):
                commit(text)
                self.assertEqual(self.js(f"{cell}.getValue()"), value)
        edit = {"action": "edit_cell", "row": 0, "column": "1"}
        self.assertEqual(self.sent(), [{**edit, "value": value} for value in (25, -3, 4, "inf", "")])

    def test_ctrl_z_in_a_field_undoes_its_typing_not_the_viewers_last_command(self):
        """Ctrl+Z and Ctrl+Y anywhere on the page undid and redid the Viewer's last
        command, in a column's filter or a cell being edited too, where they undo
        the typing. Behind the help they do nothing; elsewhere they are the
        Viewer's."""
        self.open(self.TABLE)
        self.actions.clear()
        self.js("table.getColumn('2').getElement().querySelector('.tabulator-header-filter input').focus()")
        self.press(Qt.Key_8)
        self.press(Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(self.js("document.activeElement.value"), "")
        self.press(Qt.Key_Y, Qt.ControlModifier)
        self.assertEqual(self.js("document.activeElement.value"), "8")
        self.js("table.getRows()[0].getCell('2').edit()")
        self.press(Qt.Key_9)
        self.press(Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(self.js("document.activeElement.value"), "5")
        self.press(Qt.Key_Escape)
        self.js("document.getElementById('help-btn').click()")
        self.press(Qt.Key_Z, Qt.ControlModifier)
        self.press(Qt.Key_Escape)
        self.assertEqual(self.sent(), [])
        self.js("document.querySelector('.tabulator-tableholder').focus()")
        self.press(Qt.Key_Z, Qt.ControlModifier)
        self.press(Qt.Key_Y, Qt.ControlModifier)
        self.assertEqual(self.sent(), [{"action": "metadata_undo"}, {"action": "metadata_redo"}])
        self.actions.clear()
        self.press(Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)     # Ctrl+Shift+Z (Cmd+Shift+Z) redoes
        self.press(Qt.Key_Z, Qt.MetaModifier | Qt.ShiftModifier)
        self.assertEqual(self.sent(), [{"action": "metadata_redo"}, {"action": "metadata_redo"}])

    def test_a_mac_reads_the_pages_shortcut_texts_with_cmd(self):
        """platformKeyText and applyPlatformKeys, forced to the Mac branch (the page itself checks navigator.platform)."""
        self.open(self.TABLE)
        self.assertEqual(self.js("platformKeyText('Ctrl+Z, Ctrl+Y, Ctrl+C, Control, Ctrlx', false)"),
                         "Ctrl+Z, Ctrl+Y, Ctrl+C, Control, Ctrlx")
        self.assertEqual(self.js("platformKeyText('Ctrl+Z, Ctrl+Y, Ctrl+C, Control, Ctrlx', true)"),
                         "Cmd+Z, Cmd+Shift+Z, Cmd+C, Control, Ctrlx")
        self.assertEqual(self.js("platformKeyText('按 Ctrl+C 复制', true)"), "按 Cmd+C 复制")
        # t() reads the browser's own platform, so it says Ctrl on a Windows or Linux browser and Cmd on a real
        # Mac: the script is run again with navigator.platform of each kind, whatever this host is. Only the
        # text is rewritten, never the values filled in.
        # The page's CSP allows no eval or inline script, so each platform gets its own blank frame: its
        # navigator.platform is set, then /page_text.js, the page's own script, is loaded into it.
        self.js("""(() => {
            window.keySaid = [];
            const platforms = ['Win32', 'Linux x86_64', 'MacIntel'];
            const next = () => {
                if (!platforms.length) return;
                const platform = platforms.shift();
                const frame = document.createElement('iframe');
                document.body.appendChild(frame);
                const inner = frame.contentWindow;
                Object.defineProperty(inner.navigator, 'platform', {value: platform});
                const script = inner.document.createElement('script');
                script.src = location.origin + '/page_text.js';
                script.onload = () => {
                    window.keySaid.push(inner.t('Redo (Ctrl+Y): {name}', {name: 'Ctrl'}));
                    frame.remove();
                    next();
                };
                script.onerror = () => window.keySaid.push('script not loaded');
                inner.document.head.appendChild(script);
            };
            next();
            return true;
        })()""")
        self.wait_for("window.keySaid.length === 3")
        said = json.loads(self.js("JSON.stringify(window.keySaid)"))
        self.assertEqual(said, ["Redo (Ctrl+Y): Ctrl", "Redo (Ctrl+Y): Ctrl", "Redo (Cmd+Shift+Z): Ctrl"])
        self.js("""(() => {
            const box = document.createElement('div');
            box.id = 'key-box';
            box.innerHTML = '<button id="k-redo" title="Redo (Ctrl+Y)" aria-label="Ctrl+Z">x</button>'
                + '<p id="k-help" data-i18n><strong>Undo and Redo:</strong> Ctrl+Z and Ctrl+Y, then Ctrl+C</p>'
                + '<p id="k-plain">Ctrl+Z in a plain paragraph</p>'
                + '<table><tbody><tr><td id="k-cell" data-i18n title="Ctrl">Ctrl</td></tr></tbody></table>'
                + '<script id="k-json" type="application/json">{"sample": "Ctrl"}</script>'
                + '<textarea id="k-area" data-i18n title="Ctrl">Ctrl+Y</textarea>'
                + '<pre id="k-pre" data-i18n>Ctrl+Y</pre>'
                + '<p id="k-mixed" data-i18n>Press Ctrl <code>Ctrl</code> <span translate="no">Ctrl</span></p>';
            document.body.appendChild(box);
            return true;
        })()""")
        box = "document.getElementById('key-box')"

        def text(ident):
            return self.js(f"document.getElementById('{ident}').textContent")

        self.js(f"applyPlatformKeys({box}, false)")
        self.assertEqual(self.js("document.getElementById('k-redo').title"), "Redo (Ctrl+Y)")
        self.js(f"applyPlatformKeys({box}, true)")
        self.assertEqual(self.js("document.getElementById('k-redo').title"), "Redo (Cmd+Shift+Z)")
        self.assertEqual(self.js("document.getElementById('k-redo').getAttribute('aria-label')"), "Cmd+Z")
        self.assertEqual(text("k-help"), "Undo and Redo: Cmd+Z and Cmd+Shift+Z, then Cmd+C")
        self.assertEqual(text("k-mixed"), "Press Cmd Ctrl Ctrl")
        for ident, expected in (("k-plain", "Ctrl+Z in a plain paragraph"), ("k-cell", "Ctrl"),
                                ("k-json", '{"sample": "Ctrl"}'), ("k-area", "Ctrl+Y"), ("k-pre", "Ctrl+Y")):
            self.assertEqual(text(ident), expected, ident)
        self.assertEqual(self.js("document.getElementById('k-cell').title"), "Ctrl")
        self.assertEqual(self.js("document.getElementById('k-area').title"), "Ctrl")

    def test_a_header_filter_fills_its_column_as_tabulators_own_did(self):
        """The page's filter input is styled as Tabulator's input editor styles one,
        so it fills its column's filter, beside the type badge, without widening it."""
        self.open(self.TABLE)
        self.assertEqual(json.loads(self.js("""JSON.stringify(Array.from(
            document.querySelectorAll('.tabulator-header-filter'), filter => {
                const input = filter.querySelector('input'), style = getComputedStyle(filter);
                const box = filter.getBoundingClientRect(), field = input.getBoundingClientRect();
                const left = box.left + parseFloat(style.borderLeftWidth) + parseFloat(style.paddingLeft);
                const right = box.right - parseFloat(style.borderRightWidth) - parseFloat(style.paddingRight);
                return [input.getAttribute('style'), Math.round(right - field.right),
                        filter.closest('.metadata-typed-column') ? 0 : Math.round(field.left - left)];
            }))""")), [["padding: 4px; width: 100%; box-sizing: border-box;", 0, 0]] * 3)

    def test_a_header_filter_waits_for_the_input_method_to_finish_a_word(self):
        """Tabulator filtered the table on each key's release, those of a word an
        input method is composing too: a pause in pinyin filtered the table on its
        Latin letters. The table is filtered on the word chosen."""
        self.open(self.TABLE)
        self.js("table.getColumn('2').getElement().querySelector('.tabulator-header-filter input').focus()")
        QApplication.sendEvent(self.view.focusProxy(), QInputMethodEvent("zh", []))
        # The release of the composition's last key, as the browser delivers it.
        self.js("document.activeElement.dispatchEvent(new KeyboardEvent('keyup', {key: 'h', bubbles: true}))")
        QTest.qWait(600)  # Twice the filter's delay.
        self.assertEqual(json.loads(self.js("""JSON.stringify([document.activeElement.value,
            table.getHeaderFilters().length, table.getRows('active').length])""")), ["zh", 0, 2])
        chosen = QInputMethodEvent("", [])
        chosen.setCommitString("8")
        QApplication.sendEvent(self.view.focusProxy(), chosen)
        self.wait_for("table.getHeaderFilters().length === 1")
        self.assertEqual(json.loads(self.js("""JSON.stringify([document.activeElement.value,
            table.getHeaderFilters()[0].value, table.getRows('active').map(row => row.getData().id)])""")),
                         ["8", "8", [1]])

    def test_a_columns_name_sorts_and_moves_it_from_the_keyboard(self):
        """A column sorted on a click on its name, which no key reached, and moved
        only by a drag. Its name is a button: Enter and Space sort through the
        click's three states, and on a metadata column's name Alt+Left and
        Alt+Right move the column a place, past metadata columns only, the focus
        staying on its name and a screen reader told where it went. Alt with an
        arrow is not the browser's Back or Forward there, nor a move of the
        table's selected cell."""
        self.open(self.TABLE)
        self.actions.clear()
        self.js("window.samePage = true")
        state = f"""JSON.stringify({{
            order: table.getColumns().map(c => c.getField() || '#'),
            sorters: table.getSorters().map(s => [s.field, s.dir]),
            sort: table.getColumn('1').getElement().getAttribute('aria-sort'),
            focused: {self.FOCUSED},
            heard: document.getElementById('table-announcer').textContent.match(/\\d+/g),
            samePage: window.samePage === true,
            ranges: table.getRanges().map(range =>
                [range.getTopEdge(), range.getBottomEdge(), range.getLeftEdge(), range.getRightEdge()]),
        }})"""
        self.js("table.getColumn('1').getElement().querySelector('.column-title-button').focus()")
        before = json.loads(self.js(state))
        ranges = before.pop("ranges")
        self.assertEqual(before, {"order": ["#", "Node ID", "1", "2"], "sorters": [], "sort": "none",
                                  "focused": "column-title-button 1", "heard": None, "samePage": True})

        def after(key, modifier=Qt.NoModifier, **changes):
            self.press(key, modifier)
            now = json.loads(self.js(state))
            self.assertEqual(now.pop("ranges"), ranges)
            self.assertEqual(now, {**before, **changes})
            before.update(changes)

        after(Qt.Key_Return, sorters=[["1", "asc"]], sort="ascending")
        after(Qt.Key_Space, sorters=[["1", "desc"]], sort="descending")
        after(Qt.Key_Return, sorters=[], sort="none")
        # The click's states, which the help names: a third returns the Viewer's order.
        self.assertEqual(self.js("""(() => {
            const name = document.activeElement, directions = [];
            for (let i = 0; i < 3; i++) {
                name.click();
                directions.push(table.getSorters().map(sorter => sorter.dir).join() || 'none');
            }
            return directions.join();
        })()"""), "asc,desc,none")
        # Moved right to the last place, column 4 of 4; no further.
        after(Qt.Key_Right, Qt.AltModifier, order=["#", "Node ID", "2", "1"], heard=["1", "4", "4"])
        after(Qt.Key_Right, Qt.AltModifier)
        after(Qt.Key_Left, Qt.AltModifier, order=["#", "Node ID", "1", "2"], heard=["1", "3", "4"])
        # Sequence Header stays first, and its name moves nothing.
        after(Qt.Key_Left, Qt.AltModifier)
        self.js("table.getColumn('Node ID').getElement().querySelector('.column-title-button').focus()")
        before["focused"] = "column-title-button Node ID"
        after(Qt.Key_Left, Qt.AltModifier)
        after(Qt.Key_Right, Qt.AltModifier)
        self.assertFalse(self.js("""document.activeElement.dispatchEvent(new KeyboardEvent('keydown',
            {key: 'ArrowLeft', altKey: true, bubbles: true, cancelable: true}))"""))
        self.assertEqual(self.sent(), [])

    def test_each_header_filter_is_named_for_its_column(self):
        """The filters had no name. Each is named for its column, keeps the
        empty box it always had (Tabulator's "filter column..." is not set), and
        no spelling check marks what is typed."""
        self.open(self.TABLE)
        filters = json.loads(self.js("""JSON.stringify(table.getColumns().slice(1).map(column => {
            const input = column.getElement().querySelector('.tabulator-header-filter input');
            return [column.getElement().querySelector('.column-title-button').textContent,
                    input.getAttribute('aria-label'), input.placeholder, input.spellcheck];
        }))"""))
        names = [name for name, _, _, _ in filters]
        labels = [label for _, label, _, _ in filters]
        self.assertEqual(names[1:], ["1", "2"])
        # One wording, each with its column's name.
        self.assertEqual([label.replace(name, "{}") for name, label in zip(names, labels)], [labels[2].replace("2", "{}")] * 3)
        self.assertEqual(len(set(labels)), 3)
        self.assertEqual({placeholder for _, _, placeholder, _ in filters}, {""})
        self.assertEqual([spellcheck for _, _, _, spellcheck in filters], [False] * 3)

    def test_a_header_button_with_the_focus_keeps_it_through_a_viewer_update(self):
        """A Viewer update builds the header again; a column's name or delete
        button with the focus keeps it, as a filter being typed in does."""
        self.open(self.TABLE)
        for control in ("column-title-button", "metadata-delete-column"):
            with self.subTest(control=control):
                self.js(f"table.getColumn('2').getElement().querySelector('.{control}').focus()")
                self.js(f"handleServerEvent({{type: 'state_updated', metadata: {json.dumps(self.TABLE['rows'])},"
                        f" columns: {json.dumps(self.TABLE['columns'])}, types: {json.dumps(self.TABLE['types'])},"
                        " selected_indices: [], visible_mask: [true, true]})")
                self.wait_for("!isEditingFromVispy")
                self.assertEqual(self.js(self.FOCUSED), f"{control} 2")

    def test_a_header_button_off_to_the_side_brings_its_cells_with_it(self):
        """A button in the header that took the focus scrolled the header to show it
        and left the rows where they were, each column's name over another's cells.
        The rows follow."""
        self.addCleanup(self.view.resize, 1200, 800)
        self.view.resize(420, 600)
        columns = ["Node ID", *map(str, range(1, 7))]
        self.open({**self.TABLE, "columns": columns, "types": {name: "number" for name in columns[1:]},
                   "rows": [{**row, **{name: 1000 * int(name) for name in columns[1:]}} for row in self.TABLE["rows"]]})
        scrolled = ("JSON.stringify([document.querySelector('.tabulator-header-contents').scrollLeft,"
                    " document.querySelector('.tabulator-tableholder').scrollLeft])")
        self.assertEqual(json.loads(self.js(scrolled)), [0, 0])
        self.js("table.getColumn('6').getElement().querySelector('.column-title-button').focus()")
        self.wait_for(f"(([header, rows]) => header > 0 && rows === header)({scrolled.removeprefix('JSON.stringify(')[:-1]})")

    def test_horizontal_body_scroll_does_not_oscillate_against_header_scroll_events(self):
        """A delayed scroll event on .tabulator-header-contents must never snap
        .tabulator-tableholder back to an earlier scrollLeft while the user is
        dragging the horizontal scrollbar across many columns."""
        self.addCleanup(self.view.resize, 1200, 800)
        self.view.resize(420, 400)
        columns = ["Node ID", *map(str, range(1, 20))]
        self.open({**self.TABLE, "columns": columns, "types": {name: "number" for name in columns[1:]},
                   "rows": [{**row, **{name: 1000 * int(name) for name in columns[1:]}} for row in self.TABLE["rows"]]})
        self.js("""(() => {
            const holder = document.querySelector('.tabulator-tableholder');
            window._scrollSnapDone = false;
            window._minAfterAdvance = Infinity;
            let advanced = false;
            holder.addEventListener('scroll', () => {
                if (!advanced && holder.scrollLeft === 100) {
                    advanced = true;
                    // Tabulator just synced contents.scrollLeft = 100 and queued a header scroll event.
                    // Advance the body further before that header scroll event runs (as during a live drag).
                    holder.scrollLeft = 250;
                } else if (advanced) {
                    window._minAfterAdvance = Math.min(window._minAfterAdvance, holder.scrollLeft);
                }
            });
            holder.scrollLeft = 100;
            setTimeout(() => { window._scrollSnapDone = true; }, 120);
        })()""")
        self.wait_for("window._scrollSnapDone")
        final = json.loads(self.js(
            "JSON.stringify([document.querySelector('.tabulator-header-contents').scrollLeft,"
            " document.querySelector('.tabulator-tableholder').scrollLeft, window._minAfterAdvance])"
        ))
        self.assertEqual(final[:2], [250, 250])
        self.assertGreaterEqual(final[2], 250)

    def test_the_table_the_help_and_the_buttons_have_names_levels_and_shortcuts(self):
        """The grid is named, the help's headings go h1, h2, h3 without a skip, its
        Close button has a name of its own, Undo and Redo list the keys the page
        takes, and the help's slide-in runs only for those who have not asked for
        less motion."""
        self.open(self.TABLE)
        found = json.loads(self.js("""JSON.stringify({
            grid: document.getElementById('spreadsheet-table').getAttribute('aria-label'),
            levels: Array.from(document.querySelectorAll('h1, h2, h3, h4'), h => h.tagName),
            close: [document.getElementById('close-modal-btn').getAttribute('aria-label'),
                    document.getElementById('close-modal-btn').title],
            undo: document.getElementById('undo-btn').getAttribute('aria-keyshortcuts'),
            redo: document.getElementById('redo-btn').getAttribute('aria-keyshortcuts'),
            viewport: !!document.querySelector('meta[name=viewport][content*="width=device-width"]'),
            animated: getComputedStyle(document.getElementById('help-modal')).animationName,
            reduced: matchMedia('(prefers-reduced-motion: reduce)').matches,
        })"""))
        self.assertTrue(found["grid"])
        self.assertEqual(found["levels"], ["H1", "H2", *(["H3"] * 4), "H2", *(["H3"] * 2), "H2"])
        self.assertTrue(found["close"][0])
        self.assertEqual(found["close"][0], found["close"][1])
        self.assertEqual(found["undo"], "Control+Z Meta+Z")
        self.assertEqual(found["redo"], "Control+Y Meta+Y Control+Shift+Z Meta+Shift+Z")
        self.assertTrue(found["viewport"])
        # Without a reduced-motion request the animation is there; the rule
        # sits inside the media query, not on the dialog itself.
        # (The desktop may ask for reduced motion, and then the page rightly shows none.)
        self.assertEqual(found["animated"], "none" if found["reduced"] else "modalFadeIn")
        source = (Path(__file__).resolve().parents[1] / "src" / "web_ui" / "meta" / "meta.html").read_text(encoding="utf-8")
        self.assertRegex(source, r"@media \(prefers-reduced-motion: no-preference\) \{\s*\.modal-content \{ animation")

    def test_the_header_wraps_rather_than_cut_off_help_and_the_status(self):
        """The header was one row 56 px high in a page that does not scroll: at 200%
        zoom, or in a window about 900 px wide, it cut off Help and the connection's
        status. Its buttons wrap onto more rows, and the table takes the height left
        below them."""
        self.addCleanup(self.view.setZoomFactor, 1.0)
        self.open(self.TABLE)
        geometry = """JSON.stringify((() => {
            const header = document.querySelector('header').getBoundingClientRect();
            const main = document.querySelector('main').getBoundingClientRect();
            const shown = id => {
                const box = document.getElementById(id).getBoundingClientRect();
                return box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= header.bottom;
            };
            return {help: shown('help-btn'), status: shown('connection-status'),
                    main: [Math.round(main.top) === Math.round(header.bottom), Math.round(main.bottom) === innerHeight],
                    header: header.height, button: document.getElementById('import-btn').offsetHeight};
        })())"""
        shown = {"help": True, "status": True, "main": [True, True]}
        normal = json.loads(self.js(geometry))
        self.assertEqual({key: normal[key] for key in shown}, shown)
        self.assertGreaterEqual(normal["header"], 56)
        self.assertEqual(normal["button"], 30)
        self.view.setZoomFactor(2.0)
        self.wait_for("innerWidth < 700")
        zoomed = json.loads(self.js(geometry))
        self.assertEqual({key: zoomed[key] for key in shown}, shown)
        self.assertGreater(zoomed["header"], normal["header"])

    def test_the_connection_status_is_read_out_once_for_each_change(self):
        """The badge's text changed without a screen reader hearing it. It is a
        status region, and a state set again, as each failed retry sets
        reconnecting, leaves its text alone, so it is not read out again."""
        self.open(self.TABLE)
        badge = "document.getElementById('connection-status')"
        self.assertEqual(self.js(f"{badge}.getAttribute('role')"), "status")
        self.js(f"""window.changes = 0; new MutationObserver(records => {{ window.changes += records.length; }})
            .observe({badge}, {{childList: true, characterData: true, subtree: true}})""")
        for call in ("onerror", "onerror", "onopen", "onopen", "onerror"):
            self.js(f"eventSource.{call}()")
        self.assertEqual(self.js("window.changes"), 3)
        self.assertEqual(self.js(f"{badge}.dataset.state"), "reconnecting")

    def test_an_action_the_viewer_did_not_get_says_so(self):
        """An edit made while the Viewer refused it, or could not be reached, looked
        saved: the page only logged the failed request. The page says the Viewer did
        not get it, where it says why an edit was kept, as an alert, until an action
        reaches the Viewer."""
        # This test shuts down its server mid-test, so give it an isolated one.
        self.server = start_server(
            self,
            PageHandler,
            SimpleNamespace(communicator=SimpleNamespace(handle_action=self.actions.append)),
        )
        self.open(self.TABLE)
        message = "document.getElementById('edit-message')"
        refusal = "The Viewer refused it."
        communicator = self.server.viewer.communicator
        handle = communicator.handle_action

        def refuse(data):
            raise RuntimeError(refusal)

        def edit(text):
            self.js(f"table.getRows()[0].getCell('2').edit(); document.activeElement.value = {json.dumps(text)}")
            self.press(Qt.Key_Return)

        communicator.handle_action = refuse
        edit("9")
        self.wait_for(f"{message}.textContent !== ''")
        self.assertIn(refusal, self.js(f"{message}.textContent"))
        self.assertEqual(self.js(f"{message}.getAttribute('role')"), "alert")
        self.assertEqual(self.js("table.getRows()[0].getCell('2').getValue()"), "9")

        communicator.handle_action = handle
        self.js("document.getElementById('export-btn').click()")
        self.wait_for(f"{message}.textContent === ''")
        self.assertEqual(self.sent(), [{"action": "export_metadata"}])

        # The Viewer closed: nothing answers at its address.
        self.server.shutdown()
        self.server.server_close()
        edit("7")
        self.wait_for(f"{message}.textContent !== ''")
        unreachable = self.js(f"{message}.textContent")
        self.assertNotIn(refusal, unreachable)
        # The next edit takes it away, to say why that edit is kept if it is.
        self.js("table.getRows()[0].getCell('1').edit()")
        self.assertEqual(self.js(f"{message}.textContent"), "")
        self.press(Qt.Key_Escape)

    def test_the_page_follows_the_systems_theme_until_one_is_chosen(self):
        """The page took the system's theme as it opened, and kept it when the system
        changed. Until a theme is chosen on this page or the Agent page, it follows
        the system's, the toggle's label and icon too."""
        system = QWebEngineScript()
        system.setInjectionPoint(QWebEngineScript.DocumentCreation)
        system.setWorldId(QWebEngineScript.MainWorld)
        system.setSourceCode("""(() => {
            try { localStorage.removeItem('ssn_theme'); } catch (error) {}
            const query = '(prefers-color-scheme: dark)', listeners = [], matchMedia = window.matchMedia.bind(window);
            let dark = false;
            window.matchMedia = media => media !== query ? matchMedia(media) : {
                media, get matches() { return dark; }, onchange: null,
                addEventListener: (type, listener) => { if (type === 'change') listeners.push(listener); },
                removeEventListener() {}, addListener: listener => listeners.push(listener), removeListener() {},
            };
            window.setSystemTheme = value => {
                dark = value === 'dark';
                listeners.forEach(listener => listener({matches: dark, media: query}));
            };
        })();""")
        self.page.scripts().insert(system)
        self.addCleanup(self.page.scripts().remove, system)
        self.addCleanup(self.js, "localStorage.removeItem('ssn_theme')")
        self.open(self.TABLE)
        state = """JSON.stringify([document.documentElement.dataset.theme,
            document.querySelector('#theme-toggle-btn use').getAttribute('href'),
            document.getElementById('theme-toggle-label').textContent])"""
        light = ["light", "#i-moon", pseudo_translate("Dark Mode")]
        dark = ["dark", "#i-sun", pseudo_translate("Light Mode")]
        self.assertEqual(json.loads(self.js(state)), light)
        self.js("setSystemTheme('dark')")
        self.assertEqual(json.loads(self.js(state)), dark)
        self.js("setSystemTheme('light')")
        self.assertEqual(json.loads(self.js(state)), light)
        # Chosen: the system's changes leave it.
        self.js("document.getElementById('theme-toggle-btn').click()")
        self.assertEqual(self.js("localStorage.getItem('ssn_theme')"), "dark")
        self.js("setSystemTheme('light')")
        self.assertEqual(json.loads(self.js(state)), dark)

    def test_frozen_row_numbers_and_sequence_header_stay_pinned_on_horizontal_scroll(self):
        """Row # and Sequence Header stay pinned on the left during horizontal scrolling,
        with opaque backgrounds across normal, dark, highlighted, and selected row states
        plus a crisp 1 px divider on Sequence Header's right edge."""
        self.addCleanup(self.view.resize, 1200, 800)
        self.view.resize(560, 500)
        columns = ["Node ID", *map(str, range(1, 13))]
        rows = [
            {"id": i, "Node ID": f"seq_{i}", **{name: f"val_{i}_{name}_abcdef" for name in columns[1:]}}
            for i in range(3)
        ]
        self.open({
            "columns": columns,
            "types": {name: "text" for name in columns[1:]},
            "rows": rows,
            "selected_indices": [],
            "visible_mask": [True, True, True],
        })
        measure = """JSON.stringify((() => {
            const cols = table.getColumns();
            const rowEl = table.getRows()[0].getElement();
            const cells = rowEl.querySelectorAll('.tabulator-cell');
            const numHead = cols[0].getElement();
            const seqHead = cols[1].getElement();
            const seqStyle = getComputedStyle(seqHead);
            const seqCellStyle = getComputedStyle(cells[1]);
            return {
                numFrozen: numHead.classList.contains('tabulator-frozen') && cells[0].classList.contains('tabulator-frozen'),
                seqFrozen: seqHead.classList.contains('tabulator-frozen-left') && cells[1].classList.contains('tabulator-frozen-left'),
                dividerWidths: [seqStyle.borderRightWidth, seqCellStyle.borderRightWidth],
                numLeft: Math.round(cells[0].getBoundingClientRect().left),
                seqLeft: Math.round(cells[1].getBoundingClientRect().left),
                col1Left: Math.round(cells[2].getBoundingClientRect().left),
                scrollLeft: document.querySelector('.tabulator-tableholder').scrollLeft,
                headerScrollLeft: document.querySelector('.tabulator-header-contents').scrollLeft,
                seqBg: seqCellStyle.backgroundColor,
            };
        })())"""
        before = json.loads(self.js(measure))
        self.assertTrue(before["numFrozen"])
        self.assertTrue(before["seqFrozen"])
        self.assertEqual(before["dividerWidths"], ["1px", "1px"])
        self.assertNotEqual(before["seqBg"], "rgba(0, 0, 0, 0)")

        self.js("document.querySelector('.tabulator-tableholder').scrollLeft = 360")
        self.wait_for(
            "document.querySelector('.tabulator-tableholder').scrollLeft >= 200"
            " && document.querySelector('.tabulator-header-contents').scrollLeft >= 200"
        )
        after = json.loads(self.js(measure))
        self.assertAlmostEqual(after["numLeft"], before["numLeft"], delta=1)
        self.assertAlmostEqual(after["seqLeft"], before["seqLeft"], delta=1)
        self.assertLess(after["col1Left"], before["col1Left"] - 150)

        # Highlighted and selected rows keep opaque frozen cells and render their ::after
        # rings above the sticky cells so borders stay uniform across frozen + scrollable cells.
        self.js("highlightSingleRow(0); table.selectRow(1);")
        row_states = json.loads(self.js("""JSON.stringify((() => {
            const hlRow = table.getRows()[0].getElement();
            const selRow = table.getRows()[1].getElement();
            const hlCell = hlRow.querySelector('.tabulator-cell[tabulator-field="Node ID"]');
            const selCell = selRow.querySelector('.tabulator-cell[tabulator-field="Node ID"]');
            return {
                hlBg: getComputedStyle(hlCell).backgroundColor,
                hlImg: getComputedStyle(hlCell).backgroundImage,
                hlRingZ: Number(getComputedStyle(hlRow, '::after').zIndex),
                hlCellZ: Number(getComputedStyle(hlCell).zIndex),
                selBg: getComputedStyle(selCell).backgroundColor,
                selImg: getComputedStyle(selCell).backgroundImage,
                selRingZ: Number(getComputedStyle(selRow, '::after').zIndex),
                selCellZ: Number(getComputedStyle(selCell).zIndex),
            };
        })())"""))
        self.assertNotEqual(row_states["hlBg"], "rgba(0, 0, 0, 0)")
        self.assertIn("linear-gradient", row_states["hlImg"])
        self.assertGreater(row_states["hlRingZ"], row_states["hlCellZ"])
        self.assertNotEqual(row_states["selBg"], "rgba(0, 0, 0, 0)")
        self.assertIn("linear-gradient", row_states["selImg"])
        self.assertGreater(row_states["selRingZ"], row_states["selCellZ"])

    def test_long_metadata_text_columns_are_capped_initially_and_still_manually_resizable(self):
        """Long metadata text columns cap their initial fitData width at 280 px, show full-text
        hover tooltips, and can still be manually widened and keep their user-resized width."""
        long_go = "GO:0006730 one-carbon metabolic process; " * 15
        long_header = "sp|P00918|CAH2_HUMAN " + "Carbonic anhydrase 2 " * 14
        long_pathway = "Nitrogen metabolism; Carbon fixation in photosynthetic organisms; " * 10
        self.open({
            "columns": ["Node ID", "GO_BP", "Length"],
            "types": {"GO_BP": "text", "Length": "number"},
            "rows": [
                {"id": 0, "Node ID": long_header, "GO_BP": long_go, "Length": 260},
                {"id": 1, "Node ID": "short_id", "GO_BP": "short", "Length": 120},
            ],
            "selected_indices": [],
            "visible_mask": [True, True],
        })
        initial = json.loads(self.js("""JSON.stringify({
            goWidth: table.getColumn('GO_BP').getWidth(),
            seqWidth: table.getColumn('Node ID').getWidth(),
            goTitle: table.getRows()[0].getCell('GO_BP').getElement().title,
            seqTitle: table.getRows()[0].getCell('Node ID').getElement().title,
        })"""))
        self.assertLessEqual(initial["goWidth"], 280)
        self.assertLessEqual(initial["seqWidth"], 320)
        self.assertEqual(initial["goTitle"], long_go)
        self.assertEqual(initial["seqTitle"], long_header)

        # Manually drag GO_BP 140 px wider: must not be blocked by a permanent maxWidth.
        self.js("""(() => {
            const column = table.getColumn('GO_BP').getElement();
            const handle = column.nextElementSibling;
            const rect = column.getBoundingClientRect();
            const x = rect.right - 2, y = rect.top + 8;
            handle.dispatchEvent(new MouseEvent('mousedown', {bubbles: true, clientX: x, clientY: y}));
            document.body.dispatchEvent(new MouseEvent('mousemove', {bubbles: true, clientX: x + 140, clientY: y}));
            document.body.dispatchEvent(new MouseEvent('mouseup', {bubbles: true, clientX: x + 140, clientY: y}));
        })()""")
        widened = self.js("table.getColumn('GO_BP').getWidth()")
        self.assertGreaterEqual(widened, initial["goWidth"] + 130)
        self.assertGreater(widened, 380)

        # On a Viewer update adding a new long column, GO_BP keeps its user-dragged width while
        # the new unresized long column is capped at <= 280 px.
        updated_rows = [
            {"id": 0, "Node ID": long_header, "GO_BP": long_go, "Length": 260, "Pathway": long_pathway},
            {"id": 1, "Node ID": "short_id", "GO_BP": "short", "Length": 120, "Pathway": ""},
        ]
        self.js(
            f"handleServerEvent({{type: 'state_updated', metadata: {json.dumps(updated_rows)},"
            " columns: ['Node ID', 'GO_BP', 'Length', 'Pathway'],"
            " types: {'GO_BP': 'text', 'Length': 'number', 'Pathway': 'text'},"
            " selected_indices: [], visible_mask: [true, true]})"
        )
        self.wait_for("!isEditingFromVispy && table.getColumn('Pathway') !== false")
        self.assertEqual(self.js("table.getColumn('GO_BP').getWidth()"), widened)
        self.assertLessEqual(self.js("table.getColumn('Pathway').getWidth()"), 280)
        self.assertEqual(self.js("table.getRows()[0].getCell('Pathway').getElement().title"), long_pathway)
        self.assertFalse(self.js("table.getRows()[1].getCell('Pathway').getElement().hasAttribute('title')"))

    def test_columns_dialog_selects_and_deletes_multiple_columns_atomically(self):
        """The Columns dialog lists all non-protected metadata columns with type badges,
        supports Select All / Clear / Select DB Columns, and deletes checked columns in one
        confirmed atomic delete_columns action."""
        cols = ["Node ID", "Length", "CustomTag", "DB_Accession", "GO_BP", "Domain_PF00194", "Taxon_ID"]
        types = {
            "Length": "number",
            "CustomTag": "text",
            "DB_Accession": "text",
            "GO_BP": "text",
            "Domain_PF00194": "text",
            "Taxon_ID": "text",
        }
        rows = [{
            "id": 0,
            "Node ID": "0",
            "Length": 250,
            "CustomTag": "1",
            "DB_Accession": "2",
            "GO_BP": "3",
            "Domain_PF00194": "4",
            "Taxon_ID": "9606",
        }]
        self.open({"columns": cols, "types": types, "rows": rows, "selected_indices": [], "visible_mask": [True]})
        self.actions.clear()
        self.js("document.getElementById('columns-btn').click()")
        self.assertTrue(self.js("document.getElementById('columns-modal').open"))
        self.assertTrue(self.js("document.getElementById('columns-modal').matches(':modal')"))
        self.collect()

        listed = json.loads(self.js("""JSON.stringify(Array.from(
            document.querySelectorAll('#columns-list .columns-item'), item => [
                item.querySelector('input').value,
                item.querySelector('.type-badge').classList.contains('type-badge-number') ? 'number' : 'text',
                item.querySelector('input').checked,
            ]))"""))
        self.assertEqual(listed, [
            ["Length", "number", False],
            ["CustomTag", "text", False],
            ["DB_Accession", "text", False],
            ["GO_BP", "text", False],
            ["Domain_PF00194", "text", False],
            ["Taxon_ID", "text", False],
        ])
        self.assertTrue(self.js("document.getElementById('columns-delete-btn').disabled"))

        checked = "JSON.stringify(Array.from(document.querySelectorAll('#columns-list input:checked'), el => el.value))"
        self.js("document.getElementById('columns-select-db-btn').click()")
        self.assertEqual(json.loads(self.js(checked)), ["DB_Accession", "GO_BP", "Domain_PF00194", "Taxon_ID"])
        self.assertFalse(self.js("document.getElementById('columns-delete-btn').disabled"))
        self.collect()

        self.js("document.getElementById('columns-select-all-btn').click()")
        self.assertEqual(json.loads(self.js(checked)), cols[1:])
        self.js("document.getElementById('columns-clear-btn').click()")
        self.assertEqual(json.loads(self.js(checked)), [])
        self.assertTrue(self.js("document.getElementById('columns-delete-btn').disabled"))

        self.js("document.getElementById('columns-select-db-btn').click()")
        self.page.answer = True
        self.js("document.getElementById('columns-delete-btn').click()")
        self.assertFalse(self.js("document.getElementById('columns-modal').open"))
        self.assertEqual(len(self.page.dialogs), 1)
        self.shown += self.page.dialogs
        self.assertEqual(self.sent(), [{
            "action": "delete_columns",
            "columns": ["DB_Accession", "GO_BP", "Domain_PF00194", "Taxon_ID"],
        }])
        self.assert_translated(*cols[1:])

    def test_clickable_db_links_resolve_urls_and_open_only_on_ctrl_click(self):
        """resolveDbLink builds valid public database URLs for known DB columns, and Ctrl+Click /
        Cmd+Click opens them in a new tab while normal single clicks leave selection intact."""
        columns = [
            "Node ID", "DB_Accession", "UniParc_ID", "UniRef90", "UniRef50",
            "PDB", "AlphaFold", "Pfam", "InterPro", "Taxon_ID", "Notes",
        ]
        rows = [{
            "id": 0,
            "Node ID": "seq1",
            "DB_Accession": "P00918",
            "UniParc_ID": "UPI0000000001",
            "UniRef90": "UniRef90_P00918",
            "UniRef50": "UniRef50_P00918",
            "PDB": "1CA2; 2CBA",
            "AlphaFold": "P00918; Q9Y2D0",
            "Pfam": "PF00194; PF00484",
            "InterPro": "IPR001148; IPR023561",
            "Taxon_ID": "9606",
            "Notes": "P00918",
        }]
        self.open({
            "columns": columns,
            "types": {name: "text" for name in columns[1:]},
            "rows": rows,
            "selected_indices": [],
            "visible_mask": [True],
        })
        resolved = json.loads(self.js("""JSON.stringify({
            uniprot: resolveDbLink('DB_Accession', 'P00918'),
            uniparc_acc: resolveDbLink('DB_Accession', 'UPI0000000001'),
            ncbi_acc: resolveDbLink('DB_Accession', 'NP_000058.1'),
            uniparc: resolveDbLink('UniParc_ID', 'UPI0000000001'),
            uniref90: resolveDbLink('UniRef90', 'UniRef90_P00918'),
            uniref50: resolveDbLink('UniRef50', 'UniRef50_P00918'),
            pdb: resolveDbLink('PDB', '1CA2; 2CBA'),
            alphafold: resolveDbLink('AlphaFold', 'P00918; Q9Y2D0'),
            pfam: resolveDbLink('Pfam', 'PF00194; PF00484'),
            interpro: resolveDbLink('InterPro', 'IPR001148; IPR023561'),
            taxon: resolveDbLink('Taxon_ID', '9606'),
            bad_taxon: resolveDbLink('Taxon_ID', 'not-a-number'),
            notes: resolveDbLink('Notes', 'P00918'),
            empty: resolveDbLink('DB_Accession', '   '),
        })"""))
        self.assertEqual(resolved["uniprot"]["url"], "https://www.uniprot.org/uniprotkb/P00918")
        self.assertEqual(resolved["uniparc_acc"]["url"], "https://www.uniprot.org/uniparc/UPI0000000001")
        self.assertEqual(resolved["ncbi_acc"]["url"], "https://www.ncbi.nlm.nih.gov/protein/NP_000058.1")
        self.assertEqual(resolved["uniparc"]["url"], "https://www.uniprot.org/uniparc/UPI0000000001")
        self.assertEqual(resolved["uniref90"]["url"], "https://www.uniprot.org/uniref/UniRef90_P00918")
        self.assertEqual(resolved["uniref50"]["url"], "https://www.uniprot.org/uniref/UniRef50_P00918")
        self.assertEqual(resolved["pdb"]["url"], "https://www.rcsb.org/structure/1CA2")
        self.assertEqual(resolved["alphafold"]["url"], "https://alphafold.ebi.ac.uk/entry/P00918")
        self.assertEqual(resolved["pfam"]["url"], "https://www.ebi.ac.uk/interpro/entry/pfam/PF00194")
        self.assertEqual(resolved["interpro"]["url"], "https://www.ebi.ac.uk/interpro/entry/InterPro/IPR001148")
        self.assertEqual(resolved["taxon"]["url"], "https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=9606")
        self.assertIsNone(resolved["bad_taxon"])
        self.assertIsNone(resolved["notes"])
        self.assertIsNone(resolved["empty"])

        # Verify tooltips, class markers, and Ctrl+Click / Meta+Click vs plain click.
        opened = json.loads(self.js("""JSON.stringify((() => {
            const calls = [];
            window.open = (url, target, features) => { calls.push([url, target, features]); return null; };
            const accCell = table.getRows()[0].getCell('DB_Accession').getElement();
            const pdbCell = table.getRows()[0].getCell('PDB').getElement();
            const notesCell = table.getRows()[0].getCell('Notes').getElement();
            accCell.dispatchEvent(new MouseEvent('click', {bubbles: true}));
            accCell.dispatchEvent(new MouseEvent('click', {bubbles: true, ctrlKey: true}));
            pdbCell.dispatchEvent(new MouseEvent('click', {bubbles: true, metaKey: true}));
            notesCell.dispatchEvent(new MouseEvent('click', {bubbles: true, ctrlKey: true}));
            return {
                calls,
                accHasClass: accCell.classList.contains('db-link-cell'),
                accTitle: accCell.title,
                notesHasClass: notesCell.classList.contains('db-link-cell'),
                notesTitle: notesCell.title,
            };
        })())"""))
        self.assertEqual(opened["calls"], [
            ["https://www.uniprot.org/uniprotkb/P00918", "_blank", "noopener,noreferrer"],
            ["https://www.rcsb.org/structure/1CA2", "_blank", "noopener,noreferrer"],
        ])
        self.assertTrue(opened["accHasClass"])
        self.assertIn("P00918", opened["accTitle"])
        self.assertFalse(opened["notesHasClass"])
        self.assertEqual(opened["notesTitle"], "P00918")

    def test_fetch_from_db_dialog_persists_and_restores_preferences(self):
        """Fetch from DB remembers scope, mode, field_groups, conflict_policy, and
        use_ncbi_fallback in localStorage and falls back from selected scope when 0 nodes
        are selected."""
        self.addCleanup(self.js, "localStorage.removeItem('ssn_db_fetch_prefs')")
        preview_stub = """(() => {
            const origFetch = window.fetch.bind(window);
            window.fetch = (url, options) => {
                if (url === '/api/meta/db_preview') {
                    return Promise.resolve(new Response(JSON.stringify({
                        selected_count: __SELECTED_COUNT__,
                        total_nodes: 2,
                        available_columns: ['1', '2'],
                        field_groups: [
                            {id: 'core', label: 'Core', description: 'Core', default_enabled: true},
                            {id: 'function', label: 'Function', description: 'Func', default_enabled: false},
                            {id: 'structure', label: 'Structure', description: 'Struct', default_enabled: false},
                            {id: 'provenance', label: 'Provenance', description: 'Prov', default_enabled: true},
                        ],
                        preview: {resolvable_nodes: 2, total_target_nodes: 2, counts_by_namespace: {}, samples: []},
                    }), {status: 200, headers: {'Content-Type': 'application/json'}}));
                }
                return origFetch(url, options);
            };
        })();"""
        selected_table = {**self.TABLE, "selected_indices": [0, 1]}
        self.open(
            selected_table,
            "localStorage.removeItem('ssn_db_fetch_prefs');"
            " localStorage.setItem('ssn_ncbi_api_key', 'LEGACY_LOCAL_KEY');"
            " sessionStorage.removeItem('ssn_ncbi_api_key');"
            + preview_stub.replace("__SELECTED_COUNT__", "2"),
        )
        self.js("document.getElementById('db-fetch-btn').click()")
        self.wait_for("document.querySelectorAll('input[name=\"db-field-group\"]').length === 4")
        # Legacy key left in persistent localStorage is cleared on open and not auto-loaded.
        self.assertTrue(self.js("localStorage.getItem('ssn_ncbi_api_key') === null"))
        self.assertEqual(self.js("document.getElementById('db-ncbi-api-key').value"), "")

        self.js("""(() => {
            const setSelect = (id, val) => {
                const el = document.getElementById(id);
                el.value = val;
                el.dispatchEvent(new Event('change', {bubbles: true}));
            };
            const setCheck = (id, checked) => {
                const el = document.getElementById(id);
                el.checked = checked;
                el.dispatchEvent(new Event('change', {bubbles: true}));
            };
            setSelect('db-scope-select', 'selected');
            setSelect('db-mode-select', 'sequence_first');
            setSelect('db-conflict-select', 'overwrite');
            setCheck('db-ncbi-efetch', false);
            setCheck('db-lca-taxonomy', true);
            setCheck('db-verify-seq', true);
            setCheck('db-ncbi-fallback', false);
            const apiKey = document.getElementById('db-ncbi-api-key');
            apiKey.value = 'TEST_KEY_123';
            apiKey.dispatchEvent(new Event('input', {bubbles: true}));
            for (const [group, checked] of [['function', true], ['structure', true], ['provenance', false]]) {
                const cb = document.querySelector(`input[name="db-field-group"][value="${group}"]`);
                cb.checked = checked;
                cb.dispatchEvent(new Event('change', {bubbles: true}));
            }
        })()""")
        saved = json.loads(self.js("localStorage.getItem('ssn_db_fetch_prefs')"))
        self.assertEqual(saved, {
            "scope": "selected",
            "mode": "sequence_first",
            "conflict_policy": "overwrite",
            "use_ncbi_fallback": False,
            "use_ncbi_efetch": False,
            "lca_taxonomy": True,
            "verify_sequences": True,
            "field_groups": ["core", "function", "structure"],
        })
        self.assertNotIn("ncbi_api_key", saved)
        self.assertTrue(self.js("localStorage.getItem('ssn_ncbi_api_key') === null"))
        self.assertEqual(self.js("sessionStorage.getItem('ssn_ncbi_api_key')"), "TEST_KEY_123")

        read_ui = """JSON.stringify({
            scope: document.getElementById('db-scope-select').value,
            mode: document.getElementById('db-mode-select').value,
            conflict: document.getElementById('db-conflict-select').value,
            ncbi: document.getElementById('db-ncbi-fallback').checked,
            efetch: document.getElementById('db-ncbi-efetch').checked,
            efetchDisabled: document.getElementById('db-ncbi-efetch').disabled,
            lca: document.getElementById('db-lca-taxonomy').checked,
            verifySeq: document.getElementById('db-verify-seq').checked,
            apiKey: document.getElementById('db-ncbi-api-key').value,
            groups: Array.from(document.querySelectorAll('input[name="db-field-group"]:checked'), el => el.value),
        })"""

        # Reopen page with active selection: all preferences + dedicated API key restore cleanly.
        self.open(selected_table, preview_stub.replace("__SELECTED_COUNT__", "2"))
        self.js("document.getElementById('db-fetch-btn').click()")
        self.wait_for("document.querySelectorAll('input[name=\"db-field-group\"]').length === 4")
        self.assertEqual(json.loads(self.js(read_ui)), {
            "scope": "selected",
            "mode": "sequence_first",
            "conflict": "overwrite",
            "ncbi": False,
            "efetch": False,
            "efetchDisabled": True,
            "lca": True,
            "verifySeq": True,
            "apiKey": "TEST_KEY_123",
            "groups": ["core", "function", "structure"],
        })

        # Reopen page with 0 selected nodes: scope falls back to "all" while other prefs restore
        # and stored preference stays intact.
        self.open(self.TABLE, preview_stub.replace("__SELECTED_COUNT__", "0"))
        self.js("document.getElementById('db-fetch-btn').click()")
        self.wait_for("document.querySelectorAll('input[name=\"db-field-group\"]').length === 4"
                      " && document.getElementById('db-scope-selected').disabled")
        self.assertEqual(json.loads(self.js(read_ui)), {
            "scope": "all",
            "mode": "sequence_first",
            "conflict": "overwrite",
            "ncbi": False,
            "efetch": False,
            "efetchDisabled": True,
            "lca": True,
            "verifySeq": True,
            "apiKey": "TEST_KEY_123",
            "groups": ["core", "function", "structure"],
        })
        self.assertEqual(json.loads(self.js("localStorage.getItem('ssn_db_fetch_prefs')"))["scope"], "selected")
        self.js("sessionStorage.removeItem('ssn_ncbi_api_key'); localStorage.removeItem('ssn_ncbi_api_key')")


class AgentMessageTests(unittest.TestCase):
    """What the Viewer sends the Agent page, under the pseudo-language: its own text translated."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        pseudo_language(self, self.app)

    def assert_translated(self, text, *values):
        self.assertTrue(text)
        left = str(text)
        for value in sorted({str(value) for value in values}, key=len, reverse=True):
            left = left.replace(value, "")
        self.assertEqual(re.findall("[A-Za-z]", left), [], text)

    def test_the_image_checks(self):
        from web_ui.agent.agent_images import inspect_source, validate_attachments

        ico = io.BytesIO()
        from PIL import Image
        Image.new("RGB", (32, 32)).save(ico, format="ICO", sizes=[(16, 16), (32, 32)])
        sources = [
            b"", b"<html/>", b'<svg xmlns="http://www.w3.org/2000/svg"><animate/></svg>',
            b'<svg xmlns="http://www.w3.org/2000/svg"><style>a { animation: x; }</style></svg>',
            b'<svg xmlns="http://www.w3.org/2000/svg" onload="x"/>', b"<svg", image_bytes("GIF", animated=True),
            ico.getvalue(), b"garbage",
        ]
        for raw in sources:
            with self.subTest(raw=raw[:20]), self.assertRaises(ValueError) as caught:
                inspect_source(raw)
            self.assert_translated(display_text(caught.exception))
        large = "data:image/png;base64," + __import__("base64").b64encode(image_bytes(size=(1700, 10))).decode()
        for attachments in ([{}] * 11, ["x"], [{"data_url": "data:text/plain,x"}], [{"data_url": large}]):
            with self.subTest(attachments=str(attachments)[:40]), self.assertRaises(ValueError) as caught:
                validate_attachments(attachments)
            self.assert_translated(display_text(caught.exception))

    def test_the_agent_turns_errors(self):
        from web_ui.agent import agent_backend as agent

        events = []
        viewer = SimpleNamespace(broadcast_event=events.append, llm_loaded=False)
        agent.run_web_agent_query(viewer, "1", submission_id=2)
        agent.run_web_agent_query(viewer, "1", submission_id="a")
        viewer.llm_loaded = True
        viewer._agent_busy = True
        agent.run_web_agent_query(viewer, "1", submission_id="b")
        viewer._agent_busy = False
        agent.run_web_agent_query(viewer, " ", submission_id="c")
        agent.run_web_agent_query(viewer, "1", attachments="x", submission_id="d")
        with mock.patch.object(agent.os.path, "exists", return_value=False):
            agent.run_web_agent_query(viewer, "1", submission_id="e")
        with mock.patch("builtins.open", side_effect=OSError("3")):
            agent.run_web_agent_query(viewer, "1", submission_id="f")
        agent.on_web_worker_finished(viewer, "1", "", "", "", Message("No response received from LLM."))
        self.assertEqual([event["type"] for event in events], ["agent_error"] * 8)
        prompt = os.path.join(agent._SRC_DIR, "resources", "agent", "system_prompt.md")
        for event in events:
            self.assert_translated(event["error"], prompt, "3")

    def test_the_model_cards_and_commands_errors(self):
        from web_ui.agent import agent_backend as agent

        events = []
        viewer = SimpleNamespace(broadcast_event=events.append, llm_loaded=False)
        cause = agent.ModelCardsError(Message("4"))
        with contextlib.redirect_stdout(io.StringIO()):
            agent.handle_set_backend(viewer, {"card": {}})
            with mock.patch.object(agent, "load_model_cards", side_effect=cause):
                agent.handle_set_backend(viewer, {"card_id": "x"})
            with mock.patch.object(agent, "load_model_cards", return_value=[]):
                agent.handle_set_backend(viewer, {"card_id": "x"})
            agent.handle_save_model_cards(viewer, {"cards": [], "save_id": "5"})
            with mock.patch.object(agent, "_read_model_card_document", side_effect=cause):
                agent.handle_check_model_cards(viewer, {})
        portal = SimpleNamespace(decide=mock.Mock(side_effect=ValueError(Message(
            "That command is not waiting to be run or discarded."))))
        with mock.patch("Viewer_Command_Portal.get_portal", return_value=portal):
            agent.handle_decide_agent_command(viewer, {})
        self.assertEqual([event["type"] for event in events], ["backend_state"] * 3 + ["model_cards_error"] * 2
                         + ["agent_command_error"])
        for event in events:
            self.assert_translated(event["error"])

    def test_the_viewer_capture_errors(self):
        from Viewer_Visual_State import capture_view

        def failing(message):
            def render():
                raise RuntimeError(message)
            return SimpleNamespace(render=render)

        portal = SimpleNamespace(get=lambda request_id: {"status": "running"})
        cases = [
            (SimpleNamespace(canvas=None), None, {}),
            (SimpleNamespace(canvas=failing("6")), "x", {}),
            (SimpleNamespace(canvas=failing("6")), None, {"QT_QPA_PLATFORM": "windows"}),
            (SimpleNamespace(canvas=failing("OpenGL context 6")), None, {"QT_QPA_PLATFORM": "offscreen"}),
        ]
        for viewer, request_id, environment in cases:
            with self.subTest(environment=environment, request_id=request_id), \
                    mock.patch.dict(os.environ, environment), \
                    mock.patch("Viewer_Command_Portal.get_portal", return_value=portal), \
                    self.assertRaises(ValueError) as caught:
                capture_view(viewer, request_id)
            self.assertTrue(str(caught.exception).startswith(("Viewer canvas", "Associated command")))
            self.assert_translated(display_text(caught.exception), "OpenGL context 6", "6")

    def test_the_no_display_reasons_of_each_platform(self):
        # The platform is an argument, so the Linux and macOS reasons are checked on any host.
        from utilities import Viewer_Display as display

        reasons = [
            display.display_unavailable_reason({}, "linux"),
            display.display_unavailable_reason({"WAYLAND_DISPLAY": "w", "XDG_SESSION_TYPE": "wayland"}, "linux"),
            display.display_unavailable_reason({}, "darwin", macos_session=lambda: "Background"),
        ]
        for reason in reasons:
            with self.subTest(reason=str(reason)):
                self.assertIsInstance(reason, Message)
                self.assert_translated(display_text(reason), "'Background'")

    def test_the_viewer_capture_error_names_the_missing_display_in_the_pages_language(self):
        from Viewer_Visual_State import capture_view, opengl_failure_note
        from utilities import Viewer_Display as display

        def failing(message):
            def render():
                raise RuntimeError(message)
            return SimpleNamespace(render=render)

        # Linux with no display: the reason is found on the spot ...
        linux = SimpleNamespace(platform="linux")
        with mock.patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}, clear=True), \
                mock.patch("Viewer_Visual_State.sys", linux), mock.patch("utilities.Viewer_Display.sys", linux), \
                self.assertRaises(ValueError) as caught:
            capture_view(SimpleNamespace(canvas=failing("6")))
        self.assertTrue(str(caught.exception).endswith("because no display was found "
                                                       "(DISPLAY and WAYLAND_DISPLAY are not set)."))
        self.assert_translated(display_text(caught.exception), "6")
        # ... and a hidden Viewer that fell back to headless was handed it as English text by its environment.
        for reason in (display.display_unavailable_reason({}, "linux"),
                       display.display_unavailable_reason({}, "darwin", macos_session=lambda: "Background")):
            with self.subTest(reason=str(reason)):
                viewer = SimpleNamespace(headless=True, window_fallback_reason=str(reason))
                note = opengl_failure_note(viewer, RuntimeError("6"))
                self.assertTrue(str(note).endswith(f"because {reason}."))
                self.assert_translated(display_text(note), "'Background'")

    def test_the_command_portal_errors_an_agent_reply_can_meet(self):
        from Viewer_Command_Portal import ViewerCommandPortal as Portal

        # A stand-in with the portal's state: a real portal tees the process's output.
        portal = SimpleNamespace(requests={}, submissions={}, queue=[], _closed=False)
        portal._resolve_request = lambda request_id=None, submission_id=None: Portal._resolve_request(
            portal, request_id, submission_id)
        for commands in ([], ["x" * 8193]):
            with self.subTest(commands=len(commands)), self.assertRaises(ValueError) as caught:
                Portal.submit(portal, "a", commands)
            self.assert_translated(display_text(caught.exception), "1..100", "8192")
        portal.queue = [None] * 100
        with self.assertRaises(ValueError) as caught:
            Portal.submit(portal, "b", ["zoom 1"])
        self.assertIn("submission_id", str(caught.exception))
        self.assert_translated(display_text(caught.exception), "submission_id")
        portal.requests = {"r": {"commands": []}}
        for request_id in ("r", "missing"):
            with self.subTest(request_id=request_id), self.assertRaises(ValueError) as caught:
                Portal.decide(portal, request_id, "c", True)
            self.assert_translated(display_text(caught.exception))
        portal._closed = True
        with self.assertRaises(ValueError) as caught:
            Portal.submit(portal, "c", ["zoom 1"])
        self.assert_translated(display_text(caught.exception))

    def test_the_agent_worker_hands_on_its_error(self):
        from web_ui.agent import agent_backend as agent

        worker = agent.AgentWorker("server", "http://localhost:1", "1", "", "2", [], 0, None)
        emitted = []
        worker.finished.connect(lambda *values: emitted.append(values))
        failure = ValueError(agent._request_failed(500, "8", images=True))
        with mock.patch.object(agent, "call_api", side_effect=failure):
            worker.run()
        with mock.patch.object(agent, "call_api", return_value=None):
            worker.run()
        self.assertEqual(len(emitted), 2)
        self.assertIs(emitted[0][3], failure)
        for *_, error in emitted:
            self.assert_translated(display_text(error), "500", "8")

    def test_a_refused_column_deletion(self):
        from web_ui.meta import meta_backend

        events = []
        viewer = SimpleNamespace(broadcast_event=events.append, metadata={"1": {}})
        with mock.patch.object(meta_backend.Command_Engine, "print_help"), \
                mock.patch.object(meta_backend.Command_Engine, "command_failed") as failed:
            self.assertFalse(meta_backend.handle_delete_columns(viewer, {"columns": ["9"]}))
        self.assertEqual([event["type"] for event in events], ["metadata_error"])
        self.assert_translated(events[0]["message"], "9", "1")
        self.assertTrue(failed.call_args.args[1].startswith("Error: "))

    def test_a_model_request_failure_and_the_analysis_step(self):
        import urllib.error

        from web_ui.agent import agent_backend as agent

        failure = urllib.error.HTTPError("http://localhost:1", 500, "7", {}, io.BytesIO(b"8"))
        with mock.patch.object(agent.urllib.request, "urlopen", side_effect=failure), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError) as caught:
            agent.call_api("http://localhost:1", "9", "", "10")
        self.assertIn("Model request failed (HTTP 500): 8.", str(caught.exception))
        self.assert_translated(display_text(caught.exception), "500", "8")

        events = []
        viewer = SimpleNamespace(broadcast_event=events.append, llm_model_name="11", llm_backend="server")
        with mock.patch.object(agent, "RefinementWorker") as worker:
            agent.start_refinement_worker(viewer, "1", "2", "3", "4", "{}", "")
        worker.return_value.start.assert_called_once()
        self.assertEqual(events, [{"type": "agent_thinking", "model_name": "11", "analyzing": True}])


if __name__ == "__main__":
    unittest.main()
