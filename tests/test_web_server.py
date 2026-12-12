"""Viewer web server (src/web_ui/Web_Server.py).

Covers the Content-Security-Policy sent with HTML pages, the bundled pages'
icons, port selection and the server lifecycle, plugin static routes
(including that no request path reaches a file outside a route's directory),
which kinds of file the server sends (web assets and structures, never the
web layer's Python sources) and named server-sent event clients.
tests/test_agent_composer.py checks that the policy is enforced in Qt
WebEngine and that the Agent page draws its icons; the same-origin guard is
tested in tests/test_viewer_web_origin.py.
"""
import base64
import hashlib
import http.client
import os
from pathlib import Path
from queue import Queue
import re
import shutil
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import urllib.request
import xml.etree.ElementTree as ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from web_ui import Web_Server
from web_ui.Plugin_Manager import WebPluginRegistry, discover_web_plugins, register_bundled_pages
from web_ui.Web_Server import content_security_policy

SRC_DIR = Path(__file__).resolve().parents[1] / 'src'
PAGES = SRC_DIR / 'web_ui'


def page_file(name):
    """Path to a bundled page or plugin script under src/web_ui/<id>/."""
    plugin = Path(name).stem.split('_', 1)[0]
    return PAGES / plugin / name


def directives(policy):
    parsed = {}
    for directive in policy.split(';'):
        name, *sources = directive.split()
        parsed[name] = sources
    return parsed


def sha256_source(text):
    return "'sha256-%s'" % base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


def use_private_session_directory(test):
    """Publish the Viewer session descriptors of ``test``'s servers to its own folder."""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    environment = mock.patch.dict(os.environ, {'SSN_VIEWER_SESSION_DIR': directory.name})
    environment.start()
    test.addCleanup(environment.stop)


class FakeViewer:
    """What the server's routes and event stream need from a Viewer."""

    def get_initial_web_state(self):
        return {"base": True}


class PagePolicyTests(unittest.TestCase):
    def test_inline_scripts_are_allowed_by_hash_of_their_normalized_text(self):
        # Browsers hash a script's text after the HTML parser turns CRLF and CR
        # into LF; external scripts are covered by 'self' instead.
        body = (b'<script src="/x.js"></script><script>\r\nlet a = 1;\r\n</script>'
                b'<SCRIPT type="module">b()\r</SCRIPT >')
        script_src = directives(content_security_policy(str(PAGES / 'page.html'), body))['script-src']
        self.assertEqual(script_src, ["'self'", sha256_source('\nlet a = 1;\n'), sha256_source('b()\n')])

    def test_bundled_pages_cannot_run_injected_markup(self):
        # The pages' own inline scripts, each allowed by its hash. The first of
        # agent.html's, meta.html's and esmfold.html's sets the theme in <head>,
        # before the page is drawn; esmfold.html's second keeps what went wrong
        # if Mol*'s file does not load, for the page to say.
        # tree.html has only that one.
        inline_scripts = {'agent.html': 2, 'meta.html': 2, 'esmfold.html': 2, 'tree.html': 1}
        for page, count in inline_scripts.items():
            with self.subTest(page=page):
                policy = directives(content_security_policy(str(page_file(page)), page_file(page).read_bytes()))
                script_src = policy['script-src']
                self.assertNotIn("'unsafe-inline'", script_src)
                self.assertEqual(sum(source.startswith("'sha256-") for source in script_src), count)
                self.assertEqual(policy['default-src'], ["'self'"])
                self.assertEqual(policy['object-src'], ["'none'"])
                self.assertEqual(policy['base-uri'], ["'none'"])
                self.assertEqual(policy['frame-ancestors'], ["'none'"])

    def test_only_mol_star_may_evaluate_code_and_reach_public_servers(self):
        for page in ('agent.html', 'meta.html', 'tree.html'):
            with self.subTest(page=page):
                policy = directives(content_security_policy(str(page_file(page)), b''))
                self.assertNotIn("'unsafe-eval'", policy['script-src'])
                self.assertEqual(policy['connect-src'], ["'self'"])
                self.assertEqual(policy['img-src'], ["'self'", 'data:', 'blob:'])
        esmfold = directives(content_security_policy(str(page_file('esmfold.html')), b''))
        self.assertIn("'unsafe-eval'", esmfold['script-src'])
        self.assertEqual(esmfold['connect-src'], ["'self'", 'https:', 'data:'])

    def test_mol_stars_additions_belong_to_the_pages_file_not_to_its_name(self):
        # The file of the page that ships with the Viewer, however its path is
        # written; a file of the same name anywhere else gets the base policy.
        written = [page_file('esmfold.html'), PAGES / 'plugins' / '..' / 'esmfold' / 'esmfold.html']
        if os.name == 'nt':
            written.append(PAGES / 'esmfold' / 'ESMFOLD.HTML')
        for path in written:
            with self.subTest(path=str(path)):
                self.assertIn("'unsafe-eval'", directives(content_security_policy(str(path), b''))['script-src'])
        others = [SRC_DIR / 'esmfold.html', PAGES / 'esmfold.html', PAGES / 'plugins' / 'esmfold.html',
                  PAGES / 'esmfold' / 'esmfold.html.js', Path(tempfile.gettempdir()) / 'esmfold.html']
        for path in others:
            with self.subTest(path=str(path)):
                policy = directives(content_security_policy(str(path), b''))
                self.assertNotIn("'unsafe-eval'", policy['script-src'])
                self.assertEqual(policy['connect-src'], ["'self'"])


class BundledPageIconTests(unittest.TestCase):
    """The pages draw Lucide icons from a hidden sprite of their own, not emojis.

    Each page holds an <svg> of <symbol id="i-NAME">s, and an icon is
    <svg class="icon"><use href="#i-NAME"/></svg>, written in the markup or
    made by the page's icon(NAME); setIcon(svg, NAME) shows another.
    """

    SYMBOL = re.compile(r'<symbol id="i-([a-z0-9-]+)" viewBox="0 0 (?:24|48) (?:24|48)"([^>]*)>(.*?)</symbol>', re.DOTALL)
    NAMED = (
        re.compile(r'href="#i-([a-z0-9-]+)"'),
        re.compile(r'''\bicon\(["']([a-z0-9-]+)["']\)'''),
        re.compile(r'''\bsetIcon\(\w+, (?:[^;]*?\? )?["']([a-z0-9-]+)["'](?: : ["']([a-z0-9-]+)["'])?\)'''),
    )
    # The scripts a page loads that draw its icons too.
    PAGE_SCRIPTS = {
        'agent.html': (SRC_DIR / 'resources' / 'agent' / 'attachments.js',),
        'esmfold.html': tuple(page_file(name) for name in (
            'esmfold_shell.js', 'esmfold_layers.js', 'esmfold_structures.js', 'esmfold_session.js', 'esmfold_color.js',
            'esmfold_residue.js', 'esmfold_sequence.js', 'esmfold_tools.js', 'esmfold_image.js', 'esmfold_jobs.js')),
        'tree.html': tuple(page_file(name) for name in (
            'tree_model.js', 'tree_layout.js', 'tree_render.js', 'tree_nav.js', 'tree_session.js')),
    }
    # The icons a page draws itself (the Fold View's three kinds of secondary structure, small and as the pictures of the Residue
    # card's tile, 48 x 48), which are not Lucide's.
    DRAWN_FOR_THE_PAGE = {'esmfold.html': ('ss-helix', 'ss-strand', 'ss-turn', 'ss-helix-art', 'ss-strand-art', 'ss-turn-art')}
    LUCIDE = SRC_DIR / 'resources' / 'icons' / 'lucide'
    SVG = '{http://www.w3.org/2000/svg}'

    def lucide(self, name):
        """The bundled icon's root presentation attributes and its shapes, as (tag, attributes)."""
        root = ElementTree.parse(self.LUCIDE / f'{name}.svg').getroot()
        presentation = {key: value for key, value in root.attrib.items() if key in (
            'fill', 'stroke', 'stroke-width', 'stroke-linecap', 'stroke-linejoin')}
        return presentation, [(shape.tag.replace(self.SVG, ''), shape.attrib) for shape in root]

    def test_each_icon_is_a_bundled_lucide_icon_in_the_pages_sprite(self):
        for page in ('agent.html', 'meta.html', 'esmfold.html', 'tree.html'):
            with self.subTest(page=page):
                source = page_file(page).read_text(encoding='utf-8')
                self.assertIn('Icons from Lucide 1.47.0, ISC licence', source)
                symbols = {}
                for name, attributes, shapes in self.SYMBOL.findall(source):
                    symbol = ElementTree.fromstring(f'<symbol{attributes}>{shapes}</symbol>')
                    symbols[name] = (dict(symbol.attrib), [(shape.tag, shape.attrib) for shape in symbol])
                self.assertTrue(symbols)
                for name, symbol in symbols.items():
                    if name in self.DRAWN_FOR_THE_PAGE.get(page, ()):
                        # An icon drawn for the page, not taken from Lucide: in the same style as the bundled ones.
                        self.assertEqual(symbol[0], {'fill': 'none', 'stroke': 'currentColor', 'stroke-width': '2',
                                                     'stroke-linecap': 'round', 'stroke-linejoin': 'round'}, name)
                        continue
                    self.assertEqual(symbol, self.lucide(name), name)
                code = source + ''.join(script.read_text(encoding='utf-8')
                                        for script in self.PAGE_SCRIPTS.get(page, ()))
                named = {name for pattern in self.NAMED for match in pattern.findall(code)
                         for name in ((match,) if isinstance(match, str) else match) if name}
                self.assertTrue(named)
                self.assertEqual(sorted(named - set(symbols)), [])
                self.assertEqual(sorted(set(symbols) - named), [], 'a symbol nothing draws')

    def test_no_page_shows_an_emoji_as_an_icon(self):
        for page in ('agent.html', 'meta.html', 'esmfold.html', 'tree.html'):
            with self.subTest(page=page):
                source = page_file(page).read_text(encoding='utf-8')
                self.assertEqual([glyph for glyph in '🤖🌙☀⚙✕💾✓☰⏳📊📤🔍🖱' if glyph in source], [])


class PagePolicyOverHTTPTests(unittest.TestCase):
    """The running server sends each HTML page the policy of the bytes it
    serves, and sends none with scripts or JSON."""

    def setUp(self):
        use_private_session_directory(self)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        files = Path(directory.name)
        (files / 'app.js').write_bytes(b'console.log(1);')
        (files / 'data.json').write_bytes(b'{"a": 1}')
        (files / 'page.html').write_bytes(b'<script>\r\nrun();\r\n</script>')
        viewer = FakeViewer()
        viewer.web_plugin_registry = register_bundled_pages(WebPluginRegistry(viewer))
        viewer.web_plugin_registry.register_static_route('files', '/files/', str(files))
        self.server = Web_Server.start_server(viewer, preferred_port=0)
        self.addCleanup(Web_Server.stop_server, self.server)

    def get(self, path):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_address[1], timeout=10)
        try:
            connection.request('GET', path)
            response = connection.getresponse()
            return response, response.read()
        finally:
            connection.close()

    def test_bundled_pages_carry_the_policy_of_their_served_bytes(self):
        for page in ('agent.html', 'meta.html', 'esmfold.html', 'tree.html'):
            with self.subTest(page=page):
                response, body = self.get(f'/{page}')
                self.assertEqual(response.status, 200)
                # The Agent and Meta Data pages come in the theme colour
                # (tests/test_web_page_theme.py).
                self.assertEqual(body, Web_Server.page_in_theme_color(str(page_file(page)), page_file(page).read_bytes()))
                self.assertEqual(response.getheader('Content-Type'), 'text/html; charset=utf-8')
                self.assertEqual(
                    response.msg.get_all('Content-Security-Policy'),
                    [content_security_policy(str(page_file(page)), body)],
                )
                script_src = directives(response.getheader('Content-Security-Policy'))['script-src']
                self.assertEqual("'unsafe-eval'" in script_src, page == 'esmfold.html')

    def test_the_bundled_chinese_font_is_served_for_chinese_pages(self):
        # A page served in Simplified Chinese names this file (Desktop_App.language_web_font_css).
        for name in ('NotoSansSC-Regular.ttf', 'NotoSansSC-Bold.ttf'):
            with self.subTest(name=name):
                response, body = self.get(f'/fonts/desktop/noto/NotoSansSC/{name}')
                self.assertEqual(response.status, 200)
                self.assertTrue(response.getheader('Content-Type').startswith('font/ttf'))
                self.assertEqual(body, (SRC_DIR / 'resources' / 'fonts' / 'desktop' / 'noto' / 'NotoSansSC' / name)
                                 .read_bytes())

    def test_route_served_pages_get_a_policy_too(self):
        response, _body = self.get('/files/page.html')
        self.assertEqual(response.status, 200)
        script_src = directives(response.getheader('Content-Security-Policy'))['script-src']
        self.assertEqual(script_src, ["'self'", sha256_source('\nrun();\n')])

    def test_scripts_and_json_carry_no_policy(self):
        for path, content_type in (
            ('/files/app.js', 'application/javascript'),
            ('/files/data.json', 'application/json'),
        ):
            with self.subTest(path=path):
                response, _body = self.get(path)
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader('Content-Type'), f'{content_type}; charset=utf-8')
                self.assertIsNone(response.getheader('Content-Security-Policy'))


class RunningServerTestCase(unittest.TestCase):
    """A running server, whose routes a test adds to ``self.registry``, and a way to fetch from it."""

    def setUp(self):
        use_private_session_directory(self)
        viewer = FakeViewer()
        # A Viewer whose plugins have declared the bundled pages: their policy, theme and texts.
        self.registry = viewer.web_plugin_registry = register_bundled_pages(WebPluginRegistry(viewer))
        self.server = Web_Server.start_server(viewer, preferred_port=0)
        self.addCleanup(Web_Server.stop_server, self.server)

    def get(self, path):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_address[1], timeout=10)
        try:
            connection.request('GET', path)
            response = connection.getresponse()
            return response, response.read()
        finally:
            connection.close()

    def make_folder(self, files):
        """A temporary folder holding ``files``, a mapping of names (with folders) to bytes."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for name, content in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(content)
        return root


class ServedFileTypeTests(RunningServerTestCase):
    """The server serves web assets and structures, never the program's source.

    The routes the bundled backends register are here, but for the Agent's,
    whose folder holds model_card.json, the file with the user's API keys: a
    temporary folder stands in for it, and no test reads the real file.
    """

    SOURCE = b'# the program\n'
    LOCAL_NAME = re.compile(r'(?:src|href)="(/[^"#?]+)"')

    def setUp(self):
        super().setUp()
        self.files = self.make_folder({
            'page.html': b'<p>page</p>', 'app.js': b'run();', 'data.json': b'{}', 'model.pdb': b'ATOM',
            'x.py': self.SOURCE, 'y.PY': self.SOURCE, 'x.pyc': self.SOURCE, 'x.pyw': self.SOURCE,
            'x.pyd': self.SOURCE, 'sub/z.py': self.SOURCE, 'notes.txt': self.SOURCE, 'noext': self.SOURCE,
        })
        self.registry.register_static_route('files', '/files/', str(self.files))
        self.registry.register_static_route('meta', '/meta_resource/', str(SRC_DIR / 'resources' / 'meta'))
        self.registry.register_static_route('esmfold', '/esmfold/', str(SRC_DIR / 'resources' / 'esmfold'))
        self.structures = self.make_folder({'a.pdb': b'ATOM', 'a.residues.json': b'{"residues": []}'})
        self.registry.register_static_route('esmfold', '/structures/', str(self.structures))
        self.card = b'{"models": []}'
        agent = self.make_folder({'model_card.json': self.card})
        for name in ('marked.umd.js', 'attachments.js'):
            shutil.copy(SRC_DIR / 'resources' / 'agent' / name, agent)
        self.registry.register_static_route('agent', '/agent_resource/', str(agent))

    def assert_statuses(self, cases):
        for path, status in cases.items():
            with self.subTest(path=path):
                self.assertEqual(self.get(path)[0].status, status)

    def test_every_file_the_pages_name_is_served(self):
        for page in ('agent.html', 'meta.html', 'esmfold.html', 'tree.html'):
            names = self.LOCAL_NAME.findall(page_file(page).read_text(encoding='utf-8'))
            self.assertTrue(names, page)
            for name in names:
                with self.subTest(page=page, name=name):
                    response, body = self.get(name)
                    self.assertEqual(response.status, 200)
                    self.assertTrue(body)
                    self.assertNotIn('octet-stream', response.getheader('Content-Type'))

    def test_every_font_the_stylesheet_names_is_served(self):
        css = (SRC_DIR / 'resources' / 'fonts' / 'fonts.css').read_text(encoding='utf-8')
        names = re.findall(r'url\(([^)]+)\)', css)
        self.assertTrue(names)
        for name in names:
            with self.subTest(name=name):
                response, _body = self.get(f'/fonts/{name}')
                self.assertEqual((response.status, response.getheader('Content-Type')), (200, 'font/woff2; charset=utf-8'))

    def test_the_agent_page_still_reads_its_model_card(self):
        response, body = self.get('/agent_resource/model_card.json?v=1')
        self.assertEqual((response.status, response.getheader('Content-Type')),
                         (200, 'application/json; charset=utf-8'))
        self.assertEqual(body, self.card)

    def test_the_web_layers_python_sources_are_not_served(self):
        sources = sorted(path for path in PAGES.rglob('*') if path.suffix in ('.py', '.pyc'))
        self.assertGreater(len(sources), 8)
        names = ['/' + path.relative_to(PAGES).as_posix() for path in sources]
        names += ['/agent_backend.py', '/agent/agent_backend.py', '/Web_Server.py', '/Plugin_Manager.py',
                  '/agent/plugin.py', '/__init__.py']
        self.assert_statuses({name: 404 for name in names})

    def test_a_compiled_file_in_the_pages_folder_is_not_served(self):
        base = self.make_folder({
            'page.html': b'<p>page</p>', 'a.py': self.SOURCE, '__pycache__/a.cpython-313.pyc': self.SOURCE,
        })
        with mock.patch.object(Web_Server, 'BASE_DIR', str(base)):
            self.assert_statuses({'/page.html': 200, '/a.py': 404, '/__pycache__/a.cpython-313.pyc': 404})

    def test_the_bundled_resource_folders_serve_no_python(self):
        self.assert_statuses({
            '/esmfold/molstar.js': 200, '/esmfold/molstar.css': 200, '/meta_resource/tabulator.min.js': 200,
            '/esmfold/esmfold_worker.py': 404,
        })

    def test_a_route_serves_web_assets_and_structures(self):
        for name, content_type in (
            ('page.html', 'text/html'), ('app.js', 'application/javascript'), ('data.json', 'application/json'),
            ('model.pdb', 'chemical/x-pdb'),
        ):
            with self.subTest(name=name):
                response, body = self.get(f'/files/{name}')
                self.assertEqual((response.status, response.getheader('Content-Type')),
                                 (200, f'{content_type}; charset=utf-8'))
                self.assertTrue(body)

    def test_a_route_refuses_python_and_files_of_no_known_type(self):
        names = ('x.py', 'y.PY', 'x.pyc', 'x.pyw', 'x.pyd', 'sub/z.py', 'x.py.', 'notes.txt', 'noext')
        for name in names:
            with self.subTest(name=name):
                response, body = self.get(f'/files/{name}')
                self.assertEqual(response.status, 404)
                self.assertNotIn(self.SOURCE, body)

    def test_the_structures_route_serves_a_structure_and_its_residue_data(self):
        self.assert_statuses({'/structures/a.pdb': 200, '/structures/a.residues.json': 200, '/structures/b.pdb': 404})

    def test_a_query_string_changes_no_answer(self):
        self.assert_statuses({
            '/agent_backend.py?x=1': 404, '/agent/agent_backend.py?x=1': 404, '/agent/plugin.py?v=1': 404,
            '/files/x.py?x=1': 404, '/files/page.html?v=1': 200, '/page_text.js?v=1': 200, '/esmfold/molstar.js?v=1': 200,
        })


class FoldViewPolicyTests(RunningServerTestCase):
    """Only the Fold View page that ships with the Viewer gets the policy Mol* needs, not a page of its name."""

    PAGE = b'<html><head><script>run();</script></head><body></body></html>'

    def policy(self, path):
        response, _body = self.get(path)
        self.assertEqual(response.status, 200, path)
        return directives(response.getheader('Content-Security-Policy'))

    def test_the_fold_view_page_gets_the_policy_mol_star_needs(self):
        spellings = ['/esmfold.html', '/esmfold.html?x=1', '/esmfold.html?', '/./esmfold.html',
                     '/plugins/../esmfold.html']
        if os.name == 'nt':
            spellings.append('/ESMFOLD.HTML')  # the same file, in a case-insensitive file system
        for path in spellings:
            with self.subTest(path=path):
                policy = self.policy(path)
                self.assertIn("'unsafe-eval'", policy['script-src'])
                self.assertEqual(policy['connect-src'], ["'self'", 'https:', 'data:'])

    def test_a_page_of_that_name_under_a_route_gets_the_base_policy(self):
        files = self.make_folder({
            'esmfold.html': self.PAGE, 'sub/esmfold.html': self.PAGE,
            'copy/esmfold.html': page_file('esmfold.html').read_bytes(),
        })
        self.registry.register_static_route('files', '/files/', str(files))
        for name in ('esmfold.html', 'sub/esmfold.html', 'copy/esmfold.html'):
            for query in ('', '?x=1'):
                with self.subTest(name=name, query=query):
                    policy = self.policy(f'/files/{name}{query}')
                    self.assertNotIn("'unsafe-eval'", policy['script-src'])
                    self.assertEqual(policy['connect-src'], ["'self'"])

    def test_a_page_of_that_name_in_another_pages_folder_gets_the_base_policy(self):
        base = self.make_folder({'esmfold.html': self.PAGE})
        with mock.patch.object(Web_Server, 'BASE_DIR', str(base)):
            for path in ('/esmfold.html', '/esmfold.html?x=1'):
                with self.subTest(path=path):
                    policy = self.policy(path)
                    self.assertNotIn("'unsafe-eval'", policy['script-src'])
                    self.assertEqual(policy['connect-src'], ["'self'"])


class ConcurrentWebServerTests(unittest.TestCase):
    def setUp(self):
        use_private_session_directory(self)

    def _close_server(self, server):
        Web_Server.stop_server(server)

    def test_server_uses_requested_available_port(self):
        server = Web_Server.start_server(SimpleNamespace(), preferred_port=0)
        self.addCleanup(self._close_server, server)
        self.assertGreater(server.server_address[1], 0)

    def test_occupied_preferred_port_falls_back_to_free_port(self):
        occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        occupied.bind(("localhost", 0))
        occupied.listen(1)
        self.addCleanup(occupied.close)
        occupied_port = occupied.getsockname()[1]

        server = Web_Server.start_server(SimpleNamespace(), preferred_port=occupied_port)
        self.addCleanup(self._close_server, server)
        self.assertNotEqual(server.server_address[1], occupied_port)
        self.assertGreater(server.server_address[1], 0)

    def test_two_viewer_servers_never_share_the_preferred_port(self):
        first = Web_Server.start_server(SimpleNamespace(), preferred_port=0)
        self.addCleanup(self._close_server, first)
        preferred_port = first.server_address[1]

        second = Web_Server.start_server(SimpleNamespace(), preferred_port=preferred_port)
        self.addCleanup(self._close_server, second)

        self.assertEqual(first.server_address[1], preferred_port)
        self.assertNotEqual(second.server_address[1], preferred_port)
        for server in (first, second):
            with urllib.request.urlopen(
                f"http://127.0.0.1:{server.server_address[1]}/meta.html",
                timeout=2,
            ) as response:
                self.assertEqual(response.status, 200)

    def test_stop_is_idempotent_and_ensure_replaces_stopped_server(self):
        viewer = SimpleNamespace()
        first = Web_Server.start_server(viewer, preferred_port=0)
        first_port = first.server_address[1]
        self.assertTrue(Web_Server.is_running(first))

        Web_Server.stop_server(first)
        Web_Server.stop_server(first)
        self.assertFalse(Web_Server.is_running(first))
        with self.assertRaises(OSError):
            socket.create_connection((Web_Server.LOOPBACK_HOST, first_port), timeout=0.2)

        replacement = Web_Server.ensure_server(
            viewer, first, preferred_port=first_port
        )
        self.addCleanup(self._close_server, replacement)
        self.assertIsNot(replacement, first)
        self.assertEqual(replacement.inspection_session_id, first.inspection_session_id)
        self.assertTrue(Web_Server.is_running(replacement))

    def test_platform_address_reuse_policy(self):
        windows_server = SimpleNamespace(
            allow_reuse_address=True,
            socket=mock.Mock(),
        )
        with mock.patch.object(
            Web_Server.socket,
            "SO_EXCLUSIVEADDRUSE",
            12345,
            create=True,
        ):
            Web_Server._configure_address_reuse(
                windows_server,
                platform_name="nt",
            )
        self.assertFalse(windows_server.allow_reuse_address)
        windows_server.socket.setsockopt.assert_called_once_with(
            socket.SOL_SOCKET,
            12345,
            1,
        )

        posix_server = SimpleNamespace(
            allow_reuse_address=False,
            socket=mock.Mock(),
        )
        Web_Server._configure_address_reuse(
            posix_server,
            platform_name="posix",
        )
        self.assertTrue(posix_server.allow_reuse_address)
        posix_server.socket.setsockopt.assert_not_called()


class PluginRoutesAndEventClientsTests(unittest.TestCase):
    def setUp(self):
        use_private_session_directory(self)

    def test_server_uses_the_preconfigured_registry_route_mapping(self):
        viewer = FakeViewer()
        registry = WebPluginRegistry(viewer)
        viewer.web_plugin_registry = registry
        registry.register_static_route("alpha", "/alpha/", ".")
        server = Web_Server.start_server(viewer, preferred_port=0)
        self.addCleanup(Web_Server.stop_server, server)

        self.assertIs(server.static_routes, registry.static_routes)
        self.assertIn("/alpha/", server.static_routes)
        self.assertIn("/fonts/", server.static_routes)

    def test_server_tracks_named_event_clients_independently(self):
        viewer = FakeViewer()
        registry = WebPluginRegistry(viewer)
        viewer.web_plugin_registry = registry
        server = Web_Server.start_server(viewer, preferred_port=0)
        self.addCleanup(Web_Server.stop_server, server)
        meta_queue = Queue()
        esmfold_queue = Queue()
        viewer._web_ui_pending_opens = {"esmfold": float("inf")}

        server.register_event_queue(meta_queue, "meta")
        server.register_event_queue(esmfold_queue, "esmfold")
        self.assertTrue(server.has_event_client("meta"))
        self.assertTrue(server.has_event_client("esmfold"))
        self.assertNotIn("esmfold", viewer._web_ui_pending_opens)

        server.unregister_event_queue(esmfold_queue, "esmfold")
        self.assertTrue(server.has_event_client("meta"))
        self.assertFalse(server.has_event_client("esmfold"))
        server.unregister_event_queue(meta_queue, "meta")

    def test_event_client_url_labels_are_validated(self):
        self.assertEqual(
            Web_Server.event_client_from_path("/api/events?client=ESMFold"),
            "esmfold",
        )
        self.assertIsNone(Web_Server.event_client_from_path("/api/events"))
        self.assertIsNone(
            Web_Server.event_client_from_path("/api/events?client=esmfold%2Fother")
        )

    def test_named_sse_request_registers_and_releases_client(self):
        viewer = FakeViewer()
        registry = WebPluginRegistry(viewer)
        viewer.web_plugin_registry = registry
        server = Web_Server.start_server(viewer, preferred_port=0)
        self.addCleanup(Web_Server.stop_server, server)
        # Not localhost: Windows tries ::1 first, and the refused attempt
        # there costs about a second.
        url = (
            f"http://127.0.0.1:{server.server_address[1]}"
            "/api/events?client=esmfold"
        )

        response = urllib.request.urlopen(url, timeout=2)
        try:
            deadline = time.monotonic() + 10
            while not server.has_event_client("esmfold") and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(server.has_event_client("esmfold"))
        finally:
            response.close()

        # The server notices the closed stream when a keep-alive write fails;
        # it writes one every second.
        deadline = time.monotonic() + 10
        while server.has_event_client("esmfold") and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(server.has_event_client("esmfold"))

    def test_bundled_pages_identify_their_event_streams(self):
        descriptors, diagnostics = discover_web_plugins(str(PAGES))
        self.assertEqual(diagnostics, [])
        pages = [page for descriptor in descriptors for page in descriptor.pages]
        self.assertTrue(pages)
        script_src = re.compile(r'<script\b[^>]*\ssrc\s*=\s*"([^"]+)"', re.IGNORECASE)
        for page in pages:
            with self.subTest(page=page.path, client=page.client):
                html_path, forbidden = Web_Server.resolve_web_file(str(PAGES), page.path.lstrip("/"))
                self.assertFalse(forbidden, page.path)
                self.assertTrue(html_path and Path(html_path).is_file(), page.path)
                html = Path(html_path).read_text(encoding="utf-8")
                sources = [html]
                for address in script_src.findall(html):
                    if "://" in address:
                        continue
                    rel = address.split("?", 1)[0].lstrip("/")
                    script_path, script_forbidden = Web_Server.resolve_web_file(str(PAGES), rel)
                    if not script_forbidden and script_path and Path(script_path).is_file():
                        sources.append(Path(script_path).read_text(encoding="utf-8"))
                self.assertIn(f"/api/events?client={page.client}", "".join(sources))


class StaticRouteContainmentTests(unittest.TestCase):
    """No request path reaches a file outside a static route's directory.

    The routes serve the user's cache (/structures/) and the agent's
    model_card.json, which holds API keys (/agent_resource/). Paths go out
    exactly as written here: http.client neither normalizes nor quotes them.
    """

    SECRET = b'secret outside the route directory'

    def setUp(self):
        use_private_session_directory(self)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        files = root / 'files'
        files.mkdir()
        (files / 'ok.js').write_bytes(b'served')
        # ESMFold keeps leading dots in names: the node "..x" folds into ..x.pdb.
        (files / '..x.pdb').write_bytes(b'structure')
        self.secret = root / 'secret.txt'
        self.secret.write_bytes(self.SECRET)
        # A sibling file and folder whose names extend the route directory's
        # name, so their paths start with its path.
        (root / 'files_secret.txt').write_bytes(self.SECRET)
        (root / 'files-private').mkdir()
        (root / 'files-private' / 'key.txt').write_bytes(self.SECRET)
        viewer = SimpleNamespace()
        viewer.web_plugin_registry = WebPluginRegistry(viewer)
        viewer.web_plugin_registry.register_static_route('files', '/files/', str(files))
        self.server = Web_Server.start_server(viewer, preferred_port=0)
        self.addCleanup(Web_Server.stop_server, self.server)

    def get(self, path):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_address[1], timeout=10)
        try:
            connection.request('GET', path)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def assert_replies(self, cases, withheld):
        for path, status in cases.items():
            with self.subTest(path=path):
                reply_status, body = self.get(path)
                self.assertNotIn(withheld, body)
                self.assertEqual(reply_status, status)

    def make_link(self, link, target, junction=False):
        """Point ``link`` at ``target``; it is removed before the fixture folder.

        Windows lets only administrators and Developer Mode create symbolic
        links, so the test is skipped without that privilege. Junctions need
        none.
        """
        if junction:
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        else:
            try:
                os.symlink(target, link, target_is_directory=target.is_dir())
            except OSError as error:
                self.skipTest(f'this account cannot create symbolic links: {error}')
        # On Windows rmdir removes a folder link or junction, never its target.
        self.addCleanup(os.rmdir if os.name == 'nt' and target.is_dir() else os.unlink, link)

    def test_route_serves_files_inside_its_directory(self):
        self.assertEqual(self.get('/files/ok.js'), (200, b'served'))

    def test_names_that_only_start_with_two_dots_are_served(self):
        # Only a whole ".." component climbs out of the directory.
        self.assertEqual(self.get('/files/..x.pdb'), (200, b'structure'))

    def test_relative_escapes_are_refused(self):
        cases = {
            '/files/../secret.txt': 403,
            # On POSIX a backslash is an ordinary filename character.
            '/files/..\\secret.txt': 403 if os.name == 'nt' else 404,
            '/files/../files_secret.txt': 403,
            '/files/../files-private/key.txt': 403,
        }
        if os.name == 'nt':
            drive = os.path.splitdrive(str(self.secret))[0]
            cases.update({
                # Drive-relative: os.path.join resolves these against the
                # route directory, so they name files beside it.
                '/files/' + drive + '../secret.txt': 403,
                '/files/' + drive + '../files_secret.txt': 403,
                # A drive is refused even where the join would stay inside.
                '/files/' + drive + 'secret.txt': 403,
            })
        self.assert_replies(cases, self.SECRET)

    def test_absolute_and_rooted_paths_are_refused(self):
        root = str(self.secret.parent)
        if not root.isascii() or ' ' in root:
            self.skipTest('http.client cannot send this temporary path unquoted')
        cases = {}
        for name in ('secret.txt', 'files_secret.txt', 'files-private/key.txt'):
            path = os.path.join(root, *name.split('/'))
            # Rooted without a drive, which Python 3.13's ntpath.isabs no
            # longer counts as absolute.
            rooted = os.path.splitdrive(path)[1]
            cases['/files/' + path.replace(os.sep, '/')] = 403
            cases['/files/' + rooted.replace(os.sep, '/')] = 403
            # On POSIX a backslash is an ordinary filename character.
            cases['/files/' + rooted.replace(os.sep, '\\')] = 403 if os.name == 'nt' else 404
        self.assert_replies(cases, self.SECRET)

    @unittest.skipUnless(os.name == 'nt', 'Windows device names')
    def test_device_names_are_refused(self):
        # Windows opens NUL in any folder as the \\.\nul device, which lies on
        # no drive.
        self.assert_replies({'/files/nul': 403, '/files/sub/NUL': 403}, self.SECRET)

    def test_links_out_of_the_directory_are_refused(self):
        root = self.secret.parent
        self.make_link(root / 'files' / 'file-link.txt', root / 'files_secret.txt')
        self.make_link(root / 'files' / 'folder-link', root / 'files-private')
        self.assert_replies({
            '/files/file-link.txt': 403,
            '/files/folder-link/key.txt': 403,
        }, self.SECRET)

    @unittest.skipUnless(os.name == 'nt', 'Windows junctions')
    def test_junctions_out_of_the_directory_are_refused(self):
        root = self.secret.parent
        self.make_link(root / 'files' / 'junction', root / 'files-private', junction=True)
        self.assert_replies({'/files/junction/key.txt': 403}, self.SECRET)

    def test_a_route_directory_reached_through_a_link_is_served(self):
        # Such as a cache folder moved to another drive and linked back.
        root = self.secret.parent
        self.make_link(root / 'linked', root / 'files', junction=os.name == 'nt')
        self.server.static_routes['/linked/'] = str(root / 'linked')
        self.assertEqual(self.get('/linked/ok.js'), (200, b'served'))

    def test_links_that_stay_inside_the_directory_are_served(self):
        files = self.secret.parent / 'files'
        self.make_link(files / 'alias.js', files / 'ok.js')
        self.assertEqual(self.get('/files/alias.js'), (200, b'served'))

    def test_names_are_not_percent_decoded(self):
        # %2e%2e is looked up as a literal name inside the route directory.
        self.assert_replies({'/files/%2e%2e/secret.txt': 404, '/files/': 404}, self.SECRET)

    def test_bundled_pages_route_stays_inside_web_ui(self):
        config = (SRC_DIR / 'EMAPSSN_Config.py').read_bytes()[:400]
        self.assert_replies({
            '/../EMAPSSN_Config.py': 403,
            # On POSIX a backslash is an ordinary filename character.
            '/\\..\\EMAPSSN_Config.py': 403 if os.name == 'nt' else 404,
        }, config)

    def test_bundled_pages_route_applies_the_same_rules(self):
        # Serve the bundled pages from the route directory, beside which the
        # secrets lie.
        root = self.secret.parent
        drive, rooted = os.path.splitdrive(str(root))
        cases = {
            '/ok.js': 200,
            '/..x.pdb': 200,
            '/../files_secret.txt': 403,
        }
        if os.name == 'nt':
            cases.update({
                '/' + drive + '../files_secret.txt': 403,
                '/' + drive + '../files-private/key.txt': 403,
            })
            if rooted.isascii() and ' ' not in rooted:
                # In backslashes: http.server collapses a leading "//".
                cases.update({
                    '/' + rooted + '\\files_secret.txt': 403,
                    '/' + rooted + '\\files-private\\key.txt': 403,
                })
        with mock.patch.object(Web_Server, 'BASE_DIR', str(root / 'files')):
            self.assert_replies(cases, self.SECRET)


if __name__ == '__main__':
    unittest.main()
