# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The Viewer's Agent, Meta Data and Fold View pages in the Viewer's theme colour.

Each page sets its own values of the properties that take the theme colour
(desktop.Studio_Theme.WEB_PAGE_PROPERTIES), which are Purple's, and the
Viewer's web server ends the page's head with the theme colour's
(web_ui.Web_Server.page_in_theme_color), in any language; in high contrast
mode those carry the darker greys, and the page's <html> is marked
data-contrast="high" for the page's own few rules. The Fold View page
draws Mol*'s canvas inside the same Studio look; Mol*'s own panels, which
the Advanced view shows, keep Mol*'s look.
"""

import http.client
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for folder in (SRC, ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from http.server import ThreadingHTTPServer  # noqa: E402

from PySide6.QtWidgets import QApplication  # noqa: E402

from desktop.Desktop_App import install_translations  # noqa: E402
from desktop.Studio_Theme import (  # noqa: E402
    DEFAULT_THEME_COLOR,
    HIGH_CONTRAST_SHADES,
    WEB_PAGE_PROPERTIES,
    set_theme_color,
    web_page_properties,
    web_theme_css,
)
from web_ui.Web_Server import MIME_TYPES, WebServerHandler, content_security_policy, page_in_theme_color  # noqa: E402
from tests.translation_fixtures import pseudo_language  # noqa: E402

PAGES = SRC / "web_ui"
THEMED = ("agent.html", "meta.html", "esmfold.html", "tree.html")
DECLARATION = re.compile(r"^\s*(--[a-z0-9-]+)\s*:\s*(.*?);\s*$", re.MULTILINE)


def page_file(name):
    plugin = Path(name).stem.split("_", 1)[0]
    return PAGES / plugin / name


class PageHandler(WebServerHandler):
    """Serves the bundled pages through the Viewer's own serve_file."""

    def do_GET(self):
        name = self.path.lstrip("/")
        if name not in THEMED:
            self.send_error(404)
            return
        file = page_file(name)
        self.serve_file(str(file), MIME_TYPES[file.suffix])


def declared(page, selector):
    """The custom properties the page's own block for selector declares, with their values."""
    source = page_file(page).read_text(encoding="utf-8")
    start = source.index(selector + " {")
    return dict(DECLARATION.findall(source[start:source.index("}", start)]))


class ServedPageThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), PageHandler)
        self.server.viewer = SimpleNamespace()
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        # Isolate app_settings.json so local APPEARANCE_MODE never leaks into tests.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings_path = Path(folder.name) / "app_settings.json"
        env_patch = mock.patch.dict(os.environ, {"SSN_APP_SETTINGS_PATH": str(self.settings_path)})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        # A colour other than the pages' own, Purple.
        set_theme_color("teal")
        self.addCleanup(set_theme_color, DEFAULT_THEME_COLOR)

    def get(self, page):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            connection.request("GET", f"/{page}")
            response = connection.getresponse()
            return response, response.read()
        finally:
            connection.close()

    def assert_themed(self, page):
        response, body = self.get(page)
        self.assertEqual(response.status, 200)
        shown = body.decode("utf-8")
        head, end, _ = shown.partition("</head>")
        styles = f"<style>\n{web_theme_css('teal')}\n</style>\n"
        self.assertTrue(end and head.endswith(styles), head[-300:])
        self.assertEqual(shown.count(web_theme_css("teal")), 1)
        self.assertEqual(response.getheader("Content-Security-Policy"), content_security_policy(str(page_file(page)), body))
        return body

    def test_the_pages_end_their_head_with_the_theme_colour(self):
        for page in THEMED:
            with self.subTest(page=page):
                body = self.assert_themed(page)
                self.assertIn(b'<html lang="', body)
                self.assertNotIn(b"<html data-contrast", body)
                # An inline style leaves the policy as the page's own bytes have it.
                self.assertEqual(content_security_policy(str(page_file(page)), body),
                                 content_security_policy(str(page_file(page)), page_file(page).read_bytes()))

    def test_in_high_contrast_mode_the_pages_are_marked_and_take_the_darker_greys(self):
        set_theme_color("teal", high_contrast=True)
        self.addCleanup(set_theme_color, DEFAULT_THEME_COLOR, high_contrast=False)
        for page in THEMED:
            with self.subTest(page=page):
                shown = self.assert_themed(page).decode("utf-8")
                self.assertEqual(len(re.findall(r'<html data-contrast="high" lang="[^"]+">', shown)), 1)
                head = shown.partition("</head>")[0]
                self.assertIn(f"--field-border: {HIGH_CONTRAST_SHADES['light']['field_border']};", head)
                self.assertIn(f"--field-border: {HIGH_CONTRAST_SHADES['dark_page']['field_border']};", head)

    def test_a_page_in_another_language_takes_the_theme_colour_too(self):
        for language in ("pseudo", "zh_CN"):
            with self.subTest(language=language):
                if language == "pseudo":
                    pseudo_language(self, self.app)
                else:
                    install_translations(self.app, language)
                    self.addCleanup(install_translations, self.app, None)
                for page in THEMED:
                    with self.subTest(page=page):
                        self.assertNotEqual(self.assert_themed(page), page_file(page).read_bytes())

    def test_the_fold_view_page_keeps_its_script_policy_with_the_theme_colour(self):
        # Its additions for Mol* (compiling code, public servers) stay on, and
        # the styles the server adds change no inline script's hash.
        body = self.assert_themed("esmfold.html")
        policy = content_security_policy(str(page_file("esmfold.html")), body)
        self.assertIn("'unsafe-eval'", policy)
        self.assertEqual(policy, content_security_policy(str(page_file("esmfold.html")), page_file("esmfold.html").read_bytes()))

    def test_only_the_viewers_own_pages_take_it(self):
        page = b"<html><head><style>p {}</style></head><body></body></html>"
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(page_in_theme_color(os.path.join(folder, "agent.html"), page), page)
        script = SRC / "resources" / "agent" / "attachments.js"
        self.assertEqual(page_in_theme_color(str(script), script.read_bytes()), script.read_bytes())
        for name in THEMED:
            self.assertIn(web_theme_css(), page_in_theme_color(str(page_file(name)), page).decode("utf-8"))
        # Mol*'s own style sheets and the page's scripts come as they are.
        for name in ("esmfold_shell.js", "esmfold_layers.js"):
            self.assertEqual(page_in_theme_color(str(page_file(name)), b"x"), b"x")

    def test_appearance_mode_seeds_default_theme_meta_only_when_forced(self):
        # Default "system" emits no seed meta tag so pages follow prefers-color-scheme.
        for page in THEMED:
            with self.subTest(mode="system", page=page):
                shown = self.assert_themed(page).decode("utf-8")
                self.assertNotIn("ssn-default-theme", shown.partition("<script>")[0])

        # Forced "dark" or "light" injects <meta name="ssn-default-theme"> at the top of <head>
        # before the early theme script, preserving </head> styles and CSP hashes.
        for mode in ("dark", "light"):
            self.settings_path.write_text(json.dumps({"APPEARANCE_MODE": mode}), encoding="utf-8")
            tag = f'<meta name="ssn-default-theme" content="{mode}">'
            for page in THEMED:
                with self.subTest(mode=mode, page=page):
                    body = self.assert_themed(page)
                    shown = body.decode("utf-8")
                    head = shown.partition("</head>")[0]
                    self.assertIn(tag, head)
                    # Seed appears before the inline head script so the script reads it before first paint.
                    self.assertLess(head.index(tag), head.index("<script>"))
                    # CSP stays identical to the static file's (no inline script added or altered).
                    self.assertEqual(
                        content_security_policy(str(page_file(page)), body),
                        content_security_policy(str(page_file(page)), page_file(page).read_bytes()),
                    )
            # Non-themed files remain untouched even when forced.
            script = SRC / "resources" / "agent" / "attachments.js"
            self.assertEqual(page_in_theme_color(str(script), script.read_bytes()), script.read_bytes())

    def test_every_themed_page_reads_the_default_theme_seed_before_prefers_color_scheme(self):
        for page in THEMED:
            source = page_file(page).read_text(encoding="utf-8")
            head = source.partition("</head>")[0]
            with self.subTest(page=page):
                self.assertIn('localStorage.getItem("ssn_theme")', head)
                self.assertIn('meta[name="ssn-default-theme"]', head)
                self.assertIn("(prefers-color-scheme: dark)", head)
                self.assertLess(
                    head.index('localStorage.getItem("ssn_theme")'),
                    head.index('meta[name="ssn-default-theme"]'),
                )
                self.assertLess(
                    head.index('meta[name="ssn-default-theme"]'),
                    head.index("(prefers-color-scheme: dark)"),
                )
        for script_path in (
            PAGES / "agent" / "agent.html",
            PAGES / "meta" / "meta.html",
            PAGES / "esmfold" / "esmfold_shell.js",
            PAGES / "tree" / "tree_session.js",
        ):
            with self.subTest(script=script_path.name):
                self.assertIn('meta[name="ssn-default-theme"]', script_path.read_text(encoding="utf-8"))


class PageFallbackTests(unittest.TestCase):
    """A page looks the same whether or not the server adds the theme colour's styles."""

    BLOCKS = ((":root", False), ('[data-theme="dark"]', True))

    def test_the_pages_own_values_are_purples(self):
        for page in THEMED:
            source = page_file(page).read_text(encoding="utf-8")
            used = set(re.findall(r"var\((--[a-z0-9-]+)", source))
            for selector, dark in self.BLOCKS:
                with self.subTest(page=page, block=selector):
                    purple = web_page_properties("purple", dark=dark)
                    own = {name: value for name, value in declared(page, selector).items() if name in purple}
                    self.assertTrue(own)
                    self.assertEqual(own, {name: purple[name] for name in own})
                    # Each theme property the page draws with has a value of its own.
                    self.assertEqual(sorted(used & set(purple) - set(own)), [])

    def test_every_theme_property_is_one_a_page_declares(self):
        properties = {entry[0] for entry in WEB_PAGE_PROPERTIES}
        for selector, _dark in self.BLOCKS:
            with self.subTest(block=selector):
                pages = set().union(*(declared(page, selector) for page in THEMED))
                self.assertEqual(sorted(properties - pages), [])


class PageHighContrastTests(unittest.TestCase):
    """Each page darkens its own red in high contrast mode, as the windows do; dark mode keeps its own."""

    RULE = ':root[data-contrast="high"]:not([data-theme="dark"]) {'

    def test_each_page_darkens_its_own_red(self):
        for page in THEMED:
            source = page_file(page).read_text(encoding="utf-8")
            with self.subTest(page=page):
                self.assertEqual(source.count(self.RULE), 1)
                start = source.index(self.RULE) + len(self.RULE)
                block = dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", source[start:source.index("}", start)]))
                self.assertEqual(block["--danger"], HIGH_CONTRAST_SHADES["light"]["danger"])


class PageSizeTests(unittest.TestCase):
    """The pages give their sizes in px, as Apple's and GitHub's sites do, and grow with the
    browser's zoom. With their text in rem and the rest in px, a larger browser text size grew
    the text but not the boxes, gaps and icons around it."""

    def test_no_page_sizes_anything_by_the_browsers_text_size(self):
        for page in THEMED:
            with self.subTest(page=page):
                self.assertEqual(re.findall(r"\d*\.?\d+rem\b", page_file(page).read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()
