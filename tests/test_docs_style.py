# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The documentation pages' shared look: docs/assets/docs.css and docs.js.

The stylesheet holds the Studio colours of the desktop windows and the Viewer's
web pages, copied (a static page can't import them), so these tests keep the
copies equal to desktop.Studio_Theme and to agent.html. The pages themselves must
link the shared files and stay self-contained: nothing from src/ but the font a
translation draws in, nothing online. The pages are the English ones in docs/ and the
translations in the language folders, src/resources/languages/<code>/docs/.
"""
import atexit
import os
from pathlib import Path
import re
import sys
import time
import unittest

os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for folder in (SRC, SRC / "resources" / "languages", ROOT / "docs" / "assets"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer, QUrl  # noqa: E402
from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from desktop.Studio_Theme import LUCIDE_DIR, theme_tokens, web_page_properties  # noqa: E402

DOCS = ROOT / "docs"
LANGUAGES = SRC / "resources" / "languages"
STYLESHEET = DOCS / "assets" / "docs.css"
SCRIPT = DOCS / "assets" / "docs.js"
# Pages by their address from the project folder. The Chinese ones live in the language's folder.
CHINESE_DOCS = "src/resources/languages/zh_CN/docs/"
PAGES = (
    "docs/quickstart.html", "docs/list_of_commands.html",
    CHINESE_DOCS + "quickstart.html", CHINESE_DOCS + "list_of_commands.html",
)
DECLARATION = re.compile(r"^\s*(--[a-z0-9-]+)\s*:\s*(.*?);\s*$", re.MULTILINE)

# The custom properties the pages' CSS reads from Studio_Theme.web_page_properties.
STUDIO_PROPERTIES = (
    "--bg-main", "--bg-card", "--bg-muted", "--bg-inset", "--border-color", "--field-border",
    "--field-border-hover", "--text-primary", "--text-soft", "--text-secondary", "--text-subtle",
    "--text-disabled", "--input-bg", "--primary", "--primary-hover", "--primary-pressed",
    "--primary-text", "--accent", "--accent-soft", "--selection", "--text-badge-bg",
    "--text-badge-border", "--text-badge-text", "--code-bg", "--code-border", "--code-text",
    "--code-inline-bg", "--code-inline-text", "--scroll", "--scroll-hover", "--select-chevron",
)
# The same names in Studio_Theme.TOKENS (the windows are light only): custom property -> token.
STUDIO_LIGHT_TOKENS = {
    "--track": "track",
    "--tint": "tint",
    "--tint-hover": "tint_hover",
    "--separator": "separator",
}
# What the Viewer's own pages (agent.html) hold the same way: the status colours and shapes.
PAGE_OWN_PROPERTIES = (
    "--success", "--success-soft", "--warning", "--warning-soft", "--danger", "--danger-soft",
    "--danger-border", "--shadow-card", "--shadow-control",
)
PAGE_OWN_ROOT_ONLY = ("--radius", "--radius-card")


def stylesheet_block(source, selector):
    """The custom properties of the stylesheet's (first) block for selector, by name."""
    start = source.index(selector + " {")
    return dict(DECLARATION.findall(source[start:source.index("\n}", start)]))


def page_block(page, selector):
    plugin = Path(page).stem.split("_", 1)[0]
    source = (ROOT / "src" / "web_ui" / plugin / page).read_text(encoding="utf-8")
    start = source.index(selector + " {")
    return dict(DECLARATION.findall(source[start:source.index("}", start)]))


def read(path):
    return Path(path).read_text(encoding="utf-8")


def prefix(page):
    """How a page reaches docs/'s own files: from docs/ itself, or from a language's folder of translations."""
    return "../../../../../docs/" if page.startswith("src/") else ""


def page_name(page):
    """The page's own name, such as quickstart.html."""
    return page.rsplit("/", 1)[1]


class StyleSheetColourTests(unittest.TestCase):
    BLOCKS = ((":root", False), ('[data-theme="dark"]', True))

    def test_the_studio_colours_are_the_default_theme_colours(self):
        source = read(STYLESHEET)
        for selector, dark in self.BLOCKS:
            with self.subTest(block=selector):
                own = stylesheet_block(source, selector)
                studio = web_page_properties("purple", dark=dark)
                for name in STUDIO_PROPERTIES:
                    self.assertIn(name, own, name)
                    self.assertEqual(own[name], studio[name], name)

    def test_the_tab_bar_tint_and_separator_are_the_windows(self):
        own = stylesheet_block(read(STYLESHEET), ":root")
        tokens = theme_tokens("purple")
        for name, token in STUDIO_LIGHT_TOKENS.items():
            with self.subTest(name=name):
                self.assertEqual(own[name], tokens[token])
        dark = stylesheet_block(read(STYLESHEET), '[data-theme="dark"]')
        for name in STUDIO_LIGHT_TOKENS:
            self.assertIn(name, dark)

    def test_the_status_colours_are_the_viewer_pages(self):
        source = read(STYLESHEET)
        for selector, dark in self.BLOCKS:
            with self.subTest(block=selector):
                own = stylesheet_block(source, selector)
                page = page_block("agent.html", selector)
                names = PAGE_OWN_PROPERTIES + (() if dark else PAGE_OWN_ROOT_ONLY)
                for name in names:
                    self.assertEqual(own[name], page[name], name)

    def test_the_theme_colour_and_the_status_colours_come_in_both_modes(self):
        light = stylesheet_block(read(STYLESHEET), ":root")
        dark = stylesheet_block(read(STYLESHEET), '[data-theme="dark"]')
        # Only what the light block has, besides sizes and fonts, may be missing from dark.
        shared_only_in_light = {"--radius", "--radius-card", "--font-family", "--font-mono",
                                "--topbar-height", "--sidebar-width", "--strong"}
        self.assertEqual(sorted(set(light) - set(dark) - shared_only_in_light), [])

    def test_every_colour_the_rules_read_is_declared(self):
        source = read(STYLESHEET)
        declared = set(stylesheet_block(source, ":root")) | {"--icon-copy"}
        used = set(re.findall(r"var\((--[a-z0-9-]+)", source))
        self.assertEqual(sorted(used - declared), [])

    def test_only_the_weights_the_windows_use_are_set(self):
        # The bundled language fonts have no Medium face, so 500 would draw as bold.
        source = read(STYLESHEET)
        weights = set(re.findall(r"font-weight:\s*([^;]+);", source))
        self.assertEqual(weights, {"400", "var(--strong)"})
        self.assertEqual(stylesheet_block(source, ":root")["--strong"], "600")

    def test_the_chinese_pages_strong_weight_is_the_weight_of_their_fonts_bold_face(self):
        source = read(STYLESHEET)
        rule = re.search(r":root:lang\(zh-CN\)\s*\{\s*--strong:\s*(\d+);\s*\}", source)
        self.assertIsNotNone(rule)
        # The language font's two faces are the weights 400 and 700, as language.css declares them
        # (language_web_font_css gives the Viewer's pages the same two), so strong text is its Bold.
        faces = read(LANGUAGES / "zh_CN" / "docs" / "language.css")
        self.assertEqual(re.findall(r"font-weight: (\d+);", faces), ["400", rule.group(1)])
        self.assertEqual(rule.group(1), "700")

    def test_the_fonts_are_the_vendored_noto_sets(self):
        source = read(STYLESHEET)
        self.assertIn("--font-family: 'Noto Sans'", source)
        self.assertIn("--font-mono: 'Noto Sans Mono'", source)
        # The stacks name the language family right after the core one, as the Viewer's pages do, so
        # a translation's language.css (utilities/Language_Packs.web_font_css) needs no other rule.
        from utilities.Language_Packs import WEB_LANGUAGE_FAMILY

        self.assertIn(f"--font-family: 'Noto Sans', '{WEB_LANGUAGE_FAMILY}'", source)
        self.assertIn(f"--font-mono: 'Noto Sans Mono', '{WEB_LANGUAGE_FAMILY}'", source)
        for name in ("Inter", "Fira Code", "fonts.googleapis.com", "fonts.gstatic.com"):
            self.assertNotIn(name, source)


class PageTests(unittest.TestCase):
    EXTERNAL = re.compile(r"""(?:src|href|action)\s*=\s*["']?\s*(?:https?:)?//|url\(\s*["']?\s*(?:https?:)?//|@import""", re.I)
    TAB = re.compile(r'<(a|span) class="tab"([^>]*)>([^<]+)</\1>')

    def pages(self):
        for name in PAGES:
            yield name, read(ROOT / name)

    def test_each_page_links_the_shared_style_and_script_and_has_none_of_its_own(self):
        for name, html in self.pages():
            with self.subTest(page=name):
                up = prefix(name)
                self.assertIn(f'<link href="{up}fonts/fonts.css" rel="stylesheet">', html)
                self.assertIn(f'<link href="{up}assets/docs.css" rel="stylesheet">', html)
                self.assertIn(f'<script src="{up}assets/docs.js"></script>', html)
                # A translation also links its language's font, made from its language.json.
                self.assertEqual('<link href="language.css" rel="stylesheet">' in html, name.startswith("src/"))
                self.assertNotIn("<style", html)
                # The theme and its remembered choice are the shared script's.
                self.assertNotIn("localStorage", html)
                self.assertNotIn("setTheme", html)
                self.assertIn('name="viewport"', html)
                self.assertEqual(len(re.findall(r'<meta name="theme-color"', html)), 2)

    def test_the_pages_are_self_contained_and_offline(self):
        for name, html in self.pages():
            with self.subTest(page=name):
                self.assertIsNone(self.EXTERNAL.search(html))
                for name_of_file in ("fonts.googleapis.com", "fonts.gstatic.com", "cdn."):
                    self.assertNotIn(name_of_file, html)
                for target in re.findall(r'<(?:link|script|img)\b[^>]*?(?:src|href)="([^"#?]+)"', html):
                    self.assertTrue(((ROOT / name).parent / target).is_file(), target)
                # Nothing of src/ is linked but the translation's own folder and the font it draws in.
                for target in re.findall(r'(?:src|href)="([^"#?]+)"', html):
                    resolved = ((ROOT / name).parent / target).resolve() if not target.startswith(("http", "mailto")) else None
                    if resolved is not None and resolved.suffix in (".css", ".js", ".png", ".ttf", ".woff2"):
                        self.assertTrue(
                            DOCS in resolved.parents or (name.startswith("src/") and resolved.parent == (ROOT / name).parent.resolve()),
                            target,
                        )
        for name in ("docs.css", "docs.js"):
            with self.subTest(file=name):
                text = read(DOCS / "assets" / name)
                self.assertIsNone(self.EXTERNAL.search(text))
                # Only data: URLs are loaded from a stylesheet; the fonts are the pages' own link.
                for url in re.findall(r"url\(\s*[\"']?([^\"')]+)", text):
                    self.assertTrue(url.startswith("data:"), url)

    def test_every_in_page_link_has_a_target(self):
        for name, html in self.pages():
            with self.subTest(page=name):
                markup = re.sub(r"<script\b.*?</script>", "", html, flags=re.S)
                ids = set(re.findall(r'\bid="([^"]+)"', markup))
                for anchor in re.findall(r'href="#([^"]+)"', markup):
                    self.assertIn(anchor, ids)
                for target in re.findall(r'data-target="([^"]+)"', markup):
                    self.assertIn(target, ids)

    def test_the_quick_start_keeps_the_anchors_other_pages_link_to(self):
        for name in ("docs/quickstart.html", CHINESE_DOCS + "quickstart.html"):
            ids = set(re.findall(r'\bid="([^"]+)"', read(ROOT / name)))
            for anchor in ("overview", "workflow", "gui-tools", "gui-config", "gui-viewer",
                           "hands-on-tutorial", "best-practices", "next-steps"):
                with self.subTest(page=name, anchor=anchor):
                    self.assertIn(anchor, ids)

    @staticmethod
    def top_bar(html):
        return html[html.index('<header class="topbar"'):html.index("</header>")]

    def test_the_top_bar_names_both_pages_and_marks_the_one_shown(self):
        for name, html in self.pages():
            with self.subTest(page=name):
                bar = self.top_bar(html)
                tabs = self.TAB.findall(bar)
                self.assertEqual(len(tabs), 2)
                own_page = page_name(name)
                other_page = "list_of_commands.html" if own_page == "quickstart.html" else "quickstart.html"
                # The page's own tab is not a link; the other one reaches the other page.
                own = [tab for tab in tabs if tab[0] == "span"]
                links = [tab for tab in tabs if tab[0] == "a"]
                self.assertEqual(len(own), 1)
                self.assertIn('aria-current="page"', own[0][1])
                (link,) = links
                href = re.search(r'href="([^"]+)"', link[1]).group(1)
                # The other tab reaches the other page in the same language: the sibling file.
                self.assertEqual(((ROOT / name).parent / href).resolve(), ((ROOT / name).parent / other_page).resolve())
                self.assertTrue(((ROOT / name).parent / other_page).is_file())
                self.assertEqual(
                    [tab[0] for tab in tabs], ["span", "a"] if own_page == "quickstart.html" else ["a", "span"]
                )
                for control in ('id="theme-toggle-btn"', 'id="toggle-sidebar-btn"', "data-label-dark=", "data-label-light="):
                    self.assertIn(control, bar)
                self.assertIn('id="sidebar"', html)
                # Every page offers its languages in a dropdown beside the theme button.
                self.assertIn('class="lang-switch"', bar)

    def test_every_page_has_the_same_top_bar(self):
        def skeleton(html):
            bar = re.sub(r'<div class="lang-switch".*?</div>', "", self.top_bar(html), flags=re.S)
            bar = re.sub(r'<(?:a|span) class="tab"[^>]*>', "<tab>", bar)
            bar = re.sub(r"</(?:a|span)>(?=\s*(?:<tab>|</nav>))", "</tab>", bar)

            def keep(match):
                tag, attributes = match.group(1), match.group(2)
                kept = re.findall(r'\b(class|id)="([^"]*)"', attributes)
                return "<%s %s>" % (tag, " ".join("%s=%s" % pair for pair in kept))

            bar = re.sub(r"<(\w+)([^>]*)>", keep, bar)
            return re.sub(r">[^<]+<", "><", bar)

        shapes = {name: skeleton(html) for name, html in self.pages()}
        first = shapes["docs/quickstart.html"]
        for name, shape in shapes.items():
            with self.subTest(page=name):
                self.assertEqual(shape, first)

    def test_each_inline_icon_is_the_bundled_lucide_icon(self):
        for name, html in self.pages():
            with self.subTest(page=name):
                symbols = dict(re.findall(r'<symbol id="i-([a-z0-9-]+)"[^>]*>(.*?)</symbol>', html, re.S))
                self.assertTrue(symbols)
                for icon, shapes in symbols.items():
                    svg = (LUCIDE_DIR / f"{icon}.svg").read_text(encoding="utf-8")
                    inner = svg[svg.index(">", svg.index("<svg")) + 1:svg.rindex("</svg>")]
                    self.assertEqual(re.sub(r"\s", "", shapes), re.sub(r"\s", "", inner), icon)
                for used in re.findall(r'<use href="#i-([a-z0-9-]+)"', html):
                    self.assertIn(used, symbols)
                self.assertIn("ISC licence", html)
                # A symbol the page never draws is dead weight, except the theme button's other icon.
                for icon in symbols:
                    if icon not in ("sun", "moon"):
                        self.assertIn(f'href="#i-{icon}"', html, icon)


class LogoTests(unittest.TestCase):
    """The EMAP-SSN mark in the top bar and as the favicon: a small copy of the application's logo."""

    LOGO = DOCS / "assets" / "emapssn_logo.png"

    def test_the_copy_is_small_and_square(self):
        data = self.LOGO.read_bytes()
        self.assertEqual(data[:8], bytes([0x89]) + b"PNG\r\n" + bytes([0x1A]) + b"\n")
        width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        self.assertEqual((width, height), (64, 64))  # sharp at 28 px on a 2x screen
        self.assertLess(len(data), 10_000)  # the application's own logo is 460 KB

    def test_the_command_that_makes_it_is_recorded_and_names_the_application_logo(self):
        script = (DOCS / "assets" / "Make_Logo.py").read_text(encoding="utf-8")
        self.assertIn("python docs/assets/Make_Logo.py", script)
        self.assertIn("src/bin/logos/viewer_logo.png", script)
        self.assertTrue((ROOT / "src" / "bin" / "logos" / "viewer_logo.png").is_file())

    def test_the_copy_is_a_fresh_downscale_of_the_application_logo(self):
        try:
            from PIL import Image
        except ImportError as error:
            raise unittest.SkipTest("needs Pillow: %s" % error)
        import Make_Logo

        self.assertEqual(Make_Logo.SOURCE, ROOT / "src" / "bin" / "logos" / "viewer_logo.png")
        self.assertEqual(Make_Logo.TARGET, self.LOGO)
        with Image.open(self.LOGO) as stored:
            stored = stored.convert("RGBA")
        fresh = Make_Logo.downscaled()
        self.assertEqual(stored.size, fresh.size)
        self.assertEqual(stored.tobytes(), fresh.tobytes(), "Run python docs/assets/Make_Logo.py to rebuild the logo.")

    def test_every_page_shows_it_in_the_top_bar_and_as_its_favicon(self):
        for name in PAGES:
            with self.subTest(page=name):
                html = read(ROOT / name)
                up = prefix(name)
                self.assertIn(
                    f'<div class="brand"><img class="brand-logo" src="{up}assets/emapssn_logo.png" alt="" width="28" height="28">'
                    "<span>EMAP-SSN</span></div>",
                    html,
                )
                self.assertIn(f'<link rel="icon" type="image/png" sizes="64x64" href="{up}assets/emapssn_logo.png">', html)


class NoPictographTests(unittest.TestCase):
    """The pages draw their icons from the Lucide set, as the windows do, not with emoji."""

    PICTOGRAPHS = re.compile("[\U0001F000-\U0001FAFF☀-➿⌀-⏿⬀-⯿️]")

    def pages(self):
        return sorted([*DOCS.glob("*.html"), *LANGUAGES.glob("*/docs/*.html")])

    def test_there_are_pages_to_look_at(self):
        names = [path.relative_to(ROOT).as_posix() for path in self.pages()]
        for name in PAGES:
            self.assertIn(name, names)

    def test_no_documentation_page_has_an_emoji_or_pictograph(self):
        for path in self.pages():
            with self.subTest(page=path.relative_to(ROOT).as_posix()):
                found = [
                    f"U+{ord(char):04X} in {text[max(0, number - 20):number + 20]!r}"
                    for text in [path.read_text(encoding="utf-8")]
                    for number, char in enumerate(text)
                    if self.PICTOGRAPHS.match(char)
                ]
                self.assertEqual(found, [], "Use an inline Lucide icon (src/resources/icons/lucide) instead.")

    def test_a_pictograph_in_every_range_would_be_found(self):
        for char in ("\U0001F4D8", "\U0001FA84", "⚠", "✅", "⌘", "⏰", "⭐", "️"):
            with self.subTest(char=f"U+{ord(char):04X}"):
                self.assertIsNotNone(self.PICTOGRAPHS.search(f"A {char} B"))
        for char in ("–", "→", "×", "。", "，", "、", "“", "中"):
            with self.subTest(char=f"U+{ord(char):04X}"):
                self.assertIsNone(self.PICTOGRAPHS.search(f"A {char} B"))


class ScriptTests(unittest.TestCase):
    def test_the_remembered_theme_key_and_its_guard(self):
        source = read(SCRIPT)
        self.assertIn('"emapssn_docs_theme"', source)
        # Storage can be missing or throw: every access is in a try block.
        lines = source.splitlines()
        accesses = [number for number, line in enumerate(lines) if "localStorage." in line]
        self.assertTrue(accesses)
        for number in accesses:
            self.assertTrue("try" in " ".join(lines[max(0, number - 1):number + 1]), lines[number])

    def test_the_labels_the_script_shows_are_the_ones_the_translation_check_lists(self):
        import Docs_Translation

        source = read(SCRIPT)
        for name in Docs_Translation.TRANSLATED_ATTRIBUTES:
            self.assertIn(f'"{name}"', source)
        # No other text of the pages' languages is written into the script.
        self.assertNotIn("Dark Mode", source)
        self.assertNotIn("Light Mode", source)


_DOCS_VIEW = None
_DOCS_SHUTDOWN_REGISTERED = False


def _navigate_blank(view, app, timeout=2.0):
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


def _shutdown_docs_view():
    global _DOCS_VIEW
    view = _DOCS_VIEW
    _DOCS_VIEW = None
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


class BrowserTests(unittest.TestCase):
    """Each page in Qt WebEngine: the theme, the sidebar and the narrow layout."""

    @classmethod
    def setUpClass(cls):
        global _DOCS_VIEW, _DOCS_SHUTDOWN_REGISTERED
        cls.app = QApplication.instance() or QApplication([])
        if _DOCS_VIEW is None:
            _DOCS_VIEW = QWebEngineView()
            _DOCS_VIEW.resize(1000, 700)
            _DOCS_VIEW.show()
            if not _DOCS_SHUTDOWN_REGISTERED:
                atexit.register(_shutdown_docs_view)
                _DOCS_SHUTDOWN_REGISTERED = True
        cls.view = _DOCS_VIEW
        cls.view.resize(1000, 700)

    @classmethod
    def tearDownClass(cls):
        _navigate_blank(cls.view, cls.app)
        cls.view.resize(1000, 700)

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
            timer.start(8000)
            loop.exec()
        timer.stop()
        self.assertTrue(result, source)
        return result[0]

    def wait_for(self, expression, seconds=5):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.js(expression):
                return
            self.app.processEvents()
            time.sleep(0.008)
        self.fail("Timed out: " + expression)

    def load(self, action):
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
            action()
            if not loaded:
                timer.start(15_000)
                loop.exec()
        finally:
            timer.stop()
            try:
                self.view.loadFinished.disconnect(_on_finished)
            except (RuntimeError, TypeError):
                pass
        self.assertEqual(loaded, [True])

    def open(self, name, width=1000):
        self.view.resize(width, 700)
        self.load(lambda: self.view.load(QUrl.fromLocalFile(str(ROOT / name))))
        self.js("localStorage.removeItem('emapssn_docs_theme')")

    def test_the_theme_button_switches_and_remembers_the_theme(self):
        for name in PAGES:
            with self.subTest(page=name):
                self.open(name)
                first = self.js("document.documentElement.getAttribute('data-theme')")
                self.assertIn(first, ("light", "dark"))
                other = "dark" if first == "light" else "light"
                self.js("document.getElementById('theme-toggle-btn').click(); 1")
                self.assertEqual(self.js("document.documentElement.getAttribute('data-theme')"), other)
                self.assertEqual(self.js("localStorage.getItem('emapssn_docs_theme')"), other)
                # The button names the theme a click switches to, in the page's language and with its icon.
                attribute = "data-label-light" if other == "dark" else "data-label-dark"
                self.assertEqual(
                    self.js("document.querySelector('#theme-toggle-btn .theme-label').textContent"),
                    self.js(f"document.getElementById('theme-toggle-btn').getAttribute('{attribute}')"),
                )
                self.assertEqual(
                    self.js("document.querySelector('#theme-toggle-btn use').getAttribute('href')"),
                    "#i-sun" if other == "dark" else "#i-moon",
                )
                # The page paints with the theme's colours.
                painted = self.js("getComputedStyle(document.body).backgroundColor")
                self.assertEqual(painted, "rgb(9, 9, 11)" if other == "dark" else "rgb(250, 250, 250)")
                # A reload keeps the choice.
                self.load(self.view.reload)
                self.assertEqual(self.js("document.documentElement.getAttribute('data-theme')"), other)

    def test_a_phone_has_no_horizontal_scroll(self):
        self.addCleanup(self.view.resize, 1000, 700)
        for name in PAGES:
            self.open(name, 320)
            for width in (320, 390, 768):
                with self.subTest(page=name, width=width):
                    self.view.resize(width, 700)
                    self.wait_for(f"window.innerWidth === {width}")
                    self.app.processEvents()
                    self.assertLessEqual(
                        self.js(
                            "(() => { void document.documentElement.offsetWidth; "
                            "return document.documentElement.scrollWidth - document.documentElement.clientWidth; })()"
                        ),
                        0,
                    )

    def test_a_phone_has_a_sidebar_drawer(self):
        for name in PAGES:
            with self.subTest(page=name):
                self.open(name, 390)
                right = "Math.round(document.getElementById('sidebar').getBoundingClientRect().right)"
                self.assertEqual(self.js(right), 0)
                self.js("document.getElementById('toggle-sidebar-btn').click(); 1")
                self.wait_for(f"{right} > 200")
                self.assertEqual(self.js("document.getElementById('toggle-sidebar-btn').getAttribute('aria-expanded')"), "true")
                # Choosing a section closes the drawer.
                self.js("document.querySelector('.menu-item a').click(); 1")
                self.assertEqual(self.js("document.body.classList.contains('sidebar-open')"), False)
                self.wait_for(f"{right} === 0")

    def test_the_top_bar_stays_in_one_or_two_rows_on_a_phone(self):
        for name in PAGES:
            with self.subTest(page=name):
                self.open(name, 320)
                height = self.js("Math.round(document.querySelector('.topbar').getBoundingClientRect().height)")
                self.assertLessEqual(height, 90)
                # Nothing of the bar sticks out of it.
                self.assertEqual(
                    self.js(
                        "Array.from(document.querySelectorAll('.topbar *')).filter(e => e.getBoundingClientRect().width > 0 && "
                        "e.getBoundingClientRect().right > document.documentElement.clientWidth + 1).length"
                    ),
                    0,
                )

    def test_the_sidebar_highlights_the_section_being_read(self):
        for name in PAGES:
            with self.subTest(page=name):
                self.open(name, 1000)
                target = self.js("document.querySelectorAll('.menu-item')[3].getAttribute('data-target')")
                self.js(f"document.documentElement.style.scrollBehavior = 'auto'; document.getElementById('{target}').scrollIntoView(); 1")
                self.wait_for(f"(document.querySelector('.menu-item.active') || document.body).getAttribute('data-target') === '{target}'")

    def loaded_language_faces(self):
        return self.js(
            "Array.from(document.fonts).filter(f => f.status === 'loaded' && f.family.indexOf('EMAP-SSN Language') >= 0)"
            ".map(f => f.weight).sort().join(',')"
        )

    def test_the_chinese_pages_draw_their_strong_text_with_the_bold_face_of_the_language_font(self):
        # Chinese strong text asks for 700, the weight of the language font's Bold face (language.css),
        # and both its faces load from the application's own font files when the page draws Chinese.
        for name in (CHINESE_DOCS + "list_of_commands.html", CHINESE_DOCS + "quickstart.html"):
            with self.subTest(page=name):
                self.open(name)
                self.assertEqual(self.js("getComputedStyle(document.querySelector('h1')).fontWeight"), "700")
                self.wait_for("Array.from(document.fonts).filter(f => f.status === 'loaded' && f.weight === '700' && "
                              "f.family.indexOf('EMAP-SSN Language') >= 0).length === 1")
                self.assertEqual(self.loaded_language_faces(), "400,700")
        for name in ("docs/list_of_commands.html", "docs/quickstart.html"):
            with self.subTest(page=name):
                self.open(name)
                self.assertEqual(self.js("getComputedStyle(document.querySelector('h1')).fontWeight"), "600")
                self.assertEqual(self.loaded_language_faces(), "", "an English page loads no language font")


if __name__ == "__main__":
    unittest.main()
