# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""The tool help pages and their translations (src/utilities/Help_Pages.py).

A translation of src/tools/tool_descriptions/<name>.md is <language>/help/<name>.md
in src/resources/languages, and its first line names the English page's
SHA-256. The Tools window shows a tab's help in the window's language while
that line matches, and the English page otherwise; the update command lists
the translations that fell behind, and any left beside the English pages.
These tests use made-up pages in temporary folders, and the Tools window on a
copy of the real ones.
"""

import os
import re
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for folder in (SRC, SRC / "resources" / "languages", ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from PySide6.QtWidgets import QApplication, QTextBrowser

from utilities import Help_Pages
import Update_Translations

# As a Windows checkout writes the English pages: with CRLF.
ENGLISH = "# Demo Tool (`Demo.py`)\r\n\r\nThe English help.\r\n"
GERMAN = "# Demo-Werkzeug (`Demo.py`)\n\nDie deutsche Hilfe.\n"


class HelpPageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.page = self.folder / "Demo.md"
        self.page.write_bytes(ENGLISH.encode("utf-8"))
        self.languages = self.folder / "languages"

    def translate(self, marker=None, language="de", body=GERMAN):
        path = Help_Pages.translation_path(self.page, language, self.languages)
        self.assertEqual(path, self.languages / language / "help" / "Demo.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(((marker or Help_Pages.translation_marker(self.page)) + "\n" + body).encode("utf-8"))
        return path

    def shown(self, language):
        return Help_Pages.help_page_text(self.page, language, self.languages)

    def stale(self):
        return Help_Pages.stale_translations(self.languages, self.folder)

    def test_a_current_translation_shows_without_its_first_line(self):
        self.translate()
        self.assertEqual(self.shown("de"), GERMAN)
        english = ENGLISH.replace("\r\n", "\n")
        for language in (None, "", "fr", "pseudo"):
            with self.subTest(language=language):
                self.assertEqual(self.shown(language), english)
        self.assertEqual(self.stale(), [])

    def test_the_english_page_shows_once_it_changes(self):
        translation = self.translate()
        revised = ENGLISH.replace("help.", "help, revised.")
        self.page.write_bytes(revised.encode("utf-8"))
        self.assertEqual(self.shown("de"), revised.replace("\r\n", "\n"))
        self.assertEqual(self.stale(), [(translation, self.page)])
        self.translate()
        self.assertEqual(self.shown("de"), GERMAN)

    def test_a_translation_naming_another_page_or_none_is_not_shown(self):
        other = self.folder / "Other.md"
        other.write_bytes(ENGLISH.encode("utf-8"))
        english = ENGLISH.replace("\r\n", "\n")
        for marker in (Help_Pages.translation_marker(other), "<!-- A comment -->", "# No marker"):
            with self.subTest(marker=marker):
                translation = self.translate(marker)
                self.assertEqual(self.shown("de"), english)
                self.assertEqual(self.stale(), [(translation, self.page)])

    def test_line_endings_leave_the_marker_alone(self):
        marker = Help_Pages.translation_marker(self.page)
        self.assertRegex(marker, r"^<!-- Translation of Demo\.md, sha256 [0-9a-f]{64} -->$")
        self.page.write_bytes(ENGLISH.replace("\r\n", "\n").encode("utf-8"))
        self.assertEqual(Help_Pages.translation_marker(self.page), marker)
        translation = self.translate()
        translation.write_bytes(translation.read_bytes().replace(b"\n", b"\r\n"))
        self.assertEqual(self.shown("de"), GERMAN)

    def test_a_translation_whose_page_is_gone_is_listed(self):
        translation = self.translate()
        self.page.unlink()
        self.assertEqual(self.stale(), [(translation, self.page)])

    def test_a_translation_counts_only_under_its_exact_names(self):
        # Windows and macOS would open demo.md for Demo.md, and de for DE; Linux wouldn't.
        right = self.translate()
        right.rename(right.with_name("demo.md"))
        self.assertEqual(self.shown("de"), ENGLISH.replace("\r\n", "\n"))
        right.with_name("demo.md").rename(right)
        self.assertEqual(self.shown("de"), GERMAN)
        self.assertEqual(self.shown("DE"), ENGLISH.replace("\r\n", "\n"))

    def test_translations_are_told_apart_by_name(self):
        names = {
            "Demo.md": False, "Demo.zh_CN.md": True, "Demo.de.md": True, "Demo.sr_Latn_RS.md": True,
            "Demo.notes.md": False, "Demo.DE.md": False, "Demo.md.bak": False,
        }
        for name, expected in names.items():
            with self.subTest(name=name):
                self.assertEqual(Help_Pages.is_translation(name), expected)

    def test_the_command_list_is_the_translated_copy_or_the_english_page(self):
        docs = self.folder / "docs"
        docs.mkdir()
        languages = self.folder / "languages"
        languages.mkdir()
        english = docs / "list_of_commands.html"
        english.write_text("<html lang='en'>", encoding="utf-8")

        def found(language):
            return Help_Pages.command_list_path(language, docs, languages)

        # English and a language with no copy read the English page; so does no language at all.
        self.assertEqual((found(None), found("en"), found("de")), (english, english, english))
        # A copy in the language's own folder, <language>/docs/, is used instead.
        copy = languages / "de" / "docs" / "list_of_commands.html"
        copy.parent.mkdir(parents=True)
        copy.write_text("<html lang='de'>", encoding="utf-8")
        self.assertEqual((found("de"), found("en"), found("fr")), (copy, english, english))
        # A copy beside the English pages, where translations used to be, is not used.
        (docs / "fr").mkdir()
        (docs / "fr" / "list_of_commands.html").write_text("<html lang='fr'>", encoding="utf-8")
        self.assertEqual(found("fr"), english)
        # Only under the exact names: Windows and macOS would open DE/ for de/ too.
        self.assertEqual(found("DE"), english)
        copy.rename(copy.with_name("List_Of_Commands.html"))
        self.assertEqual(found("de"), english)
        copy.with_name("List_Of_Commands.html").rename(copy)
        (languages / "de").rename(languages / "DE")
        self.assertEqual(found("de"), english)
        (languages / "DE").rename(languages / "de")
        # A folder of that name is no page.
        copy.unlink()
        copy.mkdir()
        self.assertEqual(found("de"), english)
        # Without the English page, a translated copy still serves; without both, there is none.
        copy.rmdir()
        copy.write_text("<html lang='de'>", encoding="utf-8")
        english.unlink()
        self.assertEqual((found("de"), found("en"), found(None)), (copy, None, None))
        copy.unlink()
        self.assertIsNone(found("de"))

    def test_the_command_list_default_is_the_projects_docs(self):
        # Read when called, so a test can point it elsewhere; the shipped English page is there.
        english = Help_Pages.command_list_path("en")
        self.assertEqual(english, Help_Pages.DOCS_DIR / "list_of_commands.html")
        self.assertTrue(english.is_file())
        self.assertEqual(Help_Pages.DOCS_DIR, Path(__file__).resolve().parents[1] / "docs")
        with mock.patch.object(Help_Pages, "DOCS_DIR", self.folder):
            self.assertIsNone(Help_Pages.command_list_path("en"))

    def test_the_viewer_opens_the_chinese_command_list_from_the_language_folder(self):
        # The shipped copy is in the language's folder, and the Viewer's info card links to it.
        chinese = Help_Pages.command_list_path("zh_CN")
        self.assertEqual(
            chinese,
            Path(__file__).resolve().parents[1] / "src" / "resources" / "languages" / "zh_CN" / "docs" / "list_of_commands.html",
        )
        self.assertTrue(chinese.is_file())
        self.assertIn('<html lang="zh-CN">', chinese.read_text(encoding="utf-8"))
        self.assertEqual(Help_Pages.command_list_path("en"), Help_Pages.DOCS_DIR / "list_of_commands.html")
        self.assertEqual(Help_Pages.command_list_path("de"), Help_Pages.DOCS_DIR / "list_of_commands.html")
        # Another folder of the languages' folders is read when called.
        with mock.patch.object(Help_Pages, "TRANSLATIONS_DIR", self.folder):
            self.assertEqual(Help_Pages.command_list_path("zh_CN"), Help_Pages.DOCS_DIR / "list_of_commands.html")

    def test_the_update_lists_the_pages_tools_shows_in_english(self):
        pages = self.folder / "src" / "tools" / "tool_descriptions"
        pages.mkdir(parents=True)
        help_dir = self.folder / "src" / "resources" / "languages" / "zh_CN" / "help"
        help_dir.mkdir(parents=True)
        for name in ("Current", "Behind"):
            (pages / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
            marker = Help_Pages.translation_marker(pages / f"{name}.md")
            (help_dir / f"{name}.md").write_text(marker + "\n# 译文\n", encoding="utf-8")
        (pages / "Behind.md").write_text("# Behind, revised\n", encoding="utf-8")
        (help_dir / "Gone.md").write_text("# 译文\n", encoding="utf-8")
        (pages / "Old.zh_CN.md").write_text("# 译文\n", encoding="utf-8")  # Where translations used to be.
        lines = Update_Translations.help_page_reports(self.folder / "src")
        self.assertEqual(len(lines), 3, lines)
        self.assertTrue(lines[0].startswith("zh_CN/help/Behind.md was translated from another version of Behind.md"))
        self.assertTrue(lines[0].endswith("\n  " + Help_Pages.translation_marker(pages / "Behind.md")))
        self.assertEqual(lines[1], "zh_CN/help/Gone.md translates Gone.md, which no longer exists, so Tools never shows it.")
        self.assertEqual(lines[2], "Old.zh_CN.md is beside the English pages, where Tools no longer looks for "
                                   "translations. Move it to zh_CN/help/Old.md in src/resources/languages.")
        self.assertEqual(Update_Translations.help_page_reports(self.folder), [])


class ToolsHelpPageTests(unittest.TestCase):
    """The Tools window on a copy of the real help pages."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        import EMAPSSN_Tools
        from tests.tools_gui_fixtures import isolated_tools_project

        isolated_tools_project(self)
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        self.pages = folder / "pages"
        shutil.copytree(Help_Pages.HELP_PAGES_DIR, self.pages)
        self.languages = folder / "languages"
        shutil.copytree(Help_Pages.TRANSLATIONS_DIR / "zh_CN" / "help", self.languages / "zh_CN" / "help")
        for patcher in (mock.patch("EMAPSSN_Tools.ResponsiveTextBrowser", QTextBrowser),
                        mock.patch.object(Help_Pages, "HELP_PAGES_DIR", self.pages),
                        mock.patch.object(Help_Pages, "TRANSLATIONS_DIR", self.languages)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.tools = EMAPSSN_Tools

    def shown_help(self, window, language):
        """The help the Embedding MSA tab shows with language installed."""
        index = next(index for index in range(window.tabs.count())
                     if window.tabs.widget(index).property("descriptionKey") == "Embedding_MSA")
        with mock.patch.object(self.tools, "installed_language", return_value=language):
            window.on_tab_changed(index)
        return window.script_desc_text.toPlainText()

    def test_a_tab_shows_its_help_in_the_windows_language(self):
        english = self.pages / "Embedding_MSA.md"
        german = Help_Pages.translation_path(english, "de")
        self.assertEqual(german, self.languages / "de" / "help" / "Embedding_MSA.md")
        german.parent.mkdir(parents=True)
        german.write_text(
            Help_Pages.translation_marker(english) + "\n# Einbettungs-MSA (`Embedding_MSA.py`)\n\nDeutsche Hilfe.\n",
            encoding="utf-8",
        )
        window = self.tools.ToolsGUI()
        self.addCleanup(window.deleteLater)
        german = self.shown_help(window, "de")
        self.assertIn("Deutsche Hilfe.", german)
        self.assertNotIn("Translation of", german)
        self.assertIn("Embedding Multiple Sequence Alignment", self.shown_help(window, None))
        chinese = self.shown_help(window, "zh_CN")
        self.assertIn("Embedding 多序列比对", chinese, "the shipped Simplified Chinese page")
        for shown in (self.shown_help(window, None), chinese):
            self.assertNotIn("Deutsche Hilfe.", shown)
        # Once the English page changes, it shows until the translations catch up.
        english.write_text(english.read_text(encoding="utf-8") + "\nOne more line.\n", encoding="utf-8")
        for language in ("de", "zh_CN"):
            with self.subTest(language=language):
                self.assertIn("One more line.", self.shown_help(window, language))

    def test_tool_titles_come_from_the_english_pages(self):
        titles = self.tools.get_tool_titles()
        self.assertEqual(titles["Embedding_MSA.py"], "Embedding Multiple Sequence Alignment")
        english = self.pages / "Embedding_MSA.md"
        # A translation left beside the English pages, where translations used
        # to be: listed after the English page, so its heading would win if it counted.
        (self.pages / "Embedding_MSA.zh_CN.md").write_text(
            Help_Pages.translation_marker(english) + "\n# 嵌入多序列比对 (`Embedding_MSA.py`)\n", encoding="utf-8"
        )
        self.assertEqual(self.tools.get_tool_titles(), titles)

    def shown_html(self, window, key, language):
        """The HTML the help panel is handed for the tab whose help page is ``key``."""
        index = next(index for index in range(window.tabs.count())
                     if window.tabs.widget(index).property("descriptionKey") == key)
        with mock.patch.object(self.tools, "installed_language", return_value=language), \
                mock.patch.object(window.script_desc_text, "setHtml") as shown:
            window.on_tab_changed(index)
        return shown.call_args.args[0]

    def test_the_panel_draws_an_icon_before_each_title_and_section(self):
        """The pages stay plain Markdown; the panel draws the icons, in English and Chinese."""
        window = self.tools.ToolsGUI()
        self.addCleanup(window.deleteLater)
        icon = self.tools.inline_icon_svg
        for language in (None, "zh_CN"):
            with self.subTest(language=language):
                shown = self.shown_html(window, "Embedding_MSA", language)
                headings = re.findall(r"<h([13])>(.*?)</h\1>", shown, re.S)
                self.assertEqual([level for level, _ in headings], ["1", "3", "3", "3"] * 2)
                expected = ["dna", "file-input", "settings", "file-output",
                            "trending-down", "file-input", "settings", "file-output"]
                for (_, inner), name in zip(headings, expected):
                    self.assertTrue(inner.startswith(f'<span class="heading-icon">{icon(name)}</span>'), inner)
                # A heading the icon table doesn't know shows as it is.
                self.assertEqual(shown.count('class="heading-icon"'), len(headings))
        others = self.shown_html(window, "Others", "zh_CN")
        self.assertIn(f'<h1><span class="heading-icon">{icon("timer")}</span>基准测试</h1>', others)
        self.assertIn(f'<span class="heading-icon">{icon("settings")}</span>阶段</h3>', others)


class HelpHeadingIconTests(unittest.TestCase):
    """The icons the help panel draws before the help pages' headings."""

    def setUp(self):
        import EMAPSSN_Tools

        self.tools = EMAPSSN_Tools

    def test_a_heading_gets_its_tools_or_its_sections_icon(self):
        icon = self.tools.inline_icon_svg
        page = self.tools.add_help_heading_icons(
            "<h1>Sanitize Sequences (<code>Sanitize_Sequences.py</code>)</h1>\n<h3>Input</h3>\n"
            "<h3>输出</h3>\n<h3>Stages</h3>\n<h4>Sequence Set <code>INPUT_FASTA</code></h4>\n"
            "<h2>A Heading &amp; More</h2>\n<h1>Unknown Tool (<code>Unknown.py</code>)</h1>",
            {"A Heading & More": "file-text"},
        )
        self.assertEqual(page, (
            f'<h1><span class="heading-icon">{icon("sparkles")}</span>'
            "Sanitize Sequences (<code>Sanitize_Sequences.py</code>)</h1>\n"
            f'<h3><span class="heading-icon">{icon("file-input")}</span>Input</h3>\n'
            f'<h3><span class="heading-icon">{icon("file-output")}</span>输出</h3>\n'
            f'<h3><span class="heading-icon">{icon("settings")}</span>Stages</h3>\n'
            "<h4>Sequence Set <code>INPUT_FASTA</code></h4>\n"
            f'<h2><span class="heading-icon">{icon("file-text")}</span>A Heading &amp; More</h2>\n'
            "<h1>Unknown Tool (<code>Unknown.py</code>)</h1>"
        ))

    def test_the_icon_is_inline_svg_drawn_in_the_text_colour(self):
        svg = self.tools.inline_icon_svg("file-input")
        self.assertTrue(svg.startswith('<svg aria-hidden="true" focusable="false" '), svg)
        self.assertIn('stroke="currentColor"', svg)
        self.assertNotIn("<!--", svg)
        self.assertNotIn("\n", svg)
        self.assertNotRegex(svg, r">\s+<")

    def test_every_tool_has_a_bundled_icon_and_every_page_heading_an_icon(self):
        from desktop.Studio_Theme import LUCIDE_DIR

        self.assertEqual(set(self.tools.TOOL_ICONS), set(self.tools.TOOL_TITLES))
        names = {*self.tools.TOOL_ICONS.values(), *self.tools.HELP_HEADING_ICONS.values()}
        for name in names:
            with self.subTest(icon=name):
                self.assertTrue((LUCIDE_DIR / f"{name}.svg").is_file())
        translated = sorted(Help_Pages.TRANSLATIONS_DIR.glob("*/help/*.md"))
        self.assertTrue(translated)
        for page in sorted(Help_Pages.HELP_PAGES_DIR.glob("*.md")) + translated:
            text = page.read_text(encoding="utf-8")
            with self.subTest(page=page.relative_to(page.parents[2]).as_posix()):
                # Plain Markdown, as the MCP agents read it: no emoji and no icon markup.
                headings = re.findall(r"^(#{1,6}) (.+)$", text, re.M)
                for _, heading in headings:
                    self.assertRegex(heading, r"^[\w(`]", heading)
                self.assertNotIn("<svg", text)
                self.assertNotIn("heading-icon", text)
                # Each title and each of its sections gets an icon.
                shown = self.tools.add_help_heading_icons(self.tools.render_markdown_with_math(text))
                major = [heading for hashes, heading in headings if len(hashes) in (1, 3)]
                self.assertEqual(shown.count('class="heading-icon"'), len(major), major)


    def test_a_fenced_block_under_a_list_item_is_a_code_block(self):
        # As GitHub shows it; the converter alone made one inline code span of it, "text >A MN".
        for label, page in (
            ("tight", "*   **Structure**:\n    ```text\n    >A <b>x</b> $a$ $b$\n      MN\n    ```\n*   Next\n"),
            ("loose", "*   **Structure**:\n\n    ```text\n    >A <b>x</b> $a$ $b$\n      MN\n    ```\n\n*   Next\n"),
            ("crlf", "*   **Structure**:\r\n    ```text\r\n    >A <b>x</b> $a$ $b$\r\n      MN\r\n    ```\r\n*   Next\r\n"),
        ):
            with self.subTest(page=label):
                html = self.tools.render_markdown_with_math(page)
                self.assertIn(
                    '<pre><code class="language-text">&gt;A &lt;b&gt;x&lt;/b&gt; $a$ $b$\n  MN\n</code></pre>', html)
                self.assertNotIn("```", html)
                self.assertNotIn("FENCE", html)
                self.assertNotIn("<p><pre", html)
                self.assertNotIn("<code>text", html)
                self.assertRegex(html, r"<strong>Structure</strong>:\s*(</p>\s*)?<pre>")
                self.assertRegex(html, r"</pre>\s*(</li>\s*<li>(<p>)?Next|</li>\s*<li>\s*<p>Next)")

    def test_a_fence_at_the_margin_is_left_to_the_converter_and_so_is_what_it_holds(self):
        stash = Help_Pages.stash_indented_fences
        margin = "Text\n\n```text\n  ```not a fence\n    ```\n```\n\nafter\n"
        self.assertEqual(stash(margin), (margin, []))
        # Nor is a line inside it that only looks like the end of one (the converter ends it at the margin).
        inside = "```text\n  ```\n- x\n  ```py\n  y\n  ```\n```\n"
        self.assertEqual(stash(inside), (inside, []))
        # Indented under a list item: set aside, unindented, with its info string, whatever its fence.
        text, blocks = stash("- a\n\t~~~~ py\n\tx\n\t  y\n\t~~~~~\n- b\n  ```\n  z\n  ```\n")
        self.assertEqual(blocks, ["~~~~ py\nx\n  y\n~~~~", "```\nz\n```"])
        self.assertEqual(text, "- a\n\t<!--FENCE_0-->\n- b\n  <!--FENCE_1-->\n")
        # One never closed, or "```code``` after" opening a line, is plain text.
        for plain in ("- a\n  ```text\n  never closed\n", "- a\n  ```code``` after\n  text\n  ```\n"):
            self.assertEqual(stash(plain), (plain, []))
        # A page read with Windows line ends comes out the same.
        self.assertEqual(stash("- a\r\n  ```py\r\n  x\r\n  ```\r\n"), ("- a\n  <!--FENCE_0-->\n", ["```py\nx\n```"]))
        # An indented block closes on a fence as long as its own, within three columns of it.
        text, blocks = stash("- a\n  ````\n  x\n  ```\n          ````\n  y\n  ````\n")
        self.assertEqual(blocks, ["````\nx\n```\n        ````\ny\n````"])
        self.assertEqual(text, "- a\n  <!--FENCE_0-->\n")

    def test_a_fence_four_columns_in_is_a_code_block_unless_a_list_item_holds_it(self):
        stash = Help_Pages.stash_indented_fences
        # Outside a list, four columns make an indented code block that shows its lines as they are.
        code = "Text\n\n    ```text\n    x\n    ```\n\nafter\n"
        self.assertEqual(stash(code), (code, []))
        self.assertEqual(stash(code.replace("    ", "   ")), ("Text\n\n   <!--FENCE_0-->\n\nafter\n", ["```text\nx\n```"]))
        html = self.tools.render_markdown_with_math(code)
        self.assertIn("<pre><code>```text\nx\n```\n</code></pre>", html)
        # In a list item, at any depth, it is the item's own block; once the list ends, it is not.
        nested = "1. a\n    - b\n        ```\n        x\n        ```\n\nText\n\n    ```\n    y\n    ```\n"
        text, blocks = stash(nested)
        self.assertEqual(blocks, ["```\nx\n```"])
        self.assertEqual(text, "1. a\n    - b\n        <!--FENCE_0-->\n\nText\n\n    ```\n    y\n    ```\n")
        # Text at the margin ends the list, however many items there were.
        ended = "- a\n- b\nText\n    ```\n    y\n    ```\n"
        self.assertEqual(stash(ended), (ended, []))

    def test_a_block_beside_a_paragraph_leaves_no_stray_paragraph_end(self):
        html = self.tools.render_markdown_with_math("Text\n  ```\n  x\n  ```\nafter\n")
        self.assertIn("<pre><code>x\n</code></pre>", html)
        self.assertNotIn("</pre></p>", html)
        self.assertNotIn("FENCE", html)

    def test_every_fenced_block_of_every_page_is_a_code_block_in_every_language(self):
        checked = 0
        for label, text in shipped_help_pages():
            html = self.tools.render_markdown_with_math(text)
            with self.subTest(page=label):
                self.assertNotIn("```", html)
                self.assertNotIn("FENCE", html)
                self.assertNotIn("<code>text", html)
                self.assertEqual(html.count("<pre>"), text.count("```") // 2)
                checked += html.count("<pre>")
        self.assertGreaterEqual(checked, 3)

    def test_the_sanitize_pages_fasta_structure_is_its_own_block(self):
        page = (Help_Pages.HELP_PAGES_DIR / "Sequence_and_Embedding_Preparation.md").read_text(encoding="utf-8")
        for text in (page, Help_Pages.help_page_text(Help_Pages.HELP_PAGES_DIR / "Sequence_and_Embedding_Preparation.md", "zh_CN")):
            html = self.tools.render_markdown_with_math(text)
            self.assertIn(
                '<pre><code class="language-text">&gt;Sequence_Header_1 [Optional Description]\n'
                "MNSGVSRRQ...\n&gt;Sequence_Header_2\nMKVLLVSDA...\n</code></pre>", html)

    def test_a_help_page_wraps_to_the_pane_and_a_wide_table_scrolls_on_its_own(self):
        html = self.tools.render_markdown_with_math(
            "Text.\n\n| Parameter | Description |\n|---|---|\n| `INPUT_FASTA` | A long description |\n"
        )
        self.assertIn('<div class="table-scroll"><table>', html)
        self.assertIn("</table></div>", html)
        page = self.tools.ResponsiveTextBrowser.page_html(html, None)
        # No minimum width pushes the page past a narrow pane; long words break.
        self.assertNotRegex(page, r"\.help-page \{[^}]*min-width")
        self.assertRegex(page, r"\.help-page \{[^}]*overflow-wrap: break-word")
        self.assertRegex(page, r"\.table-scroll \{\s*overflow-x: auto;")


# Measuring a Parameter cell as the help pane draws it (Help_Pages): its name in
# Noto Sans (Noto Sans SC for Chinese) at the page's 13.5 px, then its key in
# bold Noto Sans Mono at 85% with 4 px of padding each side, wrapped greedily
# at spaces, after hyphens and between Chinese characters; an over-long piece
# breaks anywhere. Checked against Chromium on every shipped cell at widths
# 150-300 px, it counted the same lines in all but one case, a cell within a
# pixel of a break, so the checks below keep WRAP_MARGIN to spare.
PAGE_FONT_SIZE = 13.5
WRAP_MARGIN = 6
# The help pane as Tools opens on Windows, at its default and narrowest width
# (a 953 px window), measured 2026-10-11. The offscreen platform's fonts open
# a wider window, so the tests can't take it from one.
NARROWEST_HELP_PANE = 317
_CJK = "⺀-鿿豈-﫿＀-￯"


def page_fonts():
    from PySide6.QtGui import QRawFont

    noto = SRC / "resources" / "fonts" / "desktop" / "noto"
    return {
        "latin": QRawFont(str(noto / "NotoSans" / "NotoSans-Regular.ttf"), PAGE_FONT_SIZE),
        "cjk": QRawFont(str(noto / "NotoSansSC" / "NotoSansSC-Regular.ttf"), PAGE_FONT_SIZE),
        "key": QRawFont(str(noto / "NotoSansMono" / "NotoSansMono-Bold.ttf"), PAGE_FONT_SIZE * 0.85),
    }


def text_width(fonts, text, font=None):
    from PySide6.QtGui import QRawFont

    total = 0.0
    for run in re.findall(f"[{_CJK}]+|[^{_CJK}]+", text):
        raw = font or fonts["cjk" if re.match(f"[{_CJK}]", run) else "latin"]
        advances = raw.advancesForGlyphIndexes(raw.glyphIndexesForString(run), QRawFont.LayoutFlag.KernedAdvances)
        total += sum(advance.x() for advance in advances)
    return total


def parameter_lines(fonts, name, key, width):
    """How many lines a Parameter cell's name and key take at width (see above)."""
    pieces = []  # (width, a space before it)
    for word in name.split():
        parts = re.findall(f"[{_CJK}]|[^{_CJK}]+", word) if re.search(f"[{_CJK}]", word) \
            else re.findall(r"[^-]+-|[^-]+|-", word)
        pieces += [(text_width(fonts, part), index == 0) for index, part in enumerate(parts)]
    if key:
        pieces.append((text_width(fonts, key, fonts["key"]) + 8, True))
    space = text_width(fonts, " ")
    lines, used = 1, 0.0
    for piece, spaced in pieces:
        gap = space if spaced and used else 0.0
        if used and used + gap + piece > width:
            lines, used, gap = lines + 1, 0.0, 0.0
        if piece > width:
            extra = -(-piece // width) - 1
            lines, used = lines + int(extra), piece - extra * width
        else:
            used += gap + piece
    return lines


def parameter_cells(text):
    """(name, key) of each first-column cell of a page's Parameter tables (one naming a **`KEY`**)."""
    cells, table = [], None
    for line in text.splitlines() + [""]:
        if re.match(r"^\|\s*:?-{3,}", line):
            table = []
        elif table is not None and line.startswith("|"):
            first = line.strip().strip("|").split("|")[0]
            key = re.search(r"\*\*`([^`]+)`\*\*", first)
            name = re.sub(r"\*\*`[^`]+`\*\*", "", first).replace("`", "").replace("**", "").strip()
            table.append((name, key.group(1) if key else ""))
        elif table is not None:
            cells += table if any(key for _name, key in table) else []
            table = None
    return cells


def shipped_help_pages():
    """(label, Markdown) of every English help page and every shipped translation."""
    pages = sorted(Help_Pages.HELP_PAGES_DIR.glob("*.md")) \
        + sorted((Help_Pages.TRANSLATIONS_DIR / "zh_CN" / "help").glob("*.md"))
    return [(f"{page.parent.name}/{page.name}", page.read_text(encoding="utf-8")) for page in pages]


class ParameterTableTests(unittest.TestCase):
    """Every page's Parameter tables share one name column, wide enough for any name in three lines."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        import EMAPSSN_Tools

        cls.tools = EMAPSSN_Tools

    def test_the_parameter_tables_and_only_they_are_marked_in_every_language(self):
        counted = 0
        for label, text in shipped_help_pages():
            tables = re.split(r"\n(?=\|[^\n]*\n\|\s*:?-{3,})", text)[1:]
            keyed = sum(bool(re.search(r"^\|[^|\n]*\*\*`[^`]+`\*\*", table, re.M)) for table in tables)
            shown = self.tools.render_markdown_with_math(text)
            with self.subTest(page=label):
                self.assertEqual(shown.count('<div class="table-scroll parameters">'), keyed)
                self.assertEqual(shown.count('<div class="table-scroll">'), len(tables) - keyed)
            counted += keyed
        # Twelve tables in each of English and Chinese.
        self.assertEqual(counted, 24)
        # A table whose first column names no setting keeps the plain box.
        self.assertFalse(Help_Pages.is_parameter_table(
            "<table><tbody><tr>\n<td>Load</td><td>Reading the <code>cache</code></td></tr></tbody></table>"))

    def test_the_name_column_has_one_width_and_rows_stack_in_a_narrow_pane(self):
        page = self.tools.ResponsiveTextBrowser.page_html("<p>Help</p>", None)
        self.assertIn(".parameters table { table-layout: fixed; }", page)
        self.assertIn(f".parameters th:first-child {{ width: {Help_Pages.PARAMETER_COLUMN_WIDTH}px; }}", page)
        narrow = re.search(r"@media \(max-width: (\d+)px\) \{(.*)\}", page, re.S)
        self.assertEqual(int(narrow.group(1)), Help_Pages.PARAMETER_STACK_BELOW - 1)
        self.assertIn(".parameters thead { display: none; }", narrow.group(2))
        self.assertRegex(narrow.group(2), r"\.parameters table, .*\{\s*display: block;")
        self.assertIn(f"padding-left: {Help_Pages.NARROW_PAGE_PADDING}px", narrow.group(2))
        # The narrow rules come after the page's own, so they win.
        self.assertLess(page.index(".help-page {"), page.index("@media"))

    def test_every_name_and_key_fits_three_lines_in_the_column(self):
        fonts = page_fonts()
        width = Help_Pages.PARAMETER_COLUMN_WIDTH - WRAP_MARGIN
        worst = 0
        for label, text in shipped_help_pages():
            for name, key in parameter_cells(text):
                lines = parameter_lines(fonts, name, key, width)
                worst = max(worst, lines)
                self.assertLessEqual(lines, 3, f"{label}: {name} {key}")
        # Two lines is the most any shipped name and key needs now; the three-line cell was
        # the retired switch's ("Include Imputed Pairs in Final Consensus").
        self.assertEqual(worst, 2)

    def test_in_the_narrowest_pane_rows_stack_and_every_name_fits_three_lines(self):
        # Too narrow for both columns, so each row stacks.
        self.assertLess(NARROWEST_HELP_PANE, Help_Pages.PARAMETER_STACK_BELOW)
        # A stacked name's room: the pane less the card's border (1 px a side), its
        # scroll bar (10 px), the narrow page's padding, the table's border (1 px a
        # side) and a cell's padding (10 px a side). Chromium measured 259 px.
        room = NARROWEST_HELP_PANE - 2 - 10 - 2 * Help_Pages.NARROW_PAGE_PADDING - 2 - 20
        self.assertEqual(room, 259)
        fonts = page_fonts()
        for label, text in shipped_help_pages():
            for name, key in parameter_cells(text):
                lines = parameter_lines(fonts, name, key, room - WRAP_MARGIN)
                self.assertLessEqual(lines, 3, f"{label}: {name} {key}")

    def test_the_measure_wraps_as_the_pane_does(self):
        fonts = page_fonts()
        # The lines Chromium drew for these cells at these widths. (Two more cells, the retired
        # switch's name and key in English and Chinese, were measured too; no page has them now.)
        for cell, counted in (
            (("Noise-Perturbed Consensus Guide Tree", "BOOTSTRAP_TREE"), {170: 3, 200: 2}),
            (("Pre-filtering Strength", "PREFILTER_STRENGTH"), {150: 2}),
            (("启用长度过滤", "ENABLE_LENGTH_FILTER"), {200: 2, 240: 1}),
        ):
            for width, lines in counted.items():
                with self.subTest(cell=cell, width=width):
                    self.assertEqual(parameter_lines(fonts, *cell, width), lines)


def page_structure(text):
    """What a help page's translation keeps of its English page.

    Its outline (heading levels in order), code spans and blocks, table
    rows, links, math and HTML tags: the words change, nothing else does.
    """
    lines = text.splitlines()
    displayed = re.findall(r"\$\$.*?\$\$", text, re.S)
    inline = re.findall(r"\$[^$\n]+\$", re.sub(r"\$\$.*?\$\$", "", text, flags=re.S))
    return {
        "outline": [len(match.group(1)) for line in lines if (match := re.match(r"(#{1,6}) ", line))],
        "code": sorted(re.findall(r"`[^`\n]+`", text)),
        "code blocks": text.count("```"),
        "table rows": sum(1 for line in lines if line.lstrip().startswith("|")),
        "links": sorted(re.findall(r"\]\(([^)\s]+)\)", text)),
        "math": sorted(displayed) + sorted(inline),
        "markup": sorted(re.findall(r"</?[a-z]+\b[^>]*>", text)),
    }


class TranslatedHelpPageTests(unittest.TestCase):
    """The translated help pages that ship: current, and their English pages' structure."""

    def translations(self):
        """(language, translated page) for every help page a language folder ships."""
        from utilities.Language_Packs import language_folders

        found = [(language, page) for language in language_folders(Help_Pages.TRANSLATIONS_DIR)
                 for page in sorted((Help_Pages.TRANSLATIONS_DIR / language / "help").glob("*.md"))]
        self.assertTrue(found)
        return found

    def test_each_translation_keeps_its_pages_structure(self):
        self.assertEqual(Help_Pages.stale_translations(), [])
        self.assertEqual(Help_Pages.misplaced_translations(), [])
        for language, translation in self.translations():
            english = Help_Pages.HELP_PAGES_DIR / translation.name
            with self.subTest(page=f"{language}/{translation.name}"):
                shown = Help_Pages.help_page_text(english, language)
                self.assertNotEqual(shown, english.read_text(encoding="utf-8"), "Tools shows the translation")
                expected, found = page_structure(english.read_text(encoding="utf-8")), page_structure(shown)
                for part in expected:
                    self.assertEqual(found[part], expected[part], part)

    def test_a_tools_heading_reads_as_its_card_title(self):
        from utilities.Localization import LANGUAGES_DIR, read_catalog

        heading = re.compile(r"^# (.+) \(`([\w.]+\.py)`\)$", re.M)
        for language, translation in self.translations():
            titles = {message.source: message.translations[0] for message in read_catalog(
                LANGUAGES_DIR / language / f"emapssn_{language}.ts") if message.context == "Tools" and message.translations}
            english = (Help_Pages.HELP_PAGES_DIR / translation.name).read_text(encoding="utf-8")
            with self.subTest(page=f"{language}/{translation.name}"):
                expected = [(titles[title], script) for title, script in heading.findall(english)]
                self.assertEqual(heading.findall(translation.read_text(encoding="utf-8")), expected)


class HelpPanelPageTests(unittest.TestCase):
    """The page around the help: a language with a bundled font draws its script in it."""

    def test_the_page_names_its_language_and_brings_its_font(self):
        import EMAPSSN_Tools
        from desktop.Desktop_App import (
            LANGUAGE_FONTS, WEB_MONOSPACE_FONT_STACK, WEB_UI_FONT_STACK, language_web_font_css,
        )

        page = EMAPSSN_Tools.ResponsiveTextBrowser.page_html
        chinese = page("<p>帮助</p>", "zh_CN")
        self.assertIn('<html lang="zh-CN">', chinese)
        self.assertIn("<p>帮助</p>", chinese)
        fonts = language_web_font_css("zh_CN", "fonts/desktop/")
        self.assertIn(fonts, chinese)
        # Its stacks name the family those rules declare, as the Viewer's pages do.
        self.assertIn(f"font-family: {WEB_UI_FONT_STACK};", chinese)
        self.assertIn(f"font-family: {WEB_MONOSPACE_FONT_STACK};", chinese)
        # Relative to the panel's baseUrl, src/resources/.
        for path in LANGUAGE_FONTS["zh_CN"].files:
            self.assertIn(f"url('fonts/desktop/{path}')", fonts)
            self.assertTrue((Path(EMAPSSN_Tools._SRC_DIR) / "resources" / "fonts" / "desktop" / path).is_file())
        for language in (None, "pseudo"):
            with self.subTest(language=language):
                shown = page("<p>Help</p>", language)
                self.assertIn("<html>", shown)
                self.assertNotIn("@font-face", shown)

    def test_the_page_is_a_card_in_the_window_themes_colours(self):
        import EMAPSSN_Tools
        from desktop.Studio_Theme import TOKENS, tinted_tokens

        shown = EMAPSSN_Tools.ResponsiveTextBrowser.page_html("<h3>Input</h3>", None)
        tinted = tinted_tokens()
        # The help sits on a card that scrolls inside its border, as the tabs' card does.
        self.assertRegex(shown, r'<div class="help-card"><main class="help-page">\s*<h3>Input</h3>')
        card = re.search(r"\.help-card \{(.*?)\}", shown, re.S).group(1)
        for rule in (f"background: {tinted['surface']};", f"border: 1px solid {tinted['border']};",
                     f"border-radius: {tinted['radius_card']}px;", "overflow: auto;"):
            self.assertIn(rule, card)
        # A heading's icon takes the colour CSS gives it (its SVG strokes in
        # currentColor): the window's grey, untinted, as is a summary's marker.
        icon = re.search(r"\.heading-icon \{(.*?)\}", shown, re.S).group(1)
        self.assertIn(f"color: {TOKENS['text_subtle']};", icon)
        marker = re.search(r"summary::marker \{(.*?)\}", shown, re.S).group(1)
        self.assertIn(f"color: {TOKENS['text_subtle']};", marker)
        self.assertNotIn("__", shown, "every placeholder is filled")
        colours = set(re.findall(r"#[0-9a-fA-F]{3,8}\b", shown))
        self.assertTrue(colours)
        self.assertLessEqual(colours, {value for value in (*tinted.values(), TOKENS["text_subtle"])
                                       if isinstance(value, str)})

    def test_the_pages_greys_take_the_theme_colour_but_its_icons_do_not(self):
        import EMAPSSN_Tools
        from desktop.Studio_Theme import (
            THEME_COLORS, TINTED_SHADES, TOKENS, oklch_hex, set_theme_color, theme_color, tinted_tokens,
        )

        self.addCleanup(set_theme_color, theme_color())
        for color, hue in THEME_COLORS.items():
            with self.subTest(color=color):
                set_theme_color(color)
                shown = EMAPSSN_Tools.ResponsiveTextBrowser.page_html("<h3>Input</h3>", None)
                tinted = tinted_tokens()
                for name, shade in TINTED_SHADES.items():
                    # Black has no hue: its greys stay the window's.
                    self.assertEqual(tinted[name], TOKENS[name] if hue is None else oklch_hex(*shade, hue))
                body = re.search(r"^\s*body \{(.*?)\}", shown, re.S | re.M).group(1)
                self.assertIn(f"color: {tinted['text_soft']};", body)
                summary = re.search(r"^\s*summary \{(.*?)\}", shown, re.S | re.M).group(1)
                self.assertIn(f"color: {TOKENS['accent']};", summary)
                icon = re.search(r"\.heading-icon \{(.*?)\}", shown, re.S).group(1)
                self.assertIn(f"color: {TOKENS['text_subtle']};", icon)

    def test_code_chips_are_rounded_as_much_as_their_text_is_large(self):
        import EMAPSSN_Tools

        shown = EMAPSSN_Tools.ResponsiveTextBrowser.page_html("<h1><code>Sanitize_Sequences.py</code></h1>", None)
        chip = re.search(r"^\s*code \{(.*?)\}", shown, re.S | re.M).group(1)
        # The corners and the sides both follow the chip's own font size (em), so the
        # title's big chip and a table cell's small one are both clearly rounded;
        # the corners never go below 6 px.
        self.assertIn("border-radius: max(6px, 0.6em);", chip)
        self.assertIn("padding: 2px 0.4em;", chip)
        # A block's code is not a chip: its box is the block's, with no padding of its own.
        block = re.search(r"^\s*pre code \{(.*?)\}", shown, re.S | re.M).group(1)
        self.assertIn("padding: 0;", block)
        self.assertIn("background-color: transparent;", block)

    def test_the_panel_shows_its_page_in_the_windows_language(self):
        import EMAPSSN_Tools
        from PySide6.QtWebEngineWidgets import QWebEngineView

        QApplication.instance() or QApplication([])
        # The page the panel hands Chromium, taken without starting Chromium.
        browser = EMAPSSN_Tools.ResponsiveTextBrowser.__new__(EMAPSSN_Tools.ResponsiveTextBrowser)
        for language in ("zh_CN", None):
            with self.subTest(language=language), \
                    mock.patch.object(EMAPSSN_Tools, "installed_language", return_value=language), \
                    mock.patch.object(QWebEngineView, "setHtml") as shown:
                browser.setHtml("<p>帮助</p>")
                html, base_url = shown.call_args.args
                self.assertEqual(html, EMAPSSN_Tools.ResponsiveTextBrowser.page_html("<p>帮助</p>", language))
                self.assertEqual(Path(base_url.toLocalFile()), Path(EMAPSSN_Tools._SRC_DIR) / "resources")

    def test_the_panel_adapts_its_page_colours_to_dark_mode(self):
        import EMAPSSN_Tools
        from desktop.Studio_Theme import (
            THEME_COLORS, TINTED_SHADES_DARK, TOKENS, is_dark, oklch_hex, set_theme_color, theme_color, tinted_tokens,
        )

        self.addCleanup(set_theme_color, theme_color(), dark=is_dark())
        for color, hue in THEME_COLORS.items():
            with self.subTest(color=color):
                set_theme_color(color, dark=True)
                shown = EMAPSSN_Tools.ResponsiveTextBrowser.page_html("<h3>Input</h3><pre><code>x</code></pre>", None)
                tinted = tinted_tokens()
                for name, shade in TINTED_SHADES_DARK.items():
                    self.assertEqual(tinted[name], TOKENS[name] if hue is None else oklch_hex(*shade, hue))
                self.assertIn("color-scheme: dark;", shown)
                self.assertIn(f"background: {tinted['surface']};", shown)
                self.assertIn(f"background-color: {tinted['window']};", shown)
                self.assertIn(f"color: {tinted['text_soft']};", shown)
                self.assertIn(f"color: {TOKENS['text_subtle']};", shown)
                self.assertNotIn("__", shown)


if __name__ == "__main__":
    unittest.main()
