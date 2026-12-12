"""Opening the bundled browser pages: one tab per page and Viewer
(src/web_ui/Browser_Page.py), each Viewer's own URL, and the ESMFold page's
opener (src/web_ui/esmfold/esmfold_backend.py)."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from commands import agent, meta  # noqa: E402
from EMAPSSN_Viewer import MainViewer  # noqa: E402
from web_ui import Browser_Page  # noqa: E402
from web_ui.esmfold import esmfold_backend  # noqa: E402
from web_ui.Plugin_Manager import WebPageUnavailable, bundled_pages  # noqa: E402
from tests.viewer_fixtures import NO_WINDOW_STATES, WINDOW_STATES, apply_window_state  # noqa: E402


class FakeWebServer:
    def __init__(self, connected_clients=()):
        self.connected_clients = set(connected_clients)

    def has_event_client(self, client_id):
        return client_id in self.connected_clients


class BrowserPageOpeningTests(unittest.TestCase):
    @staticmethod
    def make_viewer(connected_clients=()):
        return SimpleNamespace(
            console_text=SimpleNamespace(text=""),
            main_window=object(),
            update_console_background=mock.Mock(),
            web_server=FakeWebServer(connected_clients),
            get_web_url=lambda path: f"http://localhost:49123/{path.lstrip('/')}",
        )

    def test_disconnected_client_opens_one_new_tab(self):
        viewer = self.make_viewer()
        with mock.patch.object(
            Browser_Page.Desktop_Open, "open_url", return_value=True
        ) as browser_open:
            self.assertTrue(
                Browser_Page.open_browser_page(
                    viewer, "/meta.html", "Metadata UI", "meta"
                )
            )

        browser_open.assert_called_once_with(
            "http://localhost:49123/meta.html", new_tab=True
        )
        self.assertEqual(
            viewer.console_text.text,
            "Metadata UI opened at http://localhost:49123/meta.html",
        )
        self.assertIn("meta", viewer._web_ui_pending_opens)

    def test_matching_connected_client_reports_without_opening(self):
        viewer = self.make_viewer({"meta"})
        with (
            mock.patch.object(Browser_Page.Desktop_Open, "open_url") as browser_open,
            mock.patch.object(
                Browser_Page.QMessageBox, "information"
            ) as information,
        ):
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer, "/meta.html", "Metadata UI", "meta"
                )
            )

        browser_open.assert_not_called()
        message = "Metadata UI is already open in your browser."
        self.assertEqual(viewer.console_text.text, message)
        viewer.update_console_background.assert_called_once_with()
        information.assert_called_once_with(
            viewer.main_window,
            "Browser Page Already Open",
            message,
        )

    def test_connected_client_can_report_without_dialog(self):
        viewer = self.make_viewer({"esmfold"})
        with (
            mock.patch.object(Browser_Page.Desktop_Open, "open_url") as browser_open,
            mock.patch.object(
                Browser_Page.QMessageBox, "information"
            ) as information,
        ):
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer,
                    "/esmfold.html",
                    "ESMFold Mol* UI",
                    "esmfold",
                    show_existing_dialog=False,
                )
            )

        browser_open.assert_not_called()
        information.assert_not_called()
        self.assertEqual(
            viewer.console_text.text,
            "ESMFold Mol* UI is already open in your browser.",
        )

    def test_unrelated_connected_client_does_not_suppress_opening(self):
        viewer = self.make_viewer({"agent"})
        with mock.patch.object(
            Browser_Page.Desktop_Open, "open_url", return_value=True
        ) as browser_open:
            self.assertTrue(
                Browser_Page.open_browser_page(
                    viewer, "/meta.html", "Metadata UI", "meta"
                )
            )

        browser_open.assert_called_once()

    def test_pending_open_blocks_rapid_second_click(self):
        viewer = self.make_viewer()
        with (
            mock.patch.object(
                Browser_Page.Desktop_Open, "open_url", return_value=True
            ) as browser_open,
            mock.patch.object(
                Browser_Page.QMessageBox, "information"
            ) as information,
            mock.patch.object(Browser_Page.time, "monotonic", return_value=100.0),
        ):
            self.assertTrue(
                Browser_Page.open_browser_page(
                    viewer, "/agent.html", "Agent UI", "agent"
                )
            )
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer, "/agent.html", "Agent UI", "agent"
                )
            )

        browser_open.assert_called_once()
        message = "Agent UI is already being opened in your browser."
        self.assertEqual(viewer.console_text.text, message)
        information.assert_called_once_with(
            viewer.main_window,
            "Browser Page Already Open",
            message,
        )

    def test_pending_open_can_report_without_dialog(self):
        viewer = self.make_viewer()
        viewer._web_ui_pending_opens = {"esmfold": 110.0}
        with (
            mock.patch.object(Browser_Page.time, "monotonic", return_value=100.0),
            mock.patch.object(Browser_Page.Desktop_Open, "open_url") as browser_open,
            mock.patch.object(
                Browser_Page.QMessageBox, "information"
            ) as information,
        ):
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer,
                    "/esmfold.html",
                    "ESMFold Mol* UI",
                    "esmfold",
                    show_existing_dialog=False,
                )
            )

        browser_open.assert_not_called()
        information.assert_not_called()
        self.assertEqual(
            viewer.console_text.text,
            "ESMFold Mol* UI is already being opened in your browser.",
        )

    def test_expired_pending_open_allows_retry(self):
        viewer = self.make_viewer()
        viewer._web_ui_pending_opens = {"agent": 100.0}
        with (
            mock.patch.object(Browser_Page.time, "monotonic", return_value=100.1),
            mock.patch.object(
                Browser_Page.Desktop_Open, "open_url", return_value=True
            ) as browser_open,
        ):
            self.assertTrue(
                Browser_Page.open_browser_page(
                    viewer, "/agent.html", "Agent UI", "agent"
                )
            )

        browser_open.assert_called_once()

    def test_closed_sse_connection_allows_reopening(self):
        viewer = self.make_viewer({"esmfold"})
        with (
            mock.patch.object(
                Browser_Page.QMessageBox, "information"
            ),
            mock.patch.object(
                Browser_Page.Desktop_Open, "open_url", return_value=True
            ) as browser_open,
        ):
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer,
                    "/esmfold.html",
                    "ESMFold Mol* UI",
                    "esmfold",
                )
            )
            viewer.web_server.connected_clients.remove("esmfold")
            self.assertTrue(
                Browser_Page.open_browser_page(
                    viewer,
                    "/esmfold.html",
                    "ESMFold Mol* UI",
                    "esmfold",
                )
            )

        browser_open.assert_called_once()

    def test_failed_browser_launch_clears_pending_reservation(self):
        viewer = self.make_viewer()
        with mock.patch.object(
            Browser_Page.Desktop_Open, "open_url", return_value=False
        ):
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer, "/meta.html", "Metadata UI", "meta"
                )
            )

        self.assertNotIn("meta", viewer._web_ui_pending_opens)
        self.assertEqual(
            viewer.console_text.text,
            "Could not open Metadata UI: http://localhost:49123/meta.html",
        )

    def test_unavailable_web_server_reports_without_opening(self):
        viewer = self.make_viewer()

        def unavailable(_path):
            raise RuntimeError("the web server is not running")

        viewer.get_web_url = unavailable
        with mock.patch.object(Browser_Page.Desktop_Open, "open_url") as browser_open:
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer, "/meta.html", "Metadata UI", "meta"
                )
            )

        browser_open.assert_not_called()
        self.assertEqual(viewer._web_ui_pending_opens, {})
        self.assertEqual(
            viewer.console_text.text,
            "Metadata UI unavailable: the web server is not running",
        )

    def test_browser_error_clears_pending_reservation(self):
        viewer = self.make_viewer()
        with mock.patch.object(
            Browser_Page.Desktop_Open, "open_url", side_effect=OSError("no browser")
        ):
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer, "/agent.html", "Agent UI", "agent"
                )
            )

        self.assertEqual(viewer._web_ui_pending_opens, {})
        self.assertEqual(viewer.console_text.text, "Could not open Agent UI: no browser")

    def test_connected_client_clears_a_pending_reservation(self):
        # The page connected before its reservation expired; once it closes,
        # the next click opens it again at once.
        viewer = self.make_viewer({"meta"})
        viewer._web_ui_pending_opens = {"meta": 110.0}
        with (
            mock.patch.object(Browser_Page.time, "monotonic", return_value=100.0),
            mock.patch.object(Browser_Page.QMessageBox, "information"),
            mock.patch.object(
                Browser_Page.Desktop_Open, "open_url", return_value=True
            ) as browser_open,
        ):
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer, "/meta.html", "Metadata UI", "meta"
                )
            )
            self.assertEqual(viewer._web_ui_pending_opens, {})
            viewer.web_server.connected_clients.clear()
            self.assertTrue(
                Browser_Page.open_browser_page(
                    viewer, "/meta.html", "Metadata UI", "meta"
                )
            )

        browser_open.assert_called_once_with("http://localhost:49123/meta.html", new_tab=True)

    def test_viewer_without_a_console_or_web_server_still_opens(self):
        viewer = SimpleNamespace(
            get_web_url=lambda path: f"http://localhost:49123/{path.lstrip('/')}",
            _web_ui_pending_opens=None,
        )
        with mock.patch.object(
            Browser_Page.Desktop_Open, "open_url", return_value=True
        ) as browser_open:
            self.assertTrue(
                Browser_Page.open_browser_page(
                    viewer, "/meta.html", "Metadata UI", "meta"
                )
            )

        browser_open.assert_called_once()
        self.assertEqual(list(viewer._web_ui_pending_opens), ["meta"])


class InstanceUrlRoutingTests(unittest.TestCase):
    class Viewer:
        # MainViewer's own openers, so the URLs opened are the ones production builds,
        # over the pages the bundled plugins' manifests declare.
        _open_web_ui = MainViewer._open_web_ui
        open_page = MainViewer.open_page
        web_plugin_registry = bundled_pages()

        def __init__(self):
            self.console_text = mock.Mock(text="")
            self.web_server = None

        def get_web_url(self, path):
            return f"http://127.0.0.1:49123/{path.lstrip('/')}"

        def update_console_background(self):
            pass

    def test_agent_meta_and_esmfold_use_viewer_instance_port(self):
        viewer = self.Viewer()
        expected = [
            "http://127.0.0.1:49123/agent.html",
            "http://127.0.0.1:49123/meta.html",
            "http://127.0.0.1:49123/esmfold.html",
        ]
        with tempfile.TemporaryDirectory() as temp_dir, \
                mock.patch.object(agent, "register"), \
                mock.patch.object(meta, "register"), \
                mock.patch.object(meta.cfg, "METADATA_DIR", temp_dir), \
                mock.patch("utilities.Desktop_Open.open_url") as browser_open:
            agent.run(viewer, [])
            meta.run(viewer, [])
            esmfold_backend.open_esmfold_ui(viewer)

        self.assertEqual(
            [call.args[0] for call in browser_open.call_args_list], expected
        )


class HeadlessBrowserPageTests(unittest.TestCase):
    """A headless Viewer has no screen: no browser page opens, from any command."""

    def test_the_shared_opener_opens_no_browser_and_names_where_the_page_is_served(self):
        viewer = BrowserPageOpeningTests.make_viewer()
        viewer.headless = True
        with (
            mock.patch.object(Browser_Page.Desktop_Open, "open_url") as browser_open,
            mock.patch.object(Browser_Page.QMessageBox, "information") as information,
        ):
            self.assertFalse(
                Browser_Page.open_browser_page(viewer, "/meta.html", "Metadata UI", "meta")
            )

        browser_open.assert_not_called()
        information.assert_not_called()
        self.assertEqual(
            viewer.console_text.text,
            "Could not open Metadata UI: http://localhost:49123/meta.html",
        )
        # Nothing is pending: the page was never being opened.
        self.assertFalse(Browser_Page.page_is_open(viewer, "meta"))

    def test_a_page_that_is_already_connected_is_still_reported_as_open(self):
        viewer = BrowserPageOpeningTests.make_viewer({"meta"})
        viewer.headless = True
        with mock.patch.object(Browser_Page.Desktop_Open, "open_url") as browser_open:
            self.assertFalse(
                Browser_Page.open_browser_page(
                    viewer, "/meta.html", "Metadata UI", "meta", show_existing_dialog=False
                )
            )

        browser_open.assert_not_called()
        self.assertEqual(
            viewer.console_text.text, "Metadata UI is already open in your browser."
        )

    def test_is_headless_reads_the_viewers_own_flag(self):
        self.assertTrue(Browser_Page.is_headless(SimpleNamespace(headless=True)))
        self.assertFalse(Browser_Page.is_headless(SimpleNamespace(headless=False)))
        # A stand-in with no flag is a windowed Viewer.
        self.assertFalse(Browser_Page.is_headless(SimpleNamespace()))

    def test_agent_meta_and_esmfold_commands_open_no_browser(self):
        class HeadlessViewer(InstanceUrlRoutingTests.Viewer):
            headless = True

        viewer = HeadlessViewer()
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            mock.patch.object(agent, "register"),
            mock.patch.object(meta, "register"),
            mock.patch.object(meta.cfg, "METADATA_DIR", temp_dir),
            mock.patch("utilities.Desktop_Open.open_url") as browser_open,
        ):
            agent.run(viewer, [])
            meta.run(viewer, [])
            self.assertFalse(esmfold_backend.open_esmfold_ui(viewer))

        browser_open.assert_not_called()


class ESMFoldBrowserOpeningTests(unittest.TestCase):
    def test_esmfold_page_opens_through_viewer_shared_opener(self):
        # The default suits the Fold View button; the esmfold command passes
        # show_existing_dialog=False.
        for options, show_existing_dialog in (({}, True), ({"show_existing_dialog": False}, False)):
            with self.subTest(options=options):
                viewer = SimpleNamespace(
                    _open_web_ui=mock.Mock(return_value=False), web_plugin_registry=bundled_pages(),
                    open_page=lambda client, **kwargs: MainViewer.open_page(viewer, client, **kwargs),
                )
                self.assertFalse(esmfold_backend.open_esmfold_ui(viewer, **options))

                viewer._open_web_ui.assert_called_once_with(
                    "/esmfold.html",
                    mock.ANY,
                    "esmfold",
                    show_existing_dialog=show_existing_dialog,
                )
                # The page's name, which the messages show translated.
                self.assertEqual(str(viewer._open_web_ui.call_args.args[1]), "ESMFold Mol* UI")

    def test_fold_view_button_uses_default_modal_behavior(self):
        viewer = SimpleNamespace(add_console_button=mock.Mock())
        esmfold_backend.activate(viewer)
        callback = viewer.add_console_button.call_args.args[2]

        with mock.patch.object(esmfold_backend, "open_esmfold_ui") as open_ui:
            callback()

        open_ui.assert_called_once_with(viewer)


class ViewerPageOpenerTests(unittest.TestCase):
    """MainViewer.open_page, which opens a plugin's declared page, and `meta` with no arguments."""

    def test_viewer_opener_opens_the_page_its_manifest_declares(self):
        # The address, the name and the client are the manifest's, not the Viewer's.
        for client_id, path, label in (
            ("meta", "/meta.html", "Metadata UI"),
            ("agent", "/agent.html", "Agent UI"),
            ("esmfold", "/esmfold.html", "ESMFold Mol* UI"),
        ):
            for options, expected in (({}, True), ({"show_existing_dialog": False}, False)):
                with self.subTest(client_id=client_id, options=options):
                    viewer = SimpleNamespace(_open_web_ui=mock.Mock(return_value=False), web_plugin_registry=bundled_pages())
                    self.assertFalse(MainViewer.open_page(viewer, client_id, **options))
                    viewer._open_web_ui.assert_called_once_with(
                        path, mock.ANY, client_id, show_existing_dialog=expected
                    )
                    self.assertEqual(str(viewer._open_web_ui.call_args.args[1]), label)

    def test_a_page_no_plugin_declared_is_not_opened(self):
        viewer = SimpleNamespace(_open_web_ui=mock.Mock(), web_plugin_registry=bundled_pages())
        with self.assertRaises(WebPageUnavailable):
            MainViewer.open_page(viewer, "nothing")
        viewer._open_web_ui.assert_not_called()

    def test_a_button_click_does_not_change_the_default(self):
        # A Console button connects its callback to clicked(bool), whose checked
        # flag must not reach the opener's keyword.
        from PySide6.QtWidgets import QApplication, QPushButton
        from web_ui.agent import agent_backend
        from web_ui.meta import meta_backend

        QApplication.instance() or QApplication([])
        for backend, client_id in ((agent_backend, "agent"), (meta_backend, "meta")):
            with self.subTest(backend=backend.__name__):
                viewer = SimpleNamespace(add_console_button=mock.Mock(), open_page=mock.Mock(), sidebar_buttons_to_persist=[])
                backend.activate(viewer)
                callback = viewer.add_console_button.call_args.kwargs["callback"]
                button = QPushButton()
                button.clicked.connect(callback)
                button.click()
                viewer.open_page.assert_called_once_with(client_id)

    def test_page_is_open_reports_a_connected_or_opening_page(self):
        viewer = BrowserPageOpeningTests.make_viewer({"meta"})
        self.assertTrue(Browser_Page.page_is_open(viewer, "meta"))
        self.assertFalse(Browser_Page.page_is_open(viewer, "agent"))

        viewer = BrowserPageOpeningTests.make_viewer()
        self.assertFalse(Browser_Page.page_is_open(viewer, "meta"))
        with mock.patch.object(Browser_Page.Desktop_Open, "open_url", return_value=True):
            Browser_Page.open_browser_page(viewer, "/meta.html", "Metadata UI", "meta")
        self.assertTrue(Browser_Page.page_is_open(viewer, "meta"))
        self.assertFalse(Browser_Page.page_is_open(SimpleNamespace(), "meta"))

    def make_viewer(self, connected_clients=()):
        viewer = BrowserPageOpeningTests.make_viewer(connected_clients)
        viewer._open_web_ui = lambda *args, **kwargs: Browser_Page.open_browser_page(
            viewer, *args, **kwargs
        )
        viewer.web_plugin_registry = bundled_pages()
        viewer.open_page = lambda client, **kwargs: MainViewer.open_page(viewer, client, **kwargs)
        return viewer

    def run_meta(self, viewer, portal):
        from contextlib import nullcontext

        import Viewer_Command_Portal
        from tests.command_fixtures import reported_outcomes

        context = nullcontext()
        if portal:
            context = Viewer_Command_Portal.bind(
                SimpleNamespace(portal=SimpleNamespace(viewer=viewer), report=mock.Mock())
            )
        with tempfile.TemporaryDirectory() as temp_dir, \
                mock.patch.object(meta, "register"), \
                mock.patch.object(meta.cfg, "METADATA_DIR", temp_dir), \
                mock.patch.object(Browser_Page.QMessageBox, "information") as information, \
                reported_outcomes() as (succeeded, failed), context:
            meta.run(viewer, [])
        return succeeded, failed, information

    def test_meta_reports_success_only_when_the_page_opened(self):
        viewer = self.make_viewer()
        with mock.patch.object(Browser_Page.Desktop_Open, "open_url", return_value=True):
            succeeded, failed, _ = self.run_meta(viewer, portal=False)
        succeeded.assert_called_once_with(viewer, "Opened the metadata interface.")
        failed.assert_not_called()

    def test_meta_succeeds_with_a_note_when_its_page_is_already_open(self):
        for portal, dialogs in ((False, 1), (True, 0)):
            with self.subTest(portal=portal):
                viewer = self.make_viewer({"meta"})
                with mock.patch.object(Browser_Page.Desktop_Open, "open_url") as browser_open:
                    succeeded, failed, information = self.run_meta(viewer, portal)
                browser_open.assert_not_called()
                # Nothing is left to open, so the request succeeds, with the fact as its note.
                failed.assert_not_called()
                succeeded.assert_called_once_with(
                    viewer, "The metadata interface is already open in your browser."
                )
                # A command from the MCP or the agent has nobody to dismiss a dialog.
                self.assertEqual(information.call_count, dialogs)

    def test_meta_says_when_the_page_could_not_be_opened(self):
        viewer = self.make_viewer()
        with mock.patch.object(Browser_Page.Desktop_Open, "open_url", return_value=False):
            succeeded, failed, _ = self.run_meta(viewer, portal=False)
        succeeded.assert_not_called()
        failed.assert_called_once_with(viewer, "Could not open the metadata interface.")


class WindowStateBrowserPageTests(unittest.TestCase):
    """Pages, their dialogs and the bare agent and meta commands in the four window states."""

    def test_a_page_opens_only_where_a_user_is_at_the_viewer(self):
        for state in WINDOW_STATES:
            with self.subTest(state=state):
                viewer = apply_window_state(BrowserPageOpeningTests.make_viewer(), state)
                with mock.patch.object(Browser_Page.Desktop_Open, "open_url", return_value=True) as browser_open:
                    opened = Browser_Page.open_browser_page(viewer, "/meta.html", "Metadata UI", "meta")
                self.assertEqual(Browser_Page.is_headless(viewer), state in NO_WINDOW_STATES)
                self.assertEqual(opened, state not in NO_WINDOW_STATES)
                self.assertEqual(browser_open.called, opened)
                self.assertEqual(
                    viewer.console_text.text,
                    "Metadata UI opened at http://localhost:49123/meta.html" if opened
                    else "Could not open Metadata UI: http://localhost:49123/meta.html",
                )

    def test_the_already_open_dialog_needs_a_user_to_close_it(self):
        for state in WINDOW_STATES:
            with self.subTest(state=state):
                viewer = apply_window_state(BrowserPageOpeningTests.make_viewer({"meta"}), state)
                with (
                    mock.patch.object(Browser_Page.Desktop_Open, "open_url") as browser_open,
                    mock.patch.object(Browser_Page.QMessageBox, "information") as information,
                ):
                    self.assertFalse(Browser_Page.open_browser_page(viewer, "/meta.html", "Metadata UI", "meta"))
                browser_open.assert_not_called()
                self.assertEqual(viewer.console_text.text, "Metadata UI is already open in your browser.")
                self.assertEqual(information.called, state not in NO_WINDOW_STATES)

    def run_bare(self, command, state, connected=False):
        viewer = apply_window_state(InstanceUrlRoutingTests.Viewer(), state)
        if connected:
            viewer.web_server = FakeWebServer({"agent", "meta"})
        engine = command.Command_Engine
        with tempfile.TemporaryDirectory() as temp_dir, \
                mock.patch.object(command, "register"), \
                mock.patch.object(meta.cfg, "METADATA_DIR", temp_dir), \
                mock.patch.object(Browser_Page.QMessageBox, "information"), \
                mock.patch("utilities.Desktop_Open.open_url", return_value=True) as browser_open, \
                mock.patch.object(engine, "command_succeeded") as succeeded, \
                mock.patch.object(engine, "command_failed") as failed:
            command.run(viewer, [])
        return browser_open, succeeded, failed

    def test_bare_agent_opens_the_page_or_gives_its_address(self):
        for state in WINDOW_STATES:
            with self.subTest(state=state):
                browser_open, succeeded, failed = self.run_bare(agent, state)
                failed.assert_not_called()
                [call] = succeeded.call_args_list
                if state in NO_WINDOW_STATES:
                    browser_open.assert_not_called()
                    self.assertEqual(
                        call.args[1],
                        "A Viewer with no window opens no browser page; the Agent interface is served at "
                        "http://127.0.0.1:49123/agent.html. No model request was started.",
                    )
                else:
                    browser_open.assert_called_once_with("http://127.0.0.1:49123/agent.html", new_tab=True)
                    self.assertEqual(call.args[1], "Opened the Agent interface; no model request was started.")

    def test_bare_meta_opens_the_page_or_gives_its_address(self):
        for state in WINDOW_STATES:
            with self.subTest(state=state):
                browser_open, succeeded, failed = self.run_bare(meta, state)
                failed.assert_not_called()
                [call] = succeeded.call_args_list
                if state in NO_WINDOW_STATES:
                    browser_open.assert_not_called()
                    self.assertEqual(
                        call.args[1],
                        "A Viewer with no window opens no browser page; the metadata interface is served at "
                        "http://127.0.0.1:49123/meta.html.",
                    )
                else:
                    browser_open.assert_called_once_with("http://127.0.0.1:49123/meta.html", new_tab=True)
                    self.assertEqual(call.args[1], "Opened the metadata interface.")

    def test_a_page_already_open_is_reported_the_same_in_every_state(self):
        for state in WINDOW_STATES:
            with self.subTest(state=state):
                browser_open, succeeded, failed = self.run_bare(agent, state, connected=True)
                browser_open.assert_not_called()
                failed.assert_not_called()
                self.assertEqual(
                    succeeded.call_args.args[1],
                    "The Agent interface is already open; no model request was started.",
                )

    def test_without_a_web_server_a_bare_command_still_fails_in_every_state(self):
        for command in (agent, meta):
            for state in WINDOW_STATES:
                with self.subTest(command=command.__name__, state=state):
                    viewer = apply_window_state(InstanceUrlRoutingTests.Viewer(), state)
                    viewer.get_web_url = mock.Mock(side_effect=RuntimeError("bind failed"))
                    engine = command.Command_Engine
                    with tempfile.TemporaryDirectory() as temp_dir, \
                            mock.patch.object(command, "register"), \
                            mock.patch.object(meta.cfg, "METADATA_DIR", temp_dir), \
                            mock.patch("utilities.Desktop_Open.open_url", return_value=True), \
                            mock.patch.object(engine, "command_succeeded") as succeeded, \
                            mock.patch.object(engine, "command_failed") as failed:
                        command.run(viewer, [])
                    succeeded.assert_not_called()
                    failed.assert_called_once()


if __name__ == "__main__":
    unittest.main()
