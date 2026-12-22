# Bundled Web-Utility Plugins

The Viewer discovers trusted web-utility descriptors once during startup from
standalone plugin subpackages (`src/web_ui/<id>/plugin.py`) as well as drop-in
descriptors in `src/web_ui/plugins/<id>.py`. Discovery parses each descriptor with
Python's AST and does not import its backend until the manifest has passed
validation. User-installed plugin directories and runtime hot reloading are not
supported.

Each bundled web plugin lives in its own standalone subpackage under
`src/web_ui/<id>/` (containing `__init__.py`, `plugin.py`, `<id>_backend.py`,
any plugin-specific Python helpers, `<id>.html`, and sibling `<id>_*.js`
scripts). Removing any single `src/web_ui/<id>/` directory cleanly removes that
plugin without affecting the Viewer, the web server, or the remaining plugins.

A plugin declares itself. Its manifest says which pages it serves and what each
page needs; its backend registers what the page talks to. The web server, the
command portal, the Viewer's page opener and the translation update read those
declarations, so adding a plugin changes none of them.

## Descriptor contract

Each descriptor is a Python file containing one literal `WEB_PLUGIN`
dictionary and no required executable code:

```python
WEB_PLUGIN = {
    "api_version": 1,
    "id": "example",
    "backend": "web_ui.example.example_backend",
    "register": "register_backend",
    "pages": [
        {
            "path": "/example.html",
            "label": "Example UI",
            "client": "example",
            "themed": True,
            "csp": {"connect-src": ["https:"]},
            "i18n": {
                "context": "ExamplePage",
                "files": ["web_ui/example/example.html", "web_ui/example/example_*.js"],
            },
        },
    ],
}
```

The four fields `api_version`, `id`, `backend` and `register` are required, and
`pages` is optional (a plugin may serve actions and API routes only). Unknown
fields are rejected. The ID must begin with a lowercase letter and contain only
lowercase letters, digits, and underscores. Plugin IDs must be unique.

The manifest stays a literal. It is read without importing anything, so tools
that run without the application (the translation update, the tests) read it
too.

### Pages

Each entry of `pages` declares one browser page. Unknown fields are rejected, and
every value is checked.

| Field | Required | Meaning |
| --- | --- | --- |
| `path` | yes | The URL the page is served at: an `.html` file made of plain path segments, not under `/api/` or `/fonts/`. It is a file of the plugin's own subpackage `src/web_ui/<id>/` (or flat under `src/web_ui/`) named for the plugin (`/<id>.html` or `/<id>_<name>.html`), or a file of one of the plugin's own static routes (`/example_resource/page.html`); it cannot be in another plugin's route. |
| `label` | yes | What the opener's console lines and dialogs call the page, in English: up to 80 characters, without braces or line breaks. It is shown translated, as a console `Message`, and the translation update lists it from the manifest. |
| `client` | yes | The id the page's event stream connects with (`/api/events?client=<id>`): 1 to 64 characters of `a-z`, `0-9`, `_` and `-`. It is how the Viewer tells that the page is open, and how `viewer.open_page` names it. One page has one client. |
| `themed` | no | `True` for a page that takes the Viewer's Studio theme colour, appearance seed, and high contrast mode: the server ends its head with the theme's custom properties, and when `APPEARANCE_MODE` is explicitly `"light"` or `"dark"`, inserts `<meta name="ssn-default-theme" content="...">` at the start of `<head>` so the page's early theme script matches Config's forced appearance whenever `localStorage.ssn_theme` is unset. In high contrast mode the properties carry its darker greys, and the page's `<html>` is marked `data-contrast="high"` for rules of its own, such as `:root[data-contrast="high"] { ... }`. Default `False`. |
| `initial_state` | no | `False` for a page that does not read the Viewer's whole state: the first message of its event stream is then `{"type": "init", "data": null}` instead of the state, which at 44,000 sequences is about 9 MB. Default `True`. |
| `approves_commands` | no | `True` for a page that can approve or discard reviewed portal commands (`Viewer_Command_Portal.decide`). While such a page's event stream is connected, a reviewed command waits for approval even when the Viewer shows no window. Default `False`. |
| `csp` | no | The relaxations of the base Content-Security-Policy the page needs, as `{directive: [sources]}`. Only the relaxations the Viewer allows are accepted (see below). |
| `i18n` | no | `{"context": ..., "files": [...]}`: the catalog context of the page's texts, and the files that hold them, relative to `src/`. A name may hold `*` and `?` to name several files, as in `web_ui/example/example_*.js`. A file belongs to one page, and a context to one plugin. |

A plugin whose page marks its texts (`data-i18n`, `t("...")`; see
`web_ui/Page_Texts.py`) must name every file that holds them, or the page stays
in English. The translation update fails when a manifest cannot be read, and
`tests/test_web_plugin_discovery.py` fails when a script with marked texts is
declared by no page.

The tables the server keeps by file (the policy, the theme and the texts) are
keyed by the page's absolute path, so a page's relaxations belong to the file the
plugin serves it from: a file of the same name that another route or folder
serves does not get them.

### The backend

The backend must expose the declared `register` callable:

```python
from utilities.Localization import Message
from web_ui.Plugin_Manager import ensure_registry


def register_backend(registry, viewer):
    registry.register_action(
        "example", "example_action", lambda data: handle_action(viewer, data)
    )
    registry.register_static_route(
        "example", "/example_resource/", EXAMPLE_RESOURCE_DIRECTORY
    )
    registry.register_api_route(
        "example", "/api/example/check", handle_check,
        methods=("POST",), max_body=1024 * 1024,
        size_error=Message("The file must be nonempty and at most 1 MiB."),
    )
    registry.register_state_provider("example", "state", extend_initial_state)


def handle_check(request):
    # request.method, .path, .query, .headers and .body (the bytes of a POST)
    return 200, {"size": len(request.body)}


def activate(viewer):
    viewer.add_console_button(
        "exampleBtn", "Example", lambda: viewer.open_page("example"), "Open Example", icon="sparkles"
    )


def register(viewer):
    # Compatibility entry point for commands and existing imports.
    registry = ensure_registry(viewer)
    register_backend(registry, viewer)
    registry.registered_plugins.add("example")
    return activate(viewer)
```

`register_backend` is called automatically and must be idempotent. It should
only connect backend capabilities; it must not open a browser, add a Console
button, create output directories, start a model, or perform other activation
work.

A plugin can add a part to the Viewer's inspection snapshots, the frozen copies
an MCP client reads, with `registry.register_snapshot_part(plugin_id, name,
overview=..., capture=..., queries=..., summary_arguments=...)`:

- `overview(viewer)` returns a small dict that every snapshot's summary shows
  under `parts[name]`; it must stay cheap (read no file, build nothing).
- `capture(viewer, options, budget_bytes)` runs on the Viewer's Qt thread when a
  summary asks for the part, and returns a dict that holds the frozen data and a
  small `summary` dict. The snapshot charges its size to its memory budget; raise
  `ValueError` to refuse in words. The part's `summary` joins its overview as `captured`.
- `queries` maps the name of an inspection action to
  `handler(frozen, snapshot_data, indices, args)`, which returns the rows of a page
  (an iterator, or an object with `rows_from(offset)` that need not make the rows
  before it). The snapshot pages them with its cursor and size rules.
- `summary_arguments` maps the summary action's arguments the part reads to
  `"switch"` (asks for the part; exactly one) or `"option"` (handed to `capture`
  in `options`, by that name).
- `capability` (default `<name>_snapshots_v1`) is listed in the session's
  `inspection_capabilities`, and in the summary of a snapshot that holds the part.
- `labels` (optional) maps a label namespace to `resolve(frozen, snapshot_data, value)`,
  which returns the mask of the snapshot's nodes that the selection-expression label
  `#namespace:value#` names, so `create_subset` takes it. A part that was not captured
  refuses the label and says which summary argument asks for it.

A plugin can also let the commands take such a label in the live Viewer, with
`registry.register_label_namespace(plugin_id, namespace, resolve)`. `resolve(viewer, value)`
returns the mask of the network's nodes the label `#namespace:value#` names, or `(mask, note)`
where the note says what it was read against (the command's result repeats it), and raises
`ValueError` with a `Message` when the value names nothing, which fails the command and changes
nothing. A label whose text before its first colon is a declared namespace belongs to the plugin,
and a custom group named like one makes the expression fail as ambiguous. The expression
engine names no namespace: the commands pass `Command_Engine.label_providers(viewer)`.

The Viewer's inspection code and web server work from what the registry
declares and name no part. The MCP server's contract (`mcp_server/core/Workflow_Dispatch.py`)
is static: a declared action and argument also need an entry there.

`activate` is not part of the manifest. The Viewer never calls it when it starts:
the plugin's command calls it, through the backend's `register(viewer)`, when the
command runs (a `<command> --register-only` also does, when a session loads). It
retains command-driven UI behavior and may be called more than once, so the
Viewer-side button identifier must remain stable. An earlier manifest named it in
an `activate` field; the field did nothing and is now refused.

To open a page, call `viewer.open_page("<client>")`, or
`viewer.open_page("<client>", show_existing_dialog=False)` where nobody is at the
Viewer to dismiss the dialog that says the page is already open. The address, the
label and the client are the manifest's. The call raises
`WebPageUnavailable` when no plugin registered a page of that client, and returns
whether the page opened.

`add_console_button(name, label, callback, tooltip=None, icon=None)` registers a
button for the second header row of the Console window, which shows each
registered button with its icon (the name of a bundled Lucide icon) and its
label, in the order they were registered. `label` and `tooltip` are translated
texts, and a click calls `callback` with no argument. A button registered while
the Console is open appears in it at once, and one registered before it opens is
there when it does; the row is not shown while nothing is registered. A call that
finds the name already registered changes nothing. The Console window names no
page or command: it shows what is registered. A plugin that should come back when
a session loads adds the name of its command to `viewer.sidebar_buttons_to_persist`
(the list keeps its name from the days the buttons were in a sidebar), and its
command module declares `CONSOLE_BUTTON = True` (see `src/commands/__init__.py`).
The Viewer runs `<command> --register-only` once for each such name, and drops any
other entry of the list with one warning line in the Console.

## Registration rules

- Action names are global. A second plugin cannot replace an action owned by a
  different plugin.
- Static route prefixes must begin with `/` and are normalized to end with `/`.
  `/api/` and `/fonts/` are reserved, and route prefixes from different plugins
  cannot overlap.
- A static route, like the bundled pages' own folder `src/web_ui/` (and each
  plugin subpackage `src/web_ui/<id>/`, from which `Web_Server.resolve_web_file`
  serves `/<id>.html` and `/<id>_*.js`), sends only
  the kinds of file in `MIME_TYPES` (`Web_Server.py`): pages, scripts,
  stylesheets, JSON, images, fonts, Markdown and `.pdb` structures. A file of
  any other extension in its directory, a Python source among them, is
  answered as a missing file. A plugin whose page loads another kind adds its
  extension and content type to `MIME_TYPES`.
- An API route is registered with
  `register_api_route(plugin_id, path, handler, methods=("GET",), *, max_body=None, content_types=None, size_error=None)`.
  Its path is under `/api/<plugin_id>/`, which is the only part of `/api/` a
  plugin may take: `/api/action`, `/api/events` and `/api/mcp/` are the
  server's, and a plugin of one of those names registers no API route. A path that
  ends with `/` answers everything below it, and any other path only itself; an
  exact path wins, then the longest prefix. `methods` are `GET` and/or `POST`. The
  handler gets an `ApiRequest` and answers `(status, payload)` or
  `(status, payload, headers)`, and the server sends the payload as JSON. A
  `ValueError` it raises is a 400 with its text in the Viewer's language, a
  `TimeoutError` is a 503, and any other error a 500. A plugin that registers its
  own route again replaces it, as `register_backend` runs again when the plugin's
  command does.
- A state provider receives `(viewer, state)` and must return a mapping. State
  providers run in deterministic `(plugin_id, provider_name)` order whenever an
  SSE client requests initial Viewer state. The Viewer's own state holds the
  network and the metadata; what only a plugin's page needs (the Agent's model, for
  one) is that plugin's provider's.
- Registration is atomic per plugin. If import or registration fails, all
  static routes, API routes, actions, pages, state providers, snapshot parts and
  label namespaces added by that plugin are rolled back; startup continues with
  the remaining plugins and prints a diagnostic.
- Static routes may point to an output directory that does not yet exist. Create
  output directories only when the corresponding operation runs.

## Following the network from a page

A page that draws something beside the network (Tree View is the bundled example)
needs to hear when the network changes, and to change the Viewer's selection. The
Viewer offers three generic hooks for the first, and the plugin's own actions and
routes do the rest. None of them names a page or a plugin.

- **`viewer.node_update_listeners`** is a list of callables that take no argument.
  The Viewer calls each at the end of `update_nodes()`, the redraw that follows a
  change of colour, visibility or selection state. A listener that raises is
  reported in the Console as a warning and does not stop the others or the
  drawing. A plugin appends its listener from `register_backend` (once, however
  often that runs), and the listener should do nothing until a page of the plugin
  is connected: the redraw is frequent. Tree View's listener fingerprints exactly
  what its colour route would send, and announces a change only when the
  fingerprint differs, once, shortly after the last of a burst of redraws.
- **The `alignment_changed` event** is broadcast to every event client when
  `load_global_alignment` has loaded an alignment. It carries nothing: a page that
  shows what the alignment holds asks its routes again. A Viewer with no web
  server skips the broadcast.
- **The `threshold_changed` event** carries `value`, the score the Viewer's
  threshold slider is at (the lowest score of the edges it draws). It is broadcast
  whenever the slider or the threshold box changes it, shortly (about 0.1 s) after
  the last change of a burst, so a drag sends one event per pause and not one per
  step, and only while a page is connected. A page that shows what the threshold
  means follows it through this event, and reads the value when it opens from its
  own route (Tree View's `/api/tree/data` carries it with the tree); the event
  names no page. Tree View draws its cut line from it.

The Viewer already broadcasts `selection_changed {indices}` and
`highlight_row {index}` (`index` is `null` to clear) in Viewer node numbers. A
page that follows them reads its events from `/api/events?client=<id>`; the first
message on that stream is the Viewer's whole state and can be large, so a page
that needs only a few event types should recognise them by the start of the
message and leave the rest unparsed.

A page that changes the Viewer registers an action and posts it to
`/api/action` as JSON (`{"action": "<name>", ...}`). Tree View registers
`tree_select` (`indices` and a `mode` of `replace`, `add` or `toggle`) and
`tree_focus` (`index`), which validate every number, drop hidden nodes and
duplicates, and then do what a box selection or a click on a node does. An action
is not a command, and a command reads the selection through
`Command_Engine.command_selection(viewer)`, never `viewer.selected_indices`. What
only the page needs to read (the tree, the node colours, the current selection)
is a plugin API route under `/api/<plugin_id>/`, answered as JSON: the page asks
for the state it needs and the event only says that it changed.

A page that sends something big (Tree View also registers a `tree_upload` action for it) and needs the answer in the same reply uses a POST
route instead of an action, which is answered with nothing but its acceptance. Tree View
posts a tree it has read from a file to `/api/tree/upload`, registered with
`methods=("POST",)`, `content_types=("application/json",)` and a `max_body` of the
server's action limit; the reply says how the tree matched the network and holds the
state the page then draws. When the Viewer has an active layout cache folder, Tree View persists uploaded trees and their rooting metadata under `<layout_cache_dir>/trees/` (with an atomic `index.json` manifest) so they reopen across sessions; without a cache folder, the tree stays in memory for the current session only. The same checks as for an action apply: the request's origin,
size and `Content-Type` are checked by the server, and every number and name by the handler.

## What stays central, and why

The plugins declare what is theirs. What protects the Viewer stays in the core,
because a plugin cannot be trusted to hold itself to it:

- **The same-origin guard.** Every route, plugin or not, is refused with a 403
  when its `Origin`, `Sec-Fetch-Site` or `Host` does not name the Viewer, before
  anything is routed (`Web_Server.py`). A web page the user visits could
  otherwise drive an action through a plain cross-origin request, or a rebound DNS
  name read the Viewer's state.
- **The size and the type of a body.** For a POST, the server checks the body's
  length (`max_body`, and a body must have at least a byte) and, if the route
  names them, its `Content-Type`, before the handler runs; a body it refuses is not
  read into memory.
- **The Content-Security-Policy.** The base policy is the server's
  (`Web_Server.PAGE_POLICY`), and a page may relax it only as far as
  `Plugin_Manager.ALLOWED_CSP_RELAXATIONS`: `'unsafe-eval'` in `script-src`
  (Mol*'s encoder), and `https:` and `data:` in `connect-src`. A manifest that asks
  for anything else is refused with a message naming what it asked for. Inline
  scripts are always allowed by their hash only.
- **Where files are served from.** Static routes and the web folder serve a file
  only through `Web_Server.contained_path` (no `..`, no links out), and only kinds
  of file in `MIME_TYPES`.
- **`/api/action`, the event stream and the MCP bridge.** The page-to-Viewer
  action channel dispatches to the registered actions, and its content-type rule
  and size limit are the server's; `/api/mcp/` is authenticated by the Viewer's
  token. A plugin registers actions and routes, not these.
- **The reserved prefixes** `/api/` and `/fonts/`, and which plugin may take which
  name (a page of the web folder is named for its plugin; a page in a route is in
  its own plugin's).

## Adding a bundled utility

1. Create a standalone plugin subpackage under `src/web_ui/<id>/` with
   `__init__.py`, `<id>_backend.py` implementing `register_backend` (and
   `activate`, `register` if a command or a button brings the utility up), and
   the page's HTML and JS files (`<id>.html`, `<id>_*.js`).
2. Add its literal `WEB_PLUGIN` descriptor as `src/web_ui/<id>/plugin.py` (or as
   a drop-in file under `src/web_ui/plugins/<id>.py`), declaring its backend,
   pages, theme, CSP relaxations, and `i18n` files.
3. Add or update the Viewer command that activates the utility when requested.
4. Add focused tests for discovery, registration, initial state, command
   activation, and any routes or actions introduced by the plugin.

No edit to `EMAPSSN_Viewer.py`, `Viewer_Command_Portal.py`, `Web_Server.py`,
`Page_Texts.py` or `Update_Translations.py` is required for subsequent bundled
utilities that follow this contract: the server's policy, theme and texts, the
command portal's approval clients, the translation catalog's page texts and
labels, and the Viewer's page opener are read from the manifest.
`tests/test_web_plugin_discovery.py` serves a plugin that exists only in a
temporary tree through the real server to show it, and scans the central web code
for the name of any bundled page, plugin or backend.
