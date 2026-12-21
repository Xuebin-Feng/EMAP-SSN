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

import math
import re
from typing import NamedTuple, Optional

import numpy as np
import matplotlib.colors as mcolors
import EMAPSSN_Config as cfg
import Command_Engine
from desktop.Node_Colors import (
    NOISE_COLOR,
    clear_key,
    declare_categories,
    key_has_non_opaque_alpha,
    key_state,
    reset_key_alpha,
)
from desktop.Viewer_Colors import resolve_viewer_color
from utilities.Localization import JoinedMessage, Message
from desktop.Command_Metadata import argument, choice, entry, plain_choices, EXPRESSION

# --- What this command declares about itself ---
# Changes only the view.
AGENT_POLICY = 'run'

CATALOG_ENTRY = entry('Apply color, alpha, scale, shape, or preset styling to visible nodes, or reset node styles.',
    argument('action', 'Optional subcommand: presets prints the available built-in style presets and their exact values; reset restores all four node style attributes (color, alpha, size, and shape) or only the specified style sub-targets (color, alpha/opacity, size, shape).',
        choice('presets'), choice('reset')),
    argument('expression', EXPRESSION + ' Omission targets the selected nodes, and is allowed only when the command has one target; with several targets every target needs its expression ($sele$ for the selected nodes).'),
    argument('attributes', 'The attributes of one target as a set, written with literal angle brackets: <ITEM,ITEM,...> or <ITEM ITEM ...>, holding 1 to 5 items in any order: at most one preset, one color, one alpha, one scale and one shape. Separate the items all with commas (spaces around the commas are ignored) or all with spaces, never both. An attribute left out stays as each node has it. A preset supplies base values and any explicit attribute on the same target cleanly overrides that field. A set follows its expression as a word of its own or glued to it (#cluster_1# <red,50%> or #cluster_1#<red 50%>); with no expression it targets the selected nodes (only as the one target of a command). Nothing in a set is read as an expression, so <C53> is a color. An empty set, a set never closed, a mixed-separator set, two presets, two explicit items of one kind, an unknown item and a set beside loose attributes for one target are refused and nothing changes.'),
    argument('preset', 'Optional reserved style preset supplying base visual attributes. Explicit attributes on the same target override the corresponding preset fields (in any order). noise applies cluster-noise translucent gray (#cccccc, 40% opacity) while leaving size and shape unchanged; default restores the live configured default color, 100% opacity, 1x size, and disc shape.',
        choice('noise'), choice('default')),
    argument('color', 'Optional Matplotlib color name or hex color; at least one visual attribute or preset is needed. A color alone keeps each node\'s alpha. An 8-digit hex such as #ff000080 sets the color and the alpha. Outside a set, a valid selection expression takes precedence, so C53 selects cysteine 53 and x2 selects residue X at position 2.'),
    argument('alpha', 'Optional opacity: a number from 0 to 100 followed by %, e.g. 50%, 12.5% or 0%. An alpha alone keeps each node\'s color; 100% makes translucent nodes opaque again. A bare number such as 0.5 is not an alpha: it is read as a gray color. Not combinable with an 8-digit hex color for one target.'),
    argument('scale', 'Optional multiplier of the configured node size: a finite, non-negative number followed by x, e.g. 2x, 0.5x or 0x.'),
    argument('shape', 'Optional VisPy marker token; circle and triangle are explicit parser aliases. Symbols such as * and + are shapes, not wildcards.',
        choice('disc', 'circle'), choice('arrow'), choice('ring'), choice('clobber'), choice('square'), choice('x'),
        choice('diamond'), choice('vbar'), choice('hbar'), choice('cross'), choice('tailed_arrow'),
        choice('triangle_up', 'triangle'), choice('triangle_down'), choice('star'), choice('cross_lines'),
        *plain_choices('o', '+', '++', 's', '-', '|', '->', '>', '^', 'v', '*')))

# The Agent's instructions for this command, numbered in the order given (desktop.Command_Metadata).
AGENT_PROMPT_ORDER = 10
AGENT_PROMPT = """
`style [EXPRESSION] <ATTRIBUTES> [EXPRESSION <ATTRIBUTES> ...] | style presets | style reset [SUBTARGET ...]`
- `<ATTRIBUTES>` is typed with its angle brackets: 1 to 5 items, at most one each of PRESET, COLOR, ALPHA, SCALEx and SHAPE, in any order, all comma-separated (`<red,50%,star>`) or all space-separated (`<red 50% star>`), never mixed. It follows its expression, spaced or glued (`#cluster_1#<red,50%>`); alone it targets the current mouse selection, but only when it is the command's one target; with several targets every target needs its expression (`$sele$` for the selection).
- Built-in PRESET names: `noise` (translucent gray `#cccccc` at `40%` opacity, leaving size and shape unchanged — ideal for fading background or non-target nodes) and `default` (live configured default node color at `100%` opacity, `1x` size, and `disc` shape). Explicit attributes alongside a preset on the same target cleanly override those fields in any order (`<noise,20%>`, `<default,1.5x>`). `style presets` lists all presets in the Console.
- COLOR is a color name or hexadecimal (8 digits also set alpha); ALPHA is `0%` to `100%`, and a color alone keeps each node's alpha; SCALEx sets node size to SCALE times the default node size (not cumulative); SHAPE accepts `circle`, `square`, `triangle`, `diamond`, `star`, `cross`, `x`, `hbar`, or `vbar`.
- Each target needs at least one attribute or preset; add none unrequested. Loose attributes without a set (`#cluster_1# red 50% star`, `!#cluster_1# noise`) also work (one preset and at most one explicit item of each kind per target), never beside a set for one target; there complete valid selection expressions take precedence over colors and, in `spectrum`, colormap names (`C53` is a residue selection, `x2` residue X at position 2, never a scale).
- A scale must be finite and non-negative (`-2x`, `nanx`, `infx` fail). `0x` makes the targeted nodes zero-sized, visually absent but not hidden, and `reset sizes` (or `style reset size`) restores them; use `hide` when the user asks to hide nodes.
- `style reset` restores all four node style attributes (`color`, `alpha`, `size`, `shape`) in one undoable step (same as `reset style`). `style reset <color|alpha|opacity|size|shape ...>` resets only those style sub-targets.
"""


# The five kinds of item that set a node's look.
_PRESET, _COLOR, _ALPHA, _SCALE, _SHAPE = 'preset', 'color', 'alpha', 'scale', 'shape'

_SHAPE_SYMBOLS = ['disc', 'arrow', 'ring', 'clobber', 'square', 'x', 'diamond', 'vbar', 'hbar',
                  'cross', 'tailed_arrow', 'triangle_up', 'triangle_down', 'star', 'cross_lines',
                  'o', '+', '++', 's', '-', '|', '->', '>', '^', 'v', '*']

_SHAPE_ALIASES = {
    'circle': 'disc',
    'triangle': 'triangle_up',
}

# Subcommands accepted as the first word of `style`.
_STYLE_SUBCOMMANDS = ('reset', 'help', 'presets')

# Allowed targets for `style reset [subtargets...]`.
_STYLE_RESET_TARGETS = (
    'style', 'styles',
    'color', 'colors',
    'alpha', 'alphas', 'opacity', 'opacities',
    'size', 'sizes',
    'shape', 'shapes',
)


class _StylePreset(NamedTuple):
    """Named bundle of base visual attributes; None fields leave the node's current value."""
    name: str
    description: str
    rgb: Optional[tuple] = None
    alpha: Optional[float] = None
    scale: Optional[float] = None
    shape: Optional[str] = None
    dynamic_color: Optional[str] = None


_STYLE_PRESETS = {
    'noise': _StylePreset(
        name='noise',
        description='Translucent gray matching cluster noise (keeps size & shape).',
        rgb=(float(NOISE_COLOR[0]), float(NOISE_COLOR[1]), float(NOISE_COLOR[2])),
        alpha=float(NOISE_COLOR[3]),
    ),
    'default': _StylePreset(
        name='default',
        description='Configured default node style (live default color, 100%, 1x, disc).',
        alpha=1.0,
        scale=1.0,
        shape='disc',
        dynamic_color='INITIAL_NODE_COLOR',
    ),
}

# A color Matplotlib reads with its own alpha: #RGBA and #RRGGBBAA, and "none".
_COLOR_WITH_ALPHA = re.compile(r'#(?:[0-9a-fA-F]{4}|[0-9a-fA-F]{8})\Z')

# Where an expression's own delimiters end: a header text, a file, a label, metadata.
_DELIMITER_ENDS = {'"': '"', '@': '@', '#': '#', '{': '}'}


def _resolved_default_rgba(viewer=None):
    """Live RGBA of INITIAL_NODE_COLOR resolved for the current Studio Light/Dark mode."""
    if viewer is not None and callable(getattr(viewer, '_viewer_color', None)):
        color_spec = viewer._viewer_color('INITIAL_NODE_COLOR')
    else:
        color_spec = resolve_viewer_color('INITIAL_NODE_COLOR', cfg_module=cfg)
    return mcolors.to_rgba(color_spec)


def _preset_rgb(preset, viewer=None):
    """Resolve ``preset``'s RGB tuple at execution time, or None when unchanged."""
    if preset.dynamic_color is not None:
        if viewer is not None and callable(getattr(viewer, '_viewer_color', None)):
            color_spec = viewer._viewer_color(preset.dynamic_color)
        else:
            color_spec = resolve_viewer_color(preset.dynamic_color, cfg_module=cfg)
        return tuple(float(channel) for channel in mcolors.to_rgba(color_spec)[:3])
    return preset.rgb


def _format_preset_fields(preset):
    """Return ``(color_hex, alpha_str, scale_str, shape_str)`` for display in help and tables."""
    rgb = _preset_rgb(preset)
    color_str = mcolors.to_hex(rgb) if rgb is not None else '-'
    alpha_str = f"{preset.alpha * 100:g}%" if preset.alpha is not None else '-'
    scale_str = f"{preset.scale:g}x" if preset.scale is not None else '-'
    shape_str = preset.shape if preset.shape is not None else '-'
    return color_str, alpha_str, scale_str, shape_str


def _presets_help_lines():
    """Generate the Style Presets lines inserted into ``print_help()``."""
    lines = []
    for preset in _STYLE_PRESETS.values():
        color_str, alpha_str, scale_str, shape_str = _format_preset_fields(preset)
        parts = []
        if color_str != '-':
            parts.append(f"{color_str} (live)" if preset.dynamic_color else color_str)
        if alpha_str != '-':
            parts.append(alpha_str)
        if scale_str != '-':
            parts.append(scale_str)
        if shape_str != '-':
            parts.append(shape_str)
        summary = ', '.join(parts)
        lines.append(f"\n      {preset.name:<10} {summary}")
        lines.append(f"\n                 {preset.description}")
    return ''.join(lines)


def _print_presets_table(viewer):
    """Print the formatted preset table to the Console (`style presets`)."""
    rule = '=' * 90
    print(f"\n{rule}")
    print("--- Available Style Presets ---")
    print(rule)
    print(f"| {'Preset':<10} | {'Color':<9} | {'Alpha':>6} | {'Scale':>6} | {'Shape':<6} | Description")
    print(f"|{'-' * 12}+{'-' * 11}+{'-' * 8}+{'-' * 8}+{'-' * 8}+{'-' * 37}")
    for preset in _STYLE_PRESETS.values():
        color_str, alpha_str, scale_str, shape_str = _format_preset_fields(preset)
        print(
            f"| {preset.name:<10} | {color_str:<9} | {alpha_str:>6} | "
            f"{scale_str:>6} | {shape_str:<6} | {preset.description}"
        )
    print(rule)
    print("Note: '-' leaves that attribute unchanged. Explicit attributes override preset fields,")
    print("      e.g. style !#cluster_1# <noise, 20%> or style #cluster_2# <default, 1.5x>.\n")

    msg = Message("Listed %n style preset(s) in console.", n=len(_STYLE_PRESETS))
    if hasattr(viewer, 'console_text'):
        Command_Engine.show_status(viewer, msg)
    Command_Engine.command_succeeded(viewer, msg)


def print_help():
    print("""
    Node Styling Tool
    =================
    Usage: style [EXPR] <ATTRIBUTES> [EXPR <ATTRIBUTES> ...]
           style [EXPR] COLOR ALPHA SCALE SHAPE     (loose shorthand, see below)
           style presets
           style reset [style | color | alpha | opacity | size | shape ...]
           style help

    Description:
      Colors, makes translucent, scales, changes the shapes of, or applies
      presets to visible nodes using complex boolean expressions.

      * QUICK USE: If no expression is provided, the command automatically targets
        the nodes currently selected in the viewer using your mouse. That works only
        for a command with one target; with several targets, every target needs its
        expression (write $sele$ for the selected nodes).

      * To restore defaults, use 'style reset' / 'reset style' (all four style
        attributes), or target specific attributes with 'style reset color',
        'style reset alpha', 'style reset size', 'style reset shape' (or the
        corresponding 'reset <target>' commands).

    Attribute sets:
      The attributes of one target go in a set: <ITEM,ITEM,...> or <ITEM ITEM ...>,
      written literally with the angle brackets. A set holds 1 to 5 items, in any
      order, at most one preset and one explicit item of each kind. Separate the
      items all with commas (spaces around the commas are ignored) or all with
      spaces, never with both. An attribute left out stays as each node has it.
        1. Color: Name (red, blue) or Hex (#ff0000). An 8-digit hex (#ff000080)
           also sets the alpha. A color alone keeps each node's alpha.
        2. Alpha: A number from 0 to 100 suffixed with % (50%, 12.5%, 0%). An alpha
           alone keeps each node's color. Use 100% to make nodes opaque again.
           A bare 0.5 is not an alpha: it is read as a gray color.
        3. Scale: Suffix with 'x' (e.g., 2x, 0.5x, 0x). Scales must be finite and
           non-negative, and small enough to give a finite node size.
           Old x2 scale syntax is removed; x2 now selects residue X at position 2.
        4. Shape: circle, square, triangle, star, diamond, cross, vbar, hbar, x
           (The shapes > and -> end a word, so in a set written with spaces
           name them arrow and tailed_arrow.) Symbols such as * and + are shapes
           (VisPy markers), not wildcards.
        5. Preset: A built-in preset name (see Style Presets below). Explicit
           attributes on the same target override the preset's matching fields
           in any order (e.g., <noise, 20%> or <20%, noise>).
      A set follows its expression as a word of its own (#cluster_1# <red,50%>)
      or glued to it (#cluster_1#<red 50%>). With no expression before it, a set
      targets the selected nodes, if it is the command's one target. Give a target
      one set, and start the next target with an expression. Inside a set no
      expression is read, so C53 is a color.

    Style Presets:
      <registered style presets>
      Run 'style presets' to print the full preset table.

    Loose shorthand:
      Without a set, the items of a target may follow its expression directly
      (#cluster_1# red 50% 2x star, or !#cluster_1# noise 20%). Valid selection
      expressions take precedence over colors and other modifiers there. A target
      takes at most one preset and one explicit item of each kind; a second item
      of a kind is refused, so write 0.5 as 50% (a bare number is a gray color).
      A target uses either a set or loose items, never both.

    Expression Targets (Do NOT use spaces inside expressions!):
      1. AA Position:  [AA][Pos] (e.g., P106, _100 for gap), or ([AA...])[Pos]
                       for alternatives (e.g., (RHK)71); negative positions require
                       parentheses (e.g., K(-1), (RHK)(-1))
      2. Header Text:  "[Text]"  (e.g., "3HMU", "*4A6T*")
      3. File Search:  @[File]@  (e.g., @my_list.txt@)
      4. NCBI/PDB:     @[NCBI][File]@ or @[PDB][File]@ (Regex extraction)
      5. Labels:       #[Name]#  (e.g., #cluster_1#, #noise#, #my_group#)
      6. UI Selection: $sele$     (Explicitly targets selected nodes; fine in any target)
      7. Metadata:     {Key Op Val} (e.g., {Length>500}, {Organism=*coli*});
                       ranges use = (e.g., {Length=300-500}), and negative
                       range bounds require parentheses (e.g., {GRAVY=(-1)-0})

    Logic Operators:
      & (AND), | (OR), ! (NOT), ^ (XOR)

    Validation:
      Referenced clusters, groups, alignment positions, metadata properties, and
      files must exist. If any expression or set is invalid, no assignments are
      applied. A valid expression may match zero nodes.

    Examples:
      style <red,2x,triangle>                    (Modifies currently selected nodes)
      style <80%,square>                         (Makes selected nodes 80% opaque squares)
      style !#cluster_1# <noise>                 (Fades non-cluster_1 nodes with noise preset)
      style !#cluster_1# <noise,20%>             (Uses noise gray with 20% opacity override)
      style #cluster_2# <default,1.5x>           (Restores default style at 1.5x size)
      style P106 <red>                           (Colors nodes with Proline at pos 106 red)
      style (RHK)71 <blue 50%>                   (Colors nodes with R, H, or K at pos 71 blue, half opaque)
      style "ATA"&#cluster_2# <blue,1.5x> #noise# <20%>
                                                 (Colors "ATA" matches inside Cluster 2, then fades the noise)
      style {Organism=*coli*}<green>             (Colors nodes where Organism matches *coli* green)
      style #cluster_1# red 2x #noise# 0x        (Loose shorthand, chaining several targets)
      style presets                              (Lists built-in style presets)
      style reset                                (Restores default colors, alpha, sizes, and shapes)
      style reset color alpha                    (Restores default colors and 100% opacity only)
    """.replace("\n      <registered style presets>", _presets_help_lines()))


class _Refusal(Exception):
    """A style command that cannot be read: nothing has been changed, and this says why.

    The message is the one to report. An expression the engine found malformed
    is reported with its own error instead.
    """

    def __init__(self, message=None, *, report_message=True, expression=None, error=None):
        super().__init__(message)
        self.message = message
        self.report_message = report_message
        self.expression = expression
        self.error = error

    def report(self, viewer):
        if self.error is not None:
            Command_Engine.report_selection_error(viewer, self.expression, self.error, Message("Style"))
            return
        Command_Engine.print_help(viewer, self.message, report_message=self.report_message)
        Command_Engine.command_failed(viewer, self.message)


class _ResolvedAttributes(NamedTuple):
    """Final effective attribute values for one target after expanding any preset."""
    rgb: Optional[tuple]
    alpha: Optional[float]
    scale: Optional[float]
    shape: Optional[str]
    legend_label: Optional[str]
    feedback_labels: list
    is_default_color: bool = False


class _Attributes:
    """The look one target's items give: an optional preset plus explicit color, alpha, scale, shape."""

    def __init__(self):
        self.preset = None        # _StylePreset, if a preset was given
        self.preset_text = None   # preset name as written
        self.color = None         # explicit color as written, for reports/legend
        self.rgb = None           # explicit color's red, green and blue
        self.alpha = None         # explicit alpha (0 to 1)
        self.alpha_label = None   # explicit N% as written; None when a color gave the alpha
        self.alpha_source = None  # explicit item that gave the alpha: an N% or a color that carries one
        self.scale = None         # explicit scale
        self.shape = None         # explicit shape
        self.loose = None         # the first item written outside a set

    def __bool__(self):
        return (self.preset is not None or self.color is not None or self.alpha is not None
                or self.scale is not None or self.shape is not None)

    def _give_alpha(self, source, alpha, label):
        if self.alpha_source is not None:
            raise _Refusal(Message(
                "Error: '{first}' and '{second}' both set the alpha of one target. "
                "Give the alpha once, either in an 8-digit hex color or as N%.",
                first=self.alpha_source, second=source,
            ))
        self.alpha, self.alpha_label, self.alpha_source = alpha, label, source

    def add(self, kind, text, value):
        """Take the item `text` of this kind, whose value _read_item gave."""
        if kind == _PRESET:
            self.preset = value
            self.preset_text = text
        elif kind == _COLOR:
            self.color, self.rgb = text, tuple(value[:3])
            if _COLOR_WITH_ALPHA.match(text) or text.lower() == 'none':
                self._give_alpha(text, value[3], None)
        elif kind == _ALPHA:
            self._give_alpha(text, value / 100.0, f"{value:g}%")
        elif kind == _SCALE:
            self.scale = value
        else:
            self.shape = value

    def resolve(self, viewer=None):
        """Expand any preset and apply explicit overrides to obtain effective node properties."""
        base_rgb = base_alpha = base_scale = base_shape = None
        if self.preset is not None:
            base_rgb = _preset_rgb(self.preset, viewer=viewer)
            base_alpha = self.preset.alpha
            base_scale = self.preset.scale
            base_shape = self.preset.shape

        eff_rgb = self.rgb if self.rgb is not None else base_rgb
        is_default_color = (
            self.rgb is None
            and self.preset is not None
            and self.preset.dynamic_color == 'INITIAL_NODE_COLOR'
        )
        eff_alpha = self.alpha if self.alpha is not None else base_alpha
        eff_scale = self.scale if self.scale is not None else base_scale
        eff_shape = self.shape if self.shape is not None else base_shape

        legend_label = None
        if eff_rgb is not None:
            if self.color is not None:
                legend_label = self.color
            elif self.preset is not None:
                if self.alpha_label is not None:
                    legend_label = f"{self.preset.name} ({self.alpha_label})"
                else:
                    legend_label = self.preset.name

        feedback_labels = []
        if self.preset is not None:
            feedback_labels.append(self.preset.name)
        if self.color is not None:
            feedback_labels.append(self.color)
        if self.alpha_label is not None:
            feedback_labels.append(self.alpha_label)
        if self.scale is not None:
            feedback_labels.append(f"{self.scale}x")
        if self.shape is not None:
            feedback_labels.append(self.shape)

        return _ResolvedAttributes(
            rgb=eff_rgb,
            alpha=eff_alpha,
            scale=eff_scale,
            shape=eff_shape,
            legend_label=legend_label,
            feedback_labels=feedback_labels,
            is_default_color=is_default_color,
        )


class _Target:
    """The nodes an expression selects and the attributes they are to get."""

    def __init__(self):
        self.expression = None
        self.attributes = _Attributes()
        self.set_text = None      # the attribute set that gave the attributes, if one did
        self.words = []           # the attribute words as written, for messages
        self.loose_words = {}     # the loose item written for each kind


def _read_scale(text):
    """The scale `text` is, or None when it is not written as one.

    Raises _Refusal for a scale that is written right but cannot be used.
    """
    # Scale uses a trailing lowercase x (e.g., 2.5x).
    if not text.endswith('x'):
        return None
    try:
        scale = float(text[:-1])
    except ValueError:
        return None
    # float() also accepts '-2', 'nan', 'inf' and '1e400' (inf).
    # Nothing has been applied yet, so rejecting here is atomic.
    if not math.isfinite(scale) or scale < 0:
        raise _Refusal(Message(
            "Error: Invalid scale '{scale}'. A scale is a finite, "
            "non-negative number followed by x, e.g. 2x, 0.5x or 0x.",
            scale=text,
        ))
    if scale == 0:
        scale = 0.0  # '-0x' is the scale 0, not -0.0
    with np.errstate(over='ignore'):
        size_is_finite = bool(np.isfinite(np.float32(cfg.NODE_SIZE * scale)))
    if not size_is_finite:
        raise _Refusal(Message(
            "Error: Scale '{scale}' is too large to make a valid node size.",
            scale=text,
        ), report_message=False)
    return scale


def _read_alpha(text):
    """The alpha `text` is, in percent, or None when it is not written as one.

    Raises _Refusal for an alpha that is written right but is not from 0 to 100.
    """
    if not text.endswith('%') or '_' in text:
        return None
    try:
        percent = float(text[:-1])
    except ValueError:
        return None
    if not math.isfinite(percent) or not 0 <= percent <= 100:
        raise _Refusal(Message(
            "Error: Invalid alpha '{alpha}'. An alpha is a number from 0 to 100 "
            "followed by %, e.g. 50%, 12.5% or 0%.",
            alpha=text,
        ))
    if percent == 0:
        percent = 0.0  # '-0%' is the alpha 0, not -0.0
    return percent


def _is_gray_level(text):
    """Whether `text` is a bare number, which Matplotlib reads as a gray level: 0.5 is gray, not an alpha."""
    try:
        float(text)
    except ValueError:
        return False
    return True


def _read_item(text):
    """What attribute `text` is, as (kind, value), or None when it is none of the five.

    The value is the _StylePreset, the color's RGBA, the alpha's percent, the scale,
    or the shape's VisPy name. Raises _Refusal for a scale or alpha that cannot be used.
    """
    scale = _read_scale(text)
    if scale is not None:
        return _SCALE, scale
    percent = _read_alpha(text)
    if percent is not None:
        return _ALPHA, percent
    lowered = text.lower()
    shape = _SHAPE_ALIASES.get(lowered, lowered)
    if shape in _SHAPE_SYMBOLS:
        return _SHAPE, shape
    preset = _STYLE_PRESETS.get(lowered)
    if preset is not None:
        return _PRESET, preset
    try:
        return _COLOR, mcolors.to_rgba(text)
    except (TypeError, ValueError):
        return None


def _split_at_set(arg):
    """arg as (the expression glued before a set, the text from the set's <), either of them None.

    A set opens at the first < outside the expression's own delimiters, so a
    < inside {metadata}, "header text", @file@ or #label# never opens one. An
    expression that is not closed has no set: the expression parser reports it.
    """
    position = 0
    while position < len(arg):
        char = arg[position]
        if char == '<':
            return (arg[:position] or None), arg[position:]
        closer = _DELIMITER_ENDS.get(char)
        if closer is not None:
            end = arg.find(closer, position + 1)
            if end == -1:
                break
            position = end
        position += 1
    return arg, None


def _join_sets(args):
    """The arguments with each attribute set made one text, as typed with single spaces.

    The command line reaches a command split at spaces, so a set written
    <red 50% star> arrives as several words. A set that opens, even glued to an
    expression (#cluster_1#<red), runs through the first word that ends in >.
    A set that never closes takes every word to the end of the command; reading
    it reports that.
    """
    tokens = []
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        expression, text = _split_at_set(arg)
        if text is None:
            tokens.append(arg)
            continue
        if expression is not None:
            tokens.append(expression)
        while not text.endswith('>') and index < len(args):
            text += ' ' + args[index]
            index += 1
        tokens.append(text)
    return tokens


def _read_set(text):
    """The _Attributes that the attribute set `text` gives: <ITEM,ITEM,...> or <ITEM ITEM ...>.

    Spaces around a comma and next to the brackets are ignored. Raises
    _Refusal, naming the set, for one that cannot be read.
    """
    malformed = _Refusal(Message(
        "Error: Malformed attribute set '{set}'. A set is <ITEM,ITEM,...> or <ITEM ITEM ...>: "
        "opened by <, closed by > and holding no empty item and no other <.",
        set=text,
    ))
    # The text starts at the opening <, and ends at the closing > unless it never closed.
    if not text.endswith('>') or '<' in text[1:]:
        raise malformed
    inner = text[1:-1].strip()
    if not inner:
        raise _Refusal(Message(
            "Error: The attribute set '{set}' is empty. A set holds 1 to 5 attributes, "
            "e.g. <red,50%,star> or <red 50% star>.",
            set=text,
        ))
    if ',' in inner:
        items = [item.strip() for item in inner.split(',')]
        if any(not item for item in items):
            raise malformed
        if any(len(item.split()) > 1 for item in items):
            raise _Refusal(Message(
                "Error: The attribute set '{set}' mixes commas and spaces between its items. "
                "Separate them all with commas (<red,50%,star>) or all with spaces (<red 50% star>).",
                set=text,
            ))
    else:
        items = inner.split()
    attributes = _Attributes()
    seen = {}
    for item in items:
        read = _read_item(item)
        if read is None:
            raise _Refusal(Message(
                "Error: Unknown attribute '{item}' in the set '{set}'. Expected a color, "
                "an alpha such as 50%, a scale such as 2x, a shape, or a preset.",
                item=item, set=text,
            ))
        kind, value = read
        if kind in seen:
            if kind == _PRESET:
                raise _Refusal(Message(
                    "Error: The attribute set '{set}' has two presets, '{first}' and '{second}'. "
                    "A target takes at most one preset.",
                    set=text, first=seen[kind], second=item,
                ))
            if kind == _COLOR:
                # An alpha written without its % (0.5) is read as a gray level, so it clashes with the color.
                bare = next((one for one in (seen[kind], item) if _is_gray_level(one)), None)
                if bare is not None:
                    other = item if bare == seen[kind] else seen[kind]
                    raise _Refusal(Message(
                        "Error: '{bare}' in the set '{set}' is read as a color (a gray level), so the set has two "
                        "colors, '{other}' and '{bare}'. Write an alpha as a percent, e.g. 50%.",
                        bare=bare, set=text, other=other,
                    ))
            raise _Refusal(Message(
                "Error: The attribute set '{set}' has two items of one kind, '{first}' and '{second}'. "
                "A set holds at most one color, one alpha, one scale and one shape.",
                set=text, first=seen[kind], second=item,
            ))
        seen[kind] = item
        attributes.add(kind, item, value)
    return attributes


def _read_arguments(args):
    """The command's assignments, as [(expression, _Attributes)], and the expressions given no attributes.

    Raises _Refusal for an argument that cannot be read, before anything has
    been changed. A target without an expression takes the selected nodes, and
    is allowed only when it is the command's one target.
    """
    assignments = []
    skipped_expressions = []
    unscoped = []             # the attribute words of each target written without an expression
    target = _Target()

    def push_assignment():
        nonlocal target
        # A target with attributes but no expression takes the selected nodes.
        if target.attributes and not target.expression:
            target.expression = '$sele$'
            unscoped.append(' '.join(target.words))
        if target.expression and target.attributes:
            assignments.append((target.expression, target.attributes))
        elif target.expression:
            print(f"Warning: Skipping '{target.expression}' (No valid color, alpha, scale, shape, or preset provided)")
            skipped_expressions.append(target.expression)
        target = _Target()

    def refuse_mixing(loose, set_text):
        raise _Refusal(Message(
            "Error: '{loose}' and the attribute set '{set}' are given for one target. "
            "Give a target its attributes either all loose (red 50% star) "
            "or all in one set (<red,50%,star>).",
            loose=loose, set=set_text,
        ))

    def refuse_clash(target, held, arg, kind):
        if kind == _PRESET:
            if target.expression:
                raise _Refusal(Message(
                    "Error: '{expression}' gets two presets, '{first}' and '{second}'. "
                    "A target takes at most one preset; start the next target with an expression.",
                    expression=target.expression, first=held, second=arg,
                ))
            raise _Refusal(Message(
                "Error: The selected nodes get two presets, '{first}' and '{second}'. "
                "A target takes at most one preset; start the next target with an expression.",
                first=held, second=arg,
            ))
        # A scale, shape or color already given: the second item has no target to start.
        if kind == _COLOR:
            bare = next((one for one in (held, arg) if _is_gray_level(one)), None)
            if bare is not None:
                other = arg if bare == held else held
                if target.expression:
                    raise _Refusal(Message(
                        "Error: '{bare}' is read as a color (a gray level), so '{expression}' gets two colors, "
                        "'{other}' and '{bare}'. Write an alpha as a percent, e.g. 50%.",
                        bare=bare, expression=target.expression, other=other,
                    ))
                raise _Refusal(Message(
                    "Error: '{bare}' is read as a color (a gray level), so the selected nodes get two colors, "
                    "'{other}' and '{bare}'. Write an alpha as a percent, e.g. 50%.",
                    bare=bare, other=other,
                ))
        if target.expression:
            raise _Refusal(Message(
                "Error: '{expression}' gets two items of one kind, '{first}' and '{second}'. "
                "A target takes at most one color, one alpha, one scale and one shape; "
                "start the next target with an expression.",
                expression=target.expression, first=held, second=arg,
            ))
        raise _Refusal(Message(
            "Error: The selected nodes get two items of one kind, '{first}' and '{second}'. "
            "A target takes at most one color, one alpha, one scale and one shape; "
            "start the next target with an expression.",
            first=held, second=arg,
        ))

    for arg in _join_sets(args):
        if arg.startswith('<'):
            attributes = _read_set(arg)
            if target.set_text is not None:
                raise _Refusal(Message(
                    "Error: The attribute sets '{first}' and '{second}' are given for one target. "
                    "Give a target one set, and start the next target with an expression.",
                    first=target.set_text, second=arg,
                ))
            if target.attributes.loose is not None:
                refuse_mixing(target.attributes.loose, arg)
            target.attributes, target.set_text = attributes, arg
            target.words = [arg]
            continue

        # Classify a complete Boolean expression.
        classification = Command_Engine.classify_selection_expression(arg)
        if classification.kind == Command_Engine.SelectionClassificationKind.VALID_EXPRESSION:
            # A set belongs to the expression before it, so an expression after one starts a target.
            if target.expression or target.set_text is not None:
                push_assignment()
            target.expression = arg
            continue

        item = _read_item(arg)
        if item is None:
            if classification.kind == Command_Engine.SelectionClassificationKind.MALFORMED_EXPRESSION:
                raise _Refusal(expression=arg, error=classification.error)
            if ',' in arg or arg.endswith('>'):
                raise _Refusal(Message(
                    "Error: Malformed attribute set '{set}'. A set is <ITEM,ITEM,...> or <ITEM ITEM ...>: "
                    "opened by <, closed by > and holding no empty item and no other <.",
                    set=arg,
                ))
            raise _Refusal(Message(
                "Error: Unrecognized style argument '{argument}'. Expected a Boolean "
                "expression, color, alpha with trailing %, scale with trailing x, shape, "
                "preset, or attribute set <...>.",
                argument=arg,
            ))
        if target.set_text is not None:
            refuse_mixing(arg, target.set_text)
        kind, value = item
        if kind != _ALPHA and kind in target.loose_words:
            refuse_clash(target, target.loose_words[kind], arg, kind)
        target.loose_words[kind] = arg
        target.attributes.add(kind, arg, value)
        target.words.append(arg)
        if target.attributes.loose is None:
            target.attributes.loose = arg

    if target.expression or target.attributes:
        push_assignment()
    if unscoped and len(assignments) + len(skipped_expressions) > 1:
        raise _Refusal(Message(
            "Error: With several targets, every target needs its own expression, but '{words}' has none. "
            "Write $sele$ for the selected nodes, e.g. style $sele$ red #noise# 20%.",
            words=unscoped[0],
        ))
    return assignments, skipped_expressions


def run(viewer, args):
    if Command_Engine.run_reset_shortcut(
        viewer,
        args,
        ("style",),
        command_name="style",
        allowed_targets=_STYLE_RESET_TARGETS,
    ):
        return

    if not args:
        # The console line shows the first line; the usage is for the terminal.
        msg = JoinedMessage([
            Message("Error: Style command requires at least one property (color, alpha, scale, shape, or preset) or expression."),
            "Usage: style [EXPR] <ATTRIBUTES> [EXPR <ATTRIBUTES> ...]",
        ], separator="\n")
        Command_Engine.command_failed(viewer, msg)
        Command_Engine.print_help(viewer, msg)
        return

    if args[0].lower() in ['help', '-h', '--help']:
        print_help()
        if hasattr(viewer, 'console_text'):
            Command_Engine.show_status(viewer, Message("Help information printed to the Console"))
        Command_Engine.command_succeeded(viewer, 'Help information printed to the Console.')
        return

    if args[0].lower() == 'presets':
        if len(args) > 1:
            msg = JoinedMessage([
                Message("Error: 'style presets' takes no extra arguments (got '{argument}').", argument=args[1]),
                "Usage: style presets",
            ], separator="\n")
            Command_Engine.command_failed(viewer, msg)
            Command_Engine.print_help(viewer, msg, report_message=False)
            return
        _print_presets_table(viewer)
        return

    try:
        assignments, skipped_expressions = _read_arguments(args)
    except _Refusal as refusal:
        refusal.report(viewer)
        return

    if not assignments:
        msg = Message("Error: No valid assignments found.")
        Command_Engine.show_status(viewer, msg)
        Command_Engine.command_failed(viewer, msg)
        return

    viewer_to_aln, valid_indices = Command_Engine.get_alignment_mapping(viewer)

    total_modified = 0
    stats = []
    state_saved = False
    modified_nodes = np.zeros(viewer.n_nodes, dtype=bool)
    key_pairs = []  # ("expression → color/preset", RGBA) of each pair that set a color: its color key category
    key_slots = np.full(viewer.n_nodes, -1, dtype=np.int32)  # each node's last such pair

    evaluated_assignments = []
    for expr, attributes in assignments:
        try:
            mask = Command_Engine.parse_advanced_expression(
                expr,
                viewer_to_aln,
                valid_indices,
                viewer.full_headers,
                getattr(viewer, 'cluster_labels', None),
                getattr(viewer, 'group_labels', None),
                getattr(viewer, 'alignment', None),
                metadata=getattr(viewer, 'metadata', None),
                selection_mask=Command_Engine.get_selected_mask(viewer),
                viewer=viewer,
            )
        except Exception as e:
            Command_Engine.report_selection_error(viewer, expr, e, Message("Style"))
            return

        # Hidden nodes are outside the command's target domain, even when the
        # logical expression itself matches them.
        mask = mask & viewer.visible_mask

        evaluated_assignments.append((expr, attributes, mask, int(np.sum(mask))))

    # Evaluation above is intentionally side-effect free so a bad later
    # expression cannot leave earlier assignments partially applied.
    if not hasattr(viewer, 'current_shapes'):
        viewer.current_shapes = np.full(viewer.n_nodes, 'disc', dtype=object)

    for expr, attributes, mask, count in evaluated_assignments:
        if count <= 0:
            continue

        # Save state only once, and only if a match is actually found.
        if not state_saved:
            viewer._save_state()
            state_saved = True

        resolved = attributes.resolve(viewer=viewer)

        # The color and the alpha are independent: a color keeps each node's
        # alpha, and an alpha keeps each node's color.
        if resolved.rgb is not None:
            viewer.current_colors[mask, :3] = resolved.rgb
            if resolved.is_default_color:
                mark_default = getattr(viewer, 'mark_default_color_nodes', None)
                if callable(mark_default):
                    mark_default(mask)
                elif getattr(viewer, 'default_color_mask', None) is not None:
                    viewer.default_color_mask[mask] = True
            else:
                clear_default = getattr(viewer, 'clear_default_color_nodes', None)
                if callable(clear_default):
                    clear_default(mask)
                elif getattr(viewer, 'default_color_mask', None) is not None:
                    viewer.default_color_mask[mask] = False
            swatch = (*resolved.rgb, 1.0 if resolved.alpha is None else resolved.alpha)
            key_pairs.append((f"{expr} → {resolved.legend_label}", swatch))
            key_slots[mask] = len(key_pairs) - 1
        if resolved.alpha is not None:
            viewer.current_colors[mask, 3] = resolved.alpha

        if resolved.scale is not None:
            viewer.current_sizes[mask] = cfg.NODE_SIZE * resolved.scale
        if resolved.shape:
            viewer.current_shapes[mask] = resolved.shape

        modified_nodes |= mask
        total_modified += count

        stats.append(Message("%n node(s) ({properties})", n=count, properties=', '.join(resolved.feedback_labels)))

    if key_pairs:
        painted = key_slots >= 0
        declare_categories(viewer, Message("Colors"), key_pairs, key_slots[painted], nodes=painted, extend=True)
    if total_modified > 0:
        viewer.promote_nodes(modified_nodes)
        viewer.update_nodes()
        msg = Message("Applied: {stats}", stats=JoinedMessage(stats, separator="; "))
    else:
        msg = Message("No nodes matched criteria.")
    if skipped_expressions:
        # An expression given no color, alpha, scale, shape or preset is left out; the rest was applied.
        msg = JoinedMessage([
            msg,
            Message(
                "Skipped %n expression(s) with no color, alpha, scale, shape or preset: {skipped}.",
                n=len(skipped_expressions), skipped=', '.join(skipped_expressions),
            ),
        ])
    Command_Engine.show_status(viewer, msg)
    if total_modified > 0:
        print(f"\nSuccess! {msg}")
    else:
        print("\nNo nodes matched your criteria.")
    Command_Engine.command_succeeded(viewer, msg)


# What "reset styles|colors|alpha|opacity|sizes|shapes" restores:
# Core_Commands.py discovers these declarations dynamically.
RESET_TARGETS = ('style', 'color', 'alpha', 'opacity', 'size', 'shape')
RESET_ALIASES = {'opacity': 'alpha'}
RESET_INCLUDES = {'style': ('color', 'alpha', 'size', 'shape')}
RESET_HELP = {
    'styles': (5, 'Restores all node styles (colors, 100% opacity, default sizes, and disc shapes).'),
    'colors': (10, 'Restores all node colors to the configured default color.'),
    'alpha, opacity': (15, 'Restores all node opacities to 100% while keeping node colors.'),
    'sizes': (20, 'Restores all node sizes to the configured default size.'),
    'shapes': (30, 'Restores all node shapes to discs.'),
}


def _color_changes_state(viewer):
    colors = getattr(viewer, 'current_colors', None)
    if colors is None:
        return False
    initial = np.asarray(_resolved_default_rgba(viewer), dtype=colors.dtype)
    if bool(not np.all(colors == initial)) or key_state(viewer) is not None:
        return True
    default_mask = getattr(viewer, 'default_color_mask', None)
    if default_mask is not None and len(default_mask) == len(colors):
        return bool(not np.all(np.asarray(default_mask, dtype=bool)))
    return False


def _alpha_changes_state(viewer):
    colors = getattr(viewer, 'current_colors', None)
    colors_changed = False
    if colors is not None and len(colors) > 0:
        colors_arr = np.asarray(colors)
        if colors_arr.ndim == 2 and colors_arr.shape[1] >= 4:
            colors_changed = bool(np.any(colors_arr[:, 3] != np.asarray(1.0, dtype=colors_arr.dtype)))
    return colors_changed or key_has_non_opaque_alpha(viewer)


def _size_changes_state(viewer):
    sizes = getattr(viewer, 'current_sizes', None)
    return sizes is not None and bool(np.any(sizes != np.asarray(cfg.NODE_SIZE, dtype=sizes.dtype)))


def _shape_changes_state(viewer):
    shapes = getattr(viewer, 'current_shapes', None)
    return shapes is not None and bool(np.any(shapes != 'disc'))


def reset_changes_state(viewer, target):
    """False when every node already holds the default value for ``target``."""
    if target == 'style':
        return (
            _color_changes_state(viewer)
            or _alpha_changes_state(viewer)
            or _size_changes_state(viewer)
            or _shape_changes_state(viewer)
        )
    if target == 'color':
        return _color_changes_state(viewer)
    if target in ('alpha', 'opacity'):
        return _alpha_changes_state(viewer)
    if target == 'size':
        return _size_changes_state(viewer)
    if target == 'shape':
        return _shape_changes_state(viewer)
    return False


def reset(viewer, target):
    """Restore node visual attributes for ``target``."""
    from Core_Commands import ResetOutcome

    if target == 'style':
        if hasattr(viewer, 'current_colors'):
            viewer.current_colors[:] = _resolved_default_rgba(viewer)
        mark_default = getattr(viewer, 'mark_default_color_nodes', None)
        if callable(mark_default):
            mark_default(None)
        elif getattr(viewer, 'default_color_mask', None) is not None:
            viewer.default_color_mask[:] = True
        clear_key(viewer)
        if hasattr(viewer, 'current_sizes'):
            viewer.current_sizes.fill(cfg.NODE_SIZE)
        if hasattr(viewer, 'current_shapes'):
            viewer.current_shapes.fill('disc')
        return ResetOutcome("styles", nodes=True)
    if target == 'color':
        if hasattr(viewer, 'current_colors'):
            viewer.current_colors[:] = _resolved_default_rgba(viewer)
        mark_default = getattr(viewer, 'mark_default_color_nodes', None)
        if callable(mark_default):
            mark_default(None)
        elif getattr(viewer, 'default_color_mask', None) is not None:
            viewer.default_color_mask[:] = True
        clear_key(viewer)
        return ResetOutcome("colors", nodes=True)
    if target in ('alpha', 'opacity'):
        colors = getattr(viewer, 'current_colors', None)
        if colors is not None:
            colors[:, 3] = 1.0
        reset_key_alpha(viewer)
        return ResetOutcome("alpha", nodes=True)
    if target == 'size':
        if hasattr(viewer, 'current_sizes'):
            viewer.current_sizes.fill(cfg.NODE_SIZE)
        return ResetOutcome("sizes", nodes=True)
    if target == 'shape':
        if hasattr(viewer, 'current_shapes'):
            viewer.current_shapes.fill('disc')
        return ResetOutcome("shapes", nodes=True)
    return None
